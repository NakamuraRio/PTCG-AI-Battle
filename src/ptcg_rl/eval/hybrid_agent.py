"""ルールベースを基底に、指定した決定コンテキストだけ学習モデルへ完全委譲するエージェント。

# なぜ「完全委譲」なのか（過去に棄却された veto gate との違い）

2026-07-25 に veto gate（ルールベースの手を価値関数で評価し、悪ければ差し替える介入型）を
検証して**棄却**した: BC価値で 38.0/38.75%、AUC 0.946 のランキング葉に替えても 36.25/41.25%。
死因は「逸脱が全決定に薄く分散しており、介入率2〜4%では届かない」ことだった。

本モジュールはそれとは別の設計で、**指定した種類の決定は常にモデルが決める**。
狙いは「ルールベースが規則で表現できない盤面依存の決定」だけを置き換えること:

  DAMAGE_COUNTER_ANY (14) … ファントムダイブのダメカン6個をどこに配るか
  DAMAGE_COUNTER     (13) … アドレナブレインの移動先
  REMOVE_DAMAGE_COUNTER (16) … アドレナブレインの移動元
  DISCARD             (8) … ハイパーボール等のコスト選択

ルールベースは `main_option_proc` で「6個で落とせる部分集合の厳密探索」を持つが、
KOが成立しない局面の仕込み（次ターンのKO圏づくり）は定数では表現できない。そこが委譲対象。

# 使い方

    from ptcg_rl.eval.hybrid_agent import make_hybrid
    deck, policy = make_hybrid(
        deck="Dragapult", rulebase_dir="rulebase_v4",
        checkpoint="decks/Dragapult/models/imit_zeta_dca.pt",
        contexts=[14],                      # SelectContext の数値
    )
    policy(obs_dict) -> list[int]

`contexts` が空なら純粋なルールベースとして振る舞う（回帰確認用）。
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
from pathlib import Path
from typing import Any, Callable, Iterable

_REPO = Path(__file__).resolve().parents[3]

Policy = Callable[[dict], list]


@contextlib.contextmanager
def _chdir(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_rulebase(deck: str, sub: str, instance: str = "h") -> tuple[list[int], Policy]:
    """decks/<deck>/<sub>/rule_agent_*.py を (deck_ids, agent) で返す。

    module_from_spec + exec_module は sys.modules に登録しないので、instance を
    変えれば独立したモジュールオブジェクトが得られる（ミラー戦で必要）。
    """
    from ..envs import sdk_adapter
    sdk_adapter.load_sdk()

    rb = _REPO / "decks" / deck / sub
    cands = sorted(rb.glob("rule_agent_*.py"))
    if not cands:
        raise FileNotFoundError(f"{rb}/rule_agent_*.py が見つかりません")
    with _chdir(rb):  # rule_agent_*.py は冒頭で cwd の deck.csv を読む
        spec = importlib.util.spec_from_file_location(f"_hy_{deck}_{sub}_{instance}", cands[0])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

    deck_csv = rb / "deck.csv"
    if not deck_csv.exists():
        deck_csv = _REPO / "decks" / deck / "deck.csv"
    deck_ids = [int(x) for x in deck_csv.read_text().split() if x.strip()][:60]
    return deck_ids, mod.agent


class HybridPolicy:
    """委譲コンテキストではモデル、それ以外はルールベースが決める。

    委譲の統計（呼び出し回数・フォールバック回数）を持つので、
    「本当に委譲が発火しているか」を評価後に検証できる。要素Oで
    「実装したつもりで1回も発火していなかった」事故を起こしたため必須。
    """

    def __init__(self, rb_agent: Policy, model_policy: Any | None,
                 contexts: Iterable[int]) -> None:
        self.rb = rb_agent
        self.model = model_policy
        self.contexts = set(int(c) for c in contexts)
        self.stats = {"total": 0, "delegated": 0, "fallback": 0, "by_ctx": {}}

    def reset(self) -> None:
        if self.model is not None and hasattr(self.model, "reset"):
            self.model.reset()

    def __call__(self, obs: dict) -> list:
        sel = obs.get("select")
        if sel is None:
            return self.rb(obs)

        # モデルにも履歴を食わせ続ける必要がある（委譲しない番でも状態を進める）。
        # SoftDistillPolicy は HistoryTracker を内部に持ち、observe() で更新されるため、
        # 委譲しない決定でも呼んでおかないと履歴が欠落する。
        ctx = int(sel.get("context", -1))
        delegate = self.model is not None and ctx in self.contexts

        self.stats["total"] += 1
        if not delegate:
            return self.rb(obs)

        try:
            out = self.model(obs)
        except Exception:
            self.stats["fallback"] += 1
            return self.rb(obs)

        # 合法性の検査。モデルは min/max count や範囲を破りうるので、
        # 破っていたらルールベースへフォールバックする（不正手で試合を落とさない）。
        n = len(sel.get("option") or [])
        lo, hi = int(sel.get("minCount", 0)), int(sel.get("maxCount", 0))
        ok = (isinstance(out, list)
              and lo <= len(out) <= hi
              and len(set(out)) == len(out)
              and all(isinstance(i, int) and 0 <= i < n for i in out))
        if not ok:
            self.stats["fallback"] += 1
            return self.rb(obs)

        self.stats["delegated"] += 1
        self.stats["by_ctx"][ctx] = self.stats["by_ctx"].get(ctx, 0) + 1
        return out


def make_hybrid(deck: str = "Dragapult", rulebase_dir: str = "rulebase_v4",
                checkpoint: str | None = None, contexts: Iterable[int] = (),
                device: str = "cpu", history_events: int = 96,
                instance: str = "h") -> tuple[list[int], HybridPolicy]:
    """(deck_ids, HybridPolicy) を返す。checkpoint=None なら純ルールベース。"""
    deck_ids, rb = load_rulebase(deck, rulebase_dir, instance=instance)
    model = None
    ctxs = list(contexts)
    if checkpoint and ctxs:
        from ..soft_distill_v3.model import SoftDistillPolicy, load_checkpoint
        net, _ = load_checkpoint(checkpoint, device)
        model = SoftDistillPolicy(net, device=device, history_events=history_events)
    return deck_ids, HybridPolicy(rb, model, ctxs)
