"""BC checkpoint を対戦相手として読み込むローダー（相手プール多デッキ化・H9）。

背景: `rule_based_opponents.load_all_opponents()` はルールベース4種固定で、
上位帯の遭遇シェアに照合すると **実メタの 3.4% しかカバーしていない**
（docs/相手プール多デッキBC要件.md §0）。人間リプレイ BC で作ったデッキ別
エージェントを相手として混ぜられるようにする。

契約は rule_based_opponents と同一:
  - 返り値は ``(deck: list[int], policy: Callable[[dict], list[int]])``
  - policy は ``reset()`` を持ち、呼び出し元が試合ごとに初期化する
    （`SoftPPOTrainer._play_vs_opp` / `_evaluate` が実装済み）

registry は YAML で宣言する（configs/opponent_pool.yaml）:

    rule_based: [mega_lucario, ionos, dragapult, mega_abomasnow]
    bc:
      - name: bc_marnies_grimmsnarl
        deck: decks/MarniesGrimmsnarl/deck.csv
        checkpoint: decks/MarniesGrimmsnarl/models/human_bc_v1.pt
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

Policy = Callable[[dict], list[int]]

REPO_ROOT = Path(__file__).resolve().parents[3]


class _ResettingBCPolicy:
    """SoftDistillPolicy を「select=None で自動リセット」する契約に揃えるラッパ。

    ルールベース側は select=None（デッキ返却フェーズ）でリセットされる前提で
    書かれている。BC 側も同じ挙動にしておかないと、呼び出し元が reset を
    呼ばない経路（自前ループ・探索内ロールアウト）で前試合の履歴が漏れる。
    """

    def __init__(self, inner) -> None:
        self._inner = inner

    def reset(self) -> None:
        self._inner.reset()

    def __call__(self, obs: dict) -> list[int]:
        if obs.get("select") is None:
            self._inner.reset()
            return []
        return self._inner(obs)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_bc_opponent(
    deck_csv: str | Path,
    checkpoint: str | Path,
    device: str = "cpu",
    history_events: int = 96,
) -> tuple[list[int], Policy]:
    """BC checkpoint を (deck, policy) として返す。"""
    from ..soft_distill_v3.model import SoftDistillPolicy, load_checkpoint

    deck_path, ckpt_path = _resolve(deck_csv), _resolve(checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"BC checkpoint が見つかりません: {ckpt_path}")
    deck = [int(x) for x in deck_path.read_text().split() if x.strip()][:60]
    if len(deck) != 60:
        raise ValueError(f"deck.csv が60枚ではありません: {deck_path} ({len(deck)})")
    net, _payload = load_checkpoint(str(ckpt_path), device)
    inner = SoftDistillPolicy(net, device, history_events)
    return deck, _ResettingBCPolicy(inner)


def load_opponent_pool(
    config: str | Path = "configs/opponent_pool.yaml",
    device: str = "cpu",
    history_events: int = 96,
    skip_missing: bool = False,
) -> dict[str, tuple[list[int], Policy]]:
    """YAML 宣言からルールベース＋BC の混成プールを構築する。

    skip_missing=True なら未学習の BC checkpoint を警告して飛ばす
    （5デッキを順番に作っている途中でも学習を回せるようにするため）。
    """
    from ..utils import load_config
    from .rule_based_opponents import load_opponent

    cfg = load_config(str(_resolve(config)))
    pool: dict[str, tuple[list[int], Policy]] = {}
    for name in cfg.get("rule_based") or []:
        pool[name] = load_opponent(name)
    for entry in cfg.get("bc") or []:
        name = entry["name"]
        try:
            pool[name] = load_bc_opponent(
                entry["deck"], entry["checkpoint"], device, history_events
            )
        except FileNotFoundError as e:
            if not skip_missing:
                raise
            print(f"[opponent-pool] skip {name}: {e}", flush=True)
    if not pool:
        raise ValueError(f"相手プールが空です: {config}")
    return pool
