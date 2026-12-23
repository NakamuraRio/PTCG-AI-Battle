"""相手プール宣言（configs/opponent_pool.yaml）の共通ローダ。

ルールベース4種だけでは実メタ遭遇シェアの3.4%しかカバーできないため、人間
リプレイBCで作った上位アーキタイプを相手に混ぜる。ラベル生成（mcts_expert.
label_gen）と評価（scripts/analyze_battle_logs.py）の双方から使う。

**訓練と評価で同じプールを解決できることが重要**: 10体で学習して4体で測ると、
BC相手だけ強くなった場合に「効果なし」と誤判定する。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

RULE_NAMES = ("mega_lucario", "ionos", "dragapult", "mega_abomasnow")
MIRROR = "mirror"


def load_bc_specs(pool_path: str | None,
                  wanted: set[str] | None = None) -> dict[str, tuple[list[int], str]]:
    """yaml の bc: 節を {name: (deck_ids, checkpoint)} で返す。

    checkpoint / deck.csv が欠けている相手は警告して除外する（BC学習中でも回せる）。
    wanted を渡すとその名前だけを解決する（不要なモデルをロードしないため）。
    """
    if not pool_path:
        return {}
    import yaml

    spec = yaml.safe_load(Path(pool_path).read_text()) or {}
    out: dict[str, tuple[list[int], str]] = {}
    for item in (spec.get("bc") or []):
        name = str(item.get("name"))
        if wanted is not None and name not in wanted:
            continue
        deck_p, ckpt = Path(str(item.get("deck"))), str(item.get("checkpoint"))
        if not Path(ckpt).exists():
            log.warning("BC相手 %s を除外: checkpoint が未生成 (%s)", name, ckpt)
            continue
        if not deck_p.exists():
            log.warning("BC相手 %s を除外: deck.csv が無い (%s)", name, deck_p)
            continue
        deck = [int(x) for x in deck_p.read_text().split() if x.strip()][:60]
        if len(deck) != 60:
            log.warning("BC相手 %s を除外: デッキが%d枚", name, len(deck))
            continue
        out[name] = (deck, ckpt)
    return out


def load_rulebase_specs(pool_path: str | None,
                        wanted: set[str] | None = None) -> dict[str, tuple[list[int], str]]:
    """yaml の rulebase: / kaihara_rulebase: 節 {name, deck, dir} を
    {name: (deck_ids, dir)} で返す。

    dir は rule_agent_*.py を1つ含むディレクトリ（decks/<Deck>/<rulebase_dir> や
    opponents/kaihara/<name>）。deck.csv / rule_agent が欠けている相手は警告して除外する。

    `kaihara_rulebase:` はチームメイト由来の取込枠。名前で引ける点は同じだが節を
    分けてあるので、既定プール（rulebase:）の母集団は取込によって動かない。
    """
    if not pool_path:
        return {}
    import yaml

    spec = yaml.safe_load(Path(pool_path).read_text()) or {}
    out: dict[str, tuple[list[int], str]] = {}
    for item in list(spec.get("rulebase") or []) + list(spec.get("kaihara_rulebase") or []):
        name = str(item.get("name"))
        if wanted is not None and name not in wanted:
            continue
        deck_p, rb_dir = Path(str(item.get("deck"))), Path(str(item.get("dir")))
        if not sorted(rb_dir.glob("rule_agent_*.py")):
            log.warning("ルールベース相手 %s を除外: %s に rule_agent_*.py が無い", name, rb_dir)
            continue
        if not deck_p.exists():
            log.warning("ルールベース相手 %s を除外: deck.csv が無い (%s)", name, deck_p)
            continue
        deck = [int(x) for x in deck_p.read_text().split() if x.strip()][:60]
        if len(deck) != 60:
            log.warning("ルールベース相手 %s を除外: デッキが%d枚", name, len(deck))
            continue
        out[name] = (deck, str(rb_dir))
    return out


def load_pool_set(pool_path: str | None, name: str) -> list[str]:
    """yaml の pools: 節から名前付きプール構成を返す。

    評価軸を差し替えるときに、旧構成を消さずに**名前で固定**するための仕組み。
    「9体プール47.04%」のような過去値は構成が変わると比較不能になるので、測定は
    どのプール名で取ったかを必ず記録すること（結果JSONの opponents に展開後の
    名前が入る）。
    """
    if not pool_path:
        raise ValueError("pool yaml が指定されていません")
    import yaml

    spec = yaml.safe_load(Path(pool_path).read_text()) or {}
    pools = spec.get("pools") or {}
    if name not in pools:
        raise KeyError(f"未知のプール名 {name!r}. 有効: {sorted(pools)}")
    return [str(x) for x in (pools[name] or [])]


def pool_names(pool_path: str | None, include_mirror: bool = True) -> list[str]:
    """yaml が宣言する全相手名（解決できたものだけ）を返す。"""
    specs = load_bc_specs(pool_path)
    rb = load_rulebase_specs(pool_path)
    names = list(RULE_NAMES) + sorted(specs) + sorted(rb)
    if include_mirror:
        names.append(MIRROR)
    return names


def load_any_opponent(
    name: str,
    pool_path: str | None = None,
    history_events: int = 96,
    device: str = "cpu",
    bc_specs: dict[str, tuple[list[int], str]] | None = None,
) -> tuple[list[int], Any]:
    """ルールベース名でもBCプール名でも (deck, policy) を返す。

    policy は obs -> list[int]。BC相手は SoftDistillPolicy（自前で履歴を保持し、
    reset() を持つ）なので、ルールベースと同じ契約で差し替えられる。
    """
    from .rule_based_opponents import load_opponent

    if bc_specs is None:
        bc_specs = load_bc_specs(pool_path, {name})
    if name in bc_specs:
        from ..soft_distill_v3.model import SoftDistillPolicy, load_checkpoint

        deck, ckpt = bc_specs[name]
        net, _ = load_checkpoint(ckpt, device)
        return list(deck), SoftDistillPolicy(net, device=device,
                                             history_events=history_events)
    rb_specs = load_rulebase_specs(pool_path, {name})
    if name in rb_specs:
        return _load_rulebase_opponent(name, *rb_specs[name])
    return load_opponent(name)


_RB_INSTANCE_SEQ = 0


def _load_rulebase_opponent(name: str, deck: list[int], rb_dir: str) -> tuple[list[int], Any]:
    """decks/<Deck>/<rulebase_dir>/rule_agent_*.py を独立モジュールとしてロードする。

    - `module_from_spec` を毎回使う＝独立インスタンス（ミラー戦でも状態が衝突しない）。
      ゲーム間リセットは各エージェントの turn==0 自己リセットに任せる（本リポの流儀）。
    - 呼び出し元が自エージェント検証用に PTCG_ABL_ENABLE/DISABLE を立てていても、
      **相手側の構成には伝播させない**（採用済み既定構成で戦わせる）。伝播すると
      「候補要素の効果」と「相手の挙動変化」が区別できなくなる。
    """
    import importlib.util
    import os

    from ..envs import sdk_adapter
    sdk_adapter.load_sdk()

    global _RB_INSTANCE_SEQ
    _RB_INSTANCE_SEQ += 1
    path = sorted(Path(rb_dir).glob("rule_agent_*.py"))[0].resolve()
    saved_env = {k: os.environ.pop(k) for k in
                 ("PTCG_ABL_ENABLE", "PTCG_ABL_DISABLE", "PTCG_ABL_ONLY")
                 if k in os.environ}
    old = os.getcwd()
    os.chdir(rb_dir)
    try:
        spec = importlib.util.spec_from_file_location(
            f"_rbpool_{name}_{_RB_INSTANCE_SEQ}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old)
        os.environ.update(saved_env)
    return list(deck), mod.agent
