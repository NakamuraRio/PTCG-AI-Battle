#!/usr/bin/env python
"""F1' Step2(a) 乖離KPI: 基礎改良アーム(a) vs v10（層1の正）の行動一致率。

要件書 改訂版F1' §5 の一次指標を**層1の1変数アーム**へ適用したもの。Step1の
`analyze_s1_divergence.py` は層2の証明タグ（lethal/tiebreak）を数えたが、本アームは
層1そのものの改良なので「タグ」の定義が変わる:

  タグ = その決定で **EXW（特性型ex完封）の判定が成立していた** こと

つまり `exw_perm`（相手バトル場の特性/どうぐ/スタジアム由来の恒久免疫を静的解釈で
検出）または `exw_obs`（同一カードIDへ2回0ダメを実測した推定フォールバック）が
立っている決定でだけ、armはv10と違う手を選んでよい。**どちらも立っていないのに
違う手を選んだら、それは1変数の外へ漏れた変更＝バグ**（§2-2「タグなし乖離＝バグ」の
層1版）。

免疫判定は「エージェントの自己申告」ではなく、armモジュールが公開している
`_defense_rules` / `_prevent_applies`（詰み算術・攻撃選択と同じ判定器）から
**監査側で独立に再導出**する。§4「上流と下流で同じ物差し」を外側から検算するため。

  .venv/bin/python scripts/analyze_arm_a_divergence.py --games 100 \
      --out results/arm_a_divergence.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

ARM = "plan_probes/arm_a_exwall/rulebase_port"
V10 = "plan_probes/v10_candidate/rulebase_port"
POOL = str(ROOT / "configs/opponent_pool.yaml")
DEFAULT_OPPONENTS = ("bc_mega_kangaskhan", "bc_dudunsparce", "bc_archaludon",
                     "mega_lucario", "dragapult", "ionos", "mega_abomasnow",
                     "bc_marnies_grimmsnarl", "bc_rockets_mewtwo")


def load_rulebase(deck: str, sub: str, tag: str):
    """decks/<deck>/<sub>/rule_agent_*.py を独立モジュールとして読む。"""
    import importlib.util
    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    rb = ROOT / "decks" / deck / sub
    cands = sorted(rb.glob("rule_agent_*.py"))
    if not cands:
        raise FileNotFoundError(f"{rb}/rule_agent_*.py が見つかりません")
    old = os.getcwd()
    os.chdir(rb)          # rule_agent_*.py は cwd の deck.csv を読む
    try:
        spec = importlib.util.spec_from_file_location(f"_rb_{tag}", cands[0])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old)
    deck_ids = [int(x) for x in (rb / "deck.csv").read_text().split() if x.strip()][:60]
    return deck_ids, mod


class ImmunityAudit:
    """armの判定器を使って恒久免疫を**監査側で**再計算する（自己申告に依存しない）。"""

    def __init__(self, mod) -> None:
        self.m = mod
        self.ex_attackers = (mod.Hydrapple_ex, mod.Ogerpon_ex)

    def _perm_zero(self, attacker_id: int, target, stadium_id: int) -> bool:
        m = self.m
        acd = m.card_table.get(attacker_id)
        tcd = m.card_table.get(target.id)
        srcs = [(target.id, "self")]
        for tool in (getattr(target, "tools", None) or []):
            srcs.append((tool.id, "self"))
        if stadium_id:
            srcs.append((stadium_id, "stadium"))
        for cid, src in srcs:
            for rule in m._defense_rules(cid):
                if rule[0] != "prevent":
                    continue
                if src != "self" and "this Pok" in rule[-1]:
                    continue
                if m._prevent_applies(rule[2], rule[1], 400, False, acd, tcd, src):
                    return True
        return False

    def tag(self, obs_dict) -> str | None:
        """この決定で立っている免疫タグ（無ければ None＝乖離が許されない決定）。"""
        m = self.m
        obs = m.to_observation_class(obs_dict)
        state = obs.current
        if state is None:
            return None
        op = state.players[1 - state.yourIndex]
        act = op.active[0] if (op.active and op.active[0] is not None) else None
        if act is None:
            return None
        stadium_id = 0
        for card in state.stadium:
            stadium_id = card.id
        if all(self._perm_zero(a, act, stadium_id) for a in self.ex_attackers):
            return "exw_perm"
        if m._exw_zero_obs.get(int(act.id), 0) >= 2:
            return "exw_obs"
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="HydrappleV31")
    ap.add_argument("--games", type=int, default=100, help="相手ごとの試合数")
    ap.add_argument("--opponents", nargs="+", default=list(DEFAULT_OPPONENTS))
    ap.add_argument("--arm", default=ARM, help="候補側の rulebase ディレクトリ（decks/<deck>/ 配下）")
    ap.add_argument("--base", default=V10, help="基底側の rulebase ディレクトリ")
    ap.add_argument("--record-all", action="store_true",
                    help="全乖離を (相手,試合,文脈,手数) で記録する（アーム間の相互作用検証用）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    our_deck, arm_mod = load_rulebase(args.deck, args.arm, "arm")
    _, v10_mod = load_rulebase(args.deck, args.base, "base")
    audit = ImmunityAudit(arm_mod)

    dec = div = untag = 0
    by_tag = Counter()
    by_ctx_div = Counter()
    by_opp_div = Counter()
    samples: list[dict] = []
    all_div: list[dict] = []

    for opponent in args.opponents:
        opp_deck, opp_policy = load_any_opponent(opponent, pool_path=POOL,
                                                 history_events=96)
        for i in range(args.games):
            for pol in (opp_policy,):
                if hasattr(pol, "reset"):
                    pol.reset()
            side = i % 2
            game = PTCGGame(our_deck if side == 0 else opp_deck,
                            opp_deck if side == 0 else our_deck)
            obs = game.reset()
            steps = 0
            while not game.is_terminal() and steps < 20000:
                if obs.get("select") is None:
                    obs = game.step([])
                    steps += 1
                    continue
                if game.acting_player != side:
                    obs = game.step(opp_policy(obs))
                    steps += 1
                    continue
                # 我々の決定: armが実行し、v10は同じ観測を再投入されるだけ。
                # タグ判定は arm の agent() **より後**に行う。0ダメ実測カウンタは
                # agent() 冒頭のログ走査で更新されるため、先に読むと「2回目の0ダメが
                # 今回の観測で確定した決定」を取りこぼして偽のタグなし乖離になる
                a = arm_mod.agent(obs)
                tag = audit.tag(obs)
                b = v10_mod.agent(obs)
                dec += 1
                if tag:
                    by_tag[tag] += 1
                if list(a) != list(b):
                    div += 1
                    ctx = int((obs.get("select") or {}).get("context", -1))
                    by_ctx_div[str(ctx)] += 1
                    by_opp_div[opponent] += 1
                    if args.record_all:
                        all_div.append({"opponent": opponent, "game": i,
                                        "context": ctx, "steps": steps})
                    if tag is None:
                        untag += 1
                        if len(samples) < 30:
                            samples.append({"opponent": opponent, "game": i,
                                            "context": ctx, "arm": list(a),
                                            "v10": list(b), "steps": steps})
                obs = game.step(a)
                steps += 1
            game.finish()

    rate = (div / dec) if dec else 0.0
    out = {
        "base": args.base, "arm": args.arm,
        "opponents": args.opponents, "games_per_opponent": args.games,
        "decisions": dec, "diverge": div, "divergence_rate": round(rate, 5),
        "untagged": untag,
        "tagged_decisions": dict(by_tag),
        "diverge_by_context": dict(by_ctx_div),
        "diverge_by_opponent": dict(by_opp_div),
        "untagged_samples": samples,
        "all_divergences": all_div,
        "gate_untagged_zero": untag == 0,     # ハード条件（§2-2の層1版）
    }
    out["pass"] = bool(out["gate_untagged_zero"])
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("untagged_samples", "all_divergences")},
                     ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
