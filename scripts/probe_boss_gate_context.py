#!/usr/bin/env python
"""ボスの指令(1182)PLAY の直後に来る決定の select.context / select.effect を実測で同定する。

実測結果(2026-08-09・教師48試合・ボスPLAY 34回):
  **34/34 が context=3 (SelectContext.SWITCH) ・ effect.id=1182**
  選択肢は全て type=CARD(3) / playerIndex = 1-yourIndex（相手側）/ minCount=maxCount=1
教師ルールベースは SWITCH / TO_ACTIVE / SETUP_ACTIVE_POKEMON を同じ分岐で処理して
いるため、コードを読むだけでは TO_ACTIVE(4) と誤りうる。だから実測で決める。

親指示書 §3-A の注記「2 の SelectContext がどれかはコードから断定せず、実測で確定させること」。
教師ルールベースを @legacy9 の相手と数試合戦わせ、ボスPLAYを含む決定の**直後**の
決定を最大5件ぶん記録する。
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

_HERE = Path("/home/nakamura/PTCG-AI-Battle")
os.environ["PTCG_SDK_DIR"] = str(_HERE / "engine_seeded" / "sdk")
sys.path.insert(0, str(_HERE / "src"))

BOSS = 1182
OPT_PLAY = 7


def load_rb(rel: str):
    import importlib.util
    rb = _HERE / "decks" / rel
    cands = sorted(rb.glob("rule_agent_*.py"))
    old = os.getcwd()
    os.chdir(rb)
    try:
        s = importlib.util.spec_from_file_location(f"_probe_{rel.replace('/', '_')}", cands[0])
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
    finally:
        os.chdir(old)
    return mod


def main() -> None:
    from ptcg_rl.envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    deck = [int(x) for x in (_HERE / "decks" / "HydrapplePathA" / "deck.csv").read_text().split()][:60]
    teacher = load_rb("HydrapplePathA/rulebase")

    opponents = ["mega_lucario", "ionos", "dragapult", "bc_mega_kangaskhan",
                 "bc_rockets_mewtwo", "bc_archaludon"]
    after: list[dict] = []
    ctx_ctr: Counter = Counter()
    plays = 0
    games = 0
    for oi, opp_name in enumerate(opponents):
        opp_deck, opp_pol = load_any_opponent(
            opp_name, pool_path=str(_HERE / "configs/opponent_pool.yaml"))
        for gi in range(8):
            seed = 20260809 + oi * 100 + gi
            side = gi % 2
            if hasattr(opp_pol, "reset"):
                opp_pol.reset()
            game_mod.NEXT_SEED = seed
            g = PTCGGame(deck if side == 0 else opp_deck,
                         opp_deck if side == 0 else deck)
            obs = g.reset()
            game_mod.NEXT_SEED = None
            games += 1
            pending = 0
            steps = 0
            while not g.is_terminal() and steps < 20000:
                if obs.get("select") is None:
                    obs = g.step([]); steps += 1; continue
                p = g.acting_player
                if p == side:
                    sel = obs["select"]
                    act = teacher.agent(obs)
                    if pending > 0:
                        eff = sel.get("effect") or {}
                        opts = sel.get("option") or []
                        cur = obs.get("current") or {}
                        me = int(cur.get("yourIndex", side))
                        pidx = sorted({o.get("playerIndex") for o in opts})
                        rec = {
                            "offset": 6 - pending,
                            "context": int(sel.get("context", -1)),
                            "effect_id": int((eff or {}).get("id", 0) or 0),
                            "n_options": len(opts),
                            "minCount": sel.get("minCount"),
                            "maxCount": sel.get("maxCount"),
                            "opt_types": sorted({int(o.get("type", -1)) for o in opts}),
                            "opt_player_idx": [None if v is None else int(v) for v in pidx],
                            "my_index": me,
                        }
                        after.append(rec)
                        if rec["offset"] == 1:
                            ctx_ctr[(rec["context"], rec["effect_id"])] += 1
                        pending -= 1
                    # ボスPLAYを打ったか
                    cur = obs.get("current") or {}
                    players = cur.get("players") or []
                    me = int(cur.get("yourIndex", side))
                    hand = players[me].get("hand") or [] if 0 <= me < len(players) else []
                    opts = sel.get("option") or []
                    for i in act:
                        if not 0 <= int(i) < len(opts):
                            continue
                        o = opts[int(i)]
                        if int(o.get("type", 0)) != OPT_PLAY:
                            continue
                        hi_ = o.get("index")
                        if hi_ is None or not 0 <= int(hi_) < len(hand):
                            continue
                        c = hand[int(hi_)]
                        if c and int(c.get("id", 0) or 0) == BOSS:
                            plays += 1
                            pending = 5
                    obs = g.step(act)
                else:
                    obs = g.step(opp_pol(obs))
                steps += 1
            g.finish()

    print(f"games={games} boss_plays={plays}")
    print("\n--- ボスPLAY直後(offset=1)の (context, effect_id) 分布 ---")
    for (ctx, eff), n in ctx_ctr.most_common():
        print(f"  context={ctx:3d} effect_id={eff:5d}  x{n}")
    print("\n--- offset別 (context, effect_id) ---")
    by_off: Counter = Counter()
    for r in after:
        by_off[(r["offset"], r["context"], r["effect_id"])] += 1
    for (off, ctx, eff), n in sorted(by_off.items()):
        print(f"  offset={off} context={ctx:3d} effect={eff:5d} x{n}")
    print("\n--- offset=1 の代表レコード ---")
    for r in [x for x in after if x["offset"] == 1][:8]:
        print("  ", json.dumps(r, ensure_ascii=False))

    # effect_id==1182 が付く決定を、ボスPLAY直後に限らず全部数える（述語の網羅性確認）
    Path("results/eval/pathA_boss_gate_context_probe.json").write_text(
        json.dumps(after, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
