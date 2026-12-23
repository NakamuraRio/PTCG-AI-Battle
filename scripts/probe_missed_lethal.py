#!/usr/bin/env python
"""リーサル見逃しの機構特定プローブ（Phase A深掘り）.

analyze_v31_decisions.py と同じ検出をしつつ、リーサル検出ターンの
「その後の全select・選んだ行動・ターン終了時の相手active HP・サイド変化」を
トレースして、見逃しの正体（リトリートループ/攻撃不発/エンジン効果/検出偽陽性）を
確定する。

使い方:
  .venv/bin/python scripts/probe_missed_lethal.py --opponent bc_dudunsparce --games 80
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

BOSS = 1182
SYRUP, MYRIAD, SOLAR_BEAM, PUSH_DOWN, CRUEL = 195, 120, 1028, 1027, 183
EX_IMMUNE = {345, 158, 207, 330}


def g_entries(p) -> int:
    n = 0
    for e in (p.get("energies") or []):
        try:
            if int(e) == 1:
                n += 1
        except (TypeError, ValueError):
            pass
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent", default="bc_dudunsparce")
    ap.add_argument("--games", type=int, default=80)
    ap.add_argument("--deck", default="HydrappleV31")
    ap.add_argument("--rulebase-dir", default="rulebase_port")
    ap.add_argument("--max-traces", type=int, default=8)
    args = ap.parse_args()

    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    from cg.api import OptionType, SelectContext, all_card_data
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    sys.path.insert(0, str(_HERE / "scripts"))
    from analyze_v31_decisions import _load_rulebase

    cardname = {c.cardId: c.name for c in all_card_data()}
    cardinfo = {}
    for c in all_card_data():
        cardinfo[c.cardId] = (
            3 if getattr(c, "megaEx", False) else 2 if getattr(c, "ex", False) else 1,
            getattr(c, "weakness", 0) or 0,
        )

    my_deck, my_policy = _load_rulebase(args.deck, args.rulebase_dir)
    MAIN = int(SelectContext.MAIN)
    OT_PLAY, OT_ATTACK = int(OptionType.PLAY), int(OptionType.ATTACK)

    def weak2(cid, dmg):
        return dmg * 2 if cardinfo.get(cid, (1, 0))[1] == 1 else dmg

    traces_shown = 0
    missed = converted = lethal_turns = 0

    for g in range(args.games):
        opp_deck, opp_policy = load_any_opponent(
            args.opponent, pool_path="configs/opponent_pool.yaml")
        if hasattr(opp_policy, "reset"):
            opp_policy.reset()
        side = g % 2
        game = PTCGGame(my_deck if side == 0 else opp_deck,
                        opp_deck if side == 0 else my_deck)
        obs = game.reset()
        steps = 0
        cur_turn = -1
        t_lethal = None
        t_trace = []
        t_prize_start = 6

        def opt_desc(o, me, cur):
            t = o.get("type")
            d = {"t": t}
            if o.get("attackId"):
                d["atk"] = o["attackId"]
            if t == OT_PLAY and o.get("index") is not None:
                hand = me.get("hand") or []
                if o["index"] < len(hand) and hand[o["index"]]:
                    d["card"] = hand[o["index"]].get("id")
            return d

        def close_turn(prize_now, won_now):
            nonlocal t_lethal, t_trace, missed, converted, lethal_turns, traces_shown
            if t_lethal is not None:
                lethal_turns += 1
                if won_now:
                    converted += 1
                else:
                    missed += 1
                    if traces_shown < args.max_traces:
                        traces_shown += 1
                        print(f"\n===== MISSED game={g} side={side} {json.dumps(t_lethal, ensure_ascii=False)}")
                        for line in t_trace:
                            print("   ", line)
                        print(f"    prize: {t_prize_start} -> {prize_now}")
            t_lethal = None
            t_trace = []

        while not game.is_terminal() and steps < 20000:
            if obs.get("select") is None:
                obs = game.step([])
                steps += 1
                continue
            cur = obs["current"]
            if game.acting_player != side:
                obs = game.step(opp_policy(obs))
                steps += 1
                continue

            sel = obs["select"]
            me = cur["players"][cur["yourIndex"]]
            op = cur["players"][1 - cur["yourIndex"]]
            my_prize_left = len(me.get("prize") or [])
            turn = cur["turn"]
            if turn != cur_turn:
                close_turn(my_prize_left, False)
                cur_turn = turn
                t_prize_start = my_prize_left

            opts = sel.get("option") or []
            hand = me.get("hand") or []

            if sel.get("context") == MAIN and t_lethal is None:
                my_mons = [p for p in (me.get("active") or []) if p] + \
                          [p for p in (me.get("bench") or []) if p]
                atk_ids = {o.get("attackId") for o in opts
                           if o.get("type") == OT_ATTACK and o.get("attackId")}
                opp_active = next((p for p in (op.get("active") or []) if p), None)
                grass_all = sum(g_entries(p) for p in my_mons)
                syrup_dmg = 30 + 30 * grass_all
                if opp_active is not None:
                    cid = opp_active.get("id", 0)
                    hp = opp_active.get("hp", 999)
                    pv = cardinfo.get(cid, (1, 0))[0]
                    found = None
                    if SYRUP in atk_ids and cid not in EX_IMMUNE \
                            and weak2(cid, syrup_dmg) >= hp and pv >= my_prize_left:
                        found = ("direct_syrup", weak2(cid, syrup_dmg))
                    elif MYRIAD in atk_ids and cid not in EX_IMMUNE:
                        mine = next((p for p in (me.get("active") or []) if p), None)
                        dm = 30 + 30 * (len((mine or {}).get("energies") or [])
                                        + len(opp_active.get("energies") or []))
                        if weak2(cid, dm) >= hp and pv >= my_prize_left:
                            found = ("direct_myriad", weak2(cid, dm))
                    if found:
                        t_lethal = {"kind": found[0], "turn": turn,
                                    "prize_left": my_prize_left, "dmg": found[1],
                                    "hp": hp, "target": cid,
                                    "target_name": cardname.get(cid)}

            out = my_policy(obs)

            if t_lethal is not None:
                opp_active = next((p for p in (op.get("active") or []) if p), None)
                chosen = [opt_desc(opts[i], me, cur) for i in out if i < len(opts)]
                t_trace.append(
                    f"turn={turn} ctx={sel.get('context')} eff="
                    f"{(sel.get('effect') or {}).get('id') if sel.get('effect') else None} "
                    f"oppActive={None if opp_active is None else (opp_active.get('id'), opp_active.get('hp'))} "
                    f"chosen={chosen}")

            obs = game.step(out)
            steps += 1

        won = game.winner() == side
        last_me = None
        try:
            last_me = obs["current"]["players"][side]
        except Exception:
            pass
        close_turn(len((last_me or {}).get("prize") or []), won)

    print(f"\n==== {args.opponent}: lethal_turns={lethal_turns} converted={converted} missed={missed}")


if __name__ == "__main__":
    main()
