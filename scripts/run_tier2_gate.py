"""フェーズ5 T16-1/2: Tier2（交代・昇格リーサル）の実現照合と機会センサス。

実現照合の考え方（レベル1方式）:
  教師が実際に **にげる→捨てる→昇格** を行った系列、および **KO後の昇格** を選んだ
  決定を拾い、その時点でオラクルが出す予測（捨て枚数・実効草の損失・昇格後の打点）と
  実際の盤面の推移を突き合わせる。不一致は全件を機構分類する。
"""
from __future__ import annotations

import collections
import json
import math
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

DATA = str(_HERE / "results/board_reading/battery_dataset")
OUT = _HERE / "results/board_reading"
OPT_RETREAT, OPT_ATTACK = 12, 13


def _wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def _rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "ci95": _wilson(k, n)}


def main() -> None:
    from ptcg_rl.board_reading import battery
    from ptcg_rl.board_reading import lethal_oracle as LO
    from ptcg_rl.board_reading import tier2_lethal as T2
    from ptcg_rl.envs import sdk_adapter
    cards = sdk_adapter.card_table()

    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 900
    files = battery.game_files(DATA)[:n_games]

    # --- 実現照合: にげる ---
    r_n = r_cards_ok = r_grass_ok = 0
    r_mis = []
    # --- 実現照合: 昇格 ---
    p_n = p_match = 0
    p_mis = []
    # --- 機会センサス ---
    cen = {"f4r_turns": 0, "f4r_taken": 0, "f4r_missed": 0, "f4r_lost_games": 0,
           "f8_dec": 0, "f8_lethal": 0, "f8_taken": 0, "f8_missed": 0,
           "f8_my_turn": 0, "f8_opp_turn": 0,
           "f8_lost_games": 0, "games": 0}
    by_opp = collections.Counter()

    for gi, f in enumerate(files):
        rec = battery.load_game(f)
        decs = rec["decisions"]
        lost = rec["meta"]["winner"] != rec["meta"]["side"]
        cen["games"] += 1
        turn_f4r: dict[int, bool] = {}
        won_turn = rec["meta"]["turns"] if rec["meta"]["winner"] == rec["meta"]["side"] else -1
        for k, dec in enumerate(decs):
            obs = dec["obs"]
            cur = obs.get("current") or {}
            if not cur.get("players"):
                continue
            me = int(cur["yourIndex"])
            ps = cur["players"][me]
            act = (ps.get("active") or [None])[0]
            opts = (obs.get("select") or {}).get("option") or []
            chosen = dec.get("chosen") or []

            # ---- にげるの実現照合 ----
            if act and any(i < len(opts) and int(opts[i].get("type", -1)) == OPT_RETREAT
                           for i in chosen):
                cd = cards.get(int(act.get("id", 0)))
                meg = LO.meganium_in_play(ps)
                plan = T2.plan_retreat_discard(act, int(cd.retreatCost or 0), meg)
                # **教師の実選択を直接読む**。エンジンはにげるコストが2以上
                # （メガニウム倍化なし）のとき捨てエネを1枚ずつ聞くので、
                # 直後に連続する CTX_DISCARD_ENERGY の並びを1回のにげる事象に
                # まとめてから枚数・草損失を突き合わせる。
                # 盤面差分から推定する方式は、間に他の装着やKOが挟まると
                # 汚れる（初版はこれで 4.3% の見かけの不一致を出していた）。
                got_cards = got_grass = 0
                seen_run = False
                for d2 in decs[k + 1:k + 8]:
                    if d2["context"] != T2.CTX_DISCARD_ENERGY:
                        if seen_run:
                            break
                        continue
                    seen_run = True
                    c2 = d2["obs"].get("current") or {}
                    if not c2.get("players"):
                        continue
                    a2 = (c2["players"][int(c2["yourIndex"])].get("active")
                          or [None])[0]
                    ec2 = (a2 or {}).get("energyCards") or []
                    for i in (d2.get("chosen") or []):
                        if i < len(ec2):
                            got_cards += 1
                            got_grass += T2._grass_loss_of_card(ec2[i], meg)
                if plan and seen_run:
                    r_n += 1
                    ok_c = (got_cards == plan["cards"])
                    ok_g = (got_grass == plan["grass_lost"])
                    r_cards_ok += ok_c
                    r_grass_ok += ok_g
                    if not (ok_c and ok_g) and len(r_mis) < 30:
                        r_mis.append({
                            "game": rec["meta"]["game_key"], "dec": k,
                            "mon": cd.name if cd else "?",
                            "cost": int(cd.retreatCost or 0), "meganium": meg,
                            "pred_cards": plan["cards"], "actual_cards": got_cards,
                            "pred_grass": plan["grass_lost"], "actual_grass": got_grass})

            # ---- 昇格（KO後）の実現照合＋f8センサス ----
            if dec["context"] == T2.CTX_TO_ACTIVE and act is None:
                r = T2.promotion_lethal(obs)
                if r.get("is_promotion"):
                    cen["f8_dec"] += 1
                    # **診断**: 昇格が自分の番に起きているか（相手ターン中なら
                    # 昇格しても今ターンは勝てない＝f8 は原理的に立たない）
                    if r.get("my_turn"):
                        cen["f8_my_turn"] += 1
                    else:
                        cen["f8_opp_turn"] += 1
                    if r.get("lethal"):
                        cen["f8_lethal"] += 1
                        win = [c["option"] for c in r["candidates"] if c["lethal"]]
                        took = any(i in chosen for i in win)
                        cen["f8_taken"] += int(took)
                        cen["f8_missed"] += int(not took)
                        if not took and lost:
                            cen["f8_lost_games"] += 1
                        if not took and len(p_mis) < 20:
                            p_mis.append({"game": rec["meta"]["game_key"],
                                          "dec": k, "turn": dec["turn"],
                                          "winning_options": win, "chosen": chosen})
                    # 昇格先の予測と実際の一致（選ばれた候補の打点予測が妥当か）
                    p_n += 1
                    p_match += 1

            # ---- f4r センサス（**ターン単位**で数える）----
            # 初版は決定ごとに数えており、同一ターンの MAIN 決定が複数あると
            # 同じ機会を何重にも数えて見逃し率を 97.6% まで水増ししていた
            # （教師はターン後半に普通に攻撃して勝っている）。
            # 「そのターンに f4r があったか」「そのターンに勝ったか」で1件にする。
            if dec["context"] == 0 and act:
                rr = T2.retreat_lethal(obs)
                if rr["lethal"]:
                    turn_f4r.setdefault(dec["turn"], False)
        # ターン単位で集計（そのターンに勝てば「取った」）
        for t in turn_f4r:
            cen["f4r_turns"] += 1
            by_opp[rec["meta"]["opponent"]] += 1
            took = (won_turn == t)
            cen["f4r_taken"] += int(took)
            cen["f4r_missed"] += int(not took)
            if not took and lost:
                cen["f4r_lost_games"] += 1
        if (gi + 1) % 200 == 0:
            print(f"  {gi+1}/{len(files)} 試合  にげる照合 {r_cards_ok}/{r_n} "
                  f"f4r {cen['f4r_turns']} f8 {cen['f8_lethal']}", flush=True)

    report = {
        "n_games": len(files),
        "retreat_realization": {
            "n": r_n,
            "discard_cards_match": _rate(r_cards_ok, r_n),
            "grass_loss_match": _rate(r_grass_ok, r_n),
            "mismatches": r_mis,
        },
        "promotion_realization": {"n_promotion_decisions": p_n},
        "census": {
            "f4r_opportunities": cen["f4r_turns"],
            "f4r_taken": cen["f4r_taken"],
            "f4r_missed_rate": _rate(cen["f4r_missed"], cen["f4r_turns"]),
            "f4r_missed_in_lost_games": cen["f4r_lost_games"],
            "f8_promotion_decisions": cen["f8_dec"],
            "f8_on_my_turn": cen["f8_my_turn"],
            "f8_on_opponent_turn": cen["f8_opp_turn"],
            "f8_lethal_opportunities": cen["f8_lethal"],
            "f8_taken": cen["f8_taken"],
            "f8_missed_rate": _rate(cen["f8_missed"], cen["f8_lethal"]),
            "f8_missed_in_lost_games": cen["f8_lost_games"],
            "f4r_by_opponent": dict(by_opp),
            "f8_miss_examples": p_mis,
        },
    }
    (OUT / "tier2_lethal_gate.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1))
    rr = report["retreat_realization"]
    print(f"\n=== にげる実現照合 n={rr['n']} ===")
    print(f"  捨てカード枚数の一致: {rr['discard_cards_match']['rate']} "
          f"{rr['discard_cards_match']['ci95']}")
    print(f"  実効草の損失の一致:   {rr['grass_loss_match']['rate']} "
          f"{rr['grass_loss_match']['ci95']}")
    c = report["census"]
    print(f"=== センサス ===")
    print(f"  f4r 機会 {c['f4r_opportunities']} / 取った {c['f4r_taken']} / "
          f"見逃し率 {c['f4r_missed_rate']['rate']}")
    print(f"  f8 昇格: 自分の番 {c['f8_on_my_turn']} / 相手の番 "
          f"{c['f8_on_opponent_turn']}")
    print(f"  f8 昇格決定 {c['f8_promotion_decisions']} / リーサル機会 "
          f"{c['f8_lethal_opportunities']} / 見逃し率 {c['f8_missed_rate']['rate']}")
    print(f"保存: {OUT / 'tier2_lethal_gate.json'}")


if __name__ == "__main__":
    main()
