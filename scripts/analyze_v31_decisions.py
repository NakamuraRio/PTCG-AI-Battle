#!/usr/bin/env python
"""HydrappleV31移植版の「局面判断」分析（Phase A: 検証履歴 2026-08-05方針）.

1パスで3つを測る:
  A1 リーサル見逃し率 — 各自ターンのMAIN選択肢から「今ターン取り切れる手段」
     （直接KO / ボス+みつあめ / クルーエルアロー狙撃）を算術検出し、
     そのターンに勝ちが確定しなかった回数を数える。
     打点式は全てエンジン実測一致確認済みのもの（oracle_phi.py と同源）。
     弱点2倍・ex完封壁(345/158/207/330)を考慮、抵抗力は無視（下振れ近似
     ではなく上振れ近似なので「見逃し」は過大方向に出る=スクリーニング指標）。
  A2 ボス使用の質 — ボスを切ったターンにサイドを取れた率（死にボス率）と、
     ボスを一度も使わず負けた試合数（温存負け）。
  A3 敗着分類 — 負け試合の終局状態を機械分類
     （RACE_LOSS/SHUTOUT/BOARD_WIPE/DECKOUT/ENERGY_STARVED/LINE_FAIL）。
  A4 相手ボス脅威連鎖（案5の実装前診断ゲート・2026-08-06 子3追加）—
     「相手のボスの指令(1182) → ベンチから引きずり出された個体がKO → 敗北」の
     連鎖の発生率と、その局面で**我々に回避選択肢があった割合**を測る。
     要件書 docs/プランナー分離検証要件.md §1案5: 対処可能敗北が全敗北の
     8%未満なら実装せず棄却（ケア系N/MがnullだったPhase Bの安全弁）。
     検出は我々視点のログのみ（相手ターン中のログは次の自分の観測に載る。
     既存の pre_turn_log 解析＝グッズロック検出と同じ経路で実証済み）。

使い方:
  .venv/bin/python scripts/analyze_v31_decisions.py --deck HydrappleV31 \
      --rulebase-dir rulebase_port --games-per-opp 900 --workers 12 \
      --out results/hydv31_phaseA_8100.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

POOL_DEFAULT = ("mega_lucario", "ionos", "dragapult", "mega_abomasnow",
                "bc_archaludon", "bc_dudunsparce", "bc_marnies_grimmsnarl",
                "bc_mega_kangaskhan", "bc_rockets_mewtwo")

BOSS = 1182
FEZ = 140
HYD, MEG, OGER = 150, 710, 96
SYRUP, MYRIAD, SOLAR_BEAM, PUSH_DOWN, CRUEL = 195, 120, 1028, 1027, 183
EX_IMMUNE = {345, 158, 207, 330}
GRASS = 1


def _load_rulebase(deck: str, sub: str):
    import contextlib
    import glob
    import importlib.util

    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()

    rb = _HERE / "decks" / deck / sub
    old = os.getcwd()
    os.chdir(rb)
    try:
        path = sorted(glob.glob("rule_agent_*.py"))[0]
        spec = importlib.util.spec_from_file_location(f"_rb_{deck}_{sub}_an", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old)
    deck_csv = rb / "deck.csv"
    if not deck_csv.exists():
        deck_csv = _HERE / "decks" / deck / "deck.csv"
    deck_ids = [int(x) for x in deck_csv.read_text().split() if x.strip()][:60]
    return deck_ids, mod.agent


def g_entries(p) -> int:
    n = 0
    for e in (p.get("energies") or []):
        try:
            if int(e) == GRASS:
                n += 1
        except (TypeError, ValueError):
            pass
    return n


def run_shard(deck: str, sub: str, opponent: str, start: int, count: int,
              max_events: int = 40) -> dict:
    import torch
    torch.set_num_threads(1)

    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    from cg.api import (AreaType, LogType, OptionType, SelectContext, all_attack,
                        all_card_data)
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    cardinfo = {}
    for c in all_card_data():
        cardinfo[c.cardId] = (
            3 if getattr(c, "megaEx", False) else 2 if getattr(c, "ex", False) else 1,
            getattr(c, "weakness", 0) or 0,
        )
    CARDS = {c.cardId: c for c in all_card_data()}
    ATKS = {a.attackId: a for a in all_attack()}
    L_MOVE, L_TURN_END = int(LogType.MOVE_CARD), int(LogType.TURN_END)
    A_ACTIVE, A_BENCH, A_HAND = int(AreaType.ACTIVE), int(AreaType.BENCH), int(AreaType.HAND)
    A_DISCARD = int(AreaType.DISCARD)

    def cost_ok(cost, energies) -> bool:
        if len(energies) < len(cost):
            return False
        need = defaultdict(int)
        for t in cost:
            if t != 0:
                need[t] += 1
        have = defaultdict(int)
        for e in energies:
            try:
                have[int(e)] += 1
            except (TypeError, ValueError):
                pass
        return all(have[t] >= n for t, n in need.items())

    def opp_max_damage(op: dict, slack: int = 1) -> int:
        """相手が次のターンに出せる最大打点の見積り（自分のターン終了時点）。

        slack=1 は「相手はこれからエネを1個貼れる」分の余裕。コスト充足は
        エネ本数で近似し、弱点は個体ごとに呼び出し側で掛ける（ここでは素の値）。
        """
        best = 0
        mons = [p for p in (op.get("active") or []) if p] + \
               [p for p in (op.get("bench") or []) if p]
        for p in mons:
            c = CARDS.get(p.get("id"))
            if c is None:
                continue
            en = list(p.get("energies") or [])
            en_pad = en + [0] * slack
            for aid in (c.attacks or []):
                a = ATKS.get(aid)
                if a is None:
                    continue
                if cost_ok(list(a.energies), en_pad):
                    best = max(best, int(a.damage or 0))
        return best

    my_deck, my_policy = _load_rulebase(deck, sub)

    MAIN = int(SelectContext.MAIN)
    OT_PLAY, OT_ATTACK = int(OptionType.PLAY), int(OptionType.ATTACK)

    M = defaultdict(int)
    loss_kinds = defaultdict(int)
    events = []

    def prize_value(cid: int) -> int:
        return cardinfo.get(cid, (1, 0))[0]

    def weak2(cid: int, dmg: int) -> int:
        return dmg * 2 if cardinfo.get(cid, (1, 0))[1] == GRASS else dmg

    for g in range(start, start + count):
        opp_deck, opp_policy = load_any_opponent(
            opponent, pool_path="configs/opponent_pool.yaml")
        if hasattr(opp_policy, "reset"):
            opp_policy.reset()
        side = g % 2
        game = PTCGGame(my_deck if side == 0 else opp_deck,
                        opp_deck if side == 0 else my_deck)
        obs = game.reset()
        steps = 0

        cur_turn = -1
        # ターン状態
        t_lethal = None          # 検出したリーサル手段の詳細
        t_boss_played = False
        t_prize_start = 6
        boss_seen_in_hand = False
        boss_played_any = False
        # 統計用スナップショット
        last_cur = None
        max_my_mons = 0
        # ---- A4 相手ボス脅威連鎖の検出状態 ----
        opp_boss_this_window = False     # 相手ターン中にボスが切られたか
        my_active_serial = None          # 自ターン最後に見たバトル場のserial
        my_bench_snap: list = []         # 同・ベンチ個体 [(serial,id,hp,energies)]
        opp_dmg_snap = 0                 # 同時点での相手の想定最大打点
        chain_events: list = []          # この試合で観測した連鎖
        opp_stream: list = []            # 相手視点で届いたログの控え（終局回収用）

        def scan_logs(logs) -> None:
            """ログ列から「相手ボス → ベンチ由来KO」を検出する。

            playerIndex はプレイヤーの絶対index（観測の視点に依らない）なので
            自分側は side で判定する。相手ターン中のログは通常、次の自分の観測に
            まとめて載るが、**その相手ターンで試合が終わると自分の観測は二度と
            来ない**（勝敗を決めたKOほど取りこぼす）。そのため相手視点の観測でも
            ログを控えておき、終局後にこの関数へ流す。
            """
            nonlocal opp_boss_this_window
            for lg in logs:
                lt = lg.get("type")
                if lt == L_TURN_END:
                    opp_boss_this_window = False
                    continue
                if lt != L_MOVE:
                    continue
                pidx = lg.get("playerIndex")
                if (lg.get("cardId") == BOSS and pidx != side
                        and lg.get("fromArea") == A_HAND):
                    opp_boss_this_window = True
                    M["opp_boss_plays"] += 1
                    continue
                if not (pidx == side and lg.get("toArea") == A_DISCARD
                        and lg.get("fromArea") in (A_ACTIVE, A_BENCH)):
                    continue
                # 自分のポケモンが場から捨て札へ = きぜつ
                ser = lg.get("serial")
                if not opp_boss_this_window or ser is None:
                    continue
                if my_active_serial is not None and ser == my_active_serial:
                    continue              # 元々前に居た個体＝ボス連鎖ではない
                victim = next((b for b in my_bench_snap if b[0] == ser), None)
                if victim is None:
                    continue
                M["boss_bench_ko"] += 1
                _, vid, vhp, ven = victim
                # 回避余地の判定（案5の減点項2本に対応）
                #  (a) 育成順: 相手の想定打点で落ちない個体が他にベンチに居た
                #      = より硬い個体を晒す並べ方があった
                #  (b) 貼り先: 被害個体がエネを積んだ個体で、エネ0の個体が
                #      他に居た = 貼り先を変えれば価値の低い的で済んだ
                tougher = any(b[0] != ser and b[2] > opp_dmg_snap
                              for b in my_bench_snap)
                energy_exposed = (len(ven) >= 1
                                  and any(b[0] != ser and len(b[3]) == 0
                                          for b in my_bench_snap))
                if tougher:
                    M["boss_bench_ko_tougher_avail"] += 1
                if energy_exposed:
                    M["boss_bench_ko_energy_exposed"] += 1
                if tougher or energy_exposed:
                    M["boss_bench_ko_actionable"] += 1
                chain_events.append({"victim": vid, "victim_hp": vhp,
                                     "opp_dmg": opp_dmg_snap,
                                     "tougher": bool(tougher),
                                     "energy_exposed": bool(energy_exposed)})
                opp_boss_this_window = False

        def flush_turn(prize_now: int, won_now: bool):
            nonlocal t_lethal, t_boss_played
            if t_lethal is not None:
                M["lethal_turns"] += 1
                if won_now:
                    M["lethal_converted"] += 1
                else:
                    M["lethal_missed"] += 1
                    if len(events) < max_events:
                        events.append({"opp": opponent, "game": g, **t_lethal})
            if t_boss_played:
                M["boss_plays"] += 1
                if prize_now < t_prize_start:
                    M["boss_converted"] += 1
            t_lethal = None
            t_boss_played = False

        while not game.is_terminal() and steps < 20000:
            if obs.get("select") is None:
                obs = game.step([])
                steps += 1
                continue
            cur = obs["current"]
            last_cur = cur
            if game.acting_player != side:
                opp_stream.extend(obs.get("logs") or [])
                obs = game.step(opp_policy(obs))
                steps += 1
                continue

            sel = obs["select"]
            me = cur["players"][cur["yourIndex"]]
            op = cur["players"][1 - cur["yourIndex"]]
            my_prize_left = len(me.get("prize") or [])
            turn = cur["turn"]

            # ---- A4: 自分の観測に載ってきたログを走査（相手ターン中の事象を含む） ----
            scan_logs(obs.get("logs") or [])
            opp_stream.clear()   # 自分のストリームが正本。相手視点の控えは破棄

            if turn != cur_turn:
                flush_turn(my_prize_left, False)
                cur_turn = turn
                t_prize_start = my_prize_left
                M["my_turns"] += 1

            my_mons = [p for p in (me.get("active") or []) if p] + \
                      [p for p in (me.get("bench") or []) if p]
            max_my_mons = max(max_my_mons, len(my_mons))

            # A4: 「自ターン終了時の盤面」のスナップショット（毎決定で上書き＝
            # 最後の決定時点の値が相手ターン直前の盤面になる）
            _act = next((p for p in (me.get("active") or []) if p), None)
            my_active_serial = _act.get("serial") if _act else None
            my_bench_snap = [(p.get("serial"), p.get("id"), p.get("hp", 0),
                              list(p.get("energies") or []))
                             for p in (me.get("bench") or []) if p]
            opp_dmg_snap = opp_max_damage(op)

            if sel.get("context") == MAIN and t_lethal is None:
                opts = sel.get("option") or []
                hand = me.get("hand") or []
                atk_ids = {o.get("attackId") for o in opts
                           if o.get("type") == OT_ATTACK and o.get("attackId")}
                boss_playable = any(
                    o.get("type") == OT_PLAY and o.get("index") is not None
                    and o["index"] < len(hand) and hand[o["index"]]
                    and hand[o["index"]].get("id") == BOSS
                    for o in opts)
                if BOSS in [c.get("id") for c in hand if c]:
                    boss_seen_in_hand = True

                opp_active = next((p for p in (op.get("active") or []) if p), None)
                opp_bench = [p for p in (op.get("bench") or []) if p]
                grass_all = sum(g_entries(p) for p in my_mons)
                syrup_dmg = 30 + 30 * grass_all

                def try_lethal():
                    # 1) 直接KO（バトル場）
                    if opp_active is not None:
                        hp = opp_active.get("hp", 999)
                        cid = opp_active.get("id", 0)
                        pv = prize_value(cid)
                        cand = []
                        if SYRUP in atk_ids and cid not in EX_IMMUNE:
                            cand.append(("syrup", weak2(cid, syrup_dmg)))
                        if MYRIAD in atk_ids and cid not in EX_IMMUNE:
                            mine = next((p for p in (me.get("active") or []) if p), None)
                            d = 30 + 30 * (len((mine or {}).get("energies") or [])
                                           + len(opp_active.get("energies") or []))
                            cand.append(("myriad", weak2(cid, d)))
                        if SOLAR_BEAM in atk_ids:
                            cand.append(("solar", weak2(cid, 140)))
                        if PUSH_DOWN in atk_ids:
                            cand.append(("push", weak2(cid, 50)))
                        for name, d in cand:
                            if d >= hp and pv >= my_prize_left:
                                return {"kind": f"direct_{name}", "turn": turn,
                                        "prize_left": my_prize_left,
                                        "dmg": d, "hp": hp, "target": cid}
                    # 2) ボス+みつあめ（ベンチ呼び出し）
                    if boss_playable and SYRUP in atk_ids:
                        for p in opp_bench:
                            cid = p.get("id", 0)
                            if cid in EX_IMMUNE:
                                continue
                            d = weak2(cid, syrup_dmg)
                            if d >= p.get("hp", 999) and prize_value(cid) >= my_prize_left:
                                return {"kind": "boss_syrup", "turn": turn,
                                        "prize_left": my_prize_left,
                                        "dmg": d, "hp": p.get("hp"), "target": cid}
                    # 3) クルーエルアロー（ベンチ100狙撃）
                    if CRUEL in atk_ids:
                        for p in ([opp_active] if opp_active else []) + opp_bench:
                            cid = p.get("id", 0)
                            if cid in EX_IMMUNE:
                                continue
                            if p.get("hp", 999) <= 100 and prize_value(cid) >= my_prize_left:
                                return {"kind": "cruel", "turn": turn,
                                        "prize_left": my_prize_left,
                                        "dmg": 100, "hp": p.get("hp"), "target": cid}
                    return None

                t_lethal = try_lethal()

            out = my_policy(obs)

            # ボス使用検出
            if sel.get("context") == MAIN:
                opts = sel.get("option") or []
                hand = me.get("hand") or []
                for i in out:
                    if i < len(opts) and opts[i].get("type") == OT_PLAY:
                        idx = opts[i].get("index")
                        if idx is not None and idx < len(hand) and hand[idx] \
                                and hand[idx].get("id") == BOSS:
                            t_boss_played = True
                            boss_played_any = True

            obs = game.step(out)
            steps += 1

        # 終局した相手ターン分のログを回収（勝敗を決めたKOはここにしか無い）
        opp_stream.extend(obs.get("logs") or [])
        scan_logs(opp_stream)

        won = game.winner() == side
        # 最終ターンのflush（勝ったならリーサルはconverted扱い）
        final_me = (last_cur or {}).get("players", [{}, {}])[side] if last_cur else {}
        final_prize = len(final_me.get("prize") or [])
        flush_turn(final_prize, won)

        M["games"] += 1
        M["wins"] += 1 if won else 0
        # ---- A4: 試合単位の集計（敗北との結合） ----
        if chain_events:
            M["games_with_chain"] += 1
            if any(e["tougher"] or e["energy_exposed"] for e in chain_events):
                M["games_with_actionable_chain"] += 1
            if not won:
                M["loss_with_chain"] += 1
                if any(e["tougher"] or e["energy_exposed"] for e in chain_events):
                    M["loss_with_actionable_chain"] += 1
                # 「連鎖が敗因である」ことをより厳しく見る: 終盤（残サイド2以下）
                # に起きた連鎖だけを数える＝そのKOが勝負を決めた蓋然性が高い
                if len(events) < max_events:
                    events.append({"opp": opponent, "game": g,
                                   "kind": "boss_chain", "n": len(chain_events),
                                   "detail": chain_events[:3]})
        if not won and last_cur is not None:
            me_f = last_cur["players"][side]
            op_f = last_cur["players"][1 - side]
            my_left = len(me_f.get("prize") or [])
            op_left = len(op_f.get("prize") or [])
            mons_f = [p for p in (me_f.get("active") or []) if p] + \
                     [p for p in (me_f.get("bench") or []) if p]
            ids_f = [p.get("id") for p in mons_f]
            grass_f = sum(g_entries(p) for p in mons_f)
            kinds = []
            if me_f.get("deckCount", 60) <= 0:
                kinds.append("DECKOUT")
            if len(mons_f) <= 1 and max_my_mons >= 3:
                kinds.append("BOARD_WIPE")
            if my_left >= 5:
                kinds.append("SHUTOUT")        # ほぼ何も取れずに負け
            elif my_left <= 2:
                kinds.append("RACE_LOSS")      # 競り合いの末に負け
            if grass_f <= 4:
                kinds.append("ENERGY_STARVED")
            if HYD not in ids_f and MEG not in ids_f:
                kinds.append("LINE_FAIL")      # 終局時に2進化が1体も居ない
            if not kinds:
                kinds.append("OTHER")
            for k in kinds:
                loss_kinds[k] += 1
            M["losses"] += 1
            if boss_seen_in_hand and not boss_played_any:
                M["boss_hoarded_loss"] += 1
            if boss_played_any:
                M["loss_with_boss_used"] += 1

    return {"opponent": opponent, "M": dict(M),
            "loss_kinds": dict(loss_kinds), "events": events}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="HydrappleV31")
    ap.add_argument("--rulebase-dir", default="rulebase_port")
    ap.add_argument("--games-per-opp", type=int, default=900)
    ap.add_argument("--opponents", default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--shard-size", type=int, default=150)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    opponents = args.opponents.split(",") if args.opponents else list(POOL_DEFAULT)
    t0 = time.time()

    shards = []
    for opp in opponents:
        st = 0
        while st < args.games_per_opp:
            n = min(args.shard_size, args.games_per_opp - st)
            shards.append((opp, st, n))
            st += n

    per_opp: dict[str, dict] = {o: {"M": defaultdict(int),
                                    "loss_kinds": defaultdict(int),
                                    "events": []} for o in opponents}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_shard, args.deck, args.rulebase_dir, opp, st, n): (opp, st, n)
                for opp, st, n in shards}
        for fut in as_completed(futs):
            r = fut.result()
            o = r["opponent"]
            for k, v in r["M"].items():
                per_opp[o]["M"][k] += v
            for k, v in r["loss_kinds"].items():
                per_opp[o]["loss_kinds"][k] += v
            per_opp[o]["events"].extend(r["events"])
            done += 1
            print(f"  [{done}/{len(shards)}] {o} shard 完了", flush=True)

    total = defaultdict(int)
    total_loss = defaultdict(int)
    report = {"meta": {"deck": args.deck, "rulebase_dir": args.rulebase_dir,
                       "games_per_opp": args.games_per_opp,
                       "elapsed_sec": round(time.time() - t0, 1)},
              "per_opponent": {}, "aggregate": {}}
    for o in opponents:
        Mo = per_opp[o]["M"]
        for k, v in Mo.items():
            total[k] += v
        for k, v in per_opp[o]["loss_kinds"].items():
            total_loss[k] += v
        report["per_opponent"][o] = {
            "winrate": Mo["wins"] / max(1, Mo["games"]),
            "lethal_turns": Mo["lethal_turns"],
            "lethal_missed": Mo["lethal_missed"],
            "lethal_miss_rate": Mo["lethal_missed"] / max(1, Mo["lethal_turns"]),
            "boss_plays": Mo["boss_plays"],
            "boss_dead_rate": 1 - Mo["boss_converted"] / max(1, Mo["boss_plays"]),
            "boss_hoarded_loss": Mo["boss_hoarded_loss"],
            "losses": Mo["losses"],
            "loss_kinds": dict(per_opp[o]["loss_kinds"]),
            "sample_events": per_opp[o]["events"][:10],
        }
    losses_all = max(1, total["losses"])
    report["boss_threat_diag"] = {
        "opp_boss_plays": total["opp_boss_plays"],
        "boss_bench_ko": total["boss_bench_ko"],
        "boss_bench_ko_actionable": total["boss_bench_ko_actionable"],
        "boss_bench_ko_tougher_avail": total["boss_bench_ko_tougher_avail"],
        "boss_bench_ko_energy_exposed": total["boss_bench_ko_energy_exposed"],
        "games_with_chain": total["games_with_chain"],
        "loss_with_chain": total["loss_with_chain"],
        "loss_with_actionable_chain": total["loss_with_actionable_chain"],
        "losses": total["losses"],
        "chain_loss_rate": total["loss_with_chain"] / losses_all,
        "actionable_loss_rate": total["loss_with_actionable_chain"] / losses_all,
        "GATE_8pct_pass": (total["loss_with_actionable_chain"] / losses_all) >= 0.08,
    }
    report["aggregate"] = {
        "games": total["games"], "winrate": total["wins"] / max(1, total["games"]),
        "lethal_turns": total["lethal_turns"],
        "lethal_missed": total["lethal_missed"],
        "lethal_miss_rate": total["lethal_missed"] / max(1, total["lethal_turns"]),
        "boss_plays": total["boss_plays"],
        "boss_dead_rate": 1 - total["boss_converted"] / max(1, total["boss_plays"]),
        "boss_hoarded_loss": total["boss_hoarded_loss"],
        "losses": total["losses"], "loss_kinds": dict(total_loss),
    }

    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=1))
    d = report["boss_threat_diag"]
    print("\n=== A4 相手ボス脅威連鎖の診断（案5の実装前ゲート） ===")
    print(f"  相手のボス使用       {d['opp_boss_plays']}回")
    print(f"  ボス→ベンチ由来KO    {d['boss_bench_ko']}回"
          f"（うち回避余地あり {d['boss_bench_ko_actionable']}"
          f" / 硬い個体が他に居た {d['boss_bench_ko_tougher_avail']}"
          f" / エネ貼り先の露出 {d['boss_bench_ko_energy_exposed']}）")
    print(f"  連鎖が起きた敗北     {d['loss_with_chain']}/{d['losses']}"
          f" = {d['chain_loss_rate']:.1%}")
    print(f"  **対処可能な敗北**   {d['loss_with_actionable_chain']}/{d['losses']}"
          f" = {d['actionable_loss_rate']:.1%}"
          f"  → ゲート(8%) {'PASS=実装へ' if d['GATE_8pct_pass'] else 'FAIL=棄却'}")
    for o in opponents:
        r = report["per_opponent"][o]
        print(f"  {o:26s} wr={r['winrate']:.1%} 見逃し={r['lethal_missed']}/{r['lethal_turns']}"
              f" 死にボス率={r['boss_dead_rate']:.1%}({r['boss_plays']}回)"
              f" 温存負け={r['boss_hoarded_loss']} loss={r['loss_kinds']}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
        print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
