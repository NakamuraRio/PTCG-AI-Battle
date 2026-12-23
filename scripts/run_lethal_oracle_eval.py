"""フェーズ3改 本測定: レベル2/3 ＋ PathA教師のリーサル見逃しセンサス。

orders/C1.md REV:11（関門APPROVED）。prereg は
`results/prereg/2026-08-10_lethal-oracle.yaml`（LOCKED）。

レベル2: 自ターン開始時の決定的閉包 vs そのターンの実現打点
   - 点予測 = damage_turn()["point"]（閉包）／区間 = [min, max]
   - REV:11 裁定1: **ヒカリ閉包なし**と**あり**の両方を測って併記する
レベル3: k=2,3,4 ターン先の劣化曲線 ＋ 確定リーサルの的中
センサス: 確定リーサル存在時に教師が取らなかった率・負け試合での発生率・実行自壊率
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
sys.path.insert(0, str(_HERE / "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

DATA = str(_HERE / "results/board_reading/battery_dataset")
OUT = _HERE / "results/board_reading"

OPT_ATTACK, OPT_PLAY, OPT_RETREAT = 13, 7, 12
T_TURN_START, T_TURN_END, T_ATTACK, T_HP_CHANGE, T_RESULT = 2, 3, 15, 16, 23
CTX_MAIN = 0


def _wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def _rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "ci95": _wilson(k, n) if n else None}


def turn_index(rec: dict) -> list[tuple[int, int, int]]:
    """自分のターンごとの (turn番号, 開始pos, 終了pos) を返す。"""
    side = rec["meta"]["side"]
    tl = rec["timeline"]
    out, start, turn_no = [], None, 0
    for p, pair in enumerate(tl):
        ev = pair[side] if pair[side] is not None else pair[1 - side]
        if ev is None:
            continue
        t = int(ev.get("type", -1))
        pi = ev.get("playerIndex")
        if t == T_TURN_START and pi is not None and int(pi) == side:
            start, turn_no = p, turn_no + 1
        elif t == T_TURN_END and pi is not None and int(pi) == side and start is not None:
            out.append((turn_no, start, p))
            start = None
    if start is not None:
        # **決着ターンは TURN_END が出ないまま試合が終わる**。ここを落とすと
        # 「リーサルが実際に 存在した唯一のターン」が丸ごと欠測になる
        # （初版のバグ: センサスの確定リーサルが 0 件になった原因）。
        out.append((turn_no, start, len(tl) - 1))
    return out


def realized_turn_damage(rec: dict, lo: int, hi: int) -> int:
    """自ターン [lo,hi) 中に相手ポケモンへ与えた総ダメージ（最大の単発ではなく合計）。"""
    side = rec["meta"]["side"]
    tl = rec["timeline"]
    tot = 0
    for p in range(lo, min(hi + 1, len(tl))):
        ev = tl[p][side] if tl[p][side] is not None else tl[p][1 - side]
        if ev is None:
            continue
        if int(ev.get("type", -1)) == T_HP_CHANGE:
            v = int(ev.get("value", 0) or 0)
            pi = ev.get("playerIndex")
            if v < 0 and pi is not None and int(pi) != side:
                tot += -v
    return tot


def first_main_decision(rec: dict, lo: int, hi: int) -> dict | None:
    """そのターンで最初の MAIN 決定（＝ターン開始時の盤面に最も近い観測）。"""
    for dec in rec["decisions"]:
        if lo <= dec["pos"] <= hi and dec["context"] == CTX_MAIN:
            return dec
    return None


def teacher_attacked_in(rec: dict, lo: int, hi: int) -> bool:
    from run_lethal_oracle_gate import chosen_attack_id
    for dec in rec["decisions"]:
        if lo <= dec["pos"] <= hi and chosen_attack_id(dec) is not None:
            return True
    return False


def self_destruct_in(rec: dict, lo: int, hi: int, target_serial: int | None) -> str | None:
    """実行自壊: KO対象を自分で引っ込めた（にげる／不要なボスで入替）。"""
    for dec in rec["decisions"]:
        if not (lo <= dec["pos"] <= hi):
            continue
        opts = ((dec["obs"].get("select") or {}).get("option") or [])
        hand = ((dec["obs"].get("current") or {}).get("players")
                or [{}, {}])[int(dec["obs"]["current"]["yourIndex"])].get("hand") or []
        for i in (dec.get("chosen") or []):
            if not (0 <= i < len(opts)):
                continue
            o = opts[i]
            t = int(o.get("type", -1))
            if t == OPT_RETREAT:
                return "retreat"
            if t == OPT_PLAY:
                idx = o.get("index")
                if idx is not None and idx < len(hand) and hand[idx] \
                        and int(hand[idx].get("id", 0)) == 1182:
                    return "boss"
    return None


def main() -> None:
    from ptcg_rl.board_reading import battery
    from ptcg_rl.board_reading import lethal_oracle as LO
    from run_lethal_oracle_gate import _ev

    files = battery.game_files(DATA)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(files)
    use_hikari = os.environ.get("ORACLE_HIKARI", "0") == "1"
    print(f"レベル2/3＋センサス: {n}/{len(files)} 試合  ヒカリ閉包={use_hikari}",
          flush=True)

    # --- レベル2 ---
    l2 = {"n": 0, "exact": 0, "within30": 0, "covered": 0,
          "under": 0, "over": 0, "diffs": []}
    # --- レベル3 ---
    l3 = {k: {"n": 0, "exact": 0, "within30": 0, "covered": 0} for k in (2, 3, 4)}
    lethal_hits = {"n_certain": 0, "won_that_turn": 0, "koed_target": 0}
    # --- センサス ---
    cen = {"turns_with_certain": 0, "teacher_took": 0, "teacher_missed": 0,
           "missed_in_lost_games": 0, "certain_in_lost_games": 0,
           "self_destruct": collections.Counter(), "by_opponent": collections.Counter(),
           "missed_by_opponent": collections.Counter(),
           "games_with_any_miss": 0, "n_games": 0}
    examples = []

    for gi, f in enumerate(files[:n]):
        rec = battery.load_game(f)
        side = rec["meta"]["side"]
        opp = rec["meta"]["opponent"]
        lost = rec["meta"]["winner"] != side
        tl = rec["timeline"]
        turns = turn_index(rec)
        cen["n_games"] += 1
        game_missed = False

        tracker = LO.SelfShieldTracker(side)
        fed = 0
        for ti, (tno, lo, hi) in enumerate(turns):
            while fed < min(lo, len(tl)):
                tracker.feed(_ev(tl[fed], side))
                fed += 1
            dec = first_main_decision(rec, lo, hi)
            if dec is None:
                continue
            obs = dec["obs"]
            cur = obs.get("current") or {}
            if not cur or not (cur.get("players") or []):
                continue
            arr = cur["players"][int(cur["yourIndex"])].get("active") or []
            if not (arr and arr[0]):
                continue

            td = LO.damage_turn(obs, include_hikari=use_hikari)
            actual = realized_turn_damage(rec, lo, hi)
            if actual > 0:
                l2["n"] += 1
                d = actual - td["point"]
                l2["diffs"].append(d)
                l2["exact"] += int(d == 0)
                l2["within30"] += int(abs(d) <= 30)
                l2["covered"] += int(td["min"] <= actual <= td["max"])
                l2["under"] += int(d > 0)       # 予測が過小
                l2["over"] += int(d < 0)

                # レベル3: k ターン先
                for k in (2, 3, 4):
                    j = ti + k - 1
                    if j < len(turns):
                        a2 = realized_turn_damage(rec, turns[j][1], turns[j][2])
                        if a2 > 0:
                            s = l3[k]
                            s["n"] += 1
                            s["exact"] += int(a2 == td["point"])
                            s["within30"] += int(abs(a2 - td["point"]) <= 30)
                            s["covered"] += int(td["min"] <= a2 <= td["max"])

            # --- リーサル判定とセンサス ---
            r = LO.lethal(obs, shield_lookup=tracker.reduction_for)
            if r["certain_lethal"]:
                cen["turns_with_certain"] += 1
                cen["by_opponent"][opp] += 1
                lethal_hits["n_certain"] += 1
                took = teacher_attacked_in(rec, lo, hi)
                won_now = any(
                    int((_ev(tl[p], side) or {}).get("type", -1)) == T_RESULT
                    and int((_ev(tl[p], side) or {}).get("result", -1)) == side
                    for p in range(lo, min(hi + 2, len(tl))))
                lethal_hits["won_that_turn"] += int(won_now)
                if took and won_now:
                    cen["teacher_took"] += 1
                else:
                    cen["teacher_missed"] += 1
                    game_missed = True
                    cen["missed_by_opponent"][opp] += 1
                    if lost:
                        cen["missed_in_lost_games"] += 1
                    sd = self_destruct_in(
                        rec, lo, hi,
                        (r["best_route"] or {}).get("target_id"))
                    if sd:
                        cen["self_destruct"][sd] += 1
                    if len(examples) < 12:
                        examples.append({
                            "game": rec["meta"]["game_key"], "turn": tno,
                            "opponent": opp, "lost": lost,
                            "route": r["best_route"], "teacher_attacked": took,
                            "self_destruct": sd})
                if lost:
                    cen["certain_in_lost_games"] += 1
        if game_missed:
            cen["games_with_any_miss"] += 1
        if (gi + 1) % 200 == 0:
            print(f"  {gi+1}/{n}  L2 n={l2['n']} exact={l2['exact']}", flush=True)

    import numpy as np
    diffs = np.array(l2["diffs"]) if l2["diffs"] else np.zeros(0)
    report = {
        "n_games": n, "hikari_closure": use_hikari,
        "level2": {
            "n_turns": l2["n"],
            "exact": _rate(l2["exact"], l2["n"]),
            "within_30": _rate(l2["within30"], l2["n"]),
            "interval_coverage": _rate(l2["covered"], l2["n"]),
            "under_predicted": _rate(l2["under"], l2["n"]),
            "over_predicted": _rate(l2["over"], l2["n"]),
            "diff_percentiles": ({
                "p05": float(np.percentile(diffs, 5)),
                "p25": float(np.percentile(diffs, 25)),
                "median": float(np.median(diffs)),
                "p75": float(np.percentile(diffs, 75)),
                "p95": float(np.percentile(diffs, 95)),
                "mean": round(float(diffs.mean()), 2)} if len(diffs) else None),
        },
        "level3": {str(k): {"n": v["n"], "exact": _rate(v["exact"], v["n"]),
                            "within_30": _rate(v["within30"], v["n"]),
                            "interval_coverage": _rate(v["covered"], v["n"])}
                   for k, v in l3.items()},
        "lethal_hit": {
            "n_certain_turns": lethal_hits["n_certain"],
            "won_that_turn": _rate(lethal_hits["won_that_turn"],
                                   lethal_hits["n_certain"]),
        },
        "census": {
            "n_games": cen["n_games"],
            "turns_with_certain_lethal": cen["turns_with_certain"],
            "teacher_took": cen["teacher_took"],
            "teacher_missed_rate": _rate(cen["teacher_missed"],
                                         cen["turns_with_certain"]),
            "games_with_any_miss_rate": _rate(cen["games_with_any_miss"],
                                              cen["n_games"]),
            "miss_rate_in_lost_games": _rate(cen["missed_in_lost_games"],
                                             cen["certain_in_lost_games"]),
            "self_destruct": dict(cen["self_destruct"]),
            "self_destruct_rate": _rate(sum(cen["self_destruct"].values()),
                                        cen["teacher_missed"]),
            "by_opponent": dict(cen["by_opponent"]),
            "missed_by_opponent": dict(cen["missed_by_opponent"]),
        },
        "examples": examples,
    }
    tag = "hikari" if use_hikari else "base"
    p = OUT / f"lethal_oracle_l23_{tag}.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str))
    print(f"\n=== レベル2（{tag}）n={l2['n']} ===")
    print(f"  完全一致 {report['level2']['exact']['rate']} / ±30 "
          f"{report['level2']['within_30']['rate']} / 区間被覆 "
          f"{report['level2']['interval_coverage']['rate']}")
    print(f"  過小 {report['level2']['under_predicted']['rate']} / 過大 "
          f"{report['level2']['over_predicted']['rate']}")
    print(f"=== センサス: 確定リーサル {cen['turns_with_certain']}ターン / "
          f"見逃し率 {report['census']['teacher_missed_rate']['rate']}")
    print(f"保存: {p}")


if __name__ == "__main__":
    main()
