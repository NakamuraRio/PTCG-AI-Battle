"""フェーズ3改【関門】: オラクルのレベル1検証（damage_now vs 実現ダメージ）。

指令 orders/C1.md REV:10。目標は一致率 ≈100%。不一致は**全件を機構分類**する
（可視デバフ / 観測限界 / 式漏れ）。レベル2/3 の本測定は関門通過後。
"""
from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

DATA = str(_HERE / "results/board_reading/battery_dataset")
OUT = _HERE / "results/board_reading"

OPT_ATTACK = 13
T_TURN_END, T_HP_CHANGE, T_ATTACK = 3, 16, 15


def _ev(pair, prefer):
    return pair[prefer] if pair[prefer] is not None else pair[1 - prefer]


def chosen_attack_id(dec: dict) -> int | None:
    opts = ((dec["obs"].get("select") or {}).get("option") or [])
    for i in dec.get("chosen") or []:
        if 0 <= i < len(opts) and int(opts[i].get("type", -1)) == OPT_ATTACK:
            a = opts[i].get("attackId")
            if a:
                return int(a)
    return None


def realized_hits(rec: dict, dec: dict) -> list[tuple[int, int]]:
    """この攻撃決定の直後に発生した (serial, ダメージ) の一覧（自ターン終了まで）。"""
    side = rec["meta"]["side"]
    tl = rec["timeline"]
    hits: list[tuple[int, int]] = []
    seen_attack = False
    for p in range(dec["pos"], len(tl)):
        ev = _ev(tl[p], prefer=side)
        if ev is None:
            continue
        t = int(ev.get("type", -1))
        if t == T_ATTACK:
            if seen_attack:
                break                      # 次の攻撃まで
            seen_attack = True
            continue
        if t == T_TURN_END and int(ev.get("playerIndex", -1)) == side:
            break
        if t == T_HP_CHANGE:
            v = int(ev.get("value", 0) or 0)
            if v < 0 and int(ev.get("playerIndex", -1)) != side:
                hits.append((int(ev.get("serial", -1)), -v))
    return hits


def main() -> None:
    from ptcg_rl.board_reading import battery
    from ptcg_rl.board_reading import lethal_oracle as LO
    from ptcg_rl.envs import sdk_adapter

    cards, attacks = sdk_adapter.card_table(), sdk_adapter.attack_table()
    files = battery.game_files(DATA)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(files)
    print(f"レベル1検証: {n}/{len(files)} 試合", flush=True)

    total = matched = obs_only_match = 0
    by_attack: dict[int, dict] = collections.defaultdict(
        lambda: {"n": 0, "match": 0, "diffs": []})
    mismatches: list[dict] = []
    skipped = collections.Counter()

    for gi, f in enumerate(files[:n]):
        rec = battery.load_game(f)
        side = rec["meta"]["side"]
        # 公開ログ由来の継続効果（相手が張った自己軽減）を決定位置まで再生する
        tracker = LO.SelfShieldTracker(side)
        fed = 0
        tl = rec["timeline"]
        for dec in rec["decisions"]:
            while fed < min(dec["pos"], len(tl)):
                tracker.feed(_ev(tl[fed], side))
                fed += 1
            aid = chosen_attack_id(dec)
            if aid is None:
                continue
            obs = dec["obs"]
            cur = obs.get("current") or {}
            if not cur or not (cur.get("players") or []):
                skipped["no_state"] += 1
                continue
            me = int(cur["yourIndex"])
            arr = cur["players"][me].get("active") or []
            attacker = arr[0] if arr else None
            if attacker is None:
                skipped["no_attacker"] += 1
                continue
            hits = realized_hits(rec, dec)
            if not hits:
                skipped["no_hp_change"] += 1     # 打点0技・外れ等
                continue
            # 主対象＝最大ダメージを受けた相手ポケモン
            serial, actual = max(hits, key=lambda x: x[1])
            # その serial のカードを盤面から引く
            op = cur["players"][1 - me]
            defender = None
            on_bench = False
            for p in (op.get("active") or []):
                if p and int(p.get("serial", -1)) == serial:
                    defender = p
            if defender is None:
                for p in (op.get("bench") or []):
                    if p and int(p.get("serial", -1)) == serial:
                        defender, on_bench = p, True
            if defender is None:
                skipped["target_not_on_board"] += 1
                continue

            shield = tracker.reduction_for(int(defender.get('serial', -1)))
            pred = LO.damage_against(aid, obs, defender, on_bench, shield=shield)
            pred_obs_only = LO.damage_against(aid, obs, defender, on_bench)
            total += 1
            ok = (pred == actual)
            obs_only_match += int(pred_obs_only == actual)
            matched += ok
            st = by_attack[aid]
            st["n"] += 1
            st["match"] += ok
            st["diffs"].append(actual - pred)
            if not ok and len(mismatches) < 4000:
                cd = cards.get(int(attacker.get("id", 0)))
                dd = cards.get(int(defender.get("id", 0)))
                mismatches.append({
                    "game": rec["meta"]["game_key"], "turn": dec["turn"],
                    "attack_id": aid,
                    "attack": attacks[aid].name if aid in attacks else "?",
                    "attacker": cd.name if cd else "?",
                    "defender": dd.name if dd else "?",
                    "defender_on_bench": on_bench,
                    "predicted": pred, "actual": actual, "diff": actual - pred,
                    "my_energy_total": sum(
                        len(p.get("energies") or []) for p in LO.my_mons(cur["players"][me])),
                    "eff_grass": LO.effective_grass_total(cur["players"][me]),
                    "meganium": LO.meganium_in_play(cur["players"][me]),
                    "opp_energies": len(defender.get("energies") or []),
                    "weakness_applies": bool(
                        dd is not None and cd is not None and dd.weakness is not None
                        and int(dd.weakness) == int(cd.energyType)),
                })
        if (gi + 1) % 200 == 0:
            print(f"  {gi+1}/{n} 試合  一致 {matched}/{total}", flush=True)

    # --- 不一致の機構分類 ---
    buckets = collections.Counter()
    for m in mismatches:
        d = m["diff"]
        if d == -20:
            buckets["観測限界: なきごえ等 -20 の可視デバフ"] += 1
        elif d < 0 and d % 30 == 0:
            buckets["式漏れ: 30の倍数ぶん過大（エネ数の数え方）"] += 1
        elif d > 0 and d % 30 == 0:
            buckets["式漏れ: 30の倍数ぶん過小（メガニウム倍化/特性の取りこぼし）"] += 1
        elif m["predicted"] * 2 == m["actual"]:
            buckets["式漏れ: 弱点×2 の未適用"] += 1
        elif m["actual"] * 2 == m["predicted"]:
            buckets["式漏れ: 弱点×2 の過剰適用"] += 1
        elif m["actual"] == 0:
            buckets["相手側の無効化（軽減/回避）"] += 1
        else:
            buckets["未分類"] += 1

    report = {
        "n_games": n,
        "level1": {
            "n_attacks_scored": total,
            "n_matched": matched,
            "match_rate": round(matched / total, 5) if total else None,
            "match_rate_obs_only": round(obs_only_match / total, 5) if total else None,
            "n_matched_obs_only": obs_only_match,
            "skipped": dict(skipped),
        },
        "per_attack": {
            str(a): {
                "name": attacks[a].name if a in attacks else "?",
                "n": v["n"], "match": v["match"],
                "match_rate": round(v["match"] / v["n"], 4) if v["n"] else None,
                "mean_diff": round(sum(v["diffs"]) / len(v["diffs"]), 2)
                if v["diffs"] else None,
            } for a, v in sorted(by_attack.items(), key=lambda kv: -kv[1]["n"])
        },
        "mismatch_mechanisms": dict(buckets.most_common()),
        "mismatch_examples": mismatches[:15],
    }
    p = OUT / "lethal_oracle_level1.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"\n一致率 {matched}/{total} = "
          f"{100*matched/total if total else 0:.2f}%")
    for k, v in buckets.most_common():
        print(f"  {k}: {v}")
    print(f"保存: {p}")


if __name__ == "__main__":
    main()
