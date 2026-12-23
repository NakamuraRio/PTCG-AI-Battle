#!/usr/bin/env python
"""M3 / G1-1c: 日次データセットの走査結果 → 変換用の台帳＋母集団レポート。

`m3_daily_datasets.py` が作った `daily_scan.json`（席と重なり）に、
日次 `manifest.csv` の **avg_score / min_score** を join して、
「誰がどれだけ・どのレート帯で同型を打っているか」を実データで出す。

★ 席の同定は重なりのみ（submissionId は取れない）。したがって単位は**チーム**であり、
  **提出ではない**。同じチームでも提出が違えば強さが違う（G0 で実証済み）ので、
  この差は G1 報告に明記する。

出力:
  decks/HydrappleMeta/data/episode_index_daily.json   （変換用・親承認の7チーム）
  results/hydrapple_meta/m3_g1_population.json        （母集団レポート・全チーム）
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DECK_DIR = REPO / "decks" / "HydrappleMeta"
SCAN = DECK_DIR / "data" / "daily_scan.json"
MANIFESTS = DECK_DIR / "data" / "manifests"
INDEX_OUT = DECK_DIR / "data" / "episode_index_daily.json"
POP_OUT = REPO / "results" / "hydrapple_meta" / "m3_g1_population.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-overlap", type=int, default=50)
    ap.add_argument("--teams", default="approved7",
                    help="approved7（親の Q-B=(1)）または all")
    args = ap.parse_args()

    scan = json.loads(SCAN.read_text())
    subs = json.loads((DECK_DIR / "data" / "submissions.json").read_text())
    approved = {s["team"]: s for s in subs}

    # manifest join: episode_id -> (avg, min, sum, size)
    score: dict[int, dict] = {}
    for p in sorted(MANIFESTS.glob("*.csv")):
        with open(p) as f:
            for r in csv.DictReader(f):
                score[int(r["episode_id"])] = {
                    "avg": float(r["avg_score"]), "min": float(r["min_score"]),
                    "sum": float(r["sum_score"]), "day": p.stem}

    # 席に展開
    seats: list[dict] = []
    for h in scan["hits"]:
        eid = h["episode_id"]
        sc = score.get(eid)
        for i, ov in enumerate(h["overlaps"]):
            if ov >= args.min_overlap:
                seats.append({
                    "episode_id": eid, "seat": i, "team": h["teams"][i],
                    "overlap": ov, "day": h["day"],
                    "ep_avg": sc["avg"] if sc else None,
                    "ep_min": sc["min"] if sc else None,
                    # 対戦相手2人のスコアは {min, sum-min}。どちらが自席かは
                    # manifest からは決まらないので**両方を候補として残す**。
                    "ep_other": (round(sc["sum"] - sc["min"], 3) if sc else None),
                })

    by_team: dict[str, list[dict]] = defaultdict(list)
    for s in seats:
        by_team[s["team"]].append(s)

    pop = []
    for team, rows in sorted(by_team.items(), key=lambda kv: -len(kv[1])):
        avgs = [r["ep_avg"] for r in rows if r["ep_avg"] is not None]
        mins = [r["ep_min"] for r in rows if r["ep_min"] is not None]
        hi = [r["ep_other"] for r in rows if r["ep_other"] is not None]
        pop.append({
            "team": team, "seats": len(rows),
            "days": len({r["day"] for r in rows}),
            "overlaps": dict(Counter(r["overlap"] for r in rows).most_common()),
            "ep_avg_median": round(statistics.median(avgs), 1) if avgs else None,
            "ep_min_median": round(statistics.median(mins), 1) if mins else None,
            "ep_high_median": round(statistics.median(hi), 1) if hi else None,
            "in_approved7": team in approved,
            "lb_rank": approved[team]["rank"] if team in approved else None,
            "lb_mu": approved[team]["score"] if team in approved else None,
        })

    POP_OUT.parent.mkdir(parents=True, exist_ok=True)
    POP_OUT.write_text(json.dumps({
        "min_overlap": args.min_overlap,
        "days": sorted(scan["days_done"]),
        "total_episodes": len(scan["hits"]),
        "total_seats": len(seats),
        "NOTE": ("席の同定は重なりのみ。単位は**チーム**であり提出ではない。"
                 "ep_avg/ep_min は manifest.csv の値（その試合の2エージェントの"
                 "平均/最小レート）。ep_high = sum - min。どちらが自席かは"
                 "manifest だけでは決まらない。"),
        "population": pop,
    }, ensure_ascii=False, indent=1))

    # 変換用台帳
    keep = approved if args.teams == "approved7" else {t: None for t in by_team}
    state = {"submissions": {}, "SOURCE": "daily public datasets (m3_daily_datasets.py)",
             "CAVEAT": ("submissionId が取れないため単位はチーム。"
                        "親の Q-B=(1)「現行LB7提出のみ」の最も近い実装として"
                        "**承認7チームの席**を採用した。提出単位ではない点は報告に明記する。")}
    for team, rows in by_team.items():
        if team not in keep:
            continue
        meta = approved.get(team)
        state["submissions"][str(meta["submission_id"]) if meta else team] = {
            "team": team,
            "rank": meta["rank"] if meta else 999,
            "mu": meta["score"] if meta else 0.0,
            "episodes_expected": meta["episodes"] if meta else len(rows),
            "seats": [{"episode_id": r["episode_id"], "seat": r["seat"],
                       "reward": None} for r in rows],
        }
    INDEX_OUT.write_text(json.dumps(state, ensure_ascii=False, indent=1))

    print(f"== 母集団（重なり>={args.min_overlap}・{len(scan['days_done'])}日）")
    print(f"   {len(scan['hits'])} 試合 / {len(seats)} 席 / {len(by_team)} チーム\n")
    print(f"   {'チーム':<34}{'席':>5} {'日':>3} {'ep_avg中央':>10} {'ep_high中央':>11}  承認7")
    for r in pop:
        mark = f"◎{r['lb_rank']}位" if r["in_approved7"] else ""
        print(f"   {r['team'][:32]:<34}{r['seats']:>5} {r['days']:>3} "
              f"{str(r['ep_avg_median']):>10} {str(r['ep_high_median']):>11}  {mark}")
    n7 = sum(r["seats"] for r in pop if r["in_approved7"])
    print(f"\n   承認7チーム合計: {n7} 席 / それ以外: {len(seats)-n7} 席")
    print(f"   台帳 -> {INDEX_OUT}")
    print(f"   母集団 -> {POP_OUT}")


if __name__ == "__main__":
    main()
