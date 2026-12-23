#!/usr/bin/env python
"""M3: 席ごとの「自分のレート」を推定し、デッキ近似度×レートで残存量の表を出す。

★ なぜ推定が要るか
日次データセットの `manifest.csv` は1試合につき `avg_score / min_score / sum_score`
しか持たない。2人ぶんの値は `{min, sum-min}` と分かるが、**どちらが自席かは書かれていない**。
`ListEpisodes`（submissionId が取れる内部API）は CAPTCHA で使えない。

★ 推定の考え方
あるチーム T の1日の試合を集めると、各試合のペアは `{T のレート, 相手のレート}`。
**T のレートは日内でゆっくりしか動かないのに対し、相手のレートは試合ごとにばらつく。**
よって全ペアに対して

    v* = argmin_v  Σ_i  min(|min_i - v|, |high_i - v|)

を解けば、v* が T のレートに収束する（1次元のロバスト当てはめ）。
残差の中央値を一緒に出し、**当てはまりが悪いチームは低信頼として印を付ける**。

検算: 承認7チームは LB の μ が既知なので、推定値と突き合わせて誤差を報告する。

出力: results/hydrapple_meta/m3_seat_ratings.json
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
OUT = REPO / "results" / "hydrapple_meta" / "m3_seat_ratings.json"


def fit_rating(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """pairs=[(min, high)] から自分のレートを1次元ロバスト当てはめ。"""
    cands = sorted({v for p in pairs for v in p})
    best, best_cost = None, None
    for v in cands:
        cost = sum(min(abs(a - v), abs(b - v)) for a, b in pairs)
        if best_cost is None or cost < best_cost:
            best, best_cost = v, cost
    resid = statistics.median(
        [min(abs(a - best), abs(b - best)) for a, b in pairs]) if pairs else 0.0
    return float(best), float(resid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-episodes", type=int, default=3,
                    help="この試合数未満のチーム/日はレート推定を信頼しない")
    args = ap.parse_args()

    scan = json.loads(SCAN.read_text())
    score: dict[int, dict] = {}
    for p in sorted(MANIFESTS.glob("*.csv")):
        with open(p) as f:
            for r in csv.DictReader(f):
                score[int(r["episode_id"])] = {
                    "min": float(r["min_score"]), "sum": float(r["sum_score"])}

    # 席に展開
    seats = []
    for h in scan["hits"]:
        sc = score.get(h["episode_id"])
        if not sc:
            continue
        lo = sc["min"]
        hi = round(sc["sum"] - sc["min"], 3)
        for i, ov in enumerate(h["overlaps"]):
            if ov <= 0:
                continue
            seats.append({"episode_id": h["episode_id"], "seat": i,
                          "team": h["teams"][i], "overlap": ov,
                          "day": h["day"], "lo": lo, "hi": hi})

    # (team, day) ごとに自分のレートを当てはめ
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for s in seats:
        groups[(s["team"], s["day"])].append(s)
    fits = {}
    for key, rows in groups.items():
        pairs = [(r["lo"], r["hi"]) for r in rows]
        v, resid = fit_rating(pairs)
        fits[key] = {"rating": v, "resid": resid, "n": len(rows)}
        for r in rows:
            r["own_rating"] = v
            r["rating_resid"] = resid
            r["rating_n"] = len(rows)
            # 相手側は自分に近い方を除いた残り
            r["opp_rating"] = (r["hi"] if abs(r["lo"] - v) <= abs(r["hi"] - v)
                               else r["lo"])

    # 検算: 承認7チームの LB μ と突き合わせる
    subs = json.loads((DECK_DIR / "data" / "submissions.json").read_text())
    check = []
    for s in subs:
        vals = [f["rating"] for (t, d), f in fits.items()
                if t == s["team"] and f["n"] >= args.min_episodes]
        if vals:
            med = statistics.median(vals)
            check.append({"team": s["team"], "lb_mu": s["score"],
                          "fit_median": round(med, 1),
                          "err": round(med - s["score"], 1), "days": len(vals)})

    # 閾値グリッド
    grid = []
    for ov in (50, 52, 55, 57, 60):
        for rt in (0, 900, 1000, 1050, 1100, 1150):
            hit = [s for s in seats
                   if s["overlap"] >= ov
                   and s.get("own_rating", 0) >= rt
                   and s.get("rating_n", 0) >= args.min_episodes]
            grid.append({
                "min_overlap": ov, "min_rating": rt, "seats": len(hit),
                "est_decisions": int(len(hit) * 72.8),
                "teams": len({s["team"] for s in hit}),
            })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "days": sorted(scan["days_done"]),
        "n_seats_any_overlap": len(seats),
        "min_episodes_for_rating": args.min_episodes,
        "lb_check": check,
        "grid": grid,
        "NOTE": ("own_rating は manifest の {min, sum-min} からの推定。"
                 "自席がどちらかは manifest に無いため、日内でレートがゆっくり動く"
                 "性質を使って1次元ロバスト当てはめで求めた。"),
    }, ensure_ascii=False, indent=1))

    print(f"走査日数 {len(scan['days_done'])} / 席（重なり>0）{len(seats):,}")
    print("\n=== 検算: 推定レート vs LBのμ（承認7チーム）===")
    for c in sorted(check, key=lambda x: -x["lb_mu"]):
        print(f"  {c['team'][:28]:<30} LB μ={c['lb_mu']:>7.1f} "
              f"推定={c['fit_median']:>7.1f} 誤差={c['err']:+6.1f} ({c['days']}日)")
    print(f"\n=== 残存量（重なり × 推定レート）===")
    print(f"{'重なり':>6}{'レート下限':>10}{'チーム':>7}{'席':>8}{'推定決定':>10}")
    for g in grid:
        if g["seats"]:
            print(f"{g['min_overlap']:>6}{g['min_rating']:>10}{g['teams']:>7}"
                  f"{g['seats']:>8,}{g['est_decisions']:>10,}")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
