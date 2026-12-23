#!/usr/bin/env python
"""M3: **チーム名に依らず**「デッキ近似度 × 推定レート」で教師席を選ぶ台帳ビルダー。

ユーザー裁定（2026-08-15）:
  「デッキの種類が似ていれば palsystem/Coronel を混ぜてもいい」
  → 従来の U2（101位以下へ拡大しない・旧提出を混ぜない）を**上書き**する。
  選抜基準は **重なり枚数**（デッキが近いか）と **推定レート**（打ち筋の質）の2つだけ。

推定レートは `m3_seat_ratings.py` と同じ1次元ロバスト当てはめ
（manifest には自席がどちらか書かれていないため）。
`--min-rating-episodes` 未満の (チーム,日) は**レート不明として除外**する
（推定が当てにならない少数サンプルを「高レート」と誤認しないため）。

出力: decks/HydrappleMeta/data/episode_index_filtered.json
"""
from __future__ import annotations
import argparse, csv, json, statistics
from collections import Counter, defaultdict
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
D = REPO / "decks" / "HydrappleMeta" / "data"

ap = argparse.ArgumentParser()
ap.add_argument("--min-overlap", type=int, default=50)
ap.add_argument("--min-rating", type=float, default=1050.0)
ap.add_argument("--min-rating-episodes", type=int, default=3)
ap.add_argument("--out", default=str(D / "episode_index_filtered.json"))
a = ap.parse_args()

scan = json.loads((D / "daily_scan.json").read_text())
score = {}
for p in sorted((D / "manifests").glob("*.csv")):
    with open(p) as f:
        for r in csv.DictReader(f):
            score[int(r["episode_id"])] = (float(r["min_score"]), float(r["sum_score"]))

seats = []
for h in scan["hits"]:
    sc = score.get(h["episode_id"])
    if not sc: continue
    lo, hi = sc[0], round(sc[1] - sc[0], 3)
    for i, ov in enumerate(h["overlaps"]):
        if ov >= a.min_overlap:
            seats.append({"episode_id": h["episode_id"], "seat": i, "team": h["teams"][i],
                          "overlap": ov, "day": h["day"], "lo": lo, "hi": hi})

groups = defaultdict(list)
for s in seats: groups[(s["team"], s["day"])].append(s)
for key, rows in groups.items():
    pairs = [(r["lo"], r["hi"]) for r in rows]
    cands = sorted({v for p in pairs for v in p})
    best = min(cands, key=lambda v: sum(min(abs(x-v), abs(y-v)) for x, y in pairs))
    for r in rows:
        r["own_rating"] = best; r["rating_n"] = len(rows)

kept = [s for s in seats
        if s["rating_n"] >= a.min_rating_episodes and s["own_rating"] >= a.min_rating]
by_team = defaultdict(list)
for s in kept: by_team[s["team"]].append(s)

state = {"submissions": {}, "SOURCE": "daily public datasets / deck-overlap + rating filter",
         "FILTER": {"min_overlap": a.min_overlap, "min_rating": a.min_rating,
                    "min_rating_episodes": a.min_rating_episodes},
         "CAVEAT": ("チーム名では絞っていない。単位はチームだが選抜基準はデッキ近似度と推定レート。"
                    "推定レートは manifest の {min, sum-min} からの1次元ロバスト当てはめ。")}
for team, rows in by_team.items():
    rt = statistics.median([r["own_rating"] for r in rows])
    state["submissions"][team] = {
        "team": team, "rank": 999, "mu": round(rt, 1),
        "episodes_expected": len(rows),
        "seats": [{"episode_id": r["episode_id"], "seat": r["seat"], "reward": None} for r in rows]}
Path(a.out).write_text(json.dumps(state, ensure_ascii=False, indent=1))
print(f"重なり>={a.min_overlap} かつ 推定レート>={a.min_rating} (試合数>={a.min_rating_episodes})")
print(f"  → {len(by_team)}チーム / {len(kept):,}席 / 推定 {int(len(kept)*72.8):,} 決定")
for t, rows in sorted(by_team.items(), key=lambda kv: -len(kv[1]))[:18]:
    rt = statistics.median([r["own_rating"] for r in rows])
    ovs = Counter(r["overlap"] for r in rows)
    print(f"   {len(rows):>5}席 レート={rt:>7.1f} 重なり={dict(sorted(ovs.items(), reverse=True))} {t[:30]}")
print(f"-> {a.out}")
