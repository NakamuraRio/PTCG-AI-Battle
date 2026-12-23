#!/usr/bin/env python
"""M3 / G0: ローカルに既にある対象7チームの試合を全文パースし、
**席ごとの重なり枚数と実決定数**を測る（推定値 72.9決定/試合 を実測で置き換える）。

入力: results/hydrapple_meta/m3_g0_matched_files.json（m3_corpus_survey.py が出力）
出力: results/hydrapple_meta/m3_g0_local_decisions.json

判定は kaihara `imitation_from_replays.py` と同じ「カード多重集合の重なり枚数」。
決定数は凍結側 `episode_convert.iter_decisions` で数える（学習時と同じ定義）。
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

RES = REPO / "results" / "hydrapple_meta"
_REF: Counter | None = None


def ref_deck() -> Counter:
    global _REF
    if _REF is None:
        lines = (REPO / "decks" / "HydrappleMeta" / "deck.csv").read_text().split()
        _REF = Counter(int(x) for x in lines if x.strip())
    return _REF


def probe(path: str) -> dict | None:
    from ptcg_rl.data.episode_convert import episode_meta, iter_decisions
    try:
        with open(path, encoding="utf-8") as f:
            ep = json.load(f)
    except Exception as e:
        return {"path": path, "error": f"parse:{type(e).__name__}"}
    try:
        meta = episode_meta(ep)
    except Exception as e:
        return {"path": path, "error": f"meta:{type(e).__name__}"}
    ref = ref_deck()
    seats = []
    for i in (0, 1):
        deck = meta.decks[i]
        ov = 0 if deck is None else sum((Counter(int(c) for c in deck) & ref).values())
        try:
            n_dec = sum(1 for _ in iter_decisions(ep, i))
            bad = False
        except ValueError:
            n_dec, bad = 0, True
        seats.append({
            "seat": i, "team": meta.teams[i], "overlap": ov,
            "decisions": n_dec, "broken": bad,
            "won": bool(meta.won(i)),
        })
    return {"path": path, "episode_id": meta.episode_id, "seats": seats}


def main() -> None:
    matched = json.loads((RES / "m3_g0_matched_files.json").read_text())
    files = sorted({p for v in matched.values() for p in v})
    print(f"対象ファイル {len(files)} 本を全文パースします", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, r in enumerate(ex.map(probe, files, chunksize=16)):
            if r:
                rows.append(r)
            if (i + 1) % 500 == 0:
                print(f"  ...{i+1}/{len(files)}", flush=True)

    target_teams = {s["team"] for s in json.loads(
        (REPO / "decks" / "HydrappleMeta" / "data" / "submissions.json").read_text())}

    # 席単位に展開（対象チームが座っている席のみ）
    seat_rows = []
    for r in rows:
        if "seats" not in r:
            continue
        for s in r["seats"]:
            if s["team"] in target_teams:
                seat_rows.append({**s, "episode_id": r["episode_id"],
                                  "path": r["path"]})

    out: dict = {
        "n_files": len(files),
        "n_parsed": sum(1 for r in rows if "seats" in r),
        "n_parse_error": sum(1 for r in rows if "error" in r),
        "n_target_seats": len(seat_rows),
    }

    # 閾値ごとの実測残存量（試合＝席）
    thr = []
    for t in range(30, 61):
        hit = [s for s in seat_rows if s["overlap"] >= t and not s["broken"]]
        by_team = Counter(s["team"] for s in hit)
        thr.append({
            "min_overlap": t,
            "seats": len(hit),
            "decisions": sum(s["decisions"] for s in hit),
            "win_rate": round(sum(s["won"] for s in hit) / len(hit), 3) if hit else None,
            "by_team": dict(by_team),
        })
    out["by_threshold"] = thr

    # チーム別の重なり分布（同一チームでも提出により構築が違う）
    dist: dict[str, Counter] = defaultdict(Counter)
    for s in seat_rows:
        dist[s["team"]][s["overlap"]] += 1
    out["overlap_distribution_by_team"] = {
        k: dict(sorted(v.items(), reverse=True)) for k, v in dist.items()}

    out["broken_seats"] = sum(1 for s in seat_rows if s["broken"])
    dec = [s["decisions"] for s in seat_rows if s["overlap"] >= 50 and not s["broken"]]
    out["decisions_per_game_at_t50"] = {
        "n": len(dec),
        "mean": round(sum(dec) / len(dec), 2) if dec else None,
        "min": min(dec) if dec else None, "max": max(dec) if dec else None,
    }
    (RES / "m3_g0_local_decisions.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items()
                      if k != "by_threshold"}, ensure_ascii=False, indent=1))
    print("\n== 閾値ごとの実測（ローカル在庫のみ）==")
    for r in thr:
        if r["seats"]:
            print(f'  t={r["min_overlap"]:>2}: 席={r["seats"]:>4} 決定={r["decisions"]:>7,} '
                  f'勝率={r["win_rate"]} {r["by_team"]}')


if __name__ == "__main__":
    main()
