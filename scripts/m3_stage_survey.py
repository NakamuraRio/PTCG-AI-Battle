#!/usr/bin/env python
"""M3 / G0: 既存の Hydrapple 系ステージ済みエピソードが、代表構築（構築1）と
どれだけ重なるかを席単位で測る。**既にダウンロード済みで使える教師量**の実測。

対象: _palsystem_stage / _hydrapple_arch_stage / _hydrapple_coronel_stage
出力: results/hydrapple_meta/m3_g0_stage_survey.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
EPI = REPO / "data" / "episodes" / "pokemon-tcg-ai-battle"
RES = REPO / "results" / "hydrapple_meta"
_REF: Counter | None = None


def ref_deck() -> Counter:
    global _REF
    if _REF is None:
        _REF = Counter(int(x) for x in
                       (REPO / "decks" / "HydrappleMeta" / "deck.csv").read_text().split())
    return _REF


def probe(path: str) -> dict:
    from ptcg_rl.data.episode_convert import episode_meta, iter_decisions
    try:
        with open(path, encoding="utf-8") as f:
            ep = json.load(f)
        meta = episode_meta(ep)
    except Exception as e:
        return {"path": path, "error": type(e).__name__}
    ref = ref_deck()
    seats = []
    for i in (0, 1):
        d = meta.decks[i]
        ov = 0 if d is None else sum((Counter(int(c) for c in d) & ref).values())
        try:
            n = sum(1 for _ in iter_decisions(ep, i))
        except ValueError:
            n = -1
        seats.append({"seat": i, "team": meta.teams[i], "overlap": ov,
                      "decisions": n, "won": bool(meta.won(i))})
    return {"path": path, "episode_id": meta.episode_id, "seats": seats}


def main() -> None:
    out: dict = {}
    for name in ("_palsystem_stage", "_hydrapple_arch_stage",
                 "_hydrapple_coronel_stage"):
        d = EPI / name
        if not d.is_dir():
            continue
        files = [str(p) for p in sorted(d.glob("*.json"))]
        rows = []
        with ProcessPoolExecutor(max_workers=8) as ex:
            rows = [r for r in ex.map(probe, files, chunksize=8)]
        seats = [s for r in rows if "seats" in r for s in r["seats"]]
        thr = []
        for t in (40, 45, 49, 50, 52, 55, 57, 60):
            hit = [s for s in seats if s["overlap"] >= t and s["decisions"] > 0]
            thr.append({
                "min_overlap": t, "seats": len(hit),
                "decisions": sum(s["decisions"] for s in hit),
                "teams": dict(Counter(s["team"] for s in hit).most_common(8)),
            })
        dist: dict[str, Counter] = defaultdict(Counter)
        for s in seats:
            dist[s["team"]][s["overlap"]] += 1
        out[name] = {
            "n_files": len(files), "n_seats": len(seats),
            "by_threshold": thr,
            "top_overlap_teams": {
                k: dict(sorted(v.items(), reverse=True)[:4])
                for k, v in sorted(dist.items(),
                                   key=lambda kv: -max(kv[1]))[:12]},
        }
        print(f"== {name}: files={len(files)} ==")
        for r in thr:
            print(f'  t>={r["min_overlap"]:>2}: 席={r["seats"]:>4} '
                  f'決定={r["decisions"]:>7,} {r["teams"]}')
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "m3_g0_stage_survey.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
