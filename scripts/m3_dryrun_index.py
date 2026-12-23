#!/usr/bin/env python
"""M3 / G1: **本収集を待たずにパイプラインを通し検証する**ための暫定台帳。

`ListEpisodes` がレート制限で待たされている間に、G0 で見つけた
「既にローカルにある 45席（代表構築と重なり>=50）」だけで
変換 → 学習 → 一致率 → soft ラベル → 恒等テスト を一巡させ、実装の穴を先に潰す。

★ この台帳は **submission_id を持たない**（API を叩いていないため）。
  席の同定は**デッキの重なりだけ**で行う＝ kaihara 方式そのもの。
  本番（`episode_index.json`）は submissionId で席を決め、重なりで検査する二重化なので、
  **本台帳で得た数値を G1 の報告値として引用してはならない**（あくまで smoke test）。

出力: decks/HydrappleMeta/data/episode_index_dryrun.json（`m3_convert_meta.py` と同じ形）
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
DECK_DIR = REPO / "decks" / "HydrappleMeta"
OUT = DECK_DIR / "data" / "episode_index_dryrun.json"
MIN_OVERLAP = 50
_REF: Counter | None = None


def ref_deck() -> Counter:
    global _REF
    if _REF is None:
        _REF = Counter(int(x) for x in (DECK_DIR / "deck.csv").read_text().split())
    return _REF


def probe(path: str) -> list[dict]:
    from ptcg_rl.data.episode_convert import episode_meta
    try:
        with open(path, encoding="utf-8") as f:
            ep = json.load(f)
        meta = episode_meta(ep)
    except Exception:
        return []
    ref = ref_deck()
    out = []
    for i in (0, 1):
        d = meta.decks[i]
        ov = 0 if d is None else sum((Counter(int(c) for c in d) & ref).values())
        if ov >= MIN_OVERLAP:
            out.append({"episode_id": meta.episode_id, "seat": i,
                        "team": meta.teams[i], "overlap": ov, "path": path})
    return out


def main() -> None:
    matched = json.loads(
        (REPO / "results" / "hydrapple_meta" / "m3_g0_matched_files.json").read_text())
    files = sorted({p for v in matched.values() for p in v})
    subs = json.loads((DECK_DIR / "data" / "submissions.json").read_text())
    meta_by_team = {s["team"]: s for s in subs}

    hits: list[dict] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for rows in ex.map(probe, files, chunksize=16):
            hits.extend(rows)

    by_team: dict[str, list[dict]] = defaultdict(list)
    for h in hits:
        if h["team"] in meta_by_team:
            by_team[h["team"]].append(h)

    state = {"submissions": {}, "DRYRUN_NOTE": (
        "ListEpisodes を叩かずデッキの重なりだけで作った暫定台帳。"
        "submission_id は負値のダミー。**この台帳での数値は G1 の報告値ではない**。")}
    for team, rows in by_team.items():
        s = meta_by_team[team]
        state["submissions"][str(-int(s["submission_id"]))] = {
            "team": team, "rank": s["rank"], "mu": s["score"],
            "episodes_expected": s["episodes"],
            "seats": [{"episode_id": r["episode_id"], "seat": r["seat"],
                       "reward": None} for r in rows],
        }
    OUT.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    tot = sum(len(v["seats"]) for v in state["submissions"].values())
    print(f"暫定台帳: {len(state['submissions'])}チーム / 延べ {tot}席 → {OUT}")
    for k, v in sorted(state["submissions"].items(), key=lambda kv: kv[1]["rank"]):
        print(f"  {v['rank']:>3}位 {len(v['seats']):>3}席 {v['team']}")


if __name__ == "__main__":
    main()
