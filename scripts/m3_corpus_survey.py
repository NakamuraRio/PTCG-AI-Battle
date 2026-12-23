#!/usr/bin/env python
"""M3 / G0: HydrappleMeta 教師コーパスの「閾値ごとの残存量」を実データで測る。

やること（対戦は一切しない。既存 JSON の読み取りのみ）:

1. **重なり閾値テーブル**: 代表構築（decks/HydrappleMeta/deck.csv）に対する
   カード多重集合の重なり枚数を、
     (a) 現行LB top100 の95提出（lb_decks_20260813.json）
     (b) 歴史コーパス 7010提出（archetype_census_full.json の fingerprint）
   の両方で計算し、閾値ごとに「何提出・何試合・何決定」残るかを出す。
   kaihara `imitation_from_replays.py --min-overlap` の移植。

2. **μ（LBスコア）閾値テーブル**: 上と直交させ、量と質のトレードを見える化する。

3. **ローカル在庫**: 対象7チームの試合が既にどれだけ手元にあるかを、
   エピソード JSON の先頭バイトから TeamNames だけ読んで数える（全文パースしない）。

出力: results/hydrapple_meta/m3_g0_survey.json
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EPI = REPO / "data" / "episodes" / "pokemon-tcg-ai-battle"
OUT = REPO / "results" / "hydrapple_meta" / "m3_g0_survey.json"

# TeamNames は info ブロックにあり、ファイル先頭 1KB 以内に出る（実測）。
TEAMS_RE = re.compile(rb'"TeamNames":\s*\[(.{0,300}?)\]', re.S)


def load_ref_deck() -> Counter:
    lines = (REPO / "decks" / "HydrappleMeta" / "deck.csv").read_text().split()
    deck = [int(x) for x in lines if x.strip()]
    assert len(deck) == 60, f"deck.csv が60枚でない: {len(deck)}"
    return Counter(deck)


def overlap(deck: list[int] | tuple[int, ...], ref: Counter) -> int:
    return sum((Counter(int(c) for c in deck) & ref).values())


def scan_head(path: str) -> tuple[str, list[str]]:
    """先頭 2KB だけ読んで TeamNames を取る。"""
    try:
        with open(path, "rb") as f:
            head = f.read(2048)
    except OSError:
        return path, []
    m = TEAMS_RE.search(head)
    if not m:
        return path, []
    try:
        return path, json.loads("[" + m.group(1).decode("utf-8") + "]")
    except Exception:
        return path, []


def main() -> None:
    ref = load_ref_deck()
    subs7 = json.loads((REPO / "decks" / "HydrappleMeta" / "data"
                        / "submissions.json").read_text())
    lb95 = json.loads((EPI / "lb_decks_20260813.json").read_text())
    census = json.loads((EPI / "archetype_census_full.json").read_text())

    result: dict = {"ref_deck_source": "decks/HydrappleMeta/deck.csv (構築1)"}

    # ---- 1. 対象7提出の重なり ---------------------------------------------
    rows7 = []
    for s in subs7:
        rows7.append({
            "rank": s["rank"], "team": s["team"], "mu": s["score"],
            "submission_id": s["submission_id"], "episodes": s["episodes"],
            "overlap_vs_ref": overlap(s["deck"], ref),
        })
    rows7.sort(key=lambda r: -r["mu"])
    result["target7"] = rows7

    # 7提出どうしの重なり行列（構築のばらつきの実体）
    result["pairwise7"] = [
        [overlap(a["deck"], Counter(int(c) for c in b["deck"])) for b in subs7]
        for a in subs7
    ]
    result["pairwise7_labels"] = [f'{s["rank"]}:{s["team"]}' for s in subs7]

    # ---- 2. 現行LB top100（95提出）を閾値で切る ---------------------------
    lb_rows = []
    for s in lb95:
        lb_rows.append({
            "rank": s["rank"], "team": s["team"], "mu": s["score"],
            "submission_id": s["submission_id"],
            "overlap_vs_ref": overlap(s["deck"], ref),
        })
    lb_rows.sort(key=lambda r: -r["overlap_vs_ref"])
    result["lb95_overlap_top20"] = lb_rows[:20]

    ep_by_sub = {str(s["submission_id"]): s["episodes"] for s in subs7}
    thr_table = []
    for t in range(40, 61):
        hit = [r for r in lb_rows if r["overlap_vs_ref"] >= t]
        eps = sum(ep_by_sub.get(str(r["submission_id"]), 0) for r in hit)
        known = sum(1 for r in hit if str(r["submission_id"]) in ep_by_sub)
        thr_table.append({
            "min_overlap": t, "n_submissions": len(hit),
            "n_in_target7": known,
            "episodes_known": eps,
            "teams": [f'{r["rank"]}:{r["team"]}({r["overlap_vs_ref"]})'
                      for r in hit],
        })
    result["lb95_by_threshold"] = thr_table

    # ---- 3. μ × 重なり の二次元表（対象7 のみ・試合数は実測値） ----------
    grid = []
    for t in (49, 52, 55, 57, 60):
        for mu in (0, 1050, 1070, 1090, 1100, 1150):
            hit = [r for r in rows7
                   if r["overlap_vs_ref"] >= t and r["mu"] >= mu]
            grid.append({
                "min_overlap": t, "min_mu": mu, "n_sub": len(hit),
                "episodes": sum(r["episodes"] for r in hit),
                "ranks": [r["rank"] for r in hit],
            })
    result["target7_grid"] = grid

    # ---- 4. 歴史コーパス（7010提出）を閾値で切る -------------------------
    didx = census["deck_index"]
    hist = []
    for s in census["submissions"]:
        fp = s.get("fingerprint")
        deck = didx.get(fp) if fp else None
        if not deck or len(deck) != 60:
            continue
        ov = overlap(deck, ref)
        if ov >= 40:
            hist.append({
                "submission": s["submission"], "team": s["team"],
                "mu": s["mu"], "episodes": s["episodes"],
                "avg_decisions": s.get("avg_decisions"),
                "overlap_vs_ref": ov, "archetype": s.get("archetype"),
            })
    hist.sort(key=lambda r: (-r["overlap_vs_ref"], -r["mu"]))
    hist_table = []
    for t in range(40, 61):
        hit = [r for r in hist if r["overlap_vs_ref"] >= t]
        for mu in (0, 600, 900, 1050, 1100):
            h2 = [r for r in hit if r["mu"] >= mu]
            if not h2 and mu > 0:
                continue
            dec = sum((r["avg_decisions"] or 72.9) * r["episodes"] for r in h2)
            hist_table.append({
                "min_overlap": t, "min_mu": mu, "n_sub": len(h2),
                "episodes": sum(r["episodes"] for r in h2),
                "est_decisions": int(dec),
            })
    result["historical_by_threshold"] = hist_table
    result["historical_top20"] = hist[:20]

    # ---- 5. ローカル在庫（対象7チームの試合が手元に何本あるか） -----------
    target_teams = {s["team"] for s in subs7}
    dirs = [EPI / "raw", EPI / "_topband_stage", EPI / "_hydrapple_arch_stage",
            EPI / "_palsystem_stage", EPI / "_hydrapple_coronel_stage",
            EPI / "_mimikyu_stage", EPI / "_gen2_teacher_stage",
            EPI / "_gen2_teacher_filtered"]
    files = []
    for d in dirs:
        if d.is_dir():
            files += [str(p) for p in d.glob("*.json")]
    inventory: Counter = Counter()
    matched_files: dict[str, list[str]] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for path, teams in ex.map(scan_head, files, chunksize=256):
            for tn in teams:
                if tn in target_teams:
                    inventory[tn] += 1
                    matched_files.setdefault(tn, []).append(path)
    result["local_inventory"] = {
        "n_files_scanned": len(files),
        "by_team": dict(inventory),
        "total_episode_seats": sum(inventory.values()),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    (OUT.parent / "m3_g0_matched_files.json").write_text(
        json.dumps(matched_files, ensure_ascii=False, indent=1))
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"wrote {OUT}")

    # 端末サマリ
    print("\n== 対象7提出（代表構築 = 構築1 との重なり）==")
    for r in rows7:
        print(f'  {r["rank"]:>3}位 μ={r["mu"]:>7.1f} 試合={r["episodes"]:>3} '
              f'overlap={r["overlap_vs_ref"]:>2}/60  {r["team"]}')
    print("\n== 現行LB95 を min_overlap で切る ==")
    for row in thr_table:
        if row["n_submissions"]:
            print(f'  t={row["min_overlap"]:>2}: {row["n_submissions"]:>2}提出 '
                  f'(うち対象7 {row["n_in_target7"]}) 試合={row["episodes_known"]}')
    print("\n== ローカル在庫 ==")
    for k, v in inventory.most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
