#!/usr/bin/env python
"""MB0b: 同アーキ（カミツオロチ/メガニウム＝草オーガポン核）提出のID特定。

on-disk のリプレイからデッキを抽出し、episode_agents.csv で提出IDへ帰属、
submissions.csv のμで足切り表を作る。混合BC親要件 MB1(2段階FT用コーパス)・
MB3(μ650足切り)の実体リストを出力する。

判定: デッキ60枚に カミツオロチex(150) または メガニウム(710) を含み、
かつ オーガポンみどりのめんex(96) を含む提出＝同アーキ。

使い方:
  .venv/bin/python scripts/identify_hydrapple_arch_subs.py \
      --out data/episodes/pokemon-tcg-ai-battle/hydrapple_arch_subs.json
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

BASE = Path("data/episodes/pokemon-tcg-ai-battle")
HYD, MEG, OGER = 150, 710, 96


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BASE / "hydrapple_arch_subs.json"))
    ap.add_argument("--max-check-per-sub", type=int, default=1,
                    help="提出ごとに何ファイルまでデッキ確認するか")
    args = ap.parse_args()

    # episode -> {index: submission}
    ep2sub: dict[str, dict[int, str]] = defaultdict(dict)
    with open(BASE / "meta/episode_agents.csv") as f:
        for row in csv.DictReader(f):
            if row["SubmissionId"]:
                ep2sub[row["EpisodeId"]][int(row["Index"])] = row["SubmissionId"]

    mu: dict[str, float] = {}
    n_eps: dict[str, int] = {}
    with open(BASE / "meta/submissions.csv") as f:
        for row in csv.DictReader(f):
            try:
                mu[row["SubmissionId"]] = float(row["FinalScore"])
                n_eps[row["SubmissionId"]] = int(row["Episodes"])
            except (ValueError, KeyError):
                pass

    checked: dict[str, bool] = {}      # sub -> is_hydrapple_arch
    check_count: dict[str, int] = defaultdict(int)
    builds: dict[str, list[int]] = {}

    raw = BASE / "raw"
    files = sorted(raw.glob("*.json"))
    print(f"scan {len(files)} files...")
    for i, p in enumerate(files):
        ep = p.stem
        subs_here = ep2sub.get(ep)
        if not subs_here:
            continue
        # 未判定の提出が絡むファイルだけパース
        need = [s for s in subs_here.values()
                if s not in checked and check_count[s] < args.max_check_per_sub]
        if not need:
            continue
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        steps = d.get("steps", [])
        decks: dict[int, list[int] | None] = {0: None, 1: None}
        for st in steps[:4]:
            for ag in (0, 1):
                a = st[ag].get("action") if ag < len(st) else None
                if a and len(a) == 60 and decks[ag] is None:
                    decks[ag] = a
        for ag, sub in subs_here.items():
            if sub in checked or decks.get(ag) is None:
                continue
            check_count[sub] += 1
            dk = decks[ag]
            is_arch = (OGER in dk) and (HYD in dk or MEG in dk)
            checked[sub] = is_arch
            if is_arch:
                builds[sub] = dk
        if i % 5000 == 0:
            print(f"  {i}/{len(files)} checked_subs={len(checked)}")

    rows = []
    for sub, ok in checked.items():
        if not ok:
            continue
        dk = builds[sub]
        rows.append({
            "submission": sub, "mu": mu.get(sub), "episodes_total": n_eps.get(sub),
            "has_hydrapple": HYD in dk, "has_meganium": MEG in dk,
        })
    rows.sort(key=lambda r: -(r["mu"] or 0))
    out = {"n_arch_subs": len(rows), "rows": rows}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n同アーキ提出 {len(rows)} 件 -> {args.out}")
    for r in rows:
        print(f"  sub={r['submission']} μ={r['mu']} 総試合={r['episodes_total']} "
              f"hyd={r['has_hydrapple']} meg={r['has_meganium']}")


if __name__ == "__main__":
    main()
