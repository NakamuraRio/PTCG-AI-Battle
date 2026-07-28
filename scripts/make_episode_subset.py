#!/usr/bin/env python
"""教師提出のエピソードだけを symlink で切り出す（変換の走査コスト削減）。

`convert_episodes.py` は `--episodes-dir` 内の全 JSON を開いてフィルタするため、
raw/ が数万件に育つとデッキ1本の変換で数十GBを無駄読みする。承認提出が出場した
エピソードだけを symlink した専用ディレクトリを渡せば、走査が教師分だけになる。

  .venv/bin/python scripts/make_episode_subset.py \
      --submissions-file data/episodes/pokemon-tcg-ai-battle/top100_<slug>.json \
      --out data/episodes/pokemon-tcg-ai-battle/subsets/<slug>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deck_archetype_census import load_sub_episodes  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="data/episodes/pokemon-tcg-ai-battle")
    args = ap.parse_args()

    base = Path(args.base)
    raw = (base / "raw").resolve()
    payload = json.loads(Path(args.submissions_file).read_text())
    rows = payload[next(iter(payload))] if isinstance(payload, dict) else payload
    sids = {str(r["submission"]) for r in rows}

    eps = load_sub_episodes(base / "meta/episode_agents.csv", sids)
    wanted = sorted({e for ids in eps.values() for e in ids})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    have = missing = 0
    for ep in wanted:
        src = raw / f"{ep}.json"
        if not src.exists():
            missing += 1
            continue
        link = out / f"{ep}.json"
        if not link.exists():
            os.symlink(src, link)
        have += 1
    print(
        f"[subset] {args.out}: 教師{len(sids)}提出 / 対象{len(wanted)}試合 / "
        f"on-disk {have} / 未DL {missing}"
    )


if __name__ == "__main__":
    main()
