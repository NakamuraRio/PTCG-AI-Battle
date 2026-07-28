#!/usr/bin/env python
"""教師エピソードの DL 充足率を実ファイルで判定する（exit 0 = 充足）。

DL 完了の判定をログ文字列（"完了:"）に頼ると、再起動やストリーム分割で
判定を落とす。「承認提出の episode_id がどれだけ raw/ に存在するか」で
判定すれば、誰がどう分割してDLしても正しく判る。

  .venv/bin/python scripts/check_deck_dl.py \
      --submissions-file data/episodes/pokemon-tcg-ai-battle/top100_<slug>.json \
      --min-ratio 0.99
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deck_archetype_census import load_sub_episodes  # noqa: E402


def wanted_episode_ids(
    submissions_file: str | Path, base: Path, use_cache: bool = True
) -> list[int]:
    """承認提出が出場した EpisodeId 一覧（キャッシュ付き）。

    episode_agents.csv は 8.6M行/1GB あり、毎回パースすると 60秒ポーリングで
    CPU を焼き続ける（実測: 監視ループが11時間 load 3.5 を占有）。教師リストが
    変わらない限り結果は不変なので JSON にキャッシュする。
    """
    src = Path(submissions_file)
    cache = base / "subsets" / f"{src.stem}_epids.json"
    if use_cache and cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        return json.loads(cache.read_text())

    payload = json.loads(src.read_text())
    rows = payload[next(iter(payload))] if isinstance(payload, dict) else payload
    sids = {str(r["submission"]) for r in rows}
    eps = load_sub_episodes(base / "meta/episode_agents.csv", sids)
    want = sorted({e for ids in eps.values() for e in ids})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(want))
    return want


def coverage(
    submissions_file: str | Path, base: Path
) -> tuple[int, int]:
    want = wanted_episode_ids(submissions_file, base)
    raw = base / "raw"
    have = sum(1 for e in want if (raw / f"{e}.json").exists())
    return have, len(want)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions-file", required=True)
    ap.add_argument("--base", default="data/episodes/pokemon-tcg-ai-battle")
    ap.add_argument("--min-ratio", type=float, default=0.99)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    have, want = coverage(args.submissions_file, Path(args.base))
    ratio = have / want if want else 0.0
    if not args.quiet:
        print(f"{have}/{want} = {ratio:.1%}")
    sys.exit(0 if ratio >= args.min_ratio else 1)


if __name__ == "__main__":
    main()
