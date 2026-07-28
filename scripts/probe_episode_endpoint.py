#!/usr/bin/env python
"""エピソードendpointが応答するかを1リクエストだけで判定（exit 0 = 取得可）。

429 規制の解除検知に使う。取り足し本体の中で長いバックオフを回すと
1エピソードに数時間かかり検知が遅れるので、**軽い単発プローブ**を定期的に
打って、解除された瞬間に本収集へ移る形にする。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_deck_dl import wanted_episode_ids  # noqa: E402

URL = "https://www.kaggleusercontent.com/episodes/{episode_id}.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/episodes/pokemon-tcg-ai-battle")
    ap.add_argument("--save", action="store_true",
                    help="200 が返ったらそのエピソードを保存して無駄打ちを避ける")
    args = ap.parse_args()

    base = Path(args.base)
    raw = base / "raw"
    target = None
    for spec in json.loads((base / "pool_deck_specs.json").read_text()):
        for ep in wanted_episode_ids(spec["teachers_file"], base):
            if not (raw / f"{ep}.json").exists():
                target = ep
                break
        if target:
            break
    if target is None:
        print("未取得エピソードなし")
        sys.exit(0)

    try:
        r = requests.get(URL.format(episode_id=target), timeout=60)
    except requests.RequestException as e:
        print(f"probe {target}: 通信失敗 {type(e).__name__}")
        sys.exit(1)

    print(f"probe {target}: HTTP {r.status_code}")
    if r.status_code != 200:
        sys.exit(1)
    if args.save:
        (raw / f"{target}.json").write_bytes(r.content)
        entry = {"episode_id": target, "size": len(r.content), "via": "probe"}
        with open(raw / "manifest.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    sys.exit(0)


if __name__ == "__main__":
    main()
