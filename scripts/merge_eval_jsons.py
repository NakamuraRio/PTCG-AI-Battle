"""eval_kaihara_pool / 同形式の評価JSONを複数まとめて1本の統合JSONにする。

compare_eval.py は2ファイルしか取らないため、複製測定（rep1+rep2）を統合した
16,200戦ベースラインを作るのに使う。per_opponent の wins/games を足し合わせ、
aggregate と ci95 を引き直すだけ（重み付けはしない＝均等重み規約D11のまま）。

使い方:
  .venv/bin/python scripts/merge_eval_jsons.py \
      results/mb_s501_final_8100.json results/mb_s501_final_rep2_8100.json \
      --out results/mb_s501_final_16200.json --tag s501_final_merged
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="merged")
    args = ap.parse_args()

    per: dict[str, dict] = {}
    srcs = []
    for f in args.inputs:
        d = json.loads(Path(f).read_text())
        srcs.append({"file": f, "tag": d.get("meta", {}).get("tag"),
                     "games": d["aggregate"]["games"],
                     "winrate": d["aggregate"]["winrate"]})
        for opp, p in d["per_opponent"].items():
            t = per.setdefault(opp, {"games": 0, "wins": 0, "losses": 0,
                                     "draws": 0, "turns_sum": 0})
            for k in ("games", "wins", "losses", "draws", "turns_sum"):
                t[k] += p.get(k, 0)

    out = {"meta": {"tag": args.tag, "merged_from": srcs,
                    "note": "per_opponent の wins/games を単純合算（均等重み・D11規約）"},
           "per_opponent": {}, "aggregate": {}}
    for opp, p in per.items():
        lo, hi = _wilson(p["wins"], p["games"])
        out["per_opponent"][opp] = {**p, "winrate": p["wins"] / max(1, p["games"]),
                                    "ci95": [lo, hi],
                                    "mean_turns": p["turns_sum"] / max(1, p["games"])}
    tw = sum(p["wins"] for p in per.values())
    tg = sum(p["games"] for p in per.values())
    lo, hi = _wilson(tw, tg)
    out["aggregate"] = {"games": tg, "wins": tw, "winrate": tw / max(1, tg),
                        "ci95": [lo, hi], "mean_winrate_over_opponents": tw / max(1, tg)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"統合 {len(args.inputs)}本 → {100 * tw / max(1, tg):.2f}% "
          f"[{100 * lo:.2f}, {100 * hi:.2f}] ({tw}/{tg})")
    print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
