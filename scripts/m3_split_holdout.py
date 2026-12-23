#!/usr/bin/env python
"""M3 / G2 準備: コーパスを「学習用」と「全教師が一度も見ないホールドアウト」に割る。

★ なぜ要るか
凍結の `soft_distill_v3.train.train()` は
`split_by_game(samples, cfg.val_split, cfg.seed)` を呼ぶ——**seed が
「train/val の切り方」と「重みの初期化」を兼ねている**。
したがってシード違いで教師を3機作ると、**教師ごとに val が変わる**。
その状態で全行に soft ラベルを付けると、ある行のラベルを
「その行で学習した教師」が出すことになり、蒸留の比較が汚れる。

そこで **train.py に一切触らず**、学習に渡す集合そのものを先に分ける:

  shards_tr/  … 教師も学生もここだけで学習する（各自の内部 val は自由に切ってよい）
  shards_ho/  … **誰も学習に使わない**。soft vs hard の判定はここで測る

割り方は `game_id` の sha256 による決定的ハッシュで、**seed に依存しない**
（train.py の seed をいくら変えても境界が動かない）。

使い方:
  .venv/bin/python scripts/m3_split_holdout.py --holdout-frac 0.15
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "decks" / "HydrappleMeta" / "data" / "shards"


def bucket(game_id: int) -> float:
    """game_id → [0,1)。sha256 なので seed にも実行順にも依存しない。"""
    h = hashlib.sha256(str(int(game_id)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--holdout-frac", type=float, default=0.15)
    ap.add_argument("--shard-size", type=int, default=20000)
    ap.add_argument("--prefix", default="shards",
                    help="出力先の接頭辞。<parent>/<prefix>_tr, <prefix>_ho に書く。\n"
                         "既存の学習中コーパスを踏まないよう分けるために使う")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    import torch
    from ptcg_rl.data.episode_convert import SCHEMA_VERSION_HUMAN

    src = Path(args.src)
    tr_dir = src.parent / f"{args.prefix}_tr"
    ho_dir = src.parent / f"{args.prefix}_ho"
    for d in (tr_dir, ho_dir):
        if d.exists() and sorted(d.glob("shard_*.pt")) and not args.overwrite:
            raise SystemExit(f"{d} に既存 shard。--overwrite を明示すること")
        d.mkdir(parents=True, exist_ok=True)
        for p in d.glob("shard_*.pt"):
            p.unlink()

    buf = {"tr": [], "ho": []}
    idx = {"tr": 0, "ho": 0}
    n = {"tr": 0, "ho": 0}
    games = {"tr": set(), "ho": set()}
    teams = {"tr": Counter(), "ho": Counter()}

    def flush(k: str, force: bool = False) -> None:
        d = tr_dir if k == "tr" else ho_dir
        if not buf[k] or (len(buf[k]) < args.shard_size and not force):
            return
        p = d / f"shard_{idx[k]:04d}.pt"
        tmp = p.with_suffix(".pt.tmp")
        torch.save({"schema": SCHEMA_VERSION_HUMAN, "samples": buf[k]}, tmp)
        tmp.rename(p)
        print(f"[split] {p} samples={len(buf[k])}", flush=True)
        n[k] += len(buf[k])
        idx[k] += 1
        buf[k] = []

    for path in sorted(src.glob("shard_*.pt")):
        payload = torch.load(path, weights_only=False)
        if payload.get("schema") != SCHEMA_VERSION_HUMAN:
            raise SystemExit(f"非互換 shard: {path}")
        for s in payload["samples"]:
            k = "ho" if bucket(int(s["game_id"])) < args.holdout_frac else "tr"
            buf[k].append(s)
            games[k].add(int(s["game_id"]))
            teams[k][s.get("team", "?")] += 1
            flush(k)
        del payload
    flush("tr", True)
    flush("ho", True)

    assert not (games["tr"] & games["ho"]), "試合が両側に跨っている（分割バグ）"

    manifest = {
        "source": str(src),
        "holdout_frac": args.holdout_frac,
        "split_rule": "sha256(game_id) の上位64bit / 2^64 < frac → holdout",
        "WHY": ("train.py の seed は train/val 分割と初期化を兼ねるため、"
                "シード違いの教師どうしで val が混ざる。"
                "**誰も学習に使わない**ホールドアウトを外に作って判定に使う。"),
        "train": {"decisions": n["tr"], "games": len(games["tr"]),
                  "teams": dict(teams["tr"].most_common())},
        "holdout": {"decisions": n["ho"], "games": len(games["ho"]),
                    "teams": dict(teams["ho"].most_common())},
    }
    (src.parent / f"{args.prefix}_split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"\n学習用    : {n['tr']:,} 決定 / {len(games['tr'])} 試合")
    print(f"ホールドアウト: {n['ho']:,} 決定 / {len(games['ho'])} 試合")
    print(f"  → {src.parent / 'split_manifest.json'}")


if __name__ == "__main__":
    main()
