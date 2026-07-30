#!/usr/bin/env python
"""変換済み human_replay サンプルから、委譲対象コンテキストの決定だけを抜き出す。

# なぜ絞るのか
全決定BCは実測で天井が低い（63k決定→34.3% / 287k決定→39.5%）。逸脱感度が
「1%の逸脱 ≈ −2.6pt」なので、一致率0.84〜0.91のBCは構造的に40%弱で頭打ちになる。
一方ルールベースは 50.81% ある。したがって「全部を真似る」のではなく、
**ルールベースが規則で表現できない決定クラスだけ**を人間の判断へ置き換える。

# コンテキスト（cg.api.SelectContext の数値）
   14 DAMAGE_COUNTER_ANY     ファントムダイブのダメカン6個の配分  ← 最大
    8 DISCARD                ハイパーボール等のコスト選択
   13 DAMAGE_COUNTER         アドレナブレインの移動先
   16 REMOVE_DAMAGE_COUNTER  アドレナブレインの移動元

サンプル中の `candidate_context_ids[0]` が SelectContext を保持している
（`candidate_select_type_ids` は SelectType であって context ではない。混同注意）。

使い方:
  python scripts/make_delegate_dataset.py --src data/human_replay/zeta_full \
      --out data/human_replay/zeta_dca --contexts 14
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

CTX_NAME = {14: "DAMAGE_COUNTER_ANY", 8: "DISCARD", 13: "DAMAGE_COUNTER",
            16: "REMOVE_DAMAGE_COUNTER", 0: "MAIN", 7: "TO_HAND"}


def main() -> None:
    ap = argparse.ArgumentParser(description="委譲対象コンテキストの決定だけ抽出")
    ap.add_argument("--src", required=True, help="変換済みディレクトリ（shard_*.pt）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--contexts", required=True,
                    help="カンマ区切りの SelectContext 数値（例 14 / 14,8）")
    ap.add_argument("--min-options", type=int, default=2,
                    help="選択肢がこれ未満の決定は捨てる（判断の余地が無い）")
    ap.add_argument("--shard-size", type=int, default=20000)
    args = ap.parse_args()

    import torch

    ctxs = {int(x) for x in args.contexts.replace(";", ",").split(",") if x.strip()}
    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    shards = sorted(src.glob("shard_*.pt"))
    if not shards:
        raise SystemExit(f"{src} に shard_*.pt がありません")

    kept: list = []
    n_seen = 0
    per_ctx = collections.Counter()
    games = set()
    written = 0
    shard_i = 0

    def flush() -> None:
        nonlocal kept, shard_i, written
        if not kept:
            return
        p = out / f"shard_{shard_i:04d}.pt"
        # 学習側 load_human_samples() が schema を検証するので必ず付ける
        # （human_replay_v1 のサブセットなのでスキーマは同一）
        torch.save({"schema": "human_replay_v1", "samples": kept}, p)
        print(f"[delegate] {p} samples={len(kept)}", flush=True)
        written += len(kept)
        kept = []
        shard_i += 1

    for sp in shards:
        d = torch.load(sp, map_location="cpu", weights_only=False)
        S = d["samples"] if isinstance(d, dict) and "samples" in d else d
        for x in S:
            n_seen += 1
            c = x.get("candidate_context_ids")
            if c is None or len(c) == 0:
                continue
            ctx = int(c[0])
            if ctx not in ctxs:
                continue
            if len(x.get("candidate_type_ids", [])) < args.min_options:
                continue
            per_ctx[ctx] += 1
            games.add(x.get("game_id"))
            kept.append(x)
            if len(kept) >= args.shard_size:
                flush()
        del d, S
    flush()

    man = {
        "schema": "delegate_v1",
        "src": str(src),
        "contexts": sorted(ctxs),
        "context_names": {str(k): CTX_NAME.get(k, "?") for k in sorted(ctxs)},
        "min_options": args.min_options,
        "samples_seen": n_seen,
        "samples_kept": written,
        "per_context": {CTX_NAME.get(k, str(k)): v for k, v in per_ctx.most_common()},
        "games": len(games),
        "shards": shard_i,
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print(json.dumps(man, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
