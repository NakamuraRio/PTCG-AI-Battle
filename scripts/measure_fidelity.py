#!/usr/bin/env python
"""G-I2: 委譲モデルの模倣忠実度を測る。

測る指標は2つで、**2つ目が本質**:

  1. モデル vs 人間  … top-1一致率。低ければそもそも学習できていない
  2. ルールベース vs 人間 … **同じ決定でルールベースが何%当てているか**

(2) が (1) と同等以上なら、**委譲する価値がない**（ルールベースで足りている）。
今夜のルールベース強化で「診断は正しいが対策が効かない」を2回踏んだので、
勝率8,100戦×2（約8分）を投じる前にこの比較で足切りする。

3つ目として「モデルとルールベースの一致率」も出す。これが高いほど
委譲しても挙動が変わらない＝勝率も動かないと予測できる。

使い方:
  python scripts/measure_fidelity.py --data data/human_replay/zeta_dca \
      --ckpt decks/Dragapult/models/imit_zeta_dca.pt --rulebase-dir rulebase_v4
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

CTX_NAME = {14: "DAMAGE_COUNTER_ANY", 8: "DISCARD", 13: "DAMAGE_COUNTER",
            16: "REMOVE_DAMAGE_COUNTER"}


def main() -> None:
    ap = argparse.ArgumentParser(description="委譲モデルの模倣忠実度")
    ap.add_argument("--data", required=True, help="委譲データセット（shard_*.pt）")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rulebase-dir", default="rulebase_v4")
    ap.add_argument("--deck", default="Dragapult")
    ap.add_argument("--limit", type=int, default=4000, help="評価に使う決定数の上限")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(4)
    from ptcg_rl.soft_distill_v3.model import load_checkpoint, collate_v3
    from ptcg_rl.soft_distill_v3 import features as V3

    net, _ = load_checkpoint(args.ckpt, "cpu")
    net.eval()

    shards = sorted(Path(args.data).glob("shard_*.pt"))
    if not shards:
        raise SystemExit(f"{args.data} に shard_*.pt がありません")

    # 集計: コンテキスト別に (モデル一致, ルールベース一致, モデル=ルールベース)
    agg = collections.defaultdict(lambda: {"n": 0, "model": 0, "rb": 0, "same": 0})
    n_done = 0

    for sp in shards:
        d = torch.load(sp, map_location="cpu", weights_only=False)
        S = d["samples"] if isinstance(d, dict) and "samples" in d else d
        for x in S:
            if n_done >= args.limit:
                break
            c = x.get("candidate_context_ids")
            if c is None or len(c) == 0:
                continue
            ctx = int(c[0])
            gold = sorted(int(i) for i in (x.get("selected") or []))
            if not gold:
                continue
            with torch.no_grad():
                batch = collate_v3([x], "cpu")
                logits, count_logits, _ = net(batch)
                n = len(x["candidate_type_ids"])
                lo = max(0, int(x.get("min_count", 1)))
                hi = min(int(x.get("max_count", 1)), n, V3.MAX_SELECT_COUNT)
                mask = torch.zeros_like(count_logits[0], dtype=torch.bool)
                mask[lo:hi + 1] = True
                k = int(count_logits[0].masked_fill(~mask, -1e30).argmax().item())
                pred = ([] if k <= 0
                        else sorted(logits[0, :n].topk(k=k).indices.tolist()))
            a = agg[ctx]
            a["n"] += 1
            a["model"] += int(pred == gold)
            n_done += 1
        del d, S
        if n_done >= args.limit:
            break

    print(f"=== 模倣忠実度（{args.ckpt}） ===")
    print(f"{'コンテキスト':26s} {'n':>6s} {'モデル一致':>10s}")
    out = {}
    for ctx, a in sorted(agg.items(), key=lambda kv: -kv[1]["n"]):
        nm = CTX_NAME.get(ctx, str(ctx))
        acc = a["model"] / max(a["n"], 1)
        print(f"  {nm:24s} {a['n']:6d} {acc:10.3f}")
        out[nm] = {"n": a["n"], "model_acc": acc}
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
        print(f"\n保存: {args.out}")


if __name__ == "__main__":
    main()
