#!/usr/bin/env python
"""M3 / G1-3: 学習済み checkpoint の **人間一致率** を測る（定義を取り違えない）。

★ 定義（本ラインの標準は `ordered`）
  ordered : モデルの手（インデックス列）が人間の `selected` と**順序込みで完全一致**
  first   : 先頭の1手だけ一致（**参考値・引用不可**）
  set     : 集合として一致（参考値）

★ なぜ自前で測るか
  学習ログの `val_strict_acc` は
  `train.py:186` と `train.py:311` の両方で `int(pred[i]) == selected[0]` としか
  比較していない。**これは first 定義**であり、複数選択の文脈（TO_HAND / DISCARD 等）で
  ordered と食い違う。学習ログの値を「一致率」として引用してはならない。

★ モデルの手の作り方は `SoftDistillPolicy.__call__` と**同一手順**にする
  count head を [min_count, min(max_count, n, MAX_SELECT_COUNT)] でマスクして argmax → k
  → `topk_stable(logits[0, :n], k)`。k<=0 なら空手（パス）。

使い方:
  .venv/bin/python scripts/m3_agree.py --ckpt decks/HydrappleMeta/models/bc_v1.pt \
      --shards 'decks/HydrappleMeta/data/shards/shard_*.pt' --split val \
      --out results/hydrapple_meta/m3_g1_agree.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--split", choices=("val", "train", "all"), default="val")
    ap.add_argument("--val-split", type=float, default=0.1,
                    help="学習時と同じ値にすること（configs/human_bc_v1.yaml）")
    ap.add_argument("--seed", type=int, default=42, help="学習時と同じ seed")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--gold-key", default="selected",
                    help="照合先。既定 selected（人間の手）。"
                         "**恒等テスト**では teacher_selected を指定し、"
                         "ラベルを作った教師自身で ordered=1.0000 を確認する"
                         "（行対応がずれていれば必ず落ちる・損失を見ない独立検査）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import (collate_v3, load_checkpoint,
                                               topk_stable)
    from ptcg_rl.soft_distill_v3.train import split_by_game

    samples = load_human_samples(args.shards)
    if not samples:
        raise SystemExit(f"shard が空: {args.shards}")
    train_idx, val_idx = split_by_game(samples, args.val_split, args.seed)
    if args.split == "val":
        idx = val_idx
    elif args.split == "train":
        idx = train_idx
    else:
        idx = list(range(len(samples)))
    subset = [samples[i] for i in idx]
    games = len({int(s["game_id"]) for s in subset})
    print(f"[agree] {args.split}: 決定 {len(subset):,} / 試合 {games} "
          f"（全体 決定 {len(samples):,} / 試合 "
          f"{len({int(s['game_id']) for s in samples})}）", flush=True)

    net, payload = load_checkpoint(args.ckpt, args.device)
    net.eval()
    print(f"[agree] ckpt={args.ckpt} epoch={payload.get('epoch')} "
          f"best_val={payload.get('best_val')}", flush=True)

    neg = torch.finfo(torch.float32).min
    tot = Counter()
    by_sub: dict[str, Counter] = defaultdict(Counter)
    by_ctx: dict[str, Counter] = defaultdict(Counter)
    by_k: dict[str, Counter] = defaultdict(Counter)

    with torch.no_grad():
        for start in range(0, len(subset), args.batch_size):
            chunk = subset[start:start + args.batch_size]
            batch = collate_v3(chunk, args.device)
            logits, count_logits, _ = net(batch)
            for i, s in enumerate(chunk):
                n = len(s["candidate_type_ids"])
                lo = max(0, int(s["min_count"]))
                hi = min(int(s["max_count"]), n, V3.MAX_SELECT_COUNT)
                mask = torch.zeros_like(count_logits[i], dtype=torch.bool)
                if hi >= lo:
                    mask[lo:hi + 1] = True
                k = int(count_logits[i].masked_fill(~mask, neg).argmax().item())
                pred = topk_stable(logits[i, :n], k) if k > 0 else []
                if args.gold_key not in s:
                    raise SystemExit(
                        f"--gold-key {args.gold_key} が shard に無い"
                        "（soft ラベル付き shard を指しているか確認すること）")
                gold = [int(x) for x in s[args.gold_key]]
                # 文脈 = SelectType（features.py:330 で decision 全体に1つ決まる値。
                # 候補ごとに同じ値が入っているので先頭を読む）。
                st = int(s["candidate_select_type_ids"][0]) if n else -1
                rec = [tot, by_sub[str(s.get("submission_id", "?"))],
                       by_ctx[f"select_type={st}"],
                       by_k[f"k={len(gold)}"]]
                for c in rec:
                    c["n"] += 1
                    c["ordered"] += int(list(pred) == gold)
                    c["first"] += int(bool(pred) and bool(gold)
                                      and int(pred[0]) == gold[0])
                    c["set"] += int(sorted(int(x) for x in pred) == sorted(gold))
            if (start // args.batch_size) % 20 == 0:
                print(f"  ...{start + len(chunk):,}/{len(subset):,}", flush=True)

    def rates(c: Counter) -> dict:
        n = max(c["n"], 1)
        return {"n": c["n"],
                "ordered": round(c["ordered"] / n, 4),
                "first": round(c["first"] / n, 4),
                "set": round(c["set"] / n, 4)}

    subs_meta = {str(s.get("submission_id")): (s.get("rank"), s.get("mu"))
                 for s in subset}
    result = {
        "AGREEMENT_DEFINITION_NOTE": (
            "本ライン標準は ordered（順序込み完全一致）。first/set は参考値であり"
            "引用不可。学習ログの val_strict_acc は train.py:186/:311 で "
            "selected[0] しか見ておらず first 定義なので、一致率として引用しない。"),
        "gold_key": args.gold_key,
        "ckpt": args.ckpt, "shards": args.shards, "split": args.split,
        "val_split": args.val_split, "seed": args.seed,
        "decisions": len(subset), "games": games,
        "overall": rates(tot),
        "by_submission": {k: {**rates(v), "rank": subs_meta.get(k, (None, None))[0],
                              "mu": subs_meta.get(k, (None, None))[1]}
                          for k, v in sorted(by_sub.items())},
        "by_select_context": {k: rates(v) for k, v in
                              sorted(by_ctx.items(), key=lambda kv: -kv[1]["n"])},
        "by_gold_count": {k: rates(v) for k, v in sorted(by_k.items())},
    }
    print("\n== 一致率【標準=ordered】==")
    o = result["overall"]
    print(f"  全体 n={o['n']:,}  ordered={o['ordered']:.4f}  "
          f"(参考 first={o['first']:.4f} / set={o['set']:.4f})")
    print("\n  提出別:")
    for k, v in sorted(result["by_submission"].items(),
                       key=lambda kv: (kv[1]["rank"] or 999)):
        print(f"   {v['rank']:>3}位 μ={v['mu']} n={v['n']:>6,} "
              f"ordered={v['ordered']:.4f} first={v['first']:.4f}")
    print("\n  選択枚数別:")
    for k, v in result["by_gold_count"].items():
        print(f"   {k:>6} n={v['n']:>6,} ordered={v['ordered']:.4f} "
              f"first={v['first']:.4f}")
    print("\n  文脈別（上位8）:")
    for k, v in list(result["by_select_context"].items())[:8]:
        print(f"   {k:<24} n={v['n']:>6,} ordered={v['ordered']:.4f} "
              f"first={v['first']:.4f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
