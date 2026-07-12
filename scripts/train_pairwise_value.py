#!/usr/bin/env python
"""§8.8.13 (3): ランキング葉 leaf_rank_v1 の学習CLI。

ロールアウト・ラベル（gen_rollout_labels の出力）からペア比較＋校正BCEで学習し、
Gate-M（held-out |Δw|≥10pt ペア順位正解率 ≥ 70%）を判定する。

例:
  python scripts/train_pairwise_value.py --labels-dir data/rollout_labels/Alakazam/v1 \
      --device cuda:1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

GATE_ACC10 = 0.70


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--labels-dir", default="data/rollout_labels/Alakazam/v1")
    ap.add_argument("--init", default="decks/Alakazam/models/human_bc_v1.pt",
                    help="エンコーダ初期化元 v3 checkpoint（warm-start）")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-forks", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bce-weight", type=float, default=0.3)
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--min-rollouts", type=int, default=8)
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from ptcg_rl.soft_distill_v3.model import load_checkpoint
    from ptcg_rl.soft_distill_v3.pairwise_value import (
        PairwiseConfig,
        load_label_shards,
        train_leaf_rank,
    )

    samples = load_label_shards(args.labels_dir)
    if not samples:
        raise SystemExit(f"学習可能サンプルがありません: {args.labels_dir}")
    print(f"[leaf_rank] labels={args.labels_dir} 学習可能サンプル={len(samples)}")

    load_device = "cpu" if args.device == "auto" else args.device
    net, payload = load_checkpoint(args.init, load_device)
    net.train()
    print(f"[leaf_rank] エンコーダ初期化 <- {args.init} "
          f"(epoch={payload.get('epoch')})")

    cfg = PairwiseConfig(
        epochs=args.epochs,
        batch_forks=args.batch_forks,
        lr=args.lr,
        bce_weight=args.bce_weight,
        val_split=args.val_split,
        min_rollouts=args.min_rollouts,
        freeze_encoder=args.freeze_encoder,
        seed=args.seed,
    )
    out = args.out or f"decks/{args.deck}/models/leaf_rank_v1.pt"
    _, metrics = train_leaf_rank(samples, net, cfg, out, device=args.device)

    acc10 = metrics.get("pair_acc@10", float("nan"))
    verdict = "PASS" if acc10 >= GATE_ACC10 else "FAIL"
    print(f"\nGate-M（pair_acc@10 >= {GATE_ACC10:.0%}）: "
          f"{acc10:.3f} (n={metrics.get('pairs@10', 0)}) → **{verdict}**")
    if verdict == "PASS":
        print(f"次: make eval-turn-search LEAF=rank GAMES=60 OPPONENTS=ionos ... "
              f"（Gate-S1=52%）")


if __name__ == "__main__":
    main()
