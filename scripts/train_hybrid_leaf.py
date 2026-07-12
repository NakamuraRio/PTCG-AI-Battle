#!/usr/bin/env python
"""H6 step2: ハイブリッド葉モデル（win＋short 2ヘッド）を学習・clean gate判定。

REQUIREMENTS §8.8.8-8.8.9。short target=short_prize(H=6, §8.8.9で選定)。
旧game(encoder既見)でtrain・新規未見gameでclean測定（丸暗記排除）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--glob", default="data/human_replay/alakazam_v2/shard_*.pt")
    ap.add_argument("--short-cache", default="data/human_replay/alakazam_v2_short_h6.pt")
    ap.add_argument("--short-key", default="short_prize")
    ap.add_argument("--init", default="decks/Alakazam/models/human_bc_v1.pt")
    ap.add_argument("--test-new-ids", default=None,
                    help="clean holdout: 新規(未見)episode_id列挙ファイル")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out", default="decks/Alakazam/models/hybrid_leaf_v1.pt")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import torch

    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.hybrid_leaf import HybridConfig, train_hybrid
    from ptcg_rl.soft_distill_v3.model import load_checkpoint

    samples = load_human_samples(args.glob)
    short_payload = torch.load(args.short_cache, map_location="cpu", weights_only=False)
    short_table = short_payload["table"]
    print(f"[hybrid] samples={len(samples)} short_cache n={short_payload['n']} "
          f"horizon={short_payload['horizon']}")

    test_game_ids = None
    if args.test_new_ids:
        ids = Path(args.test_new_ids).read_text().split()
        test_game_ids = {int(x) for x in ids if x.strip().isdigit()}
        print(f"[hybrid] clean holdout: 新規episode {len(test_game_ids)}件を test に固定")

    net, _ = load_checkpoint(args.init, "cpu"); net.train()
    cfg = HybridConfig(epochs=args.epochs, batch_size=args.batch_size, short_key=args.short_key)
    tb_dir = f"decks/{args.deck}/runs/{args.run_name}" if args.run_name else None

    _, diag = train_hybrid(
        samples=samples, short_table=short_table, net=net, cfg=cfg,
        save_path=args.out, tb_dir=tb_dir, device=args.device,
        test_game_ids=test_game_ids,
    )
    w, sh = diag["win"], diag["short"]
    print(
        f"\n[hybrid] === clean holdout phase別AUC ===\n"
        f"  win  : 序{w['phase']['early']['auc']:.3f} 中{w['phase']['mid']['auc']:.3f} "
        f"終{w['phase']['late']['auc']:.3f} (全{w['auc']:.3f}, ECE{w['ece']:.3f})\n"
        f"  short: 序{sh['phase']['early']['auc']:.3f} 中{sh['phase']['mid']['auc']:.3f} "
        f"終{sh['phase']['late']['auc']:.3f} (全{sh['auc']:.3f}, ECE{sh['ece']:.3f})\n"
        f"  → ターンゲート葉 = 早期short・終盤win"
    )
    print(f"[hybrid] 学習完了 -> {args.out}")


if __name__ == "__main__":
    main()
