#!/usr/bin/env python
"""rule-base 教師データで PointerActorCritic を BC 温めする CLI（[[il-rl-plan]] Phase1）。

出力 decks/<deck>/models/bc_init.pt は本番 PPO の初期重み・KLアンカーに使える:
  python scripts/train_selfplay.py --deck Alakazam \\
      --init decks/Alakazam/models/bc_init.pt \\
      --bc-checkpoint decks/Alakazam/models/bc_init.pt

使い方:
  python scripts/train_bc.py --deck Alakazam
  python scripts/train_bc.py --deck Alakazam --epochs 20 --expert-glob "data/expert/Alakazam/shard_*.pt"
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))


def main() -> None:
    ap = argparse.ArgumentParser(description="PointerActorCritic の BC 温め")
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--decks-dir", default="decks")
    ap.add_argument("--config", default="configs/bc_pretrain.yaml")
    ap.add_argument("--expert-glob", default=None, help="教師シャードの glob（省略時=config）")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--out", default=None, help="出力チェックポイント（既定 decks/<deck>/models/bc_init.pt）")
    args = ap.parse_args()

    from ptcg_rl.utils import load_config, seed_everything
    from ptcg_rl.data.expert_gen import load_samples
    from ptcg_rl.training.bc_pointer import train_bc

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 42))
    bc = dict(cfg.get("bc", {}))
    pol = dict(cfg.get("policy", {}))

    deck_root = Path(args.decks_dir) / args.deck
    expert_glob = args.expert_glob or bc.get("expert_glob",
                                             f"data/expert/{args.deck}/shard_*.pt")
    out = args.out or str(deck_root / "models" / "bc_init.pt")

    print(f"[BC] 教師読込: {expert_glob}")
    samples = load_samples(expert_glob)
    if not samples:
        raise SystemExit(
            f"教師サンプルが見つかりません: {expert_glob}\n"
            f"  先に: python scripts/gen_expert_data.py --deck {args.deck} --games 3000")
    print(f"[BC] {len(samples)} サンプル | hidden={pol.get('hidden_dim',256)} "
          f"card_emb={pol.get('card_emb',64)} -> {out}")

    train_bc(
        samples,
        hidden=pol.get("hidden_dim", 256),
        card_emb=pol.get("card_emb", 64),
        epochs=args.epochs or int(bc.get("epochs", 15)),
        batch_size=args.batch_size or int(bc.get("batch_size", 256)),
        lr=args.lr or float(bc.get("lr", 1e-3)),
        vf_coef=float(bc.get("vf_coef", 0.5)),
        val_split=float(bc.get("val_split", 0.1)),
        seed=cfg.get("seed", 42),
        device=cfg.get("device", "auto"),
        save_path=out,
        tb_dir=str(deck_root / "runs" / "bc"),
        marwil_beta=float(bc.get("marwil_beta", 0.0)),
    )
    print(f"\n[BC] 完了 -> {out}")


if __name__ == "__main__":
    main()
