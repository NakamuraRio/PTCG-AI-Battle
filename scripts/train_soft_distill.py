#!/usr/bin/env python
"""Soft Rule-Score Distillation BC v3学習。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    default_config = "configs/bc_soft_distill_v3.yaml"
    parser.add_argument("--deck", default="Alakazam")
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--expert-glob", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from ptcg_rl.soft_distill_v3.data import load_samples
    from ptcg_rl.soft_distill_v3.model import ModelConfig
    from ptcg_rl.soft_distill_v3.train import TrainConfig, train
    from ptcg_rl.utils import load_config

    cfg = load_config(args.config)
    data_cfg = dict(cfg.get("data", {}))
    model_values = dict(cfg.get("model", {}))
    train_values = dict(cfg.get("train", {}))
    output_cfg = dict(cfg.get("output", {}))
    train_values["seed"] = int(cfg.get("seed", 42))
    if args.epochs is not None:
        train_values["epochs"] = args.epochs
    if args.batch_size is not None:
        train_values["batch_size"] = args.batch_size

    # 既定config（Alakazam向け）を他デッキで使い回すと、パスがAlakazamのまま
    # 混線する。そのときだけデッキ名から導出し、**デッキ専用configを渡した
    # 場合はconfigの宣言を尊重する**（複製元ごとに出力先を分けたいため）。
    generic_config = Path(args.config) == Path(default_config)
    pattern = args.expert_glob or data_cfg.get(
        "expert_glob", f"data/expert_soft_v3/{args.deck}/shard_*.pt"
    )
    if args.expert_glob is None and generic_config and args.deck != "Alakazam":
        pattern = f"data/expert_soft_v3/{args.deck}/shard_*.pt"
    samples = load_samples(pattern)
    if not samples:
        raise SystemExit(
            f"v3教師データがありません: {pattern}\n"
            f"先に python scripts/gen_soft_distill_data.py --deck {args.deck}"
        )
    out = args.out or output_cfg.get(
        "checkpoint", f"decks/{args.deck}/models/bc_soft_distill_v3.pt"
    )
    tb_dir = output_cfg.get(
        "tensorboard", f"decks/{args.deck}/runs/bc_soft_distill_v3"
    )
    if generic_config and args.deck != "Alakazam":
        out = args.out or f"decks/{args.deck}/models/bc_soft_distill_v3.pt"
        tb_dir = f"decks/{args.deck}/runs/bc_soft_distill_v3"

    train(
        samples=samples,
        model_cfg=ModelConfig(**model_values),
        train_cfg=TrainConfig(**train_values),
        save_path=out,
        tb_dir=tb_dir,
        device=str(cfg.get("device", "auto")),
    )
    print(f"[soft-v3] 学習完了 -> {out}")


if __name__ == "__main__":
    main()
