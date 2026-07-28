#!/usr/bin/env python
"""H2a: 人間リプレイ（Kaggle上位提出）からの hard-label BC + MARWIL 学習。

BC v3（soft_distill_v3）と同一アーキ・重み互換。教師データは
convert_episodes.py が生成した human_replay_v1 shard。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deck", default="Alakazam")
    parser.add_argument("--config", default="configs/human_bc_v1.yaml")
    parser.add_argument("--expert-glob", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--marwil-beta", type=float, default=None)
    parser.add_argument("--crr-beta", type=float, default=None,
                        help="CRR重み exp(beta*A) の温度。config を上書きする")
    parser.add_argument("--init", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.model import ModelConfig, load_checkpoint
    from ptcg_rl.soft_distill_v3.train import TrainConfig, train
    from ptcg_rl.utils import load_config

    cfg = load_config(args.config)
    data_cfg = dict(cfg.get("data", {}))
    model_values = dict(cfg.get("model", {}))
    train_values = dict(cfg.get("train", {}))
    output_cfg = dict(cfg.get("output", {}))
    train_values["seed"] = int(cfg.get("seed", 42))
    train_values.setdefault("mode", "hard")
    if args.epochs is not None:
        train_values["epochs"] = args.epochs
    if args.batch_size is not None:
        train_values["batch_size"] = args.batch_size
    if args.marwil_beta is not None:
        train_values["marwil_beta"] = args.marwil_beta
    if args.crr_beta is not None:
        train_values["crr_beta"] = args.crr_beta

    pattern = args.expert_glob or data_cfg.get(
        "expert_glob",
        "data/human_replay/pokemon-tcg-ai-battle/shard_*.pt",
    )
    samples = load_human_samples(pattern)
    if not samples:
        raise SystemExit(
            f"人間リプレイ教師データがありません: {pattern}\n"
            "先に make episodes-convert を実行してください。"
        )

    out = args.out or output_cfg.get(
        "checkpoint", f"decks/{args.deck}/models/human_bc_v1.pt"
    )
    tb_dir = (
        f"decks/{args.deck}/runs/{args.run_name}"
        if args.run_name
        else output_cfg.get("tensorboard", f"decks/{args.deck}/runs/human_bc_v1")
    )

    # provenance サマリ（教師の質を確認）
    teams = {}
    won = 0
    for s in samples:
        teams[s.get("team", "?")] = teams.get(s.get("team", "?"), 0) + 1
        won += int(bool(s.get("won")))
    top = sorted(teams.items(), key=lambda kv: -kv[1])[:5]
    print(f"[human-bc] samples={len(samples)} 勝者側={won} "
          f"({won / len(samples):.1%}) 上位チーム={top}")

    device = str(cfg.get("device", "auto"))
    init_net = None
    if args.init:
        load_device = "cpu" if device == "auto" else device
        init_net, payload = load_checkpoint(args.init, load_device)
        print(
            f"[human-bc] init={args.init} "
            f"epoch={payload.get('epoch')} best_val={payload.get('best_val')}"
        )

    train(
        samples=samples,
        model_cfg=ModelConfig(**model_values),
        train_cfg=TrainConfig(**train_values),
        save_path=out,
        tb_dir=tb_dir,
        device=device,
        init_net=init_net,
    )
    print(f"[human-bc] 学習完了 -> {out}")


if __name__ == "__main__":
    main()
