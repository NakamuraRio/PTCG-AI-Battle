#!/usr/bin/env python
"""P2: ターン単位 CRR 重み付きBC（REQUIREMENTS §8.6.7）。

human-BC からの唯一の変更点＝方策損失の重み。MARWIL(A=R−V) → ターン単位IQL審判の
A_turn による CRR 重み（binary=1[A_turn>0] / exp=clamp(exp(β·A_turn),wclip)）。
審判 checkpoint から各決定へ turn_adv を事前付与してから hard-label BC を回す。
Gate: L1≥66%（human-BC 61%+5pt）かつ 人間一致率≥63%。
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
    parser.add_argument("--config", default="configs/crr_turn_v1.yaml")
    parser.add_argument("--expert-glob", default=None)
    parser.add_argument("--critic", default=None,
                        help="ターン単位IQL審判 checkpoint（既定=config.critic）")
    parser.add_argument("--crr-mode", choices=["binary", "exp"], default=None)
    parser.add_argument("--crr-beta", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--init", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    import torch

    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.iql import (
        annotate_turn_advantage,
        load_iql_critic,
    )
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
    if args.crr_mode is not None:
        train_values["crr_mode"] = args.crr_mode
    if args.crr_beta is not None:
        train_values["crr_beta"] = args.crr_beta

    pattern = args.expert_glob or data_cfg.get(
        "expert_glob", "data/human_replay/pokemon-tcg-ai-battle/shard_*.pt"
    )
    samples = load_human_samples(pattern)
    if not samples:
        raise SystemExit(f"人間リプレイ教師データがありません: {pattern}")

    device = str(cfg.get("device", "auto"))
    load_device = "cpu" if device == "auto" else device
    # A_turn 付与は 35k ターンを審判で推論するため GPU を使う（auto/cuda 時）。
    infer_device = (
        "cuda" if (device in ("auto", "cuda") and torch.cuda.is_available())
        else load_device
    )

    critic_path = args.critic or cfg.get("critic")
    if not critic_path:
        raise SystemExit("ターン単位IQL審判 checkpoint (--critic / config.critic) が必要です")
    critic, payload = load_iql_critic(critic_path, infer_device)
    if payload.get("critic_schema") != "iql_turn_phi_v1":
        print(f"[crr] 警告: critic_schema={payload.get('critic_schema')!r} "
              "（ターン単位審判を想定）")
    stats = annotate_turn_advantage(samples, critic, device=infer_device)
    print(f"[crr] 審判={critic_path} A_turn付与: turns={int(stats['turns'])} "
          f"frac_pos={stats['frac_pos']:.3f} mean={stats['adv_mean']:+.4f} "
          f"std={stats['adv_std']:.4f} | mode={train_values.get('crr_mode')}")

    init_net = None
    if args.init:
        init_net, ip = load_checkpoint(args.init, load_device)
        print(f"[crr] init={args.init} epoch={ip.get('epoch')}")

    out = args.out or output_cfg.get(
        "checkpoint", f"decks/{args.deck}/models/crr_turn_v1.pt"
    )
    tb_dir = (
        f"decks/{args.deck}/runs/{args.run_name}" if args.run_name
        else output_cfg.get("tensorboard", f"decks/{args.deck}/runs/crr_turn_v1")
    )

    won = sum(int(bool(s.get("won"))) for s in samples)
    print(f"[crr] samples={len(samples)} 勝者側={won} ({won / len(samples):.1%})")

    train(
        samples=samples,
        model_cfg=ModelConfig(**model_values),
        train_cfg=TrainConfig(**train_values),
        save_path=out,
        tb_dir=tb_dir,
        device=device,
        init_net=init_net,
    )
    print(f"[crr] 学習完了 -> {out}")


if __name__ == "__main__":
    main()
