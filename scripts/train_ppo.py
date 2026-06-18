#!/usr/bin/env python
"""PPO自己対戦 / IL温め の起動CLI。

例:
  python scripts/train_ppo.py --config configs/ppo_selfplay.yaml --env dummy --total-steps 4000
  python scripts/train_ppo.py --config configs/il_pretrain.yaml --env dummy --il
"""
from __future__ import annotations
import argparse
from ptcg_rl.utils import load_config, seed_everything
from ptcg_rl.training import PPOTrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--env", default="dummy", choices=["dummy", "ptcg"])
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--init", default=None, help="初期重み(IL温め)ckpt")
    ap.add_argument("--il", action="store_true", help="リプレイからBC温めを実行")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 42))

    if args.il:
        _run_il(cfg)
        return

    trainer = PPOTrainer(cfg, env_name=args.env)
    if args.init:
        trainer.load_init(args.init)
    trainer.train(total_steps=args.total_steps)


def _run_il(cfg) -> None:
    from ptcg_rl.agents.policy import MaskedActorCritic
    from ptcg_rl.data.replays import ReplayDataset
    from ptcg_rl.training import behavioral_cloning
    net = MaskedActorCritic(cfg.env.obs_dim, cfg.env.num_actions,
                            cfg.policy.hidden_dim, cfg.policy.num_layers)
    ds = ReplayDataset(cfg.il.replay_glob)
    behavioral_cloning(net, ds, epochs=cfg.il.epochs, batch_size=cfg.il.batch_size,
                       lr=float(cfg.il.lr), save_path=cfg.log.init_ckpt)


if __name__ == "__main__":
    main()
