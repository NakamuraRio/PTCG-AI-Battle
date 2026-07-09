#!/usr/bin/env python
"""H4 / P1: 人間リプレイ・ログから IQL 行動アドバンテージ推定器（審判φ）を学習。

REQUIREMENTS §8.6.3。既存 human_replay shard から遷移 (s,a,r,s') を復元し、
Q(s,a)/V(s) を IQL（expectile V + TD Q）で学習する。エンコーダは human_bc_v1
から初期化。出力 checkpoint の A=Q−V を P2 の CRR 重み付きBCへ渡す。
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
    parser.add_argument("--config", default="configs/iql_phi_v1.yaml")
    parser.add_argument("--expert-glob", default=None)
    parser.add_argument("--init", default=None,
                        help="エンコーダ初期化元 v3 checkpoint（既定=config.init）")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--tau-expectile", type=float, default=None)
    parser.add_argument("--granularity", choices=["decision", "turn"], default=None,
                        help="審判の粒度。turn=ターン単位IQL(§8.6.7案B)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.iql import IQLConfig, train_iql, train_turn_iql
    from ptcg_rl.soft_distill_v3.model import (
        ModelConfig,
        SoftDistillV3,
        load_checkpoint,
    )
    from ptcg_rl.utils import load_config

    cfg = load_config(args.config)
    data_cfg = dict(cfg.get("data", {}))
    iql_values = dict(cfg.get("iql", {}))
    output_cfg = dict(cfg.get("output", {}))
    iql_values["seed"] = int(cfg.get("seed", 42))
    granularity = args.granularity or str(cfg.get("granularity", "decision"))
    if args.epochs is not None:
        iql_values["epochs"] = args.epochs
    if args.batch_size is not None:
        iql_values["batch_size"] = args.batch_size
    if args.tau_expectile is not None:
        iql_values["tau_expectile"] = args.tau_expectile

    pattern = args.expert_glob or data_cfg.get(
        "expert_glob", "data/human_replay/pokemon-tcg-ai-battle/shard_*.pt"
    )
    samples = load_human_samples(pattern)
    if not samples:
        raise SystemExit(f"人間リプレイ教師データがありません: {pattern}")

    device = str(cfg.get("device", "auto"))
    load_device = "cpu" if device == "auto" else device
    init_path = args.init or cfg.get("init")
    if init_path:
        net, payload = load_checkpoint(init_path, load_device)
        net.train()
        print(f"[iql] エンコーダ初期化 <- {init_path} "
              f"(epoch={payload.get('epoch')} best_val={payload.get('best_val')})")
    else:
        net = SoftDistillV3(ModelConfig(**dict(cfg.get("model", {})))).to(load_device)
        print("[iql] エンコーダをランダム初期化（init未指定）")

    out = args.out or output_cfg.get(
        "checkpoint", f"decks/{args.deck}/models/iql_phi_v1.pt"
    )
    tb_dir = (
        f"decks/{args.deck}/runs/{args.run_name}" if args.run_name
        else output_cfg.get("tensorboard", f"decks/{args.deck}/runs/iql_phi_v1")
    )

    won = sum(int(bool(s.get("won"))) for s in samples)
    print(f"[iql] samples={len(samples)} 勝者側={won} ({won / len(samples):.1%}) "
          f"granularity={granularity}")

    runner = train_turn_iql if granularity == "turn" else train_iql
    runner(
        samples=samples,
        net=net,
        cfg=IQLConfig(**iql_values),
        save_path=out,
        tb_dir=tb_dir,
        device=device,
    )
    print(f"[iql] 学習完了 -> {out}")


if __name__ == "__main__":
    main()
