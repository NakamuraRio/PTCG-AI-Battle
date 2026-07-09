#!/usr/bin/env python
"""既存soft-v3教師データでRUDDERオフライン成立確認を実行する。"""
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
    parser.add_argument("--config", default="configs/rudder_phase0.yaml")
    parser.add_argument("--expert-glob", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--no-label-shuffle", action="store_true")
    args = parser.parse_args()

    from ptcg_rl.rudder.phase0 import Phase0Config, run_phase0
    from ptcg_rl.utils import load_config

    raw = dict(load_config(args.config))
    data = dict(raw.pop("data", {}))
    output = dict(raw.pop("output", {}))
    model = dict(raw.pop("model", {}))
    train = dict(raw.pop("train", {}))
    controls = dict(raw.pop("controls", {}))
    values = {
        **raw,
        **model,
        **train,
        **controls,
        "expert_glob": data.get(
            "expert_glob", f"data/expert_soft_v3/{args.deck}/shard_*.pt"
        ),
        "cache_path": data.get(
            "cache_path", f"data/rudder/{args.deck}/phase0_compact.pt"
        ),
        "card_hash_bins": int(data.get("card_hash_bins", 32)),
        "attack_hash_bins": int(data.get("attack_hash_bins", 32)),
        "train_fraction": float(data.get("train_fraction", 0.70)),
        "val_fraction": float(data.get("val_fraction", 0.15)),
        "checkpoint_dir": output.get(
            "checkpoint_dir", f"decks/{args.deck}/models/rudder_phase0"
        ),
        "metrics_path": output.get(
            "metrics", f"results/{args.deck.lower()}_rudder_phase0_metrics.json"
        ),
        "report_path": output.get(
            "report", f"results/{args.deck.lower()}_rudder_phase0_report.md"
        ),
    }
    if args.deck != "Alakazam" and args.expert_glob is None:
        values["expert_glob"] = f"data/expert_soft_v3/{args.deck}/shard_*.pt"
        values["cache_path"] = f"data/rudder/{args.deck}/phase0_compact.pt"
        values["checkpoint_dir"] = f"decks/{args.deck}/models/rudder_phase0"
        values["metrics_path"] = (
            f"results/{args.deck.lower()}_rudder_phase0_metrics.json"
        )
        values["report_path"] = (
            f"results/{args.deck.lower()}_rudder_phase0_report.md"
        )
    if args.expert_glob is not None:
        values["expert_glob"] = args.expert_glob
    if args.epochs is not None:
        values["epochs"] = args.epochs
    if args.max_games is not None:
        values["max_games"] = args.max_games
    if args.device is not None:
        values["device"] = args.device
    if args.no_label_shuffle:
        values["label_shuffle_control"] = False
    if "seeds" in values:
        values["seeds"] = tuple(int(seed) for seed in values["seeds"])

    cfg = Phase0Config(**values)
    result = run_phase0(cfg, rebuild_cache=args.rebuild_cache)
    print(
        f"[RUDDER Phase0] completed pass={result['phase0_passed']} "
        f"metrics={cfg.metrics_path} report={cfg.report_path}"
    )


if __name__ == "__main__":
    main()
