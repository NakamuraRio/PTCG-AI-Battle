#!/usr/bin/env python
"""Phase 1 exact-action trajectoryでRUDDER Phase 2を実行する。"""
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
    parser.add_argument("--config", default="configs/rudder_phase2.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--no-label-shuffle", action="store_true")
    args = parser.parse_args()

    from ptcg_rl.rudder.phase2 import Phase2Config, run_phase2
    from ptcg_rl.utils import load_config

    raw = dict(load_config(args.config))
    data = dict(raw.pop("data", {}))
    output = dict(raw.pop("output", {}))
    model = dict(raw.pop("model", {}))
    train = dict(raw.pop("train", {}))
    controls = dict(raw.pop("controls", {}))
    deck_key = args.deck.lower()
    values = {
        **raw,
        **model,
        **train,
        **controls,
        "phase1_dir": data.get(
            "phase1_dir", f"data/rudder/{args.deck}/phase1_v1"
        ),
        "cache_path": data.get(
            "cache_path", f"data/rudder/{args.deck}/phase2_compact.pt"
        ),
        "attributions_path": data.get(
            "attributions_path",
            f"data/rudder/{args.deck}/phase2_attributions.pt",
        ),
        "card_hash_bins": int(data.get("card_hash_bins", 32)),
        "attack_hash_bins": int(data.get("attack_hash_bins", 32)),
        "train_fraction": float(data.get("train_fraction", 0.70)),
        "val_fraction": float(data.get("val_fraction", 0.15)),
        "checkpoint_dir": output.get(
            "checkpoint_dir", f"decks/{args.deck}/models/rudder_phase2"
        ),
        "metrics_path": output.get(
            "metrics", f"results/{deck_key}_rudder_phase2_metrics.json"
        ),
        "report_path": output.get(
            "report", f"results/{deck_key}_rudder_phase2_report.md"
        ),
    }
    if args.deck != "Alakazam":
        values.update({
            "phase1_dir": f"data/rudder/{args.deck}/phase1_v1",
            "cache_path": f"data/rudder/{args.deck}/phase2_compact.pt",
            "attributions_path": (
                f"data/rudder/{args.deck}/phase2_attributions.pt"
            ),
            "checkpoint_dir": f"decks/{args.deck}/models/rudder_phase2",
            "metrics_path": f"results/{deck_key}_rudder_phase2_metrics.json",
            "report_path": f"results/{deck_key}_rudder_phase2_report.md",
        })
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

    cfg = Phase2Config(**values)
    result = run_phase2(cfg, rebuild_cache=args.rebuild_cache)
    print(
        f"[RUDDER Phase2] completed pass={result['phase2_passed']} "
        f"metrics={cfg.metrics_path} report={cfg.report_path}"
    )


if __name__ == "__main__":
    main()
