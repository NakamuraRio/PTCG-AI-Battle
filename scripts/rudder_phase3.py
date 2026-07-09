#!/usr/bin/env python
"""RUDDER Phase 3 off-policy evaluationを実行する。"""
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
    parser.add_argument("--config", default="configs/rudder_phase3.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=None)
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    from ptcg_rl.rudder.phase3 import Phase3Config, run_phase3
    from ptcg_rl.utils import load_config

    raw = dict(load_config(args.config))
    data = dict(raw.pop("data", {}))
    evaluation = dict(raw.pop("evaluation", {}))
    output = dict(raw.pop("output", {}))
    deck_key = args.deck.lower()
    values = {
        **raw,
        **evaluation,
        "phase1_dir": data.get(
            "phase1_dir", f"data/rudder/{args.deck}/phase1_v1"
        ),
        "phase2_metrics_path": data.get(
            "phase2_metrics",
            f"results/{deck_key}_rudder_phase2_metrics.json",
        ),
        "attributions_path": data.get(
            "attributions",
            f"data/rudder/{args.deck}/phase2_attributions.pt",
        ),
        "cache_path": data.get(
            "cache_path", f"data/rudder/{args.deck}/phase3_ope_cache.pt"
        ),
        "metrics_path": output.get(
            "metrics", f"results/{deck_key}_rudder_phase3_metrics.json"
        ),
        "report_path": output.get(
            "report", f"results/{deck_key}_rudder_phase3_report.md"
        ),
    }
    if args.deck != "Alakazam":
        values.update({
            "phase1_dir": f"data/rudder/{args.deck}/phase1_v1",
            "phase2_metrics_path": (
                f"results/{deck_key}_rudder_phase2_metrics.json"
            ),
            "attributions_path": (
                f"data/rudder/{args.deck}/phase2_attributions.pt"
            ),
            "cache_path": f"data/rudder/{args.deck}/phase3_ope_cache.pt",
            "metrics_path": f"results/{deck_key}_rudder_phase3_metrics.json",
            "report_path": f"results/{deck_key}_rudder_phase3_report.md",
        })
    if args.device is not None:
        values["device"] = args.device
    if args.batch_size is not None:
        values["batch_size"] = args.batch_size
    if args.bootstrap_samples is not None:
        values["bootstrap_samples"] = args.bootstrap_samples
    if args.max_games is not None:
        values["max_games"] = args.max_games
    if args.allow_provisional:
        values["allow_provisional"] = True

    cfg = Phase3Config(**values)
    result = run_phase3(cfg, rebuild_cache=args.rebuild_cache)
    print(
        f"[RUDDER Phase3] completed pass={result['phase3_passed']} "
        f"metrics={cfg.metrics_path} report={cfg.report_path}"
    )


if __name__ == "__main__":
    main()
