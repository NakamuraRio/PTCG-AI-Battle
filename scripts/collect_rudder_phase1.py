#!/usr/bin/env python
"""RUDDER Phase 1 trajectoryを収集する。"""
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
    parser.add_argument("--config", default="configs/rudder_phase1.yaml")
    parser.add_argument("--games", type=int, default=None)
    parser.add_argument("--shard-games", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    from ptcg_rl.rudder.collector import (
        BehaviorSpec,
        CollectorConfig,
        collect_dataset,
    )
    from ptcg_rl.utils import load_config

    raw = dict(load_config(args.config))
    data = dict(raw.get("data", {}))
    behavior_values = list(raw.get("behaviors", []))
    behaviors = tuple(BehaviorSpec(
        name=str(item["name"]),
        checkpoint=str(item["checkpoint"]),
        temperature=float(item.get("temperature", 1.0)),
    ) for item in behavior_values)
    opponents = tuple(str(name) for name in data.get("opponents", []))
    cfg = CollectorConfig(
        deck=args.deck,
        games=(
            args.games if args.games is not None
            else int(data.get("games", 8000))
        ),
        shard_games=(
            args.shard_games if args.shard_games is not None
            else int(data.get("shard_games", 100))
        ),
        seed=int(raw.get("seed", 42)),
        history_events=int(data.get("history_events", 96)),
        max_steps=int(data.get("max_steps", 20000)),
        device=args.device or str(raw.get("device", "auto")),
        out_dir=(
            args.out_dir
            or str(data.get(
                "out_dir", f"data/rudder/{args.deck}/phase1_v1"
            ))
        ),
        opponents=opponents,
        behaviors=behaviors,
    )
    result = collect_dataset(
        cfg, overwrite=args.overwrite, resume=args.resume
    )
    print(
        f"[RUDDER Phase1] status={result['status']} "
        f"games={result['completed_games']} "
        f"decisions={result['completed_decisions']} "
        f"out={cfg.out_dir}"
    )


if __name__ == "__main__":
    main()
