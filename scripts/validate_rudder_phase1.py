#!/usr/bin/env python
"""RUDDER Phase 1 shardの完全性を検証する。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "out_dir", nargs="?",
        default="data/rudder/Alakazam/phase1_v1",
    )
    args = parser.parse_args()

    from ptcg_rl.rudder.collector import validate_dataset

    result = validate_dataset(args.out_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
