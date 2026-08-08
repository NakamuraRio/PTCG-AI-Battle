#!/usr/bin/env python
"""Soft Rule-Score Distillation v3専用教師データ生成。"""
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
    parser.add_argument("--config", default="configs/bc_soft_distill_v3.yaml")
    parser.add_argument("--games", type=int, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--history-events", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--opponents", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--rulebase-dir", default="rulebase",
        help="教師にする decks/<deck>/<dir>/rule_agent_*.py のディレクトリ名。"
             "HydrappleV31 は rulebase(kamitsuorochi実装) / rulebase_port(本家移植)")
    parser.add_argument(
        "--pool", default=None,
        help="相手プール宣言yaml。指定すると --opponents で BC相手や @legacy9 等の"
             "名前付き軸を解決できる（教師データの相手分布を評価軸と揃えるため）")
    args = parser.parse_args()

    from ptcg_rl.soft_distill_v3.data import generate
    from ptcg_rl.utils import load_config

    cfg = load_config(args.config)
    data = dict(cfg.get("data", {}))
    opponents = (
        [x.strip() for x in args.opponents.split(",") if x.strip()]
        if args.opponents else None
    )
    out_dir = args.out_dir or f"data/expert_soft_v3/{args.deck}"
    total = generate(
        deck=args.deck,
        games=args.games if args.games is not None else int(data.get("games", 3000)),
        epsilon=(
            args.epsilon if args.epsilon is not None
            else float(data.get("epsilon", 0.05))
        ),
        opponents=opponents,
        out_dir=out_dir,
        seed=int(cfg.get("seed", 42)),
        shard_size=(
            args.shard_size if args.shard_size is not None
            else int(data.get("shard_size", 20000))
        ),
        history_events=(
            args.history_events if args.history_events is not None
            else int(data.get("history_events", 96))
        ),
        overwrite=args.overwrite,
        rulebase_dir=args.rulebase_dir,
        pool_path=args.pool,
    )
    print(f"[soft-v3] 完了: {total} samples -> {out_dir}")


if __name__ == "__main__":
    main()
