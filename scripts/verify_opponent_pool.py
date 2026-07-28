#!/usr/bin/env python
"""相手プールが実戦で使えることの最終検証（H9 Step8）。

`configs/opponent_pool.yaml` のプールを実際にロードし、学習側エージェントと
1体ずつ対戦させて「相手として成立しているか」を確認する。

  .venv/bin/python scripts/verify_opponent_pool.py \
      --deck Alakazam --checkpoint decks/Alakazam/models/human_bc_v1.pt --games 20
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--checkpoint", default="decks/Alakazam/models/human_bc_v1.pt")
    ap.add_argument("--pool", default="configs/opponent_pool.yaml")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--history-events", type=int, default=96)
    ap.add_argument("--out", default="results/opponent_pool_verify.json")
    args = ap.parse_args()

    from ptcg_rl.envs import load_deck, play_game
    from ptcg_rl.eval.bc_opponents import load_opponent_pool
    from ptcg_rl.soft_distill_v3.model import SoftDistillPolicy, load_checkpoint

    t0 = time.time()
    pool = load_opponent_pool(args.pool, device="cpu",
                              history_events=args.history_events)
    print(f"[verify] プール {len(pool)}体: {list(pool)}", flush=True)

    deck = load_deck(f"decks/{args.deck}/deck.csv")
    net, _ = load_checkpoint(args.checkpoint, "cpu")
    me = SoftDistillPolicy(net, "cpu", args.history_events)

    results: dict[str, dict] = {}
    for name, (odeck, opol) in pool.items():
        w = l = d = 0
        turns: list[int] = []
        errors: list[str] = []
        for gi in range(args.games):
            me.reset()
            reset = getattr(opol, "reset", None)
            if callable(reset):
                reset()
            try:
                if gi % 2 == 0:
                    r = play_game(me, opol, deck, deck1=odeck)
                    side = 0
                else:
                    r = play_game(opol, me, odeck, deck1=deck)
                    side = 1
            except Exception as e:  # noqa: BLE001
                errors.append(f"g{gi}: {type(e).__name__}: {e}")
                continue
            turns.append(r.turns)
            if r.winner < 0:
                d += 1
            elif r.winner == side:
                w += 1
            else:
                l += 1
        results[name] = {
            "wins": w, "losses": l, "draws": d,
            "win_rate": round(w / max(1, args.games - len(errors)), 3),
            "avg_turns": round(statistics.mean(turns), 1) if turns else 0.0,
            "n_errors": len(errors),
            "errors": errors[:3],
            "usable": not errors and (w + l + d) == args.games,
        }
        print(f"[verify] {name:<24} {results[name]}", flush=True)

    report = {
        "learner_deck": args.deck,
        "learner_checkpoint": args.checkpoint,
        "pool_config": args.pool,
        "games_per_opponent": args.games,
        "pool_size": len(pool),
        "bc_opponents": [n for n in pool if n.startswith("bc_")],
        "results": results,
        "all_usable": all(v["usable"] for v in results.values()),
        "mean_win_rate_vs_bc": round(statistics.mean(
            [v["win_rate"] for n, v in results.items() if n.startswith("bc_")]
        ), 3) if any(n.startswith("bc_") for n in pool) else None,
        "mean_win_rate_vs_rule": round(statistics.mean(
            [v["win_rate"] for n, v in results.items() if not n.startswith("bc_")]
        ), 3) if any(not n.startswith("bc_") for n in pool) else None,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"[verify] all_usable={report['all_usable']} -> {out}")


if __name__ == "__main__":
    main()
