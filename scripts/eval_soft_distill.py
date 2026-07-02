#!/usr/bin/env python
"""Soft Distillation v3チェックポイントをルールベース4種で評価。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deck", default="Alakazam")
    parser.add_argument(
        "--checkpoint",
        default="decks/Alakazam/models/bc_soft_distill_v3.pt",
    )
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--history-events", type=int, default=96)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from ptcg_rl.envs import load_deck, play_game
    from ptcg_rl.eval.rule_based_opponents import load_all_opponents
    from ptcg_rl.soft_distill_v3.model import (
        SoftDistillPolicy,
        load_checkpoint,
    )

    deck = load_deck(f"decks/{args.deck}/deck.csv")
    net, _ = load_checkpoint(args.checkpoint, "cpu")

    print("\n=== ポリシー評価 (Soft Distill v3) ===")
    print(f"  デッキ       : {args.deck}")
    print(f"  チェックポイント: {args.checkpoint}")
    print(f"  試合数/相手  : {args.games}")

    results: dict[str, dict] = {}
    for name, (opponent_deck, opponent_policy) in load_all_opponents().items():
        wins = losses = draws = 0
        turns: list[int] = []
        prizes: list[int] = []
        learner = SoftDistillPolicy(
            net, device="cpu", history_events=args.history_events
        )
        for game_index in range(args.games):
            learner.reset()
            side = game_index % 2
            if side == 0:
                result = play_game(
                    learner, opponent_policy, deck, deck1=opponent_deck
                )
            else:
                result = play_game(
                    opponent_policy, learner, opponent_deck, deck1=deck
                )
            if result.winner < 0:
                draws += 1
            elif result.winner == side:
                wins += 1
            else:
                losses += 1
            turns.append(result.turns)
            final = result.final_obs or {}
            current = final.get("current") or {}
            players = current.get("players") or [{}, {}]
            prize = players[side].get("prize") or []
            prizes.append(6 - len(prize))
        results[name] = {
            "games": args.games,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "winrate": wins / max(args.games, 1),
            "mean_turns": float(np.mean(turns)) if turns else 0.0,
            "mean_prizes_taken": float(np.mean(prizes)) if prizes else 0.0,
        }
    print(f"\n{'対戦相手':<22} {'勝率':>6}  {'平均ターン':>10}  {'平均サイド取得':>14}")
    print("-" * 60)
    for name, res in results.items():
        print(
            f"  {name:<20} {res['winrate']:>5.1%}  "
            f"{res['mean_turns']:>10.1f}  {res['mean_prizes_taken']:>14.2f}  "
            f"({res['wins']}/{res['games']})"
        )
    mean = float(np.mean([x["winrate"] for x in results.values()]))
    print(f"\n  平均勝率 (有効対戦相手): {mean:.1%}")
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"saved -> {path}")


if __name__ == "__main__":
    main()
