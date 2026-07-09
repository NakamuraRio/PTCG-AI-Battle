#!/usr/bin/env python
"""Evaluate Opening-Rule / Midgame-PPO / Critical-PIMC-MCTS."""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mcts_expert_v1.yaml")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument(
        "--opponents",
        default="dragapult,ionos,mega_lucario,mega_abomasnow",
    )
    parser.add_argument("--time-budget", type=float, default=None)
    parser.add_argument("--determinizations", type=int, default=None)
    parser.add_argument("--simulations", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--state",
        default=None,
        help="ゲーム単位resume state。省略時はOUTと同じ場所の*.state.json",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _evaluation_spec(args: argparse.Namespace, opponents: list[str]) -> dict:
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    checkpoint_path = Path(str(config["checkpoint"])).resolve()
    return {
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "games_per_opponent": int(args.games),
        "opponents": opponents,
        "time_budget": args.time_budget,
        "determinizations": args.determinizations,
        "simulations": args.simulations,
    }


def _state_path(args: argparse.Namespace, out: Path | None) -> Path | None:
    if args.state:
        return Path(args.state)
    if out is None:
        return None
    return out.with_name(f"{out.stem}.state.json")


def main() -> None:
    args = parse_args()
    from ptcg_rl.envs import play_game
    from ptcg_rl.eval.rule_based_opponents import load_opponent
    from ptcg_rl.mcts_expert.evaluation import (
        append_game,
        atomic_write_json,
        completed_game_keys,
        prepare_state,
        summarize,
    )
    from ptcg_rl.mcts_expert.router import HybridMCTSPolicy

    opponents = [x.strip() for x in args.opponents.split(",") if x.strip()]
    if not opponents:
        raise ValueError("at least one opponent is required")
    out = Path(args.out) if args.out else None
    state_path = _state_path(args, out)
    spec = _evaluation_spec(args, opponents)
    state, state_mode = prepare_state(
        spec=spec,
        state_path=state_path,
        output_path=out,
        resume=args.resume,
        overwrite=args.overwrite,
    )
    if state_mode == "resumed":
        print(
            f"resume: {len(state['games'])}/{args.games * len(opponents)} games "
            f"from {state_path}",
            flush=True,
        )
    elif args.resume:
        print(
            f"resume state not found; starting a new evaluation: {state_path}",
            flush=True,
        )
    completed = completed_game_keys(state)

    for name in opponents:
        opponent_deck, opponent_policy = load_opponent(name)
        learner = HybridMCTSPolicy(
            args.config,
            time_budget_override=args.time_budget,
            determinizations_override=args.determinizations,
            simulations_override=args.simulations,
        )
        for game_index in range(args.games):
            if (name, game_index) in completed:
                continue
            learner.reset()
            side = game_index % 2
            routing: Counter[str] = Counter()
            phases: Counter[str] = Counter()
            phase_policy: dict[str, Counter[str]] = defaultdict(Counter)
            critical_reasons: Counter[str] = Counter()
            searches = errors = simulations = 0
            search_seconds = 0.0
            final_belief: dict[str, float] = {}

            def tracked(obs: dict) -> list[int]:
                nonlocal searches, errors, simulations, search_seconds, final_belief
                action = learner(obs)
                if learner.last_decision:
                    routing[learner.last_decision.policy] += 1
                    phases[learner.last_decision.phase] += 1
                    phase_policy[learner.last_decision.phase][
                        learner.last_decision.policy
                    ] += 1
                    final_belief = learner.last_decision.belief
                    sr = learner.last_decision.search
                    if sr and learner.last_decision.policy == "mcts":
                        searches += 1
                        errors += sr.errors
                        simulations += sr.simulations
                        search_seconds += sr.elapsed_s
                        critical_reasons.update(learner.last_decision.reasons)
                return action

            if side == 0:
                result = play_game(
                    tracked, opponent_policy, learner.deck, deck1=opponent_deck,
                    record=False,
                )
            else:
                result = play_game(
                    opponent_policy, tracked, opponent_deck, deck1=learner.deck,
                    record=False,
                )
            outcome = (
                "draw" if result.winner < 0
                else ("win" if result.winner == side else "loss")
            )
            record = {
                "opponent": name,
                "game_index": game_index,
                "side": side,
                "winner": result.winner,
                "outcome": outcome,
                "turns": result.turns,
                "routing": dict(routing),
                "phases": dict(phases),
                "phase_policy": {
                    phase: dict(counts)
                    for phase, counts in phase_policy.items()
                },
                "critical_reasons": dict(critical_reasons),
                "final_belief": final_belief,
                "searches": searches,
                "search_errors": errors,
                "search_simulations": simulations,
                "search_seconds": search_seconds,
            }
            append_game(state, record)
            completed.add((name, game_index))
            results = summarize(state, opponents, args.games)
            if state_path:
                atomic_write_json(state_path, state)
            if out:
                atomic_write_json(out, results)
            done = len(state["games"])
            target = args.games * len(opponents)
            summary = results[name]
            print(
                f"[{done}/{target}] {name} game={game_index + 1}/{args.games} "
                f"side={side} {outcome} | "
                f"累計={summary['wins']}/{summary['games']} "
                f"({summary['winrate']:.1%}) searches={searches} errors={errors}",
                flush=True,
            )

    results = summarize(state, opponents, args.games)
    for name in opponents:
        summary = results[name]
        print(
            f"{name:<18} {summary['wins']}/{summary['games']} "
            f"({summary['winrate']:.1%}) routing={summary['routing']} "
            f"searches={summary['searches']} errors={summary['search_errors']}",
            flush=True,
        )
    if state_path:
        atomic_write_json(state_path, state)
    if out:
        atomic_write_json(out, results)
        print(f"saved -> {out}")
        print(f"resume state -> {state_path}")


if __name__ == "__main__":
    main()
