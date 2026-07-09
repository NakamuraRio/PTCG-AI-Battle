"""Crash-safe per-game persistence and resumable hybrid evaluation summaries."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SCHEMA = "hybrid-mcts-eval-v2"


def atomic_write_json(path: str | Path, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(target)


def create_state(spec: dict) -> dict:
    return {"schema": SCHEMA, "spec": spec, "games": []}


def prepare_state(
    *,
    spec: dict,
    state_path: str | Path | None,
    output_path: str | Path | None,
    resume: bool,
    overwrite: bool,
) -> tuple[dict, str]:
    """Create or load evaluation state without silently losing game records."""
    state_target = Path(state_path) if state_path is not None else None
    output_target = Path(output_path) if output_path is not None else None

    if resume:
        if state_target is None:
            raise ValueError("--resume requires --out or --state")
        if state_target.exists():
            return load_state(state_target, spec), "resumed"
        if output_target is not None and output_target.exists():
            raise FileNotFoundError(
                f"resume state not found: {state_target}. "
                f"The summary output already exists: {output_target}. "
                "A summary alone does not contain per-game records and cannot be "
                "resumed safely. Restart with --overwrite (without --resume), "
                "or use a new --out path."
            )
        return create_state(spec), "started"

    protected = [
        path
        for path in (output_target, state_target)
        if path is not None and path.exists()
    ]
    if protected and not overwrite:
        names = ", ".join(str(path) for path in protected)
        raise FileExistsError(
            f"evaluation output already exists: {names}. "
            "Use --resume, --overwrite, or a new OUT path."
        )
    return create_state(spec), "started"


def load_state(path: str | Path, expected_spec: dict) -> dict:
    state_path = Path(path)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("schema") != SCHEMA:
        raise ValueError(
            f"resume state schema mismatch: {state.get('schema')!r} != {SCHEMA!r}"
        )
    actual_spec = state.get("spec")
    if actual_spec != expected_spec:
        raise ValueError(
            "resume settings do not match saved evaluation state.\n"
            f"saved={actual_spec}\ncurrent={expected_spec}"
        )
    if not isinstance(state.get("games"), list):
        raise ValueError("resume state games must be a list")
    _validate_unique_games(state["games"])
    return state


def completed_game_keys(state: dict) -> set[tuple[str, int]]:
    return {
        (str(record["opponent"]), int(record["game_index"]))
        for record in state.get("games", [])
    }


def append_game(state: dict, record: dict) -> None:
    key = (str(record["opponent"]), int(record["game_index"]))
    if key in completed_game_keys(state):
        raise ValueError(f"duplicate game record: {key}")
    state["games"].append(record)


def _validate_unique_games(records: list[dict]) -> None:
    keys = [(str(x["opponent"]), int(x["game_index"])) for x in records]
    if len(keys) != len(set(keys)):
        raise ValueError("resume state contains duplicate game records")


def _merge_nested_counter(
    aggregate: dict[str, Counter[str]],
    nested: dict[str, dict[str, int]],
) -> None:
    for outer, values in nested.items():
        aggregate[str(outer)].update(
            {str(key): int(value) for key, value in values.items()}
        )


def summarize(
    state: dict,
    opponents: list[str],
    target_games: int,
) -> dict[str, dict[str, Any]]:
    by_opponent: dict[str, list[dict]] = defaultdict(list)
    for record in state.get("games", []):
        by_opponent[str(record["opponent"])].append(record)

    output: dict[str, dict[str, Any]] = {}
    for opponent in opponents:
        records = sorted(
            by_opponent.get(opponent, []),
            key=lambda item: int(item["game_index"]),
        )
        wins = sum(record["outcome"] == "win" for record in records)
        losses = sum(record["outcome"] == "loss" for record in records)
        draws = sum(record["outcome"] == "draw" for record in records)
        routing: Counter[str] = Counter()
        phases: Counter[str] = Counter()
        reasons: Counter[str] = Counter()
        phase_policy: dict[str, Counter[str]] = defaultdict(Counter)
        belief_sum: Counter[str] = Counter()
        searches = errors = simulations = 0
        search_seconds = 0.0
        turns: list[int] = []
        for record in records:
            routing.update(record.get("routing") or {})
            phases.update(record.get("phases") or {})
            reasons.update(record.get("critical_reasons") or {})
            _merge_nested_counter(phase_policy, record.get("phase_policy") or {})
            belief_sum.update(record.get("final_belief") or {})
            searches += int(record.get("searches", 0))
            errors += int(record.get("search_errors", 0))
            simulations += int(record.get("search_simulations", 0))
            search_seconds += float(record.get("search_seconds", 0.0))
            turns.append(int(record.get("turns", 0)))
        n = len(records)
        mean_belief = {
            key: value / n for key, value in belief_sum.items()
        } if n else {}
        output[opponent] = {
            "games": n,
            "target_games": int(target_games),
            "complete": n >= target_games,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "winrate": wins / max(n, 1),
            "mean_turns": sum(turns) / max(len(turns), 1),
            "routing": dict(routing),
            "phases": dict(phases),
            "phase_policy": {
                phase: dict(counts) for phase, counts in phase_policy.items()
            },
            "critical_reasons": dict(reasons),
            "mean_final_belief": mean_belief,
            "searches": searches,
            "search_errors": errors,
            "search_simulations": simulations,
            "search_seconds": search_seconds,
        }
    return output
