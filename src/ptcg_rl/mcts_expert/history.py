"""Branch-safe public event history shared by Rule/PPO/MCTS routing."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field


@dataclass
class PublicHistory:
    max_events: int = 96
    events: list[dict] = field(default_factory=list)
    last_turn: int | None = None

    def reset(self) -> None:
        self.events.clear()
        self.last_turn = None

    def observe(self, obs: dict) -> tuple[dict, ...]:
        cur = obs.get("current") or {}
        turn = int(cur.get("turn", 0))
        if self.last_turn is not None and turn < self.last_turn:
            self.reset()
        if turn == 0 and self.last_turn not in (None, 0):
            self.reset()
        self.last_turn = turn
        self.events.extend(deepcopy(obs.get("logs") or []))
        if len(self.events) > self.max_events:
            self.events = self.events[-self.max_events :]
        return self.snapshot()

    def snapshot(self) -> tuple[dict, ...]:
        return tuple(deepcopy(self.events))


def append_events(
    history: tuple[dict, ...],
    logs: list[dict] | None,
    max_events: int = 96,
) -> tuple[dict, ...]:
    merged = list(history)
    merged.extend(deepcopy(logs or []))
    return tuple(merged[-max_events:])
