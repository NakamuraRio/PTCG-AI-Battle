"""Ensemble determinized PUCT over the official forward model."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from ..envs import sdk_adapter
from .actions import SearchAction, generate_actions
from .belief import DeckBelief, Determinization
from .evaluator import PolicyOutput, V3Evaluator
from .heuristics import state_value as _state_value
from .history import append_events


@dataclass
class Edge:
    action: SearchAction
    child: "Node | None" = None
    visits: int = 0
    total: float = 0.0

    @property
    def q(self) -> float:
        return self.total / self.visits if self.visits else 0.0


@dataclass
class Node:
    state: Any
    obs: dict
    history: tuple[dict, ...]
    hands: dict[int, tuple[int, ...]]
    value: float = 0.0
    visits: int = 0
    total: float = 0.0
    expanded: bool = False
    terminal: bool = False
    edges: list[Edge] = field(default_factory=list)
    # Progressive Widening 用: prior降順の候補リザーバ。edges は訪問数に応じて
    # この先頭から遅延追加される（turn_puct H6）。空なら従来通り全edges即時展開。
    candidates: list = field(default_factory=list)


@dataclass(frozen=True)
class SearchResult:
    action: tuple[int, ...] | None
    elapsed_s: float
    determinizations: int
    simulations: int
    errors: int
    visits: dict[tuple[int, ...], int]
    q_mean: dict[tuple[int, ...], float]
    q_std: dict[tuple[int, ...], float]
    selected_score: float | None


class PIMCPUCT:
    def __init__(
        self,
        evaluator: V3Evaluator,
        belief: DeckBelief,
        our_deck: list[int],
        cfg: dict,
        history_events: int = 96,
    ) -> None:
        self.evaluator = evaluator
        self.belief = belief
        self.our_deck = list(our_deck)
        self.cfg = cfg
        self.max_actions = int(cfg.get("max_actions", 32))
        self.c_puct = float(cfg.get("c_puct", 1.5))
        self.risk_lambda = float(cfg.get("risk_lambda", 0.2))
        self.history_events = int(history_events)

    def search(
        self,
        obs: dict,
        history: tuple[dict, ...],
        time_budget_s: float,
        determinizations: int | None = None,
        simulations_per_determinization: int | None = None,
    ) -> SearchResult:
        started = time.perf_counter()
        deadline = started + max(0.0, time_budget_s)
        n_det = int(
            determinizations
            if determinizations is not None
            else self.cfg.get("determinizations", 16)
        )
        sims_cap = int(
            simulations_per_determinization
            if simulations_per_determinization is not None
            else self.cfg.get("simulations_per_determinization", 256)
        )
        root_index = int(obs["current"]["yourIndex"])
        aggregate_visits: dict[tuple[int, ...], int] = {}
        q_samples: dict[tuple[int, ...], list[float]] = {}
        completed = simulations = errors = 0
        api, _ = sdk_adapter.load_sdk()
        root_observation = api.to_observation_class(obs)

        for det_index in range(max(1, n_det)):
            now = time.perf_counter()
            if now >= deadline:
                break
            try:
                determination = self.belief.sample_determinization(
                    obs, root_index, self.our_deck
                )
            except Exception:
                errors += 1
                continue
            remaining_slots = max(1, n_det - det_index)
            det_deadline = min(
                deadline,
                now + max(0.001, (deadline - now) / remaining_slots),
            )
            try:
                visits, qs, ran = self._run_tree(
                    root_observation,
                    obs,
                    history,
                    root_index,
                    determination,
                    det_deadline,
                    sims_cap,
                )
                completed += 1
                simulations += ran
                for action, value in visits.items():
                    aggregate_visits[action] = aggregate_visits.get(action, 0) + value
                for action, value in qs.items():
                    q_samples.setdefault(action, []).append(value)
            except Exception:
                errors += 1

        q_mean: dict[tuple[int, ...], float] = {}
        q_std: dict[tuple[int, ...], float] = {}
        total_visits = max(sum(aggregate_visits.values()), 1)
        best_action: tuple[int, ...] | None = None
        best_score: float | None = None
        for action, visits in aggregate_visits.items():
            samples = q_samples.get(action, [0.0])
            mean = sum(samples) / len(samples)
            variance = sum((x - mean) ** 2 for x in samples) / len(samples)
            std = math.sqrt(variance)
            q_mean[action] = mean
            q_std[action] = std
            robust_q = mean - self.risk_lambda * std
            score = visits / total_visits + 0.25 * robust_q
            if best_score is None or score > best_score:
                best_action, best_score = action, score

        return SearchResult(
            action=best_action,
            elapsed_s=time.perf_counter() - started,
            determinizations=completed,
            simulations=simulations,
            errors=errors,
            visits=aggregate_visits,
            q_mean=q_mean,
            q_std=q_std,
            selected_score=best_score,
        )

    def _run_tree(
        self,
        root_observation: Any,
        root_obs: dict,
        history: tuple[dict, ...],
        root_index: int,
        determination: Determinization,
        deadline: float,
        sims_cap: int,
    ) -> tuple[dict[tuple[int, ...], int], dict[tuple[int, ...], float], int]:
        api, _ = sdk_adapter.load_sdk()
        state = None
        try:
            state = api.search_begin(root_observation, **determination.search_kwargs())
            root_hands = {
                root_index: tuple(_hand_ids(root_obs, root_index)),
                1 - root_index: determination.opponent_hand,
            }
            root = Node(
                state=state,
                obs=root_obs,
                history=history,
                hands=root_hands,
            )
            self._expand(root, root_index)
            ran = 0
            while ran < sims_cap and time.perf_counter() < deadline:
                self._simulate(root, root_index)
                ran += 1
            visits = {edge.action.indices: edge.visits for edge in root.edges}
            qs = {
                edge.action.indices: (
                    edge.q if edge.visits else root.value
                )
                for edge in root.edges
            }
            return visits, qs, ran
        finally:
            if state is not None:
                api.search_end()

    def _simulate(self, root: Node, root_index: int) -> None:
        api, _ = sdk_adapter.load_sdk()
        node = root
        nodes = [root]
        edges: list[Edge] = []
        while node.expanded and not node.terminal and node.edges:
            edge = self._select(node, root_index)
            edges.append(edge)
            if edge.child is None:
                child_state = api.search_step(
                    node.state.searchId, list(edge.action.indices)
                )
                child_obs = asdict(child_state.observation)
                child_history = append_events(
                    node.history,
                    child_obs.get("logs"),
                    self.history_events,
                )
                hands = dict(node.hands)
                acting = int(child_obs["current"]["yourIndex"])
                visible_hand = _hand_ids(child_obs, acting)
                if visible_hand:
                    hands[acting] = tuple(visible_hand)
                child = Node(
                    state=child_state,
                    obs=child_obs,
                    history=child_history,
                    hands=hands,
                )
                edge.child = child
                node = child
                nodes.append(child)
                self._expand(child, root_index)
                break
            node = edge.child
            nodes.append(node)
        value = node.value
        for visited_node in nodes:
            visited_node.visits += 1
            visited_node.total += value
        for visited_edge in edges:
            visited_edge.visits += 1
            visited_edge.total += value

    def _select(self, node: Node, root_index: int) -> Edge:
        mover = int(node.obs["current"]["yourIndex"])
        sqrt_n = math.sqrt(node.visits + 1)
        best: Edge | None = None
        best_score = -float("inf")
        for edge in node.edges:
            q = edge.q if edge.visits else node.value
            signed_q = q if mover == root_index else -q
            u = self.c_puct * edge.action.prior * sqrt_n / (1 + edge.visits)
            score = signed_q + u
            if score > best_score:
                best, best_score = edge, score
        if best is None:
            raise RuntimeError("cannot select from an empty node")
        return best

    def _expand(self, node: Node, root_index: int) -> None:
        cur = node.obs.get("current") or {}
        result = int(cur.get("result", -1))
        if result >= 0:
            node.terminal = True
            node.expanded = True
            node.value = (
                0.0 if result == 2 else (1.0 if result == root_index else -1.0)
            )
            return
        mover = int(cur["yourIndex"])
        heuristic = _state_value(node.obs, root_index)
        opponent_hand = list(node.hands.get(1 - mover, ()))
        policy: PolicyOutput | None = None
        try:
            policy = self.evaluator.evaluate(
                node.obs, node.history, opponent_hand_ids=opponent_hand
            )
        except Exception:
            policy = None
        if policy is None:
            node.value = heuristic
        elif mover == root_index:
            node.value = 0.70 * policy.value + 0.30 * heuristic
        else:
            # The actor is Alakazam-specific; use it only as a weak signal on
            # opponent nodes and let minimax plus the board heuristic dominate.
            node.value = 0.20 * (-policy.value) + 0.80 * heuristic
        actions = generate_actions(
            node.obs,
            policy,
            max_actions=self.max_actions,
            neural_prior=(mover == root_index),
        )
        node.edges = [Edge(action=action) for action in actions]
        node.expanded = True


def _hand_ids(obs: dict, player: int) -> list[int]:
    players = (obs.get("current") or {}).get("players") or []
    if not 0 <= player < len(players):
        return []
    return [
        int(card.get("id", 0))
        for card in (players[player].get("hand") or [])
        if card
    ]


