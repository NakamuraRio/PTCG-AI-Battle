"""Hierarchical Opening-Rule / Midgame-PPO / Critical-PIMC-MCTS policy."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import yaml

from ..data.expert_gen import load_rulebase
from ..envs.ptcg_env import load_deck
from .belief import DeckBelief
from .catalog import DeckCatalog
from .evaluator import PolicyOutput, V3Evaluator
from .history import PublicHistory
from .phase import Phase, PhaseClassifier, PhaseDecision
from .search import PIMCPUCT, SearchResult


@dataclass(frozen=True)
class RouterDecision:
    policy: str
    phase: str
    criticality: float
    reasons: tuple[str, ...]
    belief: dict[str, float]
    belief_entropy: float
    ppo_entropy: float
    ppo_top2_gap: float
    search: SearchResult | None = None


def _sanitize(action: list[int] | tuple[int, ...], sel: dict) -> list[int]:
    n = len(sel.get("option") or [])
    clean = [i for i in dict.fromkeys(int(x) for x in action) if 0 <= i < n]
    lo = max(0, min(int(sel.get("minCount", 0)), n))
    hi = max(lo, min(int(sel.get("maxCount", 0)), n))
    if lo <= len(clean) <= hi:
        return clean
    return list(range(lo))


class HybridMCTSPolicy:
    def __init__(
        self,
        config: str | Path = "configs/mcts_expert_v1.yaml",
        *,
        time_budget_override: float | None = None,
        determinizations_override: int | None = None,
        simulations_override: int | None = None,
    ) -> None:
        config_path = Path(config)
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.cfg = cfg
        self.deck_name = str(cfg.get("deck", "Alakazam"))
        self.deck = load_deck(f"decks/{self.deck_name}/deck.csv")
        self.history = PublicHistory(int(cfg.get("history_events", 96)))
        self.catalog = DeckCatalog.from_yaml(cfg["catalog"])
        self.belief = DeckBelief(self.catalog, seed=int(cfg.get("seed", 42)))
        self.phase = PhaseClassifier(cfg.get("phase", {}))
        self.evaluator = V3Evaluator(
            str(cfg["checkpoint"]),
            device=str(cfg.get("device", "cpu")),
        )
        rule_deck, self.rule_policy = load_rulebase(
            self.deck_name, instance=f"hybrid_{id(self)}"
        )
        if Counter(rule_deck) != Counter(self.deck):
            raise ValueError("rule-base deck does not match hybrid deck")
        self.search_cfg = dict(cfg.get("search", {}))
        if determinizations_override is not None:
            self.search_cfg["determinizations"] = int(determinizations_override)
        if simulations_override is not None:
            self.search_cfg["simulations_per_determinization"] = int(
                simulations_override
            )
        self.time_budget_override = time_budget_override
        self.searcher = PIMCPUCT(
            self.evaluator,
            self.belief,
            self.deck,
            self.search_cfg,
            history_events=int(cfg.get("history_events", 96)),
        )
        self.router_cfg = dict(cfg.get("router", {}))
        self.last_decision: RouterDecision | None = None
        self._last_turn: int | None = None
        self._our_player: int | None = None

    def reset(self) -> None:
        self.history.reset()
        self.belief.reset()
        self.phase.reset()
        self.last_decision = None
        self._last_turn = None
        self._our_player = None

    def __call__(self, obs: dict) -> list[int]:
        if obs.get("select") is None:
            self.reset()
            return list(self.deck)
        cur = obs.get("current") or {}
        turn = int(cur.get("turn", 0))
        if self._last_turn is not None and turn < self._last_turn:
            self.reset()
        self._last_turn = turn
        if self._our_player is None:
            self._our_player = int(cur.get("yourIndex", 0))
        our_player = self._our_player
        sel = obs["select"]
        history = self.history.observe(obs)
        posterior = self.belief.update(obs, our_player)

        try:
            ppo = self.evaluator.evaluate(
                obs,
                history,
                opponent_hand_ids=(),
            )
            ppo_action = _sanitize(self.evaluator.greedy_action(obs, ppo), sel)
        except Exception:
            ppo = PolicyOutput((), (), (), (), 0.0, 0.0, 1.0)
            ppo_action = _sanitize([], sel)

        preliminary = self.phase.classify(
            obs,
            ppo_entropy=ppo.entropy,
            ppo_top2_gap=ppo.top2_gap,
        )
        rule_action: list[int] | None = None
        disagreement = False
        if preliminary.phase == Phase.OPENING:
            # Calling the rule policy on every opening decision keeps its
            # pre_turn_log/current_turn_log synchronized even when MCTS overrides.
            try:
                rule_action = _sanitize(self.rule_policy(obs), sel)
                disagreement = rule_action != ppo_action
            except Exception:
                rule_action = None
        decision = self.phase.classify(
            obs,
            ppo_entropy=ppo.entropy,
            ppo_top2_gap=ppo.top2_gap,
            policy_disagreement=disagreement,
        )

        search_result: SearchResult | None = None
        wants_search = decision.critical or decision.phase == Phase.ENDGAME
        if wants_search and self._search_eligible(obs):
            budget = self._time_budget(obs, decision)
            if budget > 0:
                search_result = self.searcher.search(
                    obs,
                    history,
                    time_budget_s=budget,
                )
                if search_result.action is not None:
                    action = _sanitize(search_result.action, sel)
                    self._record(
                        "mcts", decision, posterior, ppo, search_result
                    )
                    return action

        if decision.phase == Phase.OPENING and rule_action is not None:
            self._record("rule", decision, posterior, ppo, search_result)
            return rule_action
        self._record("ppo", decision, posterior, ppo, search_result)
        return ppo_action

    def _search_eligible(self, obs: dict) -> bool:
        if not bool(self.search_cfg.get("enabled", True)):
            return False
        if not obs.get("search_begin_input"):
            return False
        sel = obs.get("select") or {}
        if int(sel.get("context", -1)) != 0:  # SelectContext.MAIN
            return False
        if int(sel.get("maxCount", -1)) != 1:
            return False
        return len(sel.get("option") or []) >= int(
            self.search_cfg.get("min_options", 3)
        )

    def _time_budget(self, obs: dict, decision: PhaseDecision) -> float:
        if self.time_budget_override is not None:
            return max(0.0, float(self.time_budget_override))
        if decision.critical:
            desired = float(self.search_cfg.get("critical_time_s", 8.0))
        else:
            desired = float(self.search_cfg.get("endgame_time_s", 5.0))
        desired = min(desired, float(self.search_cfg.get("max_time_s", 12.0)))
        remaining = obs.get("remainingOverageTime")
        if remaining is None:
            return desired
        floor = float(self.search_cfg.get("overage_floor_s", 60.0))
        spendable = max(0.0, float(remaining) - floor)
        # Preserve enough bank for roughly eight later decisive choices.
        return min(desired, spendable / 8.0)

    def _record(
        self,
        policy: str,
        decision: PhaseDecision,
        posterior: dict[str, float],
        ppo: PolicyOutput,
        search: SearchResult | None,
    ) -> None:
        self.last_decision = RouterDecision(
            policy=policy,
            phase=decision.phase.value,
            criticality=decision.criticality,
            reasons=decision.reasons,
            belief=self.belief.archetype_posterior,
            belief_entropy=self.belief.entropy,
            ppo_entropy=ppo.entropy,
            ppo_top2_gap=ppo.top2_gap,
            search=search,
        )


def make_hybrid_policy(
    config: str | Path = "configs/mcts_expert_v1.yaml",
    **overrides,
) -> Callable[[dict], list[int]]:
    return HybridMCTSPolicy(config, **overrides)
