"""Monotonic game phase and cross-phase criticality classification."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from ..envs import sdk_adapter


class Phase(str, Enum):
    OPENING = "opening"
    MIDGAME = "midgame"
    ENDGAME = "endgame"


@dataclass(frozen=True)
class PhaseDecision:
    phase: Phase
    criticality: float
    critical: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)


class PhaseClassifier:
    """Feature-based phase with Critical as an independent interrupt overlay."""

    def __init__(self, cfg: dict | None = None) -> None:
        cfg = cfg or {}
        self.primary_line_ids = set(
            int(x) for x in cfg.get("primary_line_ids", [741, 742, 743])
        )
        self.primary_attacker_ids = set(
            int(x) for x in cfg.get("primary_attacker_ids", [743])
        )
        self.opening_min_turn = int(cfg.get("opening_min_turn", 3))
        self.endgame_prizes = int(cfg.get("endgame_prizes", 2))
        self.deckout_cards = int(cfg.get("deckout_cards", 6))
        self.critical_threshold = float(cfg.get("critical_threshold", 2.0))
        self.boss_card_ids = set(int(x) for x in cfg.get("boss_card_ids", [1182]))
        self._opening_complete = False
        self._last_turn: int | None = None

    def reset(self) -> None:
        self._opening_complete = False
        self._last_turn = None

    def classify(
        self,
        obs: dict,
        ppo_entropy: float = 0.0,
        ppo_top2_gap: float = 1.0,
        policy_disagreement: bool = False,
    ) -> PhaseDecision:
        cur = obs.get("current") or {}
        players = cur.get("players") or [{}, {}]
        me = int(cur.get("yourIndex", 0))
        opp = 1 - me
        turn = int(cur.get("turn", 0))
        if self._last_turn is not None and turn < self._last_turn:
            self.reset()
        self._last_turn = turn

        my_prizes = len(players[me].get("prize") or [])
        opp_prizes = len(players[opp].get("prize") or [])
        my_deck = int(players[me].get("deckCount", 60))
        opp_deck = int(players[opp].get("deckCount", 60))
        endgame = (
            min(my_prizes, opp_prizes) <= self.endgame_prizes
            or min(my_deck, opp_deck) <= self.deckout_cards
        )

        field_ids = {
            int(p.get("id", 0))
            for key in ("active", "bench")
            for p in (players[me].get(key) or [])
            if p
        }
        attacker_present = bool(field_ids & self.primary_attacker_ids)
        line_present = bool(field_ids & self.primary_line_ids)
        if turn >= self.opening_min_turn and attacker_present:
            self._opening_complete = True
        if endgame:
            phase = Phase.ENDGAME
        elif not self._opening_complete and (
            turn < self.opening_min_turn or not line_present or not attacker_present
        ):
            phase = Phase.OPENING
        else:
            self._opening_complete = True
            phase = Phase.MIDGAME

        score, reasons = self._criticality(
            obs,
            ppo_entropy=ppo_entropy,
            ppo_top2_gap=ppo_top2_gap,
            policy_disagreement=policy_disagreement,
        )
        return PhaseDecision(
            phase=phase,
            criticality=score,
            critical=score >= self.critical_threshold,
            reasons=tuple(reasons),
        )

    def _criticality(
        self,
        obs: dict,
        ppo_entropy: float,
        ppo_top2_gap: float,
        policy_disagreement: bool,
    ) -> tuple[float, list[str]]:
        cur = obs.get("current") or {}
        sel = obs.get("select") or {}
        players = cur.get("players") or [{}, {}]
        me = int(cur.get("yourIndex", 0))
        opp = 1 - me
        options = sel.get("option") or []
        score = 0.0
        reasons: list[str] = []

        if self._can_win_with_attack(options, players[opp]):
            score += 3.0
            reasons.append("lethal_now")
        if self._opponent_lethal_threat(players[me], players[opp]):
            score += 2.5
            reasons.append("opponent_lethal_threat")
        if self._boss_win_target(options, cur, me):
            score += 2.0
            reasons.append("boss_prize_target")
        if self._irreversible_attach(options, cur, me):
            score += 1.5
            reasons.append("irreversible_attach")
        if self._critical_retreat(options, players[me]):
            score += 1.5
            reasons.append("critical_retreat")
        if policy_disagreement:
            score += 1.0
            reasons.append("rule_ppo_disagreement")
        # Neural uncertainty alone is common in TCG action spaces and must not
        # turn every midgame decision into MCTS. It amplifies an already
        # tactical/irreversible decision (or Rule/PPO disagreement) instead.
        if score > 0.0:
            if ppo_top2_gap < 0.15:
                score += 1.0
                reasons.append("small_policy_gap")
            if ppo_entropy > 0.80:
                score += 1.0
                reasons.append("high_policy_entropy")
        return score, reasons

    @staticmethod
    def _active(ps: dict) -> dict | None:
        active = ps.get("active") or []
        return active[0] if active and active[0] else None

    def _can_win_with_attack(self, options: list[dict], opp: dict) -> bool:
        target = self._active(opp)
        if not target:
            return False
        hp = int(target.get("hp", 0))
        prizes = len(opp.get("prize") or [])
        cdata = sdk_adapter.card_table().get(int(target.get("id", 0)))
        prize_value = 3 if cdata and cdata.megaEx else (2 if cdata and cdata.ex else 1)
        for option in options:
            if int(option.get("type", -1)) != 13:
                continue
            attack = sdk_adapter.attack_table().get(int(option.get("attackId") or 0))
            if attack and int(attack.damage) >= hp and prizes <= prize_value:
                return True
        return False

    def _opponent_lethal_threat(self, mine: dict, opp: dict) -> bool:
        my_active = self._active(mine)
        opp_active = self._active(opp)
        if not my_active or not opp_active:
            return False
        cdata = sdk_adapter.card_table().get(int(opp_active.get("id", 0)))
        if cdata is None:
            return False
        available_energy = len(opp_active.get("energies") or [])
        max_damage = 0
        for attack_id in cdata.attacks:
            attack = sdk_adapter.attack_table().get(int(attack_id))
            if attack and len(attack.energies) <= available_energy + 1:
                max_damage = max(max_damage, int(attack.damage))
        prize_target = sdk_adapter.card_table().get(int(my_active.get("id", 0)))
        prize_value = (
            3 if prize_target and prize_target.megaEx
            else (2 if prize_target and prize_target.ex else 1)
        )
        return (
            max_damage >= int(my_active.get("hp", 0))
            and len(mine.get("prize") or []) <= prize_value
        )

    def _boss_win_target(self, options: list[dict], cur: dict, me: int) -> bool:
        opponent = cur["players"][1 - me]
        prizes = len(opponent.get("prize") or [])
        has_boss = any(
            int(option.get("type", -1)) == 7
            and sdk_adapter.option_card_id(option, cur, me) in self.boss_card_ids
            for option in options
        )
        if not has_boss:
            return False
        for pokemon in opponent.get("bench") or []:
            cdata = sdk_adapter.card_table().get(int(pokemon.get("id", 0)))
            value = 3 if cdata and cdata.megaEx else (2 if cdata and cdata.ex else 1)
            if prizes <= value:
                return True
        return False

    @staticmethod
    def _irreversible_attach(options: list[dict], cur: dict, me: int) -> bool:
        if bool(cur.get("energyAttached")):
            return False
        targets = {
            (int(o.get("inPlayArea") or 0), int(o.get("inPlayIndex") or 0))
            for o in options
            if int(o.get("type", -1)) == 8
        }
        return len(targets) >= 2

    def _critical_retreat(self, options: list[dict], mine: dict) -> bool:
        if not any(int(o.get("type", -1)) == 12 for o in options):
            return False
        active = self._active(mine)
        return bool(
            active
            and int(active.get("maxHp", 0)) > 0
            and int(active.get("hp", 0)) / int(active["maxHp"]) <= 0.5
        )


def normalized_entropy(probabilities: list[float]) -> float:
    values = [p for p in probabilities if p > 0]
    if len(values) <= 1:
        return 0.0
    return -sum(p * math.log(p) for p in values) / math.log(len(values))
