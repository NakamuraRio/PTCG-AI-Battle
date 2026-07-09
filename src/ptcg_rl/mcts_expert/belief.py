"""Bayesian deck recognition and card-conserving hidden-state sampling."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .catalog import DeckCatalog, DeckVariant


class IncompatibleDeck(ValueError):
    pass


@dataclass(frozen=True)
class Determinization:
    variant_name: str
    archetype: str
    your_deck: tuple[int, ...]
    your_prize: tuple[int, ...]
    opponent_deck: tuple[int, ...]
    opponent_prize: tuple[int, ...]
    opponent_hand: tuple[int, ...]
    opponent_active: tuple[int, ...]

    def search_kwargs(self) -> dict[str, list[int]]:
        return {
            "your_deck": list(self.your_deck),
            "your_prize": list(self.your_prize),
            "opponent_deck": list(self.opponent_deck),
            "opponent_prize": list(self.opponent_prize),
            "opponent_hand": list(self.opponent_hand),
            "opponent_active": list(self.opponent_active),
        }


_CARD_SERIAL_PAIRS = (
    ("cardId", "serial"),
    ("cardIdActive", "serialActive"),
    ("cardIdBench", "serialBench"),
    ("cardIdBefore", "serialBefore"),
    ("cardIdAfter", "serialAfter"),
    ("cardIdTarget", "serialTarget"),
)


def _nested_cards(card: dict | None) -> Iterable[dict]:
    if not card:
        return
    yield card
    for key in ("energyCards", "tools", "preEvolution"):
        for child in card.get(key) or []:
            if child:
                yield child


def visible_cards(obs: dict, player: int, include_hand: bool = True) -> list[dict]:
    """Current cards whose identity is visible, without counting zone history."""
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if not 0 <= player < len(players):
        return []
    ps = players[player]
    out: list[dict] = []
    for key in ("active", "bench"):
        for pokemon in ps.get(key) or []:
            out.extend(_nested_cards(pokemon))
    for key in ("discard",):
        out.extend(c for c in (ps.get(key) or []) if c)
    if include_hand:
        out.extend(c for c in (ps.get("hand") or []) if c)
    # A face-up prize is fixed in that zone and must be conserved.
    out.extend(c for c in (ps.get("prize") or []) if c)
    for card in cur.get("stadium") or []:
        if card and int(card.get("playerIndex", -1)) == player:
            out.append(card)
    for card in cur.get("looking") or []:
        if card and int(card.get("playerIndex", player)) == player:
            out.append(card)
    unique: dict[tuple[str, int], dict] = {}
    anonymous = 0
    for card in out:
        serial = card.get("serial")
        if serial is None:
            key = ("anon", anonymous)
            anonymous += 1
        else:
            key = ("serial", int(serial))
        unique[key] = card
    return list(unique.values())


def _counts(cards: Iterable[dict]) -> Counter[int]:
    return Counter(int(card.get("id", 0)) for card in cards if int(card.get("id", 0)) > 0)


def _softmax(logits: dict[str, float], temperature: float) -> dict[str, float]:
    scaled = {k: v / temperature for k, v in logits.items()}
    top = max(scaled.values())
    exp = {k: math.exp(v - top) for k, v in scaled.items()}
    total = sum(exp.values())
    return {k: v / total for k, v in exp.items()}


class DeckBelief:
    """Posterior over exact variants, plus an explicit unknown component."""

    def __init__(self, catalog: DeckCatalog, seed: int = 42) -> None:
        self.catalog = catalog
        self.rng = random.Random(seed)
        self._seen_serials: dict[int, int] = {}
        self._anonymous_seen: Counter[int] = Counter()
        self._posterior: dict[str, float] = {}
        self._last_turn: int | None = None
        self.reset()

    def reset(self) -> None:
        self._seen_serials.clear()
        self._anonymous_seen.clear()
        self._posterior = {
            **{v.name: v.prior for v in self.catalog.variants},
            "unknown": self.catalog.unknown_prior,
        }
        self._last_turn = None

    @property
    def evidence_counts(self) -> Counter[int]:
        out = Counter(self._seen_serials.values())
        out.update(self._anonymous_seen)
        return out

    @property
    def posterior(self) -> dict[str, float]:
        return dict(self._posterior)

    @property
    def archetype_posterior(self) -> dict[str, float]:
        result: Counter[str] = Counter()
        for variant in self.catalog.variants:
            result[variant.archetype] += self._posterior.get(variant.name, 0.0)
        result["unknown"] += self._posterior.get("unknown", 0.0)
        return dict(result)

    @property
    def entropy(self) -> float:
        values = [p for p in self._posterior.values() if p > 0]
        if len(values) <= 1:
            return 0.0
        raw = -sum(p * math.log(p) for p in values)
        return raw / math.log(len(values))

    def _remember(self, card_id: int, serial: int | None) -> None:
        if card_id <= 0:
            return
        if serial is None:
            # Anonymous observations cannot be safely deduplicated; cap by the
            # largest count occurring in any known variant.
            cap = max(v.counts.get(card_id, 0) for v in self.catalog.variants)
            self._anonymous_seen[card_id] = min(
                cap + 1, self._anonymous_seen[card_id] + 1
            )
        else:
            self._seen_serials.setdefault(int(serial), int(card_id))

    def update(self, obs: dict, our_player: int) -> dict[str, float]:
        cur = obs.get("current") or {}
        turn = int(cur.get("turn", 0))
        if self._last_turn is not None and turn < self._last_turn:
            self.reset()
        self._last_turn = turn
        opponent = 1 - our_player
        for card in visible_cards(obs, opponent, include_hand=False):
            self._remember(int(card.get("id", 0)), card.get("serial"))
        for event in obs.get("logs") or []:
            event_player = event.get("playerIndex")
            if event_player is not None and int(event_player) != opponent:
                continue
            for card_key, serial_key in _CARD_SERIAL_PAIRS:
                card_id = int(event.get(card_key) or 0)
                serial = event.get(serial_key)
                if card_id:
                    self._remember(card_id, int(serial) if serial is not None else None)
        self._posterior = self._compute_posterior()
        return self.posterior

    def _compute_posterior(self) -> dict[str, float]:
        evidence = self.evidence_counts
        logits: dict[str, float] = {}
        eps = self.catalog.smoothing
        for variant in self.catalog.variants:
            remaining = variant.counts
            total = 60
            score = math.log(max(variant.prior, 1e-12))
            for card_id, count in sorted(evidence.items()):
                used = 0
                for _ in range(count):
                    available = max(remaining.get(card_id, 0) - used, 0)
                    meta = self.catalog.global_card_prob.get(card_id, 1.0 / 1267)
                    prob = (1.0 - eps) * (available / max(total, 1)) + eps * meta
                    score += math.log(max(prob, 1e-12))
                    if available > 0:
                        used += 1
                        total -= 1
            logits[variant.name] = score
        unknown_score = math.log(max(self.catalog.unknown_prior, 1e-12))
        for card_id, count in evidence.items():
            unknown_score += count * math.log(
                max(self.catalog.global_card_prob.get(card_id, 1.0 / 1267), 1e-12)
            )
        logits["unknown"] = unknown_score
        return _softmax(logits, self.catalog.posterior_temperature)

    def sample_variant(self) -> DeckVariant:
        """Unknown mass is redistributed over known variants for determinization."""
        weights = []
        for variant in self.catalog.variants:
            weights.append(max(self._posterior.get(variant.name, 0.0), 1e-12))
        return self.rng.choices(self.catalog.variants, weights=weights, k=1)[0]

    def sample_determinization(
        self,
        obs: dict,
        our_player: int,
        our_deck: list[int],
        variant: DeckVariant | None = None,
    ) -> Determinization:
        variant = variant or self.sample_variant()
        cur = obs["current"]
        players = cur["players"]
        opponent = 1 - our_player
        your_deck, your_prize, _, _ = _sample_hidden_zones(
            obs=obs,
            player=our_player,
            deck_cards=our_deck,
            rng=self.rng,
            include_hand=False,
            include_active=False,
        )
        opp_deck, opp_prize, opp_hand, opp_active = _sample_hidden_zones(
            obs=obs,
            player=opponent,
            deck_cards=list(variant.cards),
            rng=self.rng,
            include_hand=True,
            include_active=True,
        )
        if len(your_deck) != int(players[our_player]["deckCount"]):
            raise IncompatibleDeck("your deck count mismatch")
        if len(opp_deck) != int(players[opponent]["deckCount"]):
            raise IncompatibleDeck("opponent deck count mismatch")
        return Determinization(
            variant_name=variant.name,
            archetype=variant.archetype,
            your_deck=tuple(your_deck),
            your_prize=tuple(your_prize),
            opponent_deck=tuple(opp_deck),
            opponent_prize=tuple(opp_prize),
            opponent_hand=tuple(opp_hand),
            opponent_active=tuple(opp_active),
        )


def _reconcile_counter(
    deck_cards: list[int],
    fixed_visible: Counter[int],
) -> Counter[int]:
    deck = Counter(deck_cards)
    missing: Counter[int] = Counter()
    for card_id, count in fixed_visible.items():
        if deck.get(card_id, 0) < count:
            missing[card_id] = count - deck.get(card_id, 0)
    for card_id, count in missing.items():
        deck[card_id] += count
        for _ in range(count):
            candidates = [
                cid for cid, n in deck.items()
                if cid != card_id and n > fixed_visible.get(cid, 0)
            ]
            if not candidates:
                raise IncompatibleDeck("cannot reconcile observed cards with deck")
            remove = max(
                candidates,
                key=lambda cid: (deck[cid] - fixed_visible.get(cid, 0), deck[cid]),
            )
            deck[remove] -= 1
            if deck[remove] <= 0:
                del deck[remove]
    return deck


def _sample_hidden_zones(
    obs: dict,
    player: int,
    deck_cards: list[int],
    rng: random.Random,
    include_hand: bool,
    include_active: bool,
) -> tuple[list[int], list[int], list[int], list[int]]:
    cur = obs["current"]
    ps = cur["players"][player]
    current_visible = visible_cards(obs, player, include_hand=True)
    visible_count = _counts(current_visible)
    deck_counter = _reconcile_counter(deck_cards, visible_count)
    for card_id, count in visible_count.items():
        deck_counter[card_id] -= count
        if deck_counter[card_id] <= 0:
            deck_counter.pop(card_id, None)
    pool = list(deck_counter.elements())
    rng.shuffle(pool)

    prize_state = list(ps.get("prize") or [])
    fixed_prize = [int(card.get("id", 0)) if card else None for card in prize_state]
    hidden_prize_count = sum(card_id is None for card_id in fixed_prize)
    hand_count = int(ps.get("handCount", 0)) if include_hand else 0
    facedown_active = bool(
        include_active
        and (ps.get("active") or [])
        and (ps.get("active") or [None])[0] is None
    )
    required = int(ps.get("deckCount", 0)) + hidden_prize_count + hand_count + int(facedown_active)
    if len(pool) < required:
        source = deck_cards or [1]
        pool.extend(rng.choices(source, k=required - len(pool)))
    elif len(pool) > required:
        # `looking` semantics may retain cards in deckCount on some selections.
        # Keep the exact zone sizes required by search_begin.
        pool = pool[:required]

    active: list[int] = []
    if facedown_active:
        try:
            from ..envs import sdk_adapter

            table = sdk_adapter.card_table()
            basic_pos = next(
                i for i, cid in enumerate(pool)
                if table.get(cid) is not None and bool(table[cid].basic)
            )
        except (StopIteration, ImportError):
            basic_pos = 0
        active.append(pool.pop(basic_pos))

    hand = [pool.pop() for _ in range(hand_count)]
    prize_fill = [pool.pop() for _ in range(hidden_prize_count)]
    prize: list[int] = []
    fill_iter = iter(prize_fill)
    for card_id in fixed_prize:
        prize.append(next(fill_iter) if card_id is None else card_id)
    deck_count = int(ps.get("deckCount", 0))
    deck = pool[:deck_count]
    if len(deck) != deck_count:
        raise IncompatibleDeck(
            f"hidden-zone allocation failed: deck={len(deck)} expected={deck_count}"
        )
    return deck, prize, hand, active
