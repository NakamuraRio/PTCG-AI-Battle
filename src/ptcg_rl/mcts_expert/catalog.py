"""Top-deck CSV catalog and prior distribution."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml


@dataclass(frozen=True)
class DeckVariant:
    archetype: str
    name: str
    path: Path
    cards: tuple[int, ...]
    prior: float

    @property
    def counts(self) -> Counter[int]:
        return Counter(self.cards)


class DeckCatalog:
    """Load exact 60-card lists while keeping archetype/variant priors separate."""

    def __init__(
        self,
        variants: Iterable[DeckVariant],
        unknown_prior: float = 0.10,
        smoothing: float = 0.02,
        posterior_temperature: float = 1.5,
    ) -> None:
        items = list(variants)
        if not items:
            raise ValueError("deck catalog must contain at least one variant")
        if not 0.0 <= unknown_prior < 1.0:
            raise ValueError("unknown_prior must be in [0, 1)")
        if not 0.0 < smoothing < 1.0:
            raise ValueError("smoothing must be in (0, 1)")
        if posterior_temperature <= 0:
            raise ValueError("posterior_temperature must be positive")
        for variant in items:
            if len(variant.cards) != 60:
                raise ValueError(
                    f"{variant.path}: deck must contain 60 cards, got {len(variant.cards)}"
                )
            if variant.prior < 0:
                raise ValueError(f"{variant.name}: prior must be non-negative")
        known_mass = sum(v.prior for v in items)
        if known_mass <= 0:
            raise ValueError("sum of known deck priors must be positive")
        scale = (1.0 - unknown_prior) / known_mass
        self.variants = tuple(
            DeckVariant(
                archetype=v.archetype,
                name=v.name,
                path=v.path,
                cards=v.cards,
                prior=v.prior * scale,
            )
            for v in items
        )
        self.unknown_prior = float(unknown_prior)
        self.smoothing = float(smoothing)
        self.posterior_temperature = float(posterior_temperature)
        total_counts: Counter[int] = Counter()
        for variant in self.variants:
            total_counts.update(variant.cards)
        # Meta-frequency is the smoothed fallback likelihood for unseen tech cards.
        denom = sum(total_counts.values()) + 1267
        self.global_card_prob = {
            card_id: (total_counts.get(card_id, 0) + 1.0) / denom
            for card_id in range(1, 1268)
        }

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DeckCatalog":
        manifest_path = Path(path).resolve()
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"invalid deck catalog manifest: {manifest_path}")
        entries = raw.get("decks")
        if not isinstance(entries, list) or not entries:
            raise ValueError("manifest.decks must be a non-empty list")
        variants: list[DeckVariant] = []
        root = manifest_path.parent.parent
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("each manifest.decks entry must be a mapping")
            rel = Path(str(entry["path"]))
            deck_path = rel if rel.is_absolute() else root / rel
            cards = tuple(
                int(line.strip())
                for line in deck_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            archetype = str(entry["archetype"])
            name = str(entry.get("name", deck_path.stem))
            variants.append(
                DeckVariant(
                    archetype=archetype,
                    name=name,
                    path=deck_path.resolve(),
                    cards=cards,
                    prior=float(entry.get("prior", 1.0)),
                )
            )
        return cls(
            variants,
            unknown_prior=float(raw.get("unknown_prior", 0.10)),
            smoothing=float(raw.get("smoothing", 0.02)),
            posterior_temperature=float(raw.get("posterior_temperature", 1.5)),
        )

    def variant(self, name: str) -> DeckVariant:
        for variant in self.variants:
            if variant.name == name:
                return variant
        raise KeyError(name)

