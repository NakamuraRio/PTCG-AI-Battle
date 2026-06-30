from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DECKS_DIR = ROOT / "decks"
MANIFEST_PATH = ROOT / "decks.yaml"

DECK_SIZE = 60


def _load_manifest() -> dict:
    data = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "decks" not in data:
        raise ValueError(f"Invalid manifest: {MANIFEST_PATH}")
    return data


def list_deck_names() -> list[str]:
    return sorted(_load_manifest()["decks"].keys())


def resolve_deck_name(name: str | None) -> str:
    manifest = _load_manifest()
    deck_name = name or manifest.get("default", "sample")
    if deck_name not in manifest["decks"]:
        known = ", ".join(list_deck_names())
        raise KeyError(f"Unknown deck '{deck_name}'. Known decks: {known}")
    return deck_name


def deck_path(name: str) -> Path:
    manifest = _load_manifest()
    entry = manifest["decks"][name]
    return DECKS_DIR / entry["file"]


def load_deck_cards(path: Path) -> list[int]:
    cards = [int(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    validate_deck(cards, path.name)
    return cards


def load_deck(name: str | None = None) -> list[int]:
    deck_name = resolve_deck_name(name)
    return load_deck_cards(deck_path(deck_name))


def validate_deck(cards: list[int], label: str = "deck") -> None:
    if len(cards) != DECK_SIZE:
        raise ValueError(f"{label} must contain {DECK_SIZE} cards, got {len(cards)}")


def submit_deck_name() -> str:
    manifest = _load_manifest()
    return manifest.get("submit", manifest.get("default", "sample"))
