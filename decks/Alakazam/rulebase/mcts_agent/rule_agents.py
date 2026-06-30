"""Wrappers for official rule-based agents (used as evaluation opponents)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent
_KERNELS = _ROOT / "kernels"

_KERNEL_DIRS = {
    "dragapult": "a-sample-rule-based-agent-dragapult-ex-deck",
    "mega_lucario": "a-sample-rule-based-agent-mega-lucario-ex-deck",
    "iono": "a-sample-rule-based-agent-iono-s-deck",
    "mega_abomasnow": "a-sample-rule-based-agent-mega-abomasnow-ex-deck",
    "alakazam": "a-sample-rule-based-agent-alakazam-deck",
}

# Matches the file-based deck loading block common to all official agents:
#   file_path = "deck.csv"
#   ...
#   my_deck.append(int(csv[i]))
_DECK_LOAD_PATTERN = re.compile(
    r'file_path\s*=\s*"deck\.csv".*?my_deck\.append\(int\(csv\[i\]\)\)',
    re.DOTALL,
)


def _get_agent_code(deck_name: str) -> str:
    kernel_dir = _KERNELS / _KERNEL_DIRS[deck_name]
    py_file = kernel_dir / f"rule_agent_{deck_name}.py"
    if not py_file.exists():
        raise FileNotFoundError(f"Rule agent code not found: {py_file}")
    return py_file.read_text(encoding="utf-8")


def make_rule_agent(deck: list[int], deck_name: str = "dragapult"):
    """Return a callable rule-based agent for the given deck.

    The agent is fully isolated in its own namespace so that multiple agents
    can coexist without shared global state.

    Args:
        deck: 60-card deck (list of card IDs).
        deck_name: One of dragapult / mega_lucario / iono / mega_abomasnow / alakazam.
    """
    if deck_name not in _KERNEL_DIRS:
        raise ValueError(f"Unknown deck_name: {deck_name}. Choose from {list(_KERNEL_DIRS)}")

    code = _get_agent_code(deck_name)

    # Replace file-based deck loading with the provided deck list
    replacement = f"my_deck = {deck!r}"
    patched, n = _DECK_LOAD_PATTERN.subn(replacement, code)
    if n == 0:
        raise RuntimeError(f"Could not find deck-loading block in rule agent code for '{deck_name}'")

    namespace: dict = {}
    exec(compile(patched, f"<rule_agent_{deck_name}>", "exec"), namespace)  # noqa: S102
    agent_fn = namespace.get("agent")
    if agent_fn is None:
        raise RuntimeError(f"No 'agent' function found in rule agent code for '{deck_name}'")
    return agent_fn
