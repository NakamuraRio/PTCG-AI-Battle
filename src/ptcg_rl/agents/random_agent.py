"""合法手ランダム。ベースライン兼、自己対戦リーグの初期対戦相手。"""
from __future__ import annotations
from typing import Optional
import numpy as np
from .base import Agent


class RandomAgent(Agent):
    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, action_mask: np.ndarray) -> int:  # noqa: ARG002
        legal = np.flatnonzero(action_mask)
        if legal.size == 0:
            return 0  # フォールバック（本来は起こらない）
        return int(self._rng.choice(legal))
