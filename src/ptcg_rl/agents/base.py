"""エージェント共通インターフェース。arena/league はこの契約のみに依存。"""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class Agent(ABC):
    @abstractmethod
    def act(self, obs: np.ndarray, action_mask: np.ndarray) -> int:
        """観測と合法手マスクから行動indexを返す。必ず合法手を返すこと。"""

    def reset(self) -> None:  # 任意: エピソード境界で状態をリセット
        pass
