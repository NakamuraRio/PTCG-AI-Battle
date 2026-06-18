"""自己対戦の対戦相手プール管理。

最新方策同士だけで回すと方策崩壊（じゃんけん的振動・忘却）が起きやすい。
過去スナップショットを保持し、そこからサンプルした相手と戦わせることで安定させる
（AlphaStar/OpenAI Five のリーグ学習の簡易版）。
"""
from __future__ import annotations
import copy
from typing import Optional
import numpy as np


class League:
    def __init__(self, pool_size: int = 10, sampling: str = "prioritized_quality",
                 seed: Optional[int] = None) -> None:
        self.pool_size = pool_size
        self.sampling = sampling
        self._snapshots: list[dict] = []   # state_dict のコピー
        self._quality: list[float] = []     # 相手としての有用度（敗北で上昇）
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self._snapshots)

    def add_snapshot(self, state_dict: dict) -> None:
        self._snapshots.append(copy.deepcopy(state_dict))
        self._quality.append(1.0)
        if len(self._snapshots) > self.pool_size:
            # 最古を捨てる（FIFO）。品質重みで捨てる戦略も可
            self._snapshots.pop(0)
            self._quality.pop(0)

    def sample_opponent(self) -> Optional[dict]:
        if not self._snapshots:
            return None
        n = len(self._snapshots)
        if self.sampling == "latest":
            idx = n - 1
        elif self.sampling == "uniform":
            idx = int(self._rng.integers(n))
        else:  # prioritized_quality: 苦戦した相手ほど選ばれやすい
            w = np.asarray(self._quality, dtype=np.float64)
            idx = int(self._rng.choice(n, p=w / w.sum()))
        return self._snapshots[idx]

    def report_result(self, opponent_idx: int, learner_won: bool) -> None:
        """学習側が負けた相手の品質を上げ、勝てた相手は下げる。"""
        if 0 <= opponent_idx < len(self._quality):
            self._quality[opponent_idx] *= (0.95 if learner_won else 1.1)
            self._quality[opponent_idx] = max(0.1, self._quality[opponent_idx])
