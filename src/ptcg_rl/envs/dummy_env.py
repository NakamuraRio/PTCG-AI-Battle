"""SDK未取得でも動くダミー対戦環境。

目的: PPO/IL/arena の配線を実環境抜きで検証する（常時グリーンの土台）。
実環境と同じ契約を満たす:
  - Gymnasium API (reset/step)
  - 状態依存の合法手マスク action_masks()
  - 不完全情報・確率性を模した観測ノイズと終端
本物の戦略性は無い。実SDK導入時は PTCGEnv に差し替える。
"""
from __future__ import annotations
from typing import Any, Optional
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class DummyPTCGEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, obs_dim: int = 64, num_actions: int = 16,
                 max_turns: int = 40, seed: Optional[int] = None) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.max_turns = int(max_turns)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        self.action_space = spaces.Discrete(self.num_actions)
        self._rng = np.random.default_rng(seed)
        self._turn = 0
        self._mask = np.ones(self.num_actions, dtype=bool)
        self._hidden = self._rng.standard_normal(self.obs_dim).astype(np.float32)

    # --- 合法手マスク: 状態依存で一部の行動を非合法化（不完全情報の要） ---
    def action_masks(self) -> np.ndarray:
        return self._mask.copy()

    def _resample_mask(self) -> None:
        k = self._rng.integers(1, self.num_actions + 1)
        idx = self._rng.choice(self.num_actions, size=k, replace=False)
        m = np.zeros(self.num_actions, dtype=bool)
        m[idx] = True
        self._mask = m

    def _obs(self) -> np.ndarray:
        # 隠れ状態 + 観測ノイズ（不完全情報の模擬）
        noise = self._rng.standard_normal(self.obs_dim).astype(np.float32) * 0.1
        return (self._hidden + noise).astype(np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._turn = 0
        self._hidden = self._rng.standard_normal(self.obs_dim).astype(np.float32)
        self._resample_mask()
        return self._obs(), {"action_mask": self.action_masks()}

    def step(self, action: int):
        if not self._mask[action]:
            # 非合法手はペナルティ（学習側はマスクで回避する想定）
            return self._obs(), -1.0, False, False, {"illegal": True,
                                                      "action_mask": self.action_masks()}
        self._turn += 1
        # 報酬: 隠れ状態との整合度に応じた確率的シグナル
        signal = float(np.tanh(self._hidden[action % self.obs_dim]))
        reward = signal + float(self._rng.standard_normal()) * 0.05
        self._hidden += self._rng.standard_normal(self.obs_dim).astype(np.float32) * 0.05
        self._resample_mask()
        terminated = self._turn >= self.max_turns
        info: dict[str, Any] = {"action_mask": self.action_masks()}
        return self._obs(), reward, terminated, False, info
