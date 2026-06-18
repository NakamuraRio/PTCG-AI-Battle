"""action-mask対応 Actor-Critic と、それを推論に使う PolicyAgent。

不完全情報ゲームの肝: 非合法手のlogitを -inf にしてから分布化することで、
方策が常に合法手のみへ確率を割り当てる（PPOの探索・IL双方で共通利用）。
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .base import Agent

_NEG_INF = -1e8


def _mlp(in_dim: int, hidden: int, layers: int) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = in_dim
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.Tanh()]
        d = hidden
    return nn.Sequential(*mods)


class MaskedActorCritic(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int,
                 hidden_dim: int = 256, num_layers: int = 2) -> None:
        super().__init__()
        self.body = _mlp(obs_dim, hidden_dim, num_layers)
        self.actor = nn.Linear(hidden_dim, num_actions)
        self.critic = nn.Linear(hidden_dim, 1)
        self.num_actions = num_actions

    def _dist(self, logits: torch.Tensor, mask: Optional[torch.Tensor]) -> Categorical:
        if mask is not None:
            logits = torch.where(mask.bool(), logits, torch.full_like(logits, _NEG_INF))
        return Categorical(logits=logits)

    def forward(self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None):
        h = self.body(obs)
        return self.actor(h), self.critic(h).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None,
            deterministic: bool = False):
        logits, value = self.forward(obs, mask)
        dist = self._dist(logits, mask)
        action = dist.probs.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor,
                 mask: Optional[torch.Tensor] = None):
        """PPO更新用: 与えられた行動の log_prob, entropy, value を返す。"""
        logits, value = self.forward(obs, mask)
        dist = self._dist(logits, mask)
        return dist.log_prob(action), dist.entropy(), value


class PolicyAgent(Agent):
    """学習済み MaskedActorCritic を Agent 契約でラップ（arena/提出用）。"""

    def __init__(self, net: MaskedActorCritic, device: str = "cpu",
                 deterministic: bool = True) -> None:
        self.net = net.to(device).eval()
        self.device = device
        self.deterministic = deterministic

    @classmethod
    def from_checkpoint(cls, path: str, obs_dim: int, num_actions: int,
                        hidden_dim: int = 256, num_layers: int = 2,
                        device: str = "cpu", **kw) -> "PolicyAgent":
        net = MaskedActorCritic(obs_dim, num_actions, hidden_dim, num_layers)
        net.load_state_dict(torch.load(path, map_location=device))
        return cls(net, device=device, **kw)

    def act(self, obs: np.ndarray, action_mask: np.ndarray) -> int:
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        m = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        action, _, _ = self.net.act(o, m, deterministic=self.deterministic)
        return int(action.item())
