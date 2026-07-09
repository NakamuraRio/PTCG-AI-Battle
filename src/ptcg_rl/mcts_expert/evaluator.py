"""SoftDistillV3 policy prior and checkpoint critic for tree evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..soft_distill_v3 import features as V3
from ..soft_distill_v3.model import (
    PrivilegedCritic,
    collate_v3,
    load_checkpoint,
    pool_opp_hand,
)
from .phase import normalized_entropy


@dataclass(frozen=True)
class PolicyOutput:
    candidate_logits: tuple[float, ...]
    candidate_probabilities: tuple[float, ...]
    count_logits: tuple[float, ...]
    count_probabilities: tuple[float, ...]
    value: float
    entropy: float
    top2_gap: float


class V3Evaluator:
    def __init__(
        self,
        checkpoint: str,
        device: str = "cpu",
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.net, self.payload = load_checkpoint(checkpoint, device)
        self.net.eval()
        self.critic: PrivilegedCritic | None = None
        critic_state = self.payload.get("critic")
        if critic_state:
            first = critic_state.get("net.0.weight")
            hidden = int(first.shape[0]) if first is not None else self.net.config.hidden_dim
            self.critic = PrivilegedCritic(
                state_dim=self.net.config.hidden_dim,
                card_emb_dim=self.net.config.card_emb_dim,
                hidden=hidden,
            ).to(device)
            self.critic.load_state_dict(critic_state)
            self.critic.eval()

    @torch.no_grad()
    def evaluate(
        self,
        obs: dict,
        history: tuple[dict, ...],
        opponent_hand_ids: list[int] | tuple[int, ...] = (),
    ) -> PolicyOutput:
        me = int(obs["current"]["yourIndex"])
        encoded_history = V3.encode_history(list(history), me)
        sample = V3.encode_observation_v3(obs, encoded_history)
        sample["opp_hand_ids"] = np.asarray(opponent_hand_ids, dtype=np.int64)
        batch = collate_v3([sample], self.device)
        cand, count, public_value, state = self.net(batch, return_state=True)
        valid_n = len(obs["select"]["option"])
        cand_logits = cand[0, :valid_n]
        cand_prob = torch.softmax(cand_logits, dim=-1)
        count_prob = torch.softmax(count[0], dim=-1)
        value = public_value[0]
        if self.critic is not None:
            opp_pool = pool_opp_hand(self.net.card_emb, batch)
            value = self.critic(state, opp_pool)[0]
        value_f = float(torch.clamp(value, -1.0, 1.0).item())
        probs = [float(x) for x in cand_prob.cpu()]
        sorted_probs = sorted(probs, reverse=True)
        top2_gap = (
            sorted_probs[0] - sorted_probs[1]
            if len(sorted_probs) >= 2
            else 1.0
        )
        return PolicyOutput(
            candidate_logits=tuple(float(x) for x in cand_logits.cpu()),
            candidate_probabilities=tuple(probs),
            count_logits=tuple(float(x) for x in count[0].cpu()),
            count_probabilities=tuple(float(x) for x in count_prob.cpu()),
            value=value_f,
            entropy=normalized_entropy(probs),
            top2_gap=float(top2_gap),
        )

    def greedy_action(self, obs: dict, output: PolicyOutput) -> list[int]:
        sel = obs["select"]
        n = len(sel["option"])
        lo = max(0, int(sel["minCount"]))
        hi = min(int(sel["maxCount"]), n, len(output.count_logits) - 1)
        if hi < lo:
            return list(range(min(n, max(0, lo))))
        k = max(range(lo, hi + 1), key=lambda x: output.count_logits[x])
        ranked = sorted(
            range(n),
            key=lambda i: output.candidate_logits[i],
            reverse=True,
        )
        return ranked[:k]

