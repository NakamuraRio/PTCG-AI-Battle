"""Candidate cross-attention + History GRU を持つ Soft Distillation v3 方策。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .. import features as base
from . import features as V3

_NEG = -1e9


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.extend((nn.GELU(), nn.LayerNorm(sizes[i + 1])))
    return nn.Sequential(*layers)


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 256
    card_emb_dim: int = 64
    history_dim: int = 128
    type_emb_dim: int = 16
    n_heads: int = 4
    n_entity_layers: int = 2
    dropout: float = 0.1
    # "raw" keeps old checkpoint behavior. "prob" bounds Phi to [-1, 1].
    value_output: str = "raw"
    value_temperature: float = 1.0
    value_bias: float = 0.0


@dataclass
class BatchV3:
    entity_ids: torch.Tensor
    entity_cont: torch.Tensor
    entity_pos: torch.Tensor
    entity_mask: torch.Tensor
    global_feats: torch.Tensor
    candidate_types: torch.Tensor
    candidate_source_ids: torch.Tensor
    candidate_target_ids: torch.Tensor
    candidate_contexts: torch.Tensor
    candidate_select_types: torch.Tensor
    candidate_context_card_ids: torch.Tensor
    candidate_effect_card_ids: torch.Tensor
    candidate_attack_ids: torch.Tensor
    candidate_cont: torch.Tensor
    candidate_mask: torch.Tensor
    history_types: torch.Tensor
    history_players: torch.Tensor
    history_card_ids: torch.Tensor
    history_target_ids: torch.Tensor
    history_attack_ids: torch.Tensor
    history_cont: torch.Tensor
    history_lengths: torch.Tensor
    min_count: torch.Tensor
    max_count: torch.Tensor
    teacher_scores: torch.Tensor | None = None
    equiv_ids: torch.Tensor | None = None
    selected: list[list[int]] | None = None
    values: torch.Tensor | None = None
    # P2 CRR用: 各決定が属するターンの A_turn（外部IQL審判で事前付与）。
    turn_adv: torch.Tensor | None = None
    # 特権Critic用（相手手札の識別子）。BC経路では None のまま。
    opp_hand_ids: torch.Tensor | None = None
    opp_hand_mask: torch.Tensor | None = None


def _arr(sample: dict, key: str, dtype) -> np.ndarray:
    return np.asarray(sample[key], dtype=dtype)


def collate_v3(
    samples: list[dict],
    device: str | torch.device = "cpu",
) -> BatchV3:
    if not samples:
        raise ValueError("empty batch")
    batch_size = len(samples)
    n_entities = max(len(s["entity_card_ids"]) for s in samples)
    n_candidates = max(len(s["candidate_type_ids"]) for s in samples)
    n_history = max(1, max(len(s["history_type_ids"]) for s in samples))

    entity_ids = torch.zeros(batch_size, n_entities, dtype=torch.long)
    entity_cont = torch.zeros(
        batch_size, n_entities, base.ENTITY_CONT_DIM, dtype=torch.float32
    )
    entity_pos = torch.zeros(
        batch_size, n_entities, V3.ENTITY_POS_DIM, dtype=torch.float32
    )
    entity_mask = torch.zeros(batch_size, n_entities, dtype=torch.bool)
    global_feats = torch.zeros(batch_size, base.GLOBAL_DIM, dtype=torch.float32)

    candidate_types = torch.zeros(batch_size, n_candidates, dtype=torch.long)
    candidate_source_ids = torch.zeros(batch_size, n_candidates, dtype=torch.long)
    candidate_target_ids = torch.zeros(batch_size, n_candidates, dtype=torch.long)
    candidate_contexts = torch.zeros(batch_size, n_candidates, dtype=torch.long)
    candidate_select_types = torch.zeros(batch_size, n_candidates, dtype=torch.long)
    candidate_context_card_ids = torch.zeros(
        batch_size, n_candidates, dtype=torch.long
    )
    candidate_effect_card_ids = torch.zeros(
        batch_size, n_candidates, dtype=torch.long
    )
    candidate_attack_ids = torch.zeros(batch_size, n_candidates, dtype=torch.long)
    candidate_cont = torch.zeros(
        batch_size, n_candidates, V3.CANDIDATE_CONT_DIM, dtype=torch.float32
    )
    candidate_mask = torch.zeros(batch_size, n_candidates, dtype=torch.bool)

    history_types = torch.zeros(batch_size, n_history, dtype=torch.long)
    history_players = torch.zeros(batch_size, n_history, dtype=torch.long)
    history_card_ids = torch.zeros(batch_size, n_history, dtype=torch.long)
    history_target_ids = torch.zeros(batch_size, n_history, dtype=torch.long)
    history_attack_ids = torch.zeros(batch_size, n_history, dtype=torch.long)
    history_cont = torch.zeros(
        batch_size, n_history, V3.HISTORY_CONT_DIM, dtype=torch.float32
    )
    history_lengths = torch.zeros(batch_size, dtype=torch.long)

    min_count = torch.zeros(batch_size, dtype=torch.long)
    max_count = torch.zeros(batch_size, dtype=torch.long)
    has_teacher = all("teacher_scores" in s for s in samples)
    teacher_scores = (
        torch.full((batch_size, n_candidates), _NEG, dtype=torch.float32)
        if has_teacher else None
    )
    equiv_ids = (
        torch.full((batch_size, n_candidates), -1, dtype=torch.long)
        if all("equiv_ids" in s for s in samples) else None
    )

    for i, sample in enumerate(samples):
        ne = len(sample["entity_card_ids"])
        nc = len(sample["candidate_type_ids"])
        nh = len(sample["history_type_ids"])
        entity_ids[i, :ne] = torch.from_numpy(
            _arr(sample, "entity_card_ids", np.int64)
        )
        entity_cont[i, :ne] = torch.from_numpy(
            _arr(sample, "entity_cont", np.float32)
        )
        entity_pos[i, :ne] = torch.from_numpy(
            _arr(sample, "entity_pos", np.float32)
        )
        entity_mask[i, :ne] = True
        global_feats[i] = torch.from_numpy(
            _arr(sample, "global_feats", np.float32)
        )

        candidate_types[i, :nc] = torch.from_numpy(
            _arr(sample, "candidate_type_ids", np.int64)
        )
        candidate_source_ids[i, :nc] = torch.from_numpy(
            _arr(sample, "candidate_source_card_ids", np.int64)
        )
        candidate_target_ids[i, :nc] = torch.from_numpy(
            _arr(sample, "candidate_target_card_ids", np.int64)
        )
        candidate_contexts[i, :nc] = torch.from_numpy(
            _arr(sample, "candidate_context_ids", np.int64)
        )
        candidate_select_types[i, :nc] = torch.from_numpy(
            _arr(sample, "candidate_select_type_ids", np.int64)
        )
        candidate_context_card_ids[i, :nc] = torch.from_numpy(
            _arr(sample, "candidate_context_card_ids", np.int64)
        )
        candidate_effect_card_ids[i, :nc] = torch.from_numpy(
            _arr(sample, "candidate_effect_card_ids", np.int64)
        )
        candidate_attack_ids[i, :nc] = torch.from_numpy(
            _arr(sample, "candidate_attack_ids", np.int64)
        )
        candidate_cont[i, :nc] = torch.from_numpy(
            _arr(sample, "candidate_cont", np.float32)
        )
        candidate_mask[i, :nc] = True

        if nh:
            history_types[i, :nh] = torch.from_numpy(
                _arr(sample, "history_type_ids", np.int64)
            )
            history_players[i, :nh] = torch.from_numpy(
                _arr(sample, "history_player_ids", np.int64)
            )
            history_card_ids[i, :nh] = torch.from_numpy(
                _arr(sample, "history_card_ids", np.int64)
            )
            history_target_ids[i, :nh] = torch.from_numpy(
                _arr(sample, "history_target_card_ids", np.int64)
            )
            history_attack_ids[i, :nh] = torch.from_numpy(
                _arr(sample, "history_attack_ids", np.int64)
            )
            history_cont[i, :nh] = torch.from_numpy(
                _arr(sample, "history_cont", np.float32)
            )
        history_lengths[i] = nh
        min_count[i] = int(sample["min_count"])
        max_count[i] = min(int(sample["max_count"]), V3.MAX_SELECT_COUNT)
        if teacher_scores is not None:
            teacher_scores[i, :nc] = torch.from_numpy(
                _arr(sample, "teacher_scores", np.float32)
            )
        if equiv_ids is not None:
            equiv_ids[i, :nc] = torch.from_numpy(
                _arr(sample, "equiv_ids", np.int64)
            )

    opp_hand_ids = None
    opp_hand_mask = None
    if all("opp_hand_ids" in s for s in samples):
        n_opp = max(1, max(len(s["opp_hand_ids"]) for s in samples))
        opp_hand_ids = torch.zeros(batch_size, n_opp, dtype=torch.long)
        opp_hand_mask = torch.zeros(batch_size, n_opp, dtype=torch.bool)
        for i, sample in enumerate(samples):
            arr = _arr(sample, "opp_hand_ids", np.int64)
            no = len(arr)
            if no:
                opp_hand_ids[i, :no] = torch.from_numpy(arr)
                opp_hand_mask[i, :no] = True

    values = None
    if all("value" in s for s in samples):
        values = torch.as_tensor(
            [float(s["value"]) for s in samples], dtype=torch.float32
        )
    turn_adv = None
    if all("turn_adv" in s for s in samples):
        turn_adv = torch.as_tensor(
            [float(s["turn_adv"]) for s in samples], dtype=torch.float32
        )
    selected = (
        [list(map(int, s["selected"])) for s in samples]
        if all("selected" in s for s in samples) else None
    )

    kwargs: dict[str, Any] = {}
    for name, value in locals().copy().items():
        if name in BatchV3.__dataclass_fields__:
            kwargs[name] = value.to(device) if isinstance(value, torch.Tensor) else value
    return BatchV3(**kwargs)


class SoftDistillV3(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        h = c.hidden_dim
        ce = c.card_emb_dim
        te = c.type_emb_dim

        self.card_emb = nn.Embedding(base.NUM_CARD_IDS, ce, padding_idx=0)
        self.attack_emb = nn.Embedding(V3.NUM_ATTACK_IDS, te, padding_idx=0)
        self.option_type_emb = nn.Embedding(base.NUM_OPTION_TYPES, te)
        self.context_emb = nn.Embedding(V3.NUM_CONTEXTS, te)
        self.select_type_emb = nn.Embedding(V3.NUM_SELECT_TYPES, te)
        self.log_type_emb = nn.Embedding(V3.NUM_LOG_TYPES, te, padding_idx=0)
        self.log_player_emb = nn.Embedding(3, 4, padding_idx=0)

        self.entity_proj = _mlp([
            ce + base.ENTITY_CONT_DIM + V3.ENTITY_POS_DIM, h, h
        ])
        layer = nn.TransformerEncoderLayer(
            d_model=h,
            nhead=c.n_heads,
            dim_feedforward=h * 3,
            dropout=c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.entity_encoder = nn.TransformerEncoder(
            layer, num_layers=c.n_entity_layers, enable_nested_tensor=False
        )
        self.state_token = nn.Parameter(torch.zeros(1, 1, h))
        nn.init.normal_(self.state_token, std=0.02)
        self.global_proj = _mlp([base.GLOBAL_DIM, h, h])

        history_in = ce * 2 + te * 2 + 4 + V3.HISTORY_CONT_DIM
        self.history_proj = _mlp([history_in, c.history_dim, c.history_dim])
        self.history_gru = nn.GRU(
            c.history_dim, c.history_dim, batch_first=True
        )

        candidate_in = (
            ce * 4 + te * 4 + V3.CANDIDATE_CONT_DIM
        )
        self.candidate_proj = _mlp([candidate_in, h, h])
        self.candidate_attention = nn.MultiheadAttention(
            h, c.n_heads, dropout=c.dropout, batch_first=True
        )
        self.state_fuse = _mlp([h * 2 + c.history_dim, h * 2, h])
        self.score = _mlp([h * 3, h, 1])
        self.count_head = _mlp([h, h, V3.MAX_SELECT_COUNT + 1])
        self.value_head = _mlp([h, h, 1])

    def _encode_history(self, b: BatchV3) -> torch.Tensor:
        x = torch.cat([
            self.card_emb(b.history_card_ids),
            self.card_emb(b.history_target_ids),
            self.attack_emb(b.history_attack_ids),
            self.log_type_emb(b.history_types),
            self.log_player_emb(b.history_players),
            b.history_cont,
        ], dim=-1)
        x = self.history_proj(x)
        lengths = b.history_lengths.clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        _, hidden = self.history_gru(packed)
        out = hidden[-1]
        return out.masked_fill((b.history_lengths == 0).unsqueeze(-1), 0.0)

    def _encode(self, b: BatchV3) -> tuple[torch.Tensor, torch.Tensor]:
        """情報集合を (state[B,H], entity_encoded[B,N,H]) に符号化する。"""
        entity = self.entity_proj(torch.cat([
            self.card_emb(b.entity_ids), b.entity_cont, b.entity_pos
        ], dim=-1))
        batch_size = entity.shape[0]
        token = self.state_token.expand(batch_size, -1, -1)
        entity_with_token = torch.cat([token, entity], dim=1)
        token_mask = torch.ones(
            batch_size, 1, dtype=torch.bool, device=entity.device
        )
        full_mask = torch.cat([token_mask, b.entity_mask], dim=1)
        encoded = self.entity_encoder(
            entity_with_token, src_key_padding_mask=~full_mask
        )
        entity_encoded = encoded[:, 1:]
        state_entity = encoded[:, 0]
        history = self._encode_history(b)
        state = self.state_fuse(torch.cat([
            state_entity, self.global_proj(b.global_feats), history
        ], dim=-1))
        return state, entity_encoded

    def state_embed(self, b: BatchV3) -> torch.Tensor:
        """特権Criticが再利用する情報集合表現 state[B,H] のみを返す。"""
        return self._encode(b)[0]

    def _candidate_fused(
        self,
        b: BatchV3,
        state: torch.Tensor,
        entity_encoded: torch.Tensor,
    ) -> torch.Tensor:
        """候補ごとの融合表現 [B, Ncand, 3H] = [candidate, attended, state] を返す。

        forward の logits 計算と IQL critic の Q(s,a) 計算で共有する（同一表現を
        使うことで方策とcriticの候補理解を一致させる）。self.score 直前の値。
        """
        candidate = self.candidate_proj(torch.cat([
            self.card_emb(b.candidate_source_ids),
            self.card_emb(b.candidate_target_ids),
            self.card_emb(b.candidate_context_card_ids),
            self.card_emb(b.candidate_effect_card_ids),
            self.option_type_emb(b.candidate_types),
            self.context_emb(b.candidate_contexts),
            self.select_type_emb(b.candidate_select_types),
            self.attack_emb(b.candidate_attack_ids),
            b.candidate_cont,
        ], dim=-1))
        attended, _ = self.candidate_attention(
            query=candidate,
            key=entity_encoded,
            value=entity_encoded,
            key_padding_mask=~b.entity_mask,
            need_weights=False,
        )
        state_broadcast = state.unsqueeze(1).expand(-1, candidate.shape[1], -1)
        return torch.cat([candidate, attended, state_broadcast], dim=-1)

    def encode_for_critic(
        self, b: BatchV3
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """IQL critic 用に (state[B,H], candidate_fused[B,Ncand,3H]) を返す。"""
        state, entity_encoded = self._encode(b)
        fused = self._candidate_fused(b, state, entity_encoded)
        return state, fused

    def _value_from_raw(self, raw_value: torch.Tensor) -> torch.Tensor:
        mode = getattr(self.config, "value_output", "raw")
        if mode == "raw":
            return raw_value
        adjusted = raw_value.add(float(getattr(self.config, "value_bias", 0.0)))
        adjusted = adjusted / max(float(getattr(self.config, "value_temperature", 1.0)), 1e-4)
        if mode == "prob":
            return torch.sigmoid(adjusted).mul(2.0).sub(1.0)
        if mode == "tanh":
            return torch.tanh(adjusted)
        raise ValueError(f"unknown value_output: {mode!r}")

    def forward(
        self,
        b: BatchV3,
        return_state: bool = False,
        return_value_raw: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        state, entity_encoded = self._encode(b)

        fused = self._candidate_fused(b, state, entity_encoded)
        logits = self.score(fused).squeeze(-1)
        logits = logits.masked_fill(~b.candidate_mask, _NEG)
        count_logits = self.count_head(state)
        raw_value = self.value_head(state).squeeze(-1)
        value = self._value_from_raw(raw_value)
        out: list[torch.Tensor] = [logits, count_logits, value]
        if return_state:
            out.append(state)
        if return_value_raw:
            out.append(raw_value)
        return tuple(out)

    def checkpoint(self, **extra) -> dict:
        return {
            "schema": V3.SCHEMA_VERSION,
            "model_config": asdict(self.config),
            "model": self.state_dict(),
            **extra,
        }


def pool_opp_hand(card_emb: nn.Embedding, b: BatchV3) -> torch.Tensor:
    """相手手札カード埋め込みのマスク平均プール [B, card_emb_dim] を返す。

    非対称(特権)Critic専用。手札が空/未取得(BC経路)なら零ベクトルを返す。
    card_emb は Actor と共有するが、呼び出し側で detach して Actor 側へ勾配を
    流さない（＝隠れ情報が方策表現へ漏れない）ことを前提とする。
    """
    ce = card_emb.embedding_dim
    bsz = b.entity_ids.shape[0]
    if b.opp_hand_ids is None:
        return torch.zeros(bsz, ce, device=b.entity_ids.device)
    emb = card_emb(b.opp_hand_ids)                      # [B, n_opp, ce]
    mask = b.opp_hand_mask.unsqueeze(-1).to(emb.dtype)  # [B, n_opp, 1]
    summed = (emb * mask).sum(dim=1)
    count = mask.sum(dim=1).clamp(min=1.0)
    return summed / count


class PrivilegedCritic(nn.Module):
    """非対称(特権情報)Critic: 情報集合state＋相手手札プール → V。

    Actor(SoftDistillV3)とは別モジュールにすることで、既存チェックポイントの
    互換性を保ちつつ後付けできる。学習時のみ相手手札を見るが、実戦(推論)では
    Actorしか使わないため反則にならない（centralized-training / decentralized-
    execution）。
    """

    def __init__(self, state_dim: int, card_emb_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = _mlp([state_dim + card_emb_dim, hidden, hidden, 1])

    def forward(self, state: torch.Tensor, opp_pool: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, opp_pool], dim=-1)).squeeze(-1)


def load_checkpoint(
    path: str,
    device: str | torch.device = "cpu",
) -> tuple[SoftDistillV3, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("schema") != V3.SCHEMA_VERSION:
        raise ValueError(
            f"v3 checkpointではありません: {payload.get('schema')!r}"
        )
    net = SoftDistillV3(ModelConfig(**payload["model_config"])).to(device)
    net.load_state_dict(payload["model"])
    net.eval()
    return net, payload


class SoftDistillPolicy:
    """試合ごとの公開ログ履歴を保持するv3推論ラッパ。"""

    def __init__(
        self,
        net: SoftDistillV3,
        device: str = "cpu",
        history_events: int = 96,
    ) -> None:
        self.net = net.to(device).eval()
        self.device = device
        self.history = V3.HistoryTracker(max_events=history_events)

    def reset(self) -> None:
        self.history.reset()

    @torch.no_grad()
    def __call__(self, obs: dict) -> list[int]:
        sel = obs.get("select")
        if sel is None:
            return []
        history = self.history.observe(obs)
        sample = V3.encode_observation_v3(obs, history)
        batch = collate_v3([sample], self.device)
        logits, count_logits, _ = self.net(batch)
        n = len(sel["option"])
        lo = max(0, int(sel["minCount"]))
        hi = min(int(sel["maxCount"]), n, V3.MAX_SELECT_COUNT)
        count_mask = torch.zeros_like(count_logits[0], dtype=torch.bool)
        count_mask[lo:hi + 1] = True
        k = int(count_logits[0].masked_fill(~count_mask, _NEG).argmax().item())
        if k <= 0:
            return []
        return logits[0, :n].topk(k=k, largest=True, sorted=True).indices.tolist()
