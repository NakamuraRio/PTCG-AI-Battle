"""ポインタ型 Actor-Critic（PTCG実環境用）。

不完全情報・可変選択肢に対応するための設計:
  - エンティティ(場/ベンチ/手札/トラッシュのカード)を cardId埋め込み＋連続特徴で
    トークン化し、Transformerで関係を集約 → 状態埋め込み h。
  - 各 option を optionType埋め込み＋cardId埋め込み＋連続特徴でトークン化し、
    h と結合してスコア（logit）を出す＝**選択肢上のポインタ方策**。合法手のみが
    option に入るので、別途の行動マスクは不要。
  - 価値ヘッド V(h) が「手番側の最終勝率」を推定（PPOのGAE基準）。

複数選択(maxCount>1)は logit からの**非復元の逐次サンプリング**で扱い、集合の
log-probは各ステップの条件付きlog-probの和（厳密・微分可能）。
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from .. import features as F

_NEG = -1e9


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


@dataclass
class Batch:
    """collate 済みのミニバッチ（パディング＋マスク）。"""
    ent_ids: torch.Tensor      # [B, Ne]
    ent_cont: torch.Tensor     # [B, Ne, ENTITY_CONT_DIM]
    ent_mask: torch.Tensor     # [B, Ne] bool (True=有効)
    glob: torch.Tensor         # [B, GLOBAL_DIM]
    opt_types: torch.Tensor    # [B, No]
    opt_ids: torch.Tensor      # [B, No]
    opt_cont: torch.Tensor     # [B, No, OPTION_CONT_DIM]
    opt_mask: torch.Tensor     # [B, No] bool


def collate(obs_list: list[F.FeaturizedObs], device: str = "cpu") -> Batch:
    B = len(obs_list)
    Ne = max(o.n_entities for o in obs_list)
    No = max(o.n_options for o in obs_list)
    ent_ids = torch.zeros(B, Ne, dtype=torch.long)
    ent_cont = torch.zeros(B, Ne, F.ENTITY_CONT_DIM)
    ent_mask = torch.zeros(B, Ne, dtype=torch.bool)
    glob = torch.zeros(B, F.GLOBAL_DIM)
    opt_types = torch.zeros(B, No, dtype=torch.long)
    opt_ids = torch.zeros(B, No, dtype=torch.long)
    opt_cont = torch.zeros(B, No, F.OPTION_CONT_DIM)
    opt_mask = torch.zeros(B, No, dtype=torch.bool)
    for i, o in enumerate(obs_list):
        n, m = o.n_entities, o.n_options
        ent_ids[i, :n] = torch.from_numpy(o.entity_card_ids)
        ent_cont[i, :n] = torch.from_numpy(o.entity_cont)
        ent_mask[i, :n] = True
        glob[i] = torch.from_numpy(o.global_feats)
        opt_types[i, :m] = torch.from_numpy(o.option_type_ids)
        opt_ids[i, :m] = torch.from_numpy(o.option_card_ids)
        opt_cont[i, :m] = torch.from_numpy(o.option_cont)
        opt_mask[i, :m] = True
    return Batch(ent_ids.to(device), ent_cont.to(device), ent_mask.to(device),
                 glob.to(device), opt_types.to(device), opt_ids.to(device),
                 opt_cont.to(device), opt_mask.to(device))


def net_kwargs_of(net: "PointerActorCritic") -> dict:
    """既存 net から hidden / card_emb を復元する。

    別所で同一アーキの PointerActorCritic を再構築（BC正則化 net・PFSPスナップショット）
    する際、state_dict をロードできるよう次元を一致させるために使う。
    """
    return {
        "hidden": net.value[0].in_features,
        "card_emb": net.card_emb.embedding_dim,
    }


class PointerActorCritic(nn.Module):
    def __init__(self, hidden: int = 128, card_emb: int = 32, type_emb: int = 16,
                 n_heads: int = 4) -> None:
        super().__init__()
        self.card_emb = nn.Embedding(F.NUM_CARD_IDS, card_emb, padding_idx=0)
        self.type_emb = nn.Embedding(F.NUM_OPTION_TYPES, type_emb)
        self.ent_proj = _mlp([card_emb + F.ENTITY_CONT_DIM, hidden, hidden])
        enc = nn.TransformerEncoderLayer(hidden, n_heads, hidden * 2,
                                         batch_first=True, activation="gelu",
                                         norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=2, enable_nested_tensor=False)
        self.glob_proj = _mlp([F.GLOBAL_DIM, hidden, hidden])
        self.state_proj = _mlp([hidden * 2, hidden, hidden])
        self.opt_proj = _mlp([card_emb + type_emb + F.OPTION_CONT_DIM, hidden, hidden])
        self.score = _mlp([hidden * 2, hidden, 1])
        self.value = _mlp([hidden, hidden, 1])

    def state_embed(self, b: Batch) -> torch.Tensor:
        tok = self.ent_proj(torch.cat([self.card_emb(b.ent_ids), b.ent_cont], -1))
        enc = self.encoder(tok, src_key_padding_mask=~b.ent_mask)
        m = b.ent_mask.unsqueeze(-1).float()
        pooled = (enc * m).sum(1) / m.sum(1).clamp(min=1.0)
        h = self.state_proj(torch.cat([pooled, self.glob_proj(b.glob)], -1))
        return h

    def forward(self, b: Batch):
        """logits [B,No]（無効optは-inf）, value [B] を返す。"""
        h = self.state_embed(b)
        opt = self.opt_proj(torch.cat(
            [self.card_emb(b.opt_ids), self.type_emb(b.opt_types), b.opt_cont], -1))
        hb = h.unsqueeze(1).expand(-1, opt.size(1), -1)
        logits = self.score(torch.cat([opt, hb], -1)).squeeze(-1)
        logits = logits.masked_fill(~b.opt_mask, _NEG)
        return logits, self.value(h).squeeze(-1)


def set_logprob_entropy(logits: torch.Tensor, valid: torch.Tensor,
                        chosen: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """1サンプルの選択集合(順序付き)に対する log-prob と 初手エントロピーを返す。

    logits: [No], valid: [No] bool。非復元の逐次選択。chosenが空なら logp=0。
    """
    avail = valid.clone()
    lp = logits.new_zeros(())
    first_ent = logits.new_zeros(())
    for j, c in enumerate(chosen):
        masked = logits.masked_fill(~avail, _NEG)
        ls = torch.log_softmax(masked, -1)
        if j == 0:
            p = ls.exp()
            first_ent = -(p * ls).masked_fill(~avail, 0.0).sum()
        lp = lp + ls[c]
        avail = avail.clone()
        avail[c] = False
    return lp, first_ent


def env_action(chosen: list[int], stop_index: int) -> list[int]:
    """chosen（STOPを含みうる順序付き選択）から環境に渡す実 option index 列を返す。

    STOP は合成トークンで環境の option には存在しないため、game.step 前に必ず除去する。
    logprob 再計算(set_logprob_entropy)には STOP を含む chosen をそのまま使うこと。
    """
    if stop_index < 0:
        return list(chosen)
    return [c for c in chosen if c != stop_index]


@torch.no_grad()
def sample_action(logits: torch.Tensor, valid: torch.Tensor,
                  min_count: int, max_count: int,
                  stop_index: int = -1,
                  deterministic: bool = False) -> tuple[list[int], torch.Tensor]:
    """logitsから合法な選択集合をサンプル。戻り: (chosen順序付き, log_prob)。

    - stop_index < 0（従来経路・minCount>0や固定枚数）: 枚数 k=clamp(max(min_count,1),
      max_count, n) を選ぶ。既存挙動とバイト互換（PPO/PBRSの非STOP決定はここを通る）。
    - stop_index >= 0（minCount==0の可変0..N決定）: 実option∪STOPから逐次選択し、STOPを
      選んだ時点で打ち切る。max_count 枚に達したら自動終了。chosen には打ち切りSTOPも含める
      （set_logprob_entropy と厳密整合／環境へは env_action で除去）。
    """
    n = int(valid.sum().item())
    if n == 0:
        return [], logits.new_zeros(())

    def pick(masked: torch.Tensor) -> int:
        if deterministic:
            return int(masked.argmax().item())
        return int(torch.distributions.Categorical(logits=masked).sample().item())

    avail = valid.clone()
    chosen: list[int] = []
    lp = logits.new_zeros(())

    if stop_index < 0:  # 従来経路（固定枚数 / minCount>0）
        k = min(max(min_count, 1), max_count, n)
        for _ in range(k):
            masked = logits.masked_fill(~avail, _NEG)
            ls = torch.log_softmax(masked, -1)
            c = pick(masked)
            lp = lp + ls[c]
            chosen.append(c)
            avail = avail.clone()
            avail[c] = False
        return chosen, lp

    # STOP対応経路（minCount==0）: STOPは常に選択可能（min_count=0のため整合）
    real = 0
    while True:
        masked = logits.masked_fill(~avail, _NEG)
        ls = torch.log_softmax(masked, -1)
        c = pick(masked)
        lp = lp + ls[c]
        chosen.append(c)
        if c == stop_index:          # 打ち切り/見送り
            break
        avail = avail.clone()
        avail[c] = False
        real += 1
        if real >= max_count:        # 上限に到達 → STOPを踏まず終了
            break
        if int(avail.sum().item()) == 0:  # 実optionを取り尽くした
            break
    return chosen, lp


class NeuralPolicy:
    """推論用ラッパ: obs_dict -> 選択index列（play_game/eval の Policy 契約）。"""

    def __init__(self, net: PointerActorCritic, device: str = "cpu",
                 deterministic: bool = True) -> None:
        self.net = net
        self.device = device
        self.deterministic = deterministic

    @torch.no_grad()
    def __call__(self, obs_dict: dict) -> list[int]:
        sel = obs_dict.get("select")
        if sel is None:
            return []
        fo = F.encode_observation(obs_dict)
        b = collate([fo], self.device)
        logits, _ = self.net(b)
        stop_index = F.stop_index_of(fo)
        chosen, _ = sample_action(logits[0], b.opt_mask[0],
                                  sel["minCount"], sel["maxCount"],
                                  stop_index=stop_index,
                                  deterministic=self.deterministic)
        return env_action(chosen, stop_index)
