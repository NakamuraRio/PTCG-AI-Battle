"""Candidate cross-attention + History GRU を持つ Soft Distillation v3 方策。"""
from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .. import features as base
from . import features as V3
from .decision_gate import get_gate

_NEG = -1e9


def topk_stable(scores: torch.Tensor, k: int) -> list[int]:
    """スコア上位k個を「同点なら小さいindex優先」で返す。

    `torch.topk` は同点の並びを保証しない。ルールベースは
    `sorted(enumerate(scores), key=lambda x: x[1], reverse=True)` ＝ Pythonの
    安定ソートなので**同点は必ず小さいindexが勝つ**。この規約を揃えないと、
    残差蒸留でΔ=0（＝スコア完全一致）でも選ぶコピーがずれて別の試合になる。
    実測: 191決定中20件がこの同点ずれで、うち全件がスコア同値だった。
    """
    order = torch.argsort(scores, descending=True, stable=True)
    return order[:k].tolist()


def normalize_teacher_scores(
    scores: torch.Tensor,
    valid: torch.Tensor,
    clip: float = 10.0,
    tie_eps: float = 0.0,
) -> torch.Tensor:
    """rule-base固有のスコア尺度を状態内robust scale(IQR)で正規化する。

    返り値は各行の最大値を0とした [-clip, 0] の値（無効候補は0で埋める）。
    `train._teacher_distribution` の教師目標と**この関数**、および残差経路の
    バイアスが同一定義を使う。定義が2箇所に分かれると、教師目標と残差バイアスが
    ずれて「Δ=0でも教師と一致しない」という気づきにくい破綻を生む。
    """
    dtype = scores.dtype
    neg = torch.finfo(dtype).min
    big = torch.finfo(dtype).max

    # 尺度計算に使う値: valid かつ UNNECESSARY sentinel(<=-1e6) を除外
    usable_mask = valid & (scores > -1e6)
    q_in = scores.masked_fill(~usable_mask, float("nan"))
    probs = torch.tensor([0.25, 0.75], device=scores.device, dtype=dtype)
    quant = torch.nanquantile(q_in, probs, dim=1)          # [2, B]（全nan行はnan）
    iqr = quant[1] - quant[0]
    umax = q_in.nan_to_num(nan=-big).max(dim=1).values
    umin = q_in.nan_to_num(nan=big).min(dim=1).values
    fallback = umax - umin
    scale = torch.where(iqr.abs() < 1.0, fallback, iqr).abs().clamp(min=1.0)
    scale = torch.where(usable_mask.sum(1) <= 1, torch.ones_like(scale), scale)

    row_max = scores.masked_fill(~valid, neg).max(dim=1, keepdim=True).values
    normalized = (scores - row_max) / scale.unsqueeze(1)
    normalized = normalized.clamp(min=-clip, max=0.0)
    if tie_eps > 0.0:
        # -clip で頭打ちにすると、それ以下の候補が全部同値に潰れて**教師の順位が
        # 消える**。minCount で負スコアの候補まで選ばされる局面で、教師とは違う札を
        # 選ぶ原因になる（実測: 残差モードで8.4%の試合がこれで分岐した）。
        # 教師の順位順に無限小のペナルティを足して順序だけ復元する。
        # 大きさ1e-6なのでsoft目標としての値はほぼ不変（順位のみを効かせる）。
        order = torch.argsort(scores, dim=1, descending=True, stable=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(
            scores.shape[1], device=scores.device).expand_as(order))
        normalized = normalized - tie_eps * rank.to(normalized.dtype)
    return normalized.masked_fill(~valid, 0.0)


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

    # --- 残差蒸留（ルールベースを重みへ写さず、差分だけ学習する） -------------
    # residual_teacher=True のとき logits = alpha * normalize(teacher_score) + Δθ、
    # count_logits = beta * onehot(teacher_count) + Δθ_count とし、Δ側の最終層を
    # ゼロ初期化する。したがって**初期状態の出力は教師と厳密に一致**する
    # （LoRAのB=0と同じ発想を、蒸留そのものへ適用したもの）。
    # 一致率を追いかけて詰める代わりに、一致を構造で保証してRLは差分だけ動かす。
    residual_teacher: bool = False
    # alpha の初期値は 1/teacher_temperature にすること。そうすると Δ=0 の時点で
    # softmax(logits) が教師soft目標と厳密に一致し、蒸留損失が理論最小から始まる。
    residual_alpha_init: float = 1.0 / 0.7
    residual_count_init: float = 4.0
    # 学習時に確率pで教師入力を落とす。落とした枝＝NN単独経路なので、
    # 「教師同梱時は厳密一致・教師なしでも自立して動く」を1本の学習で両立させる。
    # RLが教師スコアへ寄りかかって探索しなくなるのも同時に防ぐ。
    teacher_dropout: float = 0.0
    # --- 決定クラス・ゲート ---------------------------------------------
    # 空文字＝ゲート無し（従来どおりΔを全決定に流す＝完全後方互換）。
    # `decision_gate.GATES` の名前（例 "boss_orders"）を入れると、述語が真の決定
    # だけΔが生き、それ以外は **Δを強制ゼロ**＝方策が教師と厳密一致のままになる。
    # **重みと一緒にcheckpointへ保存される**ので、学習・推論・提出の3経路が同じ
    # 述語を使うことが構造的に保証される（設定の付け忘れが起きない）。
    # ゲートするのは方策の残差(score / count_head)だけで、**value_head は
    # ゲートしない**（Criticは全状態を評価する必要がある）。
    residual_gate: str = ""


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
    # 教師が実際に選んだ枚数。残差経路の count バイアスに使う（無ければ None）。
    teacher_count: torch.Tensor | None = None
    # 決定クラス・ゲート [B]（1=Δを流す / 0=Δを強制ゼロ）。
    # サンプルの "residual_gate" キーから collate が組む。全サンプルに無ければ None。
    residual_gate: torch.Tensor | None = None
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
    global_feats = torch.zeros(batch_size, V3.GLOBAL_DIM_V3, dtype=torch.float32)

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
    # 残差経路の count バイアス用。推論時も教師の選択をそのまま渡すので、
    # 学習・推論で同じ経路（selected の長さ）から取る。
    teacher_count = (
        torch.as_tensor(
            [min(len(s), V3.MAX_SELECT_COUNT) for s in selected], dtype=torch.long
        )
        if selected is not None else None
    )
    # 決定クラス・ゲート。**全サンプルに揃っていなければ None**（部分的に付いた
    # バッチを黙って「全開」扱いすると、学習と推論でΔの入り方がずれる）。
    residual_gate = (
        torch.as_tensor([float(s["residual_gate"]) for s in samples],
                        dtype=torch.float32)
        if all("residual_gate" in s for s in samples) else None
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
        # v3.3: global の末尾に状態オラクル特徴(f6a/f6b)を足したぶん入力が増える
        self.global_proj = _mlp([V3.GLOBAL_DIM_V3, h, h])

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

        if c.residual_teacher:
            # 教師スコアの寄与。alpha=1/temperature・Δ=0 のとき softmax(logits) は
            # 教師soft目標と厳密に一致する（蒸留損失が理論最小から始まる）。
            self.teacher_alpha = nn.Parameter(
                torch.tensor(float(c.residual_alpha_init)))
            self.teacher_beta = nn.Parameter(
                torch.tensor(float(c.residual_count_init)))
            # Δ側の最終層をゼロ初期化 → 初期出力は教師と厳密に一致する。
            # 勾配は流れる（入力が非ゼロなので重みの勾配は非ゼロ）。LoRAのB=0と同型。
            for head in (self.score, self.count_head):
                last = [m for m in head if isinstance(m, nn.Linear)][-1]
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)
        elif c.residual_gate:
            # ゲートは「教師スコアに足す残差」を切る仕組みなので、残差経路が
            # 無い重みに付けても意味を持たない（黙って無効化させない）。
            raise ValueError(
                "residual_gate は residual_teacher=True の重みにしか使えません")

    def _apply_teacher_residual(
        self,
        b: BatchV3,
        logits: torch.Tensor,
        count_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """logits/count_logits へ教師バイアスを足す（教師入力が無い場合は素通り）。

        学習時は確率 `teacher_dropout` で教師入力を**サンプル単位で**落とす。
        スコアと枚数は必ず同時に落とすこと（片方だけ残すと、教師を見ていない
        盤面理解に教師由来の枚数が混ざり、単独経路の評価が汚れる）。

        `residual_gate` が設定されていれば、述語が偽の決定は**Δ側をゼロにする**。
        入ってくる logits / count_logits はこの時点ではまだ純粋なΔ（教師バイアス
        を足す前）なので、ここで掛ければゲート外は `alpha*t_norm` / `beta*onehot`
        だけになり、教師の順位そのものが残る＝方策が教師と厳密一致する。
        score と count_head は**必ず同時に**ゲートする（片方だけ残すと、教師由来の
        枚数と学習済みスコアが混ざった別方策になる）。
        """
        gate_name = getattr(self.config, "residual_gate", "") or ""
        if not self.config.residual_teacher or b.teacher_scores is None:
            if gate_name:
                # 教師入力なしでゲート付き残差重みを動かすと、ゲート外の logits が
                # 全ゼロ（＝完全な同点）になり、方策として意味を成さない。
                raise ValueError(
                    "residual_gate 付きの重みは教師入力なしでは動かせません"
                    "（SoftDistillPolicy に teacher= を渡すこと）")
            return logits, count_logits
        if gate_name:
            if b.residual_gate is None:
                raise ValueError(
                    f"residual_gate={gate_name!r} の重みなのにバッチにゲート値が"
                    "ありません（sample['residual_gate'] を必ず付けること）")
            g = b.residual_gate.to(logits.dtype).unsqueeze(1)
            logits = logits * g
            count_logits = count_logits * g
        # tie_eps は残差バイアス側にだけ入れる（soft目標の定義は変えない）。
        t_norm = normalize_teacher_scores(
            b.teacher_scores, b.candidate_mask, tie_eps=1e-6)
        keep = torch.ones(
            t_norm.shape[0], device=t_norm.device, dtype=t_norm.dtype)
        p = float(self.config.teacher_dropout)
        if self.training and p > 0.0:
            keep = (torch.rand_like(keep) >= p).to(t_norm.dtype)
        logits = logits + self.teacher_alpha * t_norm * keep.unsqueeze(1)
        if b.teacher_count is not None:
            bias = torch.zeros_like(count_logits)
            bias.scatter_(1, b.teacher_count.unsqueeze(1), 1.0)
            count_logits = count_logits + self.teacher_beta * bias * keep.unsqueeze(1)
        return logits, count_logits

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
        count_logits = self.count_head(state)
        logits, count_logits = self._apply_teacher_residual(b, logits, count_logits)
        logits = logits.masked_fill(~b.candidate_mask, _NEG)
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


# v3.1 でサーチ候補の特徴が変わったが、アーキ（state_dictの形）は同一。
# 相手プールの既存BC重みを読み続けるために旧スキーマも受け入れる。
COMPATIBLE_SCHEMAS = ("soft_distill_v3", "soft_distill_v3_1",
                      "soft_distill_v3_2", "soft_distill_v3_3",
                      "soft_distill_v3_4",
                      "soft_distill_v3_5")
_legacy_warned: set[str] = set()


def _log_legacy_schema(path: str, schema: str) -> None:
    if path in _legacy_warned:
        return
    _legacy_warned.add(path)
    import logging
    logging.getLogger("soft_distill_v3").warning(
        "旧スキーマ(%s)の重みを読み込みます: %s（v3.1でサーチ候補の特徴が"
        "変わっています。自エージェントの重みは作り直すこと）", schema, path)



def _pad_first_linear(state: dict, net: "SoftDistillV3", head: nn.Module,
                      prefix: str) -> dict:
    """head の最初の Linear の**入力次元が増えた**とき、旧重みをゼロ埋めして読む。

    v3.2 で候補contへ重複3特徴、v3.3 で候補contへオラクル6特徴・global へ状態2特徴を
    足したため入力次元が増えた。旧重みは該当列を持たないので**末尾をゼロで埋める**。
    ゼロ列は新特徴の値に関わらず寄与0なので、**旧チェックポイントの出力は1ビットも
    変わらない**（相手プールのBC5体と残差土台をそのまま使い続けるためにこれが要る）。
    """
    key = None
    for name, module in head.named_modules():
        if isinstance(module, nn.Linear):
            key = f"{prefix}.{name}.weight"
            break
    if key is None or key not in state:
        return state
    want = net.state_dict()[key]
    have = state[key]
    if have.shape == want.shape:
        return state
    if have.dim() != 2 or have.shape[0] != want.shape[0] or have.shape[1] > want.shape[1]:
        return state          # 想定外の形はそのまま渡して load_state_dict に判定させる
    padded = torch.zeros_like(want)
    padded[:, : have.shape[1]] = have.to(want.dtype)
    state = dict(state)
    state[key] = padded
    return state


def _pad_candidate_cont(state: dict, net: "SoftDistillV3") -> dict:
    """旧チェックポイント互換のためのゼロ埋め（候補cont と global の両方）。"""
    state = _pad_first_linear(state, net, net.candidate_proj, "candidate_proj")
    state = _pad_first_linear(state, net, net.global_proj, "global_proj")
    return state


def load_checkpoint(
    path: str,
    device: str | torch.device = "cpu",
) -> tuple[SoftDistillV3, dict]:
    # 提出環境の torch は当方と別バージョンでありうる。`weights_only` は
    # torch<1.13 に存在せず TypeError になるので、素の呼び出しへ落とす。
    # 2026-08-09: 本番で load_checkpoint が全決定で失敗し、エージェントが
    # 安全ラッパの range(minCount) を返し続けた事故の再発防止。
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=device)
    schema = payload.get("schema")
    if schema not in COMPATIBLE_SCHEMAS:
        raise ValueError(
            f"v3 checkpointではありません: {schema!r}"
        )
    if schema != V3.SCHEMA_VERSION:
        # 旧スキーマ(v3)の重み。アーキは同一なので読めるが、v3.1 で
        # サーチ候補(area=1)の特徴が「全ゼロ」→「実カード」に変わっている。
        # 相手プールのBC重みを読み直すためだけに許容する。**自エージェントの
        # 重みは必ず v3.1 で作り直すこと**（旧重みは見えなかった前提で学習済み）。
        _log_legacy_schema(path, schema)
    # 未知キーは落とす（新しい版で保存した重みを古い同梱コードで読む場合の保険）。
    # 落としたことで挙動が変わりうるので、提出経路では main.py 側の
    # 「教師と一致するか」の自己検査が最終的な安全弁になる。
    known = {f.name for f in dataclasses.fields(ModelConfig)}
    model_cfg = {k: v for k, v in dict(payload["model_config"]).items() if k in known}
    net = SoftDistillV3(ModelConfig(**model_cfg)).to(device)
    state = _pad_candidate_cont(payload["model"], net)
    net.load_state_dict(state)
    net.eval()
    return net, payload


class SoftDistillPolicy:
    """試合ごとの公開ログ履歴を保持するv3推論ラッパ。

    `teacher` を渡すと**残差モード**になる。教師ルールベースを毎決定呼び、その
    スコアと選択枚数を入力として NN に渡す（`residual_teacher=True` の重みが前提）。

    教師は必ず**全決定で呼ぶ**こと。ルールベースは `pre_turn_log` / `use_support`
    等の内部簿記を agent() 呼び出しの中で進めるので、間引くと教師自身の判断が壊れる。
    """

    def __init__(
        self,
        net: SoftDistillV3,
        device: str = "cpu",
        history_events: int = 96,
        teacher: Any = None,
    ) -> None:
        self.net = net.to(device).eval()
        self.device = device
        self.history = V3.HistoryTracker(max_events=history_events)
        self.teacher = teacher
        if teacher is not None and not getattr(net.config, "residual_teacher", False):
            raise ValueError(
                "teacher を渡すには residual_teacher=True の重みが必要です"
                "（教師入力を足す経路がモデル側にありません）")
        # 決定クラス・ゲート。重み(model_config)側に書いてあるので、推論側で
        # 付け忘れる余地が無い。学習(ppo._act)と同じ述語をここでも呼ぶ。
        gate_name = getattr(net.config, "residual_gate", "") or ""
        self.gate = get_gate(gate_name) if gate_name else None
        # 直近の決定がゲート内だったか（計測口。方策には影響しない）
        self.last_gate = False

    def reset(self) -> None:
        self.history.reset()

    @torch.no_grad()
    def __call__(self, obs: dict) -> list[int]:
        sel = obs.get("select")
        if sel is None:
            return []
        history = self.history.observe(obs)
        sample = V3.encode_observation_v3(obs, history)
        if self.gate is not None:
            self.last_gate = bool(self.gate(obs))
            sample["residual_gate"] = 1.0 if self.last_gate else 0.0
        if self.teacher is not None:
            sample["selected"] = list(self.teacher.agent(obs))
            sample["teacher_scores"] = np.asarray(
                self.teacher.last_option_scores, dtype=np.float32)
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
        return topk_stable(logits[0, :n], k)
