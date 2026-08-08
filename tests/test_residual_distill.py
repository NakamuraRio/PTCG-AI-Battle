"""残差蒸留（ルールベースを重みへ写さず差分だけ学習する）の不変条件テスト。

この方式の価値は一点に尽きる: **初期状態の出力が教師と厳密に一致すること**。
ここが崩れると「土台は教師と同じ」という前提そのものが失われ、RLで劣化しても
複製の失敗なのかRLの失敗なのか切り分け不能になる。したがって以下を固定する。

  1. Δ=0 の初期状態で、選択・枚数ともに教師と厳密一致する
  2. Δ=0 の初期状態で、softmax(logits) が教師soft目標と厳密一致する
     （alpha = 1/temperature の帰結。ここが一致すると蒸留損失が理論最小から始まる）
  3. teacher_dropout はスコアと枚数を**同時に**落とす（片方だけ残さない）
  4. 教師入力が無ければ素の（単独）経路として動く
"""
from __future__ import annotations

import numpy as np
import torch

from ptcg_rl.soft_distill_v3.model import (ModelConfig, SoftDistillV3,
                                           collate_v3,
                                           normalize_teacher_scores)
from ptcg_rl.soft_distill_v3.train import TrainConfig, _teacher_distribution

from test_soft_distill_v3 import _sample


def _residual_net(temperature: float = 0.7, dropout: float = 0.0):
    cfg = ModelConfig(
        hidden_dim=32, card_emb_dim=8, history_dim=16, type_emb_dim=4,
        n_heads=2, n_entity_layers=1,
        residual_teacher=True,
        residual_alpha_init=1.0 / temperature,
        teacher_dropout=dropout,
    )
    return SoftDistillV3(cfg).eval()


def _teacher_topk(sample: dict, k: int) -> list[int]:
    scores = np.asarray(sample["teacher_scores"], dtype=np.float64)
    return sorted(np.argsort(-scores, kind="stable")[:k].tolist())


def test_residual_init_reproduces_teacher_choice_exactly():
    """Δ=0 初期状態の選択が教師のスコア上位k個と厳密一致すること。"""
    samples = [_sample(i) for i in range(6)]
    net = _residual_net()
    batch = collate_v3(samples)
    with torch.no_grad():
        logits, count_logits, _ = net(batch)
    for i, sample in enumerate(samples):
        n = len(sample["candidate_type_ids"])
        k_teacher = len(sample["selected"])
        lo, hi = int(sample["min_count"]), min(int(sample["max_count"]), n)
        mask = torch.zeros_like(count_logits[i], dtype=torch.bool)
        mask[lo:hi + 1] = True
        k = int(count_logits[i].masked_fill(~mask, -1e9).argmax().item())
        assert k == k_teacher, f"枚数が教師と違う: {k} != {k_teacher}"
        pred = sorted(logits[i, :n].topk(k=k).indices.tolist())
        assert pred == _teacher_topk(sample, k), (
            f"選択が教師と違う: {pred} != {_teacher_topk(sample, k)}")


def test_residual_init_matches_teacher_soft_target():
    """Δ=0 のとき方策分布が教師soft目標と一致＝蒸留損失が理論最小から始まる。"""
    samples = [_sample(i) for i in range(4)]
    cfg = TrainConfig()
    net = _residual_net(temperature=cfg.teacher_temperature)
    batch = collate_v3(samples)
    with torch.no_grad():
        logits, _, _ = net(batch)
    target = _teacher_distribution(
        batch.teacher_scores, batch.candidate_mask,
        cfg.teacher_temperature, cfg.teacher_clip)
    policy = torch.softmax(
        logits.masked_fill(~batch.candidate_mask, -1e9), dim=-1)
    assert torch.allclose(policy, target, atol=1e-5)


def test_teacher_dropout_drops_score_and_count_together():
    """dropout は必ず両方を落とす（片方だけ残すと単独経路の評価が汚れる）。"""
    samples = [_sample(i) for i in range(32)]
    net = _residual_net(dropout=1.0).train()   # p=1.0 → 必ず落ちる
    batch = collate_v3(samples)
    with torch.no_grad():
        logits, count_logits, _ = net(batch)
    # Δ=0 かつ教師入力が落ちているので、有効候補の logits は全て 0 になる
    assert torch.allclose(
        logits.masked_fill(~batch.candidate_mask, 0.0),
        torch.zeros_like(logits), atol=1e-6)
    assert torch.allclose(count_logits, torch.zeros_like(count_logits), atol=1e-6)


def test_residual_net_runs_without_teacher_input():
    """教師入力が無い場合は素のNN（単独経路）として動くこと。"""
    samples = [_sample(i) for i in range(3)]
    for s in samples:
        del s["teacher_scores"]
        del s["selected"]
    net = _residual_net()
    batch = collate_v3(samples)
    assert batch.teacher_scores is None and batch.teacher_count is None
    with torch.no_grad():
        logits, count_logits, _ = net(batch)
    assert torch.isfinite(count_logits).all()
    assert torch.isfinite(logits.masked_fill(~batch.candidate_mask, 0.0)).all()


def test_normalize_teacher_scores_ignores_unnecessary_sentinel():
    """UNNECESSARY(-1e7) は尺度計算から除外され、-clip で頭打ちになること。"""
    scores = torch.tensor([[100.0, 60.0, -1e7, 20.0]])
    valid = torch.ones_like(scores, dtype=torch.bool)
    out = normalize_teacher_scores(scores, valid, clip=10.0)
    assert out[0, 0].item() == 0.0            # 最大値は0
    assert out[0, 2].item() == -10.0          # sentinel は clip
    assert -10.0 < out[0, 1].item() < 0.0     # 実スコアは尺度内に収まる
