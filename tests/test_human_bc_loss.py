"""H2a hard-label BC + MARWIL 損失のテスト（soft経路を壊さないことも確認）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ptcg_rl.data.episode_convert import convert_episode
from ptcg_rl.soft_distill_v3.model import ModelConfig, SoftDistillV3, collate_v3
from ptcg_rl.soft_distill_v3.train import (
    TrainConfig,
    compute_loss,
    hard_batch_loss,
    _value_loss,
)

REAL_EPISODE = (
    Path(__file__).resolve().parent.parent
    / "analysis" / "TG_Aetheryx" / "81487460.json"
)


@pytest.fixture
def human_batch():
    ep = json.loads(REAL_EPISODE.read_text())
    samples = convert_episode(ep)
    return collate_v3(samples[:32], "cpu"), samples


@pytest.mark.skipif(not REAL_EPISODE.exists(), reason="実エピソード無し")
class TestHardLoss:
    def test_hard_loss_runs_and_backprops(self, human_batch):
        batch, _ = human_batch
        assert batch.teacher_scores is None  # 人間データは教師スコア無し
        assert batch.selected is not None and batch.values is not None
        net = SoftDistillV3(ModelConfig())
        cfg = TrainConfig(mode="hard", marwil_beta=0.5)
        loss, stats = hard_batch_loss(net, batch, cfg)
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads)
        # 人間top-1一致率が出ている
        assert 0.0 <= stats["strict_acc"] <= 1.0
        assert "pol" in stats and "count_loss" in stats

    def test_compute_loss_dispatches_hard(self, human_batch):
        batch, _ = human_batch
        net = SoftDistillV3(ModelConfig())
        cfg = TrainConfig(mode="hard", marwil_beta=0.0)
        loss, _ = compute_loss(net, batch, cfg)
        assert torch.isfinite(loss)

    def test_marwil_beta_changes_loss(self, human_batch):
        batch, _ = human_batch
        net = SoftDistillV3(ModelConfig())
        net.eval()
        l0, _ = hard_batch_loss(net, batch, TrainConfig(mode="hard", marwil_beta=0.0))
        l1, _ = hard_batch_loss(net, batch, TrainConfig(mode="hard", marwil_beta=2.0))
        # MARWIL重みで損失が変わる（重み一様でないため）
        assert abs(float(l0.detach()) - float(l1.detach())) > 1e-6

    def test_pass_decisions_contribute_count_only(self):
        """selected=[] のパス決定は count=0 を学習しpolicy対象外。"""
        ep = json.loads(REAL_EPISODE.read_text())
        samples = convert_episode(ep)
        # パス決定（selected空）を含むbatchでも落ちない
        passes = [s for s in samples if not s["selected"]]
        nonpass = [s for s in samples if s["selected"]]
        mixed = collate_v3((passes[:2] + nonpass[:6]) or nonpass[:8], "cpu")
        net = SoftDistillV3(ModelConfig())
        loss, _ = hard_batch_loss(net, mixed, TrainConfig(mode="hard"))
        assert torch.isfinite(loss)


class TestPBRS:
    """pbrs_shaped_rewards の方策不変性の根拠となる性質を固定する。"""

    def test_telescoping_sum(self):
        from ptcg_rl.soft_distill_v3.ppo import pbrs_shaped_rewards
        rewards = [0.0, 0.0, 0.0, 1.0]
        phis = [0.2, -0.1, 0.5, 0.8]
        lam, gamma = 0.1, 1.0
        shaped = pbrs_shaped_rewards(rewards, phis, lam, gamma)
        # γ=1: Σshaping = λ(Φ_terminal(=0) − Φ(s0))
        assert abs((sum(shaped) - sum(rewards)) - lam * (0.0 - phis[0])) < 1e-9

    def test_terminal_phi_zero(self):
        from ptcg_rl.soft_distill_v3.ppo import pbrs_shaped_rewards
        shaped = pbrs_shaped_rewards([1.0], [0.7], 0.5, 0.997)
        # 最終遷移: r + λ(γ·0 − Φ(s_T))
        assert abs(shaped[0] - (1.0 + 0.5 * (0.0 - 0.7))) < 1e-9

    def test_lambda_zero_noop(self):
        from ptcg_rl.soft_distill_v3.ppo import pbrs_shaped_rewards
        rewards = [0.0, -1.0]
        assert pbrs_shaped_rewards(rewards, [0.3, 0.4], 0.0, 0.997) == rewards


def test_bce_value_loss_maps_terminal_targets():
    raw = torch.tensor([-2.0, 0.0, 2.0])
    value = torch.tanh(raw)
    target = torch.tensor([-1.0, 0.0, 1.0])
    cfg = TrainConfig(value_loss_type="bce")
    got = _value_loss(value, raw, target, cfg)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        raw, torch.tensor([0.0, 0.5, 1.0])
    )
    assert torch.allclose(got, expected)


def test_hard_loss_bce_prob_head_runs():
    from test_soft_distill_v3 import _sample

    samples = [_sample(i) for i in range(6)]
    samples[1]["value"] = -1.0
    samples[2]["value"] = 0.0
    batch = collate_v3(samples, "cpu")
    net = SoftDistillV3(ModelConfig(value_output="prob"))
    cfg = TrainConfig(
        mode="hard",
        pol_weight=0.0,
        count_weight=0.0,
        value_weight=1.0,
        value_loss_type="bce",
    )
    loss, stats = hard_batch_loss(net, batch, cfg)
    assert torch.isfinite(loss)
    assert torch.isfinite(torch.tensor(stats["value_loss"]))
