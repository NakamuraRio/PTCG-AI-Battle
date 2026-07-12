"""§8.8.13 ペア比較学習（leaf_rank）のユニットテスト。"""
import numpy as np
import pytest
import torch

from ptcg_rl.soft_distill_v3.pairwise_value import (
    PairwiseConfig,
    _auc,
    pairwise_loss,
    split_forks_by_game,
)


# ---------------------------------------------------------------------------
# pairwise_loss
# ---------------------------------------------------------------------------

def test_pairwise_loss_prefers_correct_order():
    y = torch.tensor([0.9, 0.1])          # サンプル0が良い
    good = torch.tensor([2.0, -2.0])      # 正順
    bad = torch.tensor([-2.0, 2.0])       # 逆順
    l_good, m1 = pairwise_loss(good, y, [(0, 2)], bce_weight=0.0)
    l_bad, m2 = pairwise_loss(bad, y, [(0, 2)], bce_weight=0.0)
    assert l_good.item() < l_bad.item()
    assert m1["n_pairs"] == 1 and m2["n_pairs"] == 1


def test_pairwise_loss_tied_labels_have_zero_weight():
    y = torch.tensor([0.5, 0.5])
    z = torch.tensor([3.0, -3.0])
    loss, m = pairwise_loss(z, y, [(0, 2)], bce_weight=0.0)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    assert m["n_pairs"] == 0


def test_pairwise_loss_weighted_by_label_gap():
    # 同じ逆順でもラベル差が大きいペアほど損失が大きい
    z = torch.tensor([-1.0, 1.0])
    small, _ = pairwise_loss(z, torch.tensor([0.55, 0.45]), [(0, 2)], 0.0)
    large, _ = pairwise_loss(z, torch.tensor([0.95, 0.05]), [(0, 2)], 0.0)
    assert large.item() > small.item()


def test_pairwise_loss_multiple_forks_and_bce():
    y = torch.tensor([1.0, 0.0, 0.8, 0.2])
    z = torch.tensor([1.0, -1.0, 0.5, -0.5])
    loss, m = pairwise_loss(z, y, [(0, 2), (2, 4)], bce_weight=0.5)
    assert m["n_pairs"] == 2
    assert loss.item() > 0.0
    # fork境界を跨ぐペアは作られない（(0,2)と(2,4)で計2ペアのみ）


def test_pairwise_loss_single_member_fork_is_bce_only():
    y = torch.tensor([0.7])
    z = torch.tensor([0.3])
    loss, m = pairwise_loss(z, y, [(0, 1)], bce_weight=1.0)
    assert m["n_pairs"] == 0
    expected = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)


def test_pairwise_gradient_flows():
    y = torch.tensor([0.9, 0.1])
    z = torch.tensor([0.0, 0.0], requires_grad=True)
    loss, _ = pairwise_loss(z, y, [(0, 2)], bce_weight=0.3)
    loss.backward()
    assert z.grad is not None and z.grad.abs().sum() > 0
    # 良い方(0)のロジットは上げ、悪い方(1)は下げる勾配
    assert z.grad[0] < 0 and z.grad[1] > 0  # 勾配降下で z0↑ z1↓


# ---------------------------------------------------------------------------
# split / auc
# ---------------------------------------------------------------------------

def test_split_forks_same_game_same_side():
    samples = [{"game_id": f"g{i // 4}"} for i in range(40)]  # 10 game × 4
    forks = [[i, i + 1] for i in range(0, 40, 2)]  # 2サンプル/fork
    train, val = split_forks_by_game(forks, samples, val_split=0.3, seed=1)
    train_games = {samples[f[0]]["game_id"] for f in train}
    val_games = {samples[f[0]]["game_id"] for f in val}
    assert train_games.isdisjoint(val_games)   # gameが両側に跨らない
    assert len(train) + len(val) == len(forks)
    # 決定的（再現性）
    train2, val2 = split_forks_by_game(forks, samples, val_split=0.3, seed=1)
    assert train == train2 and val == val2


def test_auc_perfect_and_random():
    score = np.array([0.9, 0.8, 0.2, 0.1])
    label = np.array([1.0, 1.0, 0.0, 0.0])
    assert _auc(score, label) == pytest.approx(1.0)
    assert _auc(1.0 - score, label) == pytest.approx(0.0)


def test_config_defaults():
    cfg = PairwiseConfig()
    assert cfg.min_rollouts >= 1 and 0 < cfg.val_split < 1


# ---------------------------------------------------------------------------
# headroom捕獲率（evaluate_pairwise の kinds 経路）
# ---------------------------------------------------------------------------

class _FixedLogitModel:
    """encoded の 'z' フィールドをそのままロジットとして返すスタブ。"""

    def eval(self):
        return self

    def train(self):
        return self

    def logit(self, batch):
        return batch


def test_capture_metrics_with_fixed_logits(monkeypatch):
    import ptcg_rl.soft_distill_v3.pairwise_value as pv

    # collate_v3 を「encodedのzをテンソル化するだけ」に差し替え
    monkeypatch.setattr(
        pv, "collate_v3",
        lambda samples, device: torch.tensor([s["z"] for s in samples]),
    )
    # fork = [greedy(w=0.4), temp(w=0.7), random(w=0.1)]
    # y = 1−w = [0.6, 0.3, 0.9]。root視点最良 = w最大 = z最小。
    y = np.array([0.6, 0.3, 0.9], dtype=np.float32)
    kinds = ["greedy", "temp", "random"]
    forks = [[0, 1, 2]]

    # モデルが正しくtemp(1)を最良(z最小)と評価 → 捕獲 = w1−w0 = +0.3
    encoded = [{"z": 0.5}, {"z": -1.0}, {"z": 2.0}]
    m = pv.evaluate_pairwise(_FixedLogitModel(), encoded, y, forks, "cpu",
                             kinds=kinds)
    assert m["captured_pt"] == pytest.approx(30.0)
    assert m["oracle_pt"] == pytest.approx(30.0)   # oracle=w最大(0.7)−w0(0.4)
    assert m["capture_forks"] == 1

    # モデルが誤ってrandom(2)を最良と評価 → 捕獲 = w2−w0 = −0.3（マイナス）
    encoded_bad = [{"z": 0.5}, {"z": 1.0}, {"z": -2.0}]
    m2 = pv.evaluate_pairwise(_FixedLogitModel(), encoded_bad, y, forks, "cpu",
                              kinds=kinds)
    assert m2["captured_pt"] == pytest.approx(-30.0)
    assert m2["oracle_pt"] == pytest.approx(30.0)


def test_capture_skips_forks_without_greedy(monkeypatch):
    import ptcg_rl.soft_distill_v3.pairwise_value as pv

    monkeypatch.setattr(
        pv, "collate_v3",
        lambda samples, device: torch.tensor([s["z"] for s in samples]),
    )
    y = np.array([0.6, 0.3], dtype=np.float32)
    m = pv.evaluate_pairwise(
        _FixedLogitModel(), [{"z": 0.0}, {"z": 1.0}], y, [[0, 1]], "cpu",
        kinds=["temp", "random"])  # greedyなし
    assert m["capture_forks"] == 0
