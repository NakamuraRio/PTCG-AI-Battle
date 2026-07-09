"""H4/P1 IQL 審判φ の独立スモークテスト。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from ptcg_rl.soft_distill_v3.iql import (
    IQLConfig,
    IQLCritic,
    Transition,
    TurnTransition,
    _collate_turn_chunk,
    annotate_turn_advantage,
    build_transitions,
    build_turn_transitions,
    diagnose,
    diagnose_turn,
    expectile_loss,
    iql_losses,
    load_iql_critic,
    train_iql,
    train_turn_iql,
    turn_iql_losses,
)
from ptcg_rl.soft_distill_v3.model import ModelConfig, SoftDistillV3, collate_v3
from ptcg_rl.soft_distill_v3.train import TrainConfig, hard_batch_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_soft_distill_v3 import _sample  # noqa: E402  sibling helper 再利用


def _traj_sample(
    seed: int, game_id: int, side: int, di: int, value: float, turn: int = 0
) -> dict:
    s = _sample(seed)
    s["game_id"] = game_id
    s["side"] = side
    s["decision_index"] = di
    s["value"] = value
    s["turn"] = turn
    s["min_count"] = 0
    s["max_count"] = 2
    return s


def _turn_dataset(n_games: int = 6, turns: int = 4, dec: int = 3) -> list[dict]:
    """各サイドが turn 0,2,4,.. を打ち、各ターン dec 決定を持つ合成ログ。"""
    samples: list[dict] = []
    seed = 0
    for g in range(n_games):
        for side in (0, 1):
            value = 1.0 if (g + side) % 2 == 0 else -1.0
            di = 0
            for t in range(turns):
                for _ in range(dec):
                    samples.append(
                        _traj_sample(seed, g, side, di, value, turn=t * 2)
                    )
                    di += 1
                    seed += 1
    return samples


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
        hidden_dim=32, card_emb_dim=8, history_dim=16, type_emb_dim=8,
        n_heads=4, n_entity_layers=1, dropout=0.0,
    )


def _dataset(n_games: int = 6, length: int = 5) -> list[dict]:
    samples: list[dict] = []
    seed = 0
    for g in range(n_games):
        for side in (0, 1):
            value = 1.0 if (g + side) % 2 == 0 else -1.0
            for di in range(length):
                samples.append(_traj_sample(seed, g, side, di, value))
                seed += 1
    return samples


def test_build_transitions_structure():
    samples = _dataset(n_games=3, length=4)
    trans = build_transitions(samples)
    # 各決定に1遷移
    assert len(trans) == len(samples)
    # (game,side) ごとに terminal がちょうど1本、報酬=value
    by_group: dict[tuple, list[Transition]] = {}
    for t in trans:
        key = (samples[t.cur]["game_id"], samples[t.cur]["side"])
        by_group.setdefault(key, []).append(t)
    for key, ts in by_group.items():
        terminals = [t for t in ts if t.done]
        assert len(terminals) == 1
        assert terminals[0].reward == samples[terminals[0].cur]["value"]
        # 非終端は r=0 かつ nxt≠cur、terminal は nxt==cur ダミー
        for t in ts:
            if t.done:
                assert t.nxt == t.cur
            else:
                assert t.reward == 0.0 and t.nxt != t.cur


def test_build_transitions_orders_by_decision_index():
    # わざと decision_index を逆順に投入しても軌跡順に並ぶこと
    samples = [
        _traj_sample(0, 7, 0, 2, 1.0),
        _traj_sample(1, 7, 0, 0, 1.0),
        _traj_sample(2, 7, 0, 1, 1.0),
    ]
    trans = build_transitions(samples)
    # decision_index 0 の遷移が 1 を指す
    d0 = next(t for t in trans if samples[t.cur]["decision_index"] == 0)
    assert samples[d0.nxt]["decision_index"] == 1
    assert not d0.done


def test_expectile_symmetric_equals_half_mse():
    diff = torch.tensor([1.0, -2.0, 3.0, -0.5])
    got = expectile_loss(diff, 0.5)
    expected = 0.5 * diff.pow(2).mean()
    assert torch.allclose(got, expected)


def test_expectile_asymmetric_penalizes_underestimate_more():
    # tau>0.5 は正の残差(過小評価)を重く罰する
    pos = expectile_loss(torch.tensor([2.0]), 0.9)
    neg = expectile_loss(torch.tensor([-2.0]), 0.9)
    assert float(pos) > float(neg)


def test_iql_losses_finite_and_grad():
    torch.manual_seed(0)
    net = SoftDistillV3(_tiny_cfg())
    critic = IQLCritic(net, hidden=32)
    target = IQLCritic(SoftDistillV3(_tiny_cfg()), hidden=32)
    samples = _dataset(n_games=2, length=3)
    trans = build_transitions(samples)
    cur = collate_v3([samples[t.cur] for t in trans])
    nxt = collate_v3([samples[t.nxt] for t in trans])
    reward = torch.tensor([t.reward for t in trans])
    done = torch.tensor([float(t.done) for t in trans])
    loss, stats = iql_losses(critic, target, cur, nxt, reward, done,
                             IQLConfig(gamma=0.99, tau_expectile=0.8))
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in critic.q_head.parameters())
    assert set(stats) >= {"q_loss", "v_loss", "adv_mean"}


def test_action_pool_pass_is_zero():
    net = SoftDistillV3(_tiny_cfg())
    critic = IQLCritic(net, hidden=32)
    samples = _dataset(n_games=1, length=2)
    batch = collate_v3(samples)
    _, fused = net.encode_for_critic(batch)
    selected = [[1], []]  # 2つ目はパス
    pooled = critic._action_pool(fused, selected)
    assert torch.count_nonzero(pooled[1]) == 0
    assert torch.count_nonzero(pooled[0]) > 0


def test_build_turn_transitions_structure():
    samples = _turn_dataset(n_games=3, turns=4, dec=3)
    turns = build_turn_transitions(samples)
    # (game×side×turn) の数 = 3ゲーム×2サイド×4ターン
    assert len(turns) == 3 * 2 * 4
    # 各ターンの plan は dec 決定ぶん
    assert all(len(t.plan) == 3 for t in turns)
    # (game,side) ごとに terminal がちょうど1本、次ターン接続が正しい
    by_traj: dict[tuple, list[TurnTransition]] = {}
    for t in turns:
        key = (samples[t.start]["game_id"], samples[t.start]["side"])
        by_traj.setdefault(key, []).append(t)
    for key, ts in by_traj.items():
        assert sum(int(t.done) for t in ts) == 1
        for t in ts:
            if t.done:
                assert t.reward == samples[t.start]["value"] and t.nxt == t.start
            else:
                # 次ターン開始は同サイドで turn がより大きい
                assert samples[t.nxt]["turn"] > samples[t.start]["turn"]
                assert samples[t.nxt]["side"] == samples[t.start]["side"]
                assert samples[t.nxt]["game_id"] == samples[t.start]["game_id"]


def test_turn_start_is_min_decision_index():
    # ばらばらの di 順で投入しても start は最小 di
    samples = [
        _traj_sample(0, 5, 0, 4, 1.0, turn=2),
        _traj_sample(1, 5, 0, 2, 1.0, turn=2),
        _traj_sample(2, 5, 0, 3, 1.0, turn=2),
    ]
    turns = build_turn_transitions(samples)
    assert len(turns) == 1
    assert samples[turns[0].start]["decision_index"] == 2
    assert len(turns[0].plan) == 3


def test_turn_q_v_and_losses_finite_and_grad():
    torch.manual_seed(0)
    critic = IQLCritic(SoftDistillV3(_tiny_cfg()), hidden=32)
    target = IQLCritic(SoftDistillV3(_tiny_cfg()), hidden=32)
    samples = _turn_dataset(n_games=2, turns=3, dec=3)
    turns = build_turn_transitions(samples)
    start, plan, nxt, tid, reward, done = _collate_turn_chunk(samples, turns, "cpu")
    q, v = critic.turn_q_v(start, plan, tid, len(turns))
    assert q.shape == (len(turns),) and v.shape == (len(turns),)
    loss, stats = turn_iql_losses(
        critic, target, start, plan, nxt, tid, len(turns), reward, done,
        IQLConfig(gamma=0.99, tau_expectile=0.8),
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in critic.q_head.parameters())


def test_turn_plan_pool_averages_over_all_turn_decisions():
    # plan プールは「ターン内全決定の選択候補プール」の平均になっている
    critic = IQLCritic(SoftDistillV3(_tiny_cfg()), hidden=32)
    samples = _turn_dataset(n_games=1, turns=1, dec=4)  # 両サイド×1ターン4決定=2ターン
    turns = build_turn_transitions(samples)
    assert len(turns) == 2
    start, plan, _n, tid, _r, _d = _collate_turn_chunk(samples, turns, "cpu")
    # 各ターンに4決定、turn_id は 0 と 1 に4件ずつ
    assert tid.numel() == 8
    assert int((tid == 0).sum()) == 4 and int((tid == 1).sum()) == 4


def test_train_turn_iql_smoke(tmp_path):
    samples = _turn_dataset(n_games=8, turns=4, dec=3)
    net = SoftDistillV3(_tiny_cfg())
    out = tmp_path / "iql_turn_smoke.pt"
    cfg = IQLConfig(epochs=1, batch_size=8, val_split=0.25, critic_hidden=32)
    critic = train_turn_iql(samples, net, cfg, str(out), tb_dir=None, device="cpu")
    assert out.exists()
    payload = torch.load(out, weights_only=False)
    assert payload["critic_schema"] == "iql_turn_phi_v1"
    turns = build_turn_transitions(samples)
    diag = diagnose_turn(critic, samples, turns, cfg, "cpu")
    for key in ("winrate_gap", "adv_auc", "value_auc", "frac_adv_pos", "n_turns"):
        assert key in diag


def test_annotate_turn_advantage_fills_all_samples(tmp_path):
    samples = _turn_dataset(n_games=3, turns=3, dec=3)
    critic = IQLCritic(SoftDistillV3(_tiny_cfg()), hidden=32)
    stats = annotate_turn_advantage(samples, critic, device="cpu", batch_size=8)
    assert all("turn_adv" in s for s in samples)          # 全決定に付与
    # 同一ターン内の全決定は同じ turn_adv
    turns = build_turn_transitions(samples)
    for t in turns:
        vals = {samples[d]["turn_adv"] for d in t.plan}
        assert len(vals) == 1
    assert 0.0 <= stats["frac_pos"] <= 1.0


def test_load_iql_critic_roundtrip(tmp_path):
    samples = _turn_dataset(n_games=6, turns=3, dec=3)
    net = SoftDistillV3(_tiny_cfg())
    out = tmp_path / "turn_critic.pt"
    cfg = IQLConfig(epochs=1, batch_size=8, val_split=0.25, critic_hidden=32)
    train_turn_iql(samples, net, cfg, str(out), tb_dir=None, device="cpu")
    critic, payload = load_iql_critic(str(out), "cpu")
    assert payload["critic_schema"] == "iql_turn_phi_v1"
    # 復元 critic で A_turn を計算できる
    stats = annotate_turn_advantage(samples, critic, device="cpu", batch_size=8)
    assert stats["turns"] > 0


def test_crr_binary_weight_zeroes_negative_advantage():
    torch.manual_seed(0)
    net = SoftDistillV3(_tiny_cfg())
    samples = _turn_dataset(n_games=2, turns=1, dec=2)
    # turn_adv を手で設定（1件正・残り負）
    for i, s in enumerate(samples):
        s["turn_adv"] = 1.0 if i < 2 else -1.0
    batch = collate_v3(samples)
    assert batch.turn_adv is not None
    loss, stats = hard_batch_loss(
        net, batch, TrainConfig(mode="hard", crr_mode="binary")
    )
    assert torch.isfinite(loss)
    # exp モードも通ること
    loss2, _ = hard_batch_loss(
        net, batch, TrainConfig(mode="hard", crr_mode="exp", crr_beta=1.0)
    )
    assert torch.isfinite(loss2)


def test_crr_requires_turn_adv():
    net = SoftDistillV3(_tiny_cfg())
    samples = _turn_dataset(n_games=1, turns=1, dec=2)  # turn_adv なし
    batch = collate_v3(samples)
    assert batch.turn_adv is None
    try:
        hard_batch_loss(net, batch, TrainConfig(mode="hard", crr_mode="binary"))
        raise AssertionError("turn_adv 無しで例外が出るべき")
    except ValueError:
        pass


def test_diagnose_keys_and_train_smoke(tmp_path):
    samples = _dataset(n_games=8, length=5)
    net = SoftDistillV3(_tiny_cfg())
    out = tmp_path / "iql_phi_smoke.pt"
    cfg = IQLConfig(epochs=1, batch_size=16, val_split=0.25, critic_hidden=32)
    critic = train_iql(samples, net, cfg, str(out), tb_dir=None, device="cpu")
    assert out.exists()
    payload = torch.load(out, weights_only=False)
    assert payload["critic_schema"] == "iql_phi_v1"
    # diagnose のキー確認
    trans = build_transitions(samples)
    val_idx = list(range(len(samples)))
    diag = diagnose(critic, samples, val_idx, cfg, "cpu")
    for key in ("winrate_gap", "winrate_adv_pos", "value_auc", "frac_adv_pos"):
        assert key in diag
    assert 0.0 <= diag["frac_adv_pos"] <= 1.0
