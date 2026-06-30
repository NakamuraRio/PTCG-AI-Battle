"""PFSPLeague のスモークテスト（SDK・実環境・GPU 不要）。"""
import torch
import pytest
from ptcg_rl.training.pfsp_league import PFSPLeague, Opponent


def _dummy_sd():
    """テスト用ダミー state_dict（形状は PointerActorCritic と無関係）。"""
    return {"w": torch.zeros(2, 2)}


# ---- 基本動作 ----

def test_empty_sample():
    league = PFSPLeague(seed=0)
    assert league.sample() is None
    assert len(league) == 0


def test_add_random_and_sample():
    league = PFSPLeague(pool_size=5, seed=0)
    league.add_random()
    assert len(league) == 1
    opp = league.sample()
    assert opp is not None
    assert opp.kind == "random"
    assert opp.name == "random"


def test_add_snapshot_naming():
    league = PFSPLeague(pool_size=5, seed=0)
    league.add_snapshot(_dummy_sd())
    league.add_snapshot(_dummy_sd())
    names = [o.name for o in league._opponents]
    assert names == ["snap_0", "snap_1"]


def test_no_duplicate_random():
    league = PFSPLeague(seed=0)
    league.add_random()
    league.add_random()
    assert len(league) == 1  # 2回追加しても1つだけ


def test_no_duplicate_rule_based():
    league = PFSPLeague(seed=0)
    league.add_rule_based("mega_lucario")
    league.add_rule_based("mega_lucario")
    assert len(league) == 1


# ---- PFSP 重み ----

def test_pfsp_weights_favor_weak():
    """苦手相手（learner 勝率が低い）ほどサンプリング重みが大きい。"""
    league = PFSPLeague(pool_size=5, alpha=1.0, eps=0.01, seed=42)
    league.add_random()
    league.add_snapshot(_dummy_sd())

    # random に負け続ける → winrate_ema が下がる → 重みが上がる
    for _ in range(20):
        league.update_result("random", learner_won=False)
    # snap_0 に勝ち続ける → winrate_ema が上がる → 重みが下がる
    for _ in range(20):
        league.update_result("snap_0", learner_won=True)

    w = league._weights()
    names = [o.name for o in league._opponents]
    r_idx = names.index("random")
    s_idx = names.index("snap_0")
    assert w[r_idx] > w[s_idx], (
        f"苦手相手(random)の重み {w[r_idx]:.3f} が "
        f"得意相手(snap_0)の重み {w[s_idx]:.3f} を上回るべき"
    )


def test_weights_sum_to_one():
    league = PFSPLeague(seed=0)
    league.add_random()
    league.add_snapshot(_dummy_sd())
    league.add_rule_based("dragapult")
    w = league._weights()
    assert abs(w.sum() - 1.0) < 1e-9


# ---- プールサイズ上限 ----

def test_pool_size_eviction():
    """pool_size を超えたら最も弱い（winrate_ema 最大）の neural が除去される。"""
    league = PFSPLeague(pool_size=2, seed=0)
    league.add_snapshot(_dummy_sd())  # snap_0
    league.add_snapshot(_dummy_sd())  # snap_1
    assert len(league) == 2

    # snap_0 を「learner が圧勝する弱相手」にする
    for _ in range(15):
        league.update_result("snap_0", learner_won=True)

    # 3つ目を追加 → pool_size=2 を超えるので snap_0（最弱）が除去される
    league.add_snapshot(_dummy_sd())  # snap_2
    assert len(league) == 2
    names = [o.name for o in league._opponents]
    assert "snap_0" not in names, f"snap_0 が除去されていない: {names}"


# ---- 自己対戦比率 ----

def test_should_self_play_always():
    league = PFSPLeague(self_play_ratio=1.0, seed=0)
    assert all(league.should_self_play() for _ in range(20))


def test_should_self_play_never():
    league = PFSPLeague(self_play_ratio=0.0, seed=0)
    assert not any(league.should_self_play() for _ in range(20))


# ---- EMA 更新 ----

def test_ema_update_direction():
    league = PFSPLeague(seed=0)
    league.add_random()
    opp = league._opponents[0]
    initial = opp.winrate_ema

    # 勝ちを10回報告 → 上昇
    for _ in range(10):
        league.update_result("random", learner_won=True)
    assert opp.winrate_ema > initial

    peak = opp.winrate_ema
    # 負けを10回報告 → 下降
    for _ in range(10):
        league.update_result("random", learner_won=False)
    assert opp.winrate_ema < peak


# ---- winrate_summary ----

def test_winrate_summary_keys():
    league = PFSPLeague(seed=0)
    league.add_random()
    league.add_rule_based("ionos")
    summary = league.winrate_summary()
    assert set(summary.keys()) == {"random", "ionos"}
    assert all(0.0 <= v <= 1.0 for v in summary.values())
