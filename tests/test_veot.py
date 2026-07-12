"""H6 step1 V_eot のユニットテスト（抽出器・PAV校正・ECE）。REQUIREMENTS §8.8.4。"""
import numpy as np

from ptcg_rl.soft_distill_v3.veot import (
    IsotonicCalibrator,
    build_end_of_turn_indices,
    expected_calibration_error,
    split_indices_3way,
    split_indices_by_game,
    won_labels,
)


def _sample(game, side, turn, di, value):
    return {"game_id": game, "side": side, "turn": turn,
            "decision_index": di, "value": value}


def test_end_of_turn_extracts_max_decision_per_turn():
    # game g, side0: turn2 に di 0,1,2 / turn4 に di 3,4。turn毎の最大diを取る。
    samples = [
        _sample("g", 0, 2, 0, 1.0),
        _sample("g", 0, 2, 1, 1.0),
        _sample("g", 0, 2, 2, 1.0),   # ← turn2の末端
        _sample("g", 0, 4, 3, 1.0),
        _sample("g", 0, 4, 4, 1.0),   # ← turn4の末端
    ]
    idx = sorted(build_end_of_turn_indices(samples))
    assert idx == [2, 4]


def test_end_of_turn_separates_sides_and_games():
    samples = [
        _sample("g1", 0, 1, 0, 1.0),
        _sample("g1", 1, 1, 0, -1.0),   # 別side
        _sample("g2", 0, 1, 0, 1.0),    # 別game
    ]
    # 3つの (game,side,turn) それぞれ1局面 = 全件が末端
    assert len(build_end_of_turn_indices(samples)) == 3


def test_won_labels_from_value_sign():
    samples = [_sample("g", 0, 1, 0, 1.0), _sample("g", 0, 2, 1, -1.0)]
    labels = won_labels(samples, [0, 1])
    assert labels.tolist() == [1.0, 0.0]


def test_split_by_game_no_leakage():
    samples = [_sample(f"g{k}", 0, 1, 0, 1.0) for k in range(10)]
    train, val = split_indices_by_game(samples, list(range(10)), 0.3, seed=0)
    train_games = {samples[i]["game_id"] for i in train}
    val_games = {samples[i]["game_id"] for i in val}
    assert train_games.isdisjoint(val_games)
    assert len(val) > 0 and len(train) > 0


def test_split_3way_disjoint_by_game():
    samples = [_sample(f"g{k}", k % 2, 1, 0, 1.0) for k in range(30)]
    train, calib, test = split_indices_3way(samples, list(range(30)), 0.2, seed=1)
    gt = {samples[i]["game_id"] for i in train}
    gc = {samples[i]["game_id"] for i in calib}
    gx = {samples[i]["game_id"] for i in test}
    assert gt.isdisjoint(gc) and gt.isdisjoint(gx) and gc.isdisjoint(gx)
    assert len(calib) > 0 and len(test) > 0 and len(train) > 0
    assert len(train) + len(calib) + len(test) == 30


def test_isotonic_is_monotone_and_reduces_ece():
    rng = np.random.default_rng(0)
    # 生確率は真の勝率より過信（0.5から離れる方向にシフト）した設定
    true_p = rng.uniform(0, 1, size=4000)
    labels = (rng.uniform(0, 1, size=4000) < true_p).astype(np.float64)
    raw = np.clip((true_p - 0.5) * 1.6 + 0.5, 0, 1)   # 過信
    cal = IsotonicCalibrator.fit(raw, labels)
    mapped = cal.apply(raw)
    # 単調性: xでソートしたとき出力も非減少
    order = np.argsort(raw)
    assert np.all(np.diff(mapped[order]) >= -1e-9)
    ece_raw = expected_calibration_error(raw, labels)
    ece_cal = expected_calibration_error(mapped, labels)
    assert ece_cal <= ece_raw + 1e-9


def test_ece_perfect_calibration_is_zero():
    # p=label のとき ECE=0
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(probs, labels) == 0.0


def test_isotonic_roundtrip_serialization():
    rng = np.random.default_rng(1)
    raw = rng.uniform(0, 1, size=500)
    labels = (rng.uniform(0, 1, size=500) < raw).astype(np.float64)
    cal = IsotonicCalibrator.fit(raw, labels)
    restored = IsotonicCalibrator.from_dict(cal.to_dict())
    probe = np.linspace(0, 1, 50)
    assert np.allclose(cal.apply(probe), restored.apply(probe))
