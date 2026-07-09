"""RUDDER Phase 3 OPE estimatorと安全gateのテスト。"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from ptcg_rl.rudder.phase3 import (
    Phase3Config,
    _normalized_weights,
    _rank_agreement,
    _bootstrap_indices,
    _validate_inputs,
    rudder_wpdis,
    trajectory_wis,
)


def _game(index: int, reward: float, behavior: str = "a") -> dict:
    redistributed = np.asarray(
        [0.2 * reward, 0.3 * reward, 0.5 * reward], dtype=np.float32
    )
    behavior_logp = np.asarray([-0.3, -0.4, -0.2], dtype=np.float32)
    return {
        "game_id": index,
        "behavior": behavior,
        "opponent": "opp",
        "side": index % 2,
        "terminal_reward": reward,
        "baseline_return": 0.0,
        "redistributed_advantage": redistributed,
        "behavior_log_probs": behavior_logp,
        "target_log_probs": {
            "identity": behavior_logp.copy(),
        },
    }


def test_normalized_weights_are_stable_and_report_ess():
    weights, ess = _normalized_weights(
        np.asarray([-1000.0, -1001.0, -1002.0])
    )
    assert np.isclose(weights.sum(), 1.0)
    assert np.isfinite(weights).all()
    assert 1.0 <= ess <= 3.0


def test_identity_wis_matches_empirical_return():
    games = [_game(0, 1.0), _game(1, -1.0), _game(2, 1.0)]
    result = trajectory_wis(games, "identity")
    assert np.isclose(result["estimate"], 1.0 / 3.0)
    assert np.isclose(result["ess"], 3.0)


def test_identity_rudder_wpdis_preserves_mean_return():
    games = [_game(0, 1.0), _game(1, -1.0), _game(2, 1.0)]
    result = rudder_wpdis(games, "identity")
    assert np.isclose(result["estimate"], 1.0 / 3.0)
    assert np.isclose(result["ess"]["minimum_ratio"], 1.0)


def test_identity_rudder_wpdis_preserves_variable_length_returns():
    games = [_game(0, 1.0), _game(1, -1.0), _game(2, 1.0)]
    games[0]["redistributed_advantage"] = np.asarray(
        [0.4, 0.6], dtype=np.float32
    )
    games[0]["behavior_log_probs"] = games[0]["behavior_log_probs"][:2]
    games[0]["target_log_probs"]["identity"] = (
        games[0]["target_log_probs"]["identity"][:2]
    )
    result = rudder_wpdis(games, "identity")
    assert np.isclose(result["estimate"], 1.0 / 3.0)
    assert np.isclose(result["ess"]["minimum_ratio"], 1.0)


def test_rank_agreement_detects_reversal():
    reference = {"a": 0.5, "b": 0.0, "c": -0.5}
    assert _rank_agreement(reference, reference) == 1.0
    reversed_order = {"a": -0.5, "b": 0.0, "c": 0.5}
    assert _rank_agreement(reference, reversed_order) == 0.0


def test_bootstrap_preserves_behavior_opponent_side_strata():
    games = [
        {
            **_game(index, 1.0, behavior),
            "opponent": f"opp{index % 2}",
            "side": index % 2,
        }
        for index, behavior in enumerate(["a", "a", "b", "b"])
    ]
    sample = _bootstrap_indices(games, samples=1, seed=2)[0]
    expected = sorted(
        (game["behavior"], game["opponent"], game["side"]) for game in games
    )
    actual = sorted(
        (
            games[int(index)]["behavior"],
            games[int(index)]["opponent"],
            games[int(index)]["side"],
        )
        for index in sample
    )
    assert actual == expected


def test_phase3_rejects_failed_phase2_without_override(tmp_path):
    phase1 = tmp_path / "phase1"
    phase1.mkdir()
    (phase1 / "manifest.json").write_text(json.dumps({
        "schema": "rudder-trajectory-v1",
        "status": "complete",
    }), encoding="utf-8")
    phase2_metrics = tmp_path / "phase2.json"
    phase2_metrics.write_text(json.dumps({
        "schema": "rudder-phase2-v1",
        "phase2_passed": False,
        "phase2_config": {"max_games": None},
        "data": {"phase1_status_at_build": "complete"},
    }), encoding="utf-8")
    attributions = tmp_path / "attributions.pt"
    torch.save({
        "schema": "rudder-phase2-v1",
        "subset": "raw_heldout_test_natural_outcomes",
        "games": [],
    }, attributions)
    cfg = Phase3Config(
        phase1_dir=str(phase1),
        phase2_metrics_path=str(phase2_metrics),
        attributions_path=str(attributions),
    )
    with pytest.raises(RuntimeError, match="Phase 2 gate未通過"):
        _validate_inputs(cfg)
