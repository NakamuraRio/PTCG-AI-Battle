"""RUDDER Phase 2 exact-action特徴・split・propensityのテスト。"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from ptcg_rl import features as base
from ptcg_rl.rudder.phase2 import (
    PHASE2_SCHEMA,
    Phase2Config,
    Phase2GameSequence,
    _save_attributions,
    balance_phase2_evaluation,
    build_phase2_cache,
    propensity_diagnostics,
    stratified_phase2_split,
    vectorize_phase2_decision,
)
from ptcg_rl.soft_distill_v3 import features as v3


def _sample(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "entity_card_ids": np.asarray([10, 20], dtype=np.int64),
        "entity_cont": rng.normal(
            size=(2, base.ENTITY_CONT_DIM)
        ).astype(np.float32),
        "entity_pos": rng.normal(
            size=(2, v3.ENTITY_POS_DIM)
        ).astype(np.float32),
        "global_feats": rng.normal(size=base.GLOBAL_DIM).astype(np.float32),
        "candidate_type_ids": np.asarray([1, 8, 11], dtype=np.int64),
        "candidate_source_card_ids": np.asarray([10, 20, 30], dtype=np.int64),
        "candidate_target_card_ids": np.asarray([0, 40, 0], dtype=np.int64),
        "candidate_context_ids": np.asarray([1, 1, 2], dtype=np.int64),
        "candidate_select_type_ids": np.asarray([1, 1, 1], dtype=np.int64),
        "candidate_context_card_ids": np.zeros(3, dtype=np.int64),
        "candidate_effect_card_ids": np.zeros(3, dtype=np.int64),
        "candidate_attack_ids": np.asarray([0, 0, 2], dtype=np.int64),
        "candidate_cont": rng.normal(
            size=(3, v3.CANDIDATE_CONT_DIM)
        ).astype(np.float32),
        "history_type_ids": np.asarray([1, 2], dtype=np.int64),
        "history_player_ids": np.asarray([1, 2], dtype=np.int64),
        "history_card_ids": np.asarray([10, 20], dtype=np.int64),
        "history_target_card_ids": np.asarray([0, 30], dtype=np.int64),
        "history_attack_ids": np.asarray([0, 1], dtype=np.int64),
        "history_cont": rng.normal(
            size=(2, v3.HISTORY_CONT_DIM)
        ).astype(np.float32),
        "min_count": 1,
        "max_count": 1,
    }


def _decision(chosen: int = 1) -> dict:
    return {
        "decision_index": 0,
        "turn": 3,
        "sample": _sample(),
        "events_before_action": {
            "history_type_ids": np.asarray([3], dtype=np.int64),
            "history_player_ids": np.asarray([0], dtype=np.int64),
            "history_cont": np.zeros(
                (1, v3.HISTORY_CONT_DIM), dtype=np.float32
            ),
        },
        "executed_action": [chosen],
        "behavior_log_prob": -1.2,
        "behavior_entropy": 0.7,
    }


def _game(
    index: int,
    behavior: int,
    opponent: int,
    side: int,
    target: int,
) -> Phase2GameSequence:
    rng = np.random.default_rng(index)
    length = 2 + index % 3
    return Phase2GameSequence(
        game_id=index,
        opponent=f"opp{opponent}",
        opponent_id=opponent,
        behavior=f"behavior{behavior}",
        behavior_id=behavior,
        side=side,
        target=float(target),
        terminal_reward=1.0 if target else -1.0,
        state=rng.normal(size=(length, 7)).astype(np.float16),
        action=rng.normal(size=(length, 5)).astype(np.float16),
        turns=np.arange(length, dtype=np.int16),
        decision_indices=np.arange(length, dtype=np.int16),
        primary_action_types=np.zeros(length, dtype=np.int16),
        selected_counts=np.ones(length, dtype=np.int16),
        selected_source_ids=np.zeros(length, dtype=np.int32),
        behavior_log_probs=np.full(length, -1.0 - behavior, dtype=np.float32),
        behavior_entropies=np.full(length, 0.5, dtype=np.float32),
    )


def test_phase2_vector_uses_exact_action_but_not_propensity():
    decision = _decision(chosen=1)
    state, action, meta = vectorize_phase2_decision(decision, side=0)
    decision["behavior_log_prob"] = -99.0
    state2, action2, _ = vectorize_phase2_decision(decision, side=0)
    assert np.array_equal(state, state2)
    assert np.array_equal(action, action2)
    assert meta["primary_action_type"] == 8

    decision["executed_action"] = [2]
    state3, action3, meta3 = vectorize_phase2_decision(decision, side=0)
    assert np.array_equal(state, state3)
    assert not np.array_equal(action, action3)
    assert meta3["primary_action_type"] == 11


def test_phase2_event_actor_class_changes_state_only():
    decision = _decision()
    state, action, _ = vectorize_phase2_decision(decision, side=0)
    decision["events_before_action"]["history_player_ids"][0] = 2
    state2, action2, _ = vectorize_phase2_decision(decision, side=0)
    assert not np.array_equal(state, state2)
    assert np.array_equal(action, action2)


def test_phase2_rejects_misaligned_public_event_arrays():
    decision = _decision()
    decision["events_before_action"]["history_player_ids"] = np.asarray(
        [0, 1], dtype=np.int64
    )
    with pytest.raises(ValueError, match="公開イベント配列長が不一致"):
        vectorize_phase2_decision(decision, side=0)


def test_phase2_split_is_game_level_and_stratified():
    games: list[Phase2GameSequence] = []
    index = 0
    for behavior in range(2):
        for opponent in range(2):
            for side in range(2):
                for target in range(2):
                    for _ in range(6):
                        games.append(
                            _game(index, behavior, opponent, side, target)
                        )
                        index += 1
    split = stratified_phase2_split(games, 0.7, 0.15, seed=3)
    assert not set(split.train) & set(split.val)
    assert not set(split.train) & set(split.test)
    assert not set(split.val) & set(split.test)
    expected = {
        (behavior, opponent, side, target)
        for behavior in range(2)
        for opponent in range(2)
        for side in range(2)
        for target in range(2)
    }
    for indices in (split.train, split.val, split.test):
        actual = {
            (
                games[i].behavior_id,
                games[i].opponent_id,
                games[i].side,
                int(games[i].target),
            )
            for i in indices
        }
        assert actual == expected


def test_phase2_evaluation_is_outcome_balanced_within_context():
    games = [
        _game(i, behavior=0, opponent=0, side=0, target=int(i >= 8))
        for i in range(10)
    ]
    from ptcg_rl.rudder.phase0 import Split

    split = Split(train=(), val=tuple(range(10)), test=tuple(range(10)))
    balanced, metadata = balance_phase2_evaluation(games, split, seed=4)
    for indices in (balanced.val, balanced.test):
        targets = [int(games[i].target) for i in indices]
        assert targets.count(0) == targets.count(1) == 2
    assert metadata["outcome_ratio"] == "1:1"


def test_propensity_diagnostics_reports_clipped_ess():
    games = [
        _game(0, 0, 0, 0, 0),
        _game(1, 1, 0, 1, 1),
    ]
    result = propensity_diagnostics(games, [0, 1], inverse_clip=10.0)
    assert result["overall"]["decisions"] == sum(g.length for g in games)
    assert 0 < result["overall"]["inverse_propensity_ess_ratio"] <= 1
    assert set(result["by_behavior"]) == {"behavior0", "behavior1"}


def test_attribution_artifact_conserves_terminal_advantage(tmp_path):
    game = _game(0, 0, 0, 0, 1)
    predictions = {
        game.game_id: np.linspace(0.5, 0.8, game.length, dtype=np.float32)
    }
    path = tmp_path / "attributions.pt"
    result = _save_attributions([game], [0], predictions, {0: 0.4}, str(path))
    assert result["max_conservation_error"] < 1e-6
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["schema"] == PHASE2_SCHEMA
    assert payload["subset"] == "heldout_test"
    row = payload["games"][0]
    assert math.isclose(
        float(row["redistributed_advantage"].sum())
        + float(row["baseline_return"]),
        game.terminal_reward,
        abs_tol=1e-6,
    )


def test_full_phase2_rejects_incomplete_phase1(tmp_path):
    phase1 = tmp_path / "phase1"
    phase1.mkdir()
    (phase1 / "manifest.json").write_text(json.dumps({
        "schema": "rudder-trajectory-v1",
        "status": "running",
    }), encoding="utf-8")
    cfg = Phase2Config(
        phase1_dir=str(phase1),
        cache_path=str(tmp_path / "cache.pt"),
    )
    with pytest.raises(RuntimeError, match="Phase 1収集中"):
        build_phase2_cache(cfg)
