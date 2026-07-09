"""RUDDER Phase 0のデータ・モデル・指標テスト。"""
from __future__ import annotations

import numpy as np
import torch

from ptcg_rl import features as base
from ptcg_rl.rudder.phase0 import (
    GameSequence,
    Normalizer,
    ReturnPredictor,
    _collate,
    binary_metrics,
    stratified_game_split,
    vectorize_sample,
)
from ptcg_rl.soft_distill_v3 import features as v3


def _sample(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n_entities = 4
    n_candidates = 3
    n_history = 2
    return {
        "entity_card_ids": rng.integers(
            0, base.NUM_CARD_IDS, n_entities, dtype=np.int64
        ),
        "entity_cont": rng.normal(
            size=(n_entities, base.ENTITY_CONT_DIM)
        ).astype(np.float32),
        "entity_pos": rng.normal(
            size=(n_entities, v3.ENTITY_POS_DIM)
        ).astype(np.float32),
        "global_feats": rng.normal(size=base.GLOBAL_DIM).astype(np.float32),
        "candidate_type_ids": np.asarray([1, 8, 11], dtype=np.int64),
        "candidate_source_card_ids": np.asarray([10, 20, 30], dtype=np.int64),
        "candidate_target_card_ids": np.asarray([0, 40, 0], dtype=np.int64),
        "candidate_context_ids": np.asarray([1, 1, 2], dtype=np.int64),
        "candidate_select_type_ids": np.asarray([1, 1, 1], dtype=np.int64),
        "candidate_context_card_ids": np.asarray([0, 0, 0], dtype=np.int64),
        "candidate_effect_card_ids": np.asarray([0, 0, 0], dtype=np.int64),
        "candidate_attack_ids": np.asarray([0, 0, 2], dtype=np.int64),
        "candidate_cont": rng.normal(
            size=(n_candidates, v3.CANDIDATE_CONT_DIM)
        ).astype(np.float32),
        "history_type_ids": np.asarray([1, 2], dtype=np.int64),
        "history_player_ids": np.asarray([1, 2], dtype=np.int64),
        "history_card_ids": np.asarray([10, 20], dtype=np.int64),
        "history_target_card_ids": np.asarray([0, 30], dtype=np.int64),
        "history_attack_ids": np.asarray([0, 1], dtype=np.int64),
        "history_cont": rng.normal(
            size=(n_history, v3.HISTORY_CONT_DIM)
        ).astype(np.float32),
        "selected": [1],
        "min_count": 1,
        "max_count": 1,
        "turn": 3,
        "side": 0,
    }


def _game(index: int, opponent: int, target: float) -> GameSequence:
    rng = np.random.default_rng(index)
    length = 2 + index % 3
    return GameSequence(
        game_id=index,
        opponent=f"opp{opponent}",
        opponent_id=opponent,
        side=index % 2,
        target=target,
        state=rng.normal(size=(length, 7)).astype(np.float16),
        action=rng.normal(size=(length, 5)).astype(np.float16),
        turns=np.arange(length, dtype=np.int16),
        decision_indices=np.arange(length, dtype=np.int16),
        primary_action_types=np.zeros(length, dtype=np.int16),
        selected_counts=np.ones(length, dtype=np.int16),
        selected_source_ids=np.zeros(length, dtype=np.int16),
    )


def test_vectorize_sample_separates_state_and_selected_action():
    sample = _sample()
    state, action, meta = vectorize_sample(sample, 16, 8)
    assert state.ndim == action.ndim == 1
    assert np.isfinite(state).all() and np.isfinite(action).all()
    assert meta == {
        "primary_action_type": 8,
        "selected_count": 1,
        "selected_source_id": 20,
    }
    changed = dict(sample)
    changed["selected"] = [2]
    state2, action2, _ = vectorize_sample(changed, 16, 8)
    assert np.array_equal(state, state2)
    assert not np.array_equal(action, action2)


def test_game_split_has_no_leak_and_preserves_strata():
    games = [
        _game(i, opponent=i % 2, target=float((i // 2) % 2))
        for i in range(40)
    ]
    split = stratified_game_split(games, 0.7, 0.15, seed=3)
    assert not (set(split.train) & set(split.val))
    assert not (set(split.train) & set(split.test))
    assert not (set(split.val) & set(split.test))
    assert set(split.train) | set(split.val) | set(split.test) == set(range(40))
    for indices in (split.train, split.val, split.test):
        assert {(games[i].opponent_id, games[i].target) for i in indices} == {
            (0, 0.0), (0, 1.0), (1, 0.0), (1, 1.0)
        }


def test_return_predictor_causal_shapes_and_padding():
    games = [_game(0, 0, 0.0), _game(1, 1, 1.0)]
    batch = _collate(games)
    model = ReturnPredictor(
        state_dim=7, action_dim=5, n_opponents=2,
        hidden_dim=16, opponent_emb_dim=4, use_action=True,
    )
    logits = model(
        batch["state"], batch["action"], batch["opponent"], batch["lengths"]
    )
    assert logits.shape == batch["mask"].shape
    assert torch.isfinite(logits).all()
    logits[:, :2].sum().backward()
    payload = model.checkpoint(Normalizer(
        state_mean=np.zeros(7, dtype=np.float32),
        state_std=np.ones(7, dtype=np.float32),
        action_mean=np.zeros(5, dtype=np.float32),
        action_std=np.ones(5, dtype=np.float32),
    ))
    assert payload["schema"] == "rudder-phase0-v1"
    assert payload["model_config"]["use_action"] is True


def test_binary_metrics_known_ranking():
    perfect = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert perfect["auc"] == 1.0
    assert perfect["brier"] < 0.1
    tied = binary_metrics([0, 1], [0.5, 0.5])
    assert tied["auc"] == 0.5
