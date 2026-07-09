"""RUDDER Phase 1 collectorのschema・propensity整合性テスト。"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ptcg_rl.rudder.collector import (
    PHASE1_SCHEMA,
    _action_semantics,
    validate_shard_payload,
)
from ptcg_rl.soft_distill_v3 import features as v3


def _sample() -> dict:
    n = 3
    return {
        "candidate_type_ids": np.asarray([7, 8, 13], dtype=np.int64),
        "candidate_source_card_ids": np.asarray([10, 20, 30], dtype=np.int64),
        "candidate_target_card_ids": np.asarray([0, 40, 50], dtype=np.int64),
        "candidate_context_ids": np.asarray([1, 2, 3], dtype=np.int64),
        "candidate_select_type_ids": np.asarray([1, 1, 1], dtype=np.int64),
        "candidate_context_card_ids": np.zeros(n, dtype=np.int64),
        "candidate_effect_card_ids": np.zeros(n, dtype=np.int64),
        "candidate_attack_ids": np.asarray([0, 0, 5], dtype=np.int64),
        "equiv_ids": np.arange(n, dtype=np.int64),
    }


def _valid_payload() -> dict:
    sample = _sample()
    return {
        "schema": PHASE1_SCHEMA,
        "metadata": {
            "behavior_hashes": {"policy": "abc"},
        },
        "games": [{
            "game_id": 7,
            "behavior_name": "policy",
            "behavior_checkpoint_sha256": "abc",
            "learner_side": 0,
            "winner": 0,
            "terminal_reward": 1.0,
            "decisions": [{
                "decision_index": 0,
                "sample": sample,
                "events_before_action": {
                    "history_player_ids": np.asarray([0, 1, 2]),
                },
                "executed_action": [1],
                "executed_count": 1,
                "min_count": 1,
                "max_count": 1,
                "behavior_log_prob": -math.log(3),
                "behavior_entropy": math.log(3),
                "candidate_logits": np.zeros(3, dtype=np.float16),
                "count_logits": np.zeros(
                    v3.MAX_SELECT_COUNT + 1, dtype=np.float16
                ),
                "action_semantics": _action_semantics(sample, [1]),
            }],
        }],
    }


def test_action_semantics_uses_executed_indices():
    semantics = _action_semantics(_sample(), [2, 0])
    assert [row["index"] for row in semantics] == [2, 0]
    assert semantics[0]["type"] == 13
    assert semantics[0]["source_card_id"] == 30
    assert semantics[1]["type"] == 7


def test_validate_phase1_payload_accepts_exact_executed_action():
    result = validate_shard_payload(_valid_payload())
    assert result == {"games": 1, "decisions": 1, "game_ids": [7]}


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("executed_action", [3], "invalid action index"),
        ("executed_count", 2, "executed_count mismatch"),
        ("behavior_log_prob", float("nan"), "invalid behavior_log_prob"),
    ],
)
def test_validate_phase1_payload_rejects_corruption(field, value, message):
    payload = _valid_payload()
    payload["games"][0]["decisions"][0][field] = value
    with pytest.raises(ValueError, match=message):
        validate_shard_payload(payload)


def test_validate_phase1_payload_rejects_hidden_information():
    payload = _valid_payload()
    payload["games"][0]["decisions"][0]["sample"]["opp_hand_ids"] = np.asarray([1])
    with pytest.raises(ValueError, match="forbidden"):
        validate_shard_payload(payload)


def test_validate_phase1_payload_rejects_propensity_mismatch():
    payload = _valid_payload()
    payload["games"][0]["decisions"][0]["behavior_log_prob"] = -0.4
    with pytest.raises(ValueError, match="propensity mismatch"):
        validate_shard_payload(payload)


def test_validate_phase1_payload_rejects_action_semantics_mismatch():
    payload = _valid_payload()
    payload["games"][0]["decisions"][0]["action_semantics"][0]["index"] = 0
    with pytest.raises(ValueError, match="action_semantics index mismatch"):
        validate_shard_payload(payload)
