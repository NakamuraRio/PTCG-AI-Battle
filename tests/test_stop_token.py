"""STOPトークン（minCount==0の見送り/可変枚数）機構のスモーク。SDK不要。"""
import numpy as np
import torch

from ptcg_rl import features as F
from ptcg_rl.agents.pointer_policy import (env_action, sample_action,
                                           set_logprob_entropy)


def _fo(n_real: int, with_stop: bool) -> F.FeaturizedObs:
    n = n_real + (1 if with_stop else 0)
    ot = list(range(n_real)) + ([F.STOP_OPTION_TYPE] if with_stop else [])
    return F.FeaturizedObs(
        entity_card_ids=np.zeros(1, np.int64),
        entity_cont=np.zeros((1, F.ENTITY_CONT_DIM), np.float32),
        global_feats=np.zeros(F.GLOBAL_DIM, np.float32),
        option_type_ids=np.asarray(ot, np.int64),
        option_card_ids=np.zeros(n, np.int64),
        option_cont=np.zeros((n, F.OPTION_CONT_DIM), np.float32),
    )


def test_stop_index_of():
    assert F.stop_index_of(_fo(3, with_stop=True)) == 3
    assert F.stop_index_of(_fo(3, with_stop=False)) == -1


def test_env_action_strips_stop():
    assert env_action([0, 2, 3], stop_index=3) == [0, 2]
    assert env_action([3], stop_index=3) == []          # 見送り
    assert env_action([0, 1], stop_index=-1) == [0, 1]  # STOP無しは素通し


def test_legacy_path_unchanged_single_select():
    # stop_index=-1, min=max=1 → argmax を1つ（従来挙動）
    logits = torch.tensor([0.1, 5.0, 0.2, 0.3])
    valid = torch.ones(4, dtype=torch.bool)
    chosen, _ = sample_action(logits, valid, 1, 1, stop_index=-1, deterministic=True)
    assert chosen == [1]


def test_stop_chosen_when_dominant():
    # STOP(index3) の logit 最大 → 即見送り。env_action で空になる
    logits = torch.tensor([0.0, 0.1, 0.2, 9.0])
    valid = torch.ones(4, dtype=torch.bool)
    chosen, _ = sample_action(logits, valid, 0, 2, stop_index=3, deterministic=True)
    assert chosen == [3]
    assert env_action(chosen, 3) == []


def test_variable_count_then_stop():
    # 実option 0,1 を取り、その後 STOP(4) で打ち切り（max_count=3 未満で終了）
    logits = torch.tensor([5.0, 4.0, -9.0, -9.0, 3.0])
    valid = torch.ones(5, dtype=torch.bool)
    chosen, lp = sample_action(logits, valid, 0, 3, stop_index=4, deterministic=True)
    assert chosen == [0, 1, 4]
    assert env_action(chosen, 4) == [0, 1]
    # sample と同じ選択列で set_logprob_entropy が同一 logprob を復元（PPO整合の要）
    lp2, _ = set_logprob_entropy(logits, valid, chosen)
    assert torch.allclose(lp, lp2, atol=1e-5)


def test_max_count_forces_stop_without_stop_token():
    # max_count=2 に到達 → STOPを踏まず終了（chosen に STOP を含めない）
    logits = torch.tensor([5.0, 4.0, 3.0, -9.0])
    valid = torch.ones(4, dtype=torch.bool)
    chosen, _ = sample_action(logits, valid, 0, 2, stop_index=3, deterministic=True)
    assert chosen == [0, 1]
