"""SoftDistillV3 LoRAアダプタのテスト。

守りたい性質は3つ:
  1. 挿入直後は出力が厳密に不変（複製した忠実度をRL開始時点で1ptも落とさない）
  2. LoRAだけが学習対象（ベース＝ルールベース由来の基礎は凍結される）
  3. merge後の出力が merge前と一致（提出経路を無改造にできる）
"""
from __future__ import annotations

import numpy as np
import torch

from ptcg_rl.soft_distill_v3 import features as V3
from ptcg_rl.soft_distill_v3.lora import (LoRALinear, apply_lora,
                                          load_lora_state_dict, lora_state_dict,
                                          mark_only_lora_trainable, merge_lora)
from ptcg_rl.soft_distill_v3.model import ModelConfig, SoftDistillV3, collate_v3


def _sample(n_ent: int = 4, n_cand: int = 5, n_hist: int = 3) -> dict:
    rng = np.random.default_rng(0)
    return {
        "entity_card_ids": rng.integers(1, 100, n_ent),
        "entity_cont": rng.random((n_ent, V3.base.ENTITY_CONT_DIM)).astype("f4"),
        "entity_pos": rng.random((n_ent, V3.ENTITY_POS_DIM)).astype("f4"),
        "global_feats": rng.random(V3.base.GLOBAL_DIM).astype("f4"),
        "history_type_ids": rng.integers(1, 5, n_hist),
        "history_player_ids": rng.integers(0, 3, n_hist),
        "history_card_ids": rng.integers(1, 100, n_hist),
        "history_target_card_ids": rng.integers(1, 100, n_hist),
        "history_attack_ids": rng.integers(0, 5, n_hist),
        "history_cont": rng.random((n_hist, V3.HISTORY_CONT_DIM)).astype("f4"),
        "candidate_type_ids": rng.integers(0, 5, n_cand),
        "candidate_context_ids": rng.integers(0, 5, n_cand),
        "candidate_select_type_ids": rng.integers(0, 3, n_cand),
        "candidate_source_card_ids": rng.integers(1, 100, n_cand),
        "candidate_target_card_ids": rng.integers(1, 100, n_cand),
        "candidate_context_card_ids": rng.integers(0, 100, n_cand),
        "candidate_effect_card_ids": rng.integers(0, 100, n_cand),
        "candidate_attack_ids": rng.integers(0, 5, n_cand),
        "candidate_cont": rng.random((n_cand, V3.CANDIDATE_CONT_DIM)).astype("f4"),
        "equiv_ids": np.arange(n_cand),
        "min_count": 1,
        "max_count": 1,
        "teacher_scores": rng.random(n_cand).astype("f4"),
        "selected": [0],
        "value": 0.0,
    }


def _net() -> SoftDistillV3:
    torch.manual_seed(0)
    net = SoftDistillV3(ModelConfig(hidden_dim=32, card_emb_dim=8,
                                    history_dim=16, type_emb_dim=4,
                                    n_heads=2, n_entity_layers=1, dropout=0.0))
    return net.eval()


def test_lora_insertion_is_output_preserving():
    net = _net()
    batch = collate_v3([_sample()], "cpu")
    with torch.no_grad():
        before = net(batch)[0].clone()
    replaced = apply_lora(net, r=4, alpha=8)
    assert replaced, "適用先が見つからない"
    net.eval()
    with torch.no_grad():
        after = net(batch)[0]
    # B がゼロ初期化なので厳密一致でなければならない
    assert torch.equal(before, after)


def test_only_lora_is_trainable():
    net = _net()
    apply_lora(net, r=4, alpha=8)
    trainable, total = mark_only_lora_trainable(net)
    assert 0 < trainable < total * 0.2, (trainable, total)
    grads = {n for n, p in net.named_parameters() if p.requires_grad}
    assert grads and all(".lora_" in n for n in grads)


def test_merge_preserves_output():
    net = _net()
    apply_lora(net, r=4, alpha=8)
    # アダプタに値を入れる（Bがゼロのままでは差が出ないため）
    for module in net.modules():
        if isinstance(module, LoRALinear):
            torch.nn.init.normal_(module.lora_b, std=0.05)
    net.eval()
    batch = collate_v3([_sample()], "cpu")
    with torch.no_grad():
        adapted = net(batch)[0].clone()
    n_merged = merge_lora(net)
    assert n_merged > 0
    assert not any(isinstance(m, LoRALinear) for m in net.modules())
    net.eval()
    with torch.no_grad():
        merged = net(batch)[0]
    assert torch.allclose(adapted, merged, atol=1e-5)


def test_adapter_roundtrip_is_small():
    net = _net()
    apply_lora(net, r=4, alpha=8)
    for module in net.modules():
        if isinstance(module, LoRALinear):
            torch.nn.init.normal_(module.lora_b, std=0.05)
    state = lora_state_dict(net)
    assert state and all(".lora_" in k for k in state)
    n_adapter = sum(v.numel() for v in state.values())
    n_full = sum(p.numel() for p in net.parameters())
    assert n_adapter < n_full * 0.2

    fresh = _net()
    apply_lora(fresh, r=4, alpha=8)
    load_lora_state_dict(fresh, state)
    for key, value in lora_state_dict(fresh).items():
        assert torch.equal(value, state[key])
