"""Soft Rule-Score Distillation v3の独立スモークテスト。"""
from __future__ import annotations

import copy
import random

import numpy as np
import pytest
import torch

from ptcg_rl import features as base
from ptcg_rl.soft_distill_v3 import features as V3
from ptcg_rl.soft_distill_v3.model import (
    ModelConfig,
    SoftDistillV3,
    collate_v3,
    load_checkpoint,
)
from ptcg_rl.soft_distill_v3.train import (
    TrainConfig,
    _teacher_distribution,
    batch_loss,
    train,
)


def _teacher_distribution_ref(scores, valid, temperature, clip):
    """旧・per-sampleループ実装（ベクトル化版の等価性検証用の基準）。"""
    target = torch.zeros_like(scores)
    for i in range(scores.shape[0]):
        values = scores[i, valid[i]]
        if values.numel() == 0:
            continue
        usable = values[values > -1e6]
        if usable.numel() <= 1:
            scale = values.new_tensor(1.0)
        else:
            q25 = torch.quantile(usable, 0.25)
            q75 = torch.quantile(usable, 0.75)
            scale = q75 - q25
            if float(scale.abs()) < 1.0:
                scale = usable.max() - usable.min()
            scale = scale.abs().clamp(min=1.0)
        normalized = (values - values.max()) / scale
        normalized = normalized.clamp(min=-clip, max=0.0)
        normalized = normalized / max(temperature, 1e-4)
        target[i, valid[i]] = torch.softmax(normalized, dim=0)
    return target


def test_soft_ppo_action_logprob_consistency():
    """sample_action の log_prob と action_logprob_entropy の再計算が一致すること。"""
    from ptcg_rl.soft_distill_v3.ppo import (action_logprob_entropy,
                                             sample_action)
    torch.manual_seed(0)
    C, K1 = 7, V3.MAX_SELECT_COUNT + 1
    cand = torch.randn(C)
    count = torch.randn(K1)
    valid = torch.ones(C, dtype=torch.bool)
    lo, hi = 0, 3
    # deterministic なら sample と recompute の log_prob が一致
    k, chosen, lp = sample_action(cand, count, valid, lo, hi, deterministic=True)
    lp2, ent = action_logprob_entropy(cand, count, valid, lo, hi, k, chosen)
    assert torch.allclose(lp, lp2, atol=1e-5)
    assert torch.isfinite(ent) and float(ent) >= 0.0
    assert len(chosen) <= k and len(set(chosen)) == len(chosen)
    # k=0（見送り）も整合
    lp0, _ = action_logprob_entropy(cand, count, valid, 0, 0, 0, [])
    assert torch.isfinite(lp0)


def test_soft_ppo_update_runs():
    """合成遷移1バッチで PPO update が有限損失で1ステップ回ること（SDK不要）。"""
    from ptcg_rl.soft_distill_v3.ppo import SoftPPOTrainer, TransitionV3
    rng = np.random.default_rng(0)
    net = SoftDistillV3(ModelConfig(hidden_dim=32, card_emb_dim=8,
                                    history_dim=16, type_emb_dim=8))
    cfg = dict(lr=1e-3, gamma=0.99, gae_lambda=0.95, clip_eps=0.2, epochs=1,
               minibatch_size=4, ent_coef=0.01, vf_coef=0.5, max_grad_norm=1.0,
               self_play_ratio=0.5, seed=0, device="cpu")
    tr = SoftPPOTrainer(net, deck=[1] * 60, cfg=cfg)
    data = []
    for i in range(8):
        s = _sample(i)                      # 既存の合成サンプルヘルパ
        n = len(s["candidate_type_ids"])
        data.append(TransitionV3(sample=s, chosen=[0], k=1,
                                 lo=0, hi=min(1, n), logp=-1.0, value=0.0,
                                 reward=float(rng.choice([-1.0, 1.0])),
                                 adv=float(rng.standard_normal()), ret=0.5))
    stats = tr.update(data)
    assert all(np.isfinite(v) for v in stats.values())


def _tiny_ppo_trainer(self_play_ratio: float):
    from ptcg_rl.soft_distill_v3.ppo import SoftPPOTrainer
    net = SoftDistillV3(ModelConfig(hidden_dim=32, card_emb_dim=8,
                                    history_dim=16, type_emb_dim=8))
    cfg = dict(lr=1e-3, gamma=0.99, gae_lambda=0.95, clip_eps=0.2, epochs=1,
               minibatch_size=4, ent_coef=0.01, vf_coef=0.5, max_grad_norm=1.0,
               self_play_ratio=self_play_ratio, seed=0, device="cpu")
    return SoftPPOTrainer(net, deck=[1] * 60, cfg=cfg)


def test_soft_ppo_fit_opponent_injection(tmp_path):
    """fit(opponents=...) が load_all_opponents を経由せず注入相手を採用すること
    （H8-A: 凍結checkpointのみを相手にする経路。total_steps=0でSDK不要）。"""
    tr = _tiny_ppo_trainer(self_play_ratio=0.0)
    frozen = {"frozen": ([1] * 60, lambda obs: [])}
    tr.fit(total_steps=0, games_per_iter=1, save_dir=str(tmp_path),
           opponents=frozen)
    assert tr._opponents is frozen


def test_soft_ppo_collect_ratio_zero_routes_all_to_opponent(monkeypatch):
    """self_play_ratio=0.0 なら collect が全試合を相手戦へ回すこと（SDK不要）。"""
    tr = _tiny_ppo_trainer(self_play_ratio=0.0)
    tr._opponents = {"frozen": ([1] * 60, lambda obs: [])}
    calls = {"opp": 0, "self": 0}

    def fake_vs_opp(policy, deck):
        calls["opp"] += 1
        # 4つ目はゲート/ペアbaselineの試合統計（ゲート無効なら発火0）
        return [], True, 10, {"decisions": 0, "gate_decisions": 0}

    def fake_self():
        calls["self"] += 1
        return [], [], 0, 10

    monkeypatch.setattr(tr, "_play_vs_opp", fake_vs_opp)
    monkeypatch.setattr(tr, "_play_self", fake_self)
    data, stats = tr.collect(8)
    assert calls == {"opp": 8, "self": 0}
    assert stats["opp_games"] == 8 and stats["vs_opp_winrate"] == 1.0


def test_teacher_distribution_matches_reference():
    """ベクトル化版が旧ループ版と数値一致すること（多様な形状・尺度で）。"""
    rng = np.random.default_rng(0)
    for _ in range(30):
        b = int(rng.integers(1, 6))
        c = int(rng.integers(1, 12))
        scale = float(rng.choice([1.0, 10.0, 1e4, 1e5]))
        scores = torch.from_numpy(
            (rng.standard_normal((b, c)) * scale).astype(np.float32)
        )
        valid = torch.from_numpy(rng.random((b, c)) > 0.3)
        for i in range(b):  # 各行1個以上は有効にする
            if not bool(valid[i].any()):
                valid[i, int(rng.integers(0, c))] = True
        # 一部を padding sentinel(_NEG) に
        scores = scores.masked_fill(~valid, -1e9)
        got = _teacher_distribution(scores, valid, 0.7, 10.0)
        ref = _teacher_distribution_ref(scores, valid, 0.7, 10.0)
        assert torch.allclose(got, ref, atol=1e-5), (got - ref).abs().max()
        # 各行の確率和は1（有効候補ありの行）
        assert torch.allclose(got.sum(1), torch.ones(b), atol=1e-5)


def _sample(seed: int, n_entities: int = 5, n_candidates: int = 4) -> dict:
    rng = np.random.default_rng(seed)
    history = 3
    selected = [1]
    equiv = np.arange(n_candidates, dtype=np.int64)
    if n_candidates > 2:
        equiv[2] = equiv[1]  # index違いの意味的同値候補
    return {
        "entity_card_ids": rng.integers(
            0, base.NUM_CARD_IDS, n_entities, dtype=np.int64
        ),
        "entity_cont": rng.normal(
            size=(n_entities, base.ENTITY_CONT_DIM)
        ).astype(np.float32),
        "entity_pos": rng.normal(
            size=(n_entities, V3.ENTITY_POS_DIM)
        ).astype(np.float32),
        "global_feats": rng.normal(size=V3.GLOBAL_DIM_V3).astype(np.float32),
        "candidate_type_ids": rng.integers(
            0, 17, n_candidates, dtype=np.int64
        ),
        "candidate_source_card_ids": rng.integers(
            0, base.NUM_CARD_IDS, n_candidates, dtype=np.int64
        ),
        "candidate_target_card_ids": rng.integers(
            0, base.NUM_CARD_IDS, n_candidates, dtype=np.int64
        ),
        "candidate_context_ids": rng.integers(
            0, V3.NUM_CONTEXTS, n_candidates, dtype=np.int64
        ),
        "candidate_select_type_ids": rng.integers(
            0, V3.NUM_SELECT_TYPES, n_candidates, dtype=np.int64
        ),
        "candidate_context_card_ids": rng.integers(
            0, base.NUM_CARD_IDS, n_candidates, dtype=np.int64
        ),
        "candidate_effect_card_ids": rng.integers(
            0, base.NUM_CARD_IDS, n_candidates, dtype=np.int64
        ),
        "candidate_attack_ids": rng.integers(
            0, V3.NUM_ATTACK_IDS, n_candidates, dtype=np.int64
        ),
        "candidate_cont": rng.normal(
            size=(n_candidates, V3.CANDIDATE_CONT_DIM)
        ).astype(np.float32),
        "equiv_ids": equiv,
        "history_type_ids": rng.integers(
            1, 24, history, dtype=np.int64
        ),
        "history_player_ids": rng.integers(
            0, 3, history, dtype=np.int64
        ),
        "history_card_ids": rng.integers(
            0, base.NUM_CARD_IDS, history, dtype=np.int64
        ),
        "history_target_card_ids": rng.integers(
            0, base.NUM_CARD_IDS, history, dtype=np.int64
        ),
        "history_attack_ids": rng.integers(
            0, V3.NUM_ATTACK_IDS, history, dtype=np.int64
        ),
        "history_cont": rng.normal(
            size=(history, V3.HISTORY_CONT_DIM)
        ).astype(np.float32),
        "min_count": 0,
        "max_count": 2,
        "teacher_scores": np.asarray(
            [10000.0, 50000.0, 50000.0, -1e7][:n_candidates],
            dtype=np.float32,
        ),
        "selected": selected,
        "value": 1.0,
        "game_id": seed // 2,
    }


def test_soft_distill_forward_loss_and_checkpoint(tmp_path):
    samples = [_sample(i) for i in range(4)]
    cfg = ModelConfig(
        hidden_dim=32,
        card_emb_dim=8,
        history_dim=16,
        type_emb_dim=8,
        n_heads=4,
        n_entity_layers=1,
        dropout=0.0,
    )
    net = SoftDistillV3(cfg)
    batch = collate_v3(samples)
    logits, counts, values = net(batch)
    assert logits.shape == (4, 4)
    assert counts.shape == (4, V3.MAX_SELECT_COUNT + 1)
    assert values.shape == (4,)
    loss, stats = batch_loss(net, batch, TrainConfig(batch_size=4))
    assert torch.isfinite(loss)
    assert all(np.isfinite(value) for value in stats.values())
    loss.backward()

    checkpoint = tmp_path / "soft_v3.pt"
    torch.save(net.checkpoint(), checkpoint)
    restored, payload = load_checkpoint(str(checkpoint))
    assert payload["schema"] == V3.SCHEMA_VERSION
    restored.load_state_dict(net.state_dict())


def test_value_output_prob_is_bounded():
    samples = [_sample(i) for i in range(4)]
    cfg = ModelConfig(
        hidden_dim=32,
        card_emb_dim=8,
        history_dim=16,
        type_emb_dim=8,
        n_heads=4,
        n_entity_layers=1,
        dropout=0.0,
        value_output="prob",
    )
    net = SoftDistillV3(cfg)
    _, _, values, raw_values = net(collate_v3(samples), return_value_raw=True)
    assert torch.all(values >= -1.0)
    assert torch.all(values <= 1.0)
    assert values.shape == raw_values.shape


def test_old_checkpoint_without_value_output_loads(tmp_path):
    cfg = ModelConfig(
        hidden_dim=32,
        card_emb_dim=8,
        history_dim=16,
        type_emb_dim=8,
        n_heads=4,
        n_entity_layers=1,
        dropout=0.0,
    )
    net = SoftDistillV3(cfg)
    payload = net.checkpoint()
    payload["model_config"].pop("value_output", None)
    checkpoint = tmp_path / "old_soft_v3.pt"
    torch.save(payload, checkpoint)
    restored, loaded = load_checkpoint(str(checkpoint))
    assert loaded["model_config"].get("value_output") is None
    assert restored.config.value_output == "raw"


def test_train_with_loaded_checkpoint_switches_to_train_mode(tmp_path):
    cfg = ModelConfig(
        hidden_dim=32,
        card_emb_dim=8,
        history_dim=16,
        type_emb_dim=8,
        n_heads=4,
        n_entity_layers=1,
        dropout=0.0,
        value_output="prob",
    )
    net = SoftDistillV3(cfg)
    checkpoint = tmp_path / "phi.pt"
    torch.save(net.checkpoint(), checkpoint)
    init_net, _ = load_checkpoint(str(checkpoint))
    assert not init_net.training

    samples = [_sample(i) for i in range(8)]
    out = tmp_path / "fine_tuned.pt"
    trained = train(
        samples=samples,
        model_cfg=cfg,
        train_cfg=TrainConfig(
            mode="hard",
            epochs=1,
            batch_size=4,
            pol_weight=0.0,
            count_weight=0.0,
            value_weight=1.0,
            value_loss_type="bce",
            val_split=0.25,
        ),
        save_path=str(out),
        device="cpu",
        init_net=init_net,
    )
    assert trained.training
    assert out.exists()


def test_teacher_distribution_handles_rulebase_sentinel():
    scores = torch.tensor([
        [100000.0, 90000.0, -10000000.0],
        [1.0, 0.0, -1.0],
    ])
    valid = torch.ones_like(scores, dtype=torch.bool)
    target = _teacher_distribution(scores, valid, temperature=0.7, clip=10.0)
    assert torch.allclose(target.sum(-1), torch.ones(2))
    assert target[0, 0] > target[0, 1] > target[0, 2]
    assert target[1, 0] > target[1, 1] > target[1, 2]


def _sdk_ready() -> bool:
    try:
        from ptcg_rl.envs import sdk_adapter
        sdk_adapter.load_sdk()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _sdk_ready(), reason="cg SDK unavailable")
def test_candidate_encoder_separates_attach_source_and_target():
    from ptcg_rl.envs import PTCGGame, load_deck

    deck = load_deck("decks/Alakazam/deck.csv")
    rng = random.Random(3)
    found = None
    for _ in range(20):
        game = PTCGGame(deck)
        obs = game.reset()
        for _ in range(2000):
            if game.is_terminal():
                break
            sel = obs["select"]
            attach = [
                (i, opt) for i, opt in enumerate(sel["option"])
                if int(opt["type"]) == 8
            ]
            if attach:
                found = copy.deepcopy(obs)
                break
            n = len(sel["option"])
            count = min(rng.randint(sel["minCount"], sel["maxCount"]), n)
            obs = game.step(rng.sample(range(n), count) if count else [])
        game.finish()
        if found is not None:
            break
    assert found is not None
    encoded = V3.encode_observation_v3(found)
    current = found["current"]
    me = int(current["yourIndex"])
    for index, option in enumerate(found["select"]["option"]):
        if int(option["type"]) != 8:
            continue
        source = current["players"][me]["hand"][int(option["index"])]
        target = current["players"][me][
            "active" if int(option["inPlayArea"]) == 4 else "bench"
        ][int(option["inPlayIndex"])]
        assert encoded["candidate_source_card_ids"][index] == source["id"]
        assert encoded["candidate_target_card_ids"][index] == target["id"]
