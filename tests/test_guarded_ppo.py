"""知識ガード付き自己対戦PPO（H8-W5）の整合性テスト（SDK/GPU不要）。

検証項目:
  1. G1判定ロジックの共有（hard_ban_indices がソフト規則を学習経路へ通さない）
  2. マスク適用時の logp 整合性（保存logpが「マスク後分布」で正規化されている）
  3. G1発火時に 悪エネ→非マシマシラ の選択肢がサンプルされ得ないこと
  4. 収集時マスクと update() 再計算マスクの on-policy 整合（approx_KL≈0）
  5. guard_rules 未指定での完全後方互換（マスクなし・禁止候補も選べる）
  6. 安全弁（マスク後の残候補が minCount を割る決定はマスクしない）
  7. fit中 evaluate が学習と同じハード規則の GuardedPolicy に統一されること
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ptcg_rl.soft_distill_v3 import features as V3
from ptcg_rl.soft_distill_v3 import ppo as ppo_mod
from ptcg_rl.soft_distill_v3.guarded_policy import (GuardConfig, GuardedPolicy,
                                                    hard_ban_indices)
from ptcg_rl.soft_distill_v3.model import ModelConfig, SoftDistillV3
from ptcg_rl.soft_distill_v3.ppo import (SoftPPOTrainer, TransitionV3,
                                         action_logprob_entropy)

MUNKIDORI = 112   # マシマシラ
DARK, FIRE = 7, 2  # 基本悪 / 基本炎 エネルギー


# ----------------------------- 盤面フィクスチャ -----------------------------
def _poke(cid, hp=100, maxhp=100, energies=(), **kw):
    return {"id": cid, "serial": cid * 10, "hp": hp, "maxHp": maxhp,
            "appearThisTurn": False, "energies": list(energies),
            "energyCards": [], "tools": [], "preEvolution": [], **kw}


def _player(active=None, bench=(), hand=None, discard=(), prize=6, deck=40):
    return {"active": [active] if active else [], "bench": list(bench),
            "benchMax": 5, "deckCount": deck,
            "discard": [{"id": c, "serial": 0, "playerIndex": 0} for c in discard],
            "prize": [None] * prize, "handCount": len(hand or []),
            "hand": ([{"id": c, "serial": 0, "playerIndex": 0} for c in hand]
                     if hand is not None else None),
            "poisoned": False, "burned": False, "asleep": False,
            "paralyzed": False, "confused": False}


@pytest.fixture
def guard_obs():
    """手札[悪, 炎]・ベンチにマシマシラ。悪→バトル場(非マシマシラ)がG1禁止対象。"""
    cur = {
        "turn": 5, "turnActionCount": 0, "yourIndex": 0, "firstPlayer": 0,
        "supporterPlayed": False, "stadiumPlayed": False,
        "energyAttached": False, "retreated": False, "result": -1,
        "stadium": [], "looking": None,
        "players": [
            _player(active=_poke(999), bench=[_poke(MUNKIDORI)], hand=[DARK, FIRE]),
            _player(active=_poke(305), prize=6),
        ],
    }
    sel = {
        "type": 0, "context": 0, "minCount": 1, "maxCount": 1,
        "remainDamageCounter": 0, "remainEnergyCost": 0,
        "option": [
            {"type": 8, "area": 2, "index": 0, "inPlayArea": 4, "inPlayIndex": 0},  # 悪→バトル場: G1禁止
            {"type": 8, "area": 2, "index": 0, "inPlayArea": 5, "inPlayIndex": 0},  # 悪→マシマシラ: 許可
            {"type": 8, "area": 2, "index": 1, "inPlayArea": 4, "inPlayIndex": 0},  # 炎→バトル場: 許可
            {"type": 14},                                                            # ターン終了
        ],
        "deck": None, "contextCard": None, "effect": None,
    }
    return {"current": cur, "select": sel, "logs": []}


def _trainer(guard_rules=None, seed=0):
    torch.manual_seed(seed)
    net = SoftDistillV3(ModelConfig(hidden_dim=32, card_emb_dim=8,
                                    history_dim=16, type_emb_dim=8))
    cfg = dict(lr=1e-3, gamma=0.99, gae_lambda=0.95, clip_eps=0.2, epochs=1,
               minibatch_size=8, ent_coef=0.01, vf_coef=0.5, max_grad_norm=1.0,
               self_play_ratio=0.5, seed=seed, device="cpu")
    if guard_rules is not None:
        cfg["guard_rules"] = guard_rules
    return SoftPPOTrainer(net, deck=[1] * 60, cfg=cfg)


# ----------------------------- 1. 規則ロジックの共有 -----------------------------
def test_hard_ban_indices_shares_g1_logic(guard_obs):
    """悪→非マシマシラのみ禁止。ソフト規則(g2-4)は何を渡しても禁止を生まない。"""
    cfg = GuardConfig()
    assert hard_ban_indices(guard_obs, cfg, ("g1",)) == [0]
    # "g1,g2" のような指定でもハード分だけが評価される
    assert hard_ban_indices(guard_obs, cfg, ("g1", "g2", "g3", "g4")) == [0]
    # ソフト規則のみなら空（学習経路にソフトブーストは決して混入しない）
    assert hard_ban_indices(guard_obs, cfg, ("g2", "g3", "g4")) == []


def test_unknown_guard_rule_raises():
    with pytest.raises(ValueError):
        _trainer(guard_rules="g9")


def test_soft_only_rules_disable_training_guard():
    """guard_rules='g2'（ソフトのみ）は学習時ガード無効に落ちる（警告のみ）。"""
    tr = _trainer(guard_rules="g2")
    assert tr._guard_rules == frozenset()


# ----------------------------- 2-3. マスク後分布のlogp整合・禁止候補の排除 -----------------------------
def test_act_logp_is_normalized_on_masked_distribution(guard_obs):
    tr = _trainer(guard_rules="g1")
    tracker = V3.HistoryTracker(96)
    transition, chosen = tr._act(guard_obs, tracker, [])
    assert transition.banned == (0,)
    assert 0 not in chosen

    # 同じ特徴で再forwardし、マスク後分布での logp 再計算が保存値と一致すること
    from ptcg_rl.soft_distill_v3.model import collate_v3
    batch = collate_v3([transition.sample], "cpu")
    cand_logits, count_logits, _ = tr.net(batch)
    valid_masked = batch.candidate_mask[0].clone()
    valid_masked[list(transition.banned)] = False
    lp_masked, _ = action_logprob_entropy(
        cand_logits[0], count_logits[0], valid_masked,
        transition.lo, transition.hi, transition.k, transition.chosen)
    assert abs(float(lp_masked) - transition.logp) < 1e-4

    # マスク無しで再計算すると一致しない（＝保存logpがマスク後分布の値である証拠）
    lp_unmasked, _ = action_logprob_entropy(
        cand_logits[0], count_logits[0], batch.candidate_mask[0],
        transition.lo, transition.hi, transition.k, transition.chosen)
    assert abs(float(lp_unmasked) - transition.logp) > 1e-4

    # マスク後分布の正規化: 残候補の確率和=1・禁止候補の確率=0
    probs = torch.softmax(
        cand_logits[0].masked_fill(~valid_masked, ppo_mod._NEG), -1)
    assert abs(float(probs[valid_masked].sum()) - 1.0) < 1e-5
    assert float(probs[0]) < 1e-8


def test_banned_option_never_sampled(guard_obs):
    """G1発火時、悪エネ→非マシマシラ(index0)は何回サンプルしても選ばれない。"""
    tr = _trainer(guard_rules="g1")
    tracker = V3.HistoryTracker(96)
    for _ in range(200):
        transition, chosen = tr._act(guard_obs, tracker, [])
        assert 0 not in chosen
        assert transition.banned == (0,)
    ctr = tr._guard_ctr
    assert ctr["decisions"] == 200 and ctr["fired"] == 200
    assert ctr["banned_options"] == 200 and ctr["safety_skip"] == 0


# ----------------------------- 4. 収集↔更新の on-policy 整合 -----------------------------
def test_update_recomputes_logp_with_same_mask(guard_obs):
    """収集直後の update で approx_KL≈0（更新側も同じマスク後分布で再計算する証拠）。"""
    tr = _trainer(guard_rules="g1")
    tracker = V3.HistoryTracker(96)
    data = []
    for j in range(4):
        transition, _ = tr._act(guard_obs, tracker, [])
        transition.adv = float(j) - 1.5   # 正規化で潰れない相異なる値
        transition.ret = 0.5
        data.append(transition)
    assert all(t.banned == (0,) for t in data)
    stats = tr.update(data)
    assert all(np.isfinite(v) for v in stats.values())
    # 収集と更新でマスクが一致していれば比率は厳密に1（KL=0）。
    # マスク不一致なら禁止候補の確率質量ぶん logp がずれ、KLが有意に浮く。
    assert abs(stats["kl"]) < 1e-5


# ----------------------------- 5. 後方互換 -----------------------------
def test_backward_compat_without_guard_rules(guard_obs):
    """guard_rules未指定: banned空・禁止相当の候補(index0)も普通に選ばれ得る。"""
    tr = _trainer(guard_rules=None)
    assert tr._guard_rules == frozenset()
    tracker = V3.HistoryTracker(96)
    picked0 = 0
    for _ in range(300):
        transition, chosen = tr._act(guard_obs, tracker, [])
        assert transition.banned == ()
        picked0 += int(0 in chosen)
    assert picked0 > 0  # マスクされていない（乱初期化で各候補は有意な確率を持つ）
    # 旧来形式の遷移（bannedフィールド無し生成）でも update が回る
    stats = tr.update([TransitionV3(sample=transition.sample, chosen=[1], k=1,
                                    lo=0, hi=1, logp=-1.0, value=0.0,
                                    adv=0.3, ret=0.5),
                       TransitionV3(sample=transition.sample, chosen=[2], k=1,
                                    lo=0, hi=1, logp=-1.0, value=0.0,
                                    adv=-0.3, ret=0.5)])
    assert all(np.isfinite(v) for v in stats.values())


def test_empty_guard_rules_string_is_disabled():
    tr = _trainer(guard_rules="")
    assert tr._guard_rules == frozenset()


# ----------------------------- 6. 安全弁 -----------------------------
def test_safety_valve_keeps_min_count_feasible():
    """マスク後の残候補が minCount を割るならマスクしない（-inf化は絶対禁止のため）。

    アカマツ型: 効果の付け先選択(context=21)で悪エネ・対象[バトル場(非マシ), マシマシラ]。
    G1は非マシマシラ側を禁止したいが、minCount=2なら両方必要なので見送る。
    """
    cur = {
        "turn": 5, "turnActionCount": 0, "yourIndex": 0, "firstPlayer": 0,
        "supporterPlayed": False, "stadiumPlayed": False,
        "energyAttached": False, "retreated": False, "result": -1,
        "stadium": [], "looking": None,
        "players": [
            _player(active=_poke(999), bench=[_poke(MUNKIDORI)], hand=[]),
            _player(active=_poke(305)),
        ],
    }
    sel = {
        "type": 0, "context": 21, "minCount": 2, "maxCount": 2,
        "remainDamageCounter": 0, "remainEnergyCost": 0,
        "option": [
            {"area": 4, "index": 0},   # バトル場(非マシマシラ) → G1禁止対象
            {"area": 5, "index": 0},   # マシマシラ
        ],
        "deck": None, "contextCard": {"id": DARK}, "effect": None,
    }
    obs = {"current": cur, "select": sel, "logs": []}
    assert hard_ban_indices(obs, GuardConfig(), ("g1",)) == [0]

    tr = _trainer(guard_rules="g1")
    valid = torch.ones(2, dtype=torch.bool)
    assert tr._guard_ban(obs, valid, lo=2) == ()      # 残1 < minCount2 → 見送り
    assert tr._guard_ctr["safety_skip"] == 1
    assert tr._guard_ban(obs, valid, lo=1) == (0,)    # 残1 ≥ minCount1 → 適用


# ----------------------------- 7. evaluate の行動空間統一 -----------------------------
def test_evaluate_uses_guarded_policy_with_same_rules(monkeypatch):
    created = []

    class SpyGuarded(GuardedPolicy):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr(ppo_mod, "GuardedPolicy", SpyGuarded)
    tr = _trainer(guard_rules="g1")
    tr._opponents = {}
    tr.evaluate(0)
    assert len(created) == 1
    assert created[0].rules == frozenset({"g1"})   # 学習収集と同じハード規則のみ

    created.clear()
    tr_off = _trainer(guard_rules=None)
    tr_off._opponents = {}
    tr_off.evaluate(0)
    assert created == []                            # ガード無効なら従来の素の方策
