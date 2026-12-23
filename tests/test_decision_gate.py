"""決定クラス・ゲート（Δをボスの指令関連の決定だけに流す）の不変条件テスト。

このゲートが守るべき性質は2つで、どちらも壊れると気づきにくい。

  1. **述語は選択肢集合だけから決まる**（選んだ結果や履歴を使わない）。
     学習・推論・提出パッケージの3経路で同じ値になることの前提。
  2. **ゲート外はΔが完全にゼロ**で、方策が教師と厳密一致する。ゲートが
     score だけ・count_head だけに掛かると、教師由来の枚数と学習済みスコアが
     混ざった別方策になる（見た目は動くので実測でしか捕まらない）。

ボス呼び出し対象の SelectContext が SWITCH(3) であることは**実測で同定した**
（教師48試合・34/34）。コード読みでは TO_ACTIVE(4) と誤りうるので、値そのものを
ここで固定する。
"""
from __future__ import annotations

import pytest
import torch

from ptcg_rl.soft_distill_v3.decision_gate import (BOSS_ORDERS,
                                                   boss_orders_gate,
                                                   boss_orders_gate_kind,
                                                   get_gate)
from ptcg_rl.soft_distill_v3.model import (ModelConfig, SoftDistillV3,
                                           collate_v3)

from test_soft_distill_v3 import _sample

OTHER_SUPPORTER = 1231      # ヒカリ（ボスではないサポート）


def _obs(context: int, options: list[dict], hand: list[dict],
         effect_id: int = 0, me: int = 0) -> dict:
    players = [{"hand": []}, {"hand": []}]
    players[me] = {"hand": hand}
    sel = {"context": context, "option": options,
           "minCount": 1, "maxCount": 1}
    if effect_id:
        sel["effect"] = {"id": effect_id}
    return {"current": {"yourIndex": me, "players": players}, "select": sel}


# --------------------------------------------------------------- 述語そのもの

def test_main_gate_fires_only_when_boss_play_is_actually_offered():
    hand = [{"id": OTHER_SUPPORTER}, {"id": BOSS_ORDERS}]
    play_boss = {"type": 7, "index": 1}
    play_other = {"type": 7, "index": 0}
    assert boss_orders_gate(_obs(0, [play_other, play_boss], hand)) is True
    # 手札にボスがあっても**選択肢に並んでいなければ**ゲート外
    # （サポート権を既に使った番などが自動的に外れる、という設計の核心）
    assert boss_orders_gate(_obs(0, [play_other], hand)) is False
    # PLAY 以外の option type で同じ手札indexを指していても発火しない
    assert boss_orders_gate(_obs(0, [{"type": 8, "index": 1}], hand)) is False


def test_target_selection_gate_is_switch_context_with_boss_effect():
    """呼び出し対象選択は SWITCH(3) + effect=1182 + 相手側の選択肢（実測で同定）。"""
    opp_opts = [{"type": 3, "index": 0, "playerIndex": 1},
                {"type": 3, "index": 1, "playerIndex": 1}]
    assert boss_orders_gate(
        _obs(3, opp_opts, [], effect_id=BOSS_ORDERS, me=0)) is True
    # 別カードの効果による入れ替えは対象外
    assert boss_orders_gate(
        _obs(3, opp_opts, [], effect_id=OTHER_SUPPORTER, me=0)) is False
    # effect が無い素の入れ替え（きぜつ後など）も対象外
    assert boss_orders_gate(_obs(3, opp_opts, [], me=0)) is False
    # TO_ACTIVE(4) では**ない**。ここを4にすると1手も発火しなくなる
    assert boss_orders_gate(
        _obs(4, opp_opts, [], effect_id=BOSS_ORDERS, me=0)) is False
    # 自分側を指す選択肢しか無いなら、こちらが選ばされている側なので対象外
    own_opts = [{"type": 3, "index": 0, "playerIndex": 0}]
    assert boss_orders_gate(
        _obs(3, own_opts, [], effect_id=BOSS_ORDERS, me=0)) is False


def test_gate_kind_splits_play_and_target():
    hand = [{"id": BOSS_ORDERS}]
    assert boss_orders_gate_kind(_obs(0, [{"type": 7, "index": 0}], hand)) == "play"
    assert boss_orders_gate_kind(
        _obs(3, [{"type": 3, "index": 0, "playerIndex": 1}], [],
             effect_id=BOSS_ORDERS)) == "target"
    assert boss_orders_gate_kind(_obs(0, [{"type": 7, "index": 0}], [])) == ""


def test_gate_ignores_selection_result_and_history():
    """観測に選択結果や履歴を足しても述語の値は変わらない（ステートレス性）。"""
    hand = [{"id": BOSS_ORDERS}]
    obs = _obs(0, [{"type": 7, "index": 0}], hand)
    before = boss_orders_gate(obs)
    obs["logs"] = [{"type": 1}, {"type": 2}]
    obs["selected"] = [0]
    assert boss_orders_gate(obs) == before


def test_unknown_gate_name_raises():
    with pytest.raises(ValueError):
        get_gate("no_such_gate")


# --------------------------------------------------------------- モデル側の適用

def _gated_net(gate: str = "boss_orders"):
    cfg = ModelConfig(
        hidden_dim=32, card_emb_dim=8, history_dim=16, type_emb_dim=4,
        n_heads=2, n_entity_layers=1, residual_teacher=True,
        residual_alpha_init=1.0 / 0.7, residual_gate=gate,
    )
    net = SoftDistillV3(cfg).eval()
    # Δ最終層はゼロ初期化されているので、ゲートの効果が見えるよう非ゼロにする
    # （＝「学習が進んだ後」の状態を模す）。
    with torch.no_grad():
        for head in (net.score, net.count_head):
            last = [m for m in head if isinstance(m, torch.nn.Linear)][-1]
            last.weight.normal_(0.0, 0.5)
            last.bias.normal_(0.0, 0.5)
    return net


def test_gate_off_row_equals_pure_teacher_bias():
    """ゲート0の行の logits/count は Δ=0 の重みで出したものと厳密一致する。

    score と count_head を**両方まとめて**ゲートしていることの検査でもある
    （片方だけ残っていれば、そちらの assert が落ちる）。
    """
    samples = [_sample(i) for i in range(4)]
    for s in samples:
        s["residual_gate"] = 0.0
    gated = _gated_net()

    # Δ最終層をゼロに戻した同一重み（＝残差ゼロの土台）
    import copy
    zeroed = copy.deepcopy(gated)
    with torch.no_grad():
        for head in (zeroed.score, zeroed.count_head):
            last = [m for m in head if isinstance(m, torch.nn.Linear)][-1]
            last.weight.zero_(); last.bias.zero_()

    batch = collate_v3(samples)
    with torch.no_grad():
        a_log, a_cnt, _ = gated(batch)
        b_log, b_cnt, _ = zeroed(batch)
    assert torch.equal(a_log, b_log), "ゲート外なのにスコアにΔが漏れている"
    assert torch.equal(a_cnt, b_cnt), "ゲート外なのに枚数にΔが漏れている"


def test_gate_on_row_actually_moves():
    """ゲート内の行では Δ が効いている（ゲートが全部殺していないことの対偶）。"""
    samples = [_sample(i) for i in range(4)]
    for s in samples:
        s["residual_gate"] = 1.0
    gated = _gated_net()
    import copy
    zeroed = copy.deepcopy(gated)
    with torch.no_grad():
        for head in (zeroed.score, zeroed.count_head):
            last = [m for m in head if isinstance(m, torch.nn.Linear)][-1]
            last.weight.zero_(); last.bias.zero_()
    batch = collate_v3(samples)
    with torch.no_grad():
        a_log, _, _ = gated(batch)
        b_log, _, _ = zeroed(batch)
    assert not torch.equal(a_log, b_log)


def test_missing_gate_value_is_an_error_not_a_silent_open_gate():
    """ゲート付き重みにゲート値なしのバッチを渡したら必ず落ちること。

    黙って「全開」で走ると、学習と推論でΔの入り方が変わる（一番危険な壊れ方）。
    """
    samples = [_sample(i) for i in range(2)]      # residual_gate キーなし
    net = _gated_net()
    with pytest.raises(ValueError, match="ゲート値"):
        net(collate_v3(samples))


def test_partial_gate_values_are_an_error():
    """一部のサンプルにしかゲート値が無いバッチも「全開」扱いにしない。"""
    samples = [_sample(i) for i in range(2)]
    samples[0]["residual_gate"] = 1.0
    net = _gated_net()
    with pytest.raises(ValueError, match="ゲート値"):
        net(collate_v3(samples))


def test_gate_requires_residual_teacher_weights():
    with pytest.raises(ValueError):
        SoftDistillV3(ModelConfig(
            hidden_dim=32, card_emb_dim=8, history_dim=16, type_emb_dim=4,
            n_heads=2, n_entity_layers=1,
            residual_teacher=False, residual_gate="boss_orders"))


def test_gate_without_teacher_input_is_an_error():
    """教師入力なしでゲート付き重みを動かすと落ちること（Δしか残らないため）。"""
    samples = [_sample(i) for i in range(2)]
    for s in samples:
        s["residual_gate"] = 1.0
        del s["teacher_scores"]
    net = _gated_net()
    with pytest.raises(ValueError, match="教師入力"):
        net(collate_v3(samples))
