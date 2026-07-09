"""相手ターンの脅威度優先度(heuristics.opponent_action_score)のテスト。

REQUIREMENTS §8.7.8。KO判定を誤ると「危険な攻撃を見落とす」という直したかった
問題がそのまま残る、または逆に安全な攻撃を過大評価するため、致命的/効く/効かない
の3段階の境界値を正確に検証する。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from ptcg_rl.mcts_expert import heuristics as h
from ptcg_rl.mcts_expert.actions import _static_score, generate_actions


def _obs(mover: int, target_hp: int, target_active: bool = True) -> dict:
    """mover(相手)の手番で、1-mover(自分)のバトル場HPがtarget_hpの局面。"""
    target_player = {
        "active": [{"hp": target_hp, "maxHp": 300}] if target_active else [None],
        "bench": [], "prize": [None] * 6, "deckCount": 40, "hand": [], "handCount": 0,
    }
    mover_player = {
        "active": [{"hp": 100, "maxHp": 100}], "bench": [],
        "prize": [None] * 6, "deckCount": 40, "hand": [], "handCount": 0,
    }
    players = [None, None]
    players[mover] = mover_player
    players[target_player_index(mover)] = target_player
    return {"current": {"yourIndex": mover, "players": players}}


def target_player_index(mover: int) -> int:
    return 1 - mover


@pytest.fixture
def fake_attack_table(monkeypatch):
    # heuristics._resolve_attack_threat は関数内で `from ..envs import sdk_adapter`
    # とローカルimportしているため、実モジュール(ptcg_rl.envs.sdk_adapter)側の
    # attack_table属性を差し替える（sys.modulesキャッシュ経由で反映される）。
    from ptcg_rl.envs import sdk_adapter as sdk_adapter_module

    table = {}

    def _set(attack_id: int, damage: int) -> None:
        table[attack_id] = SimpleNamespace(attackId=attack_id, damage=damage)

    monkeypatch.setattr(sdk_adapter_module, "attack_table", lambda: table)
    yield _set


# ------------------------------------------------------------------
# _resolve_attack_threat の境界値
# ------------------------------------------------------------------

def test_resolve_attack_threat_lethal_exact_boundary(fake_attack_table):
    fake_attack_table(1, damage=100)
    obs = _obs(mover=0, target_hp=100)  # damage == hp ちょうど
    option = {"type": 13, "attackId": 1}
    damage, target_hp = h._resolve_attack_threat(option, obs)
    assert damage == 100 and target_hp == 100


def test_resolve_attack_threat_missing_attack_id_returns_none(fake_attack_table):
    obs = _obs(mover=0, target_hp=100)
    assert h._resolve_attack_threat({"type": 13, "attackId": None}, obs) is None
    assert h._resolve_attack_threat({"type": 13, "attackId": 0}, obs) is None


def test_resolve_attack_threat_unknown_attack_id_returns_none(fake_attack_table):
    fake_attack_table(1, damage=50)
    obs = _obs(mover=0, target_hp=100)
    assert h._resolve_attack_threat({"type": 13, "attackId": 999}, obs) is None


def test_resolve_attack_threat_no_active_target_returns_none(fake_attack_table):
    fake_attack_table(1, damage=50)
    obs = _obs(mover=0, target_hp=100, target_active=False)
    assert h._resolve_attack_threat({"type": 13, "attackId": 1}, obs) is None


def test_resolve_attack_threat_uses_opponent_of_mover(fake_attack_table):
    """mover=1のときtarget=player0（mover自身ではない）を見ていること。"""
    fake_attack_table(1, damage=77)
    obs = _obs(mover=1, target_hp=42)
    damage, target_hp = h._resolve_attack_threat({"type": 13, "attackId": 1}, obs)
    assert (damage, target_hp) == (77, 42)


# ------------------------------------------------------------------
# opponent_action_score の3段階判定
# ------------------------------------------------------------------

def test_lethal_when_damage_equals_hp_exactly(fake_attack_table):
    fake_attack_table(1, damage=100)
    obs = _obs(mover=0, target_hp=100)
    score = h.opponent_action_score({"type": 13, "attackId": 1}, obs)
    assert score == h._LETHAL_SCORE


def test_lethal_when_damage_exceeds_hp(fake_attack_table):
    fake_attack_table(1, damage=150)
    obs = _obs(mover=0, target_hp=100)
    score = h.opponent_action_score({"type": 13, "attackId": 1}, obs)
    assert score == h._LETHAL_SCORE


def test_not_lethal_one_short_of_hp(fake_attack_table):
    fake_attack_table(1, damage=99)
    obs = _obs(mover=0, target_hp=100)
    score = h.opponent_action_score({"type": 13, "attackId": 1}, obs)
    assert score == h._DAMAGING_SCORE
    assert score < h._LETHAL_SCORE


def test_ineffective_when_zero_damage(fake_attack_table):
    fake_attack_table(1, damage=0)
    obs = _obs(mover=0, target_hp=100)
    score = h.opponent_action_score({"type": 13, "attackId": 1}, obs)
    assert score == h._INEFFECTIVE_SCORE
    assert score < h._DAMAGING_SCORE


def test_score_ordering_lethal_gt_damaging_gt_ineffective():
    assert h._LETHAL_SCORE > h._DAMAGING_SCORE > h._INEFFECTIVE_SCORE


def test_unresolvable_attack_falls_back_to_static_score(fake_attack_table):
    obs = _obs(mover=0, target_hp=100)
    option = {"type": 13, "attackId": None}
    assert h.opponent_action_score(option, obs) == _static_score(option)


def test_non_attack_types_unchanged_from_static_score(fake_attack_table):
    fake_attack_table(1, damage=999)  # 影響しないはず
    obs = _obs(mover=0, target_hp=100)
    for option_type in (9, 10, 7, 8, 12, 14, -1):
        option = {"type": option_type}
        assert h.opponent_action_score(option, obs) == _static_score(option)


def test_weakness_not_modeled_uses_raw_damage_only(fake_attack_table):
    """弱点による倍率は計算しない（意図した仕様）。素のdamageのみで判定される。"""
    fake_attack_table(1, damage=50)  # 弱点適用なら本来100超えるはずでも素の値のみ見る
    obs = _obs(mover=0, target_hp=100)
    score = h.opponent_action_score({"type": 13, "attackId": 1}, obs)
    assert score == h._DAMAGING_SCORE  # 致命的ではないと判定される


# ------------------------------------------------------------------
# generate_actions への配線（static_score_fn差し替え）
# ------------------------------------------------------------------

def test_generate_actions_uses_custom_static_score_fn(fake_attack_table):
    fake_attack_table(1, damage=100)  # 致命的
    fake_attack_table(2, damage=1)    # 効く程度
    obs = {
        "current": {"yourIndex": 0, "players": _obs(0, 100)["current"]["players"]},
        "select": {
            "option": [
                {"type": 13, "attackId": 2},  # 非致命的attack
                {"type": 13, "attackId": 1},  # 致命的attack
                {"type": 14},                  # END
            ],
            "minCount": 1, "maxCount": 1,
        },
    }
    actions = generate_actions(
        obs, None, max_actions=8, neural_prior=False,
        static_score_fn=h.opponent_action_score,
    )
    # 致命的attack(index1)が最高priorになっているはず
    best = max(actions, key=lambda a: a.prior)
    assert best.indices == (1,)


def test_generate_actions_default_unaffected_by_new_param():
    """static_score_fn省略時は既存の_static_score基準のまま(search.py非破壊)。"""
    obs = {
        "current": {"yourIndex": 0, "players": [{}, {}]},
        "select": {
            "option": [{"type": 14}, {"type": 13, "attackId": 0}],
            "minCount": 1, "maxCount": 1,
        },
    }
    actions = generate_actions(obs, None, max_actions=8, neural_prior=False)
    best = max(actions, key=lambda a: a.prior)
    assert best.indices == (1,)  # ATTACK(旧固定5.0)がENDより高優先のまま
