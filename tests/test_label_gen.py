"""§8.8.13 ロールアウト・ラベル生成器のユニットテスト（実SDK不使用）。"""
from dataclasses import dataclass, field

import pytest

from ptcg_rl.mcts_expert.label_gen import (
    LabelGenConfig,
    _PlanResult,
    board_fingerprint,
)
from ptcg_rl.mcts_expert.turn_rollout import GameRolloutLeaf


# ---------------------------------------------------------------------------
# board_fingerprint
# ---------------------------------------------------------------------------

def _obs(players, turn=8, your_index=1, extra=None):
    cur = {"players": players, "turn": turn, "yourIndex": your_index,
           "stadium": None}
    if extra:
        cur.update(extra)
    return {"current": cur, "select": {"option": [{"type": 14}]}, "logs": []}


def test_fingerprint_ignores_none_keys():
    # asdict由来のNone明示キー vs 実ゲーム由来のキー省略（§8.7.6の教訓）
    a = _obs([{"deckCount": 10, "hp": None}, {"deckCount": 12}])
    b = _obs([{"deckCount": 10}, {"deckCount": 12}])
    assert board_fingerprint(a) == board_fingerprint(b)


def test_fingerprint_detects_board_difference():
    a = _obs([{"deckCount": 10}, {"deckCount": 12}])
    b = _obs([{"deckCount": 9}, {"deckCount": 12}])
    assert board_fingerprint(a) != board_fingerprint(b)


def test_fingerprint_ignores_select_and_logs():
    a = _obs([{"deckCount": 10}])
    b = _obs([{"deckCount": 10}])
    b["select"] = {"option": [{"type": 7}, {"type": 8}]}
    b["logs"] = [{"type": 15}]
    assert board_fingerprint(a) == board_fingerprint(b)


# ---------------------------------------------------------------------------
# _PlanResult: w と 選択/評価split
# ---------------------------------------------------------------------------

def test_w_from_outcomes_counts_draws_as_half():
    r = _PlanResult(plan_id=0, kind="greedy", n_decisions=3, terminal_value=None)
    r.outcomes = [1.0, -1.0, 0.0, 1.0]  # 2勝1敗1分
    assert r.w == pytest.approx((1.0 + 0.0 + 0.5 + 1.0) / 4)


def test_w_terminal_overrides_outcomes():
    r = _PlanResult(plan_id=0, kind="greedy", n_decisions=1, terminal_value=1.0)
    assert r.w == 1.0
    r2 = _PlanResult(plan_id=1, kind="temp", n_decisions=1, terminal_value=-1.0)
    assert r2.w == 0.0


def test_w_split_halves_are_independent():
    r = _PlanResult(plan_id=0, kind="temp", n_decisions=2, terminal_value=None)
    r.outcomes = [1.0, 1.0, -1.0, -1.0]  # 前半全勝・後半全敗
    sel, ev = r.w_split()
    assert sel == 1.0 and ev == 0.0


def test_w_split_terminal_is_same_value():
    r = _PlanResult(plan_id=0, kind="greedy", n_decisions=1, terminal_value=1.0)
    assert r.w_split() == (1.0, 1.0)


# ---------------------------------------------------------------------------
# config指紋（resume整合性）
# ---------------------------------------------------------------------------

def test_config_fingerprint_ignores_device_but_not_params():
    a = LabelGenConfig(device="cpu")
    b = LabelGenConfig(device="cuda:1")
    c = LabelGenConfig(rollouts_per_plan=64)
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()


# ---------------------------------------------------------------------------
# GameRolloutLeaf: wants_history 相手役（ミラー用）
# ---------------------------------------------------------------------------

@dataclass
class _FakeObs:
    current: dict = field(default_factory=dict)
    select: dict | None = None
    logs: list = field(default_factory=list)


@dataclass
class _FakeState:
    searchId: int
    observation: _FakeObs


class _FakeApi:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def search_step(self, sid, indices):
        self.calls.append((sid, list(indices)))
        return self.script.pop(0)


def test_rollout_passes_history_to_wants_history_opponent():
    received = []

    class _MirrorOpp:
        wants_history = True

        def __call__(self, obs, history):
            received.append(history)
            return [1]

    api = _FakeApi([_FakeState(2, _FakeObs(current={"result": 0, "yourIndex": 0}))])
    leaf = GameRolloutLeaf(
        policy_eval=None,
        our_action_fn=lambda obs, hist: [0],
        opponent_loader=lambda name: _MirrorOpp(),
    )
    obs = {"current": {"result": -1, "yourIndex": 1},
           "select": {"option": [{"t": 1}, {"t": 2}], "minCount": 1, "maxCount": 1}}
    hist = ({"type": 15},)
    v = leaf.rollout(api, _FakeState(1, _FakeObs()), obs, hist,
                     root_me=0, archetype="mirror")
    assert v == 1.0
    assert received == [hist]          # 履歴が渡っている
    assert api.calls == [(1, [1])]     # botの手が使われた
    assert leaf.opp_fallbacks == 0
