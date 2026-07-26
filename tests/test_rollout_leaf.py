"""§8.8.12 案3: オラクル・ロールアウト葉（GameRolloutLeaf）のユニットテスト。

実SDKは使わず、search_step をスクリプト化した FakeApi で
終端検出・方策の使い分け・フォールバック・打ち切り・root視点の符号を検証する。
"""
from dataclasses import dataclass, field

import pytest

from ptcg_rl.mcts_expert.search import Node
from ptcg_rl.mcts_expert.turn_puct import TurnPUCTSearcher
from ptcg_rl.mcts_expert.turn_rollout import GameRolloutLeaf


@dataclass
class _FakeObs:
    current: dict = field(default_factory=dict)
    select: dict | None = None
    logs: list = field(default_factory=list)


@dataclass
class _FakeState:
    searchId: int
    observation: _FakeObs


def _state(sid, result=-1, mover=0, select=None):
    return _FakeState(
        searchId=sid,
        observation=_FakeObs(current={"result": result, "yourIndex": mover},
                             select=select),
    )


class _FakeApi:
    """search_step がスクリプト（状態 or 例外）を順に返す。"""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[tuple[int, list[int]]] = []

    def search_step(self, sid, indices):
        self.calls.append((sid, list(indices)))
        if not self.script:
            raise RuntimeError("script exhausted")
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _leaf(our=None, opp="unused", max_decisions=50):
    def loader(archetype):
        return opp if opp != "unused" else None

    return GameRolloutLeaf(
        policy_eval=None,
        our_action_fn=our or (lambda obs, hist: [0]),
        opponent_loader=loader,
        max_decisions=max_decisions,
    )


def _sel(n=3, mn=0, mx=1):
    return {"option": [{"type": 7} for _ in range(n)],
            "minCount": mn, "maxCount": mx}


def test_terminal_values_are_root_perspective():
    api = _FakeApi([])
    leaf = _leaf(opp=None)
    for result, expected in ((0, 1.0), (1, -1.0), (2, 0.0)):
        obs = {"current": {"result": result, "yourIndex": 0}, "select": None}
        v = leaf.rollout(api, _state(1), obs, (), root_me=0, archetype="ionos")
        assert v == expected
    assert api.calls == []  # 終端では一切ステップしない


def test_our_side_uses_our_action_fn():
    api = _FakeApi([_state(2, result=0)])  # 1手で自分(root=0)の勝ち
    leaf = _leaf(our=lambda obs, hist: [3], opp=None)
    obs = {"current": {"result": -1, "yourIndex": 0}, "select": _sel()}
    v = leaf.rollout(api, _state(1), obs, (), root_me=0, archetype="ionos")
    assert v == 1.0
    assert api.calls == [(1, [3])]


def test_opponent_side_uses_bot_and_resets_it():
    resets = []

    def bot(obs):
        return [2]

    bot.reset = lambda: resets.append(1)
    api = _FakeApi([_state(2, result=1)])  # 相手(index1)の勝ち → root視点-1
    leaf = _leaf(opp=bot)
    obs = {"current": {"result": -1, "yourIndex": 1}, "select": _sel()}
    v = leaf.rollout(api, _state(1), obs, (), root_me=0, archetype="ionos")
    assert v == -1.0
    assert api.calls == [(1, [2])]
    assert resets == [1]          # ゲーム途中から使うため明示リセット
    assert leaf.opp_calls == 1
    assert leaf.opp_fallbacks == 0


def test_bot_exception_falls_back_to_minimal_action():
    def bot(obs):
        raise ValueError("bot壊れた")

    api = _FakeApi([_state(2, result=2)])
    leaf = _leaf(opp=bot)
    obs = {"current": {"result": -1, "yourIndex": 1}, "select": _sel(n=3, mn=1)}
    v = leaf.rollout(api, _state(1), obs, (), root_me=0, archetype="ionos")
    assert v == 0.0
    assert api.calls == [(1, [0])]  # minCount=1 → 先頭1つの最小合法手
    assert leaf.opp_fallbacks == 1


def test_bot_illegal_indices_retries_with_minimal():
    def bot(obs):
        return [9, 9]  # 不正な手 → search_stepが例外

    api = _FakeApi([RuntimeError("illegal"), _state(2, result=0)])
    leaf = _leaf(opp=bot)
    obs = {"current": {"result": -1, "yourIndex": 1}, "select": _sel(n=3, mn=0)}
    v = leaf.rollout(api, _state(1), obs, (), root_me=0, archetype="ionos")
    assert v == 1.0
    assert api.calls == [(1, [9, 9]), (1, [])]  # minCount=0 → 見送りで再試行
    assert leaf.opp_fallbacks == 1


def test_truncation_returns_draw_and_counts():
    # 永遠に非終端 → max_decisions で打ち切り0.0
    api = _FakeApi([_state(i, mover=0, select=_sel()) for i in range(2, 100)])
    leaf = _leaf(max_decisions=5, opp=None)
    obs = {"current": {"result": -1, "yourIndex": 0}, "select": _sel()}
    v = leaf.rollout(api, _state(1), obs, (), root_me=0, archetype="ionos")
    assert v == 0.0
    assert leaf.truncated == 1
    assert len(api.calls) == 5


def test_unknown_archetype_uses_minimal_fallback():
    api = _FakeApi([_state(2, result=1)])
    leaf = _leaf(opp=None)  # loaderがNone=bot無し
    obs = {"current": {"result": -1, "yourIndex": 1}, "select": _sel(mn=0)}
    v = leaf.rollout(api, _state(1), obs, (), root_me=0, archetype="unknown")
    assert v == -1.0
    assert leaf.opp_fallbacks == 1


class _RecordingRollout:
    """_expand 統合テスト用: 呼び出しを記録し固定値を返す。"""

    def __init__(self, value):
        self.value = value
        self.calls = []

    def rollout(self, api, state, obs, history, root_me, archetype):
        self.calls.append((root_me, archetype))
        return self.value


def _searcher_with_rollout(rl):
    s = TurnPUCTSearcher.__new__(TurnPUCTSearcher)
    s.leaf_rollout = rl
    s._det_archetype = "ionos"
    s.judge_v = lambda obs, hist: (_ for _ in ()).throw(
        AssertionError("rollout時にjudge_vを呼んではならない"))
    s.candidate_cap = 8
    s.pool_cap = 8

    class _NoPol:
        def evaluate(self, obs, hist):
            return None  # generate_actionsは静的スコアにフォールバック

    s.policy_eval = _NoPol()
    return s


def test_expand_opponent_leaf_uses_rollout_without_negation():
    rl = _RecordingRollout(0.7)
    s = _searcher_with_rollout(rl)
    # mover(=1) != root_me(=0) → 相手ターン遷移の葉
    node = Node(state=_state(1), obs={"current": {"result": -1, "yourIndex": 1}},
                history=(), hands={})
    s._expand(api=None, node=node, root_me=0, start_turn=8)
    assert node.terminal and node.expanded
    assert node.value == 0.7  # root視点のまま。符号反転しないこと
    assert rl.calls == [(0, "ionos")]


def test_expand_interim_node_also_uses_rollout():
    rl = _RecordingRollout(-0.4)
    s = _searcher_with_rollout(rl)
    node = Node(
        state=_state(1),
        obs={"current": {"result": -1, "yourIndex": 0}, "select": _sel(n=4)},
        history=(), hands={},
    )
    s._expand(api=None, node=node, root_me=0, start_turn=8)
    assert not node.terminal and node.expanded
    assert node.value == -0.4  # 途中ノードも実勝敗ロールアウトで評価（単一ものさし）
    assert node.candidates          # BC prior候補は従来通り生成される
    assert rl.calls == [(0, "ionos")]


# ---------------------------------------------------------------------------
# §8.8.11① turn_end_leaf_eval: 途中ノードのBC完成評価
# ---------------------------------------------------------------------------

def _searcher_turn_end(judge_values, our_action=None):
    """turn_end_leaf_eval=True のsearcherスタブ。judge_vは呼び出しを記録。"""
    s = TurnPUCTSearcher.__new__(TurnPUCTSearcher)
    s.leaf_rollout = None
    s.turn_end_leaf_eval = True
    s._det_archetype = "ionos"
    s.candidate_cap = 8
    s.pool_cap = 8
    s.history_events = 96
    calls = []

    def judge(obs, hist):
        calls.append(int(obs["current"]["yourIndex"]))
        return judge_values.pop(0)

    s.judge_v = judge
    s.judge_calls = calls

    class _Pol:
        def evaluate(self, obs, hist):
            return None  # generate_actionsは静的スコアへ

        def greedy_action(self, obs, output):
            # 本体は評価器のgreedy規則（commit 2046409でBC完了経路が要求）。
            # FakeApiは選択内容を見ないため最小合法手で足りる。
            sel = obs.get("select") or {}
            n = len(sel.get("option") or [])
            return list(range(min(n, max(0, int(sel.get("minCount", 0))))))

    s.policy_eval = _Pol()
    return s


def test_bc_completion_evaluates_only_turn_end_and_negates():
    # 途中ノード(自分手番) → BCで1手 → 相手手番obs → judge呼び出し＆符号反転
    api = _FakeApi([
        _FakeState(2, _FakeObs(current={"result": -1, "yourIndex": 1},
                               select=_sel())),
    ])
    s = _searcher_turn_end(judge_values=[0.6])
    node = Node(
        state=_FakeState(1, _FakeObs()),
        obs={"current": {"result": -1, "yourIndex": 0}, "select": _sel(n=3)},
        history=(), hands={},
    )
    v = s._bc_completion_value(api, node, root_me=0)
    assert v == pytest.approx(-0.6)   # 相手視点0.6 → root視点-0.6
    assert s.judge_calls == [1]       # 呼び出しは相手手番obsで1回のみ


def test_bc_completion_terminal_returns_result():
    api = _FakeApi([_FakeState(2, _FakeObs(current={"result": 0, "yourIndex": 0}))])
    s = _searcher_turn_end(judge_values=[])
    node = Node(
        state=_FakeState(1, _FakeObs()),
        obs={"current": {"result": -1, "yourIndex": 0}, "select": _sel(n=2)},
        history=(), hands={},
    )
    v = s._bc_completion_value(api, node, root_me=0)
    assert v == 1.0                   # 完成中に自分の勝ち → +1
    assert s.judge_calls == []        # モデルは一度も呼ばれない


def test_bc_completion_guard_returns_neutral():
    # 永遠に自分手番が続く（異常系）→ 中立0.0で打ち切り
    api = _FakeApi([
        _FakeState(i, _FakeObs(current={"result": -1, "yourIndex": 0},
                               select=_sel())) for i in range(2, 60)
    ])
    s = _searcher_turn_end(judge_values=[])
    node = Node(
        state=_FakeState(1, _FakeObs()),
        obs={"current": {"result": -1, "yourIndex": 0}, "select": _sel()},
        history=(), hands={},
    )
    assert s._bc_completion_value(api, node, root_me=0) == 0.0
