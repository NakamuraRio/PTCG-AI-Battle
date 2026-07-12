"""H6 Progressive Widening と pool_cap のユニットテスト。REQUIREMENTS §8.8.9。"""
import math

from ptcg_rl.mcts_expert.actions import SearchAction, generate_actions
from ptcg_rl.mcts_expert.search import Edge, Node
from ptcg_rl.mcts_expert.turn_puct import TurnPUCTSearcher


class _DummyEval:
    def evaluate(self, obs, hist):
        raise AssertionError("used")


def _searcher(**cfg):
    # policy_eval/judge_v/belief は _widen では使わないのでダミー
    s = TurnPUCTSearcher.__new__(TurnPUCTSearcher)
    s.pw_alpha = cfg.get("pw_alpha", 0.5)
    s.pw_c = cfg.get("pw_c", 1.0)
    s.root_pw_c = cfg.get("root_pw_c", 2.0)
    return s


def _node(k):
    n = Node(state=None, obs={}, history=(), hands={})
    n.candidates = [SearchAction((i,), 1.0 / k) for i in range(k)]
    n.edges = [Edge(n.candidates[0])]
    return n


def test_pw_opens_children_by_visit_schedule():
    s = _searcher(pw_alpha=0.5, pw_c=1.0)
    n = _node(20)
    for N in (0, 1, 4, 9, 25, 100):
        n.visits = N
        s._widen(n)
        assert len(n.edges) == min(20, max(1, math.ceil((N + 1) ** 0.5)))


def test_pw_never_exceeds_candidate_pool():
    s = _searcher(pw_alpha=0.5, pw_c=1.0)
    n = _node(5)
    n.visits = 10_000
    s._widen(n)
    assert len(n.edges) == 5  # 候補5個を超えない


def test_pw_alpha_zero_opens_all_immediately():
    s = _searcher(pw_alpha=0.0)
    n = _node(12)
    n.visits = 0
    s._widen(n)
    assert len(n.edges) == 12  # PW無効=全開（従来動作）


def test_root_pw_wider_than_internal():
    s = _searcher(pw_alpha=0.5, pw_c=1.0, root_pw_c=2.0)
    n_int = _node(20); n_int.visits = 16
    n_root = _node(20); n_root.visits = 16
    s._widen(n_int, is_root=False)
    s._widen(n_root, is_root=True)
    assert len(n_root.edges) > len(n_int.edges)  # rootは広く開く


def test_generate_actions_pool_cap_limits_multiselect_pool():
    # 単一選択 n<=max_actions は完全網羅（pool_cap無関係）
    obs = {"select": {"option": [{"type": 7} for _ in range(10)],
                      "minCount": 1, "maxCount": 1}}
    acts = generate_actions(obs, None, max_actions=32, neural_prior=False)
    assert len(acts) == 10  # 全10手

    # 多選択 total>max_actions で pool_cap が母集団を絞る
    obs2 = {"select": {"option": [{"type": 7} for _ in range(15)],
                       "minCount": 2, "maxCount": 2}}
    a_small = generate_actions(obs2, None, max_actions=8, neural_prior=False, pool_cap=4)
    # pool=4 → C(4,2)=6 通りのみ生成 → 高々6
    assert len(a_small) <= 6
    a_big = generate_actions(obs2, None, max_actions=8, neural_prior=False, pool_cap=15)
    assert len(a_big) == 8  # 母集団広く→上位8手返る
