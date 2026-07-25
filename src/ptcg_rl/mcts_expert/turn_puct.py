"""H5 本実装: ターン境界PUCT（審判Vを葉評価に、相手ターンはminimaxで展開）。

REQUIREMENTS §8.7.5（2026-07-09 相手モデリング再設計）／§8.7.6（同日 手順キャッシュ）。

設計:
- 自分のターン内は BC(human_bc_v1) prior で分岐する探索（従来通り）。
- **相手のターンも同じ木の続きとして分岐させる**が、相手の行動優先度には「カード種別
  ベースの汎用ヒューリスティック」（actions._static_score, デッキ非依存）を使い、
  ノード評価も state_value()（サイド差・HP+エネルギー差・山札差、デッキ非依存）を使う。
  **審判Vや自方策のNNは相手ノードでは一切呼ばない。**
  理由: 本番(Kaggle)の相手は未知の提出物であり、その打ち筋(policy)を知る手段がない。
  belief(§7)で相手デッキの「カード構成」は推定できても「どう打つか」は推定できない。
  相手の実botコードで正確にロールアウトできるのはこの評価環境（4種の既知ルールベース）
  だけの特権であり、本番には転用できないため採用しない。
- 選択は minimax（root視点でQを符号反転。search.py(旧hybrid)と同じ規約）。
- **葉 = 「自分の次ターンが始まった瞬間」**（＝相手ターンを分岐探索し尽くした先）。
  ここでのみ審判V(iql_turn_phi_v1の value_head)を呼ぶ。Vは Alakazam側の決定状態のみで
  学習されており、この配置は常に学習済み視点（自分視点）での呼び出しになる＝分布内。
  かつ Q_turn の TD学習ターゲット（nxt=次の自ターン開始, REQUIREMENTS §8.6.7）と完全に
  整合するため、審判の再学習は不要。
- 決定化アンサンブル（PIMC）: M回サンプルし visit/Q を集約。

同一ターン内の手順キャッシュ（§8.7.6）:
  探索1回（decision N）で「その後、自分のターン内で何をするか」の見込み手順(plan)も
  同時に抽出する。decision N+1 で、直前の意思決定以降に**隠れ情報を一切明かさない
  イベントのみ**しか起きていないことをSDKのログで確認でき、かつ候補選択肢の中身が
  探索時に想定したものと完全一致する場合に限り、再探索せずplanの次の手をそのまま返す。
  条件を1つでも満たさない場合は安全側に倒して即座に破棄し、通常通り再探索する。
  「新情報あり」判定はホワイトリスト方式（安全と確認された決定的イベント型のみ許可、
  それ以外は将来SDKに追加される未知の型も含めて全て「新情報あり」扱い）。
  SDKの検索セッション(search_begin/search_end)は検索1回ごとに開始・終了する既存の
  安全な使い方を維持し、セッションを決定点をまたいで保持することはしない
  （search_end/search_releaseの正確なセッション管理仕様は非公開のCライブラリに依存し
  この実装からは検証できないため、依存を作らない）。

最小版(open-loop, turn_rollout.py)の上位互換。強さの本命。
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..envs import sdk_adapter
from .actions import SearchAction, generate_actions
from .belief import DeckBelief
from .evaluator import V3Evaluator
from .history import PublicHistory, append_events
from .search import Edge, Node
from .turn_rollout import ValueFn


def _np_dirichlet(alpha: float, k: int) -> np.ndarray:
    return np.random.default_rng().dirichlet([max(alpha, 1e-3)] * k)

# cg.api.LogType のうち、盤面上で既知のカードのみを動かす／数値を変えるだけで、
# 隠れ情報（自分の山札順・相手の手札や山札の中身）を一切明かさないと確認できる型。
# 意図的にホワイトリスト方式にしている: ここに無い型（SHUFFLE=0, HAS_BASIC_POKEMON=1,
# DRAW=4, DRAW_REVERSE=5, MOVE_CARD=6, MOVE_CARD_REVERSE=7, COIN=22, RESULT=23、
# および将来SDKへ追加される未知の型）は、区別ロジックを書いていない以上すべて安全側
# ＝「新情報あり」として扱う。ブラックリスト方式は将来のSDK拡張で静かに壊れるため不採用。
#   2  TURN_START
#   3  TURN_END
#   8  SWITCH          既知の場のポケモン同士の入れ替え
#   9  CHANGE           同上
#   10 PLAY             手札(既知)を場に出す
#   11 ATTACH           既知カードの付与
#   12 EVOLVE           既知カードでの進化
#   13 DEVOLVE
#   14 MOVE_ATTACHED
#   15 ATTACK           攻撃そのもの。効果内のコイン等は別途COINでログされる前提
#   16 HP_CHANGE        数値変化のみ、新規カード開示なし
#   17-21 状態異常       既知カードの状態変化(poisoned/burned/asleep/paralyzed/confused)
_SAFE_LOG_TYPES = frozenset({2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21})


def _has_new_information(obs: dict) -> bool:
    """obs['logs']（前回の自分の決定以降のデルタ）に、隠れ情報を明かす／既存の
    決定化の前提を崩しうるイベントが含まれるかを判定する。

    1件でも _SAFE_LOG_TYPES に無い type があれば True（安全側＝再探索させる）。
    type が欠落・非整数などの異常値も安全側に倒して True とする。
    """
    for ev in (obs.get("logs") or []):
        typ = ev.get("type") if isinstance(ev, dict) else None
        try:
            typ_int = int(typ)
        except (TypeError, ValueError):
            return True
        if typ_int not in _SAFE_LOG_TYPES:
            return True
    return False


def _option_descriptor(sel: dict | None) -> tuple:
    """候補選択肢一覧の完全な指紋。minCount/maxCount含め1件でも完全一致しなければ
    キャッシュされた手のインデックスは意味が変わっている可能性があるとみなす。
    未知フィールドを取りこぼさないよう、各option dict全体をJSON文字列化して比較する
    （手で選んだフィールドだけを比較するより安全側に倒れる）。

    値が None のキーは比較前に除去する: 探索木側の観測は dataclasses.asdict() 由来で
    無関係フィールドも明示的に None を持つが、実ゲーム側の観測はそれらのキーを省略する
    （実測で確認済み）。正規化しないと意味的に同一の選択肢が「不一致」と誤判定され、
    安全側に倒れて再利用が一切発生しなくなる（安全だが最適化の意味が消える）。
    None を落とすことで「値が実際に異なる／片方にしか無い実質的なキーがある」場合のみ
    不一致として検知されるようにする。
    """
    if sel is None:
        return (0, 0, ())
    options = sel.get("option") or []
    fingerprints = tuple(
        json.dumps(
            {k: v for k, v in (opt or {}).items() if v is not None},
            sort_keys=True, default=str,
        )
        for opt in options
    )
    return (int(sel.get("minCount", 0)), int(sel.get("maxCount", 0)), fingerprints)


@dataclass(frozen=True)
class PlannedStep:
    """手順キャッシュの1ステップ。indicesを返す前に expected_options との
    完全一致を必ず確認すること（呼び出し側=TurnSearchPolicyの責務）。"""
    indices: tuple[int, ...]
    expected_options: tuple


class TurnPUCTSearcher:
    def __init__(
        self,
        policy_eval: V3Evaluator,
        judge_v: ValueFn,
        belief: DeckBelief,
        our_deck: list[int],
        cfg: dict | None = None,
        history_events: int = 96,
        leaf_rollout: Any | None = None,
    ) -> None:
        cfg = cfg or {}
        self.policy_eval = policy_eval
        self.judge_v = judge_v
        self.belief = belief
        self.our_deck = list(our_deck)
        # §8.8.12 案3: 非Noneなら全展開ノードの価値を「実勝敗ロールアウト」で
        # 評価し、V_eot/judge_vは木から完全排除する（概念検証・提出不可構成）。
        self.leaf_rollout = leaf_rollout
        self._det_archetype: str = "unknown"
        # §8.8.11診断①の処方箋: Trueなら自ターン途中ノードでjudge_vを直接呼ばず、
        # BC greedyでターン終了まで進めて「終了盤面」だけを評価する。
        # 学習分布（ランキング葉はターン終了盤面のみで訓練）と評価点を一致させ、
        # 浅い評価と深い評価の楽観バイアス差がbackupに混ざるのを防ぐ。
        self.turn_end_leaf_eval = bool(cfg.get("turn_end_leaf_eval", False))
        self.c_puct = float(cfg.get("c_puct", 1.5))
        self.max_actions = int(cfg.get("max_actions", 16))
        self.history_events = int(history_events)
        # 木は「自分のターン＋相手のターン」を跨ぐため、従来より深く進む余地を確保。
        self.max_depth = int(cfg.get("max_turn_depth", 60))
        # --- Progressive Widening（§8.8.9 枝刈り刷新）--------------------------
        # ハードなtop-k枝刈りを廃し、候補リザーバから訪問数に応じて子を遅延開放する。
        #   許容子数 = min(len(cand), max(1, ceil(pw_c · N^pw_alpha)))
        # pw_alpha=0 で PW無効（=リザーバ全展開＝従来動作）。
        self.pw_alpha = float(cfg.get("pw_alpha", 0.5))
        self.pw_c = float(cfg.get("pw_c", 1.0))
        # 候補リザーバ深さ（generate_actions が返すランク済み候補の上限）と多選択肢プール。
        self.candidate_cap = int(cfg.get("candidate_cap", 48))
        self.pool_cap = int(cfg.get("pool_cap", 20))
        # root だけ広く開き（root_pw_c）、prior に Dirichlet ノイズを混ぜて探索を強制。
        self.root_pw_c = float(cfg.get("root_pw_c", 2.0))
        self.root_dirichlet_frac = float(cfg.get("root_dirichlet_frac", 0.25))
        self.dirichlet_alpha = float(cfg.get("dirichlet_alpha", 0.3))

    # --- SDK helpers ---------------------------------------------------
    def _advance(
        self, api: Any, state: Any, obs: dict, history: tuple[dict, ...]
    ) -> tuple[Any, dict, tuple[dict, ...]]:
        """select が無い状態を [] で自動送りし、次の意思決定/終端まで進める。"""
        guard = 0
        while guard < 64:
            cur = obs.get("current") or {}
            if int(cur.get("result", -1)) >= 0:
                break
            if obs.get("select") is not None:
                break
            state = api.search_step(state.searchId, [])
            obs = asdict(state.observation)
            history = append_events(history, obs.get("logs"), self.history_events)
            guard += 1
        return state, obs, history

    # --- tree ----------------------------------------------------------
    def _expand(self, api: Any, node: Node, root_me: int, start_turn: int) -> None:
        cur = node.obs.get("current") or {}
        result = int(cur.get("result", -1))
        if result >= 0:
            node.terminal = True
            node.expanded = True
            node.value = 0.0 if result == 2 else (1.0 if result == root_me else -1.0)
            return
        # H6 clean EOT-VS(§8.8.9): 木は自ターンのみ。相手ターンへ遷移した瞬間
        # (mover != root_me) = 自ターン終了 = 葉。V_eot(勝率メーター)で評価する。
        # 相手ターンは一切展開しない＝未知の打ち筋を仮定せず、相手応手はVが期待値
        # として吸収する（§8.8.2 不変原則1）。単位も勝率一本(§8.8.2 原則2)。
        mover = int(cur.get("yourIndex", root_me))
        if mover != root_me:
            # 自ターン終了(相手手番へ) = 葉。
            node.terminal = True
            node.expanded = True
            if self.leaf_rollout is not None:
                # §8.8.12: 実勝敗ロールアウト。返り値は常にroot視点なので
                # 符号反転しない（判断はGameRolloutLeaf内で完結）。
                node.value = float(self.leaf_rollout.rollout(
                    api, node.state, node.obs, node.history,
                    root_me, self._det_archetype,
                ))
            else:
                # judge_v(V_eot) は yourIndex(=相手)視点の勝率(2p-1)を返すため
                # root(自分)視点へ **符号反転** して backup する（§8.8.11 修正）。
                node.value = -float(self.judge_v(node.obs, node.history))
            return
        # 自ターン継続: BC prior でランク済み候補リザーバを作り、内部値を推定。
        # Progressive Widening のため edges は先頭1本だけ開き、残りは _widen で遅延追加。
        pol = self.policy_eval.evaluate(node.obs, node.history)
        if self.leaf_rollout is not None:
            # §8.8.12: 途中ノードも同一のロールアウト評価（単一ものさし原則2。
            # V_eotの途中盤面OOD=§8.8.11診断① も同時に排除される）。
            node.value = float(self.leaf_rollout.rollout(
                api, node.state, node.obs, node.history,
                root_me, self._det_archetype,
            ))
        elif self.turn_end_leaf_eval:
            # §8.8.11①: 途中盤面でモデルを呼ばず、BC greedyでターン終了まで
            # 進めて終了盤面のみ評価（モデルを常に学習分布内で使う）。
            node.value = self._bc_completion_value(api, node, root_me)
        else:
            node.value = float(self.judge_v(node.obs, node.history))
        node.candidates = generate_actions(
            node.obs, pol, max_actions=self.candidate_cap, pool_cap=self.pool_cap
        )
        node.edges = [Edge(node.candidates[0])] if node.candidates else []
        node.expanded = True

    def _bc_completion_value(self, api: Any, node: Node, root_me: int) -> float:
        """自ターン途中ノードを「BC greedyでターン終了まで進めた終了盤面」で評価する。

        §8.8.11診断①の処方箋。終了盤面（相手手番開始, yourIndex=相手）でのみ
        judge_vを呼び、root視点へ符号反転して返す。完了までに終局したら実結果±1。
        完了用の中間状態は木に追加しない（使い捨て）。
        """
        state, obs, hist = node.state, node.obs, node.history
        for _ in range(48):
            cur = obs.get("current") or {}
            result = int(cur.get("result", -1))
            if result >= 0:
                return 0.0 if result == 2 else (1.0 if result == root_me else -1.0)
            if obs.get("select") is None:
                idx: list[int] = []
            elif int(cur.get("yourIndex", root_me)) != root_me:
                return -float(self.judge_v(obs, hist))  # ターン終了盤面（相手視点）
            else:
                # BC greedy = SoftDistillPolicy 同一規則（_bc_action と同じ整合）
                pol = self.policy_eval.evaluate(obs, hist)
                idx = self.policy_eval.greedy_action(obs, pol)
            try:
                state = api.search_step(state.searchId, idx)
            except Exception:
                return 0.0  # 進行不能は中立値（安全側）
            obs = asdict(state.observation)
            hist = append_events(hist, obs.get("logs"), self.history_events)
        return 0.0

    def _widen(self, node: Node, is_root: bool = False) -> None:
        """Progressive Widening: 訪問数 N に応じて候補リザーバ先頭から子を追加開放。
        許容子数 = min(len(cand), max(1, ceil(c · N^alpha)))。pw_alpha=0で従来(全開)。
        """
        cands = node.candidates
        if not cands or len(node.edges) >= len(cands):
            return
        if self.pw_alpha <= 0.0:
            allow = len(cands)                       # PW無効=全開
        else:
            c = self.root_pw_c if is_root else self.pw_c
            allow = max(1, math.ceil(c * (node.visits + 1) ** self.pw_alpha))
        allow = min(allow, len(cands))
        while len(node.edges) < allow:
            node.edges.append(Edge(cands[len(node.edges)]))

    def _select(self, node: Node, root_me: int, is_root: bool = False) -> Edge:
        # 全ノードが自ターン(root_me視点)なので minimax 符号反転は不要（§8.8.9）。
        self._widen(node, is_root=is_root)
        sqrt_n = math.sqrt(node.visits + 1)
        best: Edge | None = None
        best_score = -float("inf")
        for edge in node.edges:
            q = edge.q if edge.visits else node.value
            u = self.c_puct * edge.action.prior * sqrt_n / (1 + edge.visits)
            score = q + u
            if score > best_score:
                best, best_score = edge, score
        assert best is not None
        return best

    def _simulate(
        self, api: Any, root: Node, root_me: int, start_turn: int
    ) -> None:
        node = root
        nodes = [root]
        edges: list[Edge] = []
        depth = 0
        while node.expanded and not node.terminal and node.edges and depth < self.max_depth:
            edge = self._select(node, root_me, is_root=(node is root))
            edges.append(edge)
            if edge.child is None:
                child_state = api.search_step(
                    node.state.searchId, list(edge.action.indices)
                )
                child_obs = asdict(child_state.observation)
                child_hist = append_events(
                    node.history, child_obs.get("logs"), self.history_events
                )
                child_state, child_obs, child_hist = self._advance(
                    api, child_state, child_obs, child_hist
                )
                child = Node(
                    state=child_state, obs=child_obs, history=child_hist, hands={}
                )
                edge.child = child
                node = child
                nodes.append(node)
                self._expand(api, child, root_me, start_turn)
                break
            node = edge.child
            nodes.append(node)
            depth += 1
        value = node.value  # 常にroot視点（state_value/judge_vとも root_me基準で計算済み）
        for n in nodes:
            n.visits += 1
            n.total += value
        for e in edges:
            e.visits += 1
            e.total += value

    def _run_tree(
        self,
        api: Any,
        root_observation: Any,
        obs: dict,
        history: tuple[dict, ...],
        root_me: int,
        start_turn: int,
        determination: Any,
        deadline: float,
        sims_cap: int,
    ) -> tuple[dict[tuple[int, ...], int], dict[tuple[int, ...], float], Node]:
        state = None
        # ロールアウト葉の相手役bot選択用（§8.8.12）。この決定化の相手アーキタイプ。
        self._det_archetype = str(getattr(determination, "archetype", "unknown"))
        try:
            state = api.search_begin(root_observation, **determination.search_kwargs())
            root = Node(state=state, obs=obs, history=history, hands={})
            self._expand(api, root, root_me, start_turn)
            self._apply_root_noise(root)
            ran = 0
            while ran < sims_cap and time.perf_counter() < deadline:
                self._simulate(api, root, root_me, start_turn)
                ran += 1
            visits = {e.action.indices: e.visits for e in root.edges}
            qs = {e.action.indices: (e.q if e.visits else root.value) for e in root.edges}
            return visits, qs, root
        finally:
            # 検索セッションは1回のsearch()呼び出し内で必ず閉じる（決定点をまたいで
            # 保持しない）。SDKの複数セッション同時保持の安全性を検証できないため。
            if state is not None:
                api.search_end()

    def _apply_root_noise(self, root: Node) -> None:
        """root候補のpriorに Dirichlet ノイズを混ぜて探索を強制（AlphaZero流, §8.8.9⑤）。
        prior' = (1−frac)·prior + frac·Dir(alpha)。frac=0で無効。候補は開放前の
        リザーバ全体に適用するため、以降 _widen で開く子にもノイズが反映される。
        """
        frac = self.root_dirichlet_frac
        cands = root.candidates
        if frac <= 0.0 or len(cands) <= 1:
            return
        noise = _np_dirichlet(self.dirichlet_alpha, len(cands))
        mixed = [
            SearchAction(indices=c.indices,
                         prior=(1.0 - frac) * c.prior + frac * float(nz))
            for c, nz in zip(cands, noise)
        ]
        root.candidates = mixed
        # 既に開いている先頭edgeのpriorも更新（1本だけ開かれている想定）
        for i, e in enumerate(root.edges):
            if i < len(mixed):
                e.action = mixed[i]

    def _extract_plan(
        self,
        anchor_root: Node,
        first_action: tuple[int, ...],
        root_me: int,
        start_turn: int,
    ) -> list[PlannedStep]:
        """anchor_root で first_action を選んだ後、自分のターン内で辿れる限り
        「最多visitの継続手」を追跡し、以降のplanステップ列を返す（先頭=2手目）。
        相手ターンに入る／葉に到達／統計が無い先に到達したら打ち切る。
        """
        edge = next(
            (e for e in anchor_root.edges if e.action.indices == first_action), None
        )
        if edge is None or edge.child is None:
            return []
        plan: list[PlannedStep] = []
        node = edge.child
        while True:
            cur = node.obs.get("current") or {}
            mover = int(cur.get("yourIndex", root_me))
            turn = int(cur.get("turn", start_turn))
            if node.terminal or mover != root_me or turn != start_turn:
                break
            if not node.edges:
                break
            best_edge = max(node.edges, key=lambda e: e.visits)
            if best_edge.visits == 0:
                break  # 統計が無い先は信頼しない
            plan.append(PlannedStep(
                indices=best_edge.action.indices,
                expected_options=_option_descriptor(node.obs.get("select")),
            ))
            if best_edge.child is None:
                break
            node = best_edge.child
        return plan

    def search(
        self,
        obs: dict,
        history: tuple[dict, ...],
        time_budget_s: float = 2.0,
        n_det: int = 6,
        sims_per_det: int = 48,
    ) -> tuple[tuple[int, ...] | None, list[PlannedStep]]:
        """現在の意思決定の最善手と、以降このターン内で使えるplanを返す。

        戻り値: (best, plan)。plan[0]はbestに対応せず、"2手目以降"のみを含む
        （TurnSearchPolicy側がbestをそのまま今回の返り値に、plan[:]を次回以降の
        キャッシュに使う設計）。探索失敗時は (None, [])。
        """
        me = int(obs["current"]["yourIndex"])
        start_turn = int(obs["current"].get("turn", 0))
        api, _ = sdk_adapter.load_sdk()
        root_observation = api.to_observation_class(obs)
        deadline = time.perf_counter() + max(0.05, time_budget_s)
        agg_visits: dict[tuple[int, ...], int] = {}
        q_samples: dict[tuple[int, ...], list[float]] = {}
        roots: list[Node] = []
        completed = 0
        for det_index in range(max(1, n_det)):
            now = time.perf_counter()
            if now >= deadline:
                break
            try:
                det = self.belief.sample_determinization(obs, me, self.our_deck)
            except Exception:
                continue
            remaining = max(1, n_det - det_index)
            det_deadline = min(deadline, now + max(0.02, (deadline - now) / remaining))
            try:
                visits, qs, root = self._run_tree(
                    api, root_observation, obs, history, me, start_turn,
                    det, det_deadline, sims_per_det,
                )
            except Exception:
                continue
            completed += 1
            roots.append(root)
            for a, v in visits.items():
                agg_visits[a] = agg_visits.get(a, 0) + v
            for a, q in qs.items():
                q_samples.setdefault(a, []).append(q)
        if not agg_visits:
            return None, []
        # visit 最多 → 同数は平均Qで決める
        best = max(
            agg_visits,
            key=lambda a: (agg_visits[a], sum(q_samples.get(a, [0.0])) / max(len(q_samples.get(a, [1])), 1)),
        )
        # bestに対して最も統計が厚いrootを1本選び、そこからのみplanを抽出する
        # （複数決定化間でplanの後半を混ぜるとステップごとに前提が食い違うため単一木に限定）。
        anchor = max(
            (r for r in roots
             if any(e.action.indices == best and e.visits > 0 for e in r.edges)),
            key=lambda r: next(e.visits for e in r.edges if e.action.indices == best),
            default=None,
        )
        plan = (
            self._extract_plan(anchor, best, me, start_turn)
            if anchor is not None else []
        )
        return best, plan


class TurnSearchPolicy:
    """ターン境界PUCTを Policy(callable(obs)->list[int]) として使う。

    各自決定で探索し最善手を実行。探索が失敗/空なら BC(generate_actions top-1) に退避。
    実観測を受け取るたびに belief.update() を呼び、相手デッキの事後分布を試合内で
    育てる（シミュレーション内の仮想相手ターンは証拠として使わない）。

    同一ターン内の手順キャッシュ: 探索が返したplanのうち「隠れ情報を明かさない
    イベントしか起きておらず、かつ候補選択肢が探索時と完全一致する」間は、次の
    決定を再探索せずキャッシュから返す。1つでも条件を満たさなければ即座に破棄する。
    """

    def __init__(
        self,
        searcher: TurnPUCTSearcher,
        policy_eval: V3Evaluator,
        history_events: int = 96,
        time_budget_s: float = 2.0,
        n_det: int = 6,
        sims_per_det: int = 48,
        early_bc_turns: int = 0,
    ) -> None:
        self.searcher = searcher
        self.policy_eval = policy_eval
        self.hist = PublicHistory(max_events=history_events)
        self.time_budget_s = float(time_budget_s)
        self.n_det = int(n_det)
        self.sims_per_det = int(sims_per_det)
        # 序盤(turn < early_bc_turns)はV_eotが低精度(§8.8.7)のため探索せずBCに委ねる。
        # 0=全ターン探索。REQUIREMENTS §8.8.9 の「序盤BC+終盤MCTS」。
        self.early_bc_turns = int(early_bc_turns)
        self.searches = 0
        self.fallbacks = 0
        self.cache_hits = 0
        self._cached_plan: list[PlannedStep] = []
        self._plan_turn: int | None = None

    def reset(self) -> None:
        self.hist.reset()
        self.searches = 0
        self.fallbacks = 0
        self.cache_hits = 0
        self._cached_plan = []
        self._plan_turn = None

    def _bc_action(self, obs: dict, history: tuple[dict, ...]) -> list[int]:
        # SoftDistillPolicy と同一規則（count argmax → logit top-k）。単体評価の
        # blueprint と完全一致させる（Dragapult は1%逸脱≈▲2.6pt の実測があり、
        # 序盤BC・探索失敗フォールバックで独自の近似を挟まない）。
        pol = self.policy_eval.evaluate(obs, history)
        return self.policy_eval.greedy_action(obs, pol)

    def __call__(self, obs: dict) -> list[int]:
        sel = obs.get("select")
        if sel is None:
            return []
        history = self.hist.observe(obs)
        our_player = int(obs["current"]["yourIndex"])
        try:
            self.searcher.belief.update(obs, our_player)
        except Exception:
            pass

        turn = int(obs["current"].get("turn", 0))
        if turn < self.early_bc_turns:
            # 序盤はV_eotが低精度(§8.8.7 序AUC0.63)。探索せずBC top-1に委ねる。
            self._cached_plan = []
            self._plan_turn = turn
            return self._bc_action(obs, history)

        if self._plan_turn != turn:
            # ターンが変わっていれば手順キャッシュは無条件で無効
            self._cached_plan = []
            self._plan_turn = turn

        if self._cached_plan and not _has_new_information(obs):
            step = self._cached_plan[0]
            if step.expected_options == _option_descriptor(sel):
                self._cached_plan = self._cached_plan[1:]
                self.cache_hits += 1
                return list(step.indices)
        # 新情報あり／候補不一致／キャッシュ空 のいずれか → 安全側に倒して破棄
        self._cached_plan = []

        n = len(sel.get("option") or [])
        # 1択や強制passは探索不要
        if n <= 1 or int(sel.get("maxCount", 0)) < 1:
            return self._bc_action(obs, history)
        try:
            best, plan = self.searcher.search(
                obs, history, self.time_budget_s, self.n_det, self.sims_per_det
            )
            self.searches += 1
            if best is not None:
                self._cached_plan = plan
                self._plan_turn = turn
                return list(best)
        except Exception:
            pass
        self.fallbacks += 1
        return self._bc_action(obs, history)
