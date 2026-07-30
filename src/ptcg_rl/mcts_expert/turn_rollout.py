"""H5 最小版: 開ループ ターン内探索（審判Vを葉評価に）。REQUIREMENTS §8.7。

要件で確定した最小構成:
- 基準方策(prior/rollout) = human_bc_v1
- 骨格 = 開ループK手順: ターン開始状態で候補の「第一手」をK本挙げ、各手を固定して
  そこから human-BC を greedy にロールアウト → ターン終了盤面を審判Vで採点。
  （第一手を A/B と変えると BC の続きも変わり別々の終局面になる = A→B と B→A の対比）
- 隠れ情報 = PIMC: 自分の山札順（＝ドロー）を M 通り決定化しV平均。公開Vなので
  相手手札は葉評価に効かないが、決定化はドローを伴うコンボ手順の頑健比較に効く。
- 葉評価 = 審判V（value_head, 公開情報のみ）。終端は ±1。
- 集約 = M決定化の平均。

これは仮説検証用の軽量版。順序の巧拙は「審判」ではなく「シミュレータ＋探索」が捉える
（同じ集合でも A→B と B→A は別の終局面を生み、Vが別の点を返す）。
"""
from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch

from ..envs import sdk_adapter
from ..soft_distill_v3 import features as V3
from ..soft_distill_v3.iql import load_iql_critic
from ..soft_distill_v3.model import collate_v3
from .actions import generate_actions
from .belief import DeckBelief
from .evaluator import V3Evaluator
from .history import append_events

ValueFn = Callable[[dict, tuple[dict, ...]], float]


@dataclass(frozen=True)
class CandidateResult:
    indices: tuple[int, ...]
    mean_value: float          # M決定化のターン終了V平均（自分視点）
    std_value: float
    prior: float               # BCが第一手に与えた確率
    rollouts: int              # 有効ロールアウト数
    descriptor: str            # 人間可読（第一手の中身）


def make_judge_value_fn(
    iql_ckpt: str, device: str = "cpu", history_events: int = 96
) -> ValueFn:
    """ターン単位IQL審判の value_head を葉評価器 v(obs, history)->float にする。

    返すVは obs の acting player 視点の勝率ポテンシャル（±1へ回帰済）。
    """
    critic, _ = load_iql_critic(iql_ckpt, device)
    net = critic.net
    net.eval()

    @torch.no_grad()
    def value(obs: dict, history: tuple[dict, ...]) -> float:
        me = int(obs["current"]["yourIndex"])
        enc_hist = V3.encode_history(list(history), me)
        sample = V3.encode_observation_v3(obs, enc_hist)
        batch = collate_v3([sample], device)
        state = net.state_embed(batch)
        v = net.value_head(state).squeeze(-1).clamp(-1.0, 1.0)
        return float(v.item())

    return value


def make_veot_value_fn(
    veot_ckpt: str, device: str = "cpu", history_events: int = 96
) -> ValueFn:
    """H6 葉評価器: End-of-Turn Value(勝率メーター)を v(obs, history)->[-1,1] にする。

    REQUIREMENTS §8.8.9。value = 2·P_win_calibrated − 1（root=acting player視点）。
    V_eotは終盤(turn8+)で精度が高い(clean AUC0.86)ため終盤MCTSの葉に用いる。序盤は
    精度が低い(0.63)ため探索せずBCに委ねる（TurnSearchPolicy.early_bc_turns）。
    """
    import numpy as np

    from ..soft_distill_v3.veot import load_veot

    model, calibrator, _ = load_veot(veot_ckpt, device)
    net = model.net
    net.eval()

    @torch.no_grad()
    def value(obs: dict, history: tuple[dict, ...]) -> float:
        me = int(obs["current"]["yourIndex"])
        enc_hist = V3.encode_history(list(history), me)
        sample = V3.encode_observation_v3(obs, enc_hist)
        batch = collate_v3([sample], device)
        state = net.state_embed(batch)
        p = float(torch.sigmoid(net.value_head(state).squeeze(-1)).item())
        p = float(calibrator.apply(np.asarray([p]))[0])
        return 2.0 * p - 1.0

    return value


def make_rank_value_fn(
    rank_ckpt: str, device: str = "cpu", history_events: int = 96
) -> ValueFn:
    """§8.8.13 ランキング葉: leaf_rank(ペア比較蒸留) を v(obs,history)->[-1,1] にする。

    モデルは yourIndex視点勝率を出力する（学習ターゲット y=1−w, w=root視点）。
    探索側は make_veot_value_fn と同一規約＝turn_puct._expand が符号反転して使う。
    """
    from ..soft_distill_v3.pairwise_value import load_leaf_rank

    model, _ = load_leaf_rank(rank_ckpt, device)
    net = model.net
    net.eval()

    @torch.no_grad()
    def value(obs: dict, history: tuple[dict, ...]) -> float:
        me = int(obs["current"]["yourIndex"])
        enc_hist = V3.encode_history(list(history), me)
        sample = V3.encode_observation_v3(obs, enc_hist)
        batch = collate_v3([sample], device)
        p = float(torch.sigmoid(model.logit(batch)).item())
        return 2.0 * p - 1.0

    return value


def _describe(obs: dict, indices: tuple[int, ...]) -> str:
    options = (obs.get("select") or {}).get("option") or []
    parts: list[str] = []
    for i in indices:
        if 0 <= i < len(options):
            o = options[i]
            parts.append(
                f"type{o.get('type','?')}:card{o.get('cardId', o.get('id','?'))}"
            )
    return "+".join(parts) if parts else "PASS"


class TurnRolloutSearcher:
    def __init__(
        self,
        policy_eval: V3Evaluator,
        judge_v: ValueFn,
        belief: DeckBelief,
        our_deck: list[int],
        history_events: int = 96,
        max_rollout_steps: int = 80,
    ) -> None:
        self.policy_eval = policy_eval
        self.judge_v = judge_v
        self.belief = belief
        self.our_deck = list(our_deck)
        self.history_events = int(history_events)
        self.max_rollout_steps = int(max_rollout_steps)

    def _terminal_value(self, result: int, root_me: int) -> float:
        if result == 2:
            return 0.0
        return 1.0 if result == root_me else -1.0

    def _rollout_value(
        self,
        obs: dict,
        history: tuple[dict, ...],
        determination: Any,
        first_action: tuple[int, ...],
        root_me: int,
        start_turn: int,
    ) -> float:
        """first_action を固定 → BC greedy でターン終了まで進め、葉Vを返す（自分視点）。"""
        api, _ = sdk_adapter.load_sdk()
        state = None
        try:
            root_observation = api.to_observation_class(obs)
            state = api.search_begin(
                root_observation, **determination.search_kwargs()
            )
            st = api.search_step(state.searchId, list(first_action))
            cur = asdict(st.observation)
            hist = append_events(history, cur.get("logs"), self.history_events)
            for _ in range(self.max_rollout_steps):
                c = cur.get("current") or {}
                result = int(c.get("result", -1))
                if result >= 0:
                    return self._terminal_value(result, root_me)
                sel = cur.get("select")
                if sel is None:
                    st = api.search_step(state.searchId, [])
                    cur = asdict(st.observation)
                    hist = append_events(hist, cur.get("logs"), self.history_events)
                    continue
                actor = int(c["yourIndex"])
                turn = int(c.get("turn", start_turn))
                if actor != root_me or turn != start_turn:
                    # 自分のターン終了 = 葉。actor視点Vを自分視点へ符号調整
                    v = self.judge_v(cur, hist)
                    return v if actor == root_me else -v
                # BC の続き手。count制約を保証する generate_actions の top-1 を採用
                pol = self.policy_eval.evaluate(cur, hist)
                bc_actions = generate_actions(cur, pol, max_actions=1)
                act = list(bc_actions[0].indices) if bc_actions else []
                st = api.search_step(state.searchId, act)
                cur = asdict(st.observation)
                hist = append_events(hist, cur.get("logs"), self.history_events)
            # 打ち切り時は現状態を葉評価
            actor = int((cur.get("current") or {}).get("yourIndex", root_me))
            v = self.judge_v(cur, hist)
            return v if actor == root_me else -v
        finally:
            if state is not None:
                api.search_end()

    def search(
        self,
        obs: dict,
        history: tuple[dict, ...],
        n_candidates: int = 6,
        n_det: int = 6,
    ) -> list[CandidateResult]:
        """候補の第一手を PIMC平均ターン終了V で採点し、降順に返す。"""
        me = int(obs["current"]["yourIndex"])
        start_turn = int(obs["current"].get("turn", 0))
        pol = self.policy_eval.evaluate(obs, history)
        actions = generate_actions(obs, pol, max_actions=n_candidates)
        results: list[CandidateResult] = []
        for action in actions:
            values: list[float] = []
            for _ in range(max(1, n_det)):
                try:
                    det = self.belief.sample_determinization(obs, me, self.our_deck)
                except Exception:
                    continue
                try:
                    v = self._rollout_value(
                        obs, history, det, action.indices, me, start_turn
                    )
                    values.append(v)
                except Exception:
                    continue
            if values:
                mean_v = statistics.fmean(values)
                std_v = statistics.pstdev(values) if len(values) > 1 else 0.0
            else:
                mean_v, std_v = pol.value, 0.0
            results.append(CandidateResult(
                indices=action.indices,
                mean_value=mean_v,
                std_value=std_v,
                prior=action.prior,
                rollouts=len(values),
                descriptor=_describe(obs, action.indices),
            ))
        results.sort(key=lambda r: r.mean_value, reverse=True)
        return results


# ---------------------------------------------------------------------------
# §8.8.12 案3: オラクル・ロールアウト葉（概念検証・提出不可）
# ---------------------------------------------------------------------------

class GameRolloutLeaf:
    """展開ノードから決定化セッション内で試合終了まで実際に打ち切り、
    root視点の実勝敗（win/draw/lose = +1/0/−1）を葉価値として返す。

    REQUIREMENTS §8.8.12。学習モデルの葉評価（V_eot/judge V）を完全に置き換え、
    「探索機構＋真の結果信号ならBCを超えるのか」という概念自体を検証する。

    ロールアウト中の方策:
      - 自分側 = BC(policy_eval) top-1
      - 相手側 = 決定化でサンプルしたアーキタイプの実ルールベースbot（特権。
        §8.7.5で推論時使用を棄却したショートカットそのものであり、本構成は
        概念検証専用・提出不可。合格時の本番経路は案1=オフライン蒸留）。
        bot失敗・未知アーキタイプ時は最小合法手フォールバック（件数記録）。

    返り値は常にroot視点なので、呼び出し側（turn_puct._expand）は相手ターン
    遷移の葉でも**符号反転してはならない**。
    """

    def __init__(
        self,
        policy_eval: V3Evaluator | None,
        history_events: int = 96,
        max_decisions: int = 400,
        our_action_fn: Callable[[dict, tuple[dict, ...]], list[int]] | None = None,
        opponent_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self.history_events = int(history_events)
        self.max_decisions = int(max_decisions)
        if our_action_fn is None:
            if policy_eval is None:
                raise ValueError("policy_eval か our_action_fn のどちらかが必要")

            def our_action_fn(obs: dict, history: tuple[dict, ...]) -> list[int]:
                pol = policy_eval.evaluate(obs, history)
                acts = generate_actions(obs, pol, max_actions=1)
                return list(acts[0].indices) if acts else []

        self._our_action = our_action_fn
        self._opponent_loader = opponent_loader or self._default_loader
        self._opponents: dict[str, Any] = {}
        # sanityゲート用統計（§8.8.12: botフォールバック率<5%・打ち切り率<10%）
        self.rollouts = 0
        self.truncated = 0
        self.opp_calls = 0
        self.opp_fallbacks = 0

    @staticmethod
    def _default_loader(archetype: str) -> Any:
        """ロールアウト専用のbotインスタンスを新規ロード（実対戦相手と独立）。"""
        from ..eval.rule_based_opponents import load_opponent
        try:
            _, policy = load_opponent(archetype)
            return policy
        except Exception:
            return None  # unknown等 → 最小合法手フォールバック

    def _opponent_policy(self, archetype: str) -> Any:
        if archetype not in self._opponents:
            self._opponents[archetype] = self._opponent_loader(archetype)
        return self._opponents[archetype]

    @staticmethod
    def _minimal_action(sel: dict) -> list[int]:
        """最小合法手: minCount=0なら見送り、必要数だけ先頭候補から選ぶ。"""
        mn = max(0, int(sel.get("minCount", 0)))
        n = len(sel.get("option") or [])
        return list(range(min(mn, n)))

    def rollout(
        self,
        api: Any,
        state: Any,
        obs: dict,
        history: tuple[dict, ...],
        root_me: int,
        archetype: str,
    ) -> float:
        self.rollouts += 1
        opp = self._opponent_policy(archetype)
        if opp is not None and hasattr(opp, "reset"):
            opp.reset()  # ゲーム途中から使うため内部状態を明示リセット
        # F11: SDKのログは**宛先プレイヤー別のキュー**で配送される（同一イベントが
        # 両者のobsに1回ずつ届く）。旧実装は全stepのlogsを1本の履歴に連結していたため
        # (a) 履歴内で全イベントが二重化し (b) 相手宛obs由来の私的情報（相手DRAWの
        # cardId等）が混入していた。2026-07-28の監査でleaf_historyの重複率14.5%を実測。
        # この汚染履歴はBC相手(ロールアウトの6/10)と自BCへのGRU入力をOODにする。
        # → 宛先別に2本持ち、各方策には自分宛のstreamだけを渡す。
        hist_by_side: dict[int, tuple[dict, ...]] = {
            root_me: tuple(history), 1 - root_me: (),
        }
        for _ in range(self.max_decisions):
            cur = obs.get("current") or {}
            result = int(cur.get("result", -1))
            if result >= 0:
                return 0.0 if result == 2 else (1.0 if result == root_me else -1.0)
            sel = obs.get("select")
            from_bot = False
            if sel is None:
                indices: list[int] = []  # 自動送り（_advanceと同じ規約）
            else:
                mover = int(cur.get("yourIndex", root_me))
                if mover == root_me:
                    indices = self._our_action(obs, hist_by_side[root_me])
                else:
                    self.opp_calls += 1
                    indices = None
                    if opp is not None:
                        try:
                            # wants_history=True の相手役（例: ミラー戦のBC,
                            # §8.8.13）は公開イベント履歴も受け取る。
                            # F11: 相手には**相手宛**のstreamを渡す
                            if getattr(opp, "wants_history", False):
                                indices = [int(i) for i in
                                           (opp(obs, hist_by_side[1 - root_me]) or [])]
                            else:
                                indices = [int(i) for i in (opp(obs) or [])]
                            from_bot = True
                        except Exception:
                            indices = None
                    if indices is None:
                        self.opp_fallbacks += 1
                        indices = self._minimal_action(sel)
            try:
                state = api.search_step(state.searchId, indices)
            except Exception:
                if not from_bot:
                    break  # 自側/フォールバック手でも進めない → 打ち切り
                # botの不正な手 → 最小合法手で1回だけ再試行
                self.opp_fallbacks += 1
                try:
                    state = api.search_step(
                        state.searchId, self._minimal_action(sel or {})
                    )
                except Exception:
                    break
            obs = asdict(state.observation)
            # F11: このobsの**宛先**のstreamにだけイベントを追加する
            dest = int((obs.get("current") or {}).get("yourIndex", root_me))
            hist_by_side[dest] = append_events(
                hist_by_side.get(dest, ()), obs.get("logs"), self.history_events)
        self.truncated += 1
        return 0.0  # 上限到達/進行不能 = 引き分け相当（件数はsanityで監視）
