"""H8-W2: BC/PPO blueprint + End-of-Turn 拒否権ゲート（VetoGatePolicy）。

背景（docs/MCTS探索ライン総括.md / PROGRESS.md 2026-07-25）:
- Dragapultは模倣ミス高感度（1%逸脱≈▲2.6pt）で、BC単体はL1 39.5%が構造的上限。
- H6/ランキング葉ラインの結論は「フル探索は増幅器であり、葉が完全でない限り
  良いprior(BC)をむしろ劣化させる」。一方で turn-end評価（途中盤面でモデルを
  呼ばず、BC greedyでターン終了まで進めた終了盤面のみ採点）は Gate-S1 53.3% で
  史上初めてBCを超えた実績がある。
- 本モジュールはその教訓を「推論時の拒否権(veto)」へ縮約する: **方策は原則
  blueprint top-1 をそのまま打ち、明白なブランダーのときだけ差し替える**。
  探索木は作らない（sim増・PW・Dirichletは全て封印）。

各意思決定点のアルゴリズム:
  1. blueprint（SoftDistillV3系 BC/PPO checkpoint）の上位k候補を取得
     （DeepNash式に prior >= p_floor_ratio * prior_top1 で足切り。既定 0.03）。
  2. 各候補について「その手を打った後、自ターン終了まで blueprint で決定的に
     プレイ」するロールアウト（既存 turn_rollout / turn_puct._bc_completion_value
     と同一機構。決定化は DeckBelief を共有し、全候補で同じ決定化を使う=CRN）。
  3. ターン末盤面（相手手番開始点）を価値関数で採点し root視点へ符号反転。
     価値源のOODバイアスは兄弟候補間で共通なので差分では概ね相殺される
     （絶対値でなく順位だけを使う、がランキング葉ラインと同じ設計原理）。
  4. 既定は top-1。V(best_alt) − V(top1) > delta のときだけ差し替え。
  5. リーサル: ロールアウトが全決定化で自ターン内勝利終局した候補は delta 不問で
     最優先（top-1がリーサルならそのまま）。

時間予算: 1決定の壁時計上限 time_cap_s。obs["remainingOverageTime"] があれば
router.py と同じ規約（floorを残し、以後の分岐点 overage_split 回分へ等分）で
上限をさらに絞る。上限を下回る余裕が無ければゲートせず top-1 即返し。

互換性: SoftDistillPolicy 互換（reset() / __call__(obs)->list[int]）。非ゲート時の
返り値は SoftDistillPolicy と同一規則（count argmax → logit top-k）で計算するため、
ゲートが動かない決定では BC 単体評価と完全に一致する（逸脱を作らない）。

TODO(リーサル): 静的リーサル判定（mcts_expert/phase.py の _can_win_with_attack）は
ダメージ修正・ベンチ狙撃を扱えないため強制打ちには未統合。現状はロールアウトの
実終局（シミュレータ計算＝弱点/修正込み）だけをリーサル判定に使う。多段コイン
効果は n_det 本の全勝要求で部分的にしか担保されない。
"""
from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, ClassVar

import torch

from ..envs import sdk_adapter
from ..mcts_expert.actions import generate_actions
from ..mcts_expert.belief import DeckBelief
from ..mcts_expert.catalog import DeckCatalog
from ..mcts_expert.evaluator import PolicyOutput, V3Evaluator
from ..mcts_expert.history import PublicHistory, append_events
from . import features as V3
from .model import collate_v3, load_checkpoint

ValueFn = Callable[[dict, tuple[dict, ...]], float]

_NEG = -1e9


# ---------------------------------------------------------------------------
# 価値源ファクトリ
# ---------------------------------------------------------------------------

def make_v3_value_fn(ckpt: str, device: str = "cpu") -> ValueFn:
    """SoftDistillV3系checkpoint（BC/PPO共通フォーマット）の公開value_headを
    葉評価器 v(obs, history) -> [-1, 1] にする。

    返り値は obs["current"]["yourIndex"]（acting player）視点。呼び出し側が
    root視点へ符号調整する（make_rank_value_fn / make_veot_value_fn と同一規約）。
    特権Critic（payload["critic"]）は相手手札が必要なため推論では使わない。
    """
    net, _ = load_checkpoint(ckpt, device)

    @torch.no_grad()
    def value(obs: dict, history: tuple[dict, ...]) -> float:
        me = int(obs["current"]["yourIndex"])
        enc_hist = V3.encode_history(list(history), me)
        sample = V3.encode_observation_v3(obs, enc_hist)
        batch = collate_v3([sample], device)
        state = net.state_embed(batch)
        raw = net.value_head(state).squeeze(-1)
        v = net._value_from_raw(raw).clamp(-1.0, 1.0)
        return float(v.item())

    return value


def build_value_fn(source: str, ckpt: str, device: str = "cpu") -> ValueFn:
    """価値源を名前で選択して ValueFn を構築する。

    - "v3"  : SoftDistillV3 の value_head（BC/PPO checkpoint。Dragapultの既定）
    - "rank": ランキング葉 leaf_rank（§8.8.13。Alakazamは leaf_rank_v1.pt が実在）
    - "veot": End-of-Turn 勝率メーター（§8.8.9）
    """
    if source == "v3":
        return make_v3_value_fn(ckpt, device)
    if source == "rank":
        from ..mcts_expert.turn_rollout import make_rank_value_fn
        return make_rank_value_fn(ckpt, device=device)
    if source == "veot":
        from ..mcts_expert.turn_rollout import make_veot_value_fn
        return make_veot_value_fn(ckpt, device=device)
    raise ValueError(f"unknown value source: {source!r} (v3/rank/veot)")


# ---------------------------------------------------------------------------
# 介入統計
# ---------------------------------------------------------------------------

@dataclass
class GateStats:
    """介入統計。reset()では消えない（試合を跨いで累積）。"""

    decisions: int = 0            # select付き決定の総数
    fast_single: int = 0          # 候補が実質1つ（1択/強制/足切り後1本）
    fast_early: int = 0           # 序盤スキップ（turn < early_bc_turns）
    fast_time: int = 0            # 時間バンク不足でスキップ
    gated: int = 0                # ロールアウト比較を実施した決定数
    interventions: int = 0        # top-1を差し替えた回数（lethal含む）
    lethal_overrides: int = 0     # リーサル即選択（delta不問）
    shadow_interventions: int = 0 # shadow時: 差し替え「していたはず」の回数
    rollouts: int = 0             # 完了ロールアウト本数
    rollout_errors: int = 0       # 決定化/ロールアウト失敗数
    time_cap_hits: int = 0        # 時間上限による候補評価の打ち切り回数
    total_time_s: float = 0.0     # 全決定の消費壁時計合計
    gated_time_s: float = 0.0     # ゲート実施決定の消費壁時計合計
    max_decision_time_s: float = 0.0
    gap_sum: float = 0.0          # gated決定での V(best_alt)-V(top1) 合計
    gap_count: int = 0
    gaps: list[float] = field(default_factory=list)              # δ校正用（上限付き）
    intervention_gaps: list[float] = field(default_factory=list)  # 介入時のgap

    GAP_RESERVOIR: ClassVar[int] = 20000

    def record_gap(self, gap: float) -> None:
        self.gap_sum += gap
        self.gap_count += 1
        if len(self.gaps) < self.GAP_RESERVOIR:
            self.gaps.append(float(gap))

    def as_dict(self) -> dict:
        d = max(self.decisions, 1)
        out = {
            "decisions": self.decisions,
            "fast_single": self.fast_single,
            "fast_early": self.fast_early,
            "fast_time": self.fast_time,
            "gated": self.gated,
            "gate_rate": self.gated / d,
            "interventions": self.interventions,
            "intervention_rate": self.interventions / d,
            "lethal_overrides": self.lethal_overrides,
            "shadow_interventions": self.shadow_interventions,
            "rollouts": self.rollouts,
            "rollout_errors": self.rollout_errors,
            "time_cap_hits": self.time_cap_hits,
            "total_time_s": self.total_time_s,
            "mean_time_per_decision_s": self.total_time_s / d,
            "gated_time_s": self.gated_time_s,
            "mean_time_per_gated_s": self.gated_time_s / max(self.gated, 1),
            "max_decision_time_s": self.max_decision_time_s,
            "gap_mean": self.gap_sum / max(self.gap_count, 1),
            "gap_count": self.gap_count,
            "intervention_gaps": list(self.intervention_gaps),
        }
        if self.gaps:
            qs = statistics.quantiles(self.gaps, n=100, method="inclusive") \
                if len(self.gaps) >= 2 else [self.gaps[0]] * 99
            out["gap_p50"] = qs[49]
            out["gap_p90"] = qs[89]
            out["gap_p99"] = qs[98]
            out["gap_max"] = max(self.gaps)
        return out

    _SCALARS = (
        "decisions", "fast_single", "fast_early", "fast_time", "gated",
        "interventions", "lethal_overrides", "shadow_interventions",
        "rollouts", "rollout_errors", "time_cap_hits",
        "total_time_s", "gated_time_s", "max_decision_time_s",
        "gap_sum", "gap_count",
    )

    def scalar_snapshot(self) -> dict[str, float]:
        """並列ワーカでの試合単位デルタ集計用（gaps系はlen()で別途スライス）。"""
        return {k: getattr(self, k) for k in self._SCALARS}


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------

class VetoGatePolicy:
    """blueprint top-1 に「ターン末価値による拒否権」を付けた推論方策。

    SoftDistillPolicy 互換インターフェイス（reset() / __call__(obs)->list[int]）。
    統計（stats）は reset() では消えない: 評価側は相手ごとに本クラスを作り直すか
    reset_stats() を呼ぶこと。

    Args:
        blueprint: SoftDistillV3系checkpointパス、または構築済み V3Evaluator。
        our_deck: 自デッキ60枚のcardId列（決定化に必須）。
        value_fn: 構築済み ValueFn（省略時は value_source/value_ckpt から構築）。
        value_source: "v3" | "rank" | "veot"（build_value_fn 参照）。
        value_ckpt: 価値源checkpoint。省略時は blueprint と同一パス（v3のみ可）。
        catalog: 相手デッキカタログyaml（決定化の相手側ゾーン充填に使用）。
        k: blueprint上位候補数（top-1含む）。
        p_floor_ratio: prior足切り（prior >= p_floor_ratio * prior_top1）。
        delta: 差し替え閾値。価値スケールは[-1,1]（=2·勝率-1）なので
               「勝率差5pt」相当は delta=0.10。
        n_det: 決定化本数（全候補で共有=CRN）。
        time_cap_s: 1決定の壁時計上限。超過時は未評価候補を捨てtop-1優先。
        min_gate_time_s: 実効上限がこれ未満ならゲート自体をスキップ。
        overage_floor_s / overage_split: remainingOverageTime がある場合、
               spendable=(remaining−floor) を split 回分に等分して上限に採用
               （mcts_expert/router.py と同じ規約）。
        early_bc_turns: このターン未満はゲートせずblueprintに委ねる（0=全ターン）。
        shadow: Trueなら介入せずtop-1を打ち続け、介入「していたはず」の統計のみ
               収集する（δ校正用: 1回の実走でgap分布と介入率カーブが得られる）。
    """

    def __init__(
        self,
        blueprint: str | V3Evaluator,
        our_deck: list[int],
        value_fn: ValueFn | None = None,
        value_source: str = "v3",
        value_ckpt: str | None = None,
        catalog: str = "configs/meta_decks.yaml",
        k: int = 3,
        p_floor_ratio: float = 0.03,
        delta: float = 0.10,
        n_det: int = 2,
        time_cap_s: float = 3.0,
        min_gate_time_s: float = 0.3,
        overage_floor_s: float = 60.0,
        overage_split: float = 8.0,
        early_bc_turns: int = 0,
        max_rollout_steps: int = 48,
        pool_cap: int = 20,
        history_events: int = 96,
        device: str = "cpu",
        seed: int = 42,
        shadow: bool = False,
    ) -> None:
        if isinstance(blueprint, V3Evaluator):
            self.policy_eval = blueprint
            blueprint_path = None
        else:
            blueprint_path = str(blueprint)
            self.policy_eval = V3Evaluator(blueprint_path, device=device)
        if value_fn is None:
            ckpt = value_ckpt or blueprint_path
            if ckpt is None:
                raise ValueError(
                    "value_fn 省略時は value_ckpt か blueprintパスが必要"
                )
            value_fn = build_value_fn(value_source, ckpt, device)
        self.value_fn = value_fn
        self.belief = DeckBelief(DeckCatalog.from_yaml(catalog), seed=seed)
        self.our_deck = list(our_deck)
        self.k = int(k)
        self.p_floor_ratio = float(p_floor_ratio)
        self.delta = float(delta)
        self.n_det = max(1, int(n_det))
        self.time_cap_s = float(time_cap_s)
        self.min_gate_time_s = float(min_gate_time_s)
        self.overage_floor_s = float(overage_floor_s)
        self.overage_split = float(overage_split)
        self.early_bc_turns = int(early_bc_turns)
        self.max_rollout_steps = int(max_rollout_steps)
        self.pool_cap = int(pool_cap)
        self.history_events = int(history_events)
        self.shadow = bool(shadow)
        self.hist = PublicHistory(max_events=history_events)
        self.stats = GateStats()

    # --- ライフサイクル --------------------------------------------------

    def reset(self) -> None:
        """試合単位の内部状態のみ初期化（統計は累積のまま）。"""
        self.hist.reset()
        self.belief.reset()

    def reset_stats(self) -> None:
        self.stats = GateStats()

    # --- blueprint（SoftDistillPolicyと同一規則） -------------------------

    @staticmethod
    def _blueprint_action(sel: dict, pol: PolicyOutput) -> list[int]:
        """非ゲート時の返り値を SoftDistillPolicy と完全一致させる。

        count argmax → logit top-k（model.py SoftDistillPolicy.__call__ と同じ
        torch演算で再現。Dragapultは1%逸脱≈▲2.6ptのため、ゲートが動かない決定で
        blueprint単体評価との差を一切作らない）。
        """
        n = len(sel["option"])
        lo = max(0, int(sel["minCount"]))
        hi = min(int(sel["maxCount"]), n, V3.MAX_SELECT_COUNT)
        count_logits = torch.tensor(pol.count_logits)
        count_mask = torch.zeros_like(count_logits, dtype=torch.bool)
        count_mask[lo:hi + 1] = True
        k = int(count_logits.masked_fill(~count_mask, _NEG).argmax().item())
        if k <= 0:
            return []
        logits = torch.tensor(pol.candidate_logits[:n])
        return logits.topk(k=k, largest=True, sorted=True).indices.tolist()

    # --- 候補生成 ---------------------------------------------------------

    def _candidates(
        self, obs: dict, pol: PolicyOutput, blueprint: list[int]
    ) -> list[tuple[int, ...]]:
        """blueprint + prior足切りを通過した代替候補（合計 <= k、prior降順）。"""
        bp = tuple(sorted(blueprint))
        acts = generate_actions(
            obs, pol, max_actions=self.k, pool_cap=self.pool_cap
        )
        out = [bp]
        if not acts:
            return out
        p_top = max(a.prior for a in acts)
        floor = self.p_floor_ratio * p_top
        for a in acts:
            key = tuple(sorted(a.indices))
            if key == bp or a.prior < floor:
                continue
            out.append(key)
            if len(out) >= self.k:
                break
        return out

    # --- 時間予算 ---------------------------------------------------------

    def _effective_time_cap(self, obs: dict) -> float:
        cap = self.time_cap_s
        remaining = obs.get("remainingOverageTime")
        if remaining is None:
            return cap
        spendable = max(0.0, float(remaining) - self.overage_floor_s)
        return min(cap, spendable / max(self.overage_split, 1.0))

    # --- ロールアウト（turn_rollout._rollout_value と同一機構） -----------

    def _rollout_leaf_value(
        self,
        api: Any,
        obs: dict,
        history: tuple[dict, ...],
        determination: Any,
        first_action: tuple[int, ...],
        root_me: int,
        start_turn: int,
    ) -> tuple[float, bool]:
        """first_actionを固定→blueprint greedyでターン終了まで進め、ターン末盤面の
        価値（root視点）と「自ターン内勝利終局か」を返す。

        葉=最初の相手手番決定点（turn-end評価。途中盤面ではモデルを呼ばない=OOD封じ）。
        価値源は yourIndex視点なので相手手番の葉では符号反転する。
        """
        state = None
        try:
            root_observation = api.to_observation_class(obs)
            state = api.search_begin(
                root_observation, **determination.search_kwargs()
            )
            # 注意: search_step は関数的（渡した searchId の状態から分岐した
            # 「新しい状態」を返す）。カーソル st を毎回差し替えて前進させる
            # （turn_puct._bc_completion_value / GameRolloutLeaf と同じ規約。
            # root の searchId を使い回すと毎回rootから分岐して盤面がズレる）。
            st = api.search_step(state.searchId, list(first_action))
            cur = asdict(st.observation)
            hist = append_events(history, cur.get("logs"), self.history_events)
            for _ in range(self.max_rollout_steps):
                c = cur.get("current") or {}
                result = int(c.get("result", -1))
                if result >= 0:
                    if result == 2:
                        return 0.0, False
                    if result == root_me:
                        return 1.0, True  # 自ターン内リーサル成立
                    return -1.0, False
                sel = cur.get("select")
                if sel is None:
                    st = api.search_step(st.searchId, [])
                    cur = asdict(st.observation)
                    hist = append_events(
                        hist, cur.get("logs"), self.history_events
                    )
                    continue
                actor = int(c["yourIndex"])
                turn = int(c.get("turn", start_turn))
                if actor != root_me or turn != start_turn:
                    v = self.value_fn(cur, hist)
                    return (v if actor == root_me else -v), False
                pol = self.policy_eval.evaluate(cur, hist)
                acts = generate_actions(cur, pol, max_actions=1)
                idx = list(acts[0].indices) if acts else []
                st = api.search_step(st.searchId, idx)
                cur = asdict(st.observation)
                hist = append_events(hist, cur.get("logs"), self.history_events)
            # 決定数上限到達: 現盤面をそのまま評価（安全側）
            actor = int((cur.get("current") or {}).get("yourIndex", root_me))
            v = self.value_fn(cur, hist)
            return (v if actor == root_me else -v), False
        finally:
            if state is not None:
                api.search_end()

    # --- ゲート本体 ---------------------------------------------------------

    def _gate(
        self,
        obs: dict,
        history: tuple[dict, ...],
        me: int,
        turn: int,
        blueprint: list[int],
        candidates: list[tuple[int, ...]],
        t0: float,
        cap: float,
    ) -> list[int]:
        deadline = t0 + cap
        api, _ = sdk_adapter.load_sdk()
        # CRN: 決定化を先にn_det本サンプルし全候補で共有（兄弟比較の分散を削減）
        dets: list[Any] = []
        for _ in range(self.n_det):
            try:
                dets.append(
                    self.belief.sample_determinization(obs, me, self.our_deck)
                )
            except Exception:
                self.stats.rollout_errors += 1
        if not dets:
            return blueprint
        self.stats.gated += 1

        bp = tuple(sorted(blueprint))
        # (candidate, mean_value, all_win)。candidates[0]は常にblueprint。
        results: list[tuple[tuple[int, ...], float, bool]] = []
        for ci, cand in enumerate(candidates):
            if ci > 0 and time.perf_counter() >= deadline:
                self.stats.time_cap_hits += 1
                break
            values: list[float] = []
            all_win = True
            failed = False
            for det in dets:
                try:
                    v, win = self._rollout_leaf_value(
                        api, obs, history, det, cand, me, turn
                    )
                except Exception:
                    self.stats.rollout_errors += 1
                    failed = True
                    break
                self.stats.rollouts += 1
                values.append(v)
                all_win = all_win and win
            if failed or len(values) < len(dets):
                if ci == 0:
                    return blueprint  # 基準(top-1)が測れない → 介入しない
                continue  # 不完全な代替候補はCRN比較から除外
            results.append((cand, statistics.fmean(values), all_win))

        if not results or results[0][0] != bp:
            return blueprint
        _, v_top, top_lethal = results[0]
        if top_lethal:
            return blueprint  # top-1自身がリーサル → そのまま
        if len(results) < 2:
            return blueprint

        # リーサル候補（全決定化で自ターン内勝利）はdelta不問で最優先
        lethal = [r for r in results[1:] if r[2]]
        if lethal:
            best = max(lethal, key=lambda r: r[1])
            self.stats.record_gap(best[1] - v_top)
            if self.shadow:
                self.stats.shadow_interventions += 1
                return blueprint
            self.stats.interventions += 1
            self.stats.lethal_overrides += 1
            self.stats.intervention_gaps.append(float(best[1] - v_top))
            return list(best[0])

        best = max(results[1:], key=lambda r: r[1])
        gap = best[1] - v_top
        self.stats.record_gap(gap)
        if gap > self.delta:
            if self.shadow:
                self.stats.shadow_interventions += 1
                return blueprint
            self.stats.interventions += 1
            self.stats.intervention_gaps.append(float(gap))
            return list(best[0])
        return blueprint

    # --- Policyインターフェイス ------------------------------------------

    def __call__(self, obs: dict) -> list[int]:
        sel = obs.get("select")
        if sel is None:
            return []
        t0 = time.perf_counter()
        history = self.hist.observe(obs)
        me = int(obs["current"]["yourIndex"])
        try:
            self.belief.update(obs, me)
        except Exception:
            pass
        self.stats.decisions += 1
        pol = self.policy_eval.evaluate(obs, history)
        blueprint = self._blueprint_action(sel, pol)
        turn = int(obs["current"].get("turn", 0))
        n = len(sel.get("option") or [])

        action = blueprint
        gated = False
        if n <= 1 or int(sel.get("maxCount", 0)) < 1:
            self.stats.fast_single += 1
        elif turn < self.early_bc_turns:
            self.stats.fast_early += 1
        else:
            cap = self._effective_time_cap(obs)
            if cap < self.min_gate_time_s:
                self.stats.fast_time += 1
            else:
                candidates = self._candidates(obs, pol, blueprint)
                if len(candidates) <= 1:
                    self.stats.fast_single += 1
                else:
                    gated = True
                    action = self._gate(
                        obs, history, me, turn, blueprint, candidates, t0, cap
                    )

        dt = time.perf_counter() - t0
        self.stats.total_time_s += dt
        self.stats.max_decision_time_s = max(self.stats.max_decision_time_s, dt)
        if gated:
            self.stats.gated_time_s += dt
        return action
