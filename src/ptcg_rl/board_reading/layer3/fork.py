"""決定点でフォークし、教師の上位候補それぞれの**実測勝率**を得る。

方式（なぜこの形か）
--------------------
ボスゲートPPOは終端±1報酬を1試合1スカラーでしか受け取れず、8,100ペアで
-0.35pt(p=0.247)＝効果なしに終わった。本モジュールはその置き換えで、
**1決定あたり k 候補 × m プレイアウトの密な信号**を作る。

    Q^π(s,a) ≈ 「a を1手だけ強制 → 以降は両席とも既定方策 π」の実測勝率

π（自分側）は教師ルールベースそのもの。よって Q(s,a) > Q(s,π(s)) が有意な決定は、
方策改善定理により「教師より良い手」を指す。探索は**学習時のみ**で推論時には
無いので、H6 で問題になった葉のOOD（学習した価値関数を未知盤面で評価する）は
構造的に起こらない。

なぜ実エンジンの分岐ではなく探索サンドボックスか
------------------------------------------------
`engine_seeded` は「同一 (seed, デッキ, 行動列) ⇒ 完全同一の試合」。つまり実
エンジンで1手変えると**候補ごとに1本の決定的な試合**しか得られず、m 本の
プレイアウトも共通乱数も作れない（分岐後は乱数消費がずれるので、候補間の比較は
むしろ**反**共通乱数になる）。SDK の探索API（`search_begin`/`search_step`）は
隠れゾーンを決定化した上で同じ盤面から何度でも枝を伸ばせるので、

  - プレイアウト番号 j ごとに `search_begin` を1回（＝隠れ情報の1決定化）
  - その中で k 候補すべてを打ち分ける ⇒ **同じ隠れ状態での対比＝共通乱数**

が成立する。決定化は「その時点の自分の情報集合」に対する事後分布からの標本
なので、平均した Q は情報集合上の Q（＝意思決定として正しい量）になる。

既知の限界（隠さず記録する）
----------------------------
- 決定化は真の60枚リスト（両デッキ）を使う**特権情報**。オフラインのラベル生成
  にだけ使い、推論には一切持ち込まない（§8.8.12 の宣言と同じ扱い）。
- プレイアウト中の相手役は**新規インスタンスを毎回 reset して**使う。試合途中の
  相手の簿記（BCの履歴・ルールベースの pre_turn 等）は引き継がれないため、
  相手の打ち回しは本物よりわずかに素になる。ただし k 候補すべてに同一条件で
  効くので、候補間の**比較**にはバイアスを与えない。
- 自分側（教師）の簿記はキャリア対局から写して復元するので、こちらは本物と同じ。
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from . import teacher_state as TS

WIN, DRAW, LOSS = 1, 0, -1


@dataclass
class CandidateOutcome:
    """1候補の結果。`outcomes[j]` はプレイアウト番号 j の結果（欠測は None）。

    **添字 j を保つのが肝**。同じ j は同じ決定化＝共通乱数なので、候補間の差は
    `outcomes_A[j] - outcomes_B[j]` の**対応のある差**として読める。詰めて格納すると
    この対応が壊れる（欠測が候補ごとに違う位置で起きるため）。
    """
    rank: int                    # 教師スコア順位（0 = 教師の実選択）
    action: list[int]
    score: float                 # 教師スコア
    outcomes: list[int | None] = field(default_factory=list)
    truncated: int = 0
    errors: int = 0

    def valid(self) -> list[int]:
        return [o for o in self.outcomes if o is not None]

    @property
    def n(self) -> int:
        return len(self.valid())

    @property
    def wins(self) -> int:
        return sum(1 for o in self.outcomes if o == WIN)

    @property
    def draws(self) -> int:
        return sum(1 for o in self.outcomes if o == DRAW)

    def winrate(self) -> float:
        """引き分けを 0.5 と数えた勝率（競技の µ 評価と同じ扱い）。"""
        v = self.valid()
        if not v:
            return float("nan")
        return sum((o + 1) / 2 for o in v) / len(v)


@dataclass
class ForkStats:
    forks: int = 0
    det_failures: int = 0
    begin_failures: int = 0
    playouts: int = 0
    truncated: int = 0
    step_errors: int = 0
    opp_fallbacks: int = 0
    # --- 根の不変条件（ここが崩れるとラベルは全部無意味になる） ---
    root_checked: int = 0
    root_select_mismatch: int = 0    # サンドボックスの根が同じ決定を指していない
    root_teacher_mismatch: int = 0   # 簿記を復元した教師が同じ判断をしない


def candidate_actions(view, k: int) -> list[tuple[int, list[int], float]]:
    """教師スコアの上位 k 候補を「Δが実際に到達できる行動」として並べる。

    残差方策の推論は `k' = teacher_count` を固定したうえで
    `topk_stable(alpha*t_norm + Δ, k')` を採る。したがって Δ が動かせるのは
    **どの k' 個を上位に置くか**だけである。ここでは k'==1 の決定
    （MAIN はすべて minCount=maxCount=1）に限定し、候補 = 上位 k 個の単一選択とする。
    k'>=2 の決定は今回のラベル対象外（`select.is_labelable` が弾く）。
    """
    order = TS.stable_rank(view.scores)
    out: list[tuple[int, list[int], float]] = []
    for r, idx in enumerate(order[:k]):
        out.append((r, [idx], float(view.scores[idx])))
    return out


def sample_determinization(obs: dict, me: int, my_deck: list[int],
                           opp_deck: list[int], rng: random.Random):
    """真の60枚リストから隠れゾーンを1通りサンプルする（`mcts_expert.belief` を再利用）。"""
    from ...mcts_expert.belief import Determinization, _sample_hidden_zones

    y_deck, y_prize, _, _ = _sample_hidden_zones(
        obs, me, list(my_deck), rng, include_hand=False, include_active=False)
    o_deck, o_prize, o_hand, o_active = _sample_hidden_zones(
        obs, 1 - me, list(opp_deck), rng, include_hand=True, include_active=True)
    return Determinization(
        variant_name="true_decklist", archetype="known",
        your_deck=tuple(y_deck), your_prize=tuple(y_prize),
        opponent_deck=tuple(o_deck), opponent_prize=tuple(o_prize),
        opponent_hand=tuple(o_hand), opponent_active=tuple(o_active))


def carry_opponent_state(src, dst) -> bool:
    """キャリア対局の相手インスタンスの試合内状態を、プレイアウト用へ写す。

    プレイアウトは試合の途中から始まるので、相手役を素の状態で使うと本物より
    弱い（BCは履歴GRUが空・ルールベースは前ターン簿記が空）。全候補に同一条件で
    効くので候補間の**比較**は歪まないが、Q の絶対値は自分に甘くなる。
    写せるものは写しておく。

    - BC相手（`SoftDistillPolicy`）: `history`（公開ログのトラッカ）を deepcopy。これは厳密
    - ルールベース相手: 状態はローダの closure 内モジュールにあり、外から届かない。
      写せないので `reset()` に任せる（`rule_based_opponents._RESET_VARS` の既定値）

    戻り値は「写せたか」。写せた/写せないの内訳は生成レポートに記録する。
    """
    import copy
    if hasattr(src, "history") and hasattr(dst, "history"):
        dst.history = copy.deepcopy(src.history)
        return True
    return False


def _minimal_action(sel: dict) -> list[int]:
    mn = max(0, int(sel.get("minCount", 0)))
    n = len(sel.get("option") or [])
    return list(range(min(mn, n)))


def _check_root(api, root, view, rollout_teacher, snap: dict,
                st: ForkStats) -> None:
    """フォークした根が「本当に同じ決定」かを、決定ごとに1度だけ検査する。

    ここを検査しないと2つの静かな破綻を見逃す。

    1. `search_begin` が返す根の select が元の決定と別物なら、強制した index は
       別の意味を持つ。ラベルは全部でたらめになるが、例外は1つも出ない
    2. 簿記を復元した教師がサンドボックスの根で別の判断をするなら、
       「教師をそのまま延長した」という前提が崩れる（＝Q^π の π が別物）

    どちらも件数を stats に積み、生成レポートで 0 であることを示す。
    """
    from dataclasses import asdict as _asdict
    st.root_checked += 1
    robs = _asdict(root.observation)
    rsel = robs.get("select") or {}
    osel = view.obs.get("select") or {}
    if (len(rsel.get("option") or []) != len(osel.get("option") or [])
            or int(rsel.get("context", -1)) != int(osel.get("context", -2))
            or int(rsel.get("minCount", -1)) != int(osel.get("minCount", -2))
            or int(rsel.get("maxCount", -1)) != int(osel.get("maxCount", -2))
            or int((robs.get("current") or {}).get("yourIndex", -1))
            != int((view.obs.get("current") or {}).get("yourIndex", -2))):
        st.root_select_mismatch += 1
        return
    TS.restore(rollout_teacher, snap)
    try:
        chosen = [int(i) for i in rollout_teacher.agent(robs)]
        scores = [float(s) for s in rollout_teacher.last_option_scores]
    except Exception:                                           # noqa: BLE001
        st.root_teacher_mismatch += 1
        return
    if chosen != list(view.chosen) or scores != list(view.scores):
        st.root_teacher_mismatch += 1


def _reset_seats(rollout_teacher, snap: dict, opp, carrier_opp) -> None:
    """プレイアウト開始前に両席の試合内状態を揃える。

    **すべての候補・すべてのプレイアウトでここを必ず通す**こと。ここを通さないと
    直前のプレイアウトの簿記が次へ漏れ、候補間の比較が「実行順」に依存する
    （先に回した候補が有利/不利になる）。共通乱数の相殺構造が壊れる箇所はここ。
    """
    TS.restore(rollout_teacher, snap)
    if hasattr(opp, "reset"):
        opp.reset()
    if carrier_opp is not None:
        carry_opponent_state(carrier_opp, opp)


def playout(api, state, root_me: int, teacher_mod, opp_policy,
            max_decisions: int, stats: ForkStats,
            release: bool = True, root_id: int | None = None) -> int | None:
    """サンドボックス内で終局まで打ち切る。root視点の +1/0/-1、打ち切りは None。

    自分側は `teacher_mod`（簿記を復元済みの教師インスタンス）、相手側は
    `opp_policy`（このフォーク専用のインスタンス・呼び出し前に reset 済み）。
    """
    obs = asdict(state.observation)
    prev_id = state.searchId
    for _ in range(max_decisions):
        cur = obs.get("current") or {}
        result = int(cur.get("result", -1))
        if result >= 0:
            return DRAW if result == 2 else (WIN if result == root_me else LOSS)
        sel = obs.get("select")
        from_opp = False
        if sel is None:
            idx: list[int] = []
        elif int(cur.get("yourIndex", root_me)) == root_me:
            idx = [int(i) for i in teacher_mod.agent(obs)]
        else:
            from_opp = True
            try:
                idx = [int(i) for i in (opp_policy(obs) or [])]
            except Exception:                                   # noqa: BLE001
                stats.opp_fallbacks += 1
                idx = _minimal_action(sel)
        try:
            state = api.search_step(state.searchId, idx)
        except Exception:                                       # noqa: BLE001
            if not from_opp:
                stats.step_errors += 1
                return None
            stats.opp_fallbacks += 1
            try:
                state = api.search_step(state.searchId, _minimal_action(sel or {}))
            except Exception:                                   # noqa: BLE001
                stats.step_errors += 1
                return None
        if release and prev_id != root_id:
            try:
                api.search_release(prev_id)
            except Exception:                                   # noqa: BLE001
                pass
        prev_id = state.searchId
        obs = asdict(state.observation)
    stats.truncated += 1
    return None


def label_decision(
    view,
    my_deck: list[int],
    opp_deck: list[int],
    rollout_teacher,
    opp_factory: Callable[[], Any],
    k: int = 4,
    m: int = 32,
    seed: int = 0,
    max_decisions: int = 600,
    stats: ForkStats | None = None,
    selfcheck: int = 0,
    carrier_opp=None,
    cands: list[tuple[int, list[int], float]] | None = None,
) -> dict | None:
    """1決定を k候補 × mプレイアウト でラベル化する。

    共通乱数の設計: プレイアウト番号 j ごとに決定化を1回引き（seed は
    `seed + j` のみで決まる＝決定をまたいでも再現可能）、その1つの
    `search_begin` セッションの中で k 候補すべてを打ち分ける。

    `cands` を渡すと**候補を明示指定**できる（既定は従来どおり教師スコア上位k）。
    段2（逃げの正解付け・2026-08-12）で追加: 逃げの選択肢は教師スコアで上位4の
    外にあることが多く、`candidate_actions` では拾えない。**Δが届くか**とは別に
    **そもそも逃げが得か**を測る必要があるため、順位に関わらず打ち分ける口を開けた。
    形式は `candidate_actions` と同じ `[(rank, action, score), ...]`。
    """
    from ...envs import sdk_adapter
    api, _ = sdk_adapter.load_sdk()

    st = stats if stats is not None else ForkStats()
    if cands is None:
        cands = candidate_actions(view, k)
    if len(cands) < 2:
        return None
    outs = [CandidateOutcome(rank=r, action=a, score=s, outcomes=[None] * m)
            for r, a, s in cands]

    snap = TS.snapshot(view.teacher)
    opp = opp_factory()
    me = int(view.obs["current"]["yourIndex"])
    # 自己検査: 同一決定化・同一候補（順位0＝教師の実選択）でプレイアウトを2度打ち、
    # 結果が一致するか。サンドボックス内の残余乱数（試合中シャッフル）の量を
    # 生成中ずっと監視する計測口。一致率が1.0なら m 本の独立性は決定化だけから来る。
    sc_same, sc_total = 0, 0

    for j in range(m):
        rng = random.Random(seed + j)
        try:
            det = sample_determinization(view.obs, me, my_deck, opp_deck, rng)
        except Exception:                                       # noqa: BLE001
            st.det_failures += 1
            continue
        root = None
        try:
            root = api.search_begin(api.to_observation_class(view.obs),
                                    **det.search_kwargs())
        except Exception:                                       # noqa: BLE001
            st.begin_failures += 1
            try:
                api.search_end()
            except Exception:                                   # noqa: BLE001
                pass
            continue
        st.forks += 1
        try:
            if j == 0:
                _check_root(api, root, view, rollout_teacher, snap, st)
            for out in outs:
                try:
                    child = api.search_step(root.searchId, out.action)
                except Exception:                               # noqa: BLE001
                    out.errors += 1
                    st.step_errors += 1
                    continue
                _reset_seats(rollout_teacher, snap, opp, carrier_opp)
                st.playouts += 1
                r = playout(api, child, me, rollout_teacher, opp,
                            max_decisions, st, root_id=root.searchId)
                if r is None:
                    out.truncated += 1
                else:
                    out.outcomes[j] = int(r)
                if out.rank == 0 and j < selfcheck:
                    try:
                        again = api.search_step(root.searchId, out.action)
                    except Exception:                           # noqa: BLE001
                        again = None
                    if again is not None:
                        _reset_seats(rollout_teacher, snap, opp, carrier_opp)
                        r2 = playout(api, again, me, rollout_teacher, opp,
                                     max_decisions, st, root_id=root.searchId)
                        sc_total += 1
                        sc_same += int(r2 == r)
        finally:
            try:
                api.search_end()
            except Exception:                                   # noqa: BLE001
                pass

    return {
        "candidates": outs,
        "n_playouts_requested": m,
        "k": k,
        "selfcheck_same": sc_same,
        "selfcheck_total": sc_total,
    }


# ---------------------------------------------------------------- EVPI

def evpi_decision(
    view,
    my_deck: list[int],
    opp_deck: list[int],
    rollout_teacher,
    opp_factory,
    k: int = 4,
    n_hands: int = 8,
    rollouts_per_hand: int = 8,
    seed: int = 0,
    max_decisions: int = 600,
    stats: ForkStats | None = None,
    carrier_opp=None,
) -> dict | None:
    """**読みの価値（EVPI）**を測るための、手札を固定した条件付き Q。

    通常のラベル生成は決定化を1本ずつ引いて平均するので、隠れ情報が
    ならされて「読み」が構造的に効かない量になる。ここでは逆に
    **手札 h を固定したまま r 本打つ**ことで Q(c|h) を作り、

        EVPI = E_h[max_c Q(c|h)] − max_c E_h[Q(c|h)]

    ＝「手札が見えていれば h ごとに最善を選べる」対「公開情報だけで1手に
    決め打つしかない」の差を測れるようにする。search_begin は相手手札を
    明示指定できる（実測: 成功3/失敗0）ので棄却サンプリングは要らない。

    返す `outcomes[h][rank]` は長さ r のリスト（欠測は None）。
    h ごとに偶数/奇数で割って交差適合できるよう、添字 r を保つ。
    """
    from ...envs import sdk_adapter
    api, _ = sdk_adapter.load_sdk()

    st = stats if stats is not None else ForkStats()
    cands = candidate_actions(view, k)
    if len(cands) < 2:
        return None
    snap = TS.snapshot(view.teacher)
    opp = opp_factory()
    me = int(view.obs["current"]["yourIndex"])

    # outcomes[h][rank] = [r本の結果]
    outcomes: list[dict[int, list[int | None]]] = []
    for h in range(n_hands):
        rng = random.Random(seed * 7919 + h)
        try:
            det = sample_determinization(view.obs, me, my_deck, opp_deck, rng)
        except Exception:                                       # noqa: BLE001
            st.det_failures += 1
            outcomes.append({})
            continue
        root = None
        try:
            root = api.search_begin(api.to_observation_class(view.obs),
                                    **det.search_kwargs())
        except Exception:                                       # noqa: BLE001
            st.begin_failures += 1
            try:
                api.search_end()
            except Exception:                                   # noqa: BLE001
                pass
            outcomes.append({})
            continue
        st.forks += 1
        if h == 0:
            # 通常ラベル生成と同じ根の不変条件検査。EVPI 側でも同じ担保を置く
            # （根が別の決定を指していたら、固定した手札の意味もろとも壊れる）。
            _check_root(api, root, view, rollout_teacher, snap, st)
        per_hand: dict[int, list[int | None]] = {
            r: [None] * rollouts_per_hand for r, _, _ in cands}
        try:
            for ri in range(rollouts_per_hand):
                for rank, action, _score in cands:
                    try:
                        child = api.search_step(root.searchId, action)
                    except Exception:                           # noqa: BLE001
                        st.step_errors += 1
                        continue
                    _reset_seats(rollout_teacher, snap, opp, carrier_opp)
                    st.playouts += 1
                    res = playout(api, child, me, rollout_teacher, opp,
                                  max_decisions, st, root_id=root.searchId)
                    if res is None:
                        st.truncated += 1
                    else:
                        per_hand[rank][ri] = int(res)
        finally:
            try:
                api.search_end()
            except Exception:                                   # noqa: BLE001
                pass
        outcomes.append(per_hand)

    return {"n_hands": n_hands, "rollouts_per_hand": rollouts_per_hand,
            "k": k,
            "candidates": [{"rank": r, "action": a, "score": s}
                           for r, a, s in cands],
            "outcomes_by_hand": outcomes}
