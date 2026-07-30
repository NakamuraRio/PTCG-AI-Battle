"""§8.8.13 案1: ロールアウト・ラベリング生成器（ランキング葉の教師データ工場）。

パイプライン（1ゲーム分）:
1. キャリア対局: 自分=BC(human_bc_v1) top-1 vs 相手（4bot＋ミラーBCの5種ローテーション）
2. 各自ターン開始（turn >= fork_turn_min, 選択肢2つ以上, ターンにつき1回）で対局をfork:
   両デッキとも真の60枚リストから隠れゾーンをサンプルして search_begin
   （＝真のマルチセット・順序のみ乱択。belief推定は使わない）
3. K本のプラン（BC greedy / BC温度サンプル / ランダム）をターン終了までロールイン
   → 兄弟盤面（葉）。終着盤面の指紋で重複を除去
4. 各兄弟の葉から N回、試合終了まで打ち切り（自分=BC top-1／相手=実bot or ミラーBC）
   → 勝率ラベル w。セッション内ロールアウトの確率性は実測で確認済み
   （in-gameシャッフルがエンジン内RNGで毎回再乱択される。probe 2026-07-11）
5. (葉obs, 履歴, fork_id, plan_id, w, ...) を学習サンプルとしてshardへatomic保存

安全上の位置づけ: 相手側に既知botを使うのは**オフラインのラベル生成のみ**
（推論時には一切使わない＝提出可能性を損なわない。§8.8.12特権宣言）。
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from ..envs import sdk_adapter
from ..envs.ptcg_env import PTCGGame
from ..soft_distill_v3 import features as V3F
from .actions import generate_actions
from .belief import IncompatibleDeck, _sample_hidden_zones
from .evaluator import V3Evaluator
from .history import PublicHistory, append_events
from .turn_rollout import GameRolloutLeaf

SCHEMA = "rollout_label_v1"
MIRROR = "mirror"


@dataclass
class LabelGenConfig:
    deck_name: str = "Alakazam"
    deck_csv: str = "decks/Alakazam/deck.csv"
    policy_ckpt: str = "decks/Alakazam/models/human_bc_v1.pt"
    device: str = "cpu"
    fork_turn_min: int = 8          # このターン以降の自ターン開始でfork（§8.8.13①）
    plans_per_fork: int = 6         # K = greedy1 + temp(K-2) + random1
    rollouts_per_plan: int = 32     # N（§8.8.13②）
    temperature: float = 1.2        # BC温度サンプリングのT
    plan_candidates: int = 16       # プラン方策が選択肢を引く候補数
    max_plan_decisions: int = 40    # ターン内ロールインの決定数上限
    max_rollout_decisions: int = 400
    max_carrier_steps: int = 4000
    history_events: int = 96
    seed: int = 42
    # --- ライン②(MC実測+CRR)向け拡張。既定値は従来挙動と完全一致 ---
    rollout_actor: str = "bc"          # "bc"=従来 / "teacher"=教師rule-baseで先を読む
    rulebase_dir: str | None = None    # rollout_actor="teacher" の教師ディレクトリ
    include_teacher_plan: bool = False  # 教師の打ち回しを候補プランに必ず1本入れる
    record_decisions: bool = False     # 各プランの決定列をBC形式で保存（方策学習に必須）
    # --- H9 相手プール拡張: 人間リプレイBCの他デッキを相手に混ぜる ---
    # ルールベース4種は実メタ遭遇シェアの3.4%しかカバーしない。configs/opponent_pool.yaml
    # の bc: 節（name/deck/checkpoint）を読み、opponents に列挙された名前を解決する。
    # checkpoint 未生成の相手は起動時に警告して除外（BC学習中でも回せる）。
    opponent_pool: str | None = None
    # --- F10: 候補プランの提案者を明示指定する（既定 None = 従来の自動構成） ---
    # 使える kind: greedy / temp / random / teacher / teacher2 / alt
    #   teacher  = rulebase_dir の教師（既定 rulebase_v2）
    #   teacher2 = teacher2_dir の教師（別実装の rule-base。別の打ち筋を提案させる）
    #   alt      = alt_policy_ckpt の学習方策（別系統。例 dagger_v3）
    plan_kinds: tuple[str, ...] | None = None
    teacher2_dir: str | None = None
    alt_policy_ckpt: str | None = None
    opponents: tuple[str, ...] = (
        "mega_lucario", "ionos", "dragapult", "mega_abomasnow", MIRROR,
    )

    def fingerprint(self) -> str:
        """resume整合性チェック用（出力に影響するパラメータのみ）。"""
        keys = {k: v for k, v in asdict(self).items() if k != "device"}
        return hashlib.sha256(
            json.dumps(keys, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 相手役アダプタ
# ---------------------------------------------------------------------------

class MirrorBCPolicy:
    """ミラー戦のBC相手役。自前のPublicHistoryを保持する（キャリア対局用）。"""

    def __init__(self, policy_eval: V3Evaluator, history_events: int = 96) -> None:
        self._eval = policy_eval
        self._hist = PublicHistory(max_events=history_events)

    def reset(self) -> None:
        self._hist.reset()

    def __call__(self, obs: dict) -> list[int]:
        history = self._hist.observe(obs)
        pol = self._eval.evaluate(obs, history)
        acts = generate_actions(obs, pol, max_actions=1)
        return list(acts[0].indices) if acts else []


class RolloutBCOpponent:
    """ロールアウト内のミラー相手役。GameRolloutLeafの共有履歴を受け取る。

    履歴はroot側のイベントストリームだが、v3のencode_historyがplayerIndexで
    egocentric反転するため相手視点の方策入力としても概ね機能する（可視性の
    非対称による軽微なズレは許容: ロールアウト方策であり評価対象ではない）。
    """

    wants_history = True

    def __init__(self, policy_eval: V3Evaluator) -> None:
        self._eval = policy_eval

    def reset(self) -> None:
        pass

    def __call__(self, obs: dict, history: tuple[dict, ...]) -> list[int]:
        pol = self._eval.evaluate(obs, history)
        acts = generate_actions(obs, pol, max_actions=1)
        return list(acts[0].indices) if acts else []


def _load_bc_specs(pool_path: str | None,
                   wanted: set[str]) -> dict[str, tuple[list[int], str]]:
    """configs/opponent_pool.yaml の bc: 節を {name: (deck_ids, ckpt)} で返す。

    checkpoint が未生成の相手は警告して除外する（BC学習中でも本体を回せる）。
    wanted に無い名前は読み込まない（不要なモデルをロードしないため）。
    """
    import logging
    from pathlib import Path

    log = logging.getLogger(__name__)
    if not pool_path:
        return {}
    import yaml
    spec = yaml.safe_load(Path(pool_path).read_text()) or {}
    out: dict[str, tuple[list[int], str]] = {}
    for item in (spec.get("bc") or []):
        name = str(item.get("name"))
        if name not in wanted:
            continue
        deck_p, ckpt = Path(str(item.get("deck"))), str(item.get("checkpoint"))
        if not Path(ckpt).exists():
            log.warning("BC相手 %s を除外: checkpoint が未生成 (%s)", name, ckpt)
            continue
        if not deck_p.exists():
            log.warning("BC相手 %s を除外: deck.csv が無い (%s)", name, deck_p)
            continue
        deck = [int(x) for x in deck_p.read_text().split() if x.strip()][:60]
        if len(deck) != 60:
            log.warning("BC相手 %s を除外: デッキが%d枚", name, len(deck))
            continue
        out[name] = (deck, ckpt)
    missing = wanted - set(out) - {MIRROR,
                                   "mega_lucario", "ionos", "dragapult", "mega_abomasnow"}
    if missing:
        log.warning("opponents に指定されたが解決できない相手: %s", sorted(missing))
    return out


# ---------------------------------------------------------------------------
# 盤面指紋（兄弟の重複除去）
# ---------------------------------------------------------------------------

def _normalize(value: Any) -> Any:
    """Noneキー除去＋dictソートの再帰正規化（§8.7.6のNone表記ゆれ教訓を踏襲）。"""
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in sorted(value.items()) if v is not None}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    return value


def board_fingerprint(obs: dict) -> str:
    """ターン終了盤面の同一性判定。current（盤面全体）から揮発項目を除いて比較。"""
    cur = dict(obs.get("current") or {})
    body = {
        "players": _normalize(cur.get("players")),
        "stadium": _normalize(cur.get("stadium")),
        "turn": cur.get("turn"),
        "yourIndex": cur.get("yourIndex"),
    }
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, default=str).encode()
    ).hexdigest()[:24]


# ---------------------------------------------------------------------------
# 生成器本体
# ---------------------------------------------------------------------------

@dataclass
class ForkStats:
    forks: int = 0
    fork_failures: int = 0          # 決定化不整合/search_begin失敗
    plans_rolled: int = 0
    plan_failures: int = 0
    plans_terminal: int = 0         # ロールイン中に終局（リーサル等）
    duplicates: int = 0
    samples: int = 0
    rollouts: int = 0
    rollout_truncated: int = 0
    opp_fallbacks: int = 0
    opp_calls: int = 0
    # F18: 自ターン中に挟まった相手の強制選択（KO後のpromote等）を続行した回数
    opp_interrupts: int = 0
    # Gate-D headroom（選択/評価split推定）の積算
    headroom_sum: float = 0.0
    headroom_n: int = 0

    def merge(self, other: "ForkStats") -> None:
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(other, k))


@dataclass
class _PlanResult:
    plan_id: int
    kind: str
    n_decisions: int
    terminal_value: float | None    # ロールイン中に終局した場合のroot視点±1
    leaf_state: Any = None
    leaf_obs: dict | None = None
    leaf_history: tuple = ()
    fingerprint: str = ""
    outcomes: list[float] = field(default_factory=list)
    n_truncated: int = 0
    # このプランがターン内で実際に打った決定列（BC形式）。record_decisions時のみ。
    decisions: list[dict] = field(default_factory=list)
    # F18: 自ターン中に挟まった相手の強制選択（KO後のpromote等）の回数
    n_opp_interrupts: int = 0

    @property
    def w(self) -> float:
        """root視点の勝率。terminalはその結果、それ以外はロールアウト平均。"""
        if self.terminal_value is not None:
            return 0.5 * (self.terminal_value + 1.0)
        if not self.outcomes:
            return 0.5
        return sum(0.5 * (v + 1.0) for v in self.outcomes) / len(self.outcomes)

    def w_split(self) -> tuple[float, float]:
        """headroom推定用: 前半で選択・後半で評価（winner's curse回避）。"""
        if self.terminal_value is not None:
            w = 0.5 * (self.terminal_value + 1.0)
            return w, w
        if len(self.outcomes) < 2:
            return self.w, self.w
        half = len(self.outcomes) // 2
        a = self.outcomes[:half]
        b = self.outcomes[half:]
        wa = sum(0.5 * (v + 1.0) for v in a) / len(a)
        wb = sum(0.5 * (v + 1.0) for v in b) / len(b)
        return wa, wb


class LabelGenerator:
    def __init__(self, cfg: LabelGenConfig) -> None:
        from ..envs import load_deck
        from ..eval.rule_based_opponents import load_opponent

        self.cfg = cfg
        self.deck = load_deck(cfg.deck_csv)
        self.policy_eval = V3Evaluator(cfg.policy_ckpt, device=cfg.device)
        self.api, _ = sdk_adapter.load_sdk()
        # --- H9: BC相手プールの宣言を読む（deck.csv と checkpoint の対応表） ---
        self._bc_specs: dict[str, tuple[list[int], str]] = _load_bc_specs(
            cfg.opponent_pool, set(cfg.opponents))
        # 解決できた相手だけを実際のローテーションに使う（checkpoint未生成のBCは除外）。
        _rule = {"mega_lucario", "ionos", "dragapult", "mega_abomasnow"}
        self.opponents: tuple[str, ...] = tuple(
            n for n in cfg.opponents
            if n == MIRROR or n in _rule or n in self._bc_specs)
        if not self.opponents:
            raise ValueError("有効な対戦相手が1体もありません")

        # キャリア対局用の相手（bot4種は専用インスタンス、ミラーとBC他デッキはNN）
        # BCモデルは1インスタンスが数十MBあり、16ワーカ×6モデルの起動同時ロードは
        # 重いので遅延生成にする（round-robinで結局全部使われるが起動が詰まらない）。
        self._carrier_opponents: dict[str, tuple[list[int], Any]] = {}
        self._bc_evals: dict[str, V3Evaluator] = {}
        # ロールアウト用（GameRolloutLeafが相手役を管理）
        mirror_opp = RolloutBCOpponent(self.policy_eval)

        def rollout_loader(archetype: str) -> Any:
            if archetype == MIRROR:
                return mirror_opp
            if archetype in self._bc_specs:
                return RolloutBCOpponent(self._bc_eval(archetype))
            return GameRolloutLeaf._default_loader(archetype)

        # --- 教師rule-base（rollout_actor="teacher" / include_teacher_plan 用） ---
        # rule-base は obs のみから決める純関数（モジュール変数は全て定数、global宣言
        # なしを 2026-07-27 に確認）。よってfork間で1インスタンス共有・reset不要。
        kinds_wanted = set(cfg.plan_kinds or ())
        self.teacher = None
        if (cfg.rollout_actor == "teacher" or cfg.include_teacher_plan
                or "teacher" in kinds_wanted):
            from ..data.expert_gen import load_rulebase
            _, self.teacher = load_rulebase(
                cfg.deck_name, instance="lbl", rulebase_dir=cfg.rulebase_dir)

        # F10: 別実装の教師（別の打ち筋を提案させる。総合勝率が低くても
        # 「greedyと違う手」を出せることに価値がある）
        self.teacher2 = None
        if "teacher2" in kinds_wanted:
            if not cfg.teacher2_dir:
                raise ValueError("plan_kinds に teacher2 があるが teacher2_dir 未指定")
            from ..data.expert_gen import load_rulebase
            _, self.teacher2 = load_rulebase(
                cfg.deck_name, instance="lbl2", rulebase_dir=cfg.teacher2_dir)

        # F10: 別系統の学習方策（例 dagger_v3）。基底方策と別の分布から提案させる
        self.alt_eval = None
        if "alt" in kinds_wanted:
            if not cfg.alt_policy_ckpt:
                raise ValueError("plan_kinds に alt があるが alt_policy_ckpt 未指定")
            self.alt_eval = V3Evaluator(cfg.alt_policy_ckpt, device=cfg.device)

        our_action_fn = None
        if cfg.rollout_actor == "teacher":
            if self.teacher is None:
                raise ValueError("rollout_actor='teacher' には教師のロードが必要")
            _teacher = self.teacher

            def our_action_fn(obs: dict, history: tuple[dict, ...]) -> list[int]:
                """葉から先を教師で読む。ロールアウト方策改善(Bertsekas)により
                得られる方策は基底方策=教師(44.6%)以上が保証される。BC(32.5%)を
                基底にすると32.5%が天井になるため、必ず強い方を基底に置く。"""
                return [int(i) for i in (_teacher(obs) or [])]

        self.rollout_leaf = GameRolloutLeaf(
            self.policy_eval,
            history_events=cfg.history_events,
            max_decisions=cfg.max_rollout_decisions,
            our_action_fn=our_action_fn,
            opponent_loader=rollout_loader,
        )

    # -- 相手プール -------------------------------------------------------
    def _bc_eval(self, name: str) -> V3Evaluator:
        """BC相手の評価器を遅延生成してキャッシュする。"""
        ev = self._bc_evals.get(name)
        if ev is None:
            _, ckpt = self._bc_specs[name]
            ev = V3Evaluator(ckpt, device=self.cfg.device)
            self._bc_evals[name] = ev
        return ev

    def carrier_opponent(self, name: str) -> tuple[list[int], Any]:
        """キャリア対局用の (deck, policy) を遅延生成して返す。"""
        from ..eval.rule_based_opponents import load_opponent
        ent = self._carrier_opponents.get(name)
        if ent is None:
            if name == MIRROR:
                ent = (list(self.deck),
                       MirrorBCPolicy(self.policy_eval, self.cfg.history_events))
            elif name in self._bc_specs:
                deck, _ = self._bc_specs[name]
                ent = (list(deck),
                       MirrorBCPolicy(self._bc_eval(name), self.cfg.history_events))
            else:
                ent = load_opponent(name)
            self._carrier_opponents[name] = ent
        return ent

    # -- 方策 -------------------------------------------------------------
    def _bc_top1(self, obs: dict, history: tuple[dict, ...]) -> list[int]:
        pol = self.policy_eval.evaluate(obs, history)
        acts = generate_actions(obs, pol, max_actions=1)
        return list(acts[0].indices) if acts else []

    def _plan_action(
        self, obs: dict, history: tuple[dict, ...], kind: str, rng: random.Random
    ) -> list[int]:
        if kind == "teacher":
            # 教師の打ち回しを必ず候補に入れる＝改善後の方策が教師を下回らない
            return [int(i) for i in (self.teacher(obs) or [])]
        if kind == "teacher2":
            return [int(i) for i in (self.teacher2(obs) or [])]
        if kind == "alt":
            # 別系統の学習方策の greedy 手（基底方策とは違う分布から提案させる）
            pol_a = self.alt_eval.evaluate(obs, history)
            acts_a = generate_actions(obs, pol_a, max_actions=1)
            return list(acts_a[0].indices) if acts_a else []
        pol = self.policy_eval.evaluate(obs, history)
        acts = generate_actions(obs, pol, max_actions=self.cfg.plan_candidates)
        if not acts:
            return []
        if kind == "greedy":
            return list(acts[0].indices)
        if kind == "random":
            return list(rng.choice(acts).indices)
        # temp: prior^(1/T) で非復元サンプル
        t = max(self.cfg.temperature, 1e-3)
        weights = [max(a.prior, 1e-9) ** (1.0 / t) for a in acts]
        return list(rng.choices(acts, weights=weights, k=1)[0].indices)

    # -- fork -------------------------------------------------------------
    def _plan_kinds(self) -> list[str]:
        """K本の候補プランの種別を決める。

        F10: 旧構成は greedy1 + temp(K-2) + random1 で、temp を増やしても
        基底方策のエントロピーが低い(実測0.20)ため **temp先頭手の84%がgreedyと
        一致**し、fork内ユニーク先頭手は平均2.21種しか出ていなかった
        （2026-07-28 監査の実測）。同じ分布から何度引いても多様性は増えない。
        そこで **提案者そのものを変える**: 教師v2/教師v3(別実装)/別系統の
        学習方策 を候補に据える。Kは増やさないのでロールアウト予算は不変。
        """
        cfg = self.cfg
        if cfg.plan_kinds:  # 明示指定があれば最優先（実験用）
            return list(cfg.plan_kinds)
        k = max(2, cfg.plans_per_fork)
        kinds = ["greedy"] + ["temp"] * (k - 2) + ["random"]
        if cfg.include_teacher_plan:
            # temp を1本 teacher に置換（Kは増やさない＝ロールアウト予算は不変）
            if "temp" in kinds:
                kinds[kinds.index("temp")] = "teacher"
            else:
                kinds.append("teacher")
        return kinds

    @staticmethod
    def _opp_response(obs: dict, opp_policy: Any) -> list[int]:
        """自ターン中に挟まる相手の強制選択への応答（F18）。

        相手方策が失敗しても進行を止めない（最小合法手へフォールバック）。
        ここで例外を握り潰すのは、プラン比較の公平性より進行の継続を優先するため。
        """
        sel = obs.get("select") or {}
        if opp_policy is not None:
            try:
                if getattr(opp_policy, "wants_history", False):
                    return [int(i) for i in (opp_policy(obs, ()) or [])]
                return [int(i) for i in (opp_policy(obs) or [])]
            except Exception:
                pass
        mn = max(0, int(sel.get("minCount", 0)))
        return list(range(min(mn, len(sel.get("option") or []))))

    def _roll_plan(
        self,
        root_state: Any,
        root_obs: dict,
        history: tuple[dict, ...],
        me: int,
        plan_id: int,
        kind: str,
        rng: random.Random,
        opp_response: Any = None,
    ) -> _PlanResult:
        """fork rootからターン終了までロールインし葉を返す。

        F18: 旧実装は「相手の select が来たら即 break」だった。しかし
        マシマシラのアドレナブレインで相手をKOすると**自分のターン中に**相手の
        promote 選択が挟まる。旧実装はそこでプランを終了してしまい、**狙撃→攻撃
        という本デッキの看板コンボの、攻撃部分がプランに含まれず教師の代打に
        帰属していた**（全プランの約8%。2026-07-28 監査で実測）。
        本実装は「同一ターン内の相手 select は相手方策で応答して続行し、
        ターン番号が変わる時のみ葉とする」。
        """
        res = _PlanResult(plan_id=plan_id, kind=kind, n_decisions=0, terminal_value=None)
        state, obs, hist = root_state, root_obs, history
        start_turn = int((root_obs.get("current") or {}).get("turn", -1))
        for _ in range(self.cfg.max_plan_decisions):
            cur = obs.get("current") or {}
            result = int(cur.get("result", -1))
            if result >= 0:
                res.terminal_value = 0.0 if result == 2 else (1.0 if result == me else -1.0)
                return res
            if obs.get("select") is None:
                idx: list[int] = []
            elif int(cur.get("yourIndex", me)) != me:
                if int(cur.get("turn", start_turn)) != start_turn:
                    break  # ターンが変わった = 葉
                # 同一ターン内の相手の強制選択（KO後のpromote等）は相手方策で
                # 応答して続行する。ここで切るとコンボの後半が失われる。
                idx = self._opp_response(obs, opp_response)
                res.n_opp_interrupts += 1
            else:
                idx = self._plan_action(obs, hist, kind, rng)
                if self.cfg.record_decisions:
                    # 方策学習(CRR/AWR)には (状態, 行動) が要る。従来の出力は葉と
                    # 勝率だけで行動を持たず、π(a|s) を学習できなかった（欠陥①）。
                    enc_hist = V3F.encode_history(list(hist), me)
                    enc = V3F.encode_observation_v3(obs, enc_hist)
                    n_cand = len(enc["candidate_type_ids"])
                    if all(0 <= a < n_cand for a in idx):
                        res.decisions.append({
                            **enc,
                            "selected": [int(a) for a in idx],
                            "turn": int(cur.get("turn", 0)),
                            "decision_index": len(res.decisions),
                        })
                res.n_decisions += 1
            state = self.api.search_step(state.searchId, idx)
            obs = asdict(state.observation)
            # F11: このobsの宛先が自分のときだけ履歴へ積む。旧実装は相手宛obsの
            # logsも同じ列に足していたため、イベント二重化＋相手の私的情報混入が
            # 起きていた（leaf_historyの重複率14.5%を実測）。キャリア対局側の
            # PublicHistory 規約（自分の決定時のみobserve）と同じ形に揃える。
            if int((obs.get("current") or {}).get("yourIndex", me)) == me:
                hist = append_events(hist, obs.get("logs"), self.cfg.history_events)
        res.leaf_state, res.leaf_obs, res.leaf_history = state, obs, hist
        res.fingerprint = board_fingerprint(obs)
        return res

    def fork_and_label(
        self,
        fork_obs: dict,
        our_history: tuple[dict, ...],
        me: int,
        opp_name: str,
        opp_deck: list[int],
        rng: random.Random,
        game_id: str,
        fork_id: str,
        stats: ForkStats,
    ) -> list[dict]:
        """1つのターン開始からK兄弟を生成しN本ずつラベル付けする。"""
        cfg = self.cfg
        try:
            y_deck, y_prize, _, _ = _sample_hidden_zones(
                fork_obs, me, list(self.deck), rng,
                include_hand=False, include_active=False)
            o_deck, o_prize, o_hand, o_active = _sample_hidden_zones(
                fork_obs, 1 - me, list(opp_deck), rng,
                include_hand=True, include_active=True)
        except (IncompatibleDeck, Exception):
            stats.fork_failures += 1
            return []
        state = None
        samples: list[dict] = []
        try:
            state = self.api.search_begin(
                self.api.to_observation_class(fork_obs),
                your_deck=list(y_deck), your_prize=list(y_prize),
                opponent_deck=list(o_deck), opponent_prize=list(o_prize),
                opponent_hand=list(o_hand), opponent_active=list(o_active))
            stats.forks += 1
            root_obs = asdict(state.observation)
            turn = int((fork_obs.get("current") or {}).get("turn", -1))

            # --- K本のプランをロールイン ---
            plans: list[_PlanResult] = []
            seen: dict[str, int] = {}
            for plan_id, kind in enumerate(self._plan_kinds()):
                try:
                    res = self._roll_plan(
                        state, root_obs, our_history, me, plan_id, kind, rng,
                        opp_response=self.carrier_opponent(opp_name)[1])
                except Exception:
                    stats.plan_failures += 1
                    continue
                stats.plans_rolled += 1
                stats.opp_interrupts += res.n_opp_interrupts
                if res.terminal_value is not None:
                    stats.plans_terminal += 1
                    plans.append(res)
                    continue
                if res.fingerprint in seen:
                    stats.duplicates += 1
                    continue  # 同一終着盤面（例: 同じ手の順序違い）は1本に統合
                seen[res.fingerprint] = plan_id
                plans.append(res)

            # --- 各兄弟をN本ロールアウトしてラベル付け ---
            for res in plans:
                if res.terminal_value is not None:
                    continue
                lr = self.rollout_leaf
                before = (lr.truncated, lr.opp_calls, lr.opp_fallbacks)
                for _ in range(cfg.rollouts_per_plan):
                    v = lr.rollout(
                        self.api, res.leaf_state, res.leaf_obs, res.leaf_history,
                        root_me=me, archetype=opp_name)
                    res.outcomes.append(float(v))
                after = (lr.truncated, lr.opp_calls, lr.opp_fallbacks)
                res.n_truncated = after[0] - before[0]
                stats.rollouts += len(res.outcomes)
                stats.rollout_truncated += res.n_truncated
                stats.opp_calls += after[1] - before[1]
                stats.opp_fallbacks += after[2] - before[2]

            # --- Gate-D headroom（選択/評価split） ---
            if len(plans) >= 2 and any(p.kind == "greedy" for p in plans):
                base = next(p for p in plans if p.kind == "greedy")
                sel = max(plans, key=lambda p: p.w_split()[0])
                stats.headroom_sum += sel.w_split()[1] - base.w_split()[1]
                stats.headroom_n += 1

            # --- 学習サンプル化 ---
            # terminal（ロールイン中に終局＝リーサル等）は葉obsが無いので
            # モデル学習には使えないが、headroom分析に必須なため w だけ記録する。
            for res in plans:
                terminal = res.terminal_value is not None
                if not terminal and res.leaf_obs is None:
                    continue
                samples.append({
                    "schema": SCHEMA,
                    "game_id": game_id,
                    "fork_id": fork_id,
                    "plan_id": res.plan_id,
                    "plan_kind": res.kind,
                    "plan_decisions": res.n_decisions,
                    "opponent": opp_name,
                    "side": int(me),
                    "turn": turn,
                    "terminal": terminal,
                    "w": res.w,
                    "decisions": res.decisions,
                    "n_rollouts": len(res.outcomes),
                    "n_truncated": res.n_truncated,
                    "outcomes": list(res.outcomes),
                    "fingerprint": res.fingerprint,
                    "leaf_obs": None if terminal else res.leaf_obs,
                    "leaf_history": [] if terminal
                    else [dict(e) for e in res.leaf_history],
                })
            stats.samples += len(samples)
            return samples
        except Exception:
            stats.fork_failures += 1
            return samples
        finally:
            if state is not None:
                self.api.search_end()

    # -- キャリア対局 -------------------------------------------------------
    def run_game(self, game_index: int, run_id: str) -> tuple[dict, list[dict]]:
        """1ゲーム分を実行し (統計サマリ, 学習サンプル) を返す。"""
        cfg = self.cfg
        opp_name = self.opponents[game_index % len(self.opponents)]
        opp_deck, opp_policy = self.carrier_opponent(opp_name)
        if hasattr(opp_policy, "reset"):
            opp_policy.reset()
        rng = random.Random(cfg.seed * 1_000_003 + game_index)
        game_id = f"{run_id}_g{game_index:06d}"
        stats = ForkStats()
        samples: list[dict] = []

        # 自分のside。**相手ローテーションと同期させてはならない**（F2）。
        # 旧: me = game_index % 2 は、相手が偶数体(10体)のとき opp=game_index%10 と
        # 完全同期し、各相手が片サイド120戦/逆サイド0戦になる交絡を生んでいた
        # （2026-07-28 監査で実測確認。相手別wが先後効果と分離不能になる）。
        # 相手数で割ってからサイドを決めれば、各相手が60/60でサイド交代する。
        me = (game_index // len(self.opponents)) % 2
        if me == 0:
            game = PTCGGame(self.deck, opp_deck)
        else:
            game = PTCGGame(opp_deck, self.deck)
        obs = game.reset()
        hist = PublicHistory(max_events=cfg.history_events)
        our_history: tuple = ()
        last_forked_turn = -1
        steps = 0
        try:
            while not game.is_terminal() and steps < cfg.max_carrier_steps:
                sel = obs.get("select")
                if sel is None:
                    obs = game.step([])
                    steps += 1
                    continue
                p = game.acting_player
                if p == me:
                    our_history = hist.observe(obs)
                    turn = int(obs["current"].get("turn", 0))
                    n_opt = len(sel.get("option") or [])
                    if (turn >= cfg.fork_turn_min and turn != last_forked_turn
                            and n_opt > 1):
                        last_forked_turn = turn
                        fork_id = f"{game_id}_t{turn:02d}"
                        samples.extend(self.fork_and_label(
                            obs, our_history, me, opp_name, list(opp_deck),
                            rng, game_id, fork_id, stats))
                    chosen = self._bc_top1(obs, our_history)
                else:
                    try:
                        chosen = opp_policy(obs)
                    except Exception:
                        mn = max(0, int(sel.get("minCount", 0)))
                        chosen = list(range(min(mn, len(sel.get("option") or []))))
                obs = game.step(chosen)
                steps += 1
        finally:
            winner = game.winner()
            end_turn = int(game.current.get("turn", 0)) if game.current else 0
            game.finish()

        summary = {
            "game_index": game_index,
            "opponent": opp_name,
            "side": me,
            "winner": winner,
            "we_won": winner == me,
            "end_turn": end_turn,
            "stats": asdict(stats),
        }
        return summary, samples
