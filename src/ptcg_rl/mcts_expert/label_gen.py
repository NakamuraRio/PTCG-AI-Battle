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
        # キャリア対局用の相手（bot4種は専用インスタンス、ミラーはBC）
        self._carrier_opponents: dict[str, tuple[list[int], Any]] = {}
        for name in cfg.opponents:
            if name == MIRROR:
                self._carrier_opponents[name] = (
                    list(self.deck), MirrorBCPolicy(self.policy_eval, cfg.history_events)
                )
            else:
                self._carrier_opponents[name] = load_opponent(name)
        # ロールアウト用（GameRolloutLeafが相手役を管理。ミラーはBCアダプタ）
        mirror_opp = RolloutBCOpponent(self.policy_eval)

        def rollout_loader(archetype: str) -> Any:
            if archetype == MIRROR:
                return mirror_opp
            return GameRolloutLeaf._default_loader(archetype)

        self.rollout_leaf = GameRolloutLeaf(
            self.policy_eval,
            history_events=cfg.history_events,
            max_decisions=cfg.max_rollout_decisions,
            opponent_loader=rollout_loader,
        )

    # -- 方策 -------------------------------------------------------------
    def _bc_top1(self, obs: dict, history: tuple[dict, ...]) -> list[int]:
        pol = self.policy_eval.evaluate(obs, history)
        acts = generate_actions(obs, pol, max_actions=1)
        return list(acts[0].indices) if acts else []

    def _plan_action(
        self, obs: dict, history: tuple[dict, ...], kind: str, rng: random.Random
    ) -> list[int]:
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
        k = max(2, self.cfg.plans_per_fork)
        return ["greedy"] + ["temp"] * (k - 2) + ["random"]

    def _roll_plan(
        self,
        root_state: Any,
        root_obs: dict,
        history: tuple[dict, ...],
        me: int,
        plan_id: int,
        kind: str,
        rng: random.Random,
    ) -> _PlanResult:
        """fork rootからターン終了（相手手番遷移）までロールインし葉を返す。"""
        res = _PlanResult(plan_id=plan_id, kind=kind, n_decisions=0, terminal_value=None)
        state, obs, hist = root_state, root_obs, history
        for _ in range(self.cfg.max_plan_decisions):
            cur = obs.get("current") or {}
            result = int(cur.get("result", -1))
            if result >= 0:
                res.terminal_value = 0.0 if result == 2 else (1.0 if result == me else -1.0)
                return res
            if obs.get("select") is None:
                idx: list[int] = []
            elif int(cur.get("yourIndex", me)) != me:
                break  # ターン終了 = 葉
            else:
                idx = self._plan_action(obs, hist, kind, rng)
                res.n_decisions += 1
            state = self.api.search_step(state.searchId, idx)
            obs = asdict(state.observation)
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
                        state, root_obs, our_history, me, plan_id, kind, rng)
                except Exception:
                    stats.plan_failures += 1
                    continue
                stats.plans_rolled += 1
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
                    "turn": turn,
                    "terminal": terminal,
                    "w": res.w,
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
        opp_name = cfg.opponents[game_index % len(cfg.opponents)]
        opp_deck, opp_policy = self._carrier_opponents[opp_name]
        if hasattr(opp_policy, "reset"):
            opp_policy.reset()
        rng = random.Random(cfg.seed * 1_000_003 + game_index)
        game_id = f"{run_id}_g{game_index:06d}"
        stats = ForkStats()
        samples: list[dict] = []

        # 自分のside（先後をゲームごとに交互）
        me = game_index % 2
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
