"""LLMPolicy: obs -> 選択index列（`envs.ptcg_env.Policy` 契約に適合）。

要件§5.1のフォールバック階段をそのまま実装する:
    1回目 → 失敗ならエラー文を添えて1回リトライ → それでも失敗なら human_bc_v1 の手。

**全応答をJSONLへ保存する**（要件§5）。PoCの勝率が振るわなくても、このログが
案1（候補ランカー蒸留）・案5（意図ラベル）・案6（rationale蒸留）の教師データになる。
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .client import LLMClient
from .schema import InvalidResponse, LLMDecision, parse_response, response_json_schema
from .serialize import MatchHistory, build_user_prompt, option_count_bounds

RETRY_PREAMBLE = (
    "Your previous answer was rejected: {error}\n"
    "Answer again with ONLY the JSON object, obeying every constraint."
)


@dataclass
class PolicyStats:
    decisions: int = 0
    llm_ok_first: int = 0      # 1回目で通った
    llm_ok_retry: int = 0      # リトライで通った
    bc_fallbacks: int = 0      # BCへ退避（=勝率の解釈を左右する最重要KPI）
    parse_errors: int = 0
    transport_errors: int = 0
    trivial_skips: int = 0     # 選択肢1つ以下でLLMを呼ばなかった

    @property
    def llm_decisions(self) -> int:
        return self.llm_ok_first + self.llm_ok_retry

    def summary(self) -> dict:
        n = max(1, self.decisions - self.trivial_skips)
        return {
            "decisions": self.decisions,
            "trivial_skips": self.trivial_skips,
            "llm_ok_first": self.llm_ok_first,
            "llm_ok_retry": self.llm_ok_retry,
            "bc_fallbacks": self.bc_fallbacks,
            "parse_errors": self.parse_errors,
            "transport_errors": self.transport_errors,
            "first_try_rate": self.llm_ok_first / n,
            "fallback_rate": self.bc_fallbacks / n,   # 要件§7: 5%超なら勝率は無効
        }


class DecisionLogger:
    """意思決定1件=1行のJSONL。プロセス/スレッド跨ぎで追記されるためロックする。"""

    _lock = threading.Lock()

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        if not self.path:
            return
        line = json.dumps(record, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


@dataclass
class LLMPolicy:
    """1ゲーム=1インスタンス。履歴を持つのでゲーム間で使い回さないこと。"""

    client: LLMClient
    system_prompt: str
    deck_csv: str
    bc_fallback: Any = None          # callable(obs, history_tuple) -> list[int]
    logger: DecisionLogger | None = None
    recent_turns: int = 2
    game_id: str = ""
    history: MatchHistory = field(init=False)
    stats: PolicyStats = field(default_factory=PolicyStats)

    def __post_init__(self) -> None:
        self.history = MatchHistory(recent_turns=self.recent_turns)

    def reset(self) -> None:
        self.history.reset()

    # ---- 内部 ----

    def _fallback(self, obs: dict, lo: int, n: int) -> list[int]:
        """BC top-1。BC未指定/失敗時は先頭lo件という決定的な最終手段に落とす。"""
        if self.bc_fallback is not None:
            try:
                return list(self.bc_fallback(obs))
            except Exception:
                pass
        return list(range(min(lo, n))) if lo > 0 else []

    def _ask(self, obs: dict, user_prompt: str, n: int, lo: int, hi: int
             ) -> tuple[LLMDecision | None, list[dict]]:
        """最大2回試行して (decision, attempts) を返す。decision=None ならBC退避。"""
        schema = response_json_schema(n, lo, hi)
        attempts: list[dict] = []
        prompt = user_prompt
        for attempt in range(2):
            try:
                res = self.client.chat(self.system_prompt, prompt, schema)
            except Exception as e:  # 通信・サーバ側エラー
                self.stats.transport_errors += 1
                attempts.append({"attempt": attempt, "transport_error": repr(e)})
                continue
            attempts.append({
                "attempt": attempt,
                "raw": res.text,
                "finish_reason": res.finish_reason,
                "latency_s": res.latency_s,
                "completion_tokens": res.completion_tokens,
                "prompt_tokens": res.prompt_tokens,
                "cached_tokens": res.cached_tokens,
            })
            try:
                decision = parse_response(res.text, n, lo, hi)
            except InvalidResponse as e:
                self.stats.parse_errors += 1
                attempts[-1]["rejected"] = str(e)
                # エラー内容をそのまま次のプロンプトに載せて1回だけ再試行する
                prompt = f"{user_prompt}\n\n{RETRY_PREAMBLE.format(error=e)}"
                continue
            if attempt == 0:
                self.stats.llm_ok_first += 1
            else:
                self.stats.llm_ok_retry += 1
            return decision, attempts
        return None, attempts

    # ---- Policy 契約 ----

    def __call__(self, obs: dict) -> list[int]:
        sel = obs.get("select")
        if sel is None:
            return []
        self.history.observe(obs)
        # BC側の履歴も毎手積む（退避が起きたときに空履歴で判断させないため）
        observe = getattr(self.bc_fallback, "observe", None)
        if observe is not None:
            observe(obs)
        self.stats.decisions += 1

        n = len(sel.get("option") or [])
        lo, hi = option_count_bounds(obs)
        # 1択・強制passはLLMを呼ぶ価値がない（コールの節約が最大の効率化）
        if n == 0:
            return []
        if n == 1 or hi == 0:
            self.stats.trivial_skips += 1
            return list(range(min(lo, n)))

        user_prompt = build_user_prompt(obs, self.history, self.deck_csv)
        decision, attempts = self._ask(obs, user_prompt, n, lo, hi)

        if decision is None:
            self.stats.bc_fallbacks += 1
            indices = self._fallback(obs, lo, n)
            source = "bc_fallback"
        else:
            indices = decision.indices
            source = "llm"

        if self.logger is not None:
            cur = obs["current"]
            self.logger.write({
                "game_id": self.game_id,
                "turn": cur.get("turn"),
                "turn_action": cur.get("turnActionCount"),
                "player": cur.get("yourIndex"),
                "select_context": sel.get("context"),
                "n_options": n,
                "min_count": lo,
                "max_count": hi,
                # 蒸留時にインデックスを既存エンコーダへ貼るため option 生値を保存する
                "options": sel.get("option"),
                "source": source,
                "indices": indices,
                "scores": decision.scores if decision else None,
                "reason": decision.reason if decision else None,
                "plan": decision.plan if decision else None,
                "attempts": attempts,
                "user_prompt": user_prompt,
            })
        return indices


class BCFallbackFactory:
    """human_bc_v1 の top-1 を返す callable を **ゲームごとに** 作るファクトリ。

    `turn_puct.TurnSearchPolicy._bc_action` と同じ経路（V3Evaluator → generate_actions）
    を使い、既存の探索ラインと同一の「BCの手」になることを保証する。

    重い V3Evaluator は1回だけロードして共有し、`PublicHistory` は**ゲーム単位で新規**に
    する。履歴を共有すると並列実行時に別ゲームのイベントが混線し、BCの手が壊れる。
    torch推論はスレッド安全でないのでロックで直列化する（fallbackは稀なので影響は小さい）。
    """

    def __init__(self, checkpoint: str, device: str = "cpu", history_events: int = 96) -> None:
        from ..mcts_expert.evaluator import V3Evaluator

        self.evaluator = V3Evaluator(checkpoint, device=device)
        self.history_events = history_events
        self._lock = threading.Lock()

    def for_game(self) -> "GameBCFallback":
        return GameBCFallback(self, self.history_events)


class GameBCFallback:
    """1ゲーム分のBCフォールバック。

    **`observe()` は毎意思決定で呼ぶ必要がある**。BC(human_bc_v1)は公開ログのHistory GRUを
    持つため、フォールバック発生時にだけ履歴を積むと、ほぼ空の履歴で判断させることになり
    「BCの手」ではなくなる。退避先の品質を基準線(58.2%)と同じに保つための必須条件。
    """

    def __init__(self, factory: BCFallbackFactory, history_events: int) -> None:
        from ..mcts_expert.history import PublicHistory

        self._factory = factory
        self._hist = PublicHistory(max_events=history_events)
        self._snapshot: tuple[dict, ...] = ()

    def observe(self, obs: dict) -> None:
        with self._factory._lock:
            self._snapshot = self._hist.observe(obs)

    def __call__(self, obs: dict) -> list[int]:
        from ..mcts_expert.actions import generate_actions

        with self._factory._lock:  # torch推論はスレッド安全でないので直列化する
            pol = self._factory.evaluator.evaluate(obs, self._snapshot)
            acts = generate_actions(obs, pol, max_actions=1)
        return list(acts[0].indices) if acts else []


__all__ = [
    "BCFallbackFactory",
    "DecisionLogger",
    "GameBCFallback",
    "LLMPolicy",
    "PolicyStats",
]
