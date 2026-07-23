"""vLLM(OpenAI互換API)クライアント。

設計上の要点:
  - **2レプリカへの静的振り分け**（要件§3.2）: game_index の偶奇でエンドポイントを
    固定する。動的LBにしないのは、同じゲームが常に同じレプリカに当たることで
    prefix cache のヒット率が上がり、かつ再現性が保てるため。
  - **思考予算はトークン数で切る**（§3.3）: max_tokens = thinking + answer。
    上限到達（finish_reason="length"）は fallback 率の内訳として必ず記録する。
  - 依存は requests のみ。vLLMサーバは別venv(.venv-vllm)の別プロセスなので、
    学習側の環境を汚さない。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import requests

DEFAULT_MODEL = "Qwen/Qwen3.6-27B-FP8"


@dataclass
class LLMConfig:
    endpoints: tuple[str, ...] = ("http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1")
    model: str = DEFAULT_MODEL
    thinking: bool = True
    max_thinking_tokens: int = 1024   # 要件§3.2: 思考の上限
    max_answer_tokens: int = 512      # JSON本体ぶん
    temperature: float = 0.7
    top_p: float = 0.8
    guided_json: bool = True          # 構造レベルの逸脱を生成時点で潰す
    timeout_s: float = 300.0

    @property
    def max_tokens(self) -> int:
        return self.max_thinking_tokens + self.max_answer_tokens


@dataclass
class LLMResult:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    latency_s: float

    @property
    def hit_token_cap(self) -> bool:
        return self.finish_reason == "length"


@dataclass
class LLMStats:
    calls: int = 0
    errors: int = 0
    token_cap_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    latency_s: float = 0.0
    _latencies: list[float] = field(default_factory=list)

    def observe(self, r: LLMResult) -> None:
        self.calls += 1
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        self.cached_tokens += r.cached_tokens
        self.latency_s += r.latency_s
        self._latencies.append(r.latency_s)
        if r.hit_token_cap:
            self.token_cap_hits += 1

    def summary(self) -> dict:
        lat = sorted(self._latencies)
        return {
            "calls": self.calls,
            "errors": self.errors,
            "token_cap_hits": self.token_cap_hits,
            "token_cap_rate": (self.token_cap_hits / self.calls) if self.calls else 0.0,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            # prefix cache の効きを直接見る。system 1k固定なので高いはず。
            "prompt_cache_hit_rate": (self.cached_tokens / self.prompt_tokens)
            if self.prompt_tokens else 0.0,
            "latency_mean_s": (self.latency_s / self.calls) if self.calls else 0.0,
            "latency_p50_s": lat[len(lat) // 2] if lat else 0.0,
            "latency_p95_s": lat[int(len(lat) * 0.95)] if lat else 0.0,
        }


class LLMClient:
    """1エンドポイントに固定されたクライアント。ゲーム単位で1つ持つ。"""

    def __init__(self, cfg: LLMConfig, endpoint_index: int = 0) -> None:
        self.cfg = cfg
        self.endpoint = cfg.endpoints[endpoint_index % len(cfg.endpoints)]
        self.stats = LLMStats()
        self._session = requests.Session()

    def chat(self, system: str, user: str, json_schema: dict | None = None,
             assistant_prefix: str | None = None) -> LLMResult:
        """1往復。例外は呼び出し側（policy）でフォールバック判断に使う。"""
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        if assistant_prefix:
            # リトライ時にエラー内容を差し込むための追加ターン
            messages.append({"role": "assistant", "content": assistant_prefix})
        payload: dict = {
            "model": self.cfg.model,
            "messages": messages,
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "chat_template_kwargs": {"enable_thinking": bool(self.cfg.thinking)},
        }
        if json_schema is not None and self.cfg.guided_json:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "ptcg_decision", "schema": json_schema,
                                "strict": True},
            }
        t0 = time.perf_counter()
        try:
            resp = self._session.post(
                f"{self.endpoint}/chat/completions",
                json=payload, timeout=self.cfg.timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            self.stats.errors += 1
            raise
        dt = time.perf_counter() - t0

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        # reasoning parser有効時、思考は本文と別フィールドに出る。フィールド名は
        # vLLMのバージョンで `reasoning` / `reasoning_content` が揺れるので両対応する。
        # 思考が上限に達して本文が空のまま返るケースがあり、その場合は思考側を
        # そのまま渡す（parse_response が中のJSONを拾える可能性があるため）。
        reasoning = msg.get("reasoning") or msg.get("reasoning_content")
        if reasoning and not text:
            text = reasoning
        usage = data.get("usage") or {}
        cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        result = LLMResult(
            text=text,
            finish_reason=choice.get("finish_reason") or "unknown",
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=int(cached),
            latency_s=dt,
        )
        self.stats.observe(result)
        return result

    def health(self) -> bool:
        try:
            r = self._session.get(f"{self.endpoint}/models", timeout=10)
            return r.status_code == 200
        except Exception:
            return False


__all__ = ["DEFAULT_MODEL", "LLMClient", "LLMConfig", "LLMResult", "LLMStats"]
