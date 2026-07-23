"""LLM応答のパース・検証（要件§5.1）。

設計上の要点:
  - **検証はコード側の責務**。LLMに合法性を任せない。違反は `InvalidResponse` として
    人間可読な英語メッセージを添えて返し、そのままリトライプロンプトに使う。
  - `scores` は欠けても致命でない（蒸留用の付加情報）。**`indices` の合法性だけが
    ゲーム進行に必須**なので、両者の厳しさを分ける。
  - thinkingブロック（`<think>...</think>`）とコードフェンスを許容して剥がす。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


class InvalidResponse(ValueError):
    """LLM応答が使えないことを表す。message はそのままリトライ時にLLMへ返す。"""


@dataclass
class LLMDecision:
    indices: list[int]
    scores: list[float] | None
    reason: str
    plan: str
    raw: str


def _extract_json_object(text: str) -> str:
    """thinking・前置き・コードフェンスを剥がして最初のJSONオブジェクトを取り出す。"""
    s = _THINK_RE.sub("", text)
    # </think> が閉じずに切れた場合（トークン上限到達）は開始タグ以降を落とす
    if "<think>" in s:
        s = s.split("<think>")[0]
    fenced = _FENCE_RE.search(s)
    if fenced:
        s = fenced.group(1)
    start = s.find("{")
    if start < 0:
        raise InvalidResponse("No JSON object found in your response.")
    # 文字列リテラル内の波括弧を無視しつつ対応する閉じ括弧を探す
    depth = 0
    in_str = False
    escaped = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    raise InvalidResponse(
        "Your JSON object was never closed — you probably ran out of thinking budget. "
        "Answer immediately with the JSON object and keep your reasoning short."
    )


def parse_response(text: str, n_options: int, min_count: int, max_count: int) -> LLMDecision:
    """LLMの生テキスト -> 検証済み LLMDecision。違反時は InvalidResponse を投げる。"""
    payload = _extract_json_object(text)
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as e:
        raise InvalidResponse(f"Your JSON could not be parsed: {e.msg}.") from e
    if not isinstance(data, dict):
        raise InvalidResponse("The top-level JSON value must be an object.")

    if "indices" not in data:
        raise InvalidResponse('Your JSON is missing the required "indices" field.')
    raw_indices = data["indices"]
    if isinstance(raw_indices, int):
        raw_indices = [raw_indices]  # 単一intは救済（頻出の軽微な逸脱）
    if not isinstance(raw_indices, list):
        raise InvalidResponse('"indices" must be a list of integers.')

    indices: list[int] = []
    for v in raw_indices:
        if isinstance(v, bool) or not isinstance(v, int):
            raise InvalidResponse(f'"indices" contains a non-integer value: {v!r}.')
        if not 0 <= v < n_options:
            raise InvalidResponse(
                f"Index {v} is not a legal option. "
                f"Valid indices are 0 to {n_options - 1}."
            )
        if v in indices:
            raise InvalidResponse(f"Index {v} appears more than once in \"indices\".")
        indices.append(v)

    if not min_count <= len(indices) <= max_count:
        raise InvalidResponse(
            f"You selected {len(indices)} option(s), but you must select between "
            f"{min_count} and {max_count}."
        )

    # scores は蒸留用の付加情報。壊れていても選択自体は通す（Noneにして記録）。
    scores: list[float] | None = None
    raw_scores = data.get("scores")
    if isinstance(raw_scores, list) and len(raw_scores) == n_options:
        try:
            scores = [float(x) for x in raw_scores]
        except (TypeError, ValueError):
            scores = None

    return LLMDecision(
        indices=indices,
        scores=scores,
        reason=str(data.get("reason", ""))[:600],
        plan=str(data.get("plan", ""))[:600],
        raw=text,
    )


def response_json_schema(n_options: int, min_count: int, max_count: int) -> dict:
    """vLLMの guided_json 用スキーマ。構造レベルの逸脱を生成時点で潰す補助。

    範囲と件数のみ文法で強制する。**`uniqueItems` は使えない**（vLLMのxgrammarが
    未実装で400を返す）ため、重複検出は `parse_response` のリトライ経路に委ねる。
    """
    return {
        "type": "object",
        "properties": {
            "indices": {
                "type": "array",
                "items": {"type": "integer", "minimum": 0, "maximum": max(0, n_options - 1)},
                "minItems": min_count,
                "maxItems": max_count,
            },
            "scores": {
                "type": "array",
                "items": {"type": "integer", "minimum": 0, "maximum": 100},
                "minItems": n_options,
                "maxItems": n_options,
            },
            "reason": {"type": "string"},
            "plan": {"type": "string"},
        },
        "required": ["indices", "scores", "reason", "plan"],
        "additionalProperties": False,
    }


__all__ = ["InvalidResponse", "LLMDecision", "parse_response", "response_json_schema"]
