"""Legal set-action generation with neural priors and bounded branching."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable

from .evaluator import PolicyOutput


@dataclass(frozen=True)
class SearchAction:
    indices: tuple[int, ...]
    prior: float


def _static_score(option: dict) -> float:
    # Generic ordering for opponent pruning only; minimax Q still decides.
    option_type = int(option.get("type", -1))
    return {
        13: 5.0,  # ATTACK
        9: 4.0,   # EVOLVE
        10: 3.8,  # ABILITY
        7: 3.5,   # PLAY
        8: 3.0,   # ATTACH
        12: 2.0,  # RETREAT
        14: 0.5,  # END
    }.get(option_type, 1.0)


def _softmax_scores(items: list[tuple[tuple[int, ...], float]]) -> list[SearchAction]:
    if not items:
        return []
    top = max(score for _, score in items)
    weights = [math.exp(score - top) for _, score in items]
    total = sum(weights)
    return [
        SearchAction(indices=indices, prior=weight / total)
        for (indices, _), weight in zip(items, weights)
    ]


def generate_actions(
    obs: dict,
    policy: PolicyOutput | None,
    max_actions: int = 32,
    neural_prior: bool = True,
    static_score_fn: Callable[[dict, dict], float] | None = None,
    pool_cap: int = 12,
) -> list[SearchAction]:
    """static_score_fn(option, obs)->float を渡すと neural_prior=False 時の優先度を
    差し替えられる（既定は _static_score(option) と同じ・obsは無視）。相手ターンの
    脅威度評価(heuristics.opponent_action_score)などobs依存のスコア関数を使うため。

    pool_cap: 合法手が max_actions を超える多選択肢時に、組合せ列挙の母集団とする
    prior上位オプション数（既定12）。Progressive Widening では大きめ(例20)にして
    リザーバを広げる。単一選択(hi=1)では全オプションが対象なので影響しない。
    """
    sel = obs["select"]
    options = sel.get("option") or []
    n = len(options)
    lo = max(0, min(int(sel.get("minCount", 0)), n))
    hi = max(lo, min(int(sel.get("maxCount", 0)), n))
    if n == 0:
        return [SearchAction((), 1.0)] if lo == 0 else []

    if neural_prior and policy is not None:
        ranks = sorted(
            range(n),
            key=lambda i: policy.candidate_logits[i],
            reverse=True,
        )
        candidate_scores = list(policy.candidate_logits)
        count_scores = list(policy.count_logits)
    else:
        score_fn = static_score_fn or (lambda opt, _obs: _static_score(opt))
        candidate_scores = [score_fn(option, obs) for option in options]
        ranks = sorted(range(n), key=lambda i: candidate_scores[i], reverse=True)
        count_scores = [0.0] * (hi + 1)

    # Enumerate all combinations when small. Otherwise keep a policy-ranked pool
    # and retain the strongest bounded set-actions.
    total_combinations = sum(math.comb(n, k) for k in range(lo, hi + 1))
    pool = list(range(n)) if total_combinations <= max_actions else ranks[: min(n, pool_cap)]
    scored: list[tuple[tuple[int, ...], float]] = []
    for k in range(lo, hi + 1):
        for combination in itertools.combinations(pool, k):
            ordered = tuple(sorted(combination))
            count_score = count_scores[k] if k < len(count_scores) else -20.0
            score = count_score + sum(candidate_scores[i] for i in ordered)
            scored.append((ordered, float(score)))
    if not scored:
        return []
    scored.sort(key=lambda item: item[1], reverse=True)
    return _softmax_scores(scored[:max_actions])

