"""実測アウトカム列 → 学習標的（縮小した連続アドバンテージ）。

関門1の裁定 Q-C5-003=B。m=32 ではハード正ラベルが0件だったが、真の信号は在る
（順位1の平均利得 −0.0349 [−0.0603,−0.0095]・決定間の真の分散 τ²=+0.0193）。
そこで「有意なら正ラベル / 有意差なしなら Δ=0」というハード規約を、**縮小係数が
連続的に同じことを実現する**形へ置き換える。

    Δ̂_c  = 対応のある実測差（候補 c − 教師の実選択）
    SE_c = その標準誤差
    Δ̃_c  = Δ̂_c · τ² / (τ² + SE_c²)        ← 縮小（James-Stein 型の事後平均）

SE が大きい決定ほど Δ̃ は自動的に 0 へ寄る＝「測れていない決定では教師に従え」。
τ² はクラスごとに積率推定する（観測分散 − 平均測定分散）。τ² ≤ 0 のクラスは
「そのクラスの信号は全部測定ノイズで説明できる」ことを意味するので、縮小係数を
0 にして**そのクラス全体を Δ=0 の教師範例として使う**。
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass


@dataclass
class CandidateTarget:
    rank: int
    option_index: int
    adv_raw: float
    se: float
    adv_shrunk: float
    n_pairs: int


def paired_diff(cand: dict, base: dict) -> list[float]:
    """共通のプレイアウト番号だけを使った対応のある差（勝1/分0.5/負0 の差）。"""
    out: list[float] = []
    for a, b in zip(cand["outcomes"], base["outcomes"]):
        if a is None or b is None:
            continue
        out.append(((a + 1) / 2) - ((b + 1) / 2))
    return out


def mean_se(d: list[float]) -> tuple[float, float, int]:
    n = len(d)
    if n < 2:
        return (0.0, float("inf"), n)
    mean = statistics.fmean(d)
    sd = statistics.stdev(d)
    return (mean, sd / math.sqrt(n) if sd > 0 else 1e-6, n)


def estimate_tau2(recs: list[dict], by_class: bool = True) -> dict[str, float]:
    """クラスごとの真のアドバンテージ分散 τ²（観測分散 − 平均測定分散）。

    「教師の順位1」という**固定の**候補で推定する。最大値で推定すると勝者の呪いで
    上振れするため使わない。
    """
    buckets: dict[str, list[tuple[float, float]]] = {}
    for r in recs:
        base = next((c for c in r["candidates"] if c["rank"] == 0), None)
        cand = next((c for c in r["candidates"] if c["rank"] == 1), None)
        if base is None or cand is None:
            continue
        mean, se, n = mean_se(paired_diff(cand, base))
        if n < 3 or not math.isfinite(se):
            continue
        key = r["cls"] if by_class else "all"
        buckets.setdefault(key, []).append((mean, se))
    out: dict[str, float] = {}
    for key, vals in buckets.items():
        if len(vals) < 3:
            out[key] = 0.0
            continue
        obs = statistics.variance([v for v, _ in vals])
        noise = statistics.fmean([s * s for _, s in vals])
        out[key] = max(0.0, obs - noise)
    return out


def targets_for(rec: dict, tau2: dict[str, float]) -> list[CandidateTarget]:
    """1決定の候補ごとの学習標的。順位0（教師の実選択）は基準なので常に 0。"""
    base = next((c for c in rec["candidates"] if c["rank"] == 0), None)
    if base is None:
        return []
    t2 = float(tau2.get(rec["cls"], tau2.get("all", 0.0)))
    out = [CandidateTarget(rank=0, option_index=int(base["action"][0]),
                           adv_raw=0.0, se=0.0, adv_shrunk=0.0, n_pairs=0)]
    for c in rec["candidates"]:
        if c["rank"] == 0:
            continue
        mean, se, n = mean_se(paired_diff(c, base))
        if n < 3 or not math.isfinite(se):
            continue
        shrink = (t2 / (t2 + se * se)) if (t2 + se * se) > 0 else 0.0
        out.append(CandidateTarget(
            rank=int(c["rank"]), option_index=int(c["action"][0]),
            adv_raw=mean, se=se, adv_shrunk=mean * shrink, n_pairs=n))
    return out
