"""TrueSkill によるローカル μ/σ 推定。

コンペのレーティング（N(μ,σ²), μ0=600）と整合させ、学習進捗を測る。
trueskill未導入でも import 時に落ちないよう遅延importする。
"""
from __future__ import annotations
from typing import Optional

# コンペ初期値に合わせる
MU0 = 600.0
SIGMA0 = 200.0  # 不確実性の初期スケール（暫定。検証データに合わせ調整可）


class RatingTracker:
    def __init__(self, mu: float = MU0, sigma: float = SIGMA0) -> None:
        import trueskill  # 遅延import
        self._ts = trueskill.TrueSkill(mu=mu, sigma=sigma, draw_probability=0.05)
        self._ratings: dict[str, "trueskill.Rating"] = {}

    def _r(self, name: str):
        if name not in self._ratings:
            self._ratings[name] = self._ts.create_rating()
        return self._ratings[name]

    def update(self, a: str, b: str, result: int) -> None:
        """result: 1=a勝ち, -1=b勝ち, 0=引分。"""
        ra, rb = self._r(a), self._r(b)
        if result > 0:
            new_a, new_b = self._ts.rate_1vs1(ra, rb)
        elif result < 0:
            new_b, new_a = self._ts.rate_1vs1(rb, ra)
        else:
            new_a, new_b = self._ts.rate_1vs1(ra, rb, drawn=True)
        self._ratings[a], self._ratings[b] = new_a, new_b

    def mu(self, name: str) -> float:
        return float(self._r(name).mu)

    def summary(self) -> dict[str, tuple[float, float]]:
        return {k: (float(v.mu), float(v.sigma)) for k, v in self._ratings.items()}
