"""H8-W2 オラクル中間報酬のユニットテスト。

合成カード/ワザテーブルを注入するため実SDK不要（CPUで数秒）。検証項目:
  1. lethal_distance の妥当性（打点十分→距離小・エネ不足/サイド多で単調増加）
  2. oracle_advantage の符号（自分有利→正）
  3. PBRS差分の望遠鏡性: γ=1 で Σshaping = −λΦ(s_0)（終端Φ=0）
"""
from types import SimpleNamespace

import pytest

from ptcg_rl.soft_distill_v3.oracle_reward import (
    DIST_CAP, apply_oracle_shaping, lethal_distance, oracle_advantage)
from ptcg_rl.soft_distill_v3.ppo import TransitionV3

# ---------------- 合成テーブル ----------------
# cardId: 1=アタッカー(200打点/エネ2), 2=相手たね(非ex), 3=基本エネ, 4=相手ex,
#         5=バニラ（ワザなし）
CARDS = {
    1: SimpleNamespace(cardId=1, hp=320, ex=True, megaEx=False, cardType=0,
                       attacks=[10]),
    2: SimpleNamespace(cardId=2, hp=130, ex=False, megaEx=False, cardType=0,
                       attacks=[11]),
    3: SimpleNamespace(cardId=3, hp=0, ex=False, megaEx=False, cardType=5,
                       attacks=[]),
    4: SimpleNamespace(cardId=4, hp=280, ex=True, megaEx=False, cardType=0,
                       attacks=[11]),
    5: SimpleNamespace(cardId=5, hp=60, ex=False, megaEx=False, cardType=0,
                       attacks=[]),
}
ATTACKS = {
    10: SimpleNamespace(attackId=10, damage=200, energies=[5, 5]),
    11: SimpleNamespace(attackId=11, damage=50, energies=[0]),
}


def _mon(cid: int, hp: int | None = None, energies: int = 0) -> dict:
    c = CARDS[cid]
    return {"id": cid, "hp": c.hp if hp is None else hp, "maxHp": c.hp,
            "energies": [5] * energies}


def _cur(my_prizes=2, opp_prizes=6, my_active=None, opp_active=None,
         my_hand_ids=(), yourIndex=0):
    p0 = {
        "prize": [{}] * my_prizes,
        "active": [my_active] if my_active else [],
        "bench": [],
        "hand": [{"id": i} for i in my_hand_ids],
    }
    p1 = {
        "prize": [{}] * opp_prizes,
        "active": [opp_active] if opp_active else [],
        "bench": [],
        "hand": [],
    }
    return {"yourIndex": yourIndex, "players": [p0, p1]}


def _dist(cur, player, hand_ids=None):
    return lethal_distance(cur, player, hand_ids, cards=CARDS, attacks=ATTACKS)


# ---------------- 1. lethal_distance の妥当性 ----------------
def test_ready_attacker_short_distance():
    """残りサイド2・場に十分打点（200 vs HP130）→ 距離 = 2ターン（KO2回）。"""
    cur = _cur(my_prizes=2, my_active=_mon(1, energies=2), opp_active=_mon(2))
    assert _dist(cur, 0) == pytest.approx(2.0)


def test_missing_energy_increases_distance():
    """エネ不足1枚（手札にエネあり）→ 準備1ターンぶん距離が伸びる。"""
    ready = _cur(my_prizes=2, my_active=_mon(1, energies=2), opp_active=_mon(2))
    lack = _cur(my_prizes=2, my_active=_mon(1, energies=1), opp_active=_mon(2),
                my_hand_ids=(3,))
    d_ready, d_lack = _dist(ready, 0), _dist(lack, 0)
    assert d_lack == pytest.approx(d_ready + 1.0)
    # 手札にもエネが無ければドロー待ちペナルティでさらに伸びる
    lack_dry = _cur(my_prizes=2, my_active=_mon(1, energies=1),
                    opp_active=_mon(2))
    assert _dist(lack_dry, 0) > d_lack


def test_more_prizes_longer_distance():
    """残りサイドが多いほど距離は単調に非減少。"""
    dists = [
        _dist(_cur(my_prizes=n, my_active=_mon(1, energies=2),
                   opp_active=_mon(2)), 0)
        for n in (1, 2, 4, 6)
    ]
    assert dists == sorted(dists)
    assert dists[0] < dists[-1]


def test_opp_ex_halves_needed_kos():
    """相手が ex（サイド2枚）なら必要KO回数が半分になり距離が縮む。"""
    vs_basic = _cur(my_prizes=4, my_active=_mon(1, energies=2),
                    opp_active=_mon(2, hp=130))
    vs_ex = _cur(my_prizes=4, my_active=_mon(1, energies=2),
                 opp_active=_mon(4, hp=130))
    assert _dist(vs_ex, 0) < _dist(vs_basic, 0)


def test_no_attacker_capped():
    """攻め手なし（バニラのみ/場が空）は DIST_CAP に張り付く。"""
    vanilla = _cur(my_prizes=2, my_active=_mon(5), opp_active=_mon(2))
    empty = _cur(my_prizes=2, my_active=None, opp_active=_mon(2))
    assert _dist(vanilla, 0) == DIST_CAP
    assert _dist(empty, 0) == DIST_CAP


def test_zero_prizes_is_won():
    cur = _cur(my_prizes=0, my_active=_mon(1, energies=2), opp_active=_mon(2))
    assert _dist(cur, 0) == 0.0


# ---------------- 2. oracle_advantage の符号 ----------------
def test_advantage_sign_and_range():
    """自分だけ攻撃準備完了 → Φ>0。視点を反転すると符号も反転する。"""
    cur = _cur(my_prizes=2, opp_prizes=6,
               my_active=_mon(1, energies=2), opp_active=_mon(2))
    phi = oracle_advantage({"current": cur}, cards=CARDS, attacks=ATTACKS)
    assert 0.0 < phi <= 1.0
    flipped = dict(cur, yourIndex=1)
    phi_opp = oracle_advantage({"current": flipped}, cards=CARDS,
                               attacks=ATTACKS)
    assert phi_opp == pytest.approx(-phi)


# ---------------- 3. PBRS差分の望遠鏡性 ----------------
def _traj(phis, last_reward=1.0):
    out = [TransitionV3(sample={}, chosen=[], k=0, lo=0, hi=0,
                        logp=0.0, value=0.0, oracle_phi=p) for p in phis]
    out[-1].reward = last_reward
    return out


def test_shaping_telescopes_gamma1():
    """γ=1: Σshaping = λ(Φ_terminal − Φ_0) = −λΦ_0（終端Φ=0）。"""
    phis = [0.2, -0.1, 0.5, 0.3, 0.05]
    coef = 0.1
    traj = _traj(phis)
    deltas = apply_oracle_shaping(traj, coef, gamma=1.0)
    assert sum(deltas) == pytest.approx(-coef * phis[0])
    # 勝敗報酬は保存される（shaping は加算のみ）
    assert traj[-1].reward == pytest.approx(1.0 + deltas[-1])


def test_shaping_matches_pbrs_form_general_gamma():
    """一般γ: 各step の shaping が λ(γΦ_{t+1} − Φ_t)・終端は Φ=0 に一致。"""
    phis = [0.4, 0.1, -0.2, 0.6]
    coef, gamma = 0.1, 0.997
    deltas = apply_oracle_shaping(_traj(phis), coef, gamma)
    for t, d in enumerate(deltas):
        nxt = phis[t + 1] if t + 1 < len(phis) else 0.0
        assert d == pytest.approx(coef * (gamma * nxt - phis[t]))


def test_zero_coef_noop():
    traj = _traj([0.3, 0.2], last_reward=-1.0)
    deltas = apply_oracle_shaping(traj, 0.0, gamma=1.0)
    assert all(d == 0.0 for d in deltas)
    assert traj[-1].reward == -1.0
