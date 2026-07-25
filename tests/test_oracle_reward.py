"""H8-W2/W3 オラクル中間報酬のユニットテスト。

合成カード/ワザテーブルを注入するため実SDK不要（CPUで数秒）。検証項目:
  1. lethal_distance の妥当性（打点十分→距離小・エネ不足/サイド多で単調増加）
  2. oracle_advantage の符号（自分有利→正）
  3. PBRS差分の望遠鏡性: γ=1 で Σshaping = −λΦ(s_0)（終端Φ=0）
  4. damage_economy の妥当性（凸性: ばら撒き<集約・サイド価値重み・対称性・範囲）
  5. Φ_total 合成の後方互換（w2=0 で oracle_advantage と一致）と望遠鏡性
"""
from types import SimpleNamespace

import pytest

from ptcg_rl.soft_distill_v3.oracle_reward import (
    DIST_CAP, PRIZES_NORM, apply_oracle_shaping, damage_economy,
    lethal_distance, oracle_advantage, oracle_phi_total)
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
         my_hand_ids=(), yourIndex=0, my_bench=(), opp_bench=()):
    p0 = {
        "prize": [{}] * my_prizes,
        "active": [my_active] if my_active else [],
        "bench": list(my_bench),
        "hand": [{"id": i} for i in my_hand_ids],
    }
    p1 = {
        "prize": [{}] * opp_prizes,
        "active": [opp_active] if opp_active else [],
        "bench": list(opp_bench),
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


# ---------------- 4. damage_economy の妥当性 ----------------
def _econ(cur, player=0):
    return damage_economy(cur, player, cards=CARDS)


def test_damage_economy_zero_on_clean_board():
    """ダメカンの無い盤面は経済ゼロ。"""
    cur = _cur(my_active=_mon(1), opp_active=_mon(2))
    assert _econ(cur) == 0.0


def test_concentration_beats_spread():
    """同量級のダメカンでも「1体に90%集約」>「2体に45%ばら撒き」（凸性 q²）。"""
    # 集約: HP130 の相手に 117 ダメカン（q=0.9）
    stacked = _cur(my_active=_mon(1), opp_active=_mon(2, hp=13))
    # ばら撒き: HP130 の相手2体に 58 ダメカンずつ（q≈0.446, 総量116でほぼ同じ）
    spread = _cur(my_active=_mon(1), opp_active=_mon(2, hp=72),
                  opp_bench=[_mon(2, hp=72)])
    e_stack, e_spread = _econ(stacked), _econ(spread)
    assert e_stack > e_spread > 0.0
    # 数値も凸重みどおり: 0.9² = 0.81 > 2×(58/130)² ≈ 0.398
    assert e_stack == pytest.approx(0.9 ** 2 / PRIZES_NORM)
    assert e_spread == pytest.approx(2 * (58 / 130) ** 2 / PRIZES_NORM)


def test_prize_value_weights_ex():
    """同じKO到達度なら ex（サイド2枚）の経済価値は非exのちょうど2倍。"""
    on_basic = _cur(my_active=_mon(1), opp_active=_mon(2, hp=65))   # 130の50%
    on_ex = _cur(my_active=_mon(1), opp_active=_mon(4, hp=140))     # 280の50%
    assert _econ(on_basic) > 0.0
    assert _econ(on_ex) == pytest.approx(2.0 * _econ(on_basic))


def test_damage_economy_antisymmetric():
    """視点反転で厳密に符号反転（zero-sumポテンシャル）。被ダメはマイナス。"""
    cur = _cur(my_active=_mon(1, hp=100), opp_active=_mon(2, hp=13))
    assert _econ(cur, 0) == pytest.approx(-_econ(cur, 1))
    hurt_only_me = _cur(my_active=_mon(1, hp=100), opp_active=_mon(2))
    assert _econ(hurt_only_me, 0) < 0.0


def test_damage_economy_clipped_range():
    """ex級4体をKO寸前まで削った盤面でも [-1, 1] を超えない。"""
    cur = _cur(my_active=_mon(1), opp_active=_mon(4, hp=1),
               opp_bench=[_mon(4, hp=1) for _ in range(3)])
    assert _econ(cur, 0) == 1.0   # 4体×pv2×q²≈7.94 → /6 → clip
    assert _econ(cur, 1) == -1.0


def test_ko_progress_maxhp_fallback():
    """maxHp 欠落時はカードデータの hp からダメカンを推定する。"""
    mon = {"id": 2, "hp": 65, "energies": []}  # maxHp なし → CARDS[2].hp=130
    cur = _cur(my_active=_mon(1), opp_active=mon)
    assert _econ(cur) == pytest.approx(0.5 ** 2 / PRIZES_NORM)


# ---------------- 5. Φ_total 合成（後方互換・望遠鏡性） ----------------
def _obs_damaged():
    cur = _cur(my_active=_mon(1, energies=2), opp_active=_mon(2, hp=13))
    return {"current": cur}, cur


def test_phi_total_backward_compat_w2_zero():
    """w2=0 なら oracle_advantage と完全一致（従来runの再現性を保証）。"""
    obs, _ = _obs_damaged()
    total, lethal, dmg = oracle_phi_total(
        obs, dmg_coef=0.0, cards=CARDS, attacks=ATTACKS)
    assert total == pytest.approx(
        oracle_advantage(obs, cards=CARDS, attacks=ATTACKS))
    assert total == pytest.approx(lethal)
    assert dmg > 0.0  # 分解値は w2 に依らず報告される


def test_phi_total_composition():
    """Φ_total = Φ_lethal + w2·Φ_dmg の合成式そのもの。"""
    obs, cur = _obs_damaged()
    total, lethal, dmg = oracle_phi_total(
        obs, dmg_coef=0.05, cards=CARDS, attacks=ATTACKS)
    assert total == pytest.approx(lethal + 0.05 * dmg)
    assert dmg == pytest.approx(damage_economy(cur, 0, cards=CARDS))


def test_phi_total_telescopes_gamma1():
    """Φ_total を焼き込んだ軌跡でも Σshaping = −λΦ_total(s_0)。

    ポテンシャルが状態のみの関数である限り、成分をいくつ合成しても
    PBRS の方策不変性（望遠鏡和）は壊れないことの回帰テスト。
    """
    states = [
        _cur(my_active=_mon(1, energies=2), opp_active=_mon(2)),
        _cur(my_active=_mon(1, energies=2), opp_active=_mon(2, hp=72),
             opp_bench=[_mon(2, hp=72)]),
        _cur(my_active=_mon(1, energies=2), opp_active=_mon(2, hp=13)),
    ]
    phis = [
        oracle_phi_total({"current": s}, dmg_coef=0.05,
                         cards=CARDS, attacks=ATTACKS)[0]
        for s in states
    ]
    coef = 0.1
    deltas = apply_oracle_shaping(_traj(phis), coef, gamma=1.0)
    assert sum(deltas) == pytest.approx(-coef * phis[0])
