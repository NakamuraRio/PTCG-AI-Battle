#!/usr/bin/env python
"""オラクル報酬のポテンシャル関数Φ（docs/オラクル報酬PPO要件.md §1）。

チームメイトcloneの ppo_v9_train.py から --oracle-phi-module 経由で読み込まれる。
契約:
    PHI_FUNCS[kind](state, me) -> float
    state = obs_raw["current"]（cgエンジンの生dict）、me = 訓練プレイヤーindex。
    戻り値は [-1, 1] に正規化済み。終端Φ=0 は訓練側の後ろ向きループが扱う。

使用する情報は公開観測のみ（両者の盤面・残サイド）。相手手札・山札は使わない。
ダメージ式は全てエンジン実測で一致確認済みのもののみ（要件OR12）:
  - みつあめストーム(150) = 30 + 30×自場の草エネエントリ数（メガニウム倍化はenergies配列に織り込み済み）
  - まんようしぐれ(96)    = 30 + 30×両バトル場のエネエントリ総数（コスト草3）
  - ウッドハンマー(920)   = 220（コスト草2無2）
  - Do the Wave(93)       = 20×自ベンチ数（コスト草1）
  - ソーラービーム(710)   = 140（コスト草2無2）
  - その他のカードは cg.api の基礎damageフィールドによる汎用計算（可変打点は拾わない=下振れ近似）
"""
from __future__ import annotations

import math
from collections import Counter

GRASS = 1  # cg.api.EnergyType.GRASS

# リーサル距離モデルの定数
SETUP_KO_TURNS = 4   # ワザが1つも撃てない盤面のKO想定ターン（セットアップペナルティ）
D_CAP = 24.0         # 距離の上限（発散防止）
D_MAX = 12.0         # Φ正規化の分母

_CARD = None  # cardId -> CardData（遅延構築・プロセス内キャッシュ）
_ATK = None   # attackId -> Attack


def _tables():
    global _CARD, _ATK
    if _CARD is None:
        import cg.api as api  # 訓練プロセスでは既ロードのcgインスタンスを共有
        _CARD = {c.cardId: c for c in api.all_card_data()}
        _ATK = {a.attackId: a for a in api.all_attack()}
    return _CARD, _ATK


def _board(state: dict, pi: int) -> list[dict]:
    """player pi の表向き全ポケモン。activeは[None](セットアップ裏向き)があり得る。"""
    p = state["players"][pi]
    return [pk for pk in (p.get("active") or []) + (p.get("bench") or []) if pk is not None]


def _active(state: dict, pi: int) -> dict | None:
    act = state["players"][pi].get("active") or []
    return act[0] if act and act[0] is not None else None


def _grass_entries(state: dict, pi: int) -> int:
    return sum(
        sum(1 for e in (pk.get("energies") or []) if e == GRASS)
        for pk in _board(state, pi)
    )


def _cost_satisfied(cost, energies) -> bool:
    """有色要求はタイプ一致、無色(0)は任意エネ充当。energiesはエントリ数（倍化込み）。"""
    if len(energies) < len(cost):
        return False
    need = Counter(t for t in cost if t != 0)
    have = Counter(energies)
    return all(have.get(t, 0) >= n for t, n in need.items())


def _generic_damage(pk: dict) -> int:
    """カードデータの基礎damageによる汎用最大打点（コスト充足ワザのみ）。"""
    card, atk = _tables()
    c = card.get(pk.get("id"))
    if c is None:
        return 0
    en = pk.get("energies") or []
    best = 0
    for aid in c.attacks:
        a = atk.get(aid)
        if a is not None and _cost_satisfied(list(a.energies), en):
            best = max(best, int(a.damage or 0))
    return best


def _best_damage(state: dict, pi: int) -> int:
    """player pi のバトル場が今出せる最大打点。検証済みIDは厳密式、他は汎用。"""
    act = _active(state, pi)
    if act is None:
        return 0
    en = act.get("energies") or []
    cid = act.get("id")
    best = _generic_damage(act)
    if cid == 150 and len(en) >= 2:  # カミツオロチex みつあめストーム(無無)
        best = max(best, 30 + 30 * _grass_entries(state, pi))
    elif cid == 96 and sum(1 for e in en if e == GRASS) >= 3:  # オーガポンex まんようしぐれ(草3)
        opp_act = _active(state, 1 - pi)
        both = len(en) + len((opp_act.get("energies") or []) if opp_act else [])
        best = max(best, 30 + 30 * both)
    elif cid == 93 and _cost_satisfied([GRASS], en):  # カミッチュ Do the Wave(草1)
        bench_n = len([pk for pk in state["players"][pi].get("bench") or [] if pk is not None])
        best = max(best, 20 * bench_n)
    return best


def _lethal_distance(state: dict, pi: int) -> float:
    """player pi が残りサイドを取り切る推定ターン数（単調・粗いモデル）。"""
    prizes = len(state["players"][pi].get("prize") or [])
    if prizes <= 0:
        return 0.0
    opp_act = _active(state, 1 - pi)
    dmg = _best_damage(state, pi)
    target_hp = max(10, opp_act.get("hp") or 10) if opp_act is not None else 60
    ko_turns = math.ceil(target_hp / dmg) if dmg > 0 else SETUP_KO_TURNS
    prizes_per_ko = 1
    if opp_act is not None:
        card, _ = _tables()
        c = card.get(opp_act.get("id"))
        if c is not None and getattr(c, "ex", False):
            prizes_per_ko = 2
    kos_needed = math.ceil(prizes / prizes_per_ko)
    return min(float(ko_turns * kos_needed), D_CAP)


def phi_side(state: dict, me: int) -> float:
    """o1: サイドレース位置。自分の残りサイドが少ないほど高い。[-1,1]"""
    my_rem = len(state["players"][me].get("prize") or [])
    opp_rem = len(state["players"][1 - me].get("prize") or [])
    return (opp_rem - my_rem) / 6.0


def phi_lethal(state: dict, me: int) -> float:
    """o2/o3/o4: リーサル距離差。自分が先に取り切れるほど高い。[-1,1]"""
    d_me = _lethal_distance(state, me)
    d_opp = _lethal_distance(state, 1 - me)
    return max(-1.0, min(1.0, (d_opp - d_me) / D_MAX))


PHI_FUNCS = {"side": phi_side, "lethal": phi_lethal}
