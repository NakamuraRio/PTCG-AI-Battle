"""フェーズ4 (REV:13/D15): オラクル特徴の計算部（**torch 非依存**）。

提出物へインライン同梱できるよう、numpy と `lethal_oracle` だけに依存する
（`decision_gate` の前例に倣う）。エンコーダ側（soft_distill_v3/features.py）は
ここを呼ぶだけにして、torch を持ち込まない。

════════════════════════════════════════════════════════════════════
入れる特徴（ユーザー承認済み・orders REV:13）
════════════════════════════════════════════════════════════════════

候補レベル [n_options, CAND_ORACLE_DIM=6]（**攻撃候補とボス対象候補のみ非ゼロ**）:
  f1  damage_now / 340                     厳密打点（レベル1で一致率100%を実測）
  f2  (damage_now − 相手アクティブ残HP)/340 マージン（clip ±1）
  f3  確実KOフラグ                          打点 ≥ 残HP ∧ 護り効果なし
  f4  確実リーサルフラグ                     f3 ∧ そのKOで自分の残りサイドを取り切る
  f5a ボス対象へのマージン/340              ボス選択肢（対象＝相手ベンチ）のとき
  f5b ボス対象への確実リーサルフラグ

状態レベル [STATE_ORACLE_DIM=3]（v3.5・D17）:
  f6a min床 / 600        追加装着なしで今出せる最大打点（床の信頼性 98.6% を実測）
  f6b 確実帯フラグ        相手アクティブ残HP ≤ min（実KO 87.6%・清浄条件）
  f6c 状態マージン        (min床 − 相手アクティブ残HP)/600（clip ±1）

**スケールは /340 → /600 に変更（v3.5・D17）**。このデッキの打点は最大 480+ に達し、
±340 では非ゼロ候補の 10.7% が clip で飽和していた（f2 の追随検査で切り分け済み）。

**max と区間内相対位置は入れない**（P(実現≤max)=51.1%・較正曲線が非単調で、
リスク判定の根拠にならないと実測済み。親裁定 REV:13）。
山札の時計は C6 完成後に合流（今回は枠も取らない）。

════════════════════════════════════════════════════════════════════
他デッキで動かしたときの挙動（相手プールのBC重みが同じエンコーダを通る）
════════════════════════════════════════════════════════════════════
打点式は attackId 分岐で、未知の技は**印刷値**にフォールバックする。したがって
他デッキでは「印刷値ベースの近似値」が入る（誤りではないが精度は落ちる）。
旧スキーマの重みはこの列をゼロ埋めで無視するので、既存の測定には影響しない。
"""
from __future__ import annotations

import numpy as np

from . import lethal_oracle as LO
from . import tier2_lethal as T2

CAND_ORACLE_DIM = 6
STATE_ORACLE_DIM = 3          # v3.5: f6c（状態マージン）を追加
# v3.5(D17): 340 → 600。最大打点 480+ に対し ±340 では 10.7% が飽和していた。
DMG_SCALE = 600.0
BOSS_ORDERS = LO.BOSS_ORDERS
OPT_ATTACK = 13


def _clip1(x: float) -> float:
    return max(-1.0, min(1.0, x))


def _card_of_option(cur: dict, opt: dict, me: int) -> dict | None:
    """ボス選択肢が指す相手ポケモン（area=5 ベンチ / 4 アクティブ）を引く。"""
    area, index = opt.get("area"), opt.get("index")
    if area is None or index is None:
        area = opt.get("inPlayArea")
        index = opt.get("inPlayIndex")
    if area is None or index is None:
        return None
    pi = opt.get("playerIndex")
    pi = (1 - me) if pi is None else int(pi)
    key = {4: "active", 5: "bench"}.get(int(area))
    if key is None:
        return None
    players = cur.get("players") or []
    if not 0 <= pi < len(players):
        return None
    arr = players[pi].get(key) or []
    return arr[int(index)] if 0 <= int(index) < len(arr) else None


def candidate_oracle_features(obs: dict, shield_lookup=None) -> np.ndarray:
    """候補ごとの [f1, f2, f3, f4, f5a, f5b]。攻撃/ボス対象以外は全ゼロ。"""
    sel = obs.get("select") or {}
    options = sel.get("option") or []
    out = np.zeros((len(options), CAND_ORACLE_DIM), dtype=np.float32)
    if not options:
        return out
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return out
    me = int(cur.get("yourIndex", 0))
    ps, op = players[me], players[1 - me]
    arr = ps.get("active") or []
    attacker = arr[0] if arr else None
    opp_arr = op.get("active") or []
    opp_active = opp_arr[0] if opp_arr else None
    my_prizes = len(ps.get("prize") or [])

    def shield_of(mon: dict | None) -> int:
        if shield_lookup is None or not mon:
            return 0
        return int(shield_lookup(mon.get("serial")))

    # --- f1〜f4: 攻撃候補 ---
    has_attack = any(int(o.get("type", -1)) == OPT_ATTACK for o in options)
    if has_attack and attacker is not None and opp_active is not None:
        hp = int(opp_active.get("hp") or 0)
        sh = shield_of(opp_active)
        guard = LO._defensive_shield(opp_active, int(attacker.get("id", 0)), hp,
                                     obs=obs)
        gain = LO.effective_prize_gain(opp_active)   # Legacy Energy 込み
        for i, o in enumerate(options):
            if int(o.get("type", -1)) != OPT_ATTACK:
                continue
            aid = o.get("attackId")
            if not aid:
                continue
            dmg = LO.damage_against(int(aid), obs, opp_active, False, shield=sh)
            ko = dmg >= hp and hp > 0 and guard is None
            out[i, 0] = _clip1(dmg / DMG_SCALE)
            out[i, 1] = _clip1((dmg - hp) / DMG_SCALE)
            out[i, 2] = 1.0 if ko else 0.0
            out[i, 3] = 1.0 if (ko and gain > 0 and gain >= my_prizes > 0) else 0.0

    # --- f5: ボス呼び出しの対象候補 ---
    effect_id = int((sel.get("effect") or {}).get("id", 0) or 0)
    ctx_id = int((sel.get("contextCard") or {}).get("id", 0) or 0)
    if attacker is not None and BOSS_ORDERS in (effect_id, ctx_id):
        usable = LO.usable_attacks(obs)
        for i, o in enumerate(options):
            target = _card_of_option(cur, o, me)
            if not target:
                continue
            thp = int(target.get("hp") or 0)
            if thp <= 0:
                continue
            sh = shield_of(target)
            # **引きずり出した後の盤面**で測る。まんようしぐれの打点は相手の
            # バトル場のエネ数にも依存するので、いま前にいる相手のエネで測ると
            # 出ない打点を確定と判定してしまう（2026-08-10 実測で顕在化）。
            board = LO.obs_with_opponent_active(obs, int(o.get("index", -1))) \
                if int(o.get("area", -1)) == 5 else obs
            best = max((LO.damage_against(a, board, target, False, shield=sh)
                        for a in usable), default=0)
            guard = LO._defensive_shield(target, int(attacker.get("id", 0)),
                                         thp, obs=board)
            ko = best >= thp and guard is None
            gain = LO.effective_prize_gain(target)   # Legacy Energy 込み
            out[i, 4] = _clip1((best - thp) / DMG_SCALE)
            out[i, 5] = 1.0 if (ko and gain > 0 and gain >= my_prizes > 0) else 0.0
    return out


def state_oracle_features(obs: dict, shield_lookup=None) -> np.ndarray:
    """状態レベル [f6a min床/600, f6b 確実帯フラグ, f6c 状態マージン/600]。"""
    out = np.zeros(STATE_ORACLE_DIM, dtype=np.float32)
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return out
    me = int(cur.get("yourIndex", 0))
    arr = players[me].get("active") or []
    opp_arr = players[1 - me].get("active") or []
    if not (arr and arr[0]) or not (opp_arr and opp_arr[0]):
        return out
    opp_active = opp_arr[0]
    sh = 0
    if shield_lookup is not None:
        sh = int(shield_lookup(opp_active.get("serial")))
    td = LO.damage_turn(obs, shield=sh)
    hp = int(opp_active.get("hp") or 0)
    out[0] = _clip1(td["min"] / DMG_SCALE)
    out[1] = 1.0 if (hp > 0 and hp <= td["min"]) else 0.0
    # f6c: 状態レベルのマージン。編集（相手HPの増減）に**連続的に**追随するので、
    # 2値の f6b では出せない用量反応をここで持たせる（D17）。
    out[2] = _clip1((td["min"] - hp) / DMG_SCALE) if hp > 0 else 0.0
    return out


# ═══════════════════════════════════════════════════════════════════════
# フェーズ7 T24: 逃げ信号の**損失側**の材料（REV:23 / D28）
#
# 重要: これらは **v3_5 スキーマには配線しない**。指令の順序が
# 「①材料 → ②ルールでA/B → ③NNへ移すか判断」であり、価値が確定する前に
# スキーマを動かすと C5 の再エンコードを無駄に走らせることになるため。
# 現時点の消費者は T25 の逃げルール（`lethal_override` と同じ形の A/B 装置）。
#
# 脅威側（f9a/b/c・f10b・f11a）は C3（KO予測）と C6（束縛判定）の納品待ち。
#
# スケールは @legacy9 の 120試合・4,611決定で実測した分布から決めた
# （推測値を置かない）:
#   自アクティブの実効エネ  中央2 / p90 6 / p99 12 / 最大16   → /12
#   自アクティブのサイド価値 中央2 / 最大2（ex）              → /3（megaEx=3 を上限に）
#   にげるで捨てる枚数      中央1 / p99 3 / 最大3             → /3
#   交代後の最大打点        中央0 / p90 270 / p99 540 / 最大1140 → /600（DMG_SCALE と共通）
#   交代による打点低下      中央60 / p90 210 / p99 420 / 最大960 → /600
# ═══════════════════════════════════════════════════════════════════════

RETREAT_LOSS_DIM = 5      # f9d(2) + f10a(2) + f10c(1)
PROMOTION_CAND_DIM = 2    # f11b, f11c
ENERGY_SCALE = 12.0       # 実効エネの p99
PRIZE_SCALE = 3.0         # megaEx の 3 が上限
CARDS_SCALE = 3.0         # にげるコストの実測上限


def _loss_of(mon: dict | None) -> tuple[float, float]:
    """そのポケモンを失う損失。(サイド価値, 積んでいる実効エネ数)。

    「取られるサイド」は相手が得る枚数なので `prize_value`（Legacy Energy の
    減算は**相手側の話ではない**ので使わない）。エネは再構築コストの代理。
    """
    if not mon:
        return 0.0, 0.0
    return (float(LO.prize_value(int(mon.get("id", 0)))),
            float(len(mon.get("energies") or [])))


def retreat_loss_features(obs: dict, shield_lookup=None) -> np.ndarray:
    """状態レベルの損失側特徴 [f9d_prize, f9d_energy, f10a_cards, f10a_dmgdrop, f10c]。

    f9d  … 今のバトル場を失う損失（サイド価値 / 積んでいる実効エネ）
    f10a … にげるコストで失うもの（捨てる枚数 / それによる打点低下量）
    f10c … 交代後に出せる最大打点（＝逃げても攻撃機会をどれだけ残せるか）

    にげられない盤面（エネ不足・ベンチ無し・既に にげた・状態異常）では
    f10a/f10c を **0 のまま**返す。f9d だけは常に入る（失う損失は逃げ可否と無関係）。
    """
    out = np.zeros(RETREAT_LOSS_DIM, dtype=np.float32)
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return out
    me = int(cur.get("yourIndex", 0))
    ps, op = players[me], players[1 - me]
    active = (ps.get("active") or [None])[0]
    if not active:
        return out
    pv, ev = _loss_of(active)
    out[0] = _clip1(pv / PRIZE_SCALE)
    out[1] = _clip1(ev / ENERGY_SCALE)

    ok, _why = T2.can_retreat(obs)
    if not ok:
        return out
    opp_active = (op.get("active") or [None])[0]
    if not opp_active:
        return out
    sh = int(shield_lookup(opp_active.get("serial"))) if shield_lookup else 0
    cards, _ = LO._tables()
    cd = cards.get(int(active.get("id", 0)))
    plan = T2.plan_retreat_discard(active, int((cd.retreatCost or 0) if cd else 0),
                                   LO.meganium_in_play(ps))
    if plan is None:
        return out
    out[2] = _clip1(plan["cards"] / CARDS_SCALE)

    before = max((LO.damage_against(a, obs, opp_active, False, shield=sh)
                  for a in LO.usable_attacks(obs)), default=0)
    best_after = 0
    bench = [b for b in (ps.get("bench") or []) if b]
    for bi in range(len(bench)):
        nxt = T2.obs_with_my_active(obs, bi)
        best_after = max(best_after,
                         max((LO.damage_against(a, nxt, opp_active, False, shield=sh)
                              for a in LO.usable_attacks(nxt)), default=0))
    out[3] = _clip1(max(0, before - best_after) / DMG_SCALE)
    out[4] = _clip1(best_after / DMG_SCALE)
    return out


def promotion_candidate_features(obs: dict, shield_lookup=None) -> np.ndarray:
    """候補レベル [n_options, 2] = [f11b 攻撃力, f11c 失う場合の損失]。

    昇格先の選択（にげる後 ctx=3 / KO後 ctx=4）でのみ非ゼロ。
    f11b … その子を前に出したときに相手バトル場へ出せる最大打点
    f11c … その子を失う場合の損失（サイド価値＋積んでいるエネ）。
            **2つを1列にまとめない** — 「殴れるが失うと痛い」と
            「殴れないが失っても安い」を線形結合で潰さないため
    """
    sel = obs.get("select") or {}
    options = sel.get("option") or []
    out = np.zeros((len(options), PROMOTION_CAND_DIM), dtype=np.float32)
    ctx = int(sel.get("context", -1))
    if ctx not in (T2.CTX_SWITCH, T2.CTX_TO_ACTIVE) or not options:
        return out
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return out
    me = int(cur.get("yourIndex", 0))
    ps, op = players[me], players[1 - me]
    # ctx=3 は「にげた後の自分の昇格」と「ボスの対象（相手ベンチ）」の二役。
    # playerIndex で判別する（実測: にげる由来141件が全て自分・ボス由来130件が
    # 全て相手・交差0）。相手側なら昇格候補ではないので触らない。
    if not all(int((o or {}).get("playerIndex", me)) == me for o in options):
        return out
    bench = [b for b in (ps.get("bench") or []) if b]
    opp_active = (op.get("active") or [None])[0]
    sh = (int(shield_lookup(opp_active.get("serial")))
          if (shield_lookup and opp_active) else 0)
    for i, o in enumerate(options):
        j = int((o or {}).get("index", -1))
        if int((o or {}).get("area", 5)) != 5 or not (0 <= j < len(bench)):
            continue
        target = bench[j]
        pv, ev = _loss_of(target)
        out[i, 1] = _clip1((pv / PRIZE_SCALE + ev / ENERGY_SCALE) / 2.0)
        if opp_active is None:
            continue
        nxt = T2.obs_with_my_active(obs, j, pay_retreat_cost=False)
        dmg = max((LO.damage_against(a, nxt, opp_active, False, shield=sh)
                   for a in LO.usable_attacks(nxt)), default=0)
        out[i, 0] = _clip1(dmg / DMG_SCALE)
    return out
