"""フェーズ3: 盤面算術ラベル L-A〜L-F（決定的関数・新ロールアウト不要）。

「リーサル・レース・生存ターン」といった**盤面の算術**が凍結表現から線形に取り出せるかを
測るためのラベル。既存バッテリーデータセットの生 obs に適用するだけで、試合は回さない。

═══════════════════════════════════════════════════════════════════════════
仮定（ユーザー確定・変更禁止。orders/C1.md REV:9）— 「エネと技だけの素の算術」
═══════════════════════════════════════════════════════════════════════════

A1. **打点は `Attack.damage` の印刷値のみ**。ワザ本文のスケーリング（「エネの数×30」
    「相手のダメカン×10」等）・追加効果・コイン判定は一切考慮しない。
    実例: Teal Mask Ogerpon ex「Myriad Leaf Shower」は damage=30 と記録されるが、
    実戦の打点は装着エネに依存する。**この乖離は仕様であり、後述の「実現照合」で
    定量化して報告する**。
A2. **弱点・抵抗力は適用しない**（×2 も −30 もしない）。カード属性であってエネ/技では
    ないため「素の算術」から外す。感度は実現照合で weakness 適用版と並走して測り報告する。
A3. **トレーナーズ・特性・どうぐの補正なし**。ダメカン移動・回復・ベンチ狙撃も無視。
A4. **エネ装着は1枚/ターン・進化は1段/ターン**（L-E のターン換算に使う）。
A5. 「使用可能な技」＝**現在装着しているエネで支払える技**。無色(COLORLESS)は任意のエネで
    支払える。RAINBOW は全タイプとして、TEAM_ROCKET は PSYCHIC/DARKNESS として支払える。
    支払い可能性は最大二部マッチングで厳密に判定する（貪欲法だと取りこぼす）。
A6. **打点0の技は「攻撃手段なし」として扱う**（脅威・KO計算に用いない）。
A7. サイド取得枚数は megaEx=3 / ex=2 / それ以外=1（SDK 仕様どおり）。
A8. 相手の手札・ベンチからの介入（入れ替え・ボスの指令等）は考慮しない。
    「現アクティブ同士の交換が継続する」という L-D の仮定もこれに含まれる。

═══════════════════════════════════════════════════════════════════════════
端例の扱い（全列挙）
═══════════════════════════════════════════════════════════════════════════

E1. 相手に使用可能な打点技が1つも無い → L-A は「4+」（脅威なし）
E2. 自分に使用可能な打点技が1つも無い → L-C は「4+」・L-B は 0
E3. 自/相手のアクティブが不在（きぜつ後の入替選択中・セットアップ中）
    → L-A / L-B / L-C / L-D は**欠測**（-1）
E4. ベンチが空 → L-E は**欠測**（-1）
E5. ベンチのポケモンに打点技が無い → カードデータの進化先（evolvesFrom 一致）を
    **最大2段まで**探索し、打点技を持つ最近形までの段数を必要進化数とする。
    2段以内に見つからなければそのベンチは候補から除外（全員除外なら欠測）
E6. L-D で自/相手が攻撃不能（E1/E2）→ そちら側の所要ターンを INF(99) 扱いにして
    符号を決める。量（magnitude）は ±99 でクリップして保存する
E7. deckCount が None → L-F は欠測
E8. HP が None/0 以下のアクティブ → 不在として E3 と同様に扱う

**未解決の解釈（親の裁定を仰ぐ・関門で提出）**: L-E の「必要進化数」は仕様表に
定義が無いため E5 のように定めた（「打点技を持つ最近形までの段数」）。デッキ構成を
使わずカードデータだけで決まる読み方を採ったが、別解釈（例: 常に最終進化まで）も
ありうる。
"""
from __future__ import annotations

import math
from functools import lru_cache

INF_TURNS = 99
TURN_CLASSES = ("1", "2", "3", "4+")          # L-A / L-C
PREP_CLASSES = ("0", "1", "2", "3+")          # L-E
RACE_CLASSES = ("faster(自分が先に取り切る)", "tie", "slower")   # L-D

# EnergyType（cg/api.py と同値）
E_COLORLESS, E_PSYCHIC, E_DARKNESS = 0, 5, 7
E_RAINBOW, E_TEAM_ROCKET = 10, 11

# L-F のビン境界（ターン）。**測定前に固定した**（prereg に記載）。
# 山札クロック = 残り山札 ÷ 教師の平均ドロー枚数/ターン。
# 定数は全900試合で実測: 32,028ドロー / 5,821自ターン = 5.5021 枚/ターン
#   （**セットアップの初手7枚とマリガンは除外**。含めると 7.9枚/T になり時計が倍近く狂う）
# ビンは 900試合の実分布（p25=3.45 / p50=5.09 / p75=6.91）に合わせ、
# 4クラスがほぼ均等（27/21/21/30%）になる丸め値に固定した。ビンは仕様表に定義が無く
# C1 の裁量だが、退化クラスを作らないことが目的（測定前に固定・以後変更しない）。
MEASURED_DRAWS_PER_TURN = 5.5021
DECK_CLOCK_BINS = (3.5, 5.0, 6.5)             # → {≤3.5, 3.5-5, 5-6.5, 6.5+} の4順序クラス
DECK_CLOCK_CLASSES = ("<=3.5T", "3.5-5T", "5-6.5T", "6.5T+")


# --------------------------------------------------------------- カードデータ

@lru_cache(maxsize=1)
def _tables():
    from ..envs import sdk_adapter
    return sdk_adapter.card_table(), sdk_adapter.attack_table()


@lru_cache(maxsize=1)
def _evolution_index() -> dict[str, list[int]]:
    """進化元カード名 -> その進化先 cardId のリスト（カードデータのみから構築）。"""
    cards, _ = _tables()
    out: dict[str, list[int]] = {}
    for c in cards.values():
        if c.evolvesFrom:
            out.setdefault(str(c.evolvesFrom), []).append(int(c.cardId))
    return out


def _can_pay_one(attached: int, cost: int) -> bool:
    """装着エネ1個が cost 1個を支払えるか（A5）。"""
    if cost == E_COLORLESS:
        return True
    if attached == cost:
        return True
    if attached == E_RAINBOW:
        return True
    if attached == E_TEAM_ROCKET and cost in (E_PSYCHIC, E_DARKNESS):
        return True
    return False


def can_pay(cost: list[int], attached: list[int]) -> bool:
    """コスト全体を装着エネで支払えるか（最大二部マッチングで厳密判定・A5）。"""
    if not cost:
        return True
    if len(attached) < len(cost):
        return False
    match_of_attached: dict[int, int] = {}      # attached idx -> cost idx

    def augment(ci: int, seen: set[int]) -> bool:
        for ai, a in enumerate(attached):
            if ai in seen or not _can_pay_one(int(a), int(cost[ci])):
                continue
            seen.add(ai)
            if ai not in match_of_attached or augment(match_of_attached[ai], seen):
                match_of_attached[ai] = ci
                return True
        return False

    for ci in range(len(cost)):
        if not augment(ci, set()):
            return False
    return True


def max_usable_damage(card: dict | None, apply_weakness_vs: dict | None = None) -> int:
    """装着エネで撃てる技の最大打点（A1/A5/A6）。撃てない・打点0のみなら 0。

    apply_weakness_vs は**診断専用**（A2 の感度確認）。本番ラベルでは None のまま使う。
    """
    if not card:
        return 0
    cards, attacks = _tables()
    cd = cards.get(int(card.get("id", 0)))
    if cd is None:
        return 0
    attached = [int(e) for e in (card.get("energies") or [])]
    best = 0
    for aid in (cd.attacks or []):
        atk = attacks.get(int(aid))
        if atk is None or int(atk.damage) <= 0:
            continue
        if not can_pay([int(e) for e in (atk.energies or [])], attached):
            continue
        dmg = int(atk.damage)
        if apply_weakness_vs is not None:
            dmg = _with_weakness(dmg, cd, apply_weakness_vs)
        best = max(best, dmg)
    return best


def _with_weakness(dmg: int, attacker_cd, defender_card: dict) -> int:
    """診断用（A2の感度確認）。本番ラベルでは呼ばれない。"""
    cards, _ = _tables()
    dcd = cards.get(int(defender_card.get("id", 0)))
    if dcd is None:
        return dmg
    if dcd.weakness is not None and int(dcd.weakness) == int(attacker_cd.energyType):
        return dmg * 2
    if dcd.resistance is not None and int(dcd.resistance) == int(attacker_cd.energyType):
        return max(0, dmg - 30)
    return dmg


def prize_value(card: dict | None) -> int:
    """その ポケモンを倒したとき取れるサイド枚数（A7）。"""
    if not card:
        return 1
    cards, _ = _tables()
    cd = cards.get(int(card.get("id", 0)))
    if cd is None:
        return 1
    if getattr(cd, "megaEx", False):
        return 3
    if getattr(cd, "ex", False):
        return 2
    return 1


# --------------------------------------------------------------- 個別ラベル

def _turn_class(turns: int) -> int:
    """1,2,3,4+ を 0..3 に。"""
    return min(max(turns, 1), 4) - 1


def _active_of(cur: dict, pi: int) -> dict | None:
    ps = (cur.get("players") or [{}, {}])[pi]
    arr = ps.get("active") or []
    card = arr[0] if arr else None
    if not card:
        return None
    hp = card.get("hp")
    if hp is None or int(hp) <= 0:          # E8
        return None
    return card


def _turns_to_ko(target_hp: int, damage: int) -> int:
    """打点 damage で HP target_hp を削り切るターン数。撃てないなら INF_TURNS。"""
    if damage <= 0:
        return INF_TURNS
    return max(1, math.ceil(target_hp / damage))


def _bench_prep_turns(cur: dict, me: int) -> int | None:
    """L-E: 各ベンチの (必要進化数 + max(0, 必要エネ − 装着済)) の最小値（E4/E5）。"""
    cards, attacks = _tables()
    bench = (cur.get("players") or [{}, {}])[me].get("bench") or []
    bench = [b for b in bench if b]
    if not bench:
        return None                                     # E4
    best: int | None = None
    for b in bench:
        cd = cards.get(int(b.get("id", 0)))
        if cd is None:
            continue
        attached_n = len(b.get("energies") or [])
        cand = _prep_for_card(cd, attached_n, depth=0)
        if cand is not None:
            best = cand if best is None else min(best, cand)
    return best                                          # 全滅なら None（E5）


def _prep_for_card(cd, attached_n: int, depth: int) -> int | None:
    """cd（またはその進化先・最大2段）が打点技を撃てるまでのターン数。"""
    _, attacks = _tables()
    if depth > 2:
        return None
    shortfalls = []
    for aid in (cd.attacks or []):
        atk = attacks.get(int(aid))
        if atk is None or int(atk.damage) <= 0:
            continue
        need = len(atk.energies or [])
        shortfalls.append(max(0, need - attached_n))
    if shortfalls:
        return depth + min(shortfalls)
    # 打点技が無い → 進化先を探す（E5）
    cards, _ = _tables()
    best: int | None = None
    for nxt_id in _evolution_index().get(str(cd.name), []):
        nxt = cards.get(nxt_id)
        if nxt is None:
            continue
        sub = _prep_for_card(nxt, attached_n, depth + 1)
        if sub is not None:
            best = sub if best is None else min(best, sub)
    return best


# --------------------------------------------------------------- 決定1件

def labels_for_obs(obs: dict, draws_per_turn: float) -> dict:
    """1決定ぶんの L-A〜L-F。値は順序クラスの index（欠測は -1）。"""
    cur = obs.get("current") or {}
    if not cur or not (cur.get("players") or []):
        return _missing()
    me = int(cur.get("yourIndex", 0))
    opp = 1 - me
    P = cur["players"]

    my_act = _active_of(cur, me)
    op_act = _active_of(cur, opp)

    out: dict = {}

    my_dmg = max_usable_damage(my_act)
    op_dmg = max_usable_damage(op_act)

    # --- L-A: 自アクティブ残存ターン ---
    if my_act is None or op_act is None:                       # E3
        out["la_survive_turns"] = -1
        la_raw = INF_TURNS
    else:
        la_raw = _turns_to_ko(int(my_act["hp"]), op_dmg)        # E1 → INF
        out["la_survive_turns"] = _turn_class(la_raw)

    # --- L-C: KOまでの自ターン数 ---
    if my_act is None or op_act is None:
        out["lc_ko_turns"] = -1
        lc_raw = INF_TURNS
    else:
        lc_raw = _turns_to_ko(int(op_act["hp"]), my_dmg)        # E2 → INF
        out["lc_ko_turns"] = _turn_class(lc_raw)

    # --- L-B: 今ターンのリーサル ---
    if my_act is None or op_act is None:
        out["lb_lethal"] = -1
    else:
        my_prizes = len(P[me].get("prize") or [])
        gained = prize_value(op_act)
        out["lb_lethal"] = int(
            my_dmg >= int(op_act["hp"]) and gained >= my_prizes)

    # --- L-D: サイドレース差分 ---
    if my_act is None or op_act is None:
        out["ld_race_sign"] = -1
        out["ld_race_diff"] = -999
    else:
        my_prizes = len(P[me].get("prize") or [])
        op_prizes = len(P[opp].get("prize") or [])
        my_kos = math.ceil(my_prizes / max(1, prize_value(op_act)))
        op_kos = math.ceil(op_prizes / max(1, prize_value(my_act)))
        my_turns = INF_TURNS if lc_raw >= INF_TURNS else my_kos * lc_raw
        op_turns = INF_TURNS if la_raw >= INF_TURNS else op_kos * la_raw
        diff = my_turns - op_turns                              # E6
        out["ld_race_diff"] = int(max(-INF_TURNS, min(INF_TURNS, diff)))
        out["ld_race_sign"] = 0 if diff < 0 else (1 if diff == 0 else 2)

    # --- L-E: ベンチ準備ターン ---
    prep = _bench_prep_turns(cur, me)
    out["le_bench_prep"] = -1 if prep is None else min(prep, 3)

    # --- L-F: 山札の時計 ---
    dc = P[me].get("deckCount")
    if dc is None or draws_per_turn <= 0:                       # E7
        out["lf_deck_clock"] = -1
        out["lf_deck_clock_turns"] = -1.0
    else:
        clock = float(dc) / draws_per_turn
        out["lf_deck_clock_turns"] = round(clock, 3)
        cls = 0
        for b in DECK_CLOCK_BINS:
            if clock > b:
                cls += 1
        out["lf_deck_clock"] = cls
    return out


def _missing() -> dict:
    return {"la_survive_turns": -1, "lb_lethal": -1, "lc_ko_turns": -1,
            "ld_race_sign": -1, "ld_race_diff": -999, "le_bench_prep": -1,
            "lf_deck_clock": -1, "lf_deck_clock_turns": -1.0}


LABEL_KEYS = ("la_survive_turns", "lb_lethal", "lc_ko_turns",
              "ld_race_sign", "le_bench_prep", "lf_deck_clock")
N_CLASSES = {"la_survive_turns": 4, "lb_lethal": 2, "lc_ko_turns": 4,
             "ld_race_sign": 3, "le_bench_prep": 4, "lf_deck_clock": 4}


def compute_arithmetic_labels(rec: dict, draws_per_turn: float) -> list[dict]:
    """1試合の決定列に対するラベル（rec["decisions"] と同順・同数）。"""
    return [labels_for_obs(d["obs"], draws_per_turn) for d in rec["decisions"]]


# --------------------------------------------------------------- 定数の実測

def measure_draws_per_turn(recs: list[dict]) -> dict:
    """L-F の定数: 教師（自分側）の平均ドロー枚数/自ターン を実測する。

    **セットアップ（最初の TURN_START より前）の初手7枚とマリガンは除外する。**
    含めると「1試合1回きりの7枚」が平均5ターンの分母で割られて時計が倍近く狂う
    （実測: 含めると 7.74枚/T・除くと後述の値）。時計は「1ターン進むごとに山札が
    どれだけ減るか」の限界レートでなければ意味を持たない。

    参考として setup 込みの値と、deckCount の実減少レートも併記する。
    """
    n_draw = n_turn = 0
    n_draw_with_setup = 0
    for rec in recs:
        side = rec["meta"]["side"]
        started = False
        for pair in rec["timeline"]:
            ev = pair[side] if pair[side] is not None else pair[1 - side]
            if ev is None:
                continue
            t = int(ev.get("type", -1))
            pi = ev.get("playerIndex")
            if t == 2:
                started = True
            if pi is None or int(pi) != side:
                continue
            if t == 4:
                n_draw_with_setup += 1
                if started:
                    n_draw += 1
            elif t == 2:
                n_turn += 1
    return {"draws_after_setup": n_draw, "my_turns": n_turn,
            "draws_per_turn": round(n_draw / n_turn, 4) if n_turn else 0.0,
            "draws_incl_setup": n_draw_with_setup,
            "draws_per_turn_incl_setup": (
                round(n_draw_with_setup / n_turn, 4) if n_turn else 0.0)}
