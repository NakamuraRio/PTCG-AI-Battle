"""山札切れオラクル: 「次の自ターン開始時に山札が何枚か」を厳密計算で当てる。

指令 orders/C6.md REV:1（decisions **D14**・ユーザー仕様）。設計様式は C1 の
`lethal_oracle.py` を踏襲する（仮定と端例を全列挙し、内訳をログとして返す）。

**正典は `decks/HydrapplePathA/デッキリスト.md` の「カード知識ベース」節**であり、
本ファイルの式はすべてそこから引いている（記憶からの推測を書かない）。
相手側の干渉札（自分の山札に触る札）は @legacy9 の9デッキ 540枚の
skills/attacks 本文を走査して確定し、知識ベースへ追記した上で使っている。

═══════════════════════════════════════════════════════════════════════════
用語（この定義で報告する）
═══════════════════════════════════════════════════════════════════════════

D_start(t) … 自分のターン t の TURN_START 時点・**必須ドローの前**の山札枚数。
              **山札切れ ⟺ D_start(t) == 0**（LogType.RESULT reason=2 と同義）
D_obs      … 自分の決定時点の観測 `deckCount`。ターン頭の決定なら必須ドロー**後**なので
              D_obs = D_start(今ターン) − 1
目標量     … **D_start(次の自ターン)**。ターン頭からの予測なので必須ドローの −1 は
              すでに D_obs に入っており、二重に引いてはならない

═══════════════════════════════════════════════════════════════════════════
山札増減の式（知識ベースから。Δ は「山札の増減」＝正なら増える）
═══════════════════════════════════════════════════════════════════════════

**(1) 手札を山札に戻して引き直す系 — 手札枚数依存。純増もあり得る**

| 札 | 引く枚数 draw | 新しい山札 |
|---|---|---|
| リーリエの決心 1227（サポート） | 自分のサイド残6枚なら **8**・他は **6** | max(0, D + (H−1) − draw) |
| ジャッジマン 1213（サポート・双方に効く） | **4** | max(0, D + (H−1) − 4) |
| アンフェアスタンプ 1080（グッズ・自分が打つ側） | **5** | max(0, D + (H−1) − 5) |

H は**打った札自身を含む**手札枚数。打った札はトラッシュへ行くので戻るのは H−1 枚。
したがって **リーリエで山札が純増するのは H ≥ 8**（サイド残6枚のときは H ≥ 10）。
「手札7枚以上で純増」ではない（H=7 で net 0）。この −1 のずれは実装で最も踏みやすい。

**(2) 山札から手札へ持ってくる系 — 純減（見つからなければ縮む）**

| 札 | 名目 Δ | 端例 |
|---|---|---|
| むしとりセット 1094 | **−2** | 上7枚に草ポケ/基本草が1枚以下なら −1 / 0。山札 < 7 でも同じ |
| ポケパッド 1152 / ハイパーボール 1121 / テラスタルオーブ 1127 | **−1** | 対象が山札に無ければ 0 |
| ポケギア3.0 1122 | **−1** | 上7枚にサポートが無ければ 0 |
| ヒカリ 1231（サポート） | **−3** | 山札に無い段があればその分だけ縮む |
| セレビィ「ときをめぐる」945（ワザ） | **−3** | 草ポケ＋スタジアムの合計。無ければ縮む |
| 夜のタンカ 1097 / スイレンのお世話 1184 | **0** | トラッシュ由来。山札に触らない |

**(3) 特性のドロー**

| 特性 | Δ | 条件 |
|---|---|---|
| みどりのまい（オーガポンex 96） | **−1** | 場のオーガポンex 1体につき1回・手札の基本草が必要 |
| じゅくせいチャージ（カミツオロチex 150） | **0** | 手札から付けて回復するだけ |
| さかてにとる（キチキギスex 140） | **−3** | 前の相手の番に自分のポケモンがきぜつ・番に1回 |

**(4) 相手が自分の山札に触る札（@legacy9 で存在するのはこの2枚だけ）**

| 札 | 採用デッキ | 自分の山札 |
|---|---|---|
| アンフェアスタンプ 1080 | dragapult / bc_marnies_grimmsnarl | max(0, D + H_自分 − **2**) |
| ロケット団のアーチャー 1217 | bc_rockets_mewtwo | max(0, D + H_自分 − **3**) |

いずれも**符号は原則プラス**（自分の手札が2〜3枚より多ければ山札が増える）＝
山札切れを**助ける**方向に働く。そして山札切れ負けが集中する **bc_mega_kangaskhan には
干渉札が1枚も無い**ので、あの対面の山札切れは完全に自分の消費だけで決まる。

═══════════════════════════════════════════════════════════════════════════
端例・観測の限界（レベル1で頻度を実測して報告する）
═══════════════════════════════════════════════════════════════════════════

O1. **ターン中に山札が0になっても負けではない**。山札切れはターン開始時にしか
    判定されない（AreaType.LOOKING があるので、むしとりセットは上7枚を LOOKING へ
    移す＝一時的に山札が7枚減る。実測でも PLAY 1094 の直後は Δ=−7 で、
    そのあと手札へ2枚・山札へ5枚戻って net −2 になる）。
O2. **どのグッズを打つかは方策依存**で、しかもターン中のドロー結果に依存するため
    原理的に厳密化できない（ユーザー仕様が誤差として許容している部分）。区間で束縛する。
O3. **相手の手札は見えない**ので 1080/1217 が飛んでくるかは予測できない。既定では
    点予測・区間の両方から除外し（フラグだけ立てる）、相手の助けを前提にしない。
O4. マダツボミ 235（dragapult 採用）の「次の相手の番、グッズを使えない」が効いている
    ターンは **グッズ由来の不確実性が消える**。この条件は `items_blocked` として
    公開ログから復元できる（実装は `DeckoutContext`）。
O5. 山札が足りないときの効果は「引けるだけ引く」に縮む。すべての式を
    `max(0, …)` で閉じているのはこのため。
O6. 設定フェーズ（turn 0）には SelectContext.DRAW_COUNT(38)＝相手のマリガン枚数ぶんの
    追加ドロー選択がある（実測18件・すべて turn 0）。turn ≥ 1 の予測には現れない。
"""
from __future__ import annotations

from functools import lru_cache

# --------------------------------------------------------------- カードID（正典）
BASIC_GRASS = 1
HYDRAPPLE_EX = 150        # カミツオロチex（じゅくせいチャージ・ドローなし）
OGERPON_EX = 96           # オーガポン みどりのめんex（みどりのまい・1ドロー）
FEZANDIPITI_EX = 140      # キチキギスex（さかてにとる・3ドロー）
CELEBI = 655              # セレビィ（ときをめぐる）

LILLIE = 1227             # リーリエの決心（サポート）
JUDGE = 1213              # ジャッジマン（サポート）
DAWN = 1231               # ヒカリ（サポート）
BOSS_ORDERS = 1182        # ボスの指令（サポート）
LANAS_AID = 1184          # スイレンのお世話（サポート）
BUG_CATCHING_SET = 1094   # むしとりセット
POKE_PAD = 1152           # ポケパッド
ULTRA_BALL = 1121         # ハイパーボール
TERA_ORB = 1127           # テラスタルオーブ
POKEGEAR = 1122           # ポケギア3.0
NIGHT_STRETCHER = 1097    # 夜のタンカ
UNFAIR_STAMP = 1080       # アンフェアスタンプ（ACE SPEC）
TR_ARCHER = 1217          # ロケット団のアーチャー（相手側の干渉札）
BUDEW = 235               # マダツボミ（相手側・グッズ禁止）

TRAVERSE_TIME = 945       # ときをめぐる（ワザ）

# --- (1) 手札を山札へ戻して引き直す札: card_id -> 引く枚数（自分が打つ側） ---
#     リーリエだけサイド枚数で分岐するので関数で解く
REFRESH_DRAW = {LILLIE: 6, JUDGE: 4, UNFAIR_STAMP: 5}
# --- 相手が打ったときに「自分」が引く枚数 ---
OPP_REFRESH_DRAW_TO_ME = {UNFAIR_STAMP: 2, TR_ARCHER: 3, JUDGE: 4}

# --- (2) 山札→手札のサーチ: card_id -> 名目の減り枚数 ---
SEARCH_COST = {BUG_CATCHING_SET: 2, POKE_PAD: 1, ULTRA_BALL: 1,
               TERA_ORB: 1, POKEGEAR: 1, DAWN: 3}
ATTACK_SEARCH_COST = {TRAVERSE_TIME: 3}
#: 実測の最頻値（`scripts/run_deckout_gate.py --census` が推定 → ここへ転記）。
#: 名目値は「効果テキストの上限」なので、対象が山札に無い／上7枚に無い分だけ縮む。
#: **train 分割（試合単位ハッシュ 70%）だけで推定する**。test へ漏らさないため。
SEARCH_COST_EMPIRICAL: dict[int, int] = {}
# --- (3) 特性のドロー: 特性を持つポケモンの card_id -> 引く枚数 ---
ABILITY_DRAW = {OGERPON_EX: 1, HYDRAPPLE_EX: 0, FEZANDIPITI_EX: 3}
# --- 山札に触らない札（明示しておく。「書き忘れ」と「0と確定」を区別するため） ---
DECK_NEUTRAL = {NIGHT_STRETCHER, LANAS_AID, BOSS_ORDERS}

SUPPORTERS_IN_DECK = (LILLIE, JUDGE, DAWN, BOSS_ORDERS, LANAS_AID)
ITEMS_IN_DECK = (BUG_CATCHING_SET, POKE_PAD, ULTRA_BALL, TERA_ORB,
                 POKEGEAR, NIGHT_STRETCHER, UNFAIR_STAMP)

# LogType / AreaType / SelectContext（cg/api.py と同値）
T_TURN_START, T_TURN_END = 2, 3
T_DRAW, T_DRAW_REVERSE = 4, 5
T_MOVE, T_MOVE_REVERSE = 6, 7
T_PLAY, T_ATTACH, T_EVOLVE = 10, 11, 12
T_ATTACK, T_HP_CHANGE, T_RESULT = 15, 16, 23
AREA_DECK, AREA_HAND = 1, 2
RESULT_REASON_DECKOUT = 2
OPT_PLAY, OPT_ABILITY, OPT_ATTACK = 7, 10, 13


@lru_cache(maxsize=1)
def _tables():
    from ..envs import sdk_adapter
    return sdk_adapter.card_table(), sdk_adapter.attack_table()


# --------------------------------------------------------------- 基本式

def refresh_draw_count(card_id: int, my_prizes: int) -> int:
    """手札を山札へ戻して引き直す札が「自分が引く枚数」。

    リーリエの決心(1227): 「自分のサイドの残り枚数が6枚なら、引く枚数は8枚になる」
    （知識ベース）。それ以外は6枚。ジャッジマン(1213)=4・アンフェアスタンプ(1080)=5。
    """
    cid = int(card_id)
    if cid == LILLIE:
        return 8 if int(my_prizes) == 6 else 6
    return REFRESH_DRAW[cid]


def after_refresh(deck: int, hand: int, draw: int) -> int:
    """手札を戻して draw 枚引いたあとの山札。

    hand は**打った札を含む**手札枚数（打った札はトラッシュへ行くので戻るのは hand−1）。
    山札が足りなければ引けるだけ引く（O5）ので max(0, …) で閉じる。
    """
    return max(0, int(deck) + int(hand) - 1 - int(draw))


def search_delta(card_id: int, deck: int, costs: dict[int, int] | None = None) -> int:
    """サーチ札の名目 Δ（負）。山札が足りなければその分だけ縮む。

    `costs` を渡すとその表を使う（実測の最頻値表 `SEARCH_COST_EMPIRICAL` を
    入れるための口。既定は知識ベースの名目値 `SEARCH_COST`）。
    """
    table = SEARCH_COST if costs is None else costs
    cost = table.get(int(card_id), 0)
    return -min(cost, max(0, int(deck)))


# --------------------------------------------------------------- 残りプールからのサーチ収量

_DECK_CSV = "decks/HydrapplePathA/deck.csv"


@lru_cache(maxsize=1)
def deck_ids() -> tuple[int, ...]:
    """自分の60枚のカードIDリスト（deck.csv＝提出物と同一のもの）。"""
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    ids: list[int] = []
    for line in (root / _DECK_CSV).read_text().splitlines():
        line = line.strip()
        if not line or not line[0].isdigit():
            continue
        ids.append(int(line.split(",")[0]))
    return tuple(ids)


def _seen_ids(obs: dict) -> list[int]:
    """自分の可視領域（手札・場・付いている札・トラッシュ・自分のスタジアム）のカードID。"""
    cur = obs["current"]
    me = int(cur["yourIndex"])
    ps = cur["players"][me]
    out: list[int] = []
    for c in (ps.get("hand") or []):
        if c:
            out.append(int(c.get("id", 0)))
    for c in (ps.get("discard") or []):
        if c:
            out.append(int(c.get("id", 0)))
    for z in ("active", "bench"):
        for p in (ps.get(z) or []):
            if not p:
                continue
            out.append(int(p.get("id", 0)))
            for sub in ("energyCards", "tools", "preEvolution"):
                for c in (p.get(sub) or []):
                    if c:
                        out.append(int(c.get("id", 0)))
    for c in (cur.get("stadium") or []):
        if c and int(c.get("playerIndex", -1)) == me:
            out.append(int(c.get("id", 0)))
    for c in (cur.get("looking") or []):
        if c and int(c.get("playerIndex", -1)) == me:
            out.append(int(c.get("id", 0)))
    return out


def remaining_pool(obs: dict) -> dict:
    """「山札 ＋ サイド」に残っているカードの内訳（IDのマルチセット）。

    サイドは裏向き（観測は `[null,…]` で枚数だけ）なので、山札の中身は
    **原理的に確定できない**。しかし「山札＋サイド」は60枚から可視領域を引けば
    厳密に分かる。したがって「ヒカリが2進化を持ってこられるか」は
    「プールに2進化が残っているか（＝上界）」と「サイド枚数より多く残っているか
    （＝下界・確定）」で挟める。これが本オラクルの中核の1つ。

    `consistent` … len(プール) == deckCount + サイド枚数 かどうか。ここが合わない
    観測（LOOKING 中など）では収量推定を使わず名目値へ落とす。**必ず率を報告する。**
    """
    import collections as _c
    cur = obs["current"]
    me = int(cur["yourIndex"])
    ps = cur["players"][me]
    pool = _c.Counter(deck_ids())
    pool.subtract(_c.Counter(_seen_ids(obs)))
    neg = sum(-v for v in pool.values() if v < 0)
    pool = _c.Counter({k: v for k, v in pool.items() if v > 0})
    deck_n = int(ps.get("deckCount", 0))
    prize_n = len(ps.get("prize") or [])
    total = sum(pool.values())
    hand = _c.Counter(int(c.get("id", 0)) for c in (ps.get("hand") or []) if c)
    return {"pool": pool, "deck_n": deck_n, "prize_n": prize_n,
            "pool_n": total, "negative": neg, "hand": hand,
            "consistent": bool(neg == 0 and total == deck_n + prize_n)}


def _card_flag(card_id: int, flag: str) -> bool:
    cards, _ = _tables()
    cd = cards.get(int(card_id))
    return bool(cd is not None and getattr(cd, flag, False))


def _is_pokemon(card_id: int) -> bool:
    cards, _ = _tables()
    cd = cards.get(int(card_id))
    return bool(cd is not None and int(cd.cardType) == 0)


def _is_grass_pokemon(card_id: int) -> bool:
    cards, _ = _tables()
    cd = cards.get(int(card_id))
    return bool(cd is not None and int(cd.cardType) == 0
                and int(cd.energyType) == 1)


def _card_type(card_id: int) -> int:
    cards, _ = _tables()
    cd = cards.get(int(card_id))
    return -1 if cd is None else int(cd.cardType)


def _count(pool, pred) -> int:
    return sum(v for k, v in pool.items() if pred(k))


def _p_all_in_prize(t: int, prize_n: int, pool_n: int) -> float:
    """t 枚すべてがサイドに埋まっている確率（＝山札から取れない確率）。

    サイドは「プールから一様にランダムな prize_n 枚」と交換可能なので
    超幾何で厳密に出せる（山札の順番もサイドの中身も同じシャッフルの産物）。
    """
    if t <= 0:
        return 1.0
    if t > prize_n:
        return 0.0
    from math import comb
    if pool_n <= 0 or t > pool_n:
        return 0.0
    return comb(prize_n, t) / comb(pool_n, t)


def _e_min_k_in_top(t: int, pool_n: int, look: int, cap: int) -> float:
    """山札の上 look 枚に含まれる対象の枚数を cap で切った期待値。

    上 look 枚は「プールから一様にランダムな look 枚」と交換可能（サイドと
    山札上部は同じシャッフルから来る）ので超幾何で出せる。
    """
    from math import comb
    if t <= 0 or pool_n <= 0:
        return 0.0
    look = min(look, pool_n)
    tot = comb(pool_n, look)
    e = 0.0
    for k in range(1, min(t, look) + 1):
        p = comb(t, k) * comb(pool_n - t, look - k) / tot
        e += min(k, cap) * p
    return e


def search_yield(card_id_or_attack: int, pool_info: dict,
                 is_attack: bool = False) -> dict:
    """サーチ札1枚が山札から持ってくる枚数の [下界, 点, 上界]。

    名目値（効果テキストの上限）ではなく、**残りプールの中身**から解く。
    実測で最も外れていたのはヒカリ(1231)で、名目 −3 に対し実現は平均 −2.49
    （223件・3枚取れたのは66.8%）。原因は「2進化が山札に残っていない」ことで、
    それはプールを数えれば分かる（サイドに埋まっている可能性ぶんが確率になる）。
    """
    pool = pool_info["pool"]
    N, P = pool_info["pool_n"], pool_info["prize_n"]
    cid = int(card_id_or_attack)

    def whole_deck(t: int, cap: int = 1) -> tuple[int, float, int]:
        """山札全体からのサーチ（対象が1枚でも山札にあれば cap まで取れる）。"""
        if t <= 0:
            return (0, 0.0, 0)
        p_get = 1.0 - _p_all_in_prize(t, P, N)
        lo = cap if t > P else 0
        return (lo, cap * p_get, cap)

    if is_attack:
        if cid == TRAVERSE_TIME:      # ときをめぐる: 草ポケ＋スタジアム 合計3枚
            t = _count(pool, lambda c: _is_grass_pokemon(c) or _card_type(c) == 4)
            hi = min(3, t)
            lo = max(0, min(3, t - P))
            return {"lo": lo, "point": _round_half_up(min(3.0, t * (1 - P / N)
                                                          if N else 0.0)),
                    "hi": hi, "targets": t}
        return {"lo": 0, "point": 0.0, "hi": 0, "targets": 0}

    if cid == DAWN:                   # ヒカリ: たね/1進化/2進化 を1枚ずつ
        lo = pt = hi = 0
        detail = {}
        for flag in ("basic", "stage1", "stage2"):
            t = _count(pool, lambda c, f=flag: _is_pokemon(c) and _card_flag(c, f))
            l, p, h = whole_deck(t, 1)
            lo += l
            pt += p
            hi += h
            detail[flag] = {"targets": t, "p_get": round(p, 4)}
        return {"lo": lo, "point": pt, "hi": hi, "detail": detail}
    if cid == POKE_PAD:               # ルールを持たないポケモン
        t = _count(pool, lambda c: _is_pokemon(c)
                   and not (_card_flag(c, "ex") or _card_flag(c, "megaEx")))
        l, p, h = whole_deck(t, 1)
        return {"lo": l, "point": p, "hi": h, "targets": t}
    if cid == ULTRA_BALL:             # ポケモン1枚（手札2枚トラッシュが条件）
        t = _count(pool, _is_pokemon)
        l, p, h = whole_deck(t, 1)
        return {"lo": l, "point": p, "hi": h, "targets": t}
    if cid == TERA_ORB:               # テラスタルのポケモン
        t = _count(pool, lambda c: _card_flag(c, "tera"))
        l, p, h = whole_deck(t, 1)
        return {"lo": l, "point": p, "hi": h, "targets": t}
    if cid == POKEGEAR:               # 上7枚からサポート1枚
        t = _count(pool, lambda c: _card_type(c) == 3)
        e = _e_min_k_in_top(t, N, 7, 1)
        return {"lo": 0, "point": e, "hi": min(1, t), "targets": t}
    if cid == BUG_CATCHING_SET:       # 上7枚から 草ポケ＋基本草 を2枚まで
        t = _count(pool, lambda c: _is_grass_pokemon(c) or c == BASIC_GRASS)
        e = _e_min_k_in_top(t, N, 7, 2)
        return {"lo": 0, "point": e, "hi": min(2, t), "targets": t}
    return {"lo": 0, "point": 0.0, "hi": 0, "targets": 0}


def _round_half_up(x: float) -> float:
    return x


def costs_from_pool(pool_info: dict, mode: str = "point") -> dict[int, int]:
    """残りプールから解いたサーチ収量の表（`simulate`/`predict` の costs 引数に渡す）。

    mode='point' は期待値の四捨五入、'lo'/'hi' は硬い下界/上界。
    プールが整合しない観測（`consistent=False`）では名目値へ落とす（安全側）。
    """
    if not pool_info.get("consistent"):
        return dict(SEARCH_COST)
    if mode == "hi":
        # **上界は「手札もプールに戻り得る」ことを見込まなければ硬くならない**。
        # リーリエ/ジャッジマンで手札が山札へ戻ると、ターン頭には山札に無かった
        # 対象が後から出てくる（実測でこれが上界の破れ2件の機構だった）。
        import collections as _c
        merged = _c.Counter(pool_info["pool"]) + _c.Counter(
            pool_info.get("hand") or {})
        pool_info = dict(pool_info)
        pool_info["pool"] = merged
        pool_info["pool_n"] = sum(merged.values())
    out: dict[int, int] = {}
    for cid in list(SEARCH_COST):
        y = search_yield(cid, pool_info)
        v = y["lo"] if mode == "lo" else (y["hi"] if mode == "hi"
                                         else int(round(y["point"])))
        out[cid] = int(v)
    for aid in list(ATTACK_SEARCH_COST):
        y = search_yield(aid, pool_info, is_attack=True)
        v = y["lo"] if mode == "lo" else (y["hi"] if mode == "hi"
                                         else int(round(y["point"])))
        out[aid] = int(v)
    return out


# --------------------------------------------------------------- 実現照合（プラン条件付き）

class Step:
    """プランの1手。`kind` は 'play' / 'ability' / 'attack' / 'opp_play' / 'draw'。

    - play    : card_id（自分が手札から出した札）＋ hand（その時点の手札枚数・
                手札依存札のみ必要）
    - ability : card_id（特性を持つポケモンのカードID）
    - attack  : attack_id
    - opp_play: card_id（相手が出した札。自分の山札に触るものだけ効く）＋ hand（自分の手札枚数）
    - draw    : n（必須ドロー等の明示的なドロー）
    """

    __slots__ = ("kind", "card_id", "hand", "n", "note", "prizes")

    def __init__(self, kind: str, card_id: int = 0, hand: int = 0,
                 n: int = -1, note: str = "", prizes: int = -1) -> None:
        self.kind = kind
        self.card_id = int(card_id)
        self.hand = int(hand)
        self.n = int(n)
        self.note = note
        #: その手を打った時点の自分のサイド残枚数（リーリエの 6/8 分岐に効く）。
        #: −1 は「未指定＝simulate の既定値を使う」。ターン中にサイドを取ると
        #: 分岐が変わりうるので、実現照合では手ごとに持たせる。
        self.prizes = int(prizes)

    def __repr__(self) -> str:      # デバッグ表示（trace を目視するため）
        return (f"Step({self.kind},{self.card_id},hand={self.hand},"
                f"n={self.n},prize={self.prizes}"
                f"{',' + self.note if self.note else ''})")


def simulate(deck0: int, steps: list[Step], my_prizes: int = 6,
             costs: dict[int, int] | None = None) -> dict:
    """プランを順に適用して山札枚数を追う。内訳（trace）も返す。

    C1 の `SelfShieldTracker` と同じ方針で「何をどう数えたか」を全部返す。
    レベル1の外れを機構分類するには内訳が必要で、点だけ返す実装では分類できない。
    """
    deck = int(deck0)
    trace: list[dict] = []
    for st in steps:
        before = deck
        prizes = st.prizes if st.prizes >= 0 else int(my_prizes)
        if st.kind == "draw":
            deck = max(0, deck - st.n)
        elif st.kind == "play":
            cid = st.card_id
            if cid in REFRESH_DRAW:
                deck = after_refresh(deck, st.hand,
                                     refresh_draw_count(cid, prizes))
            elif cid in SEARCH_COST:
                # st.n > 0 は「実現照合で実際の獲得枚数を条件に与える」場合
                if st.n >= 0:
                    deck = max(0, deck - st.n)
                else:
                    deck += search_delta(cid, deck, costs)
            # DECK_NEUTRAL / ポケモン / エネ / スタジアム は 0
        elif st.kind == "ability":
            deck = max(0, deck - ABILITY_DRAW.get(st.card_id, 0))
        elif st.kind == "attack":
            table = ATTACK_SEARCH_COST if costs is None else costs
            deck = max(0, deck - table.get(st.card_id,
                                           ATTACK_SEARCH_COST.get(st.card_id, 0)))
        elif st.kind == "opp_play":
            n = OPP_REFRESH_DRAW_TO_ME.get(st.card_id)
            if n is not None:
                # 相手が打った札なので「自分の手札はすべて戻る」（−1 しない）
                deck = max(0, deck + st.hand - n)
        else:
            raise ValueError(f"未知の kind: {st.kind}")
        trace.append({"step": repr(st), "before": before, "after": deck,
                      "delta": deck - before})
    return {"deck": deck, "trace": trace}


# --------------------------------------------------------------- 公開ログ由来の条件

class DeckoutContext:
    """公開ログから「式の条件」を復元する追跡器（C1 の SelfShieldTracker と同じ使い方）。

    復元するもの:
      - `ko_last_opp_turn` … 直前の相手の番に自分のポケモンがきぜつしたか
        （キチキギスex さかてにとる／アンフェアスタンプ の使用条件）
      - `items_blocked`    … マダツボミ 235 等で自分のグッズが封じられているか（O4）
      - `opp_can_interfere`… 相手が自分の山札に触る札を**すでに使ったことがある**か
        （デッキ構成の推定。点予測には使わず区間の注記に使う）

    使い方（配備時も同じ）:
        ctx = DeckoutContext(my_side)
        ctx.feed_obs(obs)         # 決定ごとに呼ぶ（obs["logs"] は前回からの増分）
        pred = deck_next_turn(obs, choice, ctx=ctx)
    """

    def __init__(self, my_side: int) -> None:
        self.me = int(my_side)
        self._ko_this_segment = False      # 現在のターン区間で自分のポケモンが落ちたか
        self.ko_last_opp_turn = False      # 直前の相手の番に落ちたか（確定値）
        self.items_blocked = False
        self._budew_this_segment = False
        self.opp_interference_cards: set[int] = set()
        self._cur_turn_owner: int | None = None
        self.n_my_turn_starts = 0

    # ---------------------------------------------------- 供給口
    def feed_obs(self, obs: dict) -> None:
        for e in (obs.get("logs") or []):
            self.feed(e)

    def feed(self, ev: dict | None) -> None:
        if not ev:
            return
        t = int(ev.get("type", -1))
        pi = ev.get("playerIndex")
        pi = None if pi is None else int(pi)
        if t == T_TURN_START:
            if pi is not None and pi == self.me:
                # 自分の番に入る瞬間に「相手の番で起きたこと」を確定させる。
                # どちらも1ターン限定の条件なので、ここで確定 → 区間フラグを落とす。
                self.ko_last_opp_turn = self._ko_this_segment
                self.items_blocked = self._budew_this_segment
                self.n_my_turn_starts += 1
            self._ko_this_segment = False
            self._budew_this_segment = False
            self._cur_turn_owner = pi
            return
        if t == T_MOVE and pi is not None and pi == self.me:
            # 自分のポケモンがトラッシュへ動いた＝きぜつ（HP到達の追跡より頑健）
            if int(ev.get("fromArea", -1)) in (4, 5) and int(ev.get("toArea", -1)) == 3:
                if self._cur_turn_owner is not None and self._cur_turn_owner != self.me:
                    self._ko_this_segment = True
            return
        if t == T_PLAY and pi is not None and pi != self.me:
            cid = int(ev.get("cardId", 0))
            if cid in OPP_REFRESH_DRAW_TO_ME:
                self.opp_interference_cards.add(cid)
            return
        if t == T_ATTACK and pi is not None and pi != self.me:
            # マダツボミのグッズロックは「ワザを使った事実」がログに載る（O4）
            if int(ev.get("cardId", 0)) == BUDEW:
                self._budew_this_segment = True
            return


# --------------------------------------------------------------- 前向き予測

def _hand_ids(obs: dict) -> list[int]:
    cur = obs["current"]
    me = int(cur["yourIndex"])
    return [int(c.get("id", 0)) for c in (cur["players"][me].get("hand") or []) if c]


def _my_mons(ps: dict) -> list[dict]:
    out = []
    for z in ("active", "bench"):
        for p in (ps.get(z) or []):
            if p:
                out.append(p)
    return out


def board_resources(obs: dict, ctx: DeckoutContext | None = None) -> dict:
    """このターンに使える「山札を減らす手段」の棚卸し（全列挙・内訳つき）。

    ここで数え間違えると点予測も区間も両方壊れるので、内訳をそのまま返して
    レポートで目視できるようにしてある。
    """
    cur = obs["current"]
    me = int(cur["yourIndex"])
    ps = cur["players"][me]
    hand = _hand_ids(obs)
    mons = _my_mons(ps)
    grass_in_hand = sum(1 for i in hand if i == BASIC_GRASS)
    n_ogerpon = sum(1 for p in mons if int(p.get("id", 0)) == OGERPON_EX)
    n_fez = sum(1 for p in mons if int(p.get("id", 0)) == FEZANDIPITI_EX)
    arr = ps.get("active") or []
    active = arr[0] if arr else None
    ko_last = bool(ctx.ko_last_opp_turn) if ctx is not None else False
    blocked = bool(ctx.items_blocked) if ctx is not None else False

    # サポートは1ターン1枚。すでに使っていれば選択肢は「なし」だけ
    supporter_used = bool(cur.get("supporterPlayed"))
    supporters = sorted({i for i in hand if i in SUPPORTERS_IN_DECK}) \
        if not supporter_used else []
    # グッズ（アンフェアスタンプは「前の相手の番にきぜつ」が条件）
    items: dict[int, int] = {}
    for i in hand:
        if i in ITEMS_IN_DECK:
            if i == UNFAIR_STAMP and not ko_last:
                continue
            if blocked:
                continue
            items[i] = items.get(i, 0) + 1
    # ときをめぐる（セレビィがバトル場にいて草エネが付いているとき）
    celebi_attack = bool(active is not None
                         and int(active.get("id", 0)) == CELEBI
                         and any(int(e) == 1 for e in (active.get("energies") or [])))
    return {
        "deck": int(ps.get("deckCount", 0)),
        "hand": len(hand),
        "my_prizes": len(ps.get("prize") or []),
        "grass_in_hand": grass_in_hand,
        "n_ogerpon": n_ogerpon,
        "n_fezandipiti": n_fez,
        "ko_last_opp_turn": ko_last,
        "items_blocked": blocked,
        "supporter_used": supporter_used,
        "supporter_options": supporters,
        "items": items,
        "celebi_traverse": celebi_attack,
        "opp_interference_seen": sorted(ctx.opp_interference_cards) if ctx else [],
        "pool": remaining_pool(obs),
    }


def _ability_draw_steps(res: dict, aggressive: bool) -> list[Step]:
    """特性のドロー枠。

    みどりのまい … 場のオーガポンex 1体につき1回。手札の基本草が必要なので
                   `aggressive=False` のときは手札の草枚数で上限を付ける。
                   `aggressive=True` は「ターン中に草を引く」ぶんも見込む上限側。
    さかてにとる … 前の相手の番に自分のポケモンがきぜつしていれば番に1回・3ドロー。
                   場に複数いても「この番すでに別のさかてにとるを使っていたなら使えない」
                   （知識ベース）ので 1回だけ。
    """
    steps: list[Step] = []
    cap = res["n_ogerpon"] if aggressive else min(res["n_ogerpon"],
                                                  res["grass_in_hand"])
    steps += [Step("ability", OGERPON_EX, note="green_dance") for _ in range(cap)]
    if res["ko_last_opp_turn"] and res["n_fezandipiti"] >= 1:
        steps.append(Step("ability", FEZANDIPITI_EX, note="fez"))
    return steps


def _item_steps(res: dict, hand_at_play: int) -> list[Step]:
    """手札のグッズを全部打つプラン（点予測の既定方策仮定）。"""
    steps: list[Step] = []
    for cid, k in sorted(res["items"].items()):
        for _ in range(k):
            steps.append(Step("play", cid, hand=hand_at_play, note="item"))
    return steps


def cards_entering_hand(res: dict, supporter_choice: int | None,
                        costs: dict[int, int] | None = None) -> int:
    """このターン「山札から手札へ入る枚数」の見積り（ドロー連鎖項の説明変数）。

    引いた札の中に山札を消費するグッズが混ざっていれば、それも打たれる。
    ターン頭の手札だけを見る点予測はこの連鎖を構造的に取りこぼす
    （レベル1bで実測: 外れは**消費を過小評価する側**に偏る）。
    `draw_chain_rate` はこの枚数1枚あたりの追加消費で、train 分割で校正する。
    """
    table = SEARCH_COST if costs is None else costs
    n = 0
    if supporter_choice in REFRESH_DRAW:
        n += refresh_draw_count(supporter_choice, res["my_prizes"])
    elif supporter_choice is not None:
        n += table.get(supporter_choice, 0)
    n += min(res["n_ogerpon"], res["grass_in_hand"]) * ABILITY_DRAW[OGERPON_EX]
    if res["ko_last_opp_turn"] and res["n_fezandipiti"] >= 1:
        n += ABILITY_DRAW[FEZANDIPITI_EX]
    if supporter_choice not in REFRESH_DRAW:
        for cid, k in res["items"].items():
            n += table.get(cid, 0) * k
    return n


def deck_next_turn(obs: dict, supporter_choice: int | None = None,
                   ctx: DeckoutContext | None = None,
                   aggressive_ability: bool = False,
                   costs: dict[int, int] | None = None,
                   draw_chain_rate: float = 0.0) -> dict:
    """次の自ターン開始時の山札枚数を予測する（サポート選択で条件付け）。

    引数
      supporter_choice … このターン打つサポートの card_id。None は「打たない」。
                         `board_resources()["supporter_options"]` 以外を渡した場合も
                         計算はするが `legal=False` を立てる
      aggressive_ability … みどりのまいの上限を手札の草枚数で切らない（上限側の見積り）

    返り値
      point … 既定方策仮定（手札のグッズを全部打つ・特性のドローを全部使う）での点予測
      min   … このターンに**最も山札を使う**線（同上＋サポートも最悪側）
      max   … このターンに**何も山札を使わない**線（サポートも打たない or 純増側）
      terms … 内訳（simulate の trace）。外れの機構分類に必要
    ※ 相手の干渉（1080/1217）は既定で**含めない**（O3）。`opp_interference_seen` を
      見て呼び出し側が注記する。
    """
    return predict(board_resources(obs, ctx), supporter_choice,
                   aggressive_ability=aggressive_ability, costs=costs,
                   draw_chain_rate=draw_chain_rate)


def predict(res: dict, supporter_choice: int | None = None,
            aggressive_ability: bool = False,
            costs: dict[int, int] | None = None,
            draw_chain_rate: float = 0.0) -> dict:
    """`board_resources()` の出力だけから予測する本体（obs を再訪しない）。

    棚卸し（res）と予測を分けているのは、同じ局面をコスト表・連鎖率を変えて
    測り直せるようにするため（校正は train 分割だけで行う必要がある）。
    """
    D, H, P = res["deck"], res["hand"], res["my_prizes"]

    def _plan(sup: int | None, items: bool, abilities: bool,
              attack: bool, aggressive: bool) -> list[Step]:
        steps: list[Step] = []
        # サポートは順序が結果を変える唯一の要素（手札を戻す札があるため）。
        # 実測の教師の打順に合わせて「サポートを先」に置く（レポートで検証する）
        if sup is not None:
            steps.append(Step("play", sup, hand=H, note="supporter"))
        if abilities:
            steps += _ability_draw_steps(res, aggressive)
        if items:
            # サポートで手札を戻した場合、いま手札にあるグッズは山札へ戻るので打てない
            if sup in REFRESH_DRAW:
                pass
            else:
                steps += _item_steps(res, hand_at_play=H)
        if attack and res["celebi_traverse"]:
            steps.append(Step("attack", TRAVERSE_TIME, note="celebi"))
        return steps

    point_steps = _plan(supporter_choice, True, True, True, aggressive_ability)
    point = simulate(D, point_steps, P, costs=costs)
    n_new = cards_entering_hand(res, supporter_choice, costs)
    chain = int(round(draw_chain_rate * n_new))
    point_deck = max(0, point["deck"] - chain)

    # min: 最も減る線（すべての消費 ＋ サポートは最も減るものを選ぶ）
    worst = None
    worst_choice = None
    for sup in [None] + list(res["supporter_options"]):
        v = simulate(D, _plan(sup, True, True, True, True), P, costs=costs)["deck"]
        if worst is None or v < worst:
            worst, worst_choice = v, sup
    # max: 何も使わない線（サポートは最も増えるものを選ぶ）。**これは硬い上界**で、
    # 「山札を1枚も使わない」ことは常に選べるので、実測がこれを超えるのは
    # 相手の干渉（1080/1217）が飛んだときだけ（レベル1で片側被覆として検証する）
    best = None
    best_choice = None
    for sup in [None] + list(res["supporter_options"]):
        v = simulate(D, _plan(sup, False, False, False, False), P, costs=costs)["deck"]
        if best is None or v > best:
            best, best_choice = v, sup
    return {
        "n_new_cards": n_new, "draw_chain_subtract": chain,
        "point_no_chain": point["deck"],
        "deck_now": D, "hand_now": H, "my_prizes": P,
        "supporter_choice": supporter_choice,
        "legal": supporter_choice is None
                 or supporter_choice in res["supporter_options"],
        "point": point_deck,
        "min": int(worst), "max": int(best),
        "min_choice": worst_choice, "max_choice": best_choice,
        "resources": res,
        "terms": point["trace"],
    }


# --------------------------------------------------------------- リスク判定

#: 「猶予が薄い」と見なす閾値（山札 ≤ この枚数で WATCH を立てる）。関門で提案する値。
TIGHT_MARGIN = 2


def deckout_risk(obs: dict | None, ctx: DeckoutContext | None = None,
                 default_supporter: int | None = None,
                 res_override: dict | None = None,
                 costs: dict[int, int] | None = None,
                 draw_chain_rate: float = 0.0) -> dict:
    """ターン開始時の「次ターン山札切れ判定」。

    **判定の定義（関門で親裁定を仰ぐ提案）**

    山札切れは「自分がどう打つか」で回避できることが多い（何も打たなければ
    山札は減らない）。したがって単一のブール値では行動指針にならない。
    到達可能な集合の両端で4段に分ける。

    | レベル | 定義 | 意味 |
    |---|---|---|
    | `CRITICAL` | max（何も使わない線）≤ 0 | どう打っても次のターン開始時に0枚。回避不能 |
    | `ACT_NOW`  | default（既定の打ち方）≤ 0 < max | **普通に打つと死ぬが、選択を変えれば助かる** ← 回復優先に切替えるべき唯一のフラグ |
    | `WATCH`    | default > 0 かつ min ≤ 0 | 打ち方次第で死ぬ。危険な線を除外すべき |
    | `SAFE`     | min > 0 | どう打っても死なない |

    `default` は「手札のグッズを全部打つ＋特性のドローを全部使う」＋
    `default_supporter`（既定 None＝サポートを打たない）。
    配線するときは教師が実際に選ぶサポートを渡すのが正しいが、
    測定では None（サポート非依存の下限）と全選択肢の両方を報告する。

    `recovery`: 山札が**増える**選択が手札にあるか（リーリエ/ジャッジマンの純増条件）。
    これが無ければ ACT_NOW でも打つ手が「何もしない」しかない。
    """
    res = board_resources(obs, ctx) if res_override is None else res_override
    base = predict(res, default_supporter, costs=costs,
                   draw_chain_rate=draw_chain_rate)
    d_default, d_min, d_max = base["point"], base["min"], base["max"]

    # 回復（山札が純増する選択）の在否。何も打たない線より増えるか
    recovery: list[dict] = []
    for sup in res["supporter_options"]:
        if sup not in REFRESH_DRAW:
            continue
        after = after_refresh(res["deck"], res["hand"],
                              refresh_draw_count(sup, res["my_prizes"]))
        if after > res["deck"]:
            recovery.append({"card_id": sup, "deck_after": after,
                             "gain": after - res["deck"]})
    if res["ko_last_opp_turn"] and UNFAIR_STAMP in res["items"]:
        after = after_refresh(res["deck"], res["hand"],
                              refresh_draw_count(UNFAIR_STAMP, res["my_prizes"]))
        if after > res["deck"]:
            recovery.append({"card_id": UNFAIR_STAMP, "deck_after": after,
                             "gain": after - res["deck"]})

    if d_max <= 0:
        level = "CRITICAL"
    elif d_default <= 0:
        level = "ACT_NOW"
    elif d_min <= 0 or d_default <= TIGHT_MARGIN:
        level = "WATCH"
    else:
        level = "SAFE"
    return {
        "level": level,
        "deck_now": res["deck"],
        "default": d_default, "min": d_min, "max": d_max,
        "recovery": recovery,
        "recovery_available": bool(recovery),
        "opp_interference_seen": res["opp_interference_seen"],
        "resources": res,
    }


# --------------------------------------------------------------- f7 特徴（NN入力・torch非依存）
#
# orders/C6.md REV:2（ユーザー裁定 **D16**）。C1 の `oracle_features.py` と同形式で、
# **numpy と本モジュールだけに依存**する（提出物へインライン同梱できるようにするため）。
#
# ┌── 重要な訂正（親の指令の数値の取り違え）──────────────────────────┐
# │ 指令は「f7a = 点・**安全側93.3%のもの**」と書いているが、93.34% は        │
# │ **実現プラン条件付き**（そのターンに実際に何を打ったかを与えた）L1a の値で、  │
# │ **推論時には計算できない**。ターン頭の観測だけから出せるのは前向き予測で、    │
# │ その完全一致は **32.35%**（±1枚 58.0% / 山札≤10 では 40.9%・±1枚 78.0%）。 │
# │ したがって f7a には前向き予測を入れ、精度はその値で読むこと。              │
# │ 93.3% を NN 特徴の精度として扱うと**3倍近い過大評価**になる。             │
# │ 一方、**f7c/f7d の二値保証（見逃し0・CRITICAL全的中）は前向きでも保たれる**。 │
# └──────────────────────────────────────────────────────────┘
DECKOUT_STATE_DIM = 4
DECK_SCALE = 60.0

#: f7b の床の分位点。**配備構成（サポート未知・プールコスト・連鎖率0.10）**で
#: train 分割（試合単位ハッシュ70%）から **p90** として推定した。
#: 分位点の選び方は「安全と言ったのに実際は切れた」を1件も出さない最小の緩さ
#: （下記 `calibrated_floor` の表参照）。**分布依存の値であり式ではない**ので、
#: 相手プール・教師・デッキを変えたら必ず再校正すること。
FLOOR_QUANTILE_BY_NEW_CARDS = {"0": 9, "1-3": 7, "4-6": 5, "7+": 4}
#: ドロー連鎖項（引いた札1枚あたりの追加消費）。同じ train 分割で格子探索した値。
DRAW_CHAIN_RATE = 0.10


def _new_cards_bucket(n_new: int) -> str:
    n = int(n_new)
    return "0" if n == 0 else ("1-3" if n <= 3 else ("4-6" if n <= 6 else "7+"))


def calibrated_floor(point: int, n_new: int) -> int:
    """「これ以上は減らない」と言える床（**校正値。硬い下界ではない**）。

    推論時には硬い下界が**存在しない**（ターン中に引いた札を打てば山札はいくらでも
    減るので、ターン頭の手札から作った下界は下界にならない。論理床は実測 38.7% が割れ、
    しかも**「床>0 と言ったのに実際は山札切れ」を2件出す**＝誤保証する）。

    そこで分位点で校正する。判定基準は**「安全と言ったのに切れた」を0件にすること**。
    900試合4,921自ターンでの実測（`床>0なのに実際に切れた` 件数が決定的な列）:

    | 床の作り方 | 床割れ(全体) | 床割れ(山札≤10) | 危険域で床>0の割合 | **誤保証** |
    |---|---|---|---|---|
    | 論理床（全消費線） | 38.67% | 2.91% | 62.5% | **2件** |
    | 点予測そのまま | 59.70% | 27.12% | 89.8% | **6件** |
    | **校正 p90（採用）** | 8.49% | **0.00%** | 15.5% | **0件** |
    | 校正 p95 | 3.94% | 0.00% | 1.5% | 0件 |
    | 校正 p99 | 0.73% | 0.00% | **0.0%（情報ゼロ）** | 0件 |

    p90 を採ったのは、p95/p99 が危険域（山札≤10）でほぼ常に床0へ張り付き
    **特徴として情報を持たなくなる**のに対し、p90 は危険域で 15.5% のターンで床>0 を
    立てつつ誤保証0を保てる唯一の点だから。全体の床割れ 8.49% は**山札が十分ある局面に
    限られる**（そこでの床の値は意思決定に使われない）。
    """
    q = FLOOR_QUANTILE_BY_NEW_CARDS[_new_cards_bucket(n_new)]
    return max(0, int(point) - int(q))


def deckout_state_features(obs: dict, ctx: "DeckoutContext | None" = None,
                           supporter_choice: int | None = None):
    """状態レベル f7 = [f7a 点予測, f7b 校正床, f7c 切れフラグ, f7d 回避不能フラグ]。

    | 列 | 定義 | 正規化 | 実測性能（900試合4,921自ターン） |
    |---|---|---|---|
    | f7a | 次の自ターン開始時の山札枚数の点予測 | `/60` clip[0,1] | 一致 23.76% / ±1枚 43.0%（**山札≤5 では 37.4% / 63.7%**） |
    | f7b | 同・校正済み p90 床 | `/60` clip[0,1] | 危険域（山札≤10）で床割れ **0/413**・誤保証 **0/4,921** |
    | f7c | 次ターン山札切れの警戒フラグ（`level != SAFE`） | 0/1 | **見逃し 0 / 4,921**・適合 18.4% |
    | f7d | 回避不能フラグ（`level == CRITICAL`） | 0/1 | **適合 18/18 = 100%**・再現 72% |

    ※ f7a の一致率が L1b 報告の 32.35% より低いのは、**そこではサポート選択を
    実現値で条件付けていた（後知恵）**のに対し、ここでは推論時と同じく未知として
    扱っているため。f7c/f7d の2つの保証は後知恵なしでも保たれる（実測）。

    `ctx` は公開ログ追跡器（`DeckoutContext`）。**渡さないと** さかてにとる(−3) と
    アンフェアスタンプの条件が判定できず消費を数え落とす。渡す/渡さないの差は
    レポートに実測値がある（`deckout_oracle_f7_spec.md`）。
    `supporter_choice` は既定 None（＝サポートを打たない前提）。推論時に「これから
    どのサポートを打つか」は未知なので None が正しい既定。
    """
    import numpy as np
    out = np.zeros(DECKOUT_STATE_DIM, dtype=np.float32)
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return out
    res = board_resources(obs, ctx)
    costs = costs_from_pool(res["pool"])
    pred = predict(res, supporter_choice, costs=costs,
                   draw_chain_rate=DRAW_CHAIN_RATE)
    risk = deckout_risk(None, ctx=ctx, default_supporter=supporter_choice,
                        res_override=res, costs=costs,
                        draw_chain_rate=DRAW_CHAIN_RATE)
    point = int(pred["point"])
    out[0] = min(1.0, max(0.0, point / DECK_SCALE))
    out[1] = min(1.0, max(0.0, calibrated_floor(point, pred["n_new_cards"])
                          / DECK_SCALE))
    out[2] = 0.0 if risk["level"] == "SAFE" else 1.0
    out[3] = 1.0 if risk["level"] == "CRITICAL" else 0.0
    return out


def deckout_boundary(obs: dict, ctx: "DeckoutContext | None" = None,
                     supporter_choice: int | None = None,
                     max_deck: int = 60) -> dict:
    """**境界仕様**: f7c / f7d が反転するちょうどの山札枚数を返す。

    C1 の境界編集追随テスト（検証層4）が参照する契約はこの2つ:

    1. **単調性**: 盤面を固定して観測山札枚数 D だけを増やすと、
       `f7c` と `f7d` は**単調非増加**（増えれば安全になる方向にしか動かない）
    2. **閾値**: `f7c == 1 ⟺ D ≤ threshold_nonsafe`、
       `f7d == 1 ⟺ D ≤ threshold_critical`。閾値は盤面から決まる整数

    閾値の式（`predict` の内訳から導かれる。`C_x` は D に依らない消費量）:
        f7c … D ≤ max(C_max, C_default + TIGHT_MARGIN)
        f7d … D ≤ C_nothing（＝「何も打たない線」で0になる枚数。回復札があれば下がる）
    ただしサーチ収量は残りプールの枚数で上限が付くため、`C_x` は D が非常に小さい
    ところで縮む。よって式で解かずに**掃引して実測**した閾値を返す（下記 `curve`）。

    **落とし穴（C1へ）**: `deckCount` だけを書き換えると
    「60枚 − 可視領域 == deckCount + サイド枚数」が崩れて `remaining_pool` の
    `consistent` が False になり、コスト表が名目値へフォールバックする。
    そうすると閾値が数枚ずれる。掃引は**プールとコスト表を観測時の値に固定**した
    上で行うこと（この関数はそうしている）。
    """
    res = board_resources(obs, ctx)
    costs = costs_from_pool(res["pool"])
    curve = []
    for d in range(0, int(max_deck) + 1):
        r2 = dict(res)
        r2["deck"] = d
        risk = deckout_risk(None, ctx=ctx, default_supporter=supporter_choice,
                            res_override=r2, costs=costs,
                            draw_chain_rate=DRAW_CHAIN_RATE)
        curve.append({"deck": d, "level": risk["level"],
                      "nonsafe": int(risk["level"] != "SAFE"),
                      "critical": int(risk["level"] == "CRITICAL")})
    def _thr(key: str) -> int:
        hit = [c["deck"] for c in curve if c[key]]
        return max(hit) if hit else -1
    return {"threshold_nonsafe": _thr("nonsafe"),
            "threshold_critical": _thr("critical"),
            "monotone_nonsafe": all(curve[i]["nonsafe"] >= curve[i + 1]["nonsafe"]
                                    for i in range(len(curve) - 1)),
            "monotone_critical": all(curve[i]["critical"] >= curve[i + 1]["critical"]
                                     for i in range(len(curve) - 1)),
            "deck_now": res["deck"], "curve": curve,
            "pool_consistent": bool(res["pool"]["consistent"])}


# --------------------------------------------------------------- 実測側の器具

class DeckTracker:
    """公開ログから自分の山札枚数を厳密に追う（レベル1の正解値の作成に使う）。

    山札に触るイベントは DRAW(4) と MOVE_CARD(6)/MOVE_CARD_REVERSE(7) の
    fromArea/toArea == DECK だけ。**自分視点では自分のカード移動はすべて可視**なので、
    これで厳密に一致する（30試合1,588決定で観測 deckCount と不一致0を確認済み）。
    """

    def __init__(self, my_side: int, deck0: int | None = None) -> None:
        self.me = int(my_side)
        self.deck = deck0
        self.hand: int | None = None

    def feed(self, ev: dict | None) -> None:
        if not ev:
            return
        pi = ev.get("playerIndex")
        if pi is None or int(pi) != self.me:
            return
        t = int(ev.get("type", -1))
        if t == T_DRAW:
            self._d(-1)
            self._h(+1)
        elif t in (T_MOVE, T_MOVE_REVERSE):
            fa, ta = int(ev.get("fromArea", -1)), int(ev.get("toArea", -1))
            if fa == AREA_DECK:
                self._d(-1)
            if ta == AREA_DECK:
                self._d(+1)
            if fa == AREA_HAND:
                self._h(-1)
            if ta == AREA_HAND:
                self._h(+1)
        elif t in (T_PLAY, T_ATTACH, T_EVOLVE):
            self._h(-1)

    def sync(self, deck: int, hand: int) -> tuple[bool, bool]:
        """観測値で同期し、(山札が一致していたか, 手札が一致していたか) を返す。"""
        ok_d = self.deck is None or self.deck == int(deck)
        ok_h = self.hand is None or self.hand == int(hand)
        self.deck, self.hand = int(deck), int(hand)
        return ok_d, ok_h

    def _d(self, k: int) -> None:
        if self.deck is not None:
            self.deck += k

    def _h(self, k: int) -> None:
        if self.hand is not None:
            self.hand += k


def plan_from_decisions(rec: dict, turn: int) -> list[Step]:
    """記録済みリプレイから「そのターンに実際に打たれた手」のプランを復元する。

    **循環を避けるため、山札の移動そのものは一切見ない。** 使うのは
    「自分が選んだ選択肢の種類とカードID」＝方策の情報だけである。
    （山札から手札へ何枚動いたかを見て予測すると検証が空虚になる）

    復元するもの:
      - PLAY(7)    … 手札の index からカードIDを引く。手札枚数もその obs から取る
      - ABILITY(10)… area/index から特性を使ったポケモンのカードIDを引く
      - ATTACK(13) … attackId
    """
    steps: list[Step] = []
    for dec in sorted(rec["decisions"], key=lambda d: d["pos"]):
        if int(dec["turn"]) != int(turn):
            continue
        obs = dec["obs"]
        cur = obs.get("current") or {}
        if not cur or not (cur.get("players") or []):
            continue
        me = int(cur["yourIndex"])
        ps = cur["players"][me]
        opts = ((obs.get("select") or {}).get("option") or [])
        hand = ps.get("hand") or []
        for i in (dec.get("chosen") or []):
            if not (0 <= i < len(opts)):
                continue
            o = opts[i]
            ot = int(o.get("type", -1))
            if ot == OPT_PLAY:
                idx = int(o.get("index", -1))
                if 0 <= idx < len(hand):
                    steps.append(Step("play", int(hand[idx].get("id", 0)),
                                      hand=len(hand), note="realized",
                                      prizes=len(ps.get("prize") or [])))
            elif ot == OPT_ABILITY:
                cid = _mon_id_at(ps, o)
                if cid:
                    steps.append(Step("ability", cid, note="realized"))
            elif ot == OPT_ATTACK:
                steps.append(Step("attack", int(o.get("attackId") or 0),
                                  note="realized"))
    return steps


def _mon_id_at(ps: dict, option: dict) -> int:
    """選択肢の (area, index) が指すポケモンのカードID。"""
    area = int(option.get("area", -1))
    idx = int(option.get("index", -1))
    zone = {4: "active", 5: "bench"}.get(area)
    if zone is None:
        return 0
    arr = ps.get(zone) or []
    if not (0 <= idx < len(arr)) or not arr[idx]:
        return 0
    return int(arr[idx].get("id", 0))
