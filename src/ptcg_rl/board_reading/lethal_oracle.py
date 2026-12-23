"""フェーズ3改: 自リーサル・オラクル（HydrapplePathA 専用の厳密打点算術）。

指令 orders/C1.md REV:10（decisions D13）。**正典は
`decks/HydrapplePathA/デッキリスト.md` の「カード知識ベース」節**であり、
本ファイルの式はすべてそこから引いている（記憶からの推測を書かない）。

═══════════════════════════════════════════════════════════════════════════
打点式（知識ベースから。カッコ内は SDK の attackId と印刷値）
═══════════════════════════════════════════════════════════════════════════

| 技 | 式 |
|---|---|
| みつあめストーム Syrup Storm (195, 印刷30, コスト●●) | 30 + 30 × **実効草エネ総数**（自分のポケモン全員） |
| まんようしぐれ Myriad Leaf Shower (120, 印刷30, 草草草) | 30 + 30 × (自バトル場エネ数 + 相手バトル場エネ数) |
| ソーラービーム Solar Beam (1028, 140, 草草●●) | 140 固定 |
| つきとばす Push Down (1027, 50, 草●) | 50 固定（＋相手を入れ替え） |
| タネばくだん Seed Bomb (1323, 30, 草草) | 30 固定 |
| しるをとばす Spray Fluid (194, 20, 草) | 20 固定 |
| ソーラーカッター Solar Cutter (946, 30, 草) | 30 固定 |
| ともだちのわ Do the Wave (115, 印刷0, 草) | 20 × 自分のベンチ数 |
| クルーエルアロー Cruel Arrow (183, 印刷0, ●●●) | 相手のポケモン1匹に 100（**ベンチは弱点・抵抗力を計算しない**） |
| なきごえ Growl (1322, 0, ●) / ときをめぐる (945, 0, 草) | 打点なし |

**実効草エネ**（みつあめストーム用）:
`基本草エネカード枚数 × (メガニウム在場なら 2) + 草タイプの特殊エネ × 1`
- おいしげる（メガニウム 710）は「自分のポケモン全員についている**基本**【草】エネルギーは
  それぞれ2個ぶん」。効果は重ならない（メガニウム2体でも×2）
- 基本草の判別は観測の `energyCards`（cardId==1）で行う。**`energies`（型リスト）では
  基本と特殊を区別できない**。PathA デッキのエネは基本草15枚のみだが、式は一般形で書く

**弱点・抵抗力**: バトル場への攻撃は 弱点×2 / 抵抗力−30。クルーエルアローのベンチ狙撃は
知識ベースの記載どおり計算しない。

═══════════════════════════════════════════════════════════════════════════
観測の限界（レベル1検証で頻度を実測して報告する）
═══════════════════════════════════════════════════════════════════════════

O1. **一時的なダメージ修整は観測に載らない**。SDK の `Pokemon` は
    (id, serial, hp, maxHp, appearThisTurn, energies, energyCards, tools, preEvolution)
    のみで、`PlayerState` の状態異常も (poisoned/burned/asleep/paralyzed/confused) だけ。
    なきごえ（次の相手の番、受けたポケモンのワザダメージ −20）のような**継続効果を表す
    フィールドが存在しない**。したがって damage_now は素の値を返し、乖離はレベル1で
    「観測限界」として分類・計上する。
O2. 相手側の軽減・無効（ex完封壁 EX_IMMUNE・コイン護り Splashing Dodge 等）は
    カードデータから判定する。確定リーサルの条件に用いる（V31 の教訓）。
O3. おまつりおんど（カミッチュ 93・「お祭り会場」在場で2回攻撃）は自デッキに
    お祭り会場が無く、相手が出した場合のみ成立しうる。damage_now では扱わない。
O4. ロケット団の監視塔(1256)は【無】ポケモンの特性を消すが、当方の特性持ち
    （カミツオロチ/オーガポン/メガニウム）は全て【草】なので影響しない。
"""
from __future__ import annotations

from functools import lru_cache

# --- カードID（知識ベース＝正典。SDK の名前で照合済み） ---
HYDRAPPLE_EX = 150        # カミツオロチex
DIPPLIN = 93              # カミッチュ
APPLIN = 149              # カジッチュ
MEGANIUM = 710            # メガニウム（おいしげる）
BAYLEEF = 709             # ベイリーフ
CHIKORITA = 917           # チコリータ
OGERPON_EX = 96           # オーガポン みどりのめんex
CELEBI = 655              # セレビィ
FEZANDIPITI_EX = 140      # キチキギスex
BASIC_GRASS = 1           # 基本【草】エネルギー
BOSS_ORDERS = 1182        # ボスの指令
VITALITY_FOREST = 1261    # 活力の森
ROCKET_TOWER = 1256       # ロケット団の監視塔

# --- 技ID ---
SYRUP_STORM = 195         # みつあめストーム
MYRIAD_LEAF = 120         # まんようしぐれ
SOLAR_BEAM = 1028         # ソーラービーム
PUSH_DOWN = 1027          # つきとばす
SEED_BOMB = 1323          # タネばくだん
SPRAY_FLUID = 194         # しるをとばす
SOLAR_CUTTER = 946        # ソーラーカッター
DO_THE_WAVE = 115         # ともだちのわ
CRUEL_ARROW = 183         # クルーエルアロー
GROWL = 1322              # なきごえ
TRAVERSE_TIME = 945       # ときをめぐる

ZERO_DAMAGE_ATTACKS = {GROWL, TRAVERSE_TIME}

# 完封壁。**V31 実装は無条件の集合 {345,158,207,330} として持っていたが、
# カードテキストを引くと全て「条件付き」であり、PathA では誤りだった**
# （2026-08-10 レベル1検証で7件の不一致として顕在化。指令の「検証し直すこと」に該当）。
#   345 Crustle  Mysterious Rock Inn : 相手の **ex** のワザのダメージを受けない
#   330 Sylveon  Safeguard           : 相手の **ex** のワザのダメージを受けない
#   158 Drednaw  Impervious Shell    : **200以上**のダメージを受けない
#   207 Milotic ex Sparkling Scales  : 相手の **テラスタル** のワザのダメージ/効果を受けない
IMMUNE_VS_EX = {345, 330}
IMMUNE_VS_BIG = {158}            # 200以上を無効
IMMUNE_VS_TERA = {207}
EX_IMMUNE = IMMUNE_VS_EX | IMMUNE_VS_BIG | IMMUNE_VS_TERA   # 後方互換の別名


def immunity_blocks(defender_id: int, attacker_id: int, damage: int) -> str | None:
    """相手の完封特性がこの攻撃を無効化するか。無効化するなら理由文字列。"""
    cards, _ = _tables()
    acd = cards.get(int(attacker_id))
    did = int(defender_id)
    if did in IMMUNE_VS_EX and acd is not None and getattr(acd, "ex", False):
        return "immune_vs_ex"
    if did in IMMUNE_VS_BIG and damage >= 200:
        return "immune_vs_damage_ge_200"
    if did in IMMUNE_VS_TERA and acd is not None and getattr(acd, "tera", False):
        return "immune_vs_tera"
    return None

E_GRASS = 1


# --------------------------------------------------------------- 基本ユーティリティ

@lru_cache(maxsize=1)
def _tables():
    from ..envs import sdk_adapter
    return sdk_adapter.card_table(), sdk_adapter.attack_table()


def my_mons(player_state: dict) -> list[dict]:
    """active + bench の非None ポケモン。"""
    out = []
    for z in ("active", "bench"):
        for p in (player_state.get(z) or []):
            if p:
                out.append(p)
    return out


def basic_grass_on(mon: dict) -> int:
    """そのポケモンについている**基本草エネカード**の枚数（energyCards で厳密判定）。"""
    cards = mon.get("energyCards")
    if cards is None:
        # energyCards が無い観測（旧データ等）は型リストで近似する
        return sum(1 for e in (mon.get("energies") or []) if int(e) == E_GRASS)
    return sum(1 for c in cards if c and int(c.get("id", 0)) == BASIC_GRASS)


def special_grass_on(mon: dict) -> int:
    """草タイプだが基本草カードではないエネの数（＝特殊エネ。等倍で効く）。"""
    total_grass = sum(1 for e in (mon.get("energies") or []) if int(e) == E_GRASS)
    return max(0, total_grass - basic_grass_on(mon))


def meganium_in_play(player_state: dict) -> bool:
    """おいしげる（メガニウム在場）。効果は重ならないので在否のみ。"""
    return any(int(p.get("id", 0)) == MEGANIUM for p in my_mons(player_state))


def effective_grass_total(player_state: dict) -> int:
    """みつあめストーム用の実効草エネ総数（自分のポケモン全員ぶん）。

    **重要（2026-08-10 実測で判明）**: 観測の `energies`（型リスト）は
    おいしげる（メガニウム）の倍化を**すでに反映している**。
    実例: メガニウム在場時に Hydrapple の `energyCards=[1]`（基本草1枚）に対し
    `energies=[1, 1]`（草2個）となる。したがって式で再度2倍してはならない
    （初版はこれで二重計上し、レベル1一致率が 50% に落ちた）。

    よって実効草＝`energies` 中の草の個数をそのまま数える。
    `energyCards` は「素のカード枚数」を知りたいとき（閉包計算）にのみ使う。
    """
    return sum(1 for p in my_mons(player_state)
               for e in (p.get("energies") or []) if int(e) == E_GRASS)


def can_pay(cost: list[int], mon: dict) -> bool:
    """装着エネでコストを支払えるか（arithmetic_labels と同一規約・最大二部マッチング）。"""
    from .arithmetic_labels import can_pay as _cp
    return _cp([int(c) for c in cost], [int(e) for e in (mon.get("energies") or [])])


LEGACY_ENERGY = 12        # 特殊エネ: 付いているポケモンがKOされると相手のサイドが1枚減る


def effective_prize_gain(defender: dict | None) -> int:
    """その ポケモンを倒して**実際に取れる**サイド枚数。

    2026-08-10 の反実仮想リプレイで発覚した穴の修正:
    `Legacy Energy`(12) は「このカードが付いているポケモンが相手のワザのダメージで
    きぜつしたとき、**その相手が取るサイドを1枚減らす**（1試合に1回）」。
    素の `prize_value()` はカードの ex/megaEx フラグしか見ないため、
    サイド残1で prize_value=1 の相手を倒せば勝ちと判定していたが、
    実際には **0枚しか取れず勝てない**（missed1 の強制再生で実証）。

    「1試合に1回」は観測から判定できないため、**常に効くものとして扱う**。
    これは確実性の主張を弱める方向＝偽陽性を出さない安全側の丸めである
    （実測: f4=1 の 10/1,919 件 = 0.52% が該当。全て bc_dudunsparce）。
    """
    if not defender:
        return 1
    gain = prize_value(int(defender.get("id", 0)))
    for e in (defender.get("energyCards") or []):
        if e and int(e.get("id", 0)) == LEGACY_ENERGY:
            return max(0, gain - 1)
    return gain


def prize_value(card_id: int) -> int:
    cards, _ = _tables()
    cd = cards.get(int(card_id))
    if cd is None:
        return 1
    if getattr(cd, "megaEx", False):
        return 3
    if getattr(cd, "ex", False):
        return 2
    return 1


FULL_METAL_LAB = 1244     # スタジアム: 【鋼】ポケモンは相手のワザのダメージ −30
E_METAL = 8


def stadium_reduction(obs: dict, defender: dict) -> int:
    """場のスタジアムによるダメージ軽減（弱点・抵抗力の**後**に引く）。

    Full Metal Lab(1244): 「【鋼】ポケモン（おたがい）は、相手のポケモンのワザの
    ダメージを −30（弱点・抵抗力の計算後）」。スタジアムは観測に載る（`current.stadium`）
    ので式で厳密に扱える。

    2026-08-10 実測で確定: 抵抗該当 × ラボ在場のクロス表が
    (抵抗なし/ラボなし)=0×201, (抵抗なし/ラボあり)=0×9,
    (抵抗あり/ラボなし)=−30×186, (抵抗あり/ラボあり)=−60×54 と完全に分離した。

    注意: カードプールには他にも軽減効果が42件ある（Rigidify 等の「次の相手の番、
    このポケモンが受けるダメージ −30」系）。それらは**継続効果で観測に載らない**ため
    式にできない（O1）。相手プールが変わったらここを再点検すること。
    """
    stadiums = [int(s.get("id", 0)) for s in (obs.get("current", {}).get("stadium") or [])]
    if FULL_METAL_LAB not in stadiums:
        return 0
    cards, _ = _tables()
    dcd = cards.get(int(defender.get("id", 0)))
    if dcd is None or int(dcd.energyType) != E_METAL:
        return 0
    return 30


def _weakness_resistance(base: int, attacker_id: int, defender_id: int) -> int:
    """バトル場への攻撃に弱点×2・抵抗力−30 を適用する。"""
    cards, _ = _tables()
    a, d = cards.get(int(attacker_id)), cards.get(int(defender_id))
    if a is None or d is None or base <= 0:
        return base
    dmg = base
    if d.weakness is not None and int(d.weakness) == int(a.energyType):
        dmg *= 2
    if d.resistance is not None and int(d.resistance) == int(a.energyType):
        dmg = max(0, dmg - 30)
    return dmg


# --------------------------------------------------------------- damage_now

def base_damage(attack_id: int, obs_players: list[dict], me: int,
                attacker: dict, defender: dict | None) -> int:
    """弱点適用**前**の素の打点（知識ベースの式そのまま）。"""
    aid = int(attack_id)
    if aid in ZERO_DAMAGE_ATTACKS:
        return 0
    ps = obs_players[me]
    if aid == SYRUP_STORM:
        return 30 + 30 * effective_grass_total(ps)
    if aid == MYRIAD_LEAF:
        n_mine = len(attacker.get("energies") or [])
        n_opp = len(defender.get("energies") or []) if defender else 0
        return 30 + 30 * (n_mine + n_opp)
    if aid == DO_THE_WAVE:
        return 20 * len([p for p in (ps.get("bench") or []) if p])
    if aid == CRUEL_ARROW:
        return 100
    _, attacks = _tables()
    atk = attacks.get(aid)
    return int(atk.damage) if atk else 0


def damage_against(attack_id: int, obs: dict, defender: dict,
                   defender_on_bench: bool = False, shield: int = 0) -> int:
    """自分のバトル場ポケモンの技 attack_id が defender に与える打点（弱点込み）。

    shield … 相手が前の番に張った自己軽減（SelfShieldTracker.reduction_for）。
    観測だけでは分からないので**呼び出し側が公開ログから渡す**（既定0＝obs のみ）。
    """
    cur = obs["current"]
    me = int(cur["yourIndex"])
    players = cur["players"]
    arr = players[me].get("active") or []
    attacker = arr[0] if arr else None
    if attacker is None or defender is None:
        return 0
    opp_active_arr = players[1 - me].get("active") or []
    opp_active = opp_active_arr[0] if opp_active_arr else None
    base = base_damage(attack_id, players, me, attacker, opp_active)
    if base <= 0:
        return 0
    # O2: 完封特性は**条件付き**。200以上判定は弱点適用後の値で行う
    provisional = base if (int(attack_id) == CRUEL_ARROW and defender_on_bench) \
        else _weakness_resistance(base, int(attacker.get("id", 0)),
                                  int(defender.get("id", 0)))
    if immunity_blocks(int(defender.get("id", 0)),
                       int(attacker.get("id", 0)), provisional):
        return 0
    if int(attack_id) == CRUEL_ARROW and defender_on_bench:
        # ベンチは弱点・抵抗力を計算しない。スタジアム軽減は「相手のワザのダメージ」
        # に掛かるので狙撃にも適用される
        return max(0, base - stadium_reduction(obs, defender) - shield)
    dmg = _weakness_resistance(base, int(attacker.get("id", 0)),
                               int(defender.get("id", 0)))
    return max(0, dmg - stadium_reduction(obs, defender) - shield)


def obs_with_opponent_active(obs: dict, bench_index: int) -> dict:
    """ボスの指令で相手ベンチの1体を**引きずり出した後**の観測を作る。

    なぜ必要か（2026-08-10 フェーズ5b の関門スモークで顕在化）:
    まんようしぐれの打点は `30 + 30 × (自分のアクティブ + **相手のアクティブ**のエネ数)`
    で、**相手のアクティブが誰か**に依存する。ボス対象の評価を
    引きずり出す**前**の盤面で行うと、いま前にいるポケモンのエネ数で打点を測って
    しまい、実際には出ない打点で「確定リーサル」と判定する。

    実例: bc_mega_kangaskhan seed=20261203。前にいた Crustle のエネを数えて
    打点300 と評価し、HP300 の Mega Kangaskhan ex を呼んだが、入れ替わった後は
    Kangaskhan 自身のエネ数で計算し直されるので打点が落ち、KO できなかった。

    盤面を丸ごと複製せず、**相手側の active/bench の並びだけ**を差し替える。
    """
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return obs
    me = int(cur.get("yourIndex", 0))
    op = players[1 - me]
    bench = [p for p in (op.get("bench") or [])]
    if not (0 <= bench_index < len(bench)) or not bench[bench_index]:
        return obs
    target = bench[bench_index]
    old_active = (op.get("active") or [None])[0]
    new_bench = [p for i, p in enumerate(bench) if i != bench_index]
    if old_active is not None:
        new_bench.append(old_active)
    new_op = dict(op)
    new_op["active"] = [target]
    new_op["bench"] = new_bench
    new_players = list(players)
    new_players[1 - me] = new_op
    new_cur = dict(cur)
    new_cur["players"] = new_players
    new_obs = dict(obs)
    new_obs["current"] = new_cur
    return new_obs


def usable_attacks(obs: dict) -> list[int]:
    """自分のバトル場ポケモンが**現在のエネで**撃てる技IDの一覧。"""
    cur = obs["current"]
    me = int(cur["yourIndex"])
    arr = cur["players"][me].get("active") or []
    mon = arr[0] if arr else None
    if mon is None:
        return []
    cards, attacks = _tables()
    cd = cards.get(int(mon.get("id", 0)))
    if cd is None:
        return []
    out = []
    for aid in (cd.attacks or []):
        atk = attacks.get(int(aid))
        if atk is None:
            continue
        if can_pay(list(atk.energies or []), mon):
            out.append(int(aid))
    return out


def damage_now(obs: dict) -> dict:
    """攻撃直前の厳密打点。返り値: {attack_id: {"base":…, "vs_active":…}} と最大値。"""
    cur = obs["current"]
    me = int(cur["yourIndex"])
    players = cur["players"]
    arr = players[me].get("active") or []
    attacker = arr[0] if arr else None
    opp_arr = players[1 - me].get("active") or []
    opp_active = opp_arr[0] if opp_arr else None
    per: dict[int, dict] = {}
    if attacker is None:
        return {"attacks": per, "max_vs_active": 0, "usable": []}
    for aid in usable_attacks(obs):
        base = base_damage(aid, players, me, attacker, opp_active)
        vs = damage_against(aid, obs, opp_active) if opp_active else 0
        per[aid] = {"base": base, "vs_active": vs}
    return {"attacks": per, "usable": sorted(per),
            "max_vs_active": max((v["vs_active"] for v in per.values()),
                                 default=0)}


# --------------------------------------------------------------- ターン閉包

def _hand_ids(cur: dict, me: int) -> list[int]:
    return [int(c.get("id", 0)) for c in (cur["players"][me].get("hand") or []) if c]


def hikari_evolution_gain(obs: dict) -> int:
    """ヒカリ→進化ライン確保→活力の森で即進化 による**追加の装着枠**（REV:11 裁定1の後段）。

    ヒカリ(1231): 山札から たね/1進化/2進化 を1枚ずつ手札へ。
    活力の森(1261): 出したばかりの番でも【草】ポケモンに進化できる。
    したがって手札にヒカリがあり（サポート権が残っており）、場に活力の森があれば、
    その番のうちに カミツオロチex を新たに立てられる ＝ じゅくせいチャージ枠が +1。

    さらに**手札の基本オーガポンexをベンチに出せば その場で みどりのまい が使える**
    （たねポケモンはベンチに出したターンから特性を使える）。これもターン内の
    決定的な盤面成長なので同じ拡張に含める。

    既定では使わない（`include_hikari=True` のときだけ効く）。まず素の閉包で
    外れ方を測ってから追加する順序をユーザー裁定で採ったため（Q-C1-005=A）。
    """
    cur = obs["current"]
    me = int(cur["yourIndex"])
    ps = cur["players"][me]
    hand = _hand_ids(cur, me)
    mons = my_mons(ps)
    extra = 0
    # (a) 手札のオーガポンexをベンチへ → そのターンから みどりのまい
    bench_room = max(0, int(ps.get("benchMax", 5) or 5)
                     - len([p for p in (ps.get("bench") or []) if p]))
    extra += min(sum(1 for i in hand if i == OGERPON_EX), bench_room)
    # (b) ヒカリ＋活力の森 でカミツオロチexを新たに立てる
    stadiums = [int(x.get("id", 0)) for x in (cur.get("stadium") or [])]
    if (not cur.get("supporterPlayed")) and 1231 in hand \
            and VITALITY_FOREST in stadiums:
        n_hyd = sum(1 for p in mons if int(p.get("id", 0)) == HYDRAPPLE_EX)
        if n_hyd < 2:
            extra += 1
    return extra


def _attach_plan(obs: dict, include_hikari: bool = False) -> dict:
    """装着枠の内訳。**どこに貼れるか**まで区別する（技の使用可否に効くため）。

    - 手貼り(1枚/ターン)      … 任意のポケモンへ
    - じゅくせいチャージ       … カミツオロチex 1体につき1回・**任意のポケモンへ**
    - みどりのまい             … オーガポンex 1体につき1回・**そのオーガポン自身へ**
      （知識ベース: 「自分の手札から基本草を1枚選び、**このポケモン**につける」）

    したがってバトル場の技コストを埋められるのは「手貼り＋じゅくせいチャージ」＋
    （バトル場がオーガポンなら）そのオーガポン自身のみどりのまい、に限られる。
    """
    cur = obs["current"]
    me = int(cur["yourIndex"])
    ps = cur["players"][me]
    grass_in_hand = sum(1 for i in _hand_ids(cur, me) if i == BASIC_GRASS)
    mons = my_mons(ps)
    arr = ps.get("active") or []
    active = arr[0] if arr else None
    n_hyd = sum(1 for p in mons if int(p.get("id", 0)) == HYDRAPPLE_EX)
    n_oger = sum(1 for p in mons if int(p.get("id", 0)) == OGERPON_EX)
    manual = 0 if cur.get("energyAttached") else 1
    free = manual + n_hyd                     # 任意の相手へ向けられる枠
    if include_hikari:
        free += hikari_evolution_gain(obs)
    self_active = 1 if (active is not None
                        and int(active.get("id", 0)) == OGERPON_EX) else 0
    total = free + n_oger
    return {"grass_in_hand": grass_in_hand, "manual_slot": manual,
            "hydrapple": n_hyd, "ogerpon": n_oger,
            "free_slots": free, "self_slots_active": self_active,
            "slots": total, "deterministic_attach": min(total, grass_in_hand)}


def attachable_energy_closure(obs: dict) -> dict:
    """後方互換の別名（内訳は _attach_plan）。"""
    return _attach_plan(obs)


def best_damage_with_budget(obs: dict, defender: dict, on_bench: bool,
                            budget: int, plan: dict, shield: int = 0) -> int:
    """基本草を budget 枚まで貼れるとしたときの、defender への最大打点。

    貼り先の制約（_attach_plan）を守る。バトル場の技を撃てるようにするために
    使えるのは free_slots + self_slots_active まで。
    余った枚数はどこへ貼っても みつあめストーム の盤面合計には効く。
    """
    cur = obs["current"]
    me = int(cur["yourIndex"])
    players = cur["players"]
    ps = players[me]
    arr = ps.get("active") or []
    attacker = arr[0] if arr else None
    if attacker is None or defender is None:
        return 0
    opp_arr = players[1 - me].get("active") or []
    opp_active = opp_arr[0] if opp_arr else None
    cards, attacks = _tables()
    cd = cards.get(int(attacker.get("id", 0)))
    if cd is None:
        return 0
    mult = 2 if meganium_in_play(ps) else 1
    board_grass_now = effective_grass_total(ps)
    attached_now = [int(e) for e in (attacker.get("energies") or [])]
    to_active_cap = min(budget, plan["free_slots"] + plan["self_slots_active"])

    best = 0
    for aid in (cd.attacks or []):
        atk = attacks.get(int(aid))
        if atk is None:
            continue
        cost = [int(e) for e in (atk.energies or [])]
        # バトル場へ何枚貼れば撃てるか（基本草を足していく。倍化も効く）
        need = None
        for k in range(0, to_active_cap + 1):
            trial = attached_now + [E_GRASS] * (k * mult)
            from .arithmetic_labels import can_pay as _cp
            if _cp(cost, trial):
                need = k
                break
        if need is None:
            continue
        extra_board = min(budget, plan["slots"])          # 盤面全体への装着総数
        # みつあめストーム: 盤面全体の実効草
        if int(aid) == SYRUP_STORM:
            base = 30 + 30 * (board_grass_now + extra_board * mult)
        elif int(aid) == MYRIAD_LEAF:
            n_mine = len(attached_now) + need * mult
            n_opp = len(opp_active.get("energies") or []) if opp_active else 0
            base = 30 + 30 * (n_mine + n_opp)
        elif int(aid) == DO_THE_WAVE:
            base = 20 * len([p for p in (ps.get("bench") or []) if p])
        elif int(aid) == CRUEL_ARROW:
            base = 100
        elif int(aid) in ZERO_DAMAGE_ATTACKS:
            continue
        else:
            base = int(atk.damage)
        if base <= 0:
            continue
        prov = base if (int(aid) == CRUEL_ARROW and on_bench) else \
            _weakness_resistance(base, int(attacker.get("id", 0)),
                                 int(defender.get("id", 0)))
        if immunity_blocks(int(defender.get("id", 0)),
                           int(attacker.get("id", 0)), prov):
            continue
        dmg = max(0, prov - stadium_reduction(obs, defender) - shield)
        best = max(best, dmg)
    return best


def damage_turn(obs: dict, draw_cards_max: int = 8,
                include_hikari: bool = False, defender: dict | None = None,
                shield: int = 0) -> dict:
    """ターン開始時の「今ターン中に作れる打点」の決定的閉包と区間 [min, max]。

    min  … 追加装着なし（今この瞬間に撃てる最大打点）
    point… 決定的閉包（手札の基本草を、貼り先制約を守って貼り切った場合）
    max  … ドロー札が最良に走った場合（引いた札が全て基本草という**真の上界**）

    **貼ることで初めて撃てるようになる技**も評価する（初版はこれを見落とし、
    レベル2の点予測が 8.2%・区間被覆 24.5% まで落ちた）。
    """
    cur = obs["current"]
    me = int(cur["yourIndex"])
    players = cur["players"]
    ps = players[me]
    arr = ps.get("active") or []
    if not (arr and arr[0]):
        return {"min": 0, "point": 0, "max": 0, "closure": _attach_plan(obs)}
    if defender is None:
        opp_arr = players[1 - me].get("active") or []
        defender = opp_arr[0] if opp_arr else None
    if defender is None:
        return {"min": 0, "point": 0, "max": 0, "closure": _attach_plan(obs)}

    plan = _attach_plan(obs, include_hikari=include_hikari)
    lo = best_damage_with_budget(obs, defender, False, 0, plan, shield)
    point = best_damage_with_budget(
        obs, defender, False, plan["deterministic_attach"], plan, shield)
    hi_budget = min(plan["slots"], plan["grass_in_hand"] + draw_cards_max)
    hi = best_damage_with_budget(obs, defender, False, hi_budget, plan, shield)
    return {"min": lo, "point": point, "max": max(hi, point, lo),
            "closure": plan, "meganium": meganium_in_play(ps),
            "hikari": include_hikari}


# --------------------------------------------------------------- lethal

#: 「ダメージを軽減する／無効にする／KOされない」を表す定型。全1,267枚を走査して
#: 引っかかった **75枚** は、たとえ条件が成立していなくても『確定』を主張しない。
#: 2026-08-11 のフェーズ6保守化レビューで判明した実態:
#: 現行の `_defensive_shield`（完封特性＋コイン護り）が検出できていたのは
#: **17枚だけ**で、58枚が素通りしていた。@legacy9 の9デッキに合わせた検出だったため。
#: 本番は未知の相手と当たるので「分からないものは確定にしない」へ倒す。
#: 素通りしていた代表例:
#:   117 Cornerstone Mask Ogerpon ex … **特性を持つポケモンからのダメージを全て無効**
#:        （当方の攻撃役はカミツオロチex/オーガポンex とも特性持ち＝完全に止まる）
#:    83 Farigiraf ex … 相手の**たねex**からのダメージを無効（オーガポンexが該当）
#:   210 Pikachu ex / 533 Crustle … HP満タンならKOされない（Sturdy系・8枚）
#:  1155 Survival Brace … **道具**で同じ効果を後付けできる
#:   175 Bouffalant(-60) / 383 Mudsdale(-30) 等 … 定数軽減でちょうどのリーサルが落ちる
_DEFENSIVE_TEXT = _re_defensive = None      # 遅延構築（下の関数で組む）


@lru_cache(maxsize=1)
def defensive_text_cards() -> frozenset:
    """防御的テキストを持つカードID集合（ポケモン・道具・スタジアムを含む全走査）。"""
    import re as _r
    pat = _r.compile(
        r"(would be knocked out|is not knocked out|isn'?t knocked out"
        r"|prevent all damage|takes? \d+ less damage|no damage|takes no damage"
        r"|less damage from attacks|damage .*is reduced"
        r"|ダメージを受けない|ダメージや効果を受けない|きぜつしない)", _r.I)
    cards, attacks = _tables()
    out = set()
    for cd in cards.values():
        texts = [s.text or "" for s in (cd.skills or [])]
        for aid in (cd.attacks or []):
            a = attacks.get(int(aid))
            if a and a.text:
                texts.append(a.text)
        if any(pat.search(t) for t in texts):
            out.add(int(cd.cardId))
    return frozenset(out)


def unmodeled_defense(defender: dict, obs: dict | None = None) -> str | None:
    """**本番保守化**: 確定を主張してはいけない理由があれば、その名前を返す。

    原則は「不明なものには確定を主張しない」。判定するのは3つ:
      1. 相手カードIDが表に無い（＝未知のカード。弱点・抵抗・特性が一切分からない）
      2. 相手カード自身が防御的テキストを持つ（条件成立の有無は問わない）
      3. 相手についている**道具**、または場のスタジアムが同様（Full Metal Lab のみ
         厳密にモデル化済みなので除外する）
    """
    cards, _ = _tables()
    risky = defensive_text_cards()
    did = int((defender or {}).get("id", 0))
    if cards.get(did) is None:
        return "unknown_card(%d)" % did
    if did in risky:
        return "defensive_text(%d)" % did
    for t in ((defender or {}).get("tools") or []):
        tid = int((t or {}).get("id", 0))
        if cards.get(tid) is None:
            return "unknown_tool(%d)" % tid
        if tid in risky:
            return "defensive_tool(%d)" % tid
    if obs is not None:
        for s in ((obs.get("current") or {}).get("stadium") or []):
            sid = int((s or {}).get("id", 0))
            if cards.get(sid) is None:
                return "unknown_stadium(%d)" % sid
            if sid in risky and sid != FULL_METAL_LAB:
                return "defensive_stadium(%d)" % sid
    return None


def _defensive_shield(defender: dict, attacker_id: int = 0,
                      damage: int = 0, obs: dict | None = None) -> str | None:
    """相手の防御効果（確定リーサルを否定する要素）。無ければ None。"""
    risk = unmodeled_defense(defender, obs)
    if risk:
        return risk
    blocked = immunity_blocks(int(defender.get("id", 0)), attacker_id, damage)
    if blocked:
        return blocked
    cards, attacks = _tables()
    cd = cards.get(int(defender.get("id", 0)))
    if cd is None:
        return None
    # コイン護り等（V31 の Splashing Dodge 教訓）: 本文にコイン＋ダメージ回避を持つ技。
    # **2026-08-10 修正**: 初版は回避表現を "no damage"/"ダメージを受けない" だけで
    # 探しており、実際の文面 "prevent all damage from and effects of attacks"
    # （Hop's Phantump 878 の Splashing Dodge 1266）を取り逃していた。
    # 指令が名指しした当の教訓を落としていたので、表現を広げる。
    for aid in (cd.attacks or []):
        a = attacks.get(int(aid))
        if not (a and a.text):
            continue
        t = a.text.lower()
        has_coin = ("コイン" in a.text) or ("flip a coin" in t)
        avoids = any(k in t for k in ("prevent all damage", "no damage",
                                      "takes no damage")) or \
            any(k in a.text for k in ("ダメージを受けない", "ダメージや効果を受けない"))
        if has_coin and avoids:
            return f"coin_guard({a.name})"
    return None


def lethal(obs: dict, shield_lookup=None) -> dict:
    """今ターンの勝利確定判定（R1）。

    確定リーサル … min 打点（追加リソースなし）で成立 ∧ 相手の防御効果なし
    可能リーサル … max 打点なら成立
    経路: direct（バトル場を直接KO）/ boss（ボスの指令で呼んでKO）/
          cruel（クルーエルアロー狙撃）
    いずれも「KO ∧ そのKOで取れるサイド ≥ 自分の残りサイド」＝**その場で勝つ**こと。
    2手詰みは対象外（将来課題）。
    """
    cur = obs["current"]
    me = int(cur["yourIndex"])
    players = cur["players"]
    ps, op = players[me], players[1 - me]
    my_prizes = len(ps.get("prize") or [])
    arr = ps.get("active") or []
    attacker = arr[0] if arr else None
    if attacker is None or my_prizes <= 0:
        return _no_lethal()

    turn_dmg = damage_turn(obs)
    usable = usable_attacks(obs)

    def _shield(mon: dict) -> int:
        if shield_lookup is None:
            return 0
        return int(shield_lookup(mon.get("serial")))
    hand = _hand_ids(cur, me)
    boss_in_hand = BOSS_ORDERS in hand and not cur.get("supporterPlayed")

    opp_arr = op.get("active") or []
    opp_active = opp_arr[0] if opp_arr else None
    opp_bench = [p for p in (op.get("bench") or []) if p]

    routes: list[dict] = []

    def consider(defender: dict, on_bench: bool, route: str, need_boss: bool,
                 board: dict | None = None):
        """`board` … 打点を測る盤面。ボス経路では引きずり出した後の盤面を渡す。"""
        board = board if board is not None else obs
        if defender is None:
            return
        hp = int(defender.get("hp") or 0)
        if hp <= 0:
            return
        gain = effective_prize_gain(defender)
        if gain < my_prizes or gain <= 0:
            return                       # サイドを取り切れない
        shield = _defensive_shield(defender, int(attacker.get("id", 0)), hp,
                                   obs=board)
        for aid in usable:
            if need_boss and aid != SYRUP_STORM and route == "boss":
                pass                     # ボス経由でも技は何でもよい
            if aid == CRUEL_ARROW and route != "cruel":
                continue
            if aid != CRUEL_ARROW and route == "cruel":
                continue
            dmg_min = damage_against(aid, board, defender, on_bench,
                                     shield=_shield(defender))
            break
        # 技ごとではなく「その盤面で作れる最大打点」で3層に判定する
        plan = _attach_plan(board)
        sh = _shield(defender)
        d_now = best_damage_with_budget(board, defender, on_bench, 0, plan, sh)
        d_clo = best_damage_with_budget(
            board, defender, on_bench, plan["deterministic_attach"], plan, sh)
        d_max = best_damage_with_budget(
            board, defender, on_bench,
            min(plan["slots"], plan["grass_in_hand"] + 8), plan, sh)
        if route == "cruel":
            if CRUEL_ARROW not in usable:
                return
            d_now = d_clo = d_max = damage_against(
                CRUEL_ARROW, board, defender, on_bench, shield=sh)
        if d_max >= hp:
            routes.append({
                "route": route,
                "target_id": int(defender.get("id", 0)),
                "target_hp": hp, "prize_gain": gain,
                "damage_now": d_now, "damage_closure": d_clo,
                "damage_max": d_max,
                "certain_strict": bool(d_now >= hp and shield is None
                                       and not need_boss),
                "certain_closure": bool(d_clo >= hp and shield is None
                                        and not need_boss),
                "shield": shield, "needs_boss": need_boss})

    consider(opp_active, False, "direct", False)
    if boss_in_hand:
        # ボス経路は**引きずり出した後の盤面**で評価する。前にいる相手の
        # エネ数で打点を測ると、相手依存の技（まんようしぐれ）で誤る。
        for bi, b in enumerate(op.get("bench") or []):
            if not b:
                continue
            consider(b, False, "boss", True,
                     board=obs_with_opponent_active(obs, bi))
    if CRUEL_ARROW in usable:
        for t in ([opp_active] if opp_active else []) + opp_bench:
            consider(t, t is not opp_active, "cruel", False)

    strict = [r for r in routes if r["certain_strict"]]
    closure = [r for r in routes if r["certain_closure"]]
    return {
        "certain_lethal": bool(closure),        # 主定義: 決定的閉包で成立（運不要）
        "certain_lethal_strict": bool(strict),  # 厳格: 何も貼らずに成立
        "possible_lethal": bool(routes),
        "routes": routes,
        "best_route": (closure[0] if closure else
                       (strict[0] if strict else
                        (routes[0] if routes else None))),
        "my_prizes": my_prizes,
        "turn_damage": {k: turn_dmg[k] for k in ("min", "point", "max")},
    }


def _no_lethal() -> dict:
    return {"certain_lethal": False, "possible_lethal": False, "routes": [],
            "best_route": None, "my_prizes": None, "turn_damage": None}


# --------------------------------------------------------------- 継続効果（公開ログ由来）

import re as _re


@lru_cache(maxsize=1)
def self_shield_table() -> dict[int, int]:
    """「次の相手の番、このポケモンが受けるダメージ −N」系の技を全カードから抽出する。

    O1 のとおり継続効果は**観測に載らない**が、その技を使った事実は
    **公開ログの ATTACK イベントに載る**ので、履歴を持てば厳密に復元できる。
    テキストの定型（"this Pokémon takes N less damage from attacks"）を正規表現で拾う。

    2026-08-10 レベル1で顕在化した実例: Frost Barrier(1047, Mega Abomasnow ex) の −30。
    残存不一致5件が全てこれで、かつ偽陽性0（3,257件の一致側では未発生）だった。
    """
    _, attacks = _tables()
    pat = _re.compile(r"this Pok[eé]mon takes (\d+) less damage", _re.I)
    out: dict[int, int] = {}
    for a in attacks.values():
        if not a.text:
            continue
        m = pat.search(a.text)
        if m:
            out[int(a.attackId)] = int(m.group(1))
    return out


class SelfShieldTracker:
    """公開ログを食わせて「相手が張った自己軽減」を追跡する（自分の番のあいだ有効）。

    使い方（オラクル側）:
        tr = SelfShieldTracker(my_side)
        tr.feed(event)                # タイムライン順に全イベントを流す
        dmg = damage_against(aid, obs, defender, shield=tr.reduction_for(serial))
    """

    def __init__(self, my_side: int) -> None:
        self.me = int(my_side)
        self._active: dict[int, int] = {}     # serial -> 軽減量（自分の番に有効）
        self._pending: dict[int, int] = {}    # 相手の番に張られた分

    def feed(self, ev: dict | None) -> None:
        if not ev:
            return
        t = int(ev.get("type", -1))
        pi = ev.get("playerIndex")
        if t == 2:                                   # TURN_START
            if pi is not None and int(pi) == self.me:
                self._active = dict(self._pending)   # 自分の番に入って有効化
                self._pending = {}
            else:
                self._active = {}                    # 相手の番では自分の攻撃はない
            return
        if t == 15 and pi is not None and int(pi) != self.me:
            n = self_shield_table().get(int(ev.get("attackId") or 0))
            if n:
                s = ev.get("serial")
                if s is not None:
                    self._pending[int(s)] = n

    def reduction_for(self, serial: int | None) -> int:
        if serial is None:
            return 0
        return int(self._active.get(int(serial), 0))
