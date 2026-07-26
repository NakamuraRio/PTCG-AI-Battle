"""PerfectDou式オラクル中間報酬（H8-W2）。

背景（PerfectDou, arXiv:2203.16406）:
  Actor は不完全情報のみ・Critic は完全情報という非対称構成に加え、
  「完全情報から計算できる進捗指標のアドバンテージ差分」を毎手の中間報酬に
  することでサンプル効率を約1桁改善した。勝敗±1のみの疎報酬では
  「良い盤面を作った手」への信用割当が遅く、盤面進捗のポテンシャル差分を
  即時報酬にすれば1決定ごとに勾配信号が立つ、というのが核心。

PTCGへの翻訳 — 最短リーサル距離:
  lethal_distance(p) = プレイヤー p が残りサイドを取り切るまでの概算ターン数。
    dist ≈ min over (場のポケモン×ワザ) [ エネ準備ターン + 必要KO回数 × KO毎ターン ]
      エネ準備ターン = 不足エネ枚数（手張り1枚/ターン）
                        + 0.5 ×（手札にも無い不足分: ドロー待ち期待ペナルティ）
      KO毎ターン     = ceil(相手場の平均残りHP / ワザ打点)
      必要KO回数     = ceil(残りサイド / 相手場の平均サイド価値)  ※ex=2, megaEx=3
  自分の残りサイドは cur.players[p].prize の長さ（取るたびに減る）。
  攻撃可能な打点が場に無ければ DIST_CAP でクリップする。
  完全情報の経路は特権Criticと同一: 自手札は自分の obs から、相手手札は
  収集ループがキャッシュする opp_hand_ids（ppo.py _own_hand_ids）から読む。

第2ポテンシャル — ダメカン経済（H8-W3, damage_economy）:
  リーサル距離は「打点×エネ×サイド」の粗い到達時間であり、盤面に既に乗っている
  ダメカンの**配置効率**を区別できない（90%乗った1体と45%×2体は距離上ほぼ同価値）。
  そこで各ポケモンの KO到達度 q = 乗っているダメカン/最大HP ∈ [0,1] を
    ・サイド価値（megaEx=3 > ex=2 > 1）
    ・凸重み q²（KOに近いダメカンほど価値が加速する）
  で重み付けし、相手盤面の合算から自分盤面の合算を引いて総サイド枚数6で正規化する:
    Φ_dmg = clip[ (Σ_opp pv·q² − Σ_own pv·q²) / 6, -1, 1 ]
  凸性 q² が「ばら撒き < 集約」を自然に表現する（0.9² = 0.81 > 2×0.45² = 0.405）
  ため、ばら撒き→移動集約でΦが増加する。特定カード（マシマシラ等）への
  ハードコードは無く、「ダメカンの配置効率」という汎用概念のみで書かれている。

第3ポテンシャル — LLM抽出コンボ即応度（H8-W4, combo_readiness）:
  リーサル距離もダメカン経済も「既に立っている打点・既に乗ったダメカン」の関数で、
  「型が完成しているか」（主砲のエネ色が同一個体に揃った・移動エンジンが武装した等）
  という**準備状態**を区別できない。そこで LLM 自己一貫性抽出で得たデッキ固有の
  コンボ知識（data/llm_combo_spec_dragapult.json）を重み付き指示関数の和として
  ポテンシャル化する:
    Φ_combo(p) = clip( Σ_k w_k · I_k(p側の盤面) , 0, 1 )
  ゼロサム性維持のため shaping には自相差分 Φ_combo(自) − Φ_combo(相) を使う
  （視点反転で厳密に符号反転）。枠組み（指示関数→clip→差分）はデッキ非依存で、
  デッキ固有のカードID・重み・ターン窓は COMBO_KNOWLEDGE テーブルに隔離される。

合成:
  Φ_total = Φ_lethal + w2·Φ_dmg + w3·(Φ_combo(自) − Φ_combo(相))
  （w2 = cfg.oracle_dmg_coef 既定0.05, w3 = cfg.oracle_combo_coef 既定0.0（オプトイン）,
    w2=w3=0 で従来と完全同一）

方策不変性:
  Φ_total ∈ [-1-w2, 1+w2] をポテンシャルとし、既存 PBRS と同じ Ng et al. (1999)
  形 r'_t = r_t + λ(γΦ(s_{t+1}) − Φ(s_t))（終端Φ=0, ppo.py pbrs_shaped_rewards
  を再利用）で shaping する。γ≈1 では PerfectDou の adv_t − adv_{t-1} 差分形式と
  一致し、望遠鏡和により Σshaping = λ(0 − Φ(s_0)) となって最適方策を変えない。
  Φ が状態のみの関数である限り成分をいくつ合成しても不変性は保たれる。
  距離/経済近似の粗さは学習速度にのみ影響し、正しさ（収束先）には影響しない。
"""
from __future__ import annotations

import math
from typing import Any, Mapping

from ..envs import sdk_adapter
from ..utils.logging import get_logger
from .nashpg import NashPGTrainer
from .ppo import SoftPPOTrainer, TransitionV3, pbrs_shaped_rewards

log = get_logger("oracle")

# 距離の上限（ターン）。「攻め手が無い」盤面はこの値に張り付く。
DIST_CAP = 30.0
# CardType.BASIC_ENERGY / SPECIAL_ENERGY（cg.api.CardType と一致）
_ENERGY_CARD_TYPES = (5, 6)
# 相手場が空/不明のときの既定値（標準的なたね〜1進化の中間）
_DEFAULT_HP = 120.0

# ---------------------------------------------------------------------------
# 【デッキ知識テーブル】このテーブルは LLM 抽出 spec
# （data/llm_combo_spec_dragapult.json, 2026-07-26, 自己一貫性2/3以上のみ採用・
#   JP_Card_Data.csv 照合済み）から生成された **デッキ固有の定数** である。
# Φ_combo の枠組み（役割別指示関数の重み付き和 → clip → 自相差分の zero-sum 形）
# はデッキ非依存であり、カードID・エネ型・重み・ターン窓というデッキ知識は
# すべてこのテーブルに隔離されている。別デッキへ展開する際は当該デッキの
# spec からこのテーブルを再生成して combo_readiness(knowledge=...) に渡せばよい。
#
# 役割語彙（フレームワーク側が解釈する汎用スロット）:
#   attacker    : 主砲。attack_energy の全色が同一個体に付いて「即応」
#   mover       : ダメカン移動エンジン。mover_energy 装着＋自陣に弾（ダメカン）で「武装」
#   engine_stadium: 弾供給スタジアム。mover 在場かつ序盤窓でのみ価値
#   protector   : 設営期のベンチ保護役（ベンチ在場が発動条件）
# 注: 状態dictの mon["energies"] は cg.api.EnergyType 列（カードIDではない）。
#     spec の fire=2/psychic=5/darkness=7 は EnergyType の値と一致しており、
#     基本エネのみの本デッキでは型一致カウントで正確に判定できる。
COMBO_KNOWLEDGE: dict[str, Any] = {
    "deck": "Dragapult（ユーザー原案・マシマシラ悪タッチ型）",
    "source": "data/llm_combo_spec_dragapult.json",
    "attacker_id": 121,          # ドラパルトex（ファントムダイブ）
    "attack_energy": (2, 5),     # EnergyType.FIRE, EnergyType.PSYCHIC（炎+超を同一個体に）
    "mover_id": 112,             # マシマシラ（特性アドレナブレイン）
    "mover_energy": 7,           # EnergyType.DARKNESS（特性の起動条件）
    "engine_stadium_id": 1260,   # 危ない廃墟（弾供給。ロケット団の監視塔1256と排他）
    "protector_id": 343,         # シェイミ（はなのカーテン。非ルールのベンチを保護）
    "weights": {                 # spec reward_terms.phi_combo_terms の重み（Σ=1.0）
        "phantom_dive_ready": 0.4,
        "munkidori_armed": 0.3,
        "ruins_active_early": 0.2,
        "shaymin_early": 0.1,
    },
    # turn はグローバルカウント（1=先攻の1ターン目, 2=後攻の1ターン目, …）なので
    # turn≤6 ≒ 両者の3ターン目まで（specの「T3+でファントムダイブ開始」と整合）、
    # turn≤4 ≒ 両者の2ターン目まで（設営期）。
    "stadium_turn_max": 6,
    "protector_turn_max": 4,
}


def _field_pokemon(player_state: Mapping) -> list[dict]:
    """active + bench の非None ポケモン dict（features._field_pokemon と同義）。"""
    out: list[dict] = []
    for z in ("active", "bench"):
        for p in (player_state.get(z) or []):
            if p:
                out.append(p)
    return out


def _prize_value(cdata: Any) -> float:
    """このポケモンをKOしたとき相手が取れるサイド枚数（megaEx=3 > ex=2 > 1）。"""
    if cdata is None:
        return 1.0
    if getattr(cdata, "megaEx", False):
        return 3.0
    if getattr(cdata, "ex", False):
        return 2.0
    return 1.0


def _hand_energy_count(hand_ids: list[int], cards: Mapping[int, Any]) -> int:
    """手札IDのうちエネルギーカードの枚数（完全情報＝特権Criticと同じ経路）。"""
    n = 0
    for cid in hand_ids:
        c = cards.get(int(cid))
        if c is not None and int(getattr(c, "cardType", -1)) in _ENERGY_CARD_TYPES:
            n += 1
    return n


def lethal_distance(
    cur: Mapping,
    player: int,
    hand_ids: list[int] | None = None,
    cards: Mapping[int, Any] | None = None,
    attacks: Mapping[int, Any] | None = None,
) -> float:
    """player が残りサイドを取り切るまでの概算ターン数（小さいほどリーサルが近い）。

    Args:
        cur: obs["current"]（完全情報視点で読む生の状態dict）
        player: 距離を測るプレイヤー index（0/1）
        hand_ids: player の手札カードID列。None なら cur.players[player].hand を読む
            （自分視点obsでは自手札のみ可視。相手側は収集ループのキャッシュを渡す）。
        cards/attacks: cardId->CardData / attackId->Attack。None なら SDK テーブル。
            テストでは合成テーブルを注入できる。
    """
    if cards is None:
        cards = sdk_adapter.card_table()
    if attacks is None:
        attacks = sdk_adapter.attack_table()
    players = cur.get("players") or []
    if not 0 <= player < len(players):
        return DIST_CAP
    me = players[player]
    opp = players[1 - player]

    prizes_left = len(me.get("prize") or [])
    if prizes_left <= 0:
        return 0.0  # サイドを取り切った＝勝利条件成立

    # --- 相手盤面: 平均残りHPと平均サイド価値（KOサイクルの分母） ---
    opp_field = _field_pokemon(opp)
    if opp_field:
        hps: list[float] = []
        pvs: list[float] = []
        for mon in opp_field:
            cdata = cards.get(int(mon.get("id", 0)))
            hp = mon.get("hp")
            if hp is None:
                hp = getattr(cdata, "hp", None) if cdata is not None else None
            hps.append(float(hp or _DEFAULT_HP))
            pvs.append(_prize_value(cdata))
        avg_hp = max(sum(hps) / len(hps), 10.0)
        prize_per_ko = max(sum(pvs) / len(pvs), 1.0)
    else:
        avg_hp, prize_per_ko = _DEFAULT_HP, 1.0
    n_kos = math.ceil(prizes_left / prize_per_ko)

    # --- 自分の手札エネ（不足分のドロー待ちペナルティに使う） ---
    if hand_ids is None:
        hand_ids = [int(c.get("id", 0)) for c in (me.get("hand") or []) if c]
    hand_energy = _hand_energy_count(hand_ids, cards)

    # --- 場の各(ポケモン, ワザ)の最短リーサルの min ---
    best = DIST_CAP
    for mon in _field_pokemon(me):
        cdata = cards.get(int(mon.get("id", 0)))
        if cdata is None:
            continue
        attached = len(mon.get("energies") or [])
        for aid in (getattr(cdata, "attacks", None) or []):
            atk = attacks.get(int(aid))
            if atk is None:
                continue
            dmg = float(getattr(atk, "damage", 0) or 0)
            if dmg <= 0:
                continue  # ダメージ0の効果ワザは距離に寄与しない（近似）
            missing = max(0, len(getattr(atk, "energies", None) or []) - attached)
            t_ready = missing + 0.5 * max(0, missing - hand_energy)
            turns_per_ko = math.ceil(avg_hp / dmg)
            best = min(best, t_ready + n_kos * turns_per_ko)
    return min(best, DIST_CAP)


def oracle_advantage(
    obs: Mapping,
    opp_hand_ids: list[int] | None = None,
    cards: Mapping[int, Any] | None = None,
    attacks: Mapping[int, Any] | None = None,
) -> float:
    """Φ = (相手のリーサル距離 − 自分のリーサル距離) / DIST_CAP ∈ [-1, 1]。

    距離は小さいほど有利なので、自分が先にリーサルへ届く盤面ほど正の値になる。
    DIST_CAP で正規化し、勝敗報酬±1と同じスケールへ揃える（λ=0.1 で shaping の
    1stepあたり寄与は最大±0.2λ程度）。
    """
    cur = obs.get("current") or {}
    me = int(cur.get("yourIndex", 0))
    my_dist = lethal_distance(cur, me, None, cards, attacks)
    opp_dist = lethal_distance(cur, 1 - me, opp_hand_ids or [], cards, attacks)
    return (opp_dist - my_dist) / DIST_CAP


# ---------------- 第2ポテンシャル: ダメカン経済（H8-W3） ----------------
# 正規化分母 = 標準ルールの総サイド枚数。両陣営の Σ(サイド価値×KO到達度²) の差を
# このスケールで割ることで、勝敗報酬±1・Φ_lethal と同じ土俵に載せる。
PRIZES_NORM = 6.0


def _ko_progress(mon: Mapping, cards: Mapping[int, Any]) -> tuple[float, float]:
    """(KO到達度 q ∈ [0,1], サイド価値) を返す。

    q = 乗っているダメカン / 最大HP。状態dictは hp=残りHP / maxHp=最大HP を持つ
    （features.py _entity_feats と同じ読み方）。maxHp 欠落時は カードデータの
    hp → _DEFAULT_HP の順でフォールバックする（lethal_distance と同じ流儀）。
    """
    cdata = cards.get(int(mon.get("id", 0)))
    max_hp = mon.get("maxHp")
    if max_hp is None:
        max_hp = getattr(cdata, "hp", None) if cdata is not None else None
    max_hp = float(max_hp or _DEFAULT_HP)
    hp = mon.get("hp")
    remain = max_hp if hp is None else float(hp)
    counters = max(0.0, max_hp - remain)
    q = min(1.0, counters / max(max_hp, 10.0))
    return q, _prize_value(cdata)


def _side_economy(field: list[dict], cards: Mapping[int, Any]) -> float:
    """片陣営のダメカン経済 = Σ サイド価値 × q²（凸重み）。

    凸性 q² により同量のダメカンでも「集約」が「ばら撒き」より高評価になる
    （1体に90% → 0.81 > 45%×2体 → 0.405）。ばら撒き→移動で集約する行動は
    Φ_dmg の増分として毎手の即時報酬に現れる。
    """
    total = 0.0
    for mon in field:
        q, pv = _ko_progress(mon, cards)
        total += pv * q * q
    return total


def damage_economy(
    cur: Mapping,
    player: int,
    cards: Mapping[int, Any] | None = None,
) -> float:
    """Φ_dmg = (相手盤面のダメカン経済 − 自分盤面の同指標) / 6 ∈ [-1, 1]。

    「相手に乗せたダメカンの価値」から「自分が受けたダメカンの価値」を対称に
    引くため、視点反転で厳密に符号が反転する（zero-sum ポテンシャル）。
    特定カードのハードコードは無い: ダメカン移動・ばら撒き・ベンチ狙撃など
    あらゆるダメカン操作が「配置効率」という同一の物差しで評価される。
    """
    if cards is None:
        cards = sdk_adapter.card_table()
    players = cur.get("players") or []
    if not 0 <= player < len(players):
        return 0.0
    gain = _side_economy(_field_pokemon(players[1 - player]), cards)
    loss = _side_economy(_field_pokemon(players[player]), cards)
    val = (gain - loss) / PRIZES_NORM
    return max(-1.0, min(1.0, val))


# ---------------- 第3ポテンシャル: LLM抽出コンボ即応度（H8-W4） ----------------


def _energy_type_count(mon: Mapping, etype: int) -> int:
    """mon に付いている指定 EnergyType の枚数。

    状態dictの energies は cg.api.Pokemon.energies = list[EnergyType]
    （カードIDではなくエネルギー型の列。features._entity_feats と同じ読み方）。
    """
    return sum(1 for e in (mon.get("energies") or []) if int(e) == int(etype))


def _damage_counters(mon: Mapping, cards: Mapping[int, Any]) -> float:
    """乗っているダメカン個数 = (maxHp − hp) / 10。

    maxHp 欠落時のフォールバック順（カードデータhp → _DEFAULT_HP）は
    _ko_progress と同一の流儀。
    """
    cdata = cards.get(int(mon.get("id", 0)))
    max_hp = mon.get("maxHp")
    if max_hp is None:
        max_hp = getattr(cdata, "hp", None) if cdata is not None else None
    max_hp = float(max_hp or _DEFAULT_HP)
    hp = mon.get("hp")
    remain = max_hp if hp is None else float(hp)
    return max(0.0, max_hp - remain) / 10.0


def combo_readiness(
    cur: Mapping,
    player: int,
    cards: Mapping[int, Any] | None = None,
    knowledge: Mapping[str, Any] | None = None,
) -> float:
    """Φ_combo(player) = clip(Σ w_k·I_k, 0, 1) — 盤面の「型の完成度」。

    指示関数（重みは knowledge["weights"]・既定は LLM 抽出 spec の値）:
      phantom_dive_ready (0.4): attacker に attack_energy の全色が同一個体に付着
          （＝主砲が即応。エネが別個体に分散していても発火しない）
      munkidori_armed    (0.3): mover が mover_energy を装着 ∧ 自陣総ダメカン≥1
          （＝特性の起動条件と弾が両方存在。弾なしの武装だけでは発火しない）
      ruins_active_early (0.2): engine_stadium 在場 ∧ mover 在場 ∧ turn≤6
          【specからの逸脱】spec の式は I[stadium==1260]·I[turn≤6] のみだが、
          スタジアムは両者共有 state のため無条件だと自相差分で恒等的に相殺され
          死に項になる。spec 自身の §combo_lines.ruins_munkidori_engine
          （consistency 3/3）が「マシマシラ在場」を要件に挙げているため、
          mover 在場ゲートを追加してエンジンを実際に運用する側へ
          非対称に価値づける（両者が mover を出した鏡面では正しく相殺）。
      shaymin_early      (0.1): protector が **ベンチ** に在場 ∧ turn≤4
          【specからの微修正】spec の own_field[1:] は active が空のとき
          ベンチ先頭を取りこぼすため、players[p].bench を直接読む
          （はなのカーテンの発動条件「ベンチにいるかぎり」にも忠実）。

    turn はグローバルカウント（cg.api.State.turn）。Φ_combo は状態のみの関数
    なので PBRS の方策不変性を壊さない（turn 窓による不連続もポテンシャル差分
    として正しく望遠鏡する）。
    """
    kn = knowledge or COMBO_KNOWLEDGE
    if cards is None:
        cards = sdk_adapter.card_table()
    players = cur.get("players") or []
    if not 0 <= player < len(players):
        return 0.0
    ps = players[player]
    field = _field_pokemon(ps)
    turn = int(cur.get("turn", 0) or 0)
    w = kn["weights"]
    phi = 0.0

    # (1) 主砲即応: コスト全色が同一個体に揃った attacker が場に居る
    e_types = kn["attack_energy"]
    if any(
        int(m.get("id", 0)) == kn["attacker_id"]
        and all(_energy_type_count(m, et) >= 1 for et in e_types)
        for m in field
    ):
        phi += w["phantom_dive_ready"]

    # (2) 移動エンジン武装: 起動エネ装着 ∧ 自陣に弾（総ダメカン≥1）
    armed = any(
        int(m.get("id", 0)) == kn["mover_id"]
        and _energy_type_count(m, kn["mover_energy"]) >= 1
        for m in field
    )
    if armed and sum(_damage_counters(m, cards) for m in field) >= 1.0:
        phi += w["munkidori_armed"]

    # (3) 弾供給スタジアム稼働（序盤窓・mover在場ゲート）
    stadium = cur.get("stadium") or []
    ruins = bool(stadium) and stadium[0] is not None and \
        int(stadium[0].get("id", 0)) == kn["engine_stadium_id"]
    has_mover = any(int(m.get("id", 0)) == kn["mover_id"] for m in field)
    if ruins and has_mover and turn <= kn["stadium_turn_max"]:
        phi += w["ruins_active_early"]

    # (4) 設営期ベンチ保護: protector がベンチに在場
    if turn <= kn["protector_turn_max"] and any(
        m is not None and int(m.get("id", 0)) == kn["protector_id"]
        for m in (ps.get("bench") or [])
    ):
        phi += w["shaymin_early"]

    return max(0.0, min(1.0, phi))


def combo_advantage(
    cur: Mapping,
    player: int,
    cards: Mapping[int, Any] | None = None,
    knowledge: Mapping[str, Any] | None = None,
) -> float:
    """Φ_combo の zero-sum 形 = Φ_combo(player) − Φ_combo(相手) ∈ [-1, 1]。

    両陣営を同一の知識テーブルで評価して差を取るため、視点反転で厳密に
    符号が反転する（Φ_lethal / Φ_dmg と同じ反対称性）。相手が同型デッキ
    （自己対戦の鏡面）なら相手側指示関数も意味を持ち、非同型デッキなら
    相手側はほぼ 0 に留まって自陣の準備進捗だけが残る。
    """
    players = cur.get("players") or []
    if len(players) < 2 or not 0 <= player < len(players):
        return 0.0
    if cards is None:
        cards = sdk_adapter.card_table()
    return (
        combo_readiness(cur, player, cards, knowledge)
        - combo_readiness(cur, 1 - player, cards, knowledge)
    )


def oracle_phi_total(
    obs: Mapping,
    opp_hand_ids: list[int] | None = None,
    dmg_coef: float = 0.05,
    combo_coef: float = 0.05,
    cards: Mapping[int, Any] | None = None,
    attacks: Mapping[int, Any] | None = None,
) -> tuple[float, float, float, float]:
    """Φ_total = Φ_lethal + w2·Φ_dmg + w3·Φ_combo差分。

    (total, lethal, dmg, combo) を返す。w2=w3=0 で従来の oracle_advantage と
    完全一致（後方互換）。分解値は統計ログ用。
    """
    phi_l = oracle_advantage(obs, opp_hand_ids, cards, attacks)
    cur = obs.get("current") or {}
    me = int(cur.get("yourIndex", 0))
    phi_d = damage_economy(cur, me, cards)
    phi_c = combo_advantage(cur, me, cards)
    total = phi_l + dmg_coef * phi_d + combo_coef * phi_c
    return total, phi_l, phi_d, phi_c


def apply_oracle_shaping(
    traj: list[TransitionV3],
    coef: float,
    gamma: float,
) -> list[float]:
    """traj の reward へ λ(γΦ(s') − Φ(s)) を加算し、加えた shaping 列を返す。

    Φ は収集時に焼き込まれた tr.oracle_phi。終端は Φ=0（pbrs_shaped_rewards の
    契約どおり）なので、γ=1 なら Σshaping = −λΦ(s_0) に望遠鏡する。
    """
    if not traj:
        return []
    raw = [tr.reward for tr in traj]
    phis = [tr.oracle_phi for tr in traj]
    shaped = pbrs_shaped_rewards(raw, phis, coef, gamma)
    deltas = [s - r for s, r in zip(shaped, raw)]
    for tr, r in zip(traj, shaped):
        tr.reward = r
    return deltas


class OracleRewardMixin:
    """SoftPPOTrainer 系へオラクル中間報酬を合成する mixin。

    使い方: `class OracleNashPGTrainer(OracleRewardMixin, NashPGTrainer)` のように
    MRO の先頭へ置く。フックは2点のみ:
      - _act        : 収集時に生obs＋特権手札から Φ を計算し Transition へ焼き込む
      - _apply_pbrs : 基底（PBRS-Φ / NashPG報酬正則化）の後に shaping を加算
    どちらも super() へ委譲するため NashPG の報酬正則化・KL(π‖π_ref) と両立する。

    追加設定（cfg・configs/nashpg_oracle_dragapult.yaml の oracle 節）:
      oracle_coef        : λ_oracle 初期値（既定 0.1）
      oracle_coef_end    : 減衰後の値（既定 0.0）
      oracle_decay_steps : 線形減衰の環境step数（既定 0 = 減衰なし）。
                           終盤は勝敗報酬に信用割当を譲るため本走では減衰を推奨。
      oracle_dmg_coef    : Φ_total = Φ_lethal + w2·Φ_dmg の w2（既定 0.05。
                           0.0 で従来のリーサル距離のみに戻る）。
      oracle_combo_coef  : 第3項 w3·(Φ_combo(自)−Φ_combo(相)) の w3（既定 0.0=オプトイン。旧config再走時の暗黙混入を防ぐ。
                           0.0 で W3 までの構成と同一。knowledge テーブルは
                           COMBO_KNOWLEDGE＝LLM抽出specから生成）。
    """

    def __init__(self, net, deck: list[int], cfg: dict) -> None:
        super().__init__(net, deck, cfg)
        self._oracle_coef0 = float(cfg.get("oracle_coef", 0.1))
        self._oracle_coef_end = float(cfg.get("oracle_coef_end", 0.0))
        self._oracle_decay_steps = int(cfg.get("oracle_decay_steps", 0))
        self._oracle_dmg_coef = float(cfg.get("oracle_dmg_coef", 0.05))
        self._oracle_combo_coef = float(cfg.get("oracle_combo_coef", 0.0))
        self._oracle_coef = self._oracle_coef0
        # collect 毎にリセットする shaping 統計
        self._orc_sum = 0.0
        self._orc_abs = 0.0
        self._orc_phi_sum = 0.0
        self._orc_dmg_sum = 0.0
        self._orc_dmg_abs = 0.0
        self._orc_combo_sum = 0.0
        self._orc_combo_abs = 0.0
        self._orc_combo_fire = 0
        self._orc_n = 0
        log.info(
            "オラクル中間報酬: λ=%.3f→%.3f over %d steps"
            "（Φ_total=リーサル距離差/%.0f + %.3f×ダメカン経済"
            " + %.3f×コンボ即応度差, PBRS形式で方策不変）",
            self._oracle_coef0, self._oracle_coef_end,
            self._oracle_decay_steps, DIST_CAP, self._oracle_dmg_coef,
            self._oracle_combo_coef,
        )

    # ---- 収集: 生obsが見える唯一の共通点で Φ を焼き込む ----
    def _act(self, obs: dict, tracker, opp_hand_ids: list[int] | None = None):
        tr, chosen = super()._act(obs, tracker, opp_hand_ids)
        phi_total, _, phi_dmg, phi_combo = oracle_phi_total(
            obs, opp_hand_ids, self._oracle_dmg_coef, self._oracle_combo_coef)
        tr.oracle_phi = phi_total
        tr.oracle_dmg = phi_dmg
        tr.oracle_combo = phi_combo
        return tr, chosen

    # ---- GAE前の軌跡後処理: 基底の後にオラクル差分を加算 ----
    def _apply_pbrs(self, traj: list[TransitionV3]) -> None:
        super()._apply_pbrs(traj)
        if self._oracle_coef <= 0.0 or not traj:
            return
        deltas = apply_oracle_shaping(
            traj, self._oracle_coef, float(self.cfg["gamma"]))
        self._orc_sum += sum(deltas)
        self._orc_abs += sum(abs(d) for d in deltas)
        self._orc_phi_sum += sum(tr.oracle_phi for tr in traj)
        self._orc_dmg_sum += sum(tr.oracle_dmg for tr in traj)
        self._orc_dmg_abs += sum(abs(tr.oracle_dmg) for tr in traj)
        self._orc_combo_sum += sum(tr.oracle_combo for tr in traj)
        self._orc_combo_abs += sum(abs(tr.oracle_combo) for tr in traj)
        self._orc_combo_fire += sum(1 for tr in traj if tr.oracle_combo != 0.0)
        self._orc_n += len(deltas)

    def collect(self, n_games: int) -> tuple[list[TransitionV3], dict]:
        # λ の線形減衰（fit() の KL/PBRS 減衰と同式。基底 fit を変えずに済むよう
        # collect 先頭で global_step から算出する）
        if self._oracle_decay_steps > 0:
            frac = min(1.0, self.global_step / self._oracle_decay_steps)
            self._oracle_coef = (
                self._oracle_coef0
                + (self._oracle_coef_end - self._oracle_coef0) * frac)
        else:
            self._oracle_coef = self._oracle_coef0
        self._orc_sum = self._orc_abs = self._orc_phi_sum = 0.0
        self._orc_dmg_sum = self._orc_dmg_abs = 0.0
        self._orc_combo_sum = self._orc_combo_abs = 0.0
        self._orc_combo_fire = 0
        self._orc_n = 0
        data, stats = super().collect(n_games)
        stats["oracle_coef"] = self._oracle_coef
        if self._orc_n > 0:
            # 基底 fit() が数値statsを一括でTBへ流す（5_その他/oracle_* に自動記録）
            stats["oracle_shaping_mean"] = self._orc_sum / self._orc_n
            stats["oracle_shaping_abs_mean"] = self._orc_abs / self._orc_n
            stats["oracle_phi_mean"] = self._orc_phi_sum / self._orc_n
            stats["oracle_dmg_mean"] = self._orc_dmg_sum / self._orc_n
            stats["oracle_dmg_abs_mean"] = self._orc_dmg_abs / self._orc_n
            stats["oracle_combo_mean"] = self._orc_combo_sum / self._orc_n
            stats["oracle_combo_abs_mean"] = self._orc_combo_abs / self._orc_n
            # 発火率 = Φ_combo差分が非零だったstepの割合（鏡面相殺も0側に数える）
            stats["oracle_combo_fire_rate"] = self._orc_combo_fire / self._orc_n
            log.info(
                "[Oracle] λ=%.4f mean(Φ_total)=%.4f mean(Φ_dmg)=%.4f "
                "mean(|Φ_dmg|)=%.4f mean(Φ_combo)=%.4f mean(|Φ_combo|)=%.4f "
                "fire(Φ_combo)=%.3f mean(shaping)=%.5f mean(|shaping|)=%.5f n=%d",
                self._oracle_coef, stats["oracle_phi_mean"],
                stats["oracle_dmg_mean"], stats["oracle_dmg_abs_mean"],
                stats["oracle_combo_mean"], stats["oracle_combo_abs_mean"],
                stats["oracle_combo_fire_rate"],
                stats["oracle_shaping_mean"], stats["oracle_shaping_abs_mean"],
                self._orc_n,
            )
        return data, stats


class OracleNashPGTrainer(OracleRewardMixin, NashPGTrainer):
    """H8本命: NashPG（π_ref正則化）＋オラクル中間報酬の合成トレーナ。

    報酬は加算的に合成される:
      r'_t = r_t − η(logπ − logπ_ref) + λ_oracle(γΦ_{t+1} − Φ_t) [+ PBRS-Φ]
    """


class OracleSoftPPOTrainer(OracleRewardMixin, SoftPPOTrainer):
    """素のPPO＋オラクル中間報酬（アブレーション比較用）。"""
