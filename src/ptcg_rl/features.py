"""観測・選択肢の featurizer。

生 obs_dict を方策・価値ネットが食えるテンソル素材へ変換する。設計上の要点:
  - 埋め込み用の整数ID（cardId / optionType）と、MLP用の連続特徴を分離して出力。
    ネット側で nn.Embedding(cardId), nn.Embedding(optionType) を引く。
  - **手番プレイヤー視点(egocentric)** に正規化（me=players[yourIndex]）。同一ネットを
    両プレイヤーで共有でき、自己対戦と一貫する。
  - エンティティ(場/ベンチ/手札/トラッシュのカード)は可変長集合 → ネットで集約。

次元定数（ネット構築時に参照）:
  NUM_CARD_IDS / NUM_OPTION_TYPES / ENTITY_CONT_DIM / OPTION_CONT_DIM / GLOBAL_DIM
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np

from .envs import sdk_adapter

# --- 定数 ---
NUM_CARD_IDS = 1268        # cardId 1..1267 + 0(none/pad)
# OptionType 0..16 に加え、合成の STOP（選択終了/見送り）トークンを 17 に予約する。
# minCount==0 の可変枚数(0..N)決定でのみ選択肢末尾に付与し、方策が「何も選ばない/
# ここで打ち切る」を明示的に表現・学習できるようにする（推論時の枚数強制バグの解消）。
STOP_OPTION_TYPE = 17
NUM_OPTION_TYPES = 18      # OptionType 0..16 + STOP(17)
NUM_ENERGY_TYPES = 12      # EnergyType 0..11
NUM_CARD_TYPES = 7         # CardType 0..6
_ZONES = ("active", "bench", "hand", "discard")
NUM_ZONES = len(_ZONES)

# --- ルールベース由来の派生特徴に使うカードID（Alakazamライン / ドラパルト判定） ---
# 学生方策はメモリレスなので、rule-base が永続ログから得ている高信号を obs だけから
# 近似計算して global 特徴に注入する（[[il-rl-plan]] Phase0.5）。
_PSY_LINE_IDS = {741, 742, 743}          # Abra / Kadabra / Alakazam
_ALAKAZAM_ID = 743
_DRAGAPULT_MARKER_IDS = {119, 120, 121, 235}  # Dreepy / Drakloak / Dragapult ex / Budew
_WATCHTOWER_ID = 1256                    # Team Rocket's Watchtower（ドラパルト系の指標）
_DECKOUT_RISK_THRESHOLD = 8


def _norm(x: float, scale: float) -> float:
    return float(x) / scale if scale else 0.0


def _onehot(idx: int | None, n: int) -> list[float]:
    v = [0.0] * n
    if idx is not None and 0 <= int(idx) < n:
        v[int(idx)] = 1.0
    return v


# ---------- エンティティ（カード）特徴 ----------
# レイアウト: zone(4) + is_mine(1) + is_pokemon(1) + hp_ratio(1) + dmg_ratio(1)
#  + n_energy(1) + energy_by_type(12) + n_tools(1) + appearThisTurn(1)
#  + status(5) + cdata_flags(6: basic/stage1/stage2/ex/megaEx/tera)
#  + cardType_onehot(7) + cdata_hp(1) + retreat(1) + energyType_onehot(12)
ENTITY_CONT_DIM = NUM_ZONES + 1 + 1 + 1 + 1 + 1 + NUM_ENERGY_TYPES + 1 + 1 + 5 + 6 \
    + NUM_CARD_TYPES + 1 + 1 + NUM_ENERGY_TYPES


def _entity_feats(card: dict, zone: str, is_mine: bool, is_pokemon: bool,
                  status: dict | None) -> list[float]:
    cdata = sdk_adapter.card_table().get(int(card.get("id", 0)))
    f: list[float] = []
    f += _onehot(_ZONES.index(zone), NUM_ZONES)
    f.append(1.0 if is_mine else 0.0)
    f.append(1.0 if is_pokemon else 0.0)
    # 動的（場のポケモンのみ）
    hp = card.get("hp"); maxhp = card.get("maxHp")
    if is_pokemon and maxhp:
        f.append(_norm(hp or 0, maxhp))
        f.append(_norm((maxhp - (hp or 0)), maxhp))
    else:
        f += [0.0, 0.0]
    energies = card.get("energies") or []
    f.append(_norm(len(energies), 6.0))
    ebin = [0.0] * NUM_ENERGY_TYPES
    for e in energies:
        if 0 <= int(e) < NUM_ENERGY_TYPES:
            ebin[int(e)] += 1.0 / 6.0
    f += ebin
    f.append(_norm(len(card.get("tools") or []), 2.0))
    f.append(1.0 if card.get("appearThisTurn") else 0.0)
    # 状態異常（activeのポケモンに対してのみ意味を持つ）
    st = status or {}
    f += [1.0 if st.get(k) else 0.0
          for k in ("poisoned", "burned", "asleep", "paralyzed", "confused")]
    # CardData 由来（静的）
    if cdata is not None:
        f += [1.0 if cdata.basic else 0.0, 1.0 if cdata.stage1 else 0.0,
              1.0 if cdata.stage2 else 0.0, 1.0 if cdata.ex else 0.0,
              1.0 if cdata.megaEx else 0.0, 1.0 if cdata.tera else 0.0]
        f += _onehot(cdata.cardType, NUM_CARD_TYPES)
        f.append(_norm(cdata.hp, 340.0))
        f.append(_norm(cdata.retreatCost, 4.0))
        f += _onehot(cdata.energyType, NUM_ENERGY_TYPES)
    else:
        f += [0.0] * (6 + NUM_CARD_TYPES + 1 + 1 + NUM_ENERGY_TYPES)
    return f


# ---------- グローバル特徴 ----------
# turn,turnActionCount, firstPlayer==me, 各フラグ4, prize me/opp, deck me/opp,
# hand me/opp, bench me/opp, stadium有無, + rule-base派生4
#   (相手ドラパルト系フラグ, deck-out risk, ライン上に超エネ有無, Alakazam攻撃可能近似)
_DERIVED_DIM = 4
GLOBAL_DIM = 2 + 1 + 4 + 2 + 2 + 2 + 2 + 1 + _DERIVED_DIM


def _field_pokemon(player_state: dict) -> list[dict]:
    """active + bench の非Noneポケモン dict を返す。"""
    out: list[dict] = []
    for z in ("active", "bench"):
        for p in (player_state.get(z) or []):
            if p:
                out.append(p)
    return out


def _derived_feats(cur: dict, me: int) -> list[float]:
    """rule-base が永続ログで得ている高信号を obs だけからメモリレス近似する。"""
    opp = 1 - me
    P = cur["players"]
    # ① 相手アーキ近似: 場にドラパルトライン/スボミー、または Watchtower stadium
    opp_field = _field_pokemon(P[opp])
    vs_dragapult = any(int(p.get("id", 0)) in _DRAGAPULT_MARKER_IDS for p in opp_field)
    if not vs_dragapult:
        for s in (cur.get("stadium") or []):
            if int(s.get("id", 0)) == _WATCHTOWER_ID:
                vs_dragapult = True
                break
    # ② deck-out risk: 自分の山札が閾値以下
    deckout_risk = P[me].get("deckCount", 60) <= _DECKOUT_RISK_THRESHOLD
    # ③/④ 自ライン上のエネ状況（このデッキは超エネを超ラインにしか付けない前提の近似）
    my_field = _field_pokemon(P[me])
    line_has_energy = any(
        int(p.get("id", 0)) in _PSY_LINE_IDS and len(p.get("energies") or []) >= 1
        for p in my_field
    )
    alakazam_can_attack = any(
        int(p.get("id", 0)) == _ALAKAZAM_ID and len(p.get("energies") or []) >= 1
        for p in my_field
    )
    return [
        1.0 if vs_dragapult else 0.0,
        1.0 if deckout_risk else 0.0,
        1.0 if line_has_energy else 0.0,
        1.0 if alakazam_can_attack else 0.0,
    ]


def _global_feats(cur: dict, me: int) -> list[float]:
    opp = 1 - me
    P = cur["players"]
    g: list[float] = []
    g.append(_norm(cur.get("turn", 0), 60.0))
    g.append(_norm(cur.get("turnActionCount", 0), 20.0))
    g.append(1.0 if cur.get("firstPlayer", -1) == me else 0.0)
    g += [1.0 if cur.get(k) else 0.0
          for k in ("supporterPlayed", "stadiumPlayed", "energyAttached", "retreated")]
    g.append(_norm(len(P[me].get("prize") or []), 6.0))
    g.append(_norm(len(P[opp].get("prize") or []), 6.0))
    g.append(_norm(P[me].get("deckCount", 0), 60.0))
    g.append(_norm(P[opp].get("deckCount", 0), 60.0))
    g.append(_norm(P[me].get("handCount", 0), 12.0))
    g.append(_norm(P[opp].get("handCount", 0), 12.0))
    g.append(_norm(len(P[me].get("bench") or []), 8.0))
    g.append(_norm(len(P[opp].get("bench") or []), 8.0))
    g.append(1.0 if (cur.get("stadium") or []) else 0.0)
    g += _derived_feats(cur, me)
    return g


# ---------- 選択肢特徴 ----------
# has_card_ref, ref_hand, ref_active, ref_bench, has_attack, atk_dmg, atk_ncost,
# is_end, is_yes, is_no, count_norm, remainEnergyCost, remainDamageCounter
OPTION_CONT_DIM = 13


def _option_feats(opt: dict, cur: dict, me: int, sel: dict) -> list[float]:
    t = opt.get("type")
    area = opt.get("area")
    cid = sdk_adapter.option_card_id(opt, cur, me)
    f: list[float] = []
    f.append(1.0 if cid > 0 else 0.0)
    f.append(1.0 if area == 2 else 0.0)   # HAND
    f.append(1.0 if area == 4 else 0.0)   # ACTIVE
    f.append(1.0 if area == 5 else 0.0)   # BENCH
    atk = opt.get("attackId")
    if atk is not None:
        a = sdk_adapter.attack_table().get(int(atk))
        f.append(1.0)
        f.append(_norm(a.damage if a else 0, 300.0))
        f.append(_norm(len(a.energies) if a else 0, 6.0))
    else:
        f += [0.0, 0.0, 0.0]
    f.append(1.0 if t == 14 else 0.0)     # END
    f.append(1.0 if t == 1 else 0.0)      # YES
    f.append(1.0 if t == 2 else 0.0)      # NO
    f.append(_norm(opt.get("number") or opt.get("count") or 0, 12.0))
    f.append(_norm(sel.get("remainEnergyCost", 0), 6.0))
    f.append(_norm(sel.get("remainDamageCounter", 0), 20.0))
    return f


@dataclass
class FeaturizedObs:
    entity_card_ids: np.ndarray   # int64 [N]
    entity_cont: np.ndarray       # float32 [N, ENTITY_CONT_DIM]
    global_feats: np.ndarray      # float32 [GLOBAL_DIM]
    option_type_ids: np.ndarray   # int64 [No]
    option_card_ids: np.ndarray   # int64 [No]
    option_cont: np.ndarray       # float32 [No, OPTION_CONT_DIM]

    @property
    def n_options(self) -> int:
        return int(self.option_type_ids.shape[0])

    @property
    def n_entities(self) -> int:
        return int(self.entity_card_ids.shape[0])


def encode_observation(obs_dict: dict) -> FeaturizedObs:
    """生 obs_dict -> FeaturizedObs。select は None でない前提（実自己対戦）。"""
    cur = obs_dict["current"]
    sel = obs_dict["select"]
    me = int(cur["yourIndex"])
    P = cur["players"]

    ent_ids: list[int] = []
    ent_cont: list[list[float]] = []

    def add(card, zone, mine, is_pkmn, status=None):
        ent_ids.append(int(card.get("id", 0)))
        ent_cont.append(_entity_feats(card, zone, mine, is_pkmn, status))

    for pi, mine in ((me, True), (1 - me, False)):
        ps = P[pi]
        status = {k: ps.get(k) for k in
                  ("poisoned", "burned", "asleep", "paralyzed", "confused")}
        for a in (ps.get("active") or []):
            if a:
                add(a, "active", mine, True, status)
        for b in (ps.get("bench") or []):
            if b:
                add(b, "bench", mine, True, None)
        for d in (ps.get("discard") or []):
            if d:
                add(d, "discard", mine, False, None)
    # 手札は自分のみ可視
    for h in (P[me].get("hand") or []):
        if h:
            add(h, "hand", True, False, None)

    if not ent_ids:  # 念のため（空集合回避）
        ent_ids.append(0)
        ent_cont.append([0.0] * ENTITY_CONT_DIM)

    opts = sel["option"]
    opt_type = [int(o.get("type", 0)) for o in opts]
    opt_cid = [sdk_adapter.option_card_id(o, cur, me) for o in opts]
    opt_cont = [_option_feats(o, cur, me, sel) for o in opts]

    # minCount==0（0..maxCount 枚の可変選択）には STOP トークンを末尾に付与する。
    # これにより「見送り(空選択)」「maxCount 未満で打ち切り」を方策が指せるようになる。
    # STOP は実 option ではないため、環境へ渡す前に必ず除去する（stop_index_of 参照）。
    if int(sel.get("minCount", 1)) == 0 and int(sel.get("maxCount", 1)) >= 1:
        opt_type.append(STOP_OPTION_TYPE)
        opt_cid.append(0)
        opt_cont.append([0.0] * OPTION_CONT_DIM)

    return FeaturizedObs(
        entity_card_ids=np.asarray(ent_ids, dtype=np.int64),
        entity_cont=np.asarray(ent_cont, dtype=np.float32),
        global_feats=np.asarray(_global_feats(cur, me), dtype=np.float32),
        option_type_ids=np.asarray(opt_type, dtype=np.int64),
        option_card_ids=np.asarray(opt_cid, dtype=np.int64),
        option_cont=np.asarray(opt_cont, dtype=np.float32),
    )


def stop_index_of(fo: FeaturizedObs) -> int:
    """FeaturizedObs に STOP トークンが付与されていればその option index、無ければ -1。

    STOP は encode_observation が minCount==0 決定の末尾にのみ付ける（→ 常に最終index）。
    """
    ot = fo.option_type_ids
    if ot.shape[0] and int(ot[-1]) == STOP_OPTION_TYPE:
        return int(ot.shape[0] - 1)
    return -1
