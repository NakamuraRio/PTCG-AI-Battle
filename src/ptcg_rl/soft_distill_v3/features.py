"""Soft Distillation v3 専用の情報集合・候補行動特徴。

改善点:
  1. source card と target entity を分離し、ATTACH/EVOLVE の対象を保持する。
  2. option の意味的同値グループを付与し、同一カードコピーを同値に扱える。
  3. 公開ログ履歴を固定長イベント列として保持し、History GRU に入力する。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import features as base
from ..envs import sdk_adapter

# v3.1: サーチ候補(area=1)を select["deck"] から解決するよう修正。旧データ/旧重みとは
# 特徴量の意味が変わるため、混在事故を防ぐ目的でスキーマ名を変える。
# v3.3: オラクル特徴（自リーサル算術）を候補6列＋状態2列で注入（REV:13/D15）。
# 旧重みはゼロ埋めで読め、出力は1ビットも変わらない（test_oracle_features.py で固定）。
# v3.4: 山札切れオラクル f7（C6納品・D16）を状態レベル4列で追加（REV:15）。
# レイアウトは [base | f6(2) | f7(4)]。旧重みは末尾ゼロ埋めで出力不変。
# v3.5(D17): 状態マージン f6c を追加し、打点系の正規化を /340 → /600 に統一。
# レイアウトは [base | f6(3) | f7(4)]。既存の重みは全て v3_2 以前なので末尾ゼロ埋めで出力不変。
SCHEMA_VERSION = "soft_distill_v3_5"
NUM_AREAS = 13                 # AreaType 0..12
ENTITY_POS_DIM = NUM_AREAS + 1 # area one-hot + slot index
NUM_ATTACK_IDS = 2048          # 現行SDK max=1556。未知値は末尾へclip。
NUM_CONTEXTS = 64              # SelectContext 0..48
NUM_SELECT_TYPES = 16          # SelectType 0..10
NUM_LOG_TYPES = 32             # LogType 0..23 (+ padding)
MAX_SELECT_COUNT = 60

HISTORY_CONT_DIM = 8
# 末尾3つ(v3.2で追加)は「同名カードが自分より前に何枚あるか」を候補へ直接渡す枠。
# 候補どうしは互いを見られない設計（cross-attentionの相手は盤面エンティティであって
# 他の候補ではない）ため、これが無いと**重複を数えること自体が原理的に不可能**だった。
# 教師はサーチ採点ループで `hand_counts[card.id] += 1` を回し、同名の2枚目以降を
# -100000(基本草は-200)する。その述語が
#   (手札にある同名の枚数) + (自分より前にある同名候補の数) > 0
# なので、この2成分とその論理和をそのまま特徴にする。
# v3.3 で末尾に「オラクル特徴」6列を追加する（f1打点/f2マージン/f3確実KO/
# f4確実リーサル/f5aボス対象マージン/f5bボス対象リーサル）。
# 打点算術はレベル1で一致率100%（3,262攻撃）を実測した lethal_oracle が出す。
CAND_ORACLE_DIM = 6
STATE_ORACLE_DIM = 3          # f6a min床 / f6b 確実帯 / f6c 状態マージン（v3.5）
# v3.4: f7a 枚数予測 / f7b 校正床 / f7c 警戒 / f7d 回避不能（C6 の deckout_oracle）
# **f7a は素の D̂/60 のまま渡す**（C6 は差分 (deckCount−D̂)/60 を提案したが、
# global には既に deckCount/60 が入っており、global_proj は Linear なので
# 差分は1層で構成可能＝表現力は等価。素のまま渡す方が
# 「エンコーダ値 == オラクル直接計算」の同一性検査（検証層3）が厳密になる）。
DECKOUT_STATE_DIM = 4
GLOBAL_DIM_V3 = base.GLOBAL_DIM + STATE_ORACLE_DIM + DECKOUT_STATE_DIM

CANDIDATE_CONT_DIM = (
    base.OPTION_CONT_DIM
    + 2 * base.ENTITY_CONT_DIM
    + 2 * NUM_AREAS
    + 7
    + 3
    + CAND_ORACLE_DIM
)

_AREA_TO_ZONE = {
    2: "hand",
    3: "discard",
    4: "active",
    5: "bench",
}


def _get(x: Any, key: str, default=None):
    if isinstance(x, dict):
        return x.get(key, default)
    return getattr(x, key, default)


def _onehot(index: int, size: int) -> list[float]:
    out = [0.0] * size
    if 0 <= index < size:
        out[index] = 1.0
    return out


def _card_at(cur: dict, player: int, area: int, index: int,
             sel: dict | None = None) -> dict | None:
    """選択肢が指すカードを引く。

    **山札(area=1)の扱いが特殊**: 観測のプレイヤー辞書に `deck` は無く（`deckCount`
    しか無い）、サーチで開示された中身は `select["deck"]` 側に入る。選択肢の index は
    そちらへのインデックスなので、sel を渡してそこから引く。

    これを見落とすと、ハイパーボール等の**サーチ候補が全て cardId=0（中身不明・
    特徴も全ゼロ）**になり、候補が互いに区別できなくなる。入力が同一で正解だけが
    違う教師例になるため、**何をどれだけ学習しても当てられない**（2026-08-08、
    実戦でサーチが実質ランダムになっていた原因）。
    """
    key = sdk_adapter.AREA_KEY.get(area)
    if key is None:
        return None
    if key == "stadium":
        arr = cur.get("stadium") or []
    elif key == "looking":
        arr = cur.get("looking") or []
    elif key == "deck":
        # サーチで開示された山札。非開示なら None のまま（情報を捏造しない）。
        arr = (sel.get("deck") or []) if sel else []
    else:
        players = cur.get("players") or []
        if not 0 <= player < len(players):
            return None
        arr = players[player].get(key) or []
    return arr[index] if 0 <= index < len(arr) else None


def _entity_cont(card: dict | None, area: int, is_mine: bool,
                 player_state: dict | None = None) -> list[float]:
    if card is None:
        return [0.0] * base.ENTITY_CONT_DIM
    zone = _AREA_TO_ZONE.get(area, "hand")
    is_pokemon = area in (4, 5)
    status = None
    if area == 4 and player_state is not None:
        status = {
            k: player_state.get(k)
            for k in ("poisoned", "burned", "asleep", "paralyzed", "confused")
        }
    return base._entity_feats(card, zone, is_mine, is_pokemon, status)


def _source_ref(opt: dict, me: int) -> tuple[int, int, int]:
    typ = int(opt.get("type", 0))
    raw_player = opt.get("playerIndex")
    player = me if raw_player is None else int(raw_player)
    area = opt.get("area")
    index = opt.get("index")
    if typ in (7, 8, 9) and area is None:
        # PLAY/ATTACH/EVOLVE の source index は手札index。
        area = 2
    elif typ in (12, 13) and (area is None or index is None):
        area, index, player = 4, 0, me
    return player, int(area or 0), int(index or 0)


def _target_ref(opt: dict, me: int) -> tuple[int, int, int] | None:
    if opt.get("inPlayArea") is not None and opt.get("inPlayIndex") is not None:
        raw_player = opt.get("playerIndex")
        return (
            me if raw_player is None else int(raw_player),
            int(opt["inPlayArea"]),
            int(opt["inPlayIndex"]),
        )
    if int(opt.get("type", 0)) == 13:  # ATTACK target: opponent active
        return (1 - me, 4, 0)
    return None


def _card_id(card: dict | None) -> int:
    return int(card.get("id", 0)) if card else 0


def _card_from_select(sel: dict, key: str) -> int:
    card = sel.get(key)
    return _card_id(card)


def _entity_positions(obs: dict, base_obs: base.FeaturizedObs) -> np.ndarray:
    cur = obs["current"]
    me = int(cur["yourIndex"])
    positions: list[list[float]] = []

    def add(area: int, index: int) -> None:
        positions.append(_onehot(area, NUM_AREAS) + [index / 12.0])

    for pi in (me, 1 - me):
        ps = cur["players"][pi]
        for area, key in ((4, "active"), (5, "bench"), (3, "discard")):
            for i, card in enumerate(ps.get(key) or []):
                if card:
                    add(area, i)
    for i, card in enumerate(cur["players"][me].get("hand") or []):
        if card:
            add(2, i)
    if not positions:
        positions.append([0.0] * ENTITY_POS_DIM)
    out = np.asarray(positions, dtype=np.float32)
    if out.shape[0] != base_obs.n_entities:
        raise ValueError(
            f"entity position mismatch: {out.shape[0]} != {base_obs.n_entities}"
        )
    return out


def _semantic_key(
    typ: int,
    source_id: int,
    target_id: int,
    source_area: int,
    target_area: int,
    context: int,
    context_card_id: int,
    effect_card_id: int,
    attack_id: int,
    opt: dict,
    source_cont: list[float],
    target_cont: list[float],
    source_is_me: bool,
    target_is_me: bool,
) -> tuple:
    """盤面上の意味が同じ候補をまとめる。生index/serialは意図的に除外する。"""
    return (
        typ,
        source_id,
        target_id,
        source_area,
        target_area,
        context,
        context_card_id,
        effect_card_id,
        attack_id,
        int(opt.get("number") or opt.get("count") or 0),
        int(source_is_me),
        int(target_is_me),
        tuple(round(float(x), 5) for x in source_cont),
        tuple(round(float(x), 5) for x in target_cont),
    )


@dataclass
class HistoryTracker:
    max_events: int = 96
    events: list[dict] = field(default_factory=list)
    last_turn: int | None = None

    def reset(self) -> None:
        self.events.clear()
        self.last_turn = None

    def observe(self, obs: dict) -> dict[str, np.ndarray]:
        cur = obs.get("current") or {}
        turn = int(cur.get("turn", 0))
        if self.last_turn is not None and turn < self.last_turn:
            self.events.clear()
        self.last_turn = turn
        self.events.extend(obs.get("logs") or [])
        if len(self.events) > self.max_events:
            self.events = self.events[-self.max_events:]
        return encode_history(self.events, int(cur.get("yourIndex", 0)))


def encode_history(events: list[dict], me: int) -> dict[str, np.ndarray]:
    type_ids: list[int] = []
    player_ids: list[int] = []
    card_ids: list[int] = []
    target_ids: list[int] = []
    attack_ids: list[int] = []
    cont: list[list[float]] = []
    for ev in events:
        typ = int(_get(ev, "type", -1))
        player = _get(ev, "playerIndex")
        if player is None:
            player_rel = 0
        else:
            player_rel = 1 if int(player) == me else 2
        card = int(
            _get(ev, "cardId", 0)
            or _get(ev, "cardIdAfter", 0)
            or _get(ev, "cardIdActive", 0)
            or 0
        )
        target = int(
            _get(ev, "cardIdTarget", 0)
            or _get(ev, "cardIdBench", 0)
            or _get(ev, "cardIdBefore", 0)
            or 0
        )
        attack = int(_get(ev, "attackId", 0) or 0)
        type_ids.append(max(typ + 1, 0))  # 0 is padding
        player_ids.append(player_rel)
        card_ids.append(card)
        target_ids.append(target)
        attack_ids.append(min(max(attack, 0), NUM_ATTACK_IDS - 1))
        cont.append([
            float(int(_get(ev, "fromArea", 0) or 0)) / 12.0,
            float(int(_get(ev, "toArea", 0) or 0)) / 12.0,
            float(_get(ev, "value", 0) or 0) / 340.0,
            1.0 if _get(ev, "putDamageCounter", False) else 0.0,
            1.0 if _get(ev, "isRecover", False) else 0.0,
            1.0 if _get(ev, "head", False) else 0.0,
            float(_get(ev, "result", 0) or 0) / 2.0,
            float(_get(ev, "reason", 0) or 0) / 4.0,
        ])
    return {
        "history_type_ids": np.asarray(type_ids, dtype=np.int64),
        "history_player_ids": np.asarray(player_ids, dtype=np.int64),
        "history_card_ids": np.asarray(card_ids, dtype=np.int64),
        "history_target_card_ids": np.asarray(target_ids, dtype=np.int64),
        "history_attack_ids": np.asarray(attack_ids, dtype=np.int64),
        "history_cont": np.asarray(cont, dtype=np.float32).reshape(
            -1, HISTORY_CONT_DIM
        ),
    }


def encode_observation_v3(
    obs: dict,
    history: dict[str, np.ndarray] | None = None,
    shield_lookup=None,
) -> dict[str, np.ndarray | int]:
    cur = obs["current"]
    sel = obs["select"]
    me = int(cur["yourIndex"])
    players = cur["players"]
    base_obs = base.encode_observation(obs)
    options = sel["option"]

    source_ids: list[int] = []
    target_ids: list[int] = []
    type_ids: list[int] = []
    context_ids: list[int] = []
    select_type_ids: list[int] = []
    context_card_ids: list[int] = []
    effect_card_ids: list[int] = []
    attack_ids: list[int] = []
    candidate_cont: list[list[float]] = []
    semantic_keys: list[tuple] = []

    context = int(sel.get("context", 0) or 0)
    select_type = int(sel.get("type", 0) or 0)
    context_card_id = _card_from_select(sel, "contextCard")
    effect_card_id = _card_from_select(sel, "effect")
    min_count = int(sel.get("minCount", 0))
    max_count = int(sel.get("maxCount", 0))

    for opt in options:
        typ = int(opt.get("type", 0))
        source_player, source_area, source_index = _source_ref(opt, me)
        source = _card_at(cur, source_player, source_area, source_index, sel)
        target_ref = _target_ref(opt, me)
        if target_ref is None:
            target_player, target_area, target_index = me, 0, 0
            target = None
        else:
            target_player, target_area, target_index = target_ref
            target = _card_at(cur, target_player, target_area, target_index, sel)

        source_is_me = source_player == me
        target_is_me = target_player == me
        source_cont = _entity_cont(
            source, source_area, source_is_me,
            players[source_player] if 0 <= source_player < 2 else None,
        )
        target_cont = _entity_cont(
            target, target_area, target_is_me,
            players[target_player] if 0 <= target_player < 2 else None,
        )
        attack_id = min(
            max(int(opt.get("attackId", 0) or 0), 0),
            NUM_ATTACK_IDS - 1,
        )
        source_id = _card_id(source)
        target_id = _card_id(target)
        old_cont = base._option_feats(opt, cur, me, sel)
        cont = (
            old_cont
            + source_cont
            + target_cont
            + _onehot(source_area, NUM_AREAS)
            + _onehot(target_area, NUM_AREAS)
            + [
                source_index / 60.0,
                target_index / 12.0,
                1.0 if source_is_me else 0.0,
                1.0 if target_is_me else 0.0,
                1.0 if target is not None else 0.0,
                min_count / 60.0,
                max_count / 60.0,
            ]
            + [0.0, 0.0, 0.0]      # v3.2: 重複3特徴。全候補を見終えてから後段で埋める
            + [0.0] * CAND_ORACLE_DIM   # v3.3: オラクル特徴。後段でまとめて埋める
        )

        type_ids.append(typ)
        source_ids.append(source_id)
        target_ids.append(target_id)
        context_ids.append(min(max(context, 0), NUM_CONTEXTS - 1))
        select_type_ids.append(min(max(select_type, 0), NUM_SELECT_TYPES - 1))
        context_card_ids.append(context_card_id)
        effect_card_ids.append(effect_card_id)
        attack_ids.append(attack_id)
        candidate_cont.append(cont)
        semantic_keys.append(_semantic_key(
            typ, source_id, target_id, source_area, target_area, context,
            context_card_id, effect_card_id, attack_id, opt,
            source_cont, target_cont, source_is_me, target_is_me,
        ))

    # --- v3.2: 同名カードの重複特徴を後段で埋める -------------------------
    # dup_before … 自分より前にある同じカードIDの候補数（教師の逐次カウンタと同義）
    # hand_same  … その時点で手札にある同じカードIDの枚数
    # already    … 上2つの合計が1以上か（教師の減点述語そのもの）
    _hand_same_count: dict[int, int] = {}
    for _c in (cur.get("players") or [{}, {}])[me].get("hand") or []:
        _cid = int(_get(_c, "id", 0) or 0)
        _hand_same_count[_cid] = _hand_same_count.get(_cid, 0) + 1
    _seen_before: dict[int, int] = {}
    for _i, _sid in enumerate(source_ids):
        _dup = _seen_before.get(_sid, 0)
        _hand = _hand_same_count.get(_sid, 0) if _sid else 0
        _o = CAND_ORACLE_DIM        # v3.3 で末尾に6列増えたぶんのオフセット
        candidate_cont[_i][-3 - _o] = min(_dup, 4) / 4.0
        candidate_cont[_i][-2 - _o] = min(_hand, 4) / 4.0
        candidate_cont[_i][-1 - _o] = 1.0 if (_dup + _hand) > 0 else 0.0
        if _sid:
            _seen_before[_sid] = _dup + 1

    # --- v3.3: オラクル特徴（torch 非依存の board_reading.oracle_features が計算） ---
    try:
        from ..board_reading import oracle_features as OF
        _oracle = OF.candidate_oracle_features(obs, shield_lookup=shield_lookup)
        _state_oracle = OF.state_oracle_features(obs, shield_lookup=shield_lookup)
    except Exception:
        # オラクルが落ちても特徴量化は止めない（全ゼロ＝旧挙動と同じ入力に見える）。
        # 提出経路で SDK が無い等の事故を、無言の全決定失敗にしないための保険。
        _oracle = np.zeros((len(options), CAND_ORACLE_DIM), dtype=np.float32)
        _state_oracle = np.zeros(STATE_ORACLE_DIM, dtype=np.float32)
    # v3.4: 山札切れ特徴（f7）。ctx は渡さない — C6 の実測で
    # 「ctx 有無でリスクレベルが変わるのは 1.4%・f7d は完全同一・f7c はむしろ
    # 渡さない方が適合率が高い」ため、配線コストを払わない判断（f7仕様 §4）。
    try:
        from ..board_reading import deckout_oracle as DO
        _deckout = DO.deckout_state_features(obs)
    except Exception:
        _deckout = np.zeros(DECKOUT_STATE_DIM, dtype=np.float32)
    for _i in range(len(candidate_cont)):
        if _i < len(_oracle):
            candidate_cont[_i][-CAND_ORACLE_DIM:] = [float(x) for x in _oracle[_i]]

    group_table: dict[tuple, int] = {}
    equiv_ids: list[int] = []
    for key in semantic_keys:
        if key not in group_table:
            group_table[key] = len(group_table)
        equiv_ids.append(group_table[key])

    hist = history or encode_history([], me)
    out: dict[str, np.ndarray | int] = {
        "entity_card_ids": base_obs.entity_card_ids,
        "entity_cont": base_obs.entity_cont,
        "entity_pos": _entity_positions(obs, base_obs),
        "global_feats": np.concatenate(
            [base_obs.global_feats, _state_oracle, _deckout]).astype(np.float32),
        "candidate_type_ids": np.asarray(type_ids, dtype=np.int64),
        "candidate_source_card_ids": np.asarray(source_ids, dtype=np.int64),
        "candidate_target_card_ids": np.asarray(target_ids, dtype=np.int64),
        "candidate_context_ids": np.asarray(context_ids, dtype=np.int64),
        "candidate_select_type_ids": np.asarray(select_type_ids, dtype=np.int64),
        "candidate_context_card_ids": np.asarray(context_card_ids, dtype=np.int64),
        "candidate_effect_card_ids": np.asarray(effect_card_ids, dtype=np.int64),
        "candidate_attack_ids": np.asarray(attack_ids, dtype=np.int64),
        "candidate_cont": np.asarray(candidate_cont, dtype=np.float32).reshape(
            -1, CANDIDATE_CONT_DIM
        ),
        "equiv_ids": np.asarray(equiv_ids, dtype=np.int64),
        "min_count": min_count,
        "max_count": max_count,
    }
    out.update(hist)
    return out
