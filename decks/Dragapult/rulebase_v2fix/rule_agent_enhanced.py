"""ドラパルト×マシマシラ 強化ルールベース教師 (rulebase_v2)

公式サンプルAI (decks/Dragapult/rulebase/rule_agent_dragapult.py) をベースに、
原案60枚（マシマシラ2/悪エネ3/危ない廃墟2/ヒカリ2/ジャッジマン1/シェイミ1）の
ドメイン知識を docs/ドラパルトマシマシラ模範プレイブック.md と
data/llm_combo_spec_dragapult.json に従って注入した改造版。

注入した知識（プレイブック該当節・AIログ採点チェックリストID）:
  1. エネ手貼りの優先順位 (§3/§4, C1/D2):
     超/炎 → ドラパルトライン専用。悪 → マシマシラ専用（他への悪貼りは全面禁止）。
     悪の手貼りは「ドラパルト1体目が攻撃可能 or 翌ターンに攻撃可能」になるまで待つ。
     アカマツ(Crispin)経由の悪加速は手貼り権を使わないため無条件で許可。
  2. アドレナブレイン (§2 KOライン表/§3, C2-C4):
     発動条件 = 武装済み(悪エネ付き) ∧ 自場ダメカン≥1。原則毎ターン使い切る。
     移動先 = 即KO(残HP≤移動量) > ダイブ併用KO(HP210=200+30 / HP80=撒き5+移動3)
              > 次ターンのダイブ圏に仕込み。
     移動元 = KOされそうな自分のポケモン優先（延命=実質回復）、次いで弾の多い個体。
  3. 危ない廃墟 (§6, E6): マシマシラが見えている序盤(自分の番6まで)に
     「たねを出す前」に優先設置（自傷ダメカン=弾の供給。順序が命）。
  4. ロケット団の監視塔 (§6, E7): ニャースexが手札にある間は張らない
     （監視塔は自分のニャースexの「おくのてキャッチ」も消すため使用後のみ）。
  5. ファントムダイブ配分 (§2): マシマシラ移動込みのKOラインを攻撃計画
     (main_option_proc の想定打点 200+移動量) とばらまき配分スコアに反映。

追加のカード対応（サンプル未知のカード）:
  ヒカリ(1231)=進化ライン欠け時の確定サーチ / ジャッジマン(1213)=劣勢時の手札干渉 /
  シェイミ(343)=序盤のベンチ保護 / 悪エネ(7) / 危ない廃墟(1260)。
  アカマツの山エネ選択は「必要色2タイプ」を選ぶ専用ロジック（サンプルは2色構成で
  選択が自明だったため流用不可）。
"""
import json
import os
import sys
from collections import defaultdict

from cg.api import AreaType, CardType, Log, LogType, Observation, SelectContext, OptionType, Card, Pokemon, State, all_card_data, to_observation_class

# Load deck.csv (rulebase_v2/deck.csv = 原案60枚)
#
# 【重要】Kaggle本番では __file__ が使えない。
# kaggle_environments は提出エージェントを import せず、ソースを文字列で読んで
#   exec(compile(raw, path, "exec"), {})
# する（agent.py: get_last_callable）。この名前空間に __file__ は入らないため、
# `_pl.Path(__file__)` は NameError → エージェント構築失敗 → Validation Episode failed。
# 公式サンプルが cwd → /kaggle_simulations/agent/ の順で探しているのはこのため。
# ローカル（importlib ロード）では __file__ があるのでそれも候補に含める。
import pathlib as _pl


def _locate_deck_csv() -> _pl.Path:
    cands = []
    _here = globals().get("__file__")
    if _here:
        cands.append(_pl.Path(_here).resolve().parent / "deck.csv")
    cands.append(_pl.Path("deck.csv"))                          # cwd（公式サンプルと同じ）
    cands.append(_pl.Path("/kaggle_simulations/agent/deck.csv"))  # 本番の展開先
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError("deck.csv が見つかりません: "
                            + ", ".join(str(c) for c in cands))


_deck_csv = _locate_deck_csv()
my_deck = [int(x) for x in _deck_csv.read_text().split() if x.strip()][:60]

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}

# ---- 原案デッキのカードID ----
Dreepy = 119               # ドラメシヤ ×4
Drakloak = 120             # ドロンチ ×4
Dragapult_ex = 121         # ドラパルトex ×3
Budew = 235                # スボミー ×1
Munkidori = 112            # マシマシラ ×2
Fezandipiti_ex = 140       # キチキギスex ×1
Meowth_ex = 1071           # ニャースex ×1
Shaymin = 343              # シェイミ ×1
Buddy_Buddy_Poffin = 1086  # なかよしポフィン ×4
Poke_Pad = 1152            # ポケパッド ×4
Ultra_Ball = 1121          # ハイパーボール ×4
Rare_Candy = 1079          # ふしぎなアメ ×3
Night_Stretcher = 1097     # 夜のタンカ ×2
Unfair_Stamp = 1080        # アンフェアスタンプ ×1
Lillie_Determination = 1227  # リーリエの決心 ×4
Dawn = 1231                # ヒカリ ×2
Boss_Orders = 1182         # ボスの指令 ×3
Crispin = 1198             # アカマツ ×3
Judge = 1213               # ジャッジマン ×1
Team_Rocket_Watchtower = 1256  # ロケット団の監視塔 ×1
Perilous_Ruins = 1260      # 危ない廃墟 ×2
Basic_Fire_Energy = 2      # 基本炎エネルギー ×3
Basic_Psychic_Energy = 5   # 基本超エネルギー ×3
Basic_Dark_Energy = 7      # 基本悪エネルギー ×3

DRAGAPULT_LINE = (Dreepy, Drakloak, Dragapult_ex)

UNNECESSARY = -10000000
_FIX_D = False

# 蒸留データ検証用の累積統計（1プロセス内で加算し続ける。scripts側でゲーム数と併せて集計）
battle_stats: defaultdict = defaultdict(int)

# デバッグ: 環境変数 PTCG_RULE_DEBUG=<path> で未知/重要コンテキストの選択をJSONL出力
_DEBUG_PATH = os.environ.get("PTCG_RULE_DEBUG")

# ---------------------------------------------------------------------------
# アブレーション用スイッチ（既定=全部有効=現行v2と完全一致）
#
#   PTCG_ABL_DISABLE="B,C"  … 指定要素だけ旧教師(rulebase/rule_agent_dragapult.py)
#                              相当の挙動へ戻す
#   PTCG_ABL_DISABLE="ALL"  … A〜F 全要素を旧教師相当へ（新カード対応のみ残る）
#   PTCG_ABL_ONLY="A"       … 指定要素だけ有効・残りは旧教師相当
#
# 要素の定義:
#   A: アカマツ(Crispin)選択の反転バグ修正（TO_HAND/ATTACH_TO/タイプ重複回避）
#   B: エネ色規律（超炎→ドラパルトライン限定・色ダブり回避／悪→マシマシラ専用）
#   C: アドレナブレインのKOライン制御（移動元/先スコア・発動判断・打点計上）
#   D: 危ない廃墟の設置順序（たね出しより高スコア）
#   E: ロケット団の監視塔×ニャースexの順序制御
#   F: エネ経済R2（夜のタンカ閾値・アカマツ2体目先行充電・先攻ドラメシヤ展開）
# ---------------------------------------------------------------------------
_ABL_ELEMS = ("A", "B", "C", "D", "E", "F")


def _abl_resolve() -> set:
    only = os.environ.get("PTCG_ABL_ONLY", "").strip()
    if only:
        keep = {t.strip().upper() for t in only.replace(";", ",").split(",") if t.strip()}
        if "ALL" in keep:
            return set(_ABL_ELEMS)
        return {e for e in _ABL_ELEMS if e in keep}
    dis = {t.strip().upper()
           for t in os.environ.get("PTCG_ABL_DISABLE", "").replace(";", ",").split(",")
           if t.strip()}
    if "ALL" in dis:
        return set()
    return {e for e in _ABL_ELEMS if e not in dis}


_FIX = {t.strip().upper()
        for t in os.environ.get("PTCG_FIX", "").replace(";", ",").split(",") if t.strip()}
FIX_P = "P" in _FIX   # prize belief maintenance
FIX_S = "S" in _FIX   # setup bench any basic
FIX_D = "D" in _FIX   # cheaper counter-KO preference
FIX_M = "M" in _FIX   # adrena movable = chosen source counters
FIX_E = "E" in _FIX   # 手札エネの UNNECESSARY 判定を自分のサイド枚数基準に
FIX_B = "B" in _FIX   # ボスの指令をアドレナブレインより先に打つ
_FIX_D = "D" in _FIX
if _FIX:
    sys.stderr.write("[fix] %s\n" % ",".join(sorted(_FIX)))

_ABL_ON = _abl_resolve()
ABL_A = "A" in _ABL_ON
ABL_B = "B" in _ABL_ON
ABL_C = "C" in _ABL_ON
ABL_D = "D" in _ABL_ON
ABL_E = "E" in _ABL_ON
ABL_F = "F" in _ABL_ON
if len(_ABL_ON) < len(_ABL_ELEMS):
    sys.stderr.write("[ablation] 有効要素: %s\n" % ("".join(sorted(_ABL_ON)) or "(none)"))


class AttackPlan:
    attack: int = 0
    counter: list[int] = []


can_switch = False
can_attack = False
can_main_attack = False
can_energy_attach = False
use_support = 0
bench_attacker = False
pre_turn_log: list[Log] = []
current_turn_log: list[Log] = []
adrena_used_turn = -1  # この番にアドレナブレインを使用済みか（state.turn を記録）

prize: list[int] = []
card_counts: defaultdict = defaultdict(int)
serial_set: set[int] = set()
plan_a = AttackPlan()
plan_b = AttackPlan()


def no_damage_dex(id: int) -> bool:
    """ドラパルトexの攻撃ダメージが通らない相手（特性等による無効化）かを返す。"""
    # Drednaw, Milotic ex, Sylveon, Crustle
    return id == 158 or id == 207 or id == 330 or id == 345


def no_damage_counter(pokemon: Pokemon) -> bool:
    """ファントムダイブのベンチダメカン6個を置けない対象かを返す。"""
    # Poltchageist, Empoleon ex, Skeledirge, Milotic ex, Misty's Magikarp, Antique Cover Fossil
    if pokemon.id == 28 or pokemon.id == 199 or pokemon.id == 203 or pokemon.id == 207 or pokemon.id == 362 or pokemon.id == 1136:
        return True
    for card in pokemon.energyCards:
        # Mist Energy, Rock Fighting Energy
        if card.id == 11 or card.id == 20:
            return True
    return False


def prize_count(pokemon: Pokemon, is_attack_damage: bool) -> int:
    """KO時に取れるサイド枚数（修飾カード込み）。"""
    data = card_table[pokemon.id]
    count = 3 if data.megaEx else 2 if data.ex else 1
    if is_attack_damage:
        for card in pokemon.energyCards:
            if card.id == 12:  # Legacy Energy
                count -= 1
        for card in pokemon.tools:
            if card.id == 1172 and "Lillie" in data.name:  # Lillie's Pearl
                count -= 1
    return max(0, count)


def pokemon_score(pokemon: Pokemon, is_attack_damage: bool) -> int:
    """相手ポケモンを狙う価値のヒューリスティック評価。"""
    data = card_table[pokemon.id]
    score = prize_count(pokemon, is_attack_damage) * 1000
    score += len(pokemon.energies) * 150
    score += len(pokemon.tools) * 100
    if data.stage2:
        score += 250
    elif data.stage1:
        score += 130

    id = pokemon.id
    # Noctowl, Fan Rotom, Archaludon ex, Meowth ex
    if id == 173 or id == 174 or id == 190 or id == 1071:
        score -= 200
    if id == 112 and len(pokemon.energies) >= 1:  # 相手のマシマシラ(武装済み)は優先破壊
        score += 300
    score += pokemon.hp
    return score


def dmg_counters(pokemon: Pokemon) -> int:
    """のっているダメカン個数（= (maxHp - hp) / 10）。"""
    return max(0, (pokemon.maxHp - pokemon.hp) // 10)


def has_dark_energy(pokemon: Pokemon) -> bool:
    """悪エネルギーが1枚以上ついているか（アドレナブレインの発動条件）。"""
    for card in pokemon.energyCards:
        if card.id == Basic_Dark_Energy:
            return True
    return False


def add_card_count(card, my_index: int):
    if card == None:
        return
    if isinstance(card, Pokemon) or card.playerIndex == my_index:
        if card.serial not in serial_set:
            card_counts[card.id] -= 1
            serial_set.add(card.serial)
    if isinstance(card, Pokemon):
        for c in card.energyCards:
            add_card_count(c, my_index)
        for c in card.tools:
            add_card_count(c, my_index)
        for c in card.preEvolution:
            add_card_count(c, my_index)


def set_card_counts(obs: Observation, my_index: int):
    card_counts.clear()
    serial_set.clear()
    for id in my_deck:
        card_counts[id] += 1

    state = obs.current
    my_state = state.players[my_index]
    for card in my_state.hand:
        add_card_count(card, my_index)
    for card in my_state.discard:
        add_card_count(card, my_index)
    for card in my_state.bench:
        add_card_count(card, my_index)
    for card in my_state.active:
        add_card_count(card, my_index)
    for card in state.stadium:
        add_card_count(card, my_index)
    if state.looking != None:
        for card in state.looking:
            add_card_count(card, my_index)
    add_card_count(obs.select.effect, my_index)


def get_card(obs: Observation, area: AreaType, index: int, player_index: int):
    """指定ゾーンからカード/ポケモンを安全に取り出すヘルパー。"""
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK:
            return obs.select.deck[index]
        case AreaType.HAND:
            return ps.hand[index]
        case AreaType.DISCARD:
            return ps.discard[index]
        case AreaType.ACTIVE:
            return ps.active[index]
        case AreaType.BENCH:
            return ps.bench[index]
        case AreaType.PRIZE:
            return ps.prize[index]
        case AreaType.STADIUM:
            return obs.current.stadium[index]
        case AreaType.LOOKING:
            return obs.current.looking[index]
        case _:
            return None


def main_option_proc(obs: Observation, damage: int, adrena_bonus: int = 0):
    """攻撃・ボス対象・ばらまき配分の計画を立てる。

    adrena_bonus: この番まだ使えるアドレナブレインの移動量(×10ダメージ相当)。
    プレイブック§2のKOライン（HP210=ダイブ200+移動30）を攻撃対象の判断に含める。
    移動はワザの前に発動できるため「移動→ダイブ」の同一ターンKOが成立する。
    """
    state = obs.current
    select = obs.select
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]

    global can_switch
    global can_attack
    global can_main_attack
    global can_energy_attach

    can_switch = False
    can_attack = False
    can_main_attack = False
    can_energy_attach = False
    for o in select.option:
        if o.type == OptionType.RETREAT:
            can_switch = True
        elif o.type == OptionType.ATTACK:
            can_attack = True
            if o.attackId == 154:  # Phantom Dive
                can_main_attack = True

    plan_a.attack = -1
    plan_b.attack = -1
    if not can_main_attack and not (bench_attacker and can_switch):
        return

    cards = [op_state.active[0]]
    for pokemon in op_state.bench:
        cards.append(pokemon)
    counter_indices = []
    ci = []
    ci.append(0)
    remain_damage = 60
    while ci:
        index = ci[-1]
        hp = cards[index].hp
        if remain_damage >= hp:
            counter_indices.append(ci.copy())
            if index < len(cards) - 1:
                remain_damage -= hp
                ci.append(index + 1)
                continue
        if index == len(cards) - 1:
            ci.pop()
            if ci:
                remain_damage += cards[ci[-1]].hp
        if ci:
            ci[-1] += 1
    counter_indices.append([])

    remain_prize = len(my_state.prize)
    plan_score = 0
    for i, pokemon in enumerate(cards):
        base_prize_count = 0
        base_score = pokemon_score(pokemon, True)
        # アドレナブレイン込みの実効打点（HP210ライン: 200+30）
        active_damage = 0 if no_damage_dex(pokemon.id) else damage + adrena_bonus
        if pokemon.hp <= active_damage:
            base_prize_count += prize_count(pokemon, True)
        else:
            base_score *= (0 if active_damage <= 0 else min(1.0, active_damage / pokemon.hp))
        ci = []
        max_score = base_score
        if remain_prize <= base_prize_count:
            max_score = 50000
        else:
            for indices in counter_indices:
                if i in indices:
                    continue
                prize = base_prize_count
                score = base_score
                for index in indices:
                    prize += prize_count(cards[index], False)
                    score += pokemon_score(cards[index], False)
                    if _FIX_D:
                        score -= 2 * cards[index].hp
                if remain_prize <= prize:
                    score = 50000
                else:
                    if prize >= 2:
                        if remain_prize <= 4:
                            score -= 1200
                    elif prize == 1:
                        score -= 300
                    else:
                        score += 1200
                if max_score < score:
                    max_score = score
                    ci = indices
        if plan_score < max_score:
            plan_score = max_score
            plan_a.attack = i
            plan_a.counter = ci
        if i == 0:
            plan_b.attack = plan_a.attack
            plan_b.counter = plan_a.counter


def _debug_dump(obs: Observation, scores: list, output: list[int]) -> None:
    """PTCG_RULE_DEBUG 指定時、重要コンテキストの選択内容をJSONLで記録する。"""
    try:
        select = obs.select
        effect_id = 0 if select.effect is None else select.effect.id
        interesting = effect_id in (Munkidori, Crispin, Dawn, Perilous_Ruins)
        ctx = int(select.context)
        if ctx in (int(SelectContext.DAMAGE_COUNTER), int(SelectContext.DAMAGE_COUNTER_ANY),
                   int(SelectContext.REMOVE_DAMAGE_COUNTER), int(SelectContext.EFFECT_TARGET),
                   int(SelectContext.REMOVE_DAMAGE_COUNTER_COUNT), int(SelectContext.DAMAGE)):
            interesting = True
        if not interesting:
            return
        opts = []
        for o in select.option:
            d = {"t": int(o.type)}
            for k in ("area", "index", "playerIndex", "number", "attackId"):
                v = getattr(o, k, None)
                if v is not None:
                    d[k] = int(v)
            if o.type == OptionType.CARD:
                c = get_card(obs, o.area, o.index, o.playerIndex)
                if c is not None:
                    d["cardId"] = int(c.id)
                    if isinstance(c, Pokemon):
                        d["hp"] = int(c.hp)
                        d["maxHp"] = int(c.maxHp)
            opts.append(d)
        rec = {"turn": int(obs.current.turn), "ctx": ctx, "effect": effect_id,
               "min": int(select.minCount), "max": int(select.maxCount),
               "remain": int(select.remainDamageCounter),
               "opts": opts, "scores": [int(s) for s in scores], "chosen": list(output)}
        with open(_DEBUG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def agent(obs_dict: dict) -> list[int]:
    """メインのエージェント関数。

    戻り値は obs.select.option のインデックス列
    （minCount〜maxCount 個・重複なし・各要素 0 <= i < len(option)）。
    """
    obs = to_observation_class(obs_dict)
    if obs.select == None:
        return my_deck

    global pre_turn_log
    global current_turn_log
    global adrena_used_turn

    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]

    if state.turn == 0:
        prize.clear()
        pre_turn_log.clear()
        current_turn_log.clear()
        adrena_used_turn = -1
    else:
        for log in obs.logs:
            current_turn_log.append(log)
            if (FIX_P and log.type == LogType.MOVE_CARD
                    and log.playerIndex == my_index
                    and log.fromArea == AreaType.PRIZE
                    and log.cardId is not None and log.cardId in prize):
                prize.remove(log.cardId)
            if log.type == LogType.TURN_END:
                pre_turn_log = current_turn_log
                current_turn_log = []

    pre_ko = False
    no_item = False
    for log in pre_turn_log:
        if log.type == LogType.ATTACK:
            if log.attackId == 323:  # むずむずかふん（グッズロック）
                no_item = True
        elif log.type == LogType.MOVE_CARD:
            if (log.playerIndex == my_index
                and (log.fromArea == AreaType.BENCH or log.fromArea == AreaType.ACTIVE)
                and log.toArea == AreaType.DISCARD):
                pre_ko = True

    if select.deck != None:
        set_card_counts(obs, my_index)
        for card in select.deck:
            card_counts[card.id] -= 1
        prize.clear()
        for id in card_counts:
            for _ in range(card_counts[id]):
                prize.append(id)

    set_card_counts(obs, my_index)
    for id in prize:
        card_counts[id] -= 1
    deck_counts = card_counts

    prize_diff = len(my_state.prize) - len(op_state.prize)

    global bench_attacker

    field_counts = defaultdict(int)
    hand_counts = defaultdict(int)
    discard_counts = defaultdict(int)

    active_id = 0
    bench_attacker = False
    can_evolve_dreepy = False
    evolve_dreepy_count = 0
    can_evolve_drakloak = False
    damage = 200
    for card in my_state.active:
        if card == None:
            continue
        active_id = card.id
        field_counts[card.id] += 1
        if not card.appearThisTurn:
            if card.id == Dreepy:
                can_evolve_dreepy = True
                evolve_dreepy_count += 1
            elif card.id == Drakloak:
                can_evolve_drakloak = True
    for card in my_state.bench:
        field_counts[card.id] += 1
        if not card.appearThisTurn:
            if card.id == Dreepy:
                can_evolve_dreepy = True
                evolve_dreepy_count += 1
            elif card.id == Drakloak:
                can_evolve_drakloak = True
        if card.id == Dragapult_ex and len(card.energies) >= 2:
            bench_attacker = True
    main_pokemon_count = field_counts[Dreepy] + field_counts[Drakloak] + field_counts[Dragapult_ex]
    no_more_dex = (field_counts[Dragapult_ex] * 2 >= len(op_state.prize))

    stadium_id = 0
    for card in state.stadium:
        stadium_id = card.id

    support_count = 0

    for card in my_state.discard:
        discard_counts[card.id] += 1

    # ---- マシマシラ/エネ運用のための追加状態 ----
    own_mons = [(p, True) for p in my_state.active if p != None]
    own_mons += [(p, False) for p in my_state.bench]
    opp_mons = [(p, True) for p in op_state.active if p != None]
    opp_mons += [(p, False) for p in op_state.bench]

    hand_ids = [c.id for c in my_state.hand]
    hand_n = len(hand_ids)
    hand_fp = sum(1 for i in hand_ids if i in (Basic_Fire_Energy, Basic_Psychic_Energy))
    hand_dark = sum(1 for i in hand_ids if i == Basic_Dark_Energy)
    hand_crispin = sum(1 for i in hand_ids if i == Crispin)
    hand_munkidori = sum(1 for i in hand_ids if i == Munkidori)
    hand_meowth = sum(1 for i in hand_ids if i == Meowth_ex)
    hand_drakloak = sum(1 for i in hand_ids if i == Drakloak)
    hand_dragapult = sum(1 for i in hand_ids if i == Dragapult_ex)

    my_turn_no = (state.turn + 1) // 2  # 自分から見た「何巡目か」

    # マシマシラ武装状態と弾（自分の場のダメカン）
    munkidori_armed = any(p.id == Munkidori and has_dark_energy(p) for p, _ in own_mons)
    munkidori_on_field = field_counts[Munkidori] >= 1
    munkidori_reachable = (munkidori_on_field or hand_munkidori >= 1
                           or deck_counts[Munkidori] >= 1)
    own_counters_total = sum(dmg_counters(p) for p, _ in own_mons)
    max_src_counters = max([dmg_counters(p) for p, _ in own_mons], default=0)
    adrena_movable = min(3, max_src_counters) if munkidori_armed else 0
    adrena_ready_now = (adrena_movable >= 1 and adrena_used_turn != state.turn)
    # ばらまき配分の「次ターン移動込みライン」判定用
    adrena_next_reach = 30 if (ABL_C and munkidori_armed) else 0

    # 悪エネ手貼りゲート（注入知識1）:
    #   ドラパルト1体目が攻撃可能(エネ2枚) or 「ライン上にエネ1枚 かつ 来番で2枚目を
    #   貼れる見込み(手札に超/炎 or アカマツ)」が立ってから。
    #   例外: 手札に超/炎が無い番は手貼り権が余るため悪貼りを許可（テンポロス回避）。
    dragapult_ready = any(p.id == Dragapult_ex and len(p.energies) >= 2 for p, _ in own_mons)
    line_progress = any(p.id in (Drakloak, Dragapult_ex) and len(p.energies) >= 1 for p, _ in own_mons)
    dark_gate_open = (dragapult_ready
                      or (line_progress and (hand_fp >= 1 or hand_crispin >= 1))
                      or hand_fp == 0)

    def attach_score_legacy(attach_id: int, pokemon: Pokemon, active: bool) -> int:
        """旧教師(rule_agent_dragapult.py)の装着先スコアをそのまま復元（アブレーションB用）。

        色の区別を持たず、ドラパルトライン以外にも超/炎/悪を貼る。
        （旧版の Latias_ex 分岐は原案60枚に同カードが無いため到達不能＝省略）
        """
        energy_count = len(pokemon.energies)
        if card_table[attach_id].cardType == CardType.TOOL:
            score = 60000
            if active:
                score += 1000
            return score

        if pokemon.id == Budew:
            return -1
        elif pokemon.id == Meowth_ex or pokemon.id == Fezandipiti_ex:
            if active and not can_switch and not my_state.asleep and not my_state.paralyzed:
                if bench_attacker or field_counts[Budew] >= 1:
                    return 22000
                else:
                    return 18000
            else:
                return -1
        if active and can_main_attack:
            return -1
        score = 20000
        if energy_count >= 2:
            if active and not can_switch and not my_state.asleep and not my_state.paralyzed:
                score += 200
            else:
                return -1
        elif energy_count == 1:
            if attach_id == pokemon.energyCards[0].id:
                return -1
            if pokemon.id == Dragapult_ex:
                score += 250
            elif pokemon.id == Dreepy:
                score -= 150
            else:
                score -= 200
            if active:
                score += 200
        else:  # energy_count == 0
            if active:
                if bench_attacker:
                    score += 400
            else:
                if pokemon.id == Dragapult_ex:
                    score += 150
                elif pokemon.id == Dreepy:
                    score += 100
                else:
                    score += 50
                if bench_attacker:
                    score -= 200
        if no_more_dex and (pokemon.id == Dreepy or pokemon.id == Drakloak):
            score -= 500
        return score

    def attach_score(attach_id: int, pokemon: Pokemon, active: bool, via_crispin: bool = False) -> int:
        """エネルギー/どうぐの装着先スコア（注入知識1: §4のエネ優先順位）。

        - 超/炎 → ドラパルトライン限定（色ダブり回避・バトル要員優先）
        - 悪 → マシマシラ専用。手貼りは dark_gate_open 後のみ。アカマツ経由は常時可
        - 非ラインへの超/炎は「バトル場で縛られた時の脱出」の最終手段のみ
        """
        if not ABL_B:
            return attach_score_legacy(attach_id, pokemon, active)
        energy_count = len(pokemon.energies)
        if card_table[attach_id].cardType == CardType.TOOL:
            score = 60000
            if active:
                score += 1000
            return score

        # --- 悪エネ: マシマシラ専用（採点C1: 他への悪貼り0回） ---
        if attach_id == Basic_Dark_Energy:
            if pokemon.id != Munkidori:
                return -1
            if has_dark_energy(pokemon):
                # 2枚目の悪は原則不要（2体目のマシマシラ用に温存）。
                # アカマツで付け先が強制される場合のみ受け皿として許容
                return 500 if via_crispin else -1
            if via_crispin:
                return 30000  # アカマツ加速は手貼り権と競合しない
            if dark_gate_open:
                return 19000  # ライン手貼り(20000台)より一段低い= 超/炎優先
            return -1

        # --- 超/炎: ドラパルトライン優先（採点D2: ライン外0回） ---
        if pokemon.id in DRAGAPULT_LINE:
            same = 0
            for c in pokemon.energyCards:
                if c.id == attach_id:
                    same += 1
            score = 20000
            if energy_count >= 2:
                # ダイブコストは超+炎の2枚で充足。3枚目は「縛られ逃げ」保険のみ
                if active and not can_switch and not my_state.asleep and not my_state.paralyzed:
                    score += 200
                else:
                    return -1
            elif energy_count == 1:
                if same >= 1:
                    return -1  # 色ダブり（超超/炎炎）ではダイブが撃てない
                if pokemon.id == Dragapult_ex:
                    score += 250
                elif pokemon.id == Dreepy:
                    score -= 150
                else:
                    score -= 100
                if active:
                    score += 200
            else:  # energy_count == 0
                if active:
                    if bench_attacker:
                        score += 400
                else:
                    if pokemon.id == Dragapult_ex:
                        score += 150
                    elif pokemon.id == Dreepy:
                        score += 100
                    else:
                        score += 50
                    if bench_attacker:
                        score -= 200
            if no_more_dex and (pokemon.id == Dreepy or pokemon.id == Drakloak):
                score -= 500
            return score

        # --- 非ライン: バトル場で身動きが取れない時の脱出用最終手段 ---
        #     注意: 吊り出し(どすこいキャッチャー等)に毎回貼るとエネ6枚構成が枯れるため
        #     ライン貼り(20000台)より低い優先度に抑える（R3→R4の実測後退より）
        if pokemon.id in (Meowth_ex, Fezandipiti_ex):
            if active and not can_switch and not my_state.asleep and not my_state.paralyzed:
                return 16000
            return -1
        return -1  # スボミー/シェイミ/マシマシラに超/炎は貼らない

    def adrena_source_score(pokemon: Pokemon, active: bool) -> int:
        """アドレナブレインの移動元スコア（注入知識2: KOされそうな自分を優先=延命）。"""
        c = dmg_counters(pokemon)
        if c <= 0:
            return -1
        score = 1000 * min(3, c)  # 弾の多い個体から取る
        if pokemon.hp <= 30:
            score += 9000  # KO寸前: 圏外へ逃がす価値が最大
        elif pokemon.hp <= 60:
            score += 6000  # ばらまき+移動の返しで落ちる圏
        if pokemon.id == Dragapult_ex:
            score += 4000  # 主力の延命は実質回復
        if active:
            score += 1500  # バトル場は被弾が続く
        return score

    def adrena_target_score(pokemon: Pokemon, active_slot: bool, movable: int) -> int:
        """アドレナブレインの移動先スコア（注入知識2: §2 KOライン表）。

        即KO(残HP≤移動量) > ダイブ併用KO(HP210=200+30 / HP80=撒き5+移動3)
        > 次ターンのダイブ圏への仕込み。
        """
        hp = pokemon.hp
        if hp <= movable * 10:
            # のせ替えだけでKO成立（攻撃権を使わないサイド前進）
            return 200000 + prize_count(pokemon, False) * 10000 + hp
        score = pokemon_score(pokemon, False) // 10
        if can_main_attack:
            if active_slot and 200 < hp <= 200 + movable * 10 and not no_damage_dex(pokemon.id):
                score += 60000  # HP210ライン: 移動→ダイブ200で同一ターンKO
            elif (not active_slot) and 60 < hp <= 60 + movable * 10 and not no_damage_counter(pokemon):
                score += 40000  # HP80ライン: 移動→ばらまき6個圏に入れる
        # ボスの指令で呼ぶ予定の対象に合わせて仕込む
        if use_support == Boss_Orders and plan_a.attack > 0 and not active_slot:
            score += 3000
        if hp > 200 + movable * 10 and hp - movable * 10 <= 260:
            score += 6000  # 次ターンのダイブ(200+ばらまき60)圏へ仕込み
        return score

    def adrena_ability_score() -> int:
        """アドレナブレイン発動判断（注入知識2: 武装済み∧自場ダメカン≥1で原則毎ターン）。"""
        if adrena_movable <= 0:
            return -1  # 弾がない
        # 即KOできる相手がいる
        for p, _ in opp_mons:
            if p.hp <= adrena_movable * 10:
                return 45000
        if can_main_attack:
            for p, act in opp_mons:
                if act and 200 < p.hp <= 200 + adrena_movable * 10 and not no_damage_dex(p.id):
                    return 44500  # HP210ライン
                if (not act) and 60 < p.hp <= 60 + adrena_movable * 10 and not no_damage_counter(p):
                    return 44000  # HP80ライン
        for p, _ in own_mons:
            if dmg_counters(p) >= 1 and (p.hp <= 60 or p.id == Dragapult_ex):
                return 41000  # 延命/回復
        return 39000  # 弾がある限り原則使い切る（採点C2/C4）

    def hand_score(id: int, ignore_count: bool):
        score = 0
        if id == Dreepy:
            if main_pokemon_count >= 3:
                score = 1000
            else:
                score = 18000
        elif id == Drakloak:
            if can_evolve_dreepy:
                score = 20000
            else:
                score = 3000
        elif id == Dragapult_ex:
            if no_more_dex:
                score = UNNECESSARY
            elif can_evolve_dreepy and hand_counts[Rare_Candy] >= 1 and not no_item:
                score = 40000
            elif can_evolve_drakloak:
                if field_counts[id] == 0:
                    score = 30000
                elif field_counts[id] == 1:
                    score = 10000
                else:
                    score = 50
            else:
                if field_counts[id] >= 2:
                    score = 50
                else:
                    score = 2000
        elif id == Fezandipiti_ex:
            if pre_ko:
                score = 50000
            elif prize_diff <= -2:
                score = 5
            elif len(op_state.prize) == 1:
                score = UNNECESSARY
        elif id == Munkidori:
            # マシマシラ: エンジンの心臓。1体目は最優先クラスで確保・展開
            if field_counts[Munkidori] == 0:
                score = 26000
            elif field_counts[Munkidori] == 1 and len(my_state.bench) <= 3:
                score = 1500  # 2体目は狙撃・サイコトリップ保険
            else:
                score = 5
        elif id == Shaymin:
            # シェイミ: 設営期の非ルールベンチ保護。ベンチ枠=将来の弾なので控えめ
            if field_counts[Shaymin] == 0 and state.turn <= 8 and len(my_state.bench) <= 3:
                score = 6000
            else:
                score = 5
        elif id == Budew:
            if field_counts[id] + field_counts[Drakloak] + field_counts[Dragapult_ex] >= 1:
                score = UNNECESSARY
            elif state.turn >= 2:
                score = 30000
        elif id == Meowth_ex:
            if support_count > hand_counts[Boss_Orders] or stadium_id == Team_Rocket_Watchtower:
                score = 5
            elif state.supporterPlayed:
                score = 40
            else:
                score = 35000
        elif id == Rare_Candy:
            if no_more_dex:
                score = UNNECESSARY
            elif can_evolve_dreepy and hand_counts[Dragapult_ex] >= 1:
                score = 40000
        elif id == Unfair_Stamp:
            if pre_ko:
                score = 80000
            elif len(op_state.prize) == 1:
                score = UNNECESSARY
            else:
                score = 80
        elif id == Buddy_Buddy_Poffin:
            count = deck_counts[Dreepy]
            if count == 0:
                score = UNNECESSARY
            else:
                if state.turn <= 2 and field_counts[Budew] == 0 and deck_counts[Budew] >= 1:
                    count += 1
                if count >= 2:
                    score = 35000
        elif id == Night_Stretcher:
            for i in discard_counts:
                if discard_counts[i] >= 1:
                    card_type = card_table[i].cardType
                    if card_type == CardType.POKEMON or card_type == CardType.BASIC_ENERGY:
                        score = max(score, hand_score(i, ignore_count))
        elif id == Ultra_Ball:
            if main_pokemon_count <= 2 or field_counts[Dreepy] >= 1:
                score = 70
            else:
                score = 5
        elif id == Poke_Pad:
            # ポケパッドは非ルール限定: ドロンチ/ドラメシヤ/マシマシラが対象
            score = max(hand_score(Dreepy, ignore_count),
                        hand_score(Drakloak, ignore_count),
                        hand_score(Munkidori, ignore_count))
        elif id == Boss_Orders:
            if plan_a.attack > 0:
                score = 60000
        elif id == Crispin:
            if not ignore_count or support_count == 0:
                types_left = ((1 if deck_counts[Basic_Fire_Energy] >= 1 else 0)
                              + (1 if deck_counts[Basic_Psychic_Energy] >= 1 else 0)
                              + (1 if deck_counts[Basic_Dark_Energy] >= 1 else 0))
                if types_left <= 1:
                    score = 10
                elif not can_main_attack and not bench_attacker and field_counts[Dragapult_ex] >= 1:
                    score = 55000
                elif (ABL_F and not bench_attacker
                      and field_counts[Dragapult_ex] + field_counts[Drakloak] >= 2):
                    # 「常に2体目のドラパルト+エネを1ターン先行で準備」(L3対策)
                    score = 47000
                elif (ABL_C and munkidori_on_field and not munkidori_armed
                      and own_counters_total >= 1):
                    score = 30000  # 悪加速でアドレナブレイン起動を急ぐ
                else:
                    score = 25000
        elif id == Dawn:
            # ヒカリ: 進化ラインの確定サーチ。「手札は良いが進化線が欠けている」番に
            if not ignore_count or support_count == 0:
                need_dex = (deck_counts[Dragapult_ex] >= 1 and hand_dragapult == 0
                            and field_counts[Dragapult_ex] < 2 and not no_more_dex)
                need_drakloak = (deck_counts[Drakloak] >= 1 and hand_drakloak == 0
                                 and field_counts[Drakloak] == 0 and field_counts[Dragapult_ex] == 0)
                if need_dex or need_drakloak:
                    score = 46000
                else:
                    score = 300
        elif id == Judge:
            # ジャッジマン: 劣勢時の手札干渉（自分は4枚に再抽選）
            if not ignore_count or support_count == 0:
                if prize_diff >= 2:
                    score = 20000
                else:
                    score = 3000
        elif id == Lillie_Determination:
            if not ignore_count or support_count == 0:
                score = 45000
        elif id == Team_Rocket_Watchtower:
            if ABL_E:
                score = 10  # 原則温存（相手スタジアム剥がし・無色システム妨害用）
            elif stadium_id != 0 and stadium_id != Team_Rocket_Watchtower:
                score = 4000  # 旧教師の監視塔評価
        elif id == Perilous_Ruins:
            # 危ない廃墟: マシマシラの弾製造エンジン（注入知識3）
            if not ABL_D:
                score = 0  # 旧教師は未知カード＝スコア0
            elif stadium_id == Perilous_Ruins:
                score = 5
            elif munkidori_reachable:
                score = 15000
            else:
                score = 10
        elif id == Basic_Fire_Energy or id == Basic_Psychic_Energy:
            _cl = my_state.prize if FIX_E else op_state.prize
            if can_main_attack and (len(_cl) <= 2
                or (bench_attacker and len(_cl) <= 4)):
                score = UNNECESSARY
            else:
                max_score = -10000
                for pokemon in my_state.active:
                    if pokemon == None:
                        continue
                    max_score = max(max_score, attach_score(id, pokemon, True))
                for pokemon in my_state.bench:
                    max_score = max(max_score, attach_score(id, pokemon, False))
                score = max_score - 5000
                if can_main_attack or bench_attacker:
                    score /= 10
        elif id == Basic_Dark_Energy and ABL_B:
            # 悪エネ: マシマシラ専用の弾道。エンジン未完なら最後の1枚は温存
            # （B無効時は旧教師どおり未知カード＝スコア0のまま扱う）
            max_score = -10000
            for pokemon in my_state.active:
                if pokemon == None:
                    continue
                max_score = max(max_score, attach_score(id, pokemon, True))
            for pokemon in my_state.bench:
                max_score = max(max_score, attach_score(id, pokemon, False))
            score = max_score - 5000
            if not munkidori_reachable:
                score = UNNECESSARY
            elif not munkidori_armed and deck_counts[Basic_Dark_Energy] + hand_dark <= 1:
                score = max(score, 12000)  # 最後の悪をコストで切らない

        if not ignore_count and hand_counts[id] > 0:
            if id == Drakloak and hand_counts[id] < evolve_dreepy_count:
                score -= 10
            elif id == Dreepy:
                score -= 100
            else:
                score -= 100000
        return score

    def energy_need_score(eid: int) -> int:
        """アカマツ等で山からエネを選ぶ際の必要度（注入知識1: 場付け側=次の攻撃に必要な色）。"""
        if card_table[eid].cardType != CardType.BASIC_ENERGY:
            return hand_score(eid, True)
        best = 0
        for mon, act in own_mons:
            if eid in (Basic_Fire_Energy, Basic_Psychic_Energy) and mon.id in DRAGAPULT_LINE:
                total = len(mon.energies)
                if total >= 2:
                    continue
                same = 0
                for c in mon.energyCards:
                    if c.id == eid:
                        same += 1
                s = 30000 if mon.id == Dragapult_ex else 20000 if mon.id == Drakloak else 12000
                if same >= 1:
                    s -= 15000  # 色ダブりは価値薄
                elif total == 1:
                    s += 5000   # 足りない色の2枚目で即完成
                best = max(best, s)
            elif eid == Basic_Dark_Energy and mon.id == Munkidori:
                s = 1000 if has_dark_energy(mon) else 26000
                best = max(best, s)
        if best == 0:
            if eid in (Basic_Fire_Energy, Basic_Psychic_Energy):
                best = 8000  # 将来の手貼り用に確保
            else:
                best = 4000 if munkidori_reachable else 500
        return best

    global use_support
    if context == SelectContext.MAIN:
        # この番まだ使えるアドレナブレイン移動量を攻撃計画へ反映（注入知識5）
        adrena_bonus = adrena_movable * 10 if (ABL_C and adrena_ready_now) else 0
        main_option_proc(obs, damage, adrena_bonus)

        use_support = 0
        if not state.supporterPlayed:
            support_score = 0
            for o in select.option:
                if o.type == OptionType.PLAY:
                    card = get_card(obs, AreaType.HAND, o.index, state.yourIndex)
                    if card_table[card.id].cardType == CardType.SUPPORTER:
                        score = hand_score(card.id, True)
                        if support_score < score:
                            support_score = score
                            use_support = card.id

    hand_scores = []
    negative_hand_count = 0
    for card in my_state.hand:
        score = hand_score(card.id, False)
        hand_scores.append(score)
        if score < 0:
            negative_hand_count += 1
        hand_counts[card.id] += 1
        if card_table[card.id].cardType == CardType.SUPPORTER and card.id != Boss_Orders:
            support_count += 1

    no_draw = (my_state.deckCount <= 8)
    do_switch = (not can_main_attack and (bench_attacker or (active_id != Budew and field_counts[Budew] >= 1 and state.turn >= 2)))
    effect_card_id = 0 if select.effect == None else select.effect.id
    context_card_id = 0 if select.contextCard == None else select.contextCard.id

    # ---- スタジアムの設置スコア（注入知識3・4） ----
    # 危ない廃墟: マシマシラが見えている序盤(6巡目まで)は「たねを出す前」に最優先設置
    #             （ベンチ出しスコア 50000-52000 より高くし、張ってから出す順序を保証: 採点E6）
    if not ABL_D:
        ruins_play_score = 0  # 旧教師は未知カード＝スコア0（＝最後に余ったら張るだけ）
    elif stadium_id == Perilous_Ruins:
        ruins_play_score = -1
    elif (munkidori_on_field or hand_munkidori >= 1) and my_turn_no <= 6:
        ruins_play_score = 54000
    elif munkidori_on_field:
        ruins_play_score = 47000  # 中終盤も弾製造+相手スタジアム剥がしを兼ねる
    elif stadium_id != 0:
        ruins_play_score = 41000  # 相手スタジアム剥がし
    else:
        ruins_play_score = -1

    # 監視塔: ニャースexが手札にある間は張らない（おくのてキャッチが消える: 採点E7）。
    #         自前の廃墟エンジンも剥がさない。用途は相手スタジアムの上書きのみ。
    if not ABL_E:
        # 旧教師: 相手スタジアムがある/初手なら最優先で張る（ニャースex反シナジー無視）
        watchtower_play_score = 80000 if (stadium_id > 0 or state.turn == 1) else -1
    elif hand_meowth >= 1:
        watchtower_play_score = -1
    elif stadium_id == Perilous_Ruins and munkidori_reachable:
        watchtower_play_score = -1
    elif stadium_id != 0:
        watchtower_play_score = 42000
    else:
        watchtower_play_score = -1

    scores = []
    for o in select.option:
        score = 0
        if o.type == OptionType.NUMBER:
            # アドレナブレインの移動個数などは最大を選ぶ（のせ替え=回復+打点で常に得）
            score = o.number
        elif o.type == OptionType.YES:
            if context == SelectContext.IS_FIRST:
                score = -1  # 後攻を選ぶのが定石（プレイブック§1）
            else:
                score = 1
        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card != None:
                energy_count = 0
                hp = 0
                if isinstance(card, Pokemon):
                    energy_count = len(card.energies)
                    hp = card.hp
                # ---- アドレナブレインの移動元/移動先選択（注入知識2） ----
                if ABL_C and effect_card_id == Munkidori and context in (
                        SelectContext.DAMAGE_COUNTER, SelectContext.DAMAGE_COUNTER_ANY,
                        SelectContext.REMOVE_DAMAGE_COUNTER, SelectContext.EFFECT_TARGET,
                        SelectContext.DAMAGE):
                    if o.playerIndex == my_index:
                        score = adrena_source_score(card, o.area == AreaType.ACTIVE)
                    else:
                        moved = select.remainDamageCounter if select.remainDamageCounter >= 1 else adrena_movable
                        score = adrena_target_score(card, o.area == AreaType.ACTIVE, max(1, moved))
                elif (context == SelectContext.SWITCH
                    or context == SelectContext.TO_ACTIVE
                    or context == SelectContext.SETUP_ACTIVE_POKEMON):
                    if o.playerIndex == my_index:
                        if card.id == Dreepy:
                            score += 10000
                        elif card.id == Drakloak:
                            if energy_count >= 1:
                                score += 20000
                            else:
                                score -= 10000
                        elif card.id == Dragapult_ex:
                            score += 50000
                        elif card.id == Budew:
                            if context != SelectContext.SWITCH:
                                score += 100000
                            elif not bench_attacker:
                                score += 30000
                        elif card.id == Fezandipiti_ex:
                            score -= 1000
                        elif card.id == Meowth_ex:
                            score -= 2000
                        elif card.id == Munkidori:
                            score -= 1500  # エンジンはベンチで温存
                        elif card.id == Shaymin:
                            score -= 4000  # はなのカーテンはベンチ限定
                    else:
                        if plan_a.attack == o.index + 1:
                            score += 100000
                    score += energy_count * 1000
                    score += hp
                elif context == SelectContext.SETUP_BENCH_POKEMON:
                    # 先攻/後攻ともドラメシヤは初期展開する（T1に2体以上=採点A2・L1対策）
                    # F無効時は旧教師どおり「先攻なら初期ベンチに出さない」
                    if FIX_S:
                        if card.id == Dreepy:
                            score = 5000
                        elif card.id == Munkidori:
                            score = 4000
                        elif card.id == Shaymin:
                            score = 3000
                        elif card.id == Budew:
                            score = 2000
                        elif card.id == Fezandipiti_ex:
                            score = 1000
                        else:
                            score = -1   # ニャースexは手出し時の特性を温存
                    elif (not ABL_F and my_index == state.firstPlayer) or card.id != Dreepy:
                        score = -1
                elif context == SelectContext.TO_BENCH or context == SelectContext.TO_HAND:
                    if ABL_A and effect_card_id == Crispin:
                        # アカマツの選択フロー（実測）: 先に「手札に加える1枚」を選び、
                        # 次に残った別タイプから「場に付ける1枚」を選ぶ。
                        # → 手札側スコア = 「残せる他タイプの場付け必要度の最大値」
                        #   （必要色を場付けに温存する反転スコア。採点D3）
                        best_other = 0
                        for o2 in select.option:
                            if o2.type != OptionType.CARD:
                                continue
                            c2 = get_card(obs, o2.area, o2.index, o2.playerIndex)
                            if c2 == None or c2.id == card.id:
                                continue
                            best_other = max(best_other, energy_need_score(c2.id))
                        score = best_other + energy_need_score(card.id) // 100
                    else:
                        score = hand_score(card.id, False)
                        hand_counts[card.id] += 1
                        if effect_card_id == Crispin:
                            # 旧教師の反転スコア（A無効時のみ到達＝バグ再現）
                            score = 100000 - hand_score(card.id, True)
                elif context == SelectContext.ATTACH_TO and ABL_A:
                    # アカマツ等「どちらを場に付けるか」: 必要色を場へ、残りは手札へ
                    # （A無効時は旧教師どおり ATTACH_TO 無処理＝全候補スコア0）
                    score = energy_need_score(card.id)
                elif context == SelectContext.DISCARD:
                    hand_counts[card.id] -= 1
                    if card_table[card.id].cardType == CardType.SUPPORTER:
                        support_count -= 1
                    score = -hand_score(card.id, False)
                elif context == SelectContext.DAMAGE_COUNTER or context == SelectContext.DAMAGE_COUNTER_ANY:
                    if hp > 0:
                        score = 100000 - 10 * hp + pokemon_score(card, False)
                        if context == SelectContext.DAMAGE_COUNTER:
                            if 210 <= hp <= 230:
                                score += 20000 + hp * 20
                                if o.area == AreaType.ACTIVE:
                                    score += 10000
                            elif 40 <= hp <= 90:
                                score += 10000 + hp * 20
                            elif hp <= 30:
                                score += -10000 + hp * 20
                            if card.id == 133 or card.id == 351:
                                score += 30000
                        else:
                            index = o.index + 1
                            if index in plan_b.counter:
                                score += 100000
                            else:
                                remain_damage = select.remainDamageCounter * 10
                                if 210 <= hp <= 200 + remain_damage:
                                    score += 30000
                                elif 20 <= hp <= 60 + remain_damage + adrena_next_reach:
                                    # マシマシラ移動込みのKOライン（HP80=撒き5+移動3）
                                    score += 10000
                                elif hp == 10:
                                    score -= 100000
                            if no_damage_counter(card):
                                score = -1
                elif context == SelectContext.ATTACH_FROM:
                    score = attach_score(context_card_id, card, o.area == AreaType.ACTIVE,
                                         via_crispin=(effect_card_id == Crispin))
                    if card.id == Dragapult_ex:
                        score += 200
        elif o.type == OptionType.ENERGY_CARD or o.type == OptionType.ENERGY:
            if o.playerIndex != state.yourIndex:
                if o.area == AreaType.BENCH:
                    score = 20
                else:
                    score = 10
                card = get_card(obs, o.area, o.index, o.playerIndex)
                if card_table[card.id].cardType == CardType.SPECIAL_ENERGY:
                    score += 1
        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            card_score = hand_scores[o.index]
            if card.id == Dreepy:
                score = 51000
            elif card.id == Fezandipiti_ex:
                if card_score > 0:
                    score = 53000
                else:
                    score = -1
            elif card.id == Munkidori:
                # 1体目のマシマシラはドラメシヤ級の優先度でベンチへ
                if field_counts[Munkidori] == 0:
                    score = 50500
                elif field_counts[Munkidori] == 1 and len(my_state.bench) <= 2:
                    score = 4000
                else:
                    score = -1
            elif card.id == Shaymin:
                if field_counts[Shaymin] == 0 and len(my_state.bench) <= 2 and state.turn <= 8:
                    score = 18000
                else:
                    score = -1
            elif card.id == Budew:
                if field_counts[Budew] == 0 and field_counts[Dragapult_ex] == 0:
                    score = 52000
                else:
                    score = -1
            elif card.id == Meowth_ex:
                if state.supporterPlayed or stadium_id == Team_Rocket_Watchtower:
                    score = -1
                elif support_count == 0:
                    score = 50000
                elif support_count == hand_counts[Boss_Orders] and not plan_a.attack <= 0:
                    score = 50000
                else:
                    score = -1
            elif card.id == Rare_Candy:
                if no_more_dex:
                    score = -1
                else:
                    score = 75000
            elif card.id == Unfair_Stamp:
                # 「ダイブが撃てることが確定しつつ」使うのが理想（採点E4）
                if can_main_attack or bench_attacker:
                    score = 15000
                elif hand_n <= 3:
                    score = 900  # 手札が死んでいる時の非常口
                else:
                    score = -1
            elif card.id == Night_Stretcher:
                # エネ回収(回収先スコア=attach需要-5000≈15000)も発火するよう閾値を下げる
                # （1体目ドラパルト死後の2体目エネ切れ=プレイブックL2/L3が主敗因のため）
                if card_score >= (12000 if ABL_F else 18000):
                    score = 42000
                else:
                    score = -1
            elif card.id == Boss_Orders:
                if card.id == use_support:
                    score = 46000 if FIX_B else 35000
                else:
                    score = -1
            elif card.id == Lillie_Determination:
                # 手貼り・グッズを使い切ってから撃つ（手札が山に戻るため低順位で発火）
                if card.id == use_support:
                    score = 14000
                else:
                    score = -1
            elif card.id == Judge:
                if card.id == use_support:
                    score = 13500
                else:
                    score = -1
            elif card.id == Perilous_Ruins:
                score = ruins_play_score
            elif card.id == Team_Rocket_Watchtower:
                score = watchtower_play_score
            elif no_draw:
                score = -1
            elif card.id == Buddy_Buddy_Poffin:
                if deck_counts[Dreepy] > 0:
                    score = 46000
                else:
                    score = -1
            elif card.id == Ultra_Ball:
                if negative_hand_count >= 2:
                    score = 44000
                else:
                    score = -1
            elif card.id == Poke_Pad:
                pad_targets = deck_counts[Dreepy] + deck_counts[Drakloak]
                if field_counts[Munkidori] == 0:
                    pad_targets += deck_counts[Munkidori]
                if pad_targets > 0:
                    score = 45000
                else:
                    score = -1
            elif card.id == Crispin or card.id == Dawn:
                if card.id == use_support:
                    score = 35000
                else:
                    score = -1
        elif o.type == OptionType.ATTACH:
            card = get_card(obs, o.area, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            score = attach_score(card.id, pokemon, o.inPlayArea == AreaType.ACTIVE)
        elif o.type == OptionType.EVOLVE:
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            score += len(pokemon.energies)
            if pokemon.id == Dreepy:
                score += 30000
            elif field_counts[Dragapult_ex] >= 2 or (field_counts[Dragapult_ex] == 1 and len(op_state.prize) <= 2):
                score = -1
            else:
                score += 70000
        elif o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            if ABL_C and card.id == Munkidori:
                # アドレナブレインはドローしないため山切れ制限(no_draw)の対象外
                score = adrena_ability_score()
            elif no_draw:
                score = -1
            else:
                score = 40000
        elif o.type == OptionType.RETREAT:
            if do_switch:
                score = 10000
            else:
                score = -1
        elif o.type == OptionType.ATTACK:
            score = o.attackId

        scores.append(score)

    # ---- アカマツの山エネ選択: 「異なるタイプ2枚」制約をタイプ単位の選抜で満たす ----
    if (ABL_A and effect_card_id == Crispin and select.deck != None
            and context in (SelectContext.TO_HAND, SelectContext.TO_BENCH, SelectContext.LOOK)
            and select.maxCount >= 2):
        best_by_type = {}
        for i, o in enumerate(select.option):
            if o.type != OptionType.CARD:
                continue
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card == None:
                continue
            if card.id not in best_by_type or scores[i] > best_by_type[card.id][0]:
                best_by_type[card.id] = (scores[i], i)
        picks = sorted(best_by_type.values(), reverse=True)
        output = [i for _, i in picks[:select.maxCount]]
        while len(output) < select.minCount:
            for i in range(len(select.option)):
                if i not in output:
                    output.append(i)
                    break
        if _DEBUG_PATH:
            _debug_dump(obs, scores, output)
        return output

    output = []
    if len(scores) >= 1:
        sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        for i in range(select.maxCount):
            if (sorted_scores[i][1] >= 0
                or select.minCount > i
                or (context != SelectContext.TO_BENCH and context != SelectContext.SETUP_BENCH_POKEMON)):
                output.append(sorted_scores[i][0])

    # ---- 統計: アドレナブレイン使用・ファントムダイブ宣言を数える（蒸留検証用） ----
    if context == SelectContext.MAIN:
        for idx in output:
            o = select.option[idx]
            if o.type == OptionType.ABILITY:
                c = get_card(obs, o.area, o.index, my_index)
                if c != None and c.id == Munkidori:
                    battle_stats["adrena_uses"] += 1
                    adrena_used_turn = state.turn
            elif o.type == OptionType.ATTACK and o.attackId == 154:
                battle_stats["phantom_dives"] += 1

    if _DEBUG_PATH:
        _debug_dump(obs, scores, output)
    return output
