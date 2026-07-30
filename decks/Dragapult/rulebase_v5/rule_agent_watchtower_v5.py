import os
import sys
from collections import defaultdict

from cg.api import (
    AreaType, CardType, Log, LogType, Observation, SelectContext, OptionType,
    Card, Pokemon, State, all_card_data, to_observation_class,
)

"""
Dragapult Watchtower Deck — rule-based agent v5
Deck strategy:
  - Build Dreepy → Drakloak → Dragapult ex (skip via Rare Candy)
  - Phantom Dive (ID 154): 200 dmg active + bench spread counters
  - Munkidori: attach Dark energy for Adrena-Brain (redirect damage counters to opponent)
  - Shaymin: Flower Curtain — bench non-Rule-Box Pokemon take no damage from opponent
  - Meowth ex: bench BEFORE Watchtower to trigger Last-Ditch Catch (search Supporter)
  - Watchtower: disable {C} Pokemon abilities (opponent); also locks own Meowth ex — play last
  - Risky Ruins: opponent's new Basic non-{D} bench Pokemon take 20 damage on entry
  - Crispin: search Fire + Psychic energy, attach one
  - Dawn: search Basic + Stage 1 + Stage 2 (Dreepy + Drakloak + Dragapult line)
"""

# deck.csv の探索は3段にする（rulebase_v2/v4 と同じ規約）。
# 2026-07-27 の提出failed×2の原因がここで、(a) kaggle_environments は提出物を
# import せず exec(compile(raw, path, "exec"), {}) で読むため __file__ が未定義、
# (b) cwd も /kaggle_simulations/agent とは限らない。よって
# globals().get("__file__") → cwd → /kaggle_simulations/agent の順で探す。
import pathlib as _pl


def _locate_deck_csv() -> _pl.Path:
    cands = []
    _here = globals().get("__file__")
    if _here:
        cands.append(_pl.Path(_here).resolve().parent / "deck.csv")
    cands.append(_pl.Path("deck.csv"))                            # cwd（公式サンプルと同じ）
    cands.append(_pl.Path("/kaggle_simulations/agent/deck.csv"))  # 本番の展開先
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError("deck.csv が見つかりません: "
                            + ", ".join(str(c) for c in cands))


my_deck = [int(x) for x in _locate_deck_csv().read_text().split() if x.strip()][:60]

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}

# ── Pokemon ──────────────────────────────────────────────────────────
Dreepy         = 119   # ×4
Drakloak       = 120   # ×4  Recon Directive ability (look top 2, take 1)
Dragapult_ex   = 121   # ×3  Jet Bullet 153 / Phantom Dive 154
Munkidori      = 112   # ×2  Adrena-Brain: if {D} attached, move ≤3 counters own→opp
Fezandipiti_ex = 140   # ×1  Flip the Script: draw 3 when own Pokemon KO'd
Budew          = 235   # ×1  Itchy Pollen 323: next turn opp can't use items
Shaymin        = 343   # ×1  Flower Curtain: bench non-Rule-Box take no damage from opp
Meowth_ex      = 1071  # ×1  Last-Ditch Catch: on bench entry, search Supporter

# ── Items ─────────────────────────────────────────────────────────────
Rare_Candy           = 1079  # ×3
Unfair_Stamp         = 1080  # ×1
Buddy_Buddy_Poffin   = 1086  # ×4  search ≤70HP basics
Night_Stretcher      = 1097  # ×2  recover Pokemon or basic energy from discard
Ultra_Ball           = 1121  # ×4  search any Pokemon (discard 2)
Poke_Pad             = 1152  # ×4  search non-Rule-Box Pokemon

# ── Supporters ────────────────────────────────────────────────────────
Boss_Orders          = 1182  # ×3
Crispin              = 1198  # ×3  search 2 diff Basic Energy; put 1 in hand, attach other
Judge                = 1213  # ×1  both players shuffle hand → draw 3
Lillie_Determination = 1227  # ×4  draw 6 (8 if opp has prize card)
Dawn                 = 1231  # ×2  search Basic + Stage1 + Stage2 Pokemon → hand

# ── Stadiums ─────────────────────────────────────────────────────────
Team_Rocket_Watchtower = 1256  # ×1  {C} Pokemon lose abilities (both players!)
Risky_Ruins            = 1260  # ×2  Basic non-{D} Pokemon placed on bench → 20 dmg

# ── Energies ─────────────────────────────────────────────────────────
Basic_Fire_Energy    = 2   # ×3  for Dragapult ex
Basic_Psychic_Energy = 5   # ×3  for Dragapult ex
Basic_Dark_Energy    = 7   # ×3  for Munkidori Adrena-Brain

UNNECESSARY = -10_000_000

# ── Global state ─────────────────────────────────────────────────────
can_switch      = False
can_attack      = False
can_main_attack = False
can_energy_attach = False
use_support     = 0
bench_attacker  = False

# ── ターンの理想（Turn Goal）────────────────────────────────────────
GOAL_ATTACK = 1   # 理想1: 攻撃+サイド取得
GOAL_ENGINE = 2   # 理想2: ドロンチ偵察指令エンジン構築
GOAL_SETUP  = 3   # 理想3: ドラパex攻撃準備（進化+エネルギー供給）
GOAL_FUTURE = 4   # 理想4: 将来のための手札補充
turn_goal   = GOAL_FUTURE

pre_turn_log: list[Log]     = []
current_turn_log: list[Log] = []
prize: list[int]             = []
card_counts: defaultdict[int, int] = defaultdict(int)
serial_set: set[int]         = set()


class AttackPlan:
    attack: int = -1
    counter: list[int] = []


plan_a = AttackPlan()
plan_b = AttackPlan()


def no_damage_dex(pid: int) -> bool:
    """Pokemon immune to Phantom Dive's active-spot damage."""
    return pid in (158, 207, 330, 345)  # Drednaw, Milotic ex, Sylveon, Crustle


def no_damage_counter(pokemon: Pokemon) -> bool:
    """Pokemon/energy that blocks bench damage counter placement."""
    if pokemon.id in (28, 199, 203, 207, 362, 1136):
        return True
    for card in pokemon.energyCards:
        if card.id in (11, 20):  # Mist Energy, Rock Fighting Energy
            return True
    return False


def prize_count(pokemon: Pokemon, is_attack_damage: bool) -> int:
    data = card_table[pokemon.id]
    count = 3 if data.megaEx else 2 if data.ex else 1
    if is_attack_damage:
        for card in pokemon.energyCards:
            if card.id == 12:  # Legacy Energy
                count -= 1
        for card in pokemon.tools:
            if card.id == 1172 and "Lillie" in data.name:
                count -= 1
    return max(0, count)


def pokemon_score(pokemon: Pokemon, is_attack_damage: bool) -> int:
    data = card_table[pokemon.id]
    score = prize_count(pokemon, is_attack_damage) * 1000
    score += len(pokemon.energies) * 150
    score += len(pokemon.tools) * 100
    if data.stage2:
        score += 250
    elif data.stage1:
        score += 130
    if pokemon.id == Munkidori and len(pokemon.energies) >= 1:
        score += 300  # Adrena-Brain active = high-value target
    # Opponent's damage-boosting ability targets: neutralizing costs our side ~30dmg/turn.
    # 1800 bonus makes Roserade a higher-priority Boss target than most EX Pokemon.
    if pokemon.id == 342:  # Cynthia's Roserade: +30 to ALL Cynthia attacks; prefer over non-EX bench only
        score += 400
    score += pokemon.hp
    return score


def add_card_count(card, my_index: int):
    if card is None:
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
    for cid in my_deck:
        card_counts[cid] += 1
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
    if state.looking is not None:
        for card in state.looking:
            add_card_count(card, my_index)
    add_card_count(obs.select.effect, my_index)


def get_card(obs: Observation, area: AreaType, index: int, player_index: int):
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK:    return obs.select.deck[index]
        case AreaType.HAND:    return ps.hand[index]
        case AreaType.DISCARD: return ps.discard[index]
        case AreaType.ACTIVE:  return ps.active[index]
        case AreaType.BENCH:   return ps.bench[index]
        case AreaType.PRIZE:   return ps.prize[index]
        case AreaType.STADIUM: return obs.current.stadium[index]
        case AreaType.LOOKING: return obs.current.looking[index]
        case _:                return None


def main_option_proc(obs: Observation, damage: int):
    """Enumerate can_switch/can_main_attack and compute optimal Phantom Dive targeting plan."""
    state    = obs.current
    select   = obs.select
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]

    global can_switch, can_attack, can_main_attack, can_energy_attach
    can_switch = can_attack = can_main_attack = can_energy_attach = False

    for o in select.option:
        if o.type == OptionType.RETREAT:
            can_switch = True
        elif o.type == OptionType.ATTACK:
            can_attack = True
            if o.attackId == 154:
                can_main_attack = True

    plan_a.attack = plan_b.attack = -1
    if not can_main_attack and not (bench_attacker and can_switch):
        return

    # --- Plan optimal Phantom Dive bench counter placement (60 total counters) ---
    cards = [op_state.active[0]] + list(op_state.bench)
    counter_indices = []
    ci = [0]
    remain = 60
    while ci:
        idx = ci[-1]
        hp = cards[idx].hp
        if remain >= hp:
            counter_indices.append(ci.copy())
            if idx < len(cards) - 1:
                remain -= hp
                ci.append(idx + 1)
                continue
        if idx == len(cards) - 1:
            ci.pop()
            if ci:
                remain += cards[ci[-1]].hp
        if ci:
            ci[-1] += 1
    counter_indices.append([])

    remain_prize = len(my_state.prize)
    plan_score = 0
    for i, poke in enumerate(cards):
        base_pc  = 0
        base_sc  = pokemon_score(poke, True)
        act_dmg  = 0 if no_damage_dex(poke.id) else damage
        if poke.hp <= act_dmg:
            base_pc += prize_count(poke, True)
        else:
            base_sc *= act_dmg / poke.hp
        best_sc = base_sc
        best_ci = []
        if remain_prize <= base_pc:
            best_sc = 50000
        else:
            for indices in counter_indices:
                if i in indices:
                    continue
                pp = base_pc
                sc = base_sc
                for idx in indices:
                    pp += prize_count(cards[idx], False)
                    sc += pokemon_score(cards[idx], False)
                if remain_prize <= pp:
                    sc = 50000
                else:
                    if pp >= 2:
                        if remain_prize <= 4:
                            sc -= 1200
                    elif pp == 1:
                        sc -= 300
                    else:
                        sc += 1200
                if best_sc < sc:
                    best_sc = sc
                    best_ci = indices
        if plan_score < best_sc:
            plan_score = best_sc
            plan_a.attack = i
            plan_a.counter = best_ci
        if i == 0:
            plan_b.attack = plan_a.attack
            plan_b.counter = plan_a.counter


def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck

    global pre_turn_log, current_turn_log
    global can_switch, can_attack, can_main_attack, can_energy_attach
    global use_support, bench_attacker

    state    = obs.current
    select   = obs.select
    context  = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]

    if state.turn == 0:
        prize.clear()
        pre_turn_log.clear()
        current_turn_log.clear()
    else:
        for log in obs.logs:
            current_turn_log.append(log)
            if log.type == LogType.TURN_END:
                pre_turn_log = current_turn_log
                current_turn_log = []

    pre_ko  = False
    no_item = False
    for log in pre_turn_log:
        if log.type == LogType.ATTACK and log.attackId == 323:
            no_item = True  # Budew Itchy Pollen blocks items this turn
        elif (log.type == LogType.MOVE_CARD
              and log.playerIndex == my_index
              and log.fromArea in (AreaType.BENCH, AreaType.ACTIVE)
              and log.toArea == AreaType.DISCARD):
            pre_ko = True

    if select.deck is not None:
        set_card_counts(obs, my_index)
        for card in select.deck:
            card_counts[card.id] -= 1
        prize.clear()
        for cid, cnt in card_counts.items():
            for _ in range(cnt):
                prize.append(cid)

    set_card_counts(obs, my_index)
    for cid in prize:
        card_counts[cid] -= 1
    deck_counts = card_counts

    prize_diff = len(my_state.prize) - len(op_state.prize)

    field_counts   = defaultdict(int)
    hand_counts    = defaultdict(int)
    discard_counts = defaultdict(int)

    active_id           = 0
    bench_attacker      = False
    can_evolve_dreepy   = False
    evolve_dreepy_count = 0
    can_evolve_drakloak = False
    damage              = 200  # Phantom Dive active damage

    for card in my_state.active:
        if card is None:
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

    main_count = (field_counts[Dreepy]
                  + field_counts[Drakloak]
                  + field_counts[Dragapult_ex])
    no_more_dex = (field_counts[Dragapult_ex] * 2 >= len(op_state.prize))

    stadium_id = 0
    for card in state.stadium:
        stadium_id = card.id

    support_count = 0
    for card in my_state.discard:
        discard_counts[card.id] += 1

    # Pre-scan hand before hand_score loop (hand_counts not yet populated)
    munkidori_in_hand   = any(c.id == Munkidori         for c in my_state.hand)
    _hand_fire          = sum(1 for c in my_state.hand if c.id == Basic_Fire_Energy)
    _hand_psych         = sum(1 for c in my_state.hand if c.id == Basic_Psychic_Energy)
    _hand_crispin       = sum(1 for c in my_state.hand if c.id == Crispin)
    _hand_dex           = sum(1 for c in my_state.hand if c.id == Dragapult_ex)
    _hand_drakloak      = sum(1 for c in my_state.hand if c.id == Drakloak)
    _hand_rare_candy    = sum(1 for c in my_state.hand if c.id == Rare_Candy)
    _hand_boss          = sum(1 for c in my_state.hand if c.id == Boss_Orders)
    _hand_dreepy        = sum(1 for c in my_state.hand if c.id == Dreepy)
    _hand_poffin        = sum(1 for c in my_state.hand if c.id == Buddy_Buddy_Poffin)

    # ─────────────────────────────────────────────────────────────────
    def compute_turn_goal() -> int:
        """各ターンの理想を判定する。全コンテキストで呼ばれるため状態から直接計算。"""
        global turn_goal

        # 理想1: バトル場のドラパルトexが攻撃可能（ベンチ2エネだけでは攻撃できない）
        active_can_atk = any(
            p is not None and p.id == Dragapult_ex and len(p.energies) >= 2
            for p in my_state.active
        )
        if active_can_atk:
            turn_goal = GOAL_ATTACK
            return turn_goal

        # 理想2: ドロンチ（偵察指令エンジン）確保
        # ベンチにドロンチがなく、今ターン進化もできない → ドロンチをとにかく用意する
        # ドロンチが1体でもいれば毎ターン1枚選択でき、エネルギーや進化パーツを引ける
        drakloak_on_bench = sum(1 for p in my_state.bench if p is not None and p.id == Drakloak)
        bench_used  = sum(1 for p in my_state.bench if p is not None)
        bench_avail = my_state.benchMax - bench_used

        need_engine = drakloak_on_bench == 0 and not can_evolve_dreepy
        can_get_engine = bench_avail > 0 and (
            _hand_dreepy > 0 or _hand_poffin > 0
            or deck_counts[Dreepy] > 0 or deck_counts[Drakloak] > 0
        )
        if need_engine and can_get_engine:
            turn_goal = GOAL_ENGINE
            return turn_goal

        # 理想3: ドラパexを攻撃可能状態にする（進化 + エネルギー供給）
        can_evolve_now = (
            (can_evolve_drakloak and _hand_dex > 0) or
            (can_evolve_dreepy and _hand_rare_candy > 0 and _hand_dex > 0)
        )
        can_energy_setup = (
            field_counts[Dragapult_ex] > 0 and
            (_hand_fire + _hand_psych > 0 or _hand_crispin > 0)
        )
        if can_evolve_now or can_energy_setup:
            turn_goal = GOAL_SETUP
            return turn_goal

        # 理想4: 将来のための手札補充
        turn_goal = GOAL_FUTURE
        return turn_goal

    compute_turn_goal()

    # ─────────────────────────────────────────────────────────────────
    def attach_score(attach_id: int, pokemon: Pokemon, active: bool) -> int:
        if pokemon is None:
            return -1
        ctype = card_table.get(attach_id)
        if ctype and ctype.cardType == CardType.TOOL:
            return -1  # No tools in this deck

        energy_count = len(pokemon.energies)

        # Munkidori: needs exactly 1 Dark energy for Adrena-Brain
        if pokemon.id == Munkidori:
            if attach_id != Basic_Dark_Energy or energy_count >= 1:
                return -1
            return 21000 if active else 19000

        # Non-attackers
        if pokemon.id in (Budew, Shaymin, Fezandipiti_ex, Meowth_ex):
            return -1

        # Don't attach when Phantom Dive already available
        if active and can_main_attack:
            return -1

        # Dark energy: only for Munkidori (handled above); skip others
        if attach_id == Basic_Dark_Energy:
            return -1

        if pokemon.id == Dragapult_ex:
            if energy_count >= 2:
                if active and not can_switch and not my_state.asleep and not my_state.paralyzed:
                    return 20200
                return -1
            elif energy_count == 1:
                existing = pokemon.energyCards[0].id
                if attach_id == existing:
                    return -1  # Need complementary type for Fire+Psychic pair
                # Completing the pair UNLOCKS Phantom Dive — highest energy priority
                return 50000 if active else 48000
            else:  # energy_count == 0
                if active and bench_attacker:
                    return 22000  # Bench attacker exists; moderate priority for active
                return 30000 if active else 28000
        score = 20000
        if energy_count >= 2:
            if active and not can_switch and not my_state.asleep and not my_state.paralyzed:
                score += 200
            else:
                return -1
        elif energy_count == 1:
            existing = pokemon.energyCards[0].id
            if attach_id == existing:
                return -1
            if pokemon.id == Dreepy:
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
                if pokemon.id == Dreepy:
                    score += 100
                else:
                    score += 50
                if bench_attacker:
                    score -= 200

        if no_more_dex and pokemon.id in (Dreepy, Drakloak):
            score -= 500
        return score

    # ─────────────────────────────────────────────────────────────────
    def hand_score(cid: int, ignore_count: bool) -> int:
        score = 0

        if cid == Dreepy:
            score = 1000 if main_count >= 3 else 18000

        elif cid == Drakloak:
            score = 20000 if can_evolve_dreepy else 3000

        elif cid == Dragapult_ex:
            if no_more_dex:
                score = UNNECESSARY
            elif can_evolve_dreepy and hand_counts[Rare_Candy] >= 1 and not no_item:
                score = 40000
            elif can_evolve_drakloak:
                score = 30000 if field_counts[cid] == 0 else (10000 if field_counts[cid] == 1 else 50)
            else:
                score = 2000 if field_counts[cid] < 2 else 50

        elif cid == Munkidori:
            score = UNNECESSARY if field_counts[Munkidori] >= 1 else 22000

        elif cid == Shaymin:
            score = UNNECESSARY if field_counts[Shaymin] >= 1 else 18000

        elif cid == Fezandipiti_ex:
            if pre_ko:
                score = 50000
            elif prize_diff <= -2:
                score = 5
            elif len(op_state.prize) == 1:
                score = UNNECESSARY

        elif cid == Budew:
            if field_counts[Budew] + field_counts[Drakloak] + field_counts[Dragapult_ex] >= 1:
                score = UNNECESSARY
            elif state.turn >= 2:
                score = 30000

        elif cid == Meowth_ex:
            # Don't bench after Watchtower (ability locked); don't bench if Supporter in hand
            if support_count > hand_counts[Boss_Orders] or stadium_id == Team_Rocket_Watchtower:
                score = 5
            elif state.supporterPlayed:
                score = 40
            else:
                score = 35000

        elif cid == Rare_Candy:
            if no_more_dex:
                score = UNNECESSARY
            elif can_evolve_dreepy and hand_counts[Dragapult_ex] >= 1:
                score = 40000

        elif cid == Unfair_Stamp:
            if pre_ko:
                score = 80000
            elif len(op_state.prize) == 1:
                score = UNNECESSARY
            else:
                score = 80

        elif cid == Buddy_Buddy_Poffin:
            count = deck_counts[Dreepy]
            if count == 0:
                score = UNNECESSARY
            else:
                if state.turn <= 2 and field_counts[Budew] == 0 and deck_counts[Budew] >= 1:
                    count += 1
                score = 35000 if count >= 2 else 0

        elif cid == Night_Stretcher:
            for dc_id in discard_counts:
                if discard_counts[dc_id] >= 1:
                    ct = card_table[dc_id].cardType
                    if ct in (CardType.POKEMON, CardType.BASIC_ENERGY):
                        score = max(score, hand_score(dc_id, ignore_count))
            # Emergency: recover Dragapult_ex or Munkidori from discard immediately
            if discard_counts[Dragapult_ex] >= 1 and not no_more_dex:
                score = max(score, 65000)
            elif discard_counts[Munkidori] >= 1 and field_counts[Munkidori] == 0:
                score = max(score, 50000)

        elif cid == Ultra_Ball:
            score = 70 if (main_count <= 2 or field_counts[Dreepy] >= 1) else 5

        elif cid == Poke_Pad:
            score = max(
                hand_score(Dreepy, ignore_count),
                hand_score(Drakloak, ignore_count),
                hand_score(Munkidori, ignore_count),
                hand_score(Shaymin, ignore_count),
                hand_score(Budew, ignore_count),
            )

        elif cid == Boss_Orders:
            if plan_a.attack > 0:  # > 0: bench target only (0 = active, Boss can't target active)
                score = 60000

        elif cid == Crispin:
            if not ignore_count or support_count == 0:
                if deck_counts[Basic_Fire_Energy] == 0 or deck_counts[Basic_Psychic_Energy] == 0:
                    score = 10
                else:
                    need_energy = sum(
                        1 for p in list(my_state.active) + list(my_state.bench)
                        if p is not None and (
                            (p.id in (Dreepy, Drakloak, Dragapult_ex) and len(p.energies) < 2)
                            or (p.id == Munkidori and len(p.energies) < 3)
                        )
                    )
                    if need_energy == 0:
                        score = 5
                    else:
                        one_away = any(
                            len(p.energies) == 1
                            for p in list(my_state.active) + list(my_state.bench)
                            if p is not None and p.id == Dragapult_ex
                        )
                        if turn_goal == GOAL_SETUP:
                            score = 65000 if one_away else (55000 if field_counts[Dragapult_ex] >= 1 else 30000)
                        elif turn_goal == GOAL_ATTACK:
                            score = 30000 if need_energy > 0 else 5
                        elif turn_goal == GOAL_ENGINE:
                            score = 20000
                        else:  # GOAL_FUTURE
                            score = 30000 if one_away else 25000

        elif cid == Judge:
            if not ignore_count or support_count == 0:
                op_hand = getattr(op_state, "handCount", 5)
                if op_hand >= 6:
                    score = 42000
                elif op_hand >= 4:
                    score = 28000   # Disrupt fast-setup decks before they explode
                else:
                    score = 3000

        elif cid == Dawn:
            if not ignore_count or support_count == 0:
                if no_more_dex:
                    score = 5
                elif turn_goal == GOAL_ATTACK:
                    drakloak_on_bench = sum(1 for p in my_state.bench if p is not None and p.id == Drakloak)
                    if drakloak_on_bench == 0 and not can_evolve_dreepy:
                        score = 40000
                    elif main_count <= 1:
                        score = 25000
                    else:
                        score = 15000
                else:
                    full_line_in_deck = (
                        deck_counts[Dreepy] > 0
                        and deck_counts[Drakloak] > 0
                        and deck_counts[Dragapult_ex] > 0
                    )
                    if turn_goal == GOAL_ENGINE:
                        if full_line_in_deck: score = 55000
                        elif main_count <= 1: score = 50000
                        elif can_evolve_dreepy: score = 40000
                        else: score = 25000
                    elif turn_goal == GOAL_SETUP:
                        score = 20000
                    else:  # GOAL_FUTURE
                        if full_line_in_deck: score = 35000
                        elif main_count <= 1: score = 30000
                        else: score = 20000

        elif cid == Lillie_Determination:
            if not ignore_count or support_count == 0:
                # "Turn requirement gap": Lillie is valuable when hand lacks the cards
                # needed for this turn's key action, and those cards exist in deck.
                deck_size = max(1, my_state.deckCount)
                draw_n    = 8 if len(op_state.prize) < 6 else 6

                def _p(count: int) -> float:
                    return min(1.0, draw_n * count / deck_size)

                # --- What can we do right now? ---
                win_now = can_main_attack and (plan_a.attack == 0 or _hand_boss > 0)

                # Energy path in hand (can attach energy this/next turn)
                has_energy_path = (_hand_fire + _hand_psych > 0 or _hand_crispin > 0)
                energy_in_deck  = (deck_counts[Basic_Fire_Energy]
                                   + deck_counts[Basic_Psychic_Energy]
                                   + deck_counts[Crispin])

                # Evolution path in hand (can put Dragapult_ex into play)
                has_evo_in_hand = (
                    (_hand_dex > 0 and can_evolve_drakloak)
                    or (_hand_rare_candy > 0 and _hand_dex > 0 and can_evolve_dreepy)
                    or (_hand_drakloak > 0 and can_evolve_dreepy)
                )
                evo_in_deck = (deck_counts[Dragapult_ex]
                               + deck_counts[Drakloak]
                               + deck_counts[Rare_Candy])

                # KO opportunity gap
                boss_in_deck  = deck_counts[Boss_Orders]

                if win_now:
                    # Winning this turn already — don't waste supporter on drawing
                    score = 5000

                elif not (can_main_attack or bench_attacker):
                    # Can't attack and no bench attacker ready — critical setup phase
                    gap = 0
                    if not has_energy_path:
                        gap += int(35000 * _p(energy_in_deck))
                    if field_counts[Dragapult_ex] == 0 and not has_evo_in_hand:
                        gap += int(30000 * _p(evo_in_deck))
                    if plan_a.attack > 0 and _hand_boss == 0:
                        gap += int(20000 * _p(boss_in_deck))
                    score = max(30000, min(75000, gap + 20000))

                else:
                    # Can attack — Lillie helps set up future turns
                    gap = 0
                    if plan_a.attack > 0 and _hand_boss == 0:
                        gap += int(25000 * _p(boss_in_deck))
                    if not has_energy_path and field_counts[Dragapult_ex] < 2:
                        gap += int(15000 * _p(energy_in_deck))
                    score = max(15000, min(55000, gap + 15000))

        elif cid == Team_Rocket_Watchtower:
            if stadium_id not in (0, Team_Rocket_Watchtower):
                score = 4000  # Replace opponent stadium from hand value perspective
            elif stadium_id == Team_Rocket_Watchtower:
                score = UNNECESSARY

        elif cid == Risky_Ruins:
            score = 8000 if stadium_id != Risky_Ruins else 5

        elif cid == Basic_Fire_Energy or cid == Basic_Psychic_Energy:
            if can_main_attack and (
                len(op_state.prize) <= 2
                or (bench_attacker and len(op_state.prize) <= 4)
            ):
                score = UNNECESSARY
            else:
                best = -10000
                for p in my_state.active:
                    if p is not None:
                        best = max(best, attach_score(cid, p, True))
                for p in my_state.bench:
                    best = max(best, attach_score(cid, p, False))
                score = best - 5000
                if can_main_attack or bench_attacker:
                    score = int(score / 10)

        elif cid == Basic_Dark_Energy:
            if field_counts[Munkidori] >= 1:
                best = -10000
                for p in my_state.active:
                    if p is not None:
                        best = max(best, attach_score(cid, p, True))
                for p in my_state.bench:
                    best = max(best, attach_score(cid, p, False))
                score = best - 5000
            elif munkidori_in_hand:
                score = 8000   # Munkidori will be benched this turn; preserve Dark energy
            elif deck_counts[Munkidori] > 0:
                score = 500    # Munkidori still in deck; keep for later
            else:
                score = UNNECESSARY

        if not ignore_count and hand_counts[cid] > 0:
            if cid == Drakloak and hand_counts[cid] < evolve_dreepy_count:
                score -= 10
            elif cid == Dreepy:
                score -= 100
            else:
                score -= 100_000
        return score

    # ─────────────────────────────────────────────────────────────────
    def setup_turns() -> int:
        """Min turns until Phantom Dive / Jet Bullet becomes available."""
        if can_main_attack:
            return 0
        best         = 8
        energy_avail = _hand_fire + _hand_psych
        crispin_fill = 1 if _hand_crispin > 0 else 0
        for p in list(my_state.active) + list(my_state.bench):
            if p is None:
                continue
            if p.id == Dragapult_ex:
                need = max(0, 2 - len(p.energies))
                best = min(best, max(0, need - min(need, energy_avail) - crispin_fill))
            elif p.id == Drakloak and not p.appearThisTurn:
                if _hand_dex > 0:
                    need = max(0, 2 - len(p.energies))
                    rem  = max(0, need - min(need, energy_avail) - crispin_fill)
                    best = min(best, 1 + rem)
            elif p.id == Dreepy and not p.appearThisTurn:
                if _hand_rare_candy > 0 and _hand_dex > 0:
                    need = max(0, 2 - len(p.energies))
                    rem  = max(0, need - min(need, energy_avail) - crispin_fill)
                    best = min(best, 1 + rem)
                elif _hand_drakloak > 0 and _hand_dex > 0:
                    best = min(best, 4)
        return best

    def card_t_delta(card_id: int) -> int:
        """T_win value of KEEPING this card (higher = more important to keep / take)."""
        turns = setup_turns()

        if card_id == Dragapult_ex:
            if field_counts[Dragapult_ex] == 0 and (
                can_evolve_drakloak
                or (can_evolve_dreepy and _hand_rare_candy > 0)
            ):
                return 30000
            if field_counts[Dragapult_ex] == 1:
                return 15000
            return 300

        if card_id == Rare_Candy:
            if field_counts[Dragapult_ex] == 0 and can_evolve_dreepy and _hand_dex > 0:
                return 25000
            return 300

        if card_id == Drakloak:
            if field_counts[Dragapult_ex] == 0 and can_evolve_dreepy:
                return 20000 if _hand_dex > 0 else 10000
            return 600

        if card_id == Dreepy:
            if main_count == 0:
                return 25000
            if (field_counts[Dreepy] + field_counts[Drakloak] < 2
                    and field_counts[Dragapult_ex] < 2):
                return 8000
            return 600

        if card_id in (Basic_Fire_Energy, Basic_Psychic_Energy):
            for p in list(my_state.active) + list(my_state.bench):
                if p and p.id == Dragapult_ex:
                    n = len(p.energies)
                    if n == 0:
                        return 20000
                    if n == 1:
                        existing = p.energyCards[0].id if p.energyCards else 0
                        return 28000 if card_id != existing else 8000
            return 15000 if turns <= 2 else 6000

        if card_id == Crispin:
            need = sum(
                max(0, 2 - len(p.energies))
                for p in list(my_state.active) + list(my_state.bench)
                if p and p.id == Dragapult_ex
            )
            return 18000 + need * 2000 if need > 0 else 2000

        if card_id == Boss_Orders:
            if plan_a.attack > 0:
                return 26000
            return 12000 if turns == 0 else 6000

        if card_id == Night_Stretcher:
            if discard_counts[Dragapult_ex] > 0:
                return 24000
            if discard_counts[Munkidori] > 0:
                return 10000
            if (discard_counts[Basic_Fire_Energy]
                    + discard_counts[Basic_Psychic_Energy]) > 0:
                return 8000
            return 2000

        if card_id == Ultra_Ball:
            if (field_counts[Dragapult_ex] < 2
                    and (deck_counts[Dragapult_ex] + deck_counts[Drakloak]) > 0):
                return 20000
            return 5000

        if card_id == Buddy_Buddy_Poffin:
            return 15000 if deck_counts[Dreepy] > 0 else 1000

        if card_id == Lillie_Determination:
            return 14000

        if card_id == Dawn:
            return 12000

        if card_id == Munkidori:
            return 8000 if field_counts[Munkidori] == 0 else 1000

        if card_id == Basic_Dark_Energy:
            return 8000 if (field_counts[Munkidori] > 0 or munkidori_in_hand) else 500

        if card_id == Meowth_ex:
            # Must bench BEFORE Watchtower; if missed, worthless
            if field_counts[Meowth_ex] == 0 and stadium_id != Team_Rocket_Watchtower:
                return 40000
            return 500

        if card_id == Fezandipiti_ex:
            return 10000 if field_counts[Fezandipiti_ex] == 0 else 500

        if card_id == Shaymin:
            return 5000 if field_counts[Shaymin] == 0 else 500

        if card_id == Budew:
            if field_counts[Budew] == 0 and field_counts[Dragapult_ex] == 0:
                return 12000
            return 500

        if card_id == Risky_Ruins:
            if stadium_id != Risky_Ruins and field_counts[Dragapult_ex] >= 1:
                return 8000
            return 1000

        if card_id == Unfair_Stamp:
            return 5000

        if card_id == Team_Rocket_Watchtower:
            return 3000 if stadium_id != Team_Rocket_Watchtower else 500

        if card_id == Judge:
            return 4000

        if card_id == Poke_Pad:
            return 12000 if (deck_counts[Dreepy] + deck_counts[Drakloak]
                             + deck_counts[Munkidori] > 0) else 1000

        return 2000

    # ─────────────────────────────────────────────────────────────────
    # Pre-select best Supporter for this turn
    global use_support
    if context == SelectContext.MAIN:
        main_option_proc(obs, damage)
        use_support = 0
        if not state.supporterPlayed:
            sup_score = 0
            for o in select.option:
                if o.type == OptionType.PLAY:
                    card = get_card(obs, AreaType.HAND, o.index, my_index)
                    if card_table[card.id].cardType == CardType.SUPPORTER:
                        sc = hand_score(card.id, True)
                        if sup_score < sc:
                            sup_score = sc
                            use_support = card.id

    hand_scores = []
    negative_hand_count = 0
    for card in my_state.hand:
        sc = hand_score(card.id, False)
        hand_scores.append(sc)
        if sc < 0:
            negative_hand_count += 1
        hand_counts[card.id] += 1
        if card_table[card.id].cardType == CardType.SUPPORTER and card.id != Boss_Orders:
            support_count += 1

    no_draw = (my_state.deckCount <= 8)
    do_switch = not can_main_attack and (
        bench_attacker
        or (active_id != Budew and field_counts[Budew] >= 1 and state.turn >= 2)
        or (active_id == Meowth_ex and field_counts[Dragapult_ex] >= 1)
    )
    effect_card_id  = 0 if select.effect is None else select.effect.id
    context_card_id = 0 if select.contextCard is None else select.contextCard.id

    scores = []
    for o in select.option:
        score = 0

        if o.type == OptionType.NUMBER:
            score = o.number

        elif o.type == OptionType.YES:
            score = -1 if context == SelectContext.IS_FIRST else 1

        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card is None:
                scores.append(0)
                continue
            energy_count = len(card.energies) if isinstance(card, Pokemon) else 0
            hp = card.hp if isinstance(card, Pokemon) else 0

            if context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE,
                           SelectContext.SETUP_ACTIVE_POKEMON):
                if o.playerIndex == my_index:
                    if card.id == Dragapult_ex:
                        score = 50000
                    elif card.id == Drakloak:
                        score = 20000 if energy_count >= 1 else -10000
                    elif card.id == Dreepy:
                        score = 10000
                    elif card.id == Munkidori:
                        score = 8000
                    elif card.id == Shaymin:
                        score = 6000
                    elif card.id == Budew:
                        if context != SelectContext.SWITCH:
                            score = 100000
                        elif not bench_attacker:
                            score = 30000
                        else:
                            score = 5000
                    elif card.id == Fezandipiti_ex:
                        score = -1000
                    elif card.id == Meowth_ex:
                        score = -2000
                    score += energy_count * 1000 + hp
                else:
                    if plan_a.attack == o.index + 1:
                        score = 100000
                    score += energy_count * 1000 + hp

            elif context == SelectContext.SETUP_BENCH_POKEMON:
                # Going-second extra bench placement; prioritise Dreepy to start the line
                if my_index == state.firstPlayer or card.id != Dreepy:
                    score = -1

            elif context in (SelectContext.TO_BENCH, SelectContext.TO_HAND):
                score = hand_score(card.id, False)
                hand_counts[card.id] += 1
                if effect_card_id == Crispin:
                    # Reverse: put the LESS-needed energy in hand; attach the better one
                    score = 100000 - hand_score(card.id, True)
                elif effect_card_id == Drakloak:
                    if turn_goal == GOAL_ATTACK:
                        if card.id == Boss_Orders and plan_a.attack > 0 and _hand_boss == 0:
                            score += 25000
                    elif turn_goal == GOAL_ENGINE:
                        if card.id in (Dreepy, Drakloak, Buddy_Buddy_Poffin, Poke_Pad):
                            score += 20000
                    elif turn_goal == GOAL_SETUP:
                        if card.id in (Basic_Fire_Energy, Basic_Psychic_Energy):
                            score += 20000
                        elif card.id == Crispin and _hand_crispin == 0:
                            score += 18000
                        elif card.id == Dragapult_ex and (can_evolve_drakloak or can_evolve_dreepy):
                            score += 15000

            elif context == SelectContext.DISCARD:
                hand_counts[card.id] -= 1
                if card_table[card.id].cardType == CardType.SUPPORTER:
                    support_count -= 1
                score = -hand_score(card.id, False)

            elif context in (SelectContext.DAMAGE_COUNTER,
                              SelectContext.DAMAGE_COUNTER_ANY):
                if hp > 0:
                    score = 100000 - 10 * hp + pokemon_score(card, False)
                    if context == SelectContext.DAMAGE_COUNTER:
                        # Prioritise high-HP or near-KO bench targets for Munkidori
                        if 210 <= hp <= 230:
                            score += 20000 + hp * 20
                            if o.area == AreaType.ACTIVE:
                                score += 10000
                        elif 40 <= hp <= 90:
                            score += 10000 + hp * 20
                        elif hp <= 30:
                            score += -10000 + hp * 20
                    else:
                        if (o.index + 1) in plan_b.counter:
                            score += 100000
                        else:
                            remain = select.remainDamageCounter * 10
                            if 210 <= hp <= 200 + remain:
                                score += 30000
                            elif 20 <= hp <= 60 + remain:
                                score += 10000
                            elif hp == 10:
                                score -= 100000
                        if no_damage_counter(card):
                            score = -1

            elif context == SelectContext.ATTACH_FROM:
                score = attach_score(context_card_id, card, o.area == AreaType.ACTIVE)
                if card.id == Dragapult_ex:
                    score += 200
                if effect_card_id == Crispin and score < 0:
                    if card.id in (Dreepy, Drakloak, Dragapult_ex):
                        score = 500 + max(0, 2 - len(card.energies)) * 100

        elif o.type in (OptionType.ENERGY_CARD, OptionType.ENERGY):
            if o.playerIndex != my_index:
                score = 20 if o.area == AreaType.BENCH else 10
                card = get_card(obs, o.area, o.index, o.playerIndex)
                if card_table[card.id].cardType == CardType.SPECIAL_ENERGY:
                    score += 1

        elif o.type == OptionType.PLAY:
            card       = get_card(obs, AreaType.HAND, o.index, my_index)
            card_score = hand_scores[o.index]

            if card.id == Dreepy:
                score = 51000

            elif card.id == Munkidori:
                score = -1 if field_counts[Munkidori] >= 1 else 51500

            elif card.id == Shaymin:
                score = -1 if field_counts[Shaymin] >= 1 else 51200

            elif card.id == Budew:
                # Early game only (before Dragapult_ex ready); 48000 < Shaymin(51200)
                if field_counts[Budew] == 0 and field_counts[Dragapult_ex] == 0:
                    score = 48000
                else:
                    score = -1

            elif card.id == Fezandipiti_ex:
                score = 53000 if field_counts[Fezandipiti_ex] == 0 else -1

            elif card.id == Meowth_ex:
                # Must bench BEFORE Watchtower (ability locks after); supporter already played → skip
                if state.supporterPlayed or stadium_id == Team_Rocket_Watchtower:
                    score = -1
                else:
                    score = 78000  # Always bench before Watchtower (>72000)

            elif card.id == Rare_Candy:
                score = -1 if no_more_dex else 75000

            elif card.id == Unfair_Stamp:
                # 41000: fires after items (42000+) but before supporters (40000)
                # Only disrupt when opponent has enough cards to make it worthwhile
                op_hand = getattr(op_state, "handCount", 5)
                score = 41000 if op_hand >= 4 else 5

            elif card.id == Night_Stretcher:
                score = 42000 if card_score >= 18000 else -1

            elif card.id == Boss_Orders:
                score = 48000 if card.id == use_support else -1

            elif card.id in (Lillie_Determination, Crispin, Dawn, Judge):
                score = 40000 if card.id == use_support else -1

            elif card.id == Team_Rocket_Watchtower:
                if stadium_id == Team_Rocket_Watchtower:
                    score = -1
                elif stadium_id > 0:
                    score = 80000  # Replace opponent stadium
                elif state.turn <= 2 or field_counts[Dragapult_ex] >= 1:
                    score = 72000  # Meowth_ex (78000) plays first if in hand
                else:
                    score = 60000

            elif card.id == Risky_Ruins:
                bench_full_now = len(my_state.bench) >= my_state.benchMax
                if stadium_id == Risky_Ruins:
                    score = -1
                elif field_counts[Dragapult_ex] >= 1 and (bench_full_now or deck_counts[Dreepy] == 0):
                    score = 55000  # Bench complete; no more Dreepys to self-damage
                elif state.turn >= 6:
                    score = 40000
                else:
                    score = -1

            elif no_draw:
                score = -1

            elif card.id == Buddy_Buddy_Poffin:
                score = 46000 if deck_counts[Dreepy] > 0 else -1

            elif card.id == Ultra_Ball:
                score = 44000 if negative_hand_count >= 2 else -1

            elif card.id == Poke_Pad:
                if (deck_counts[Dreepy] + deck_counts[Drakloak]
                        + deck_counts[Munkidori] + deck_counts[Shaymin]
                        + deck_counts[Budew] > 0):
                    score = 45000
                else:
                    score = -1

        elif o.type == OptionType.ATTACH:
            card    = get_card(obs, o.area, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            score = attach_score(card.id, pokemon, o.inPlayArea == AreaType.ACTIVE)

        elif o.type == OptionType.EVOLVE:
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            score += len(pokemon.energies) if isinstance(pokemon, Pokemon) else 0
            if isinstance(pokemon, Pokemon) and pokemon.id == Dreepy:
                score += 30000  # Drakloak → Dreepy
            elif no_more_dex or field_counts[Dragapult_ex] >= 2:
                score = -1
            else:
                score += 70000  # → Dragapult ex

        elif o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            if isinstance(card, Pokemon):
                if card.id == Drakloak:
                    # Recon Directive: look at top 2, take 1 — must fire BEFORE evolving to Dragapult_ex (70000)
                    score = -1 if no_draw else 71000
                elif card.id == Munkidori:
                    # Adrena-Brain: move ≤3 damage counters own→opp (no draw; use freely)
                    score = 42000
                elif card.id == Fezandipiti_ex:
                    # Flip the Script: draw 3 after own Pokemon KO'd — before items (46000) so drawn cards can be used
                    score = 49000 if pre_ko else -1
                else:
                    score = -1 if no_draw else 40000

        elif o.type == OptionType.RETREAT:
            if do_switch:
                # bench_attacker ready: retreat quickly (after items but before supporters)
                score = 28000 if bench_attacker else 10000
            else:
                score = -1

        elif o.type == OptionType.ATTACK:
            if o.attackId == 141:
                # Psych Trip: 8000 < Budew-retreat(10000) < bench_attacker(28000)
                score = 8000
            else:
                # Static score: fires last after all items/supporters/energy-attach
                # Phantom Dive (154) > Jet Bullet (153) > END (0)
                score = o.attackId

        scores.append(score)

    output = []
    if scores:
        sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        for i in range(select.maxCount):
            if (sorted_scores[i][1] >= 0
                    or select.minCount > i
                    or context not in (SelectContext.TO_BENCH,
                                       SelectContext.SETUP_BENCH_POKEMON)):
                output.append(sorted_scores[i][0])

    return output
