import os
import sys
from collections import defaultdict

from cg.api import AreaType, CardType, Log, LogType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class

"""
Alakazam Deck
Advanced Level
This deck focuses on Alakazam's Powerful Hand attack, scaling damage with hand size to take Prize cards.
"""

# Load deck.csv in the dataset
file_path = "deck.csv"
if not os.path.exists(file_path):
    file_path = "/kaggle_simulations/agent/" + file_path
with open(file_path, "r") as file:
    csv = file.read().split("\n")
my_deck = []
for i in range(60):
    my_deck.append(int(csv[i]))

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}

# Decklist
Abra = 741  # ×4
Kadabra = 742  # ×4
Alakazam = 743  # ×4
Dunsparce = 305  # ×4
Dudunsparce = 66  # ×4
Fezandipiti_ex = 140  # ×1
Kichikigisu_ex = Fezandipiti_ex  # キチキギスex — never play vs opponent's ケーシィ/ユンゲラー/フーディン
Rare_Candy = 1079  # ×4
Enhanced_Hammer = 1081  # ×4
Buddy_Buddy_Poffin = 1086  # ×4
Poke_Pad = 1152  # ×4
Battle_Cage = 1264  # ×4
Hilda = 1225  # ×4 (トウコ)
Dawn = 1231  # ×4
Boss_Orders = 1182  # ×2
Team_Rocket_Watchtower = 1256  # ×2
Basic_Psychic_Energy = 5  # ×3
Telepath_Psychic_Energy = 19  # ×4
Enriching_Energy = 13  # ×1
Sacred_Ash = 1129  # ×1

Mist_Energy = 11
Rock_Fighting_Energy = 20
Legacy_Energy = 12
Dreepy = 119
Drakloak = 120
Dragapult_ex = 121
Budew = 235  # スボミー（ドラパルト初動ブロッカー）
DRAGAPULT_LINE = {Dreepy, Drakloak, Dragapult_ex}
DRAGAPULT_MARKERS = DRAGAPULT_LINE | {Budew}

Iono_Kilowattrel = 271  # フラッシングドロー持ち — KOでIonoのドロー妨害

Powerful_Hand = 1072
Super_Psy_Bolt = 1071
Abra_Teleport = 1070
KADABRA_ATTACK_DAMAGE = 30

# Remaining deck at or below this count is treated as deck-out risk territory.
DECKOUT_RISK_THRESHOLD = 8

PSYCHIC_ATTACK_ENERGIES = {Basic_Psychic_Energy, Telepath_Psychic_Energy}
PSYCHIC_LINE = {Abra, Kadabra, Alakazam}
DUNSPARCE_LINE = {Dunsparce, Dudunsparce}
PSYCHIC_DRAW = {Kadabra: 2, Alakazam: 3}

HAMMER_TARGET_ENERGIES = {Mist_Energy, Rock_Fighting_Energy, Telepath_Psychic_Energy}

UNNECESSARY = -10000000

# Game-open active: Abra > Dunsparce > Fezandipiti
SETUP_ACTIVE_START_SCORES = {
    Abra: 30000,
    Dunsparce: 20000,
    Fezandipiti_ex: 10000,
}

pre_turn_log: list[Log] = []
current_turn_log: list[Log] = []
card_counts: defaultdict[int, int] = defaultdict(int)
serial_set: set[int] = set()
# Soft Rule-Score Distillation 用の非破壊な計測口。
# agent() の返り値・既存挙動は変えず、直近決定の全 option score と選択結果を公開する。
last_option_scores: list[float] = []
last_option_output: list[int] = []


def has_blocking_energy(pokemon: Pokemon) -> bool:
    for card in pokemon.energyCards:
        if card.id == Mist_Energy or card.id == Rock_Fighting_Energy:
            return True
    return False


def has_hammer_target_energy(pokemon: Pokemon | None) -> bool:
    if pokemon is None:
        return False
    return any(e.id in HAMMER_TARGET_ENERGIES for e in pokemon.energyCards)


def opponent_has_hammer_target(op_state) -> bool:
    for pokemon in op_state.active + op_state.bench:
        if pokemon is not None and has_hammer_target_energy(pokemon):
            return True
    return False


def pokemon_has_energy(pokemon: Pokemon) -> bool:
    return len(pokemon.energyCards) > 0 or len(pokemon.energies) > 0


def prize_count(pokemon: Pokemon, is_attack_damage: bool) -> int:
    data = card_table[pokemon.id]
    count = 3 if data.megaEx else 2 if data.ex else 1
    if is_attack_damage:
        for card in pokemon.energyCards:
            if card.id == Legacy_Energy:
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
    score += pokemon.hp
    return score


def hand_power_damage(hand_size: int) -> int:
    return hand_size * 20


def min_hand_for_ko(hp: int) -> int:
    if hp <= 0:
        return 0
    return (hp + 19) // 20


def add_card_count(card: Card | Pokemon | None, my_index: int):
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
    if state.looking is not None:
        for card in state.looking:
            add_card_count(card, my_index)
    add_card_count(obs.select.effect, my_index)


def get_card(obs: Observation, area: AreaType, index: int, player_index: int) -> Pokemon | Card | None:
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


def psy_line_count(field_counts: defaultdict[int, int]) -> int:
    return field_counts[Abra] + field_counts[Kadabra] + field_counts[Alakazam]


def psy_line_discard_count(my_state) -> int:
    return sum(1 for card in my_state.discard if card.id in PSYCHIC_LINE)


def sacred_ash_return_score(card_id: int) -> int:
    if card_id == Abra:
        return 100000
    if card_id == Alakazam:
        return 90000
    if card_id == Kadabra:
        return 80000
    if card_id == Dunsparce:
        return 70000
    if card_id == Dudunsparce:
        return 60000
    return -1


def has_psychic_energy(pokemon: Pokemon | None) -> bool:
    if pokemon is None:
        return False
    return any(e.id in PSYCHIC_ATTACK_ENERGIES for e in pokemon.energyCards)


def has_psychic_energy_on_line(my_state) -> bool:
    for p in my_state.active + my_state.bench:
        if p is None or p.id not in PSYCHIC_LINE:
            continue
        if has_psychic_energy(p):
            return True
    return False


def find_alakazam_attacker(my_state, active_pokemon: Pokemon | None) -> Pokemon | None:
    if active_pokemon is not None and active_pokemon.id == Alakazam:
        return active_pokemon
    for p in my_state.bench:
        if p.id == Alakazam:
            return p
    return None


def can_use_hand_power_on(pokemon: Pokemon | None, hand_size: int) -> bool:
    if pokemon is None or pokemon.id != Alakazam:
        return False
    return has_psychic_energy(pokemon) and hand_size > 0


def can_alakazam_attack_if_promoted(pokemon: Pokemon | None, hand_size: int) -> bool:
    if pokemon is None or pokemon.id != Alakazam:
        return False
    # appearThisTurn does NOT prevent attacking after promotion — only evolution is blocked.
    return can_use_hand_power_on(pokemon, hand_size)


def can_kadabra_attack(pokemon: Pokemon | None) -> bool:
    if pokemon is None or pokemon.id != Kadabra:
        return False
    if pokemon.appearThisTurn:
        return False
    return has_psychic_energy(pokemon)


def can_ko_budew_with_kadabra(pokemon: Pokemon | None, target: Pokemon | None) -> bool:
    if target is None or target.id != Budew:
        return False
    if not can_kadabra_attack(pokemon):
        return False
    return KADABRA_ATTACK_DAMAGE >= target.hp


def deck_prob_at_least_one(deck_counts: defaultdict[int, int], deck_left: int, card_ids: list[int]) -> float:
    if deck_left <= 0:
        return 0.0
    remaining = sum(max(0, deck_counts[cid]) for cid in card_ids)
    if remaining <= 0:
        return 0.0
    return min(1.0, remaining / deck_left)


def count_visible_dreepy(op_state) -> int:
    count = 0
    for p in op_state.active + op_state.bench:
        if p is not None and p.id == Dreepy:
            count += 1
    return count


def opponent_field_has(op_state, card_ids: set[int]) -> bool:
    for p in op_state.active + op_state.bench:
        if p is not None and p.id in card_ids:
            return True
    return False


def setup_active_start_score(card_id: int, vs_dragapult: bool) -> int:
    if vs_dragapult and card_id == Abra:
        return 100000
    if vs_dragapult and card_id == Kadabra:
        return 50000
    return SETUP_ACTIVE_START_SCORES.get(card_id, 1)


def saw_opponent_dragapult_marker(logs: list[Log], opp_index: int) -> bool:
    for log in logs:
        if log.playerIndex != opp_index:
            continue
        cid = log.cardId
        if cid is None:
            continue
        if cid in DRAGAPULT_MARKERS or cid == Team_Rocket_Watchtower:
            return True
    return False


def opponent_is_dragapult_like(
    op_state,
    stadium_id: int,
    op_active: Pokemon | None,
    opp_index: int,
    logs: list[Log],
) -> bool:
    if stadium_id == Team_Rocket_Watchtower:
        return True
    if count_visible_dreepy(op_state) >= 1:
        return True
    if opponent_field_has(op_state, DRAGAPULT_LINE):
        return True
    if op_active is not None and op_active.id == Budew:
        return True
    return saw_opponent_dragapult_marker(logs, opp_index)


def op_active_has_blocker(op_state) -> bool:
    if not op_state.active:
        return False
    active = op_state.active[0]
    if active is None:
        return False
    return has_blocking_energy(active)


def agent(obs_dict: dict) -> list[int]:
    global pre_turn_log, current_turn_log, last_option_scores, last_option_output

    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck

    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]

    if state.turn == 0:
        pre_turn_log.clear()
        current_turn_log.clear()
    else:
        for log in obs.logs:
            current_turn_log.append(log)
            if log.type == LogType.TURN_END:
                pre_turn_log = current_turn_log
                current_turn_log = []

    pre_ko = False
    for log in pre_turn_log:
        if log.type == LogType.MOVE_CARD:
            if (log.playerIndex == my_index
                and (log.fromArea == AreaType.BENCH or log.fromArea == AreaType.ACTIVE)
                and log.toArea == AreaType.DISCARD):
                pre_ko = True

    if select.deck is not None:
        set_card_counts(obs, my_index)
        for card in select.deck:
            card_counts[card.id] -= 1
    set_card_counts(obs, my_index)
    deck_counts = card_counts

    field_counts: defaultdict[int, int] = defaultdict(int)
    hand_counts: defaultdict[int, int] = defaultdict(int)
    full_hand_counts: defaultdict[int, int] = defaultdict(int)
    for card in my_state.hand:
        full_hand_counts[card.id] += 1

    active_pokemon: Pokemon | None = None
    can_evolve_abra = False
    bench_abra_evolvable = False
    can_evolve_kadabra = False
    can_evolve_dunsparce = False
    evolve_abra_count = 0
    energized_abra_on_field = False
    bench_attacker = False

    for card in my_state.active:
        if card is None:
            continue
        active_pokemon = card
        field_counts[card.id] += 1
        if card.id == Abra and has_psychic_energy(card):
            energized_abra_on_field = True
        if not card.appearThisTurn:
            if card.id == Abra:
                can_evolve_abra = True
                evolve_abra_count += 1
            elif card.id == Kadabra:
                can_evolve_kadabra = True
            elif card.id == Dunsparce:
                can_evolve_dunsparce = True

    for card in my_state.bench:
        field_counts[card.id] += 1
        if card.id == Abra and has_psychic_energy(card):
            energized_abra_on_field = True
        if card.id == Alakazam and has_psychic_energy(card):
            bench_attacker = True
        if not card.appearThisTurn:
            if card.id == Abra:
                can_evolve_abra = True
                bench_abra_evolvable = True
                evolve_abra_count += 1
            elif card.id == Kadabra:
                can_evolve_kadabra = True
            elif card.id == Dunsparce:
                can_evolve_dunsparce = True

    stadium_id = 0
    for card in state.stadium:
        stadium_id = card.id

    hand_size = my_state.handCount
    deck_left = my_state.deckCount
    no_draw = deck_left <= DECKOUT_RISK_THRESHOLD
    main_psy_count = psy_line_count(field_counts)
    op_active = op_state.active[0] if op_state.active else None
    my_prize_left = len(my_state.prize)
    opp_index = 1 - my_index
    opp_match_logs = pre_turn_log + current_turn_log
    vs_dragapult = opponent_is_dragapult_like(
        op_state, stadium_id, op_active, opp_index, opp_match_logs,
    )
    opponent_active_budew = op_active is not None and op_active.id == Budew
    budew_counter_mode = vs_dragapult and opponent_active_budew

    # True when opponent's Dragapult already has ≥2 energy (can attack this turn or next).
    dragapult_threat = any(
        p.id == Dragapult_ex and len(p.energies) >= 2
        for p in list(op_state.bench) + ([op_active] if op_active is not None else [])
    )
    # Budew active but Dragapult not yet a threat: stay patient, keep Abra in front.
    budew_no_dragapult_threat = budew_counter_mode and not dragapult_threat

    # Going second with active Abra that has no energy: attach energy to active Abra
    # so evolving Abra→Kadabra yields an energised Kadabra ready to attack.
    i_am_second = state.firstPlayer >= 0 and state.firstPlayer != my_index
    need_energy_active_abra_second = (
        i_am_second
        and active_pokemon is not None
        and active_pokemon.id == Abra
        and not has_psychic_energy(active_pokemon)
        and not state.energyAttached
        and not budew_counter_mode  # budew path handled separately
    )

    active_abra_can_evolve = (
        active_pokemon is not None
        and active_pokemon.id == Abra
        and not active_pokemon.appearThisTurn
        and full_hand_counts[Kadabra] > 0
    )
    active_abra_ready_for_kadabra_ko = (
        budew_counter_mode
        and active_abra_can_evolve
        and has_psychic_energy(active_pokemon)
        and not state.energyAttached
    )
    kadabra_on_active_ko_budew = can_ko_budew_with_kadabra(active_pokemon, op_active)
    plan_kadabra_ko_budew = budew_counter_mode and (
        kadabra_on_active_ko_budew or active_abra_ready_for_kadabra_ko
    )
    need_energy_active_abra_vs_budew = (
        budew_counter_mode
        and active_pokemon is not None
        and active_pokemon.id == Abra
        and not has_psychic_energy(active_pokemon)
        and not state.energyAttached
    )
    # Active Kadabra vs Budew: must attach energy even if bench Kadabra has none.
    need_energy_active_kadabra_vs_budew = (
        budew_counter_mode
        and active_pokemon is not None
        and active_pokemon.id == Kadabra
        and not has_psychic_energy(active_pokemon)
        and not state.energyAttached
    )
    need_abra_active_vs_budew = (
        budew_counter_mode
        and active_pokemon is not None
        and active_pokemon.id not in (Abra, Kadabra)
        and any(p.id == Abra for p in my_state.bench)
    )

    can_main_attack = False
    can_switch = False
    if context == SelectContext.MAIN:
        for o in select.option:
            if o.type == OptionType.RETREAT:
                can_switch = True
            elif o.type == OptionType.ATTACK and o.attackId == Powerful_Hand:
                can_main_attack = True

    alakazam_attacker = find_alakazam_attacker(my_state, active_pokemon)
    active_alakazam = active_pokemon is not None and active_pokemon.id == Alakazam
    alakazam_ready = can_use_hand_power_on(alakazam_attacker, hand_size)
    alakazam_active_ready = can_use_hand_power_on(active_pokemon if active_alakazam else None, hand_size)
    bench_alakazam_attack_ready = any(
        can_alakazam_attack_if_promoted(p, hand_size) for p in my_state.bench
    )
    alakazam_can_attack_this_turn = alakazam_active_ready or bench_alakazam_attack_ready
    fezandipiti_active = (
        active_pokemon is not None and active_pokemon.id == Fezandipiti_ex
    )

    def can_ko_active_at_hand_size(size: int, attacker: Pokemon | None = None) -> bool:
        atk = attacker
        if atk is None:
            atk = active_pokemon if active_alakazam else alakazam_attacker
        if op_active is None or has_blocking_energy(op_active):
            return False
        if not can_use_hand_power_on(atk, size):
            return False
        return hand_power_damage(size) >= op_active.hp

    def needed_hand_for_ko() -> int:
        if op_active is None or has_blocking_energy(op_active):
            return 0
        return min_hand_for_ko(op_active.hp)

    needed_hand = needed_hand_for_ko()

    def hand_change_blocks_ko(delta: int) -> bool:
        """True if changing hand by delta would prevent a planned KO this turn."""
        if needed_hand <= 0 or not alakazam_active_ready:
            return False
        return hand_size + delta < needed_hand

    def hand_change_enables_ko(delta: int, attacker: Pokemon | None = None) -> bool:
        if op_active is None or has_blocking_energy(op_active):
            return False
        atk = attacker or (active_pokemon if active_alakazam else alakazam_attacker)
        if atk is None:
            return False
        if not has_psychic_energy(atk) and delta >= 0:
            return False
        return can_ko_active_at_hand_size(hand_size + delta, atk)

    planning_ko = hand_change_enables_ko(0)

    def can_ko_without_more_draws() -> bool:
        """Active/bench Alakazam can already KO with the current hand size."""
        if needed_hand <= 0 or op_active is None or has_blocking_energy(op_active):
            return False
        atk = active_pokemon if active_alakazam else alakazam_attacker
        if atk is None or atk.id != Alakazam:
            return False
        return can_use_hand_power_on(atk, hand_size) and hand_size >= needed_hand

    def avoid_deck_thinning(_cards_from_deck: int = 1) -> bool:
        """Skip draws/searches only when KO is ready and deck is at/below the risk threshold."""
        if not can_ko_without_more_draws():
            return False
        return deck_left <= DECKOUT_RISK_THRESHOLD

    def avoid_voluntary_draw(draw_count: int) -> bool:
        return avoid_deck_thinning(draw_count)

    # Multi-action lookahead: Boss's Orders target (bench only)
    plan_boss_target = -1
    can_use_boss = False
    plan_win_this_turn = False

    def can_ko_hp_at_hand(hp: int, size: int) -> bool:
        return hp > 0 and size >= min_hand_for_ko(hp)

    def boss_bench_priority(pokemon: Pokemon) -> int:
        prizes = prize_count(pokemon, True)
        has_e = pokemon_has_energy(pokemon)
        if has_e and prizes >= 3:
            return 500000
        if has_e and prizes >= 2:
            return 400000
        if prizes >= 2:
            return 300000
        if has_e:
            return 100000
        return -1

    if op_active is not None and planning_ko:
        active_prize = prize_count(op_active, True)
        if my_prize_left <= active_prize:
            plan_win_this_turn = True

        atk = active_pokemon if active_alakazam else alakazam_attacker
        alakazam_ready = (
            atk is not None
            and atk.id == Alakazam
            and can_use_hand_power_on(atk, hand_size)
        )
        skip_boss_for_active = (
            alakazam_ready
            and not has_blocking_energy(op_active)
            and active_prize >= 2
            and can_ko_hp_at_hand(op_active.hp, hand_size)
        )
        if alakazam_ready and not skip_boss_for_active:
            best_bench = -1
            best_bench_score = -1
            for i, pokemon in enumerate(op_state.bench):
                if pokemon is None:
                    continue
                if has_blocking_energy(pokemon) and full_hand_counts[Enhanced_Hammer] == 0:
                    continue
                if not can_ko_hp_at_hand(pokemon.hp, hand_size):
                    continue
                sc = boss_bench_priority(pokemon)
                if sc > best_bench_score:
                    best_bench_score = sc
                    best_bench = i
            if best_bench >= 0:
                plan_boss_target = best_bench
                can_use_boss = True

    # Early game: telepath in hand → attach to active Abra before other lines
    telepath_in_hand = full_hand_counts[Telepath_Psychic_Energy] > 0
    active_abra_needs_telepath = (
        active_pokemon is not None
        and active_pokemon.id == Abra
        and telepath_in_hand
        and not has_psychic_energy(active_pokemon)
    )
    # Attach Telepath to active Abra first only when Abra is active and has no energy yet.
    # In all other cases Poffin should come before energy attachment.
    want_telepath_before_poffin = active_abra_needs_telepath

    active_abra_with_energy = (
        active_pokemon is not None
        and active_pokemon.id == Abra
        and has_psychic_energy(active_pokemon)
    )
    psychic_energy_in_hand = (
        full_hand_counts[Telepath_Psychic_Energy]
        + full_hand_counts[Basic_Psychic_Energy]
    ) >= 1

    def budew_psy_answer_ready() -> bool:
        if not budew_counter_mode:
            return False
        if field_counts[Abra] + field_counts[Kadabra] >= 1:
            return True
        if (
            active_pokemon is not None
            and active_pokemon.id == Abra
            and has_psychic_energy(active_pokemon)
            and full_hand_counts[Kadabra] >= 1
        ):
            return True
        return (
            full_hand_counts[Abra] >= 1
            and full_hand_counts[Kadabra] >= 1
            and psychic_energy_in_hand
        )

    # Suppress Poffin only when Telepath is in hand AND active Abra has no energy yet.
    # Basic Psychic Energy alone is not enough reason to delay Poffin.
    prioritize_active_abra_early = (
        vs_dragapult
        and state.turn <= 3
        and not alakazam_can_attack_this_turn
        and not active_abra_with_energy
        and telepath_in_hand
        and (full_hand_counts[Abra] >= 1 or field_counts[Abra] >= 1)
    )
    need_abra_on_active_early = (
        prioritize_active_abra_early
        and active_pokemon is not None
        and active_pokemon.id not in (Abra, Kadabra)
        and field_counts[Abra] >= 1
    )

    # Active Abra as Rare Candy target: needs energy before bench Abra.
    active_abra_for_candy = (
        active_pokemon is not None
        and active_pokemon.id == Abra
        and not active_pokemon.appearThisTurn
        and full_hand_counts[Rare_Candy] >= 1
        and full_hand_counts[Alakazam] >= 1
        and not has_psychic_energy(active_pokemon)
    )

    trapped_fezandipiti = (
        active_pokemon is not None
        and active_pokemon.id == Fezandipiti_ex
        and not can_switch
        and bench_attacker
    )

    can_evolve_dunsparce_now = (
        can_evolve_dunsparce
        and full_hand_counts[Dudunsparce] > 0
    )

    active_kadabra_can_evolve = (
        active_pokemon is not None
        and active_pokemon.id == Kadabra
        and not active_pokemon.appearThisTurn
        and full_hand_counts[Alakazam] > 0
    )
    kadabra_pivot_to_dunsparce = (
        active_pokemon is not None
        and active_pokemon.id == Kadabra
        and not active_kadabra_can_evolve
        and field_counts[Dunsparce] >= 1
        and not budew_counter_mode
    )
    need_kadabra_retreat = (
        kadabra_pivot_to_dunsparce
        and not can_switch
        and not state.retreated
    )

    def retreat_after_one_energy(pokemon: Pokemon | None) -> bool:
        if pokemon is None:
            return False
        return len(pokemon.energies) + 1 >= card_table[pokemon.id].retreatCost

    # Active Dunsparce cannot evolve; attach energy to retreat, then attack with benched Alakazam.
    trapped_dunsparce = (
        active_pokemon is not None
        and active_pokemon.id == Dunsparce
        and bench_attacker
        and not can_switch
        and not state.retreated
        and not can_evolve_dunsparce_now
        and retreat_after_one_energy(active_pokemon)
        and not state.energyAttached
    )

    need_retreat_for_alakazam = trapped_fezandipiti or trapped_dunsparce

    def hand_gain_available_this_turn() -> bool:
        """Whether any currently available action can still increase hand size this turn."""
        if context != SelectContext.MAIN:
            return False
        for o in select.option:
            if o.type == OptionType.ABILITY:
                pokemon = get_card(obs, o.area, o.index, my_index)
                if isinstance(pokemon, Pokemon):
                    if pokemon.id == Dudunsparce:
                        if not avoid_voluntary_draw(3):
                            return True
                    if pokemon.id in PSYCHIC_DRAW:
                        if not avoid_voluntary_draw(PSYCHIC_DRAW[pokemon.id]):
                            return True
                    if pokemon.id == Fezandipiti_ex and pre_ko:
                        if not avoid_voluntary_draw(2):
                            return True
            elif o.type == OptionType.EVOLVE:
                evolve_card = get_card(obs, AreaType.HAND, o.index, my_index)
                if evolve_card is not None and evolve_card.id in PSYCHIC_DRAW:
                    if not avoid_voluntary_draw(PSYCHIC_DRAW[evolve_card.id]):
                        return True
            elif o.type == OptionType.ATTACH:
                card = get_card(obs, AreaType.HAND, o.index, my_index)
                if card is not None and card.id == Enriching_Energy:
                    if not avoid_voluntary_draw(4):
                        return True
        return False

    prefer_dunsparce_to_active = (
        not alakazam_can_attack_this_turn
        and field_counts[Dunsparce] >= 1
        and not budew_counter_mode
        and not prioritize_active_abra_early
    )
    early_game = state.turn <= 2
    has_hilda_and_dawn = full_hand_counts[Hilda] >= 1 and full_hand_counts[Dawn] >= 1
    energy_in_hand = (
        full_hand_counts[Basic_Psychic_Energy]
        + full_hand_counts[Telepath_Psychic_Energy]
        + full_hand_counts[Enriching_Energy]
    ) > 0

    def prefer_hilda_support() -> bool:
        """Hilda over Dawn: early game always; mid+ when hand has no energy."""
        if full_hand_counts[Hilda] == 0:
            return False
        if not has_hilda_and_dawn:
            return True
        if early_game:
            return True
        return not energy_in_hand

    def prefer_dawn_support() -> bool:
        """Dawn over Hilda: mid+ when hand still has energy."""
        if full_hand_counts[Dawn] == 0:
            return False
        if not has_hilda_and_dawn:
            return True
        if early_game:
            return False
        return energy_in_hand

    need_alakazam_energy = (
        not state.energyAttached
        and alakazam_attacker is not None
        and not has_psychic_energy(alakazam_attacker)
    )
    bench_kadabra_without_energy = any(
        p.id == Kadabra and len(p.energyCards) == 0 for p in my_state.bench
    )

    def prob_key_cards() -> float:
        return deck_prob_at_least_one(
            deck_counts, deck_left,
            [Abra, Kadabra, Alakazam, Telepath_Psychic_Energy, Basic_Psychic_Energy],
        )

    def attach_score(attach_id: int, pokemon: Pokemon, active: bool) -> int:
        if attach_id == Enriching_Energy and avoid_voluntary_draw(4):
            return -1

        # Fezandipiti: energy only when must retreat from active
        if pokemon.id == Fezandipiti_ex:
            if not trapped_fezandipiti:
                return -1
            if attach_id == Basic_Psychic_Energy:
                return 35000
            if attach_id == Telepath_Psychic_Energy:
                return 32000
            if attach_id == Enriching_Energy:
                return 30000
            return -1

        # Dudunsparce line: Rich energy only; defer if Alakazam needs energy this turn
        if pokemon.id == Dunsparce:
            if trapped_dunsparce and active:
                if attach_id == Basic_Psychic_Energy:
                    return 48000
                if attach_id == Telepath_Psychic_Energy:
                    return 46000
                if attach_id == Enriching_Energy:
                    return 44000
                return 40000
            if attach_id in PSYCHIC_ATTACK_ENERGIES:
                return -1
            if attach_id == Enriching_Energy:
                if not has_psychic_energy_on_line(my_state):
                    return -1
                if need_alakazam_energy:
                    return 5000
                return 32000
            return -1

        if pokemon.id == Dudunsparce:
            if attach_id in PSYCHIC_ATTACK_ENERGIES:
                return -1
            if attach_id == Enriching_Energy:
                if not has_psychic_energy_on_line(my_state):
                    return -1
                if need_alakazam_energy:
                    return 5000
                return 32000
            return -1

        if pokemon.id not in PSYCHIC_LINE:
            return -1

        if attach_id == Enriching_Energy:
            return -1

        if active and pokemon.id == Kadabra and need_kadabra_retreat:
            if attach_id == Basic_Psychic_Energy:
                return 47000
            if attach_id == Telepath_Psychic_Energy:
                return 45000
            return 40000

        if need_energy_active_abra_vs_budew and active and pokemon.id == Abra:
            if attach_id == Telepath_Psychic_Energy:
                return 62000
            if attach_id == Basic_Psychic_Energy:
                return 60000
            return -1

        # Active Kadabra vs Budew: bypass the bench-first rule so we can attack Budew this turn.
        if need_energy_active_kadabra_vs_budew and active and pokemon.id == Kadabra:
            if attach_id == Telepath_Psychic_Energy:
                return 62000
            if attach_id == Basic_Psychic_Energy:
                return 60000
            return -1

        # Active Abra is the Rare Candy → Alakazam target: energy goes here first.
        if active_abra_for_candy and active and pokemon.id == Abra:
            if attach_id == Telepath_Psychic_Energy:
                return 75000
            if attach_id == Basic_Psychic_Energy:
                return 73000
            return -1

        if prioritize_active_abra_early and active and pokemon.id == Abra:
            if attach_id == Telepath_Psychic_Energy:
                return 64000
            if attach_id == Basic_Psychic_Energy:
                return 62000
            return -1

        # Going second: active Abra gets energy first so evolving to Kadabra yields
        # an energised attacker right away.
        if need_energy_active_abra_second and active and pokemon.id == Abra:
            if attach_id == Telepath_Psychic_Energy:
                return 62000
            if attach_id == Basic_Psychic_Energy:
                return 60000
            return -1

        # Prefer attaching to bench Kadabra before active Kadabra.
        if pokemon.id == Kadabra:
            if active and bench_kadabra_without_energy and not need_kadabra_retreat:
                return -1
            if not active:
                base_kadabra = 42000 if attach_id == Telepath_Psychic_Energy else 38000
                if len(pokemon.energyCards) >= 1:
                    return -1
                return base_kadabra

        # Alakazam only needs 1 psychic energy to use Powerful Hand; cap at 1 for active too.
        if pokemon.id == Alakazam and len(pokemon.energyCards) >= 1:
            return -1
        # Bench Abra: attach at most one energy each.
        if not active and len(pokemon.energyCards) >= 1:
            return -1

        if attach_id == Basic_Psychic_Energy:
            # Alakazam has 0 energy here (guaranteed by earlier cap check).
            # Attaching enables Powerful Hand attack this turn → highest priority.
            if pokemon.id == Alakazam:
                return 95000 if active else 88000
            # All other targets: defer to end of turn (below supporters/evolution/poke_pad).
            return 10000
        if attach_id == Telepath_Psychic_Energy:
            base = 40000
        else:
            return -1

        if active and pokemon.id == Alakazam:
            base += 20000
        elif pokemon.id == Alakazam:
            base += 5000
        elif pokemon.id == Kadabra:
            base += 3000
        elif pokemon.id == Abra:
            base += 2000

        if not alakazam_can_attack_this_turn:
            if not active and pokemon.id == Abra:
                base += 28000
            elif not active and pokemon.id == Kadabra:
                base += 25000
            elif active and pokemon.id in (Abra, Kadabra) and not active_abra_needs_telepath:
                base -= 20000

        active_alakazam_on_field = (
            active_pokemon is not None and active_pokemon.id == Alakazam
        )
        if (
            not active
            and active_alakazam_on_field
            and not has_psychic_energy(active_pokemon)
        ):
            base -= 25000
        if state.turn == 1 and pokemon.id == Abra and attach_id == Telepath_Psychic_Energy:
            base += 8000
        if active_abra_needs_telepath and pokemon.id == Abra and active:
            if attach_id == Telepath_Psychic_Energy:
                return 90000
            return -1
        if need_alakazam_energy and pokemon.id == Alakazam and active:
            base += 10000
        elif need_alakazam_energy and pokemon.id == Alakazam:
            base += 3000
        if hand_change_enables_ko(-1, pokemon if pokemon.id == Alakazam else alakazam_attacker):
            base += 15000
        if active and can_main_attack and pokemon.id != Alakazam:
            base -= 3000
        return base

    def _poke_pad_evolution_target() -> tuple[int, bool]:
        """Return (target_card_id, can_play_this_turn) for the best evolution search target.
        Used when field_counts[Abra] > 2 (evolution mode).
        Returns (0, False) if no valid target."""
        skip = op_active is not None and op_active.id in (Dreepy, Budew)
        # ① Abra on field + Rare Candy in hand, NO Alakazam in hand → Alakazam
        if (field_counts[Abra] >= 1 and full_hand_counts[Rare_Candy] >= 1
                and full_hand_counts[Alakazam] == 0):
            return (Alakazam, can_evolve_abra or skip)
        # ② 2+ Abra on field + Kadabra in hand ≤ 1 → Kadabra
        if field_counts[Abra] >= 2 and full_hand_counts[Kadabra] <= 1:
            return (Kadabra, can_evolve_abra or skip)
        # ③ Active Dunsparce + no Dudunsparce in hand → Dudunsparce
        if (active_pokemon is not None and active_pokemon.id == Dunsparce
                and full_hand_counts[Dudunsparce] == 0):
            return (Dudunsparce, can_evolve_dunsparce or skip)
        # ④ 2+ Kadabra on field + Alakazam in hand ≤ 1 → Alakazam
        if field_counts[Kadabra] >= 2 and full_hand_counts[Alakazam] <= 1:
            return (Alakazam, can_evolve_kadabra or skip)
        # ⑤ Dunsparce on field → Dudunsparce
        if field_counts[Dunsparce] >= 1:
            return (Dudunsparce, can_evolve_dunsparce or skip)
        # ⑥ Abra on field + Rare Candy (even if Alakazam in hand) → Alakazam
        if field_counts[Abra] >= 1 and full_hand_counts[Rare_Candy] >= 1:
            return (Alakazam, can_evolve_abra or skip)
        return (0, False)

    def poke_pad_main_score() -> int:
        """Score for playing Poke Pad in MAIN context."""
        if field_counts[Abra] <= 2:
            if main_psy_count <= 2:
                if field_counts[Abra] >= 2:
                    has_abra_followup = (
                        full_hand_counts[Dawn] >= 1
                        or full_hand_counts[Hilda] >= 1
                        or full_hand_counts[Kadabra] >= 1
                        or (full_hand_counts[Rare_Candy] >= 1 and full_hand_counts[Alakazam] >= 1)
                        or (full_hand_counts[Dudunsparce] >= 1 and field_counts[Dunsparce] >= 1)
                    )
                    if not has_abra_followup:
                        return -1
                return 55000
            return 30000
        target, can_play = _poke_pad_evolution_target()
        if target == 0 or not can_play:
            return -1
        return 60000

    def poke_pad_search_score(card_id: int) -> int:
        """Score for each card during Poke Pad TO_HAND search selection."""
        if field_counts[Abra] <= 2:
            if card_id == Abra:
                if main_psy_count <= 2:
                    if field_counts[Abra] >= 2:
                        has_abra_followup = (
                            full_hand_counts[Dawn] >= 1
                            or full_hand_counts[Hilda] >= 1
                            or full_hand_counts[Kadabra] >= 1
                            or (full_hand_counts[Rare_Candy] >= 1 and full_hand_counts[Alakazam] >= 1)
                            or (full_hand_counts[Dudunsparce] >= 1 and field_counts[Dunsparce] >= 1)
                        )
                        if not has_abra_followup:
                            return -1
                    return 55000
                return 30000
            return 1000
        target, can_play = _poke_pad_evolution_target()
        if target == 0 or not can_play:
            return -1
        return 55000 if card_id == target else 1000

    def dawn_search_score(card_id: int) -> int:
        if vs_dragapult and card_id == Battle_Cage and stadium_id != Battle_Cage:
            # early game: below all evolution pieces; mid-game: top priority
            return 48000 if early_game else 63000
        if state.turn <= 3:
            # Turn 1 + first player's turn 2: Abra > Kadabra > Alakazam.
            # If all 4 Abra are already on the field, search Dunsparce instead.
            abra_saturated = field_counts[Abra] >= 4
            if card_id == Abra:
                return 1000 if abra_saturated else 55000
            if card_id == Dunsparce and abra_saturated:
                return 55000
            if card_id == Kadabra:
                return 52000
            if card_id == Alakazam:
                return 50000
            return 1000
        if card_id == Fezandipiti_ex:
            return 56000
        if card_id == Dunsparce:
            return 52000
        if card_id == Dudunsparce:
            return 54000
        if card_id == Alakazam:
            return 50000
        return 1000

    def hilda_evolution_score(card_id: int) -> int:
        abra_on_field_or_hand = field_counts[Abra] > 0 or full_hand_counts[Abra] > 0
        if card_id == Alakazam:
            # Rare Candy in hand → Alakazam is immediately useful (skip Kadabra stage).
            if full_hand_counts[Rare_Candy] >= 1:
                return 60000
            return 55000
        if card_id == Kadabra:
            if full_hand_counts[Rare_Candy] >= 1 and energized_abra_on_field:
                return 20000
            # Abra can evolve this turn and no Rare Candy → Kadabra is immediately playable.
            if can_evolve_abra and full_hand_counts[Rare_Candy] == 0:
                return 57000
            return 50000
        if card_id == Abra:
            return 45000
        if card_id == Dudunsparce:
            # No Abra on field/hand and no Rare Candy → bench with Dudunsparce instead.
            if not abra_on_field_or_hand and full_hand_counts[Rare_Candy] == 0:
                return 58000
            return 35000
        if card_id == Dunsparce:
            return 30000
        return 1000

    def hilda_energy_score(card_id: int) -> int:
        if card_id == Telepath_Psychic_Energy:
            if main_psy_count <= 2:
                return 55000
            if need_alakazam_energy:
                return 60000
            return 45000
        if card_id == Basic_Psychic_Energy:
            if main_psy_count >= 3:
                return 52000
            if need_alakazam_energy:
                return 58000
            return 40000
        if card_id == Enriching_Energy:
            if need_alakazam_energy:
                return 5000
            return 48000
        return 1000

    def hand_score(card_id: int, ignore_count: bool) -> int:
        score = 0
        if card_id == Abra:
            score = 20000
            if prioritize_active_abra_early:
                score = 52000
            elif not alakazam_can_attack_this_turn:
                score = 36000
        elif card_id == Kadabra:
            if can_evolve_abra:
                if full_hand_counts[Rare_Candy] >= 1 and energized_abra_on_field:
                    score = 15000
                else:
                    score = 28000
            else:
                score = 5000
            if not alakazam_can_attack_this_turn:
                score = max(score, 34000)
        elif card_id == Alakazam:
            if can_evolve_kadabra or can_evolve_abra:
                score = 30000
            else:
                score = 8000
        elif card_id == Dunsparce:
            if budew_psy_answer_ready():
                score = UNNECESSARY
            elif prioritize_active_abra_early:
                score = UNNECESSARY
            elif hand_change_blocks_ko(-1):
                score = UNNECESSARY
            elif deck_counts[Dunsparce] <= 0 and deck_prob_at_least_one(deck_counts, deck_left, [Dunsparce]) < 0.05:
                score = 5000
            else:
                score = 18000
        elif card_id == Dudunsparce:
            if hand_change_blocks_ko(-1):
                score = UNNECESSARY
            else:
                score = 19000
        elif card_id == Fezandipiti_ex:
            if len(op_state.prize) <= 5:
                score = 22000
            else:
                score = UNNECESSARY
        elif card_id == Buddy_Buddy_Poffin:
            if prioritize_active_abra_early:
                score = UNNECESSARY
            elif avoid_deck_thinning(2):
                score = UNNECESSARY
            elif want_telepath_before_poffin:
                score = UNNECESSARY
            elif hand_change_blocks_ko(-1):
                score = UNNECESSARY
            elif no_draw and deck_counts[Abra] <= 0:
                score = UNNECESSARY
            elif main_psy_count <= 2:
                if deck_counts[Abra] > 0 or prob_key_cards() > 0.15:
                    score = 38000
                else:
                    score = 8000
            elif deck_counts[Dunsparce] > 0:
                score = 36000
            else:
                score = 15000
        elif card_id == Poke_Pad:
            if prioritize_active_abra_early:
                score = UNNECESSARY
            elif avoid_deck_thinning(2):
                score = UNNECESSARY
            elif hand_change_blocks_ko(-1):
                score = UNNECESSARY
            elif no_draw:
                score = 5000
            else:
                score = poke_pad_main_score()
        elif card_id == Rare_Candy:
            if can_evolve_abra and full_hand_counts[Alakazam] >= 1:
                # Alakazam in hand: always prefer Rare Candy → skip Kadabra stage.
                score = 55000
            elif can_evolve_abra:
                score = 20000
            else:
                score = 3000
        elif card_id == Enhanced_Hammer:
            if opponent_has_hammer_target(op_state):
                score = 58000
            else:
                score = -1
        elif card_id == Hilda:
            if prioritize_active_abra_early:
                score = UNNECESSARY
            elif avoid_deck_thinning(3):
                score = UNNECESSARY
            elif no_draw:
                score = -1
            elif prefer_hilda_support():
                score = 48000
            elif has_hilda_and_dawn:
                score = 32000
            elif not ignore_count or full_hand_counts[Hilda] > 0:
                score = 42000
        elif card_id == Dawn:
            if prioritize_active_abra_early:
                score = UNNECESSARY
            elif avoid_deck_thinning(1):
                score = UNNECESSARY
            elif no_draw:
                score = -1
            elif prefer_dawn_support():
                score = 48000
            elif has_hilda_and_dawn:
                score = 32000
            elif not ignore_count:
                score = 38000
        elif card_id == Battle_Cage:
            if vs_dragapult and stadium_id != Battle_Cage:
                # T1-T3: keep it but don't search for it yet; mid-game: actively seek it
                score = 30000 if prioritize_active_abra_early else 55000
            elif (
                prioritize_active_abra_early
                and count_visible_dreepy(op_state) == 0
                and stadium_id != Team_Rocket_Watchtower
            ):
                score = UNNECESSARY
            elif count_visible_dreepy(op_state) >= 1 or stadium_id == Team_Rocket_Watchtower:
                score = 50000
            elif hand_change_blocks_ko(-1):
                score = UNNECESSARY
            else:
                score = 25000
        elif card_id == Boss_Orders:
            if can_use_boss and plan_boss_target >= 0:
                score = 70000
            else:
                score = -1
        elif card_id == Sacred_Ash:
            if psy_line_discard_count(my_state) < 2:
                score = -1
            elif hand_change_blocks_ko(-1):
                score = UNNECESSARY
            else:
                score = 50000 + psy_line_discard_count(my_state) * 1500
        elif card_id in (Telepath_Psychic_Energy, Basic_Psychic_Energy, Enriching_Energy):
            max_attach = -10000
            for pokemon in my_state.active + my_state.bench:
                if pokemon is None:
                    continue
                max_attach = max(max_attach, attach_score(card_id, pokemon, pokemon in my_state.active))
            score = max_attach
            if card_id == Telepath_Psychic_Energy and want_telepath_before_poffin:
                score += 15000
            if prioritize_active_abra_early and card_id in (
                Telepath_Psychic_Energy, Basic_Psychic_Energy,
            ):
                score += 12000

        if not ignore_count and hand_counts[card_id] > 0:
            if card_id == Kadabra and hand_counts[card_id] < evolve_abra_count:
                score -= 10
            elif card_id == Abra:
                score -= 100
            else:
                score -= 100000
        return score

    use_support = 0
    if context == SelectContext.MAIN and not state.supporterPlayed:
        support_score = 0
        for o in select.option:
            if o.type == OptionType.PLAY:
                card = get_card(obs, AreaType.HAND, o.index, my_index)
                if card_table[card.id].cardType == CardType.SUPPORTER:
                    sc = hand_score(card.id, True)
                    if support_score < sc:
                        support_score = sc
                        use_support = card.id

    hand_scores = []
    support_count = 0
    for card in my_state.hand:
        sc = hand_score(card.id, False)
        hand_scores.append(sc)
        hand_counts[card.id] += 1
        if card_table[card.id].cardType == CardType.SUPPORTER and card.id != Boss_Orders:
            support_count += 1

    effect_card_id = 0 if select.effect is None else select.effect.id
    context_card_id = 0 if select.contextCard is None else select.contextCard.id

    def plan_action_value(o) -> int:
        """Approximate how much this action advances a same-turn Powerful Hand KO."""
        if context != SelectContext.MAIN:
            return 0

        current_ready = alakazam_active_ready
        future_hand = hand_size
        future_ready = current_ready
        future_active = active_alakazam
        bonus = 0

        if o.type == OptionType.ATTACK and o.attackId == Powerful_Hand:
            if planning_ko:
                return 120000
            return 0
        if o.type == OptionType.ATTACK and plan_kadabra_ko_budew:
            if o.attackId == Super_Psy_Bolt and kadabra_on_active_ko_budew:
                return 125000
            return 0

        if o.type == OptionType.RETREAT:
            if need_abra_on_active_early and can_switch:
                return 96500
            if need_abra_active_vs_budew and can_switch:
                return 97000
            if fezandipiti_active and can_switch:
                return 98000
            if kadabra_pivot_to_dunsparce and can_switch:
                return 96000
            if need_retreat_for_alakazam:
                return 95000

        if o.type == OptionType.ATTACH:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if card is None or pokemon is None:
                return 0
            future_hand -= 1
            if trapped_dunsparce and pokemon.id == Dunsparce:
                bonus += 75000
                future_active = False
            if need_kadabra_retreat and pokemon.id == Kadabra:
                bonus += 70000
                future_active = False
            if pokemon.id == Alakazam and card.id in PSYCHIC_ATTACK_ENERGIES:
                future_ready = True
                if o.inPlayArea == AreaType.ACTIVE:
                    future_active = True
            if card.id == Enriching_Energy:
                future_hand += 4
        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            if card is None:
                return 0
            future_hand -= 1
            if card.id == Boss_Orders and can_use_boss and plan_boss_target >= 0:
                bonus += 18000
            elif card.id == Enhanced_Hammer and opponent_has_hammer_target(op_state):
                bonus += 30000
            elif card.id == Rare_Candy and energized_abra_on_field:
                future_hand += 3
                future_ready = future_ready or active_alakazam
                bonus += 35000
            elif card.id == Telepath_Psychic_Energy:
                bonus += 25000
            elif card.id == Buddy_Buddy_Poffin and want_telepath_before_poffin:
                bonus -= 60000
        elif o.type == OptionType.EVOLVE:
            evolve_card = get_card(obs, AreaType.HAND, o.index, my_index)
            target = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if evolve_card is None or target is None:
                return 0
            future_hand -= 1
            future_hand += PSYCHIC_DRAW.get(evolve_card.id, 0)
            if evolve_card.id == Alakazam:
                if has_psychic_energy(target):
                    future_ready = True
                if o.inPlayArea == AreaType.ACTIVE:
                    future_active = True
                bonus += 40000
            elif (
                evolve_card.id == Kadabra
                and target.id == Abra
                and o.inPlayArea == AreaType.ACTIVE
                and budew_counter_mode
                and has_psychic_energy(target)
            ):
                bonus += 90000
            elif evolve_card.id == Kadabra and target.id == Abra:
                # Ensure Kadabra evolution beats Enriching Energy bonus on Dunsparce.
                bonus += 10000
        elif o.type == OptionType.ABILITY:
            pokemon = get_card(obs, o.area, o.index, my_index)
            if isinstance(pokemon, Pokemon) and pokemon.id == Dudunsparce:
                if avoid_voluntary_draw(3):
                    bonus -= 80000
                else:
                    future_hand += 3
                    bonus += 15000
            elif isinstance(pokemon, Pokemon) and pokemon.id in PSYCHIC_DRAW:
                draw_n = PSYCHIC_DRAW[pokemon.id]
                if avoid_voluntary_draw(draw_n):
                    bonus -= 80000
                else:
                    future_hand += draw_n
                    bonus += 12000
        else:
            return 0

        if op_active is None:
            return bonus
        if has_blocking_energy(op_active) and not (o.type == OptionType.PLAY and get_card(obs, AreaType.HAND, o.index, my_index).id == Enhanced_Hammer):
            return bonus

        if future_ready and future_active and future_hand >= needed_hand and needed_hand > 0:
            return bonus + 80000
        if needed_hand > 0 and future_hand >= needed_hand and future_ready:
            return bonus + 45000
        if current_ready and future_hand < needed_hand:
            return bonus - 50000
        return bonus

    def turn_action_bonus(o) -> int:
        return plan_action_value(o)

    scores = []
    for o in select.option:
        score = 0
        if o.type == OptionType.NUMBER:
            score = o.number
        elif o.type == OptionType.YES:
            score = -1 if context == SelectContext.IS_FIRST else 1
        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card is not None:
                energy_count = len(card.energies) if isinstance(card, Pokemon) else 0
                hp = card.hp if isinstance(card, Pokemon) else 0
                if context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE, SelectContext.SETUP_ACTIVE_POKEMON):
                    if o.playerIndex == my_index:
                        # Detect promotion after Dudunsparce retreated via its ability
                        after_dudunsparce_retreat = (
                            context == SelectContext.TO_ACTIVE
                            and state.retreated
                            and field_counts[Dudunsparce] >= 1
                        )
                        if context == SelectContext.SETUP_ACTIVE_POKEMON:
                            score = setup_active_start_score(card.id, vs_dragapult)
                        elif card.id == Alakazam:
                            if kadabra_pivot_to_dunsparce:
                                score += 8000
                            elif can_alakazam_attack_if_promoted(card, hand_size):
                                score += 92000 + energy_count * 1000
                            else:
                                score += 50000 + energy_count * 1000
                        elif card.id == Kadabra:
                            if budew_counter_mode and dragapult_threat:
                                score += 85000 + energy_count * 1000
                            elif after_dudunsparce_retreat and not card.appearThisTurn and full_hand_counts[Alakazam] >= 1:
                                # ③ After Dudunsparce retreat: Kadabra can evolve to attack → priority 3
                                score += 84000 + energy_count * 1000
                            elif full_hand_counts[Alakazam] >= 1 and energy_count >= 1:
                                score += 75000 + energy_count * 1000
                            elif full_hand_counts[Alakazam] >= 1:
                                score += 45000 + energy_count * 1000
                            else:
                                score += 35000 + energy_count * 1000
                        elif card.id == Abra:
                            if need_abra_active_vs_budew or need_abra_on_active_early:
                                score += 95000 + energy_count * 1000
                            elif after_dudunsparce_retreat and not card.appearThisTurn and full_hand_counts[Rare_Candy] >= 1 and full_hand_counts[Alakazam] >= 1:
                                # ② After Dudunsparce retreat: Abra can evolve via Rare Candy → priority 2
                                score += 88000 + energy_count * 1000
                            elif budew_no_dragapult_threat:
                                score += 65000 + energy_count * 1000
                            elif budew_counter_mode and active_pokemon is not None and active_pokemon.id in (Abra, Kadabra):
                                score -= 40000
                            else:
                                score += (25000 if energy_count >= 1 else 5000) + energy_count * 500
                        elif card.id == Dudunsparce:
                            if after_dudunsparce_retreat:
                                # ④ After Dudunsparce retreat: next Dudunsparce is priority 4
                                score += 80000
                            else:
                                score += 30000 if stadium_id != Team_Rocket_Watchtower else 5000
                        elif card.id == Dunsparce:
                            if kadabra_pivot_to_dunsparce or prefer_dunsparce_to_active:
                                score += 88000
                            elif after_dudunsparce_retreat:
                                # ⑤ After Dudunsparce retreat: Dunsparce is priority 5
                                score += 76000
                            elif full_hand_counts[Dudunsparce] >= 1:
                                score += 25000
                            else:
                                score += 15000
                        elif card.id == Fezandipiti_ex:
                            score -= 50000
                    else:
                        # Boss's Orders: pick bench target by prize/energy priority
                        if effect_card_id == Boss_Orders:
                            if has_blocking_energy(card) and full_hand_counts[Enhanced_Hammer] == 0:
                                score = -1
                            else:
                                score = boss_bench_priority(card)
                                if o.index == plan_boss_target:
                                    score += 50000
                        elif has_blocking_energy(card) and hand_counts[Enhanced_Hammer] == 0:
                            score = -1
                        else:
                            score = pokemon_score(card, True)
                            p = prize_count(card, True)
                            if planning_ko and my_prize_left <= p:
                                score += 200000
                            if o.index == plan_boss_target:
                                score += 50000
                elif context == SelectContext.SETUP_BENCH_POKEMON:
                    if card.id == Abra:
                        score = 100 if not alakazam_can_attack_this_turn else 3
                    elif card.id == Kadabra and not alakazam_can_attack_this_turn:
                        score = 80
                    else:
                        score = 1
                elif context == SelectContext.TO_BENCH or context == SelectContext.TO_HAND:
                    # Telepath Psychic Energy: only Basic Psychic Pokémon (Abra in this deck)
                    if context_card_id == Telepath_Psychic_Energy or (
                        effect_card_id == Telepath_Psychic_Energy
                    ):
                        if card.id == Abra:
                            score = 100000
                        else:
                            score = -1
                    elif effect_card_id == Poke_Pad:
                        score = poke_pad_search_score(card.id)
                    elif effect_card_id == Hilda:
                        if card_table[card.id].cardType in (
                            CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY,
                        ):
                            score = hilda_energy_score(card.id)
                        else:
                            score = hilda_evolution_score(card.id)
                    elif effect_card_id == Dawn:
                        score = dawn_search_score(card.id)
                    elif effect_card_id == Buddy_Buddy_Poffin:
                        if main_psy_count <= 2 and card.id == Abra:
                            score = 50000
                        elif main_psy_count >= 3 and card.id == Dunsparce:
                            score = 48000
                        else:
                            score = hand_score(card.id, False)
                    elif effect_card_id == Sacred_Ash and o.area == AreaType.DISCARD:
                        score = sacred_ash_return_score(card.id)
                    else:
                        score = hand_score(card.id, False)
                elif context == SelectContext.TO_DECK:
                    if effect_card_id == Sacred_Ash:
                        score = sacred_ash_return_score(card.id)
                    else:
                        score = hand_score(card.id, False)
                elif context == SelectContext.DISCARD:
                    score = -hand_score(card.id, False)
                elif context == SelectContext.ATTACH_FROM:
                    score = attach_score(context_card_id, card, o.area == AreaType.ACTIVE)
        elif o.type == OptionType.ENERGY_CARD or o.type == OptionType.ENERGY:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if o.playerIndex != my_index and effect_card_id == Enhanced_Hammer:
                score = 100000 if card is not None and card.id in HAMMER_TARGET_ENERGIES else -1
        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            card_score = hand_scores[o.index]
            if card_table[card.id].cardType == CardType.POKEMON:
                if (
                    budew_counter_mode
                    and card.id == Abra
                    and active_pokemon is not None
                    and active_pokemon.id in (Abra, Kadabra)
                ):
                    score = -1
                elif (
                    card.id == Kichikigisu_ex
                    and any(p is not None and p.id in PSYCHIC_LINE for p in op_state.active + op_state.bench)
                ):
                    score = -1  # never play vs mirror (ケーシィ/ユンゲラー/フーディン on field)
                elif prioritize_active_abra_early and card.id in DUNSPARCE_LINE | {Fezandipiti_ex}:
                    score = -1
                else:
                    score = -1 if card_score < 0 else 52000
                    if prioritize_active_abra_early and card.id == Abra:
                        score = max(score, 78000)
                    elif not alakazam_can_attack_this_turn and card.id in (Abra, Kadabra):
                        score = max(score, 62000)
            elif card.id == Buddy_Buddy_Poffin:
                if prioritize_active_abra_early or want_telepath_before_poffin or avoid_deck_thinning(2):
                    score = -1
                else:
                    score = 48000 if card_score > 0 else -1
            elif card.id == Rare_Candy:
                score = (
                    -1
                    if budew_counter_mode and active_abra_ready_for_kadabra_ko
                    else (
                        80000
                        if energized_abra_on_field and card_score > 0
                        else (-1 if card_score < 0 else 50000)
                    )
                )
            elif card.id == Enhanced_Hammer:
                score = 58000 if card_score > 0 else -1
            elif card.id == Battle_Cage:
                if vs_dragapult and stadium_id != Battle_Cage and not prioritize_active_abra_early:
                    score = 63000  # play ASAP after Abra setup is done
                elif (
                    prioritize_active_abra_early
                    and count_visible_dreepy(op_state) == 0
                    and stadium_id != Team_Rocket_Watchtower
                ):
                    score = -1
                else:
                    score = 56000 if card_score >= 45000 else (44000 if card_score > 0 else -1)
            elif card.id in (Hilda, Dawn):
                thin = 3 if card.id == Hilda else 1
                score = (
                    -1
                    if prioritize_active_abra_early
                    else (50000 if card.id == use_support and not avoid_deck_thinning(thin) else -1)
                )
            elif card.id == Boss_Orders:
                score = 75000 if can_use_boss and plan_boss_target >= 0 else -1
            elif card.id == Poke_Pad:
                score = (
                    -1
                    if prioritize_active_abra_early
                    else (46000 if card_score > 0 and not avoid_deck_thinning(2) else -1)
                )
            elif card.id == Sacred_Ash:
                score = 53000 if card_score > 0 else -1
            elif card.id in (Telepath_Psychic_Energy, Basic_Psychic_Energy):
                score = 55000 if want_telepath_before_poffin or card_score > 15000 else -1
            elif no_draw and card_table[card.id].cardType in (CardType.ITEM, CardType.SUPPORTER):
                score = -1
            else:
                score = -1 if card_score < 0 else 40000
            score += turn_action_bonus(o)
        elif o.type == OptionType.ATTACH:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            score = attach_score(card.id, pokemon, o.inPlayArea == AreaType.ACTIVE)
            if trapped_dunsparce and pokemon is not None and pokemon.id == Dunsparce:
                score += 25000
            if need_kadabra_retreat and pokemon is not None and pokemon.id == Kadabra:
                score += 20000
            score += turn_action_bonus(o)
        elif o.type == OptionType.EVOLVE:
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            evolve_card = get_card(obs, AreaType.HAND, o.index, my_index)
            if pokemon is None or evolve_card is None:
                score = -1
            elif (
                evolve_card.id in PSYCHIC_DRAW
                and avoid_voluntary_draw(PSYCHIC_DRAW[evolve_card.id])
                and can_ko_without_more_draws()
            ):
                score = UNNECESSARY
            elif evolve_card.id == Alakazam and pokemon.id == Abra and full_hand_counts[Rare_Candy] >= 1:
                # Candy path preferred when Abra has energy (Kadabra line preferred vs Budew)
                score = -1
            elif evolve_card.id == Kadabra and pokemon.id == Abra:
                if (
                    budew_counter_mode
                    and o.inPlayArea == AreaType.ACTIVE
                    and has_psychic_energy(pokemon)
                ):
                    score = 125000 + len(pokemon.energyCards) * 500
                elif budew_counter_mode and o.inPlayArea != AreaType.ACTIVE and active_abra_ready_for_kadabra_ko:
                    # Active Abra is energised and ready to KO Budew: save Kadabra for that.
                    # Without an active KO plan, bench Abra may evolve normally.
                    score = UNNECESSARY
                elif full_hand_counts[Rare_Candy] >= 1 and (energized_abra_on_field or full_hand_counts[Alakazam] >= 1):
                    # Rare Candy path available (energized Abra or Alakazam in hand): defer Kadabra.
                    score = 40000
                else:
                    base = 75000 + len(pokemon.energyCards) * 500
                    # Prefer bench Abra: deprioritise active-slot evolution when a bench Abra can also evolve.
                    score = base - 5000 if (o.inPlayArea == AreaType.ACTIVE and bench_abra_evolvable) else base
            elif evolve_card.id == Alakazam and pokemon.id == Kadabra:
                score = -1 if budew_counter_mode else 85000 + len(pokemon.energyCards) * 500
            elif pokemon.id in DUNSPARCE_LINE and budew_psy_answer_ready():
                score = UNNECESSARY
            elif pokemon.id == Dunsparce and trapped_dunsparce:
                score = -1
            elif pokemon.id in (Abra, Kadabra, Dunsparce):
                score = 70000 + len(pokemon.energyCards) * 500
            else:
                score = 65000
            score += turn_action_bonus(o)
        elif o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            if isinstance(card, Pokemon) and card.id in PSYCHIC_DRAW:
                if (
                    budew_counter_mode
                    and card.id == Kadabra
                    and kadabra_on_active_ko_budew
                ):
                    score = UNNECESSARY
                elif avoid_voluntary_draw(PSYCHIC_DRAW[card.id]):
                    score = UNNECESSARY
                else:
                    score = 95000
            elif isinstance(card, Pokemon) and card.id == Dudunsparce:
                if budew_psy_answer_ready():
                    score = UNNECESSARY
                elif avoid_voluntary_draw(3):
                    score = UNNECESSARY
                elif hand_change_blocks_ko(3):
                    if not op_active_has_blocker(op_state) and full_hand_counts[Enhanced_Hammer] == 0:
                        score = UNNECESSARY
                    elif hand_change_enables_ko(3):
                        score = 85000
                    else:
                        score = 40000
                else:
                    score = 85000
            elif isinstance(card, Pokemon) and card.id == Fezandipiti_ex:
                if avoid_voluntary_draw(2):
                    score = UNNECESSARY
                else:
                    score = 45000 if pre_ko else 35000
            else:
                score = 40000
            score += turn_action_bonus(o)
        elif o.type == OptionType.RETREAT:
            if need_abra_on_active_early and can_switch:
                score = 96500
            elif need_abra_active_vs_budew and can_switch:
                score = 97000
            elif fezandipiti_active and can_switch:
                score = 98000
            elif kadabra_pivot_to_dunsparce and can_switch:
                score = 96000
            elif need_retreat_for_alakazam:
                score = 52000
            elif (
                can_switch
                and active_pokemon is not None
                and active_pokemon.id == Dunsparce
                and bench_attacker
                and not can_evolve_dunsparce_now
            ):
                score = 50000
            elif trapped_fezandipiti:
                score = 45000
            elif bench_attacker:
                score = 5000
            else:
                score = -1
        elif o.type == OptionType.ATTACK:
            if budew_counter_mode and kadabra_on_active_ko_budew:
                if o.attackId == Super_Psy_Bolt:
                    score = 130000
                else:
                    score = -1
            elif active_pokemon is not None and active_pokemon.id == Kadabra:
                score = -1
            elif (
                budew_no_dragapult_threat
                and active_pokemon is not None
                and active_pokemon.id == Abra
                and o.attackId == Abra_Teleport
            ):
                # Dragapult not ready: use Teleportation to safely swap in a bench Abra.
                score = 25000
            elif o.attackId == Powerful_Hand:
                if op_active is not None and has_blocking_energy(op_active):
                    score = -1
                elif plan_win_this_turn or planning_ko:
                    score = 120000
                else:
                    score = 30000 + turn_action_bonus(o)
            else:
                score = 1000
        else:
            score += turn_action_bonus(o)

        scores.append(score)

    output = []
    if len(scores) >= 1:
        sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        for i in range(select.maxCount):
            if (sorted_scores[i][1] >= 0
                or select.minCount > i
                or context not in (SelectContext.TO_BENCH, SelectContext.SETUP_BENCH_POKEMON)):
                output.append(sorted_scores[i][0])

    last_option_scores = [float(x) for x in scores]
    last_option_output = list(output)
    return output
