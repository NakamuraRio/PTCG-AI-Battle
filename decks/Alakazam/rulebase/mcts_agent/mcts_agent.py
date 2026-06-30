"""MCTS + Transformer inference logic shared between training and submission."""

from __future__ import annotations

import math
import random
from pathlib import Path

import torch
import torch.nn
import torch.nn.functional

from cg.api import (
    AreaType,
    Card,
    Observation,
    OptionType,
    PlayerState,
    Pokemon,
    SearchState,
    SelectContext,
    all_attack,
    all_card_data,
    search_begin,
    search_end,
    search_step,
    to_observation_class,
)

# ---------------------------------------------------------------------------
# Card / attack metadata (loaded once at import time)
# ---------------------------------------------------------------------------

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}
card_count = max(all_card, key=lambda c: c.cardId).cardId + 1

_all_attacks = all_attack()
attack_table = {a.attackId: a for a in _all_attacks}
attack_count = max(_all_attacks, key=lambda a: a.attackId).attackId + 1

num_words_encoder = 24
encoder_size = 23000

# Per-card attribute slots appended after cardId (card_count slots):
#   [+0  .. +15] cardType one-hot          (16 values)
#   [+16 .. +27] energyType one-hot        (12 buckets; actual max=9)
#   [+28]        hp / 400                  (scalar)
#   [+29]        retreatCost / 4           (scalar)
#   [+30]        basic stage flag
#   [+31]        stage-1 flag
#   [+32]        stage-2 flag
#   [+33]        ex flag
#   [+34]        megaEx flag
#   [+35]        tera flag
CARD_TYPE_COUNT    = 16
ENERGY_TYPE_COUNT  = 12
CARD_ATTR_COUNT    = CARD_TYPE_COUNT + ENERGY_TYPE_COUNT + 8 + 13  # 49
CARD_SLOT          = card_count + CARD_ATTR_COUNT                  # 1317

_ETYPE_OFF     = CARD_TYPE_COUNT                              # 16
_HP_OFF        = CARD_TYPE_COUNT + ENERGY_TYPE_COUNT          # 28
_RETREAT_OFF   = _HP_OFF + 1                                  # 29
_STAGE_OFF     = _RETREAT_OFF + 1                             # 30
_FLAG_OFF      = _STAGE_OFF + 3                               # 33
_ATK1_DMG_OFF  = _FLAG_OFF + 3                               # 36
_ATK1_ECNT_OFF = _ATK1_DMG_OFF + 1                           # 37
_ATK2_DMG_OFF  = _ATK1_ECNT_OFF + 1                          # 38
_ATK2_ECNT_OFF = _ATK2_DMG_OFF + 1                           # 39
_EREQ_OFF      = _ATK2_ECNT_OFF + 1                          # 40 (9 slots: energy types 0-8)

decoder_main_feature = 8
decoder_attack_offset = 14
decoder_card_offset = decoder_attack_offset + attack_count
decoder_size = decoder_card_offset + (1 + decoder_main_feature + SelectContext.RECOVER_SPECIAL_CONDITION) * CARD_SLOT


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class DecoderLayer(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_feedforward: int):
        super().__init__()
        self.attention = torch.nn.MultiheadAttention(d_model, num_heads)
        self.fc1 = torch.nn.Linear(d_model, d_feedforward)
        self.fc2 = torch.nn.Linear(d_feedforward, d_model)
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.norm2 = torch.nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, encoder_out: torch.Tensor) -> torch.Tensor:
        y, _ = self.attention(x, encoder_out, encoder_out, need_weights=False)
        res = self.norm1(x + y)
        y = self.fc1(res)
        y = torch.nn.functional.relu(y)
        y = self.fc2(y)
        return self.norm2(res + y)


class MyModel(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_feedforward: int,
        num_layers_encoder: int,
        num_layers_decoder: int,
    ):
        super().__init__()
        self.d_model = d_model
        self.encoder_bag = torch.nn.EmbeddingBag(encoder_size, d_model, mode="sum")
        encoder_layer = torch.nn.TransformerEncoderLayer(d_model, num_heads, d_feedforward, 0)
        self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers_encoder, enable_nested_tensor=False)
        self.encoder_fc = torch.nn.Linear(d_model, 1)
        self.decoder_bag = torch.nn.EmbeddingBag(decoder_size, d_model, mode="sum")
        self.decoder = torch.nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_feedforward)
            for _ in range(num_layers_decoder)
        ])
        self.decoder_fc = torch.nn.Linear(d_model, 1)

    def forward(
        self,
        index_encoder: torch.Tensor,
        value_encoder: torch.Tensor,
        offset_encoder: torch.Tensor,
        index_decoder: torch.Tensor,
        value_decoder: torch.Tensor,
        offset_decoder: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.encoder_bag(index_encoder, offset_encoder, value_encoder)
        v = v.reshape(-1, num_words_encoder, self.d_model).transpose(0, 1)
        batch_size = v.size(1)
        encoder_out = self.encoder(v)
        v = self.encoder_fc(encoder_out)
        v = torch.tanh(v.mean(0))

        p = self.decoder_bag(index_decoder, offset_decoder, value_decoder)
        p = p.reshape(batch_size, -1, self.d_model).transpose(0, 1)
        for layer in self.decoder:
            p = layer(p, encoder_out)
        p = self.decoder_fc(p)
        p = p.transpose(0, 1).view(batch_size, -1)
        # Return raw logits for policy (softmax applied in MCTS prior and CE loss).
        # Value head keeps tanh since it predicts win probability in [-1, 1].
        return (v, p)


def build_model(d_model: int = 128) -> MyModel:
    """Construct the default model architecture."""
    return MyModel(d_model, 2, 256, 1, 1)


def load_model(model_path: str | Path, device: str | torch.device = "cpu") -> MyModel:
    """Load a saved model checkpoint."""
    model = build_model()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

class SparseVector:
    index: list[int]
    value: list[float]
    offset: list[int]
    pos: int

    def __init__(self):
        self.index = []
        self.value = []
        self.offset = []
        self.pos = 0

    def add(self, index: int, value: float | int | bool):
        value = float(value)
        if value != 0.0:
            self.index.append(self.pos + index)
            self.value.append(value)

    def add_pos(self, pos: int):
        self.pos += pos

    def add_single(self, value: float | int | bool):
        value = float(value)
        if value != 0.0:
            self.index.append(self.pos)
            self.value.append(value)
        self.pos += 1

    def word_start(self):
        self.offset.append(len(self.index))


def _add_card_attrs(sv: SparseVector, card_id: int, value: float) -> None:
    cd = card_table.get(card_id)
    if cd is None:
        return
    sv.add(card_count + cd.cardType, value)
    sv.add(card_count + _ETYPE_OFF + (cd.energyType or 0), value)
    if cd.hp:
        sv.add(card_count + _HP_OFF, cd.hp / 400 * value)
    if cd.retreatCost:
        sv.add(card_count + _RETREAT_OFF, cd.retreatCost / 4 * value)
    if cd.basic:
        sv.add(card_count + _STAGE_OFF, value)
    if cd.stage1:
        sv.add(card_count + _STAGE_OFF + 1, value)
    if cd.stage2:
        sv.add(card_count + _STAGE_OFF + 2, value)
    if cd.ex:
        sv.add(card_count + _FLAG_OFF, value)
    if cd.megaEx:
        sv.add(card_count + _FLAG_OFF + 1, value)
    if cd.tera:
        sv.add(card_count + _FLAG_OFF + 2, value)
    energy_types_seen: set[int] = set()
    for i, atk_id in enumerate(cd.attacks[:2]):
        atk = attack_table.get(atk_id)
        if atk is None:
            continue
        dmg_off  = _ATK1_DMG_OFF  if i == 0 else _ATK2_DMG_OFF
        ecnt_off = _ATK1_ECNT_OFF if i == 0 else _ATK2_ECNT_OFF
        if atk.damage:
            sv.add(card_count + dmg_off, atk.damage / 350 * value)
        if atk.energies:
            sv.add(card_count + ecnt_off, len(atk.energies) / 5 * value)
            for e in atk.energies:
                energy_types_seen.add(e)
    for e in energy_types_seen:
        sv.add(card_count + _EREQ_OFF + e, value)


def add_card(sv: SparseVector, card: Card | Pokemon | None):
    if card is not None:
        sv.add(card.id, 1)
        _add_card_attrs(sv, card.id, 1.0)
    sv.add_pos(CARD_SLOT)


def add_cards(sv: SparseVector, cards: list[Card] | None, value: float):
    if cards is not None:
        for card in cards:
            sv.add(card.id, value)
            _add_card_attrs(sv, card.id, value)
    sv.add_pos(CARD_SLOT)


def add_pokemon(sv: SparseVector, poke: Pokemon | None):
    if poke is None:
        sv.add_single(1)
        sv.add_pos(1 + 3 * CARD_SLOT)
    else:
        sv.add_single(0)
        sv.add_single(poke.hp / 400)
        add_card(sv, poke)
        add_cards(sv, poke.tools, 1.0)
        add_cards(sv, poke.energyCards, 0.5)


def add_player(sv: SparseVector, ps: PlayerState):
    sv.add_single(ps.deckCount / 60)
    sv.add_single(len(ps.discard) / 60)
    sv.add_single(ps.handCount / 8)
    sv.add_single(len(ps.bench) / 5)
    sv.add(len(ps.prize), 1)
    sv.add_pos(7)

    sv.add_single(ps.poisoned)
    sv.add_single(ps.burned)
    sv.add_single(ps.asleep)
    sv.add_single(ps.paralyzed)
    sv.add_single(ps.confused)

    add_cards(sv, ps.discard, 0.25)


def get_encoder_input(obs: Observation, your_deck: list[int]) -> SparseVector:
    your_index = obs.current.yourIndex
    state = obs.current

    sv = SparseVector()
    for i in range(2):
        ps = state.players[i ^ your_index]
        for j in range(8):
            sv.word_start()
            pos = sv.pos
            if j < len(ps.bench):
                add_pokemon(sv, ps.bench[j])
            else:
                add_pokemon(sv, None)
            if j != 7:
                sv.pos = pos

    for i in range(2):
        ps = state.players[i ^ your_index]
        sv.word_start()
        if 0 < len(ps.active):
            add_pokemon(sv, ps.active[0])
        else:
            add_pokemon(sv, None)

    for i in range(2):
        ps = state.players[i ^ your_index]
        sv.word_start()
        add_player(sv, ps)

    sv.word_start()
    add_cards(sv, state.players[your_index].hand, 0.25)

    sv.word_start()
    for id in your_deck:
        sv.add(id, 0.25)
        _add_card_attrs(sv, id, 0.25)
    sv.add_pos(CARD_SLOT)

    sv.word_start()
    add_cards(sv, state.stadium, 1.0)

    sv.word_start()
    sv.add_single(1)
    sv.add_single(state.turn / 10)
    sv.add_single(state.firstPlayer == your_index)
    return sv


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


def decoder_main(sv: SparseVector, feature_index: int, card: Card | Pokemon | None):
    if card is not None:
        base = decoder_card_offset + feature_index * CARD_SLOT
        sv.add(base + card.id, 1)
        cd = card_table.get(card.id)
        if cd is not None:
            sv.add(base + card_count + cd.cardType, 1)


def decoder_card_id(sv: SparseVector, context: SelectContext, card_id: int):
    base = decoder_card_offset + (decoder_main_feature + context) * CARD_SLOT
    sv.add(base + card_id, 1)
    cd = card_table.get(card_id)
    if cd is not None:
        sv.add(base + card_count + cd.cardType, 1)


def decoder_card(sv: SparseVector, context: SelectContext, card: Card | Pokemon | None):
    if card is not None:
        decoder_card_id(sv, context, card.id)


def get_decoder_input(obs: Observation, actions: list[list[int]]) -> SparseVector:
    sv = SparseVector()
    your_index = obs.current.yourIndex
    ps = obs.current.players[your_index]
    context = obs.select.context
    for action in actions:
        sv.word_start()

        if len(action) == 0:
            sv.add(0, 1)
            continue

        for i in action:
            o = obs.select.option[i]
            match o.type:
                case OptionType.END:
                    sv.add(1, 1)
                case OptionType.YES:
                    sv.add(2, 1)
                case OptionType.NO:
                    sv.add(3, 1)
                case OptionType.SPECIAL_CONDITION:
                    sv.add(4 + o.specialConditionType, 1)
                case OptionType.NUMBER:
                    sv.add(9 + min(o.number, 4), 1)
                case OptionType.ATTACK:
                    sv.add(decoder_attack_offset + o.attackId, 1)
                case OptionType.PLAY:
                    decoder_main(sv, 0, ps.hand[o.index])
                case OptionType.ATTACH:
                    decoder_main(sv, 1, get_card(obs, o.area, o.index, your_index))
                    decoder_main(sv, 2, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                case OptionType.EVOLVE:
                    decoder_main(sv, 3, get_card(obs, o.area, o.index, your_index))
                    decoder_main(sv, 4, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                case OptionType.ABILITY:
                    decoder_main(sv, 5, get_card(obs, o.area, o.index, your_index))
                case OptionType.DISCARD:
                    decoder_main(sv, 6, get_card(obs, o.area, o.index, your_index))
                case OptionType.RETREAT:
                    decoder_main(sv, 7, ps.active[0])
                case OptionType.CARD:
                    decoder_card(sv, context, get_card(obs, o.area, o.index, o.playerIndex))
                case OptionType.TOOL_CARD:
                    card = get_card(obs, o.area, o.index, o.playerIndex)
                    decoder_card(sv, context, card.tools[o.toolIndex])
                case OptionType.ENERGY_CARD | OptionType.ENERGY:
                    card = get_card(obs, o.area, o.index, o.playerIndex)
                    decoder_card(sv, context, card.energyCards[o.energyIndex])
                case OptionType.SKILL:
                    decoder_card_id(sv, context, o.cardId)

    return sv


def eval_nn(sv_enc: SparseVector, sv_dec: SparseVector, model: MyModel) -> tuple[float, list[float]]:
    device = next(model.parameters()).device
    value, policy = model(
        torch.tensor(sv_enc.index, dtype=torch.int32, device=device),
        torch.tensor(sv_enc.value, dtype=torch.float32, device=device),
        torch.tensor(sv_enc.offset, dtype=torch.int32, device=device),
        torch.tensor(sv_dec.index, dtype=torch.int32, device=device),
        torch.tensor(sv_dec.value, dtype=torch.float32, device=device),
        torch.tensor(sv_dec.offset, dtype=torch.int32, device=device),
    )
    return (value.tolist()[0][0], policy.tolist()[0])


# ---------------------------------------------------------------------------
# Training sample (also used by train_mcts.py)
# ---------------------------------------------------------------------------

class LearnSample:
    def __init__(self, value: float, policy: list[float], sv_enc: SparseVector, sv_dec: SparseVector):
        self.value = value
        self.policy = policy
        self.sv_enc = sv_enc
        self.sv_dec = sv_dec


# ---------------------------------------------------------------------------
# MCTS
# ---------------------------------------------------------------------------

class Child:
    node: "Node | None"
    select: list[int]
    prob: float

    def __init__(self, select: list[int], prob: float):
        self.node = None
        self.select = select
        self.prob = prob


class Node:
    value: float
    total: float
    visit: int
    parent: "Node | None"
    children: list[Child]
    state: SearchState

    def __init__(self, parent: "Node | None", state: SearchState):
        self.value = -2.0
        self.total = 0.0
        self.visit = 0
        self.parent = parent
        self.children = []
        self.state = state

    def backprop(self, value: float):
        self.total += value
        self.visit += 1
        if self.parent is not None:
            self.parent.backprop(value)


def enumerate_actions(obs: Observation) -> list[list[int]]:
    """Enumerate up to 64 candidate action combinations for the current selection."""
    actions: list[list[int]] = []
    indices = list(range(obs.select.maxCount))
    for _ in range(64):
        actions.append(indices.copy())
        for i in range(len(indices)):
            index = len(indices) - i - 1
            if indices[index] < len(obs.select.option) - i - 1:
                indices[index] += 1
                for j in range(index + 1, len(indices)):
                    indices[j] = indices[j - 1] + 1
                break
        else:
            break
    return actions


def policy_agent(obs_dict: dict, deck: list[int], model: MyModel) -> list[int]:
    """Greedy policy agent (no MCTS): picks the highest-prior action from the model."""
    obs = to_observation_class(obs_dict)
    actions = enumerate_actions(obs)
    sv_enc = get_encoder_input(obs, deck)
    sv_dec = get_decoder_input(obs, actions)
    _, policy = eval_nn(sv_enc, sv_dec, model)
    best = max(range(len(actions)), key=lambda i: policy[i])
    return actions[best]


def create_node(
    parent: Node | None,
    search_state: SearchState,
    your_index: int,
    your_deck: list[int],
    model: MyModel,
) -> tuple[Node, LearnSample | None]:
    node = Node(parent, search_state)

    obs = search_state.observation
    state = obs.current
    if state.result >= 0:
        if state.result == 2:
            node.value = 0
        elif state.result == your_index:
            node.value = 1
        else:
            node.value = -1
        node.backprop(node.value)
        sample = None
    else:
        actions = enumerate_actions(obs)

        sv_enc = get_encoder_input(obs, your_deck)
        sv_dec = get_decoder_input(obs, actions)
        value, policy = eval_nn(sv_enc, sv_dec, model)
        v = value
        if state.yourIndex != your_index:
            v = -v
        node.value = v
        node.backprop(v)

        # Convert policy logits to prior probabilities via softmax.
        n_act = len(actions)
        probs = torch.nn.functional.softmax(
            torch.tensor(policy[:n_act], dtype=torch.float32), dim=0
        ).tolist()
        for i in range(n_act):
            node.children.append(Child(actions[i], probs[i]))
        sample = LearnSample(value, policy, sv_enc, sv_dec)

    return (node, sample)


def mcts_agent(
    obs_dict: dict,
    your_deck: list[int],
    model: MyModel,
    search_count: int,
    opp_deck: list[int] | None = None,
) -> tuple[list[int], LearnSample]:
    """Run MCTS and return the chosen action plus a training sample.

    opp_deck: opponent's deck for determinization in search_begin.
              Defaults to your_deck (mirror match assumption).
    """
    obs = to_observation_class(obs_dict)
    your_index = obs.current.yourIndex
    state = obs.current
    active = state.players[1 - your_index].active
    _opp = opp_deck if opp_deck is not None else your_deck
    opp_state = state.players[1 - your_index]
    search_state = search_begin(
        obs,
        your_deck=random.sample(your_deck, state.players[your_index].deckCount),
        your_prize=random.sample(your_deck, len(state.players[your_index].prize)),
        opponent_deck=random.sample(_opp, opp_state.deckCount),
        opponent_prize=random.sample(_opp, len(opp_state.prize)),
        opponent_hand=random.sample(_opp, min(opp_state.handCount, len(_opp))),
        opponent_active=[1072] if len(active) > 0 and active[0] is None else [],
    )
    root, sample = create_node(None, search_state, your_index, your_deck, model)

    for _ in range(search_count):
        current = root
        while True:
            value = -1e9
            c = 0.4 * math.sqrt(current.visit)
            next_child = None
            for child in current.children:
                visit = 0
                if child.node is None:
                    v = current.total / current.visit
                else:
                    v = child.node.total / child.node.visit
                    visit = child.node.visit
                if current.state.observation.current.yourIndex != your_index:
                    v = -v
                v += c * child.prob / (1 + visit)
                if value < v:
                    value = v
                    next_child = child

            if next_child.node is None:
                search_state = search_step(current.state.searchId, next_child.select)
                next_child.node, _ = create_node(current, search_state, your_index, your_deck, model)
                break
            else:
                current = next_child.node
                if current.state.observation.current.result >= 0:
                    current.backprop(current.value)
                    break

    max_child = None
    max_visit = -1
    min_value = 10.0
    for child in root.children:
        if child.node is not None:
            if max_visit < child.node.visit:
                max_child = child
                max_visit = child.node.visit
            v = child.node.total / child.node.visit
            if min_value > v:
                min_value = v

    sample.value = root.total / root.visit

    # AlphaZero-style: use normalized visit count distribution as policy target.
    total_visits = sum(child.node.visit if child.node is not None else 0 for child in root.children)
    if total_visits == 0:
        total_visits = 1
    for i, child in enumerate(root.children):
        n = child.node.visit if child.node is not None else 0
        sample.policy[i] = n / total_visits

    search_end()
    return (max_child.select, sample)
