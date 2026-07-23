"""llm_agent の直列化・スキーマ検証テスト（LLM/GPU不要）。

ここが緑であれば、LLMサーバが立たなくてもプロンプト生成と応答検証は保証される。
"""
from __future__ import annotations

import pytest

from ptcg_rl.llm_agent.card_text import deck_card_ids, load_card_texts
from ptcg_rl.llm_agent.schema import InvalidResponse, parse_response, response_json_schema
from ptcg_rl.llm_agent.serialize import (
    MatchHistory,
    build_system_prompt,
    build_user_prompt,
    describe_option,
    option_count_bounds,
    render_board,
    render_options,
)

DECK = "decks/Alakazam/deck.csv"


def _poke(cid, hp=100, maxhp=100, energies=(), **kw):
    return {"id": cid, "serial": cid * 10, "hp": hp, "maxHp": maxhp,
            "appearThisTurn": False, "energies": list(energies),
            "energyCards": [], "tools": [], "preEvolution": [], **kw}


def _player(active=None, bench=(), hand=None, discard=(), prize=6, deck=40):
    return {
        "active": [active] if active else [],
        "bench": list(bench),
        "benchMax": 5,
        "deckCount": deck,
        "discard": [{"id": c, "serial": 0, "playerIndex": 0} for c in discard],
        "prize": [None] * prize,
        "handCount": len(hand or []),
        "hand": ([{"id": c, "serial": 0, "playerIndex": 0} for c in hand]
                 if hand is not None else None),
        "poisoned": False, "burned": False, "asleep": False,
        "paralyzed": False, "confused": False,
    }


@pytest.fixture
def obs():
    """Alakazam(743) が場、手札にエネとRare Candy がある典型的な自ターン。"""
    cur = {
        "turn": 7, "turnActionCount": 2, "yourIndex": 0, "firstPlayer": 0,
        "supporterPlayed": False, "stadiumPlayed": False,
        "energyAttached": False, "retreated": False, "result": -1,
        "stadium": [], "looking": None,
        "players": [
            _player(active=_poke(743, hp=140, maxhp=140, energies=(5,)),
                    bench=[_poke(741, hp=50, maxhp=50)],
                    hand=[5, 1079], discard=[5]),
            _player(active=_poke(305, hp=70, maxhp=70), prize=5),
        ],
    }
    sel = {
        "type": 0, "context": 0, "minCount": 1, "maxCount": 1,
        "remainDamageCounter": 0, "remainEnergyCost": 0,
        "option": [
            {"type": 8, "area": 2, "index": 0, "inPlayArea": 4, "inPlayIndex": 0},  # ATTACH
            {"type": 7, "index": 1},                                               # PLAY
            {"type": 13, "attackId": 1},                                           # ATTACK
            {"type": 14},                                                          # END
        ],
        "deck": None, "contextCard": None, "effect": None,
    }
    return {"current": cur, "select": sel, "logs": []}


# ---------- card_text ----------

def test_card_table_covers_all_ids():
    table = load_card_texts()
    assert len(table) == 1267
    assert table[743].name == "Alakazam"
    assert table[743].is_pokemon
    # 特性とワザが両方 moves に入る（CSVの複数行が畳まれている）
    assert any(m.is_ability for m in table[743].moves)
    assert any(not m.is_ability for m in table[743].moves)


def test_deck_ids_unique_and_ordered():
    ids = deck_card_ids(DECK)
    assert len(ids) == len(set(ids))
    assert 743 in ids and 741 in ids


# ---------- serialize ----------

def test_board_hides_opponent_hand(obs):
    text = render_board(obs["current"])
    assert "hand#0: Basic {P} Energy" in text          # 自分の手札は見える
    assert "contents hidden" in text                    # 相手の手札は隠す
    assert "Alakazam" in text and "Dunsparce" in text


def test_options_keep_raw_order_and_indices(obs):
    text = render_options(obs)
    lines = [ln for ln in text.splitlines() if ln.startswith("[")]
    assert len(lines) == 4
    assert lines[0].startswith("[0] ATTACH")
    assert lines[1].startswith("[1] PLAY")
    assert lines[2].startswith("[2] ATTACK")
    assert lines[3].startswith("[3] END")


def test_option_descriptions_resolve_cards(obs):
    cur = obs["current"]
    attach = describe_option(obs["select"]["option"][0], cur, 0)
    assert "Basic {P} Energy" in attach and "Alakazam" in attach
    play = describe_option(obs["select"]["option"][1], cur, 0)
    assert "Rare Candy" in play


def test_count_bounds_clamped_to_option_len(obs):
    obs["select"]["maxCount"] = 99
    assert option_count_bounds(obs) == (1, 4)


def test_user_prompt_includes_opponent_card_text(obs):
    hist = MatchHistory()
    hist.observe(obs)
    text = build_user_prompt(obs, hist, DECK)
    # Dunsparce(305) は自デッキにも入っているので追記されない。相手固有カードで確認する。
    obs["current"]["players"][1]["active"][0] = _poke(1097)
    text2 = build_user_prompt(obs, hist, DECK)
    assert "OPPONENT CARD TEXTS" in text2
    assert "LEGAL OPTIONS" in text and "BOARD" in text


def test_system_prompt_is_deterministic():
    a = build_system_prompt(DECK)
    b = build_system_prompt(DECK)
    assert a == b                      # prefix cache が効く前提条件
    assert "OUTPUT FORMAT" in a and "Alakazam" in a


def test_history_buckets_on_turn_start(obs):
    hist = MatchHistory(recent_turns=2)
    obs["logs"] = [{"type": 2, "playerIndex": 0}, {"type": 10, "playerIndex": 1, "cardId": 305}]
    hist.observe(obs)
    obs["logs"] = [{"type": 2, "playerIndex": 1}, {"type": 15, "playerIndex": 1,
                                                   "cardId": 305, "attackId": 1}]
    hist.observe(obs)
    text = hist.render(me=0)
    assert "Dunsparce" in text                # 相手の使用カードが累積サマリに乗る
    assert hist.opp_used["Dunsparce"] == 2    # PLAY と ATTACK の両方を数える


# ---------- schema ----------

def test_parse_valid_response():
    r = parse_response(
        '{"indices": [2], "scores": [10, 20, 90, 5], "reason": "kill", "plan": "sweep"}',
        n_options=4, min_count=1, max_count=1,
    )
    assert r.indices == [2] and r.scores == [10, 20, 90, 5]
    assert r.reason == "kill"


def test_parse_strips_thinking_and_fence():
    text = ('<think>long reasoning...</think>\n```json\n'
            '{"indices": [0], "scores": [1,2], "reason": "", "plan": ""}\n```')
    assert parse_response(text, 2, 1, 1).indices == [0]


def test_parse_accepts_bare_int_indices():
    assert parse_response('{"indices": 1}', 3, 1, 1).indices == [1]


def test_parse_tolerates_broken_scores():
    r = parse_response('{"indices": [0], "scores": "bad"}', 2, 1, 1)
    assert r.indices == [0] and r.scores is None   # 選択は通し、scoresだけ捨てる


@pytest.mark.parametrize(
    "text, n, lo, hi",
    [
        ("no json here", 3, 1, 1),
        ('{"indices": [9]}', 3, 1, 1),          # 範囲外
        ('{"indices": [0, 0]}', 3, 2, 2),       # 重複
        ('{"indices": []}', 3, 1, 1),           # 件数不足
        ('{"indices": [0, 1]}', 3, 1, 1),       # 件数超過
        ('{"scores": [1,2,3]}', 3, 1, 1),       # indices欠落
        ('{"indices": [0]', 3, 1, 1),           # 閉じていない
    ],
)
def test_parse_rejects_invalid(text, n, lo, hi):
    with pytest.raises(InvalidResponse):
        parse_response(text, n, lo, hi)


def test_guided_json_schema_shape():
    s = response_json_schema(4, 1, 2)
    assert s["properties"]["indices"]["maxItems"] == 2
    assert "uniqueItems" not in s["properties"]["indices"]  # xgrammarが未対応
    assert s["properties"]["indices"]["items"]["maximum"] == 3
    assert s["properties"]["scores"]["minItems"] == 4


def test_deck_selection_resolves_card_names(obs):
    """山札からの選択(area=DECK)は select['deck'] に実体が入る。

    PlayerState は山札を枚数でしか持たないため、ここを参照しないとLLMには
    `CARD: ? (your deck#26)` としか見えず、何を選んでいるのか分からなくなる。
    """
    obs["select"]["option"] = [
        {"type": 3, "area": 1, "index": 1, "playerIndex": 0},
        {"type": 3, "area": 1, "index": 0, "playerIndex": 0},
    ]
    obs["select"]["deck"] = [
        {"id": 743, "serial": 1, "playerIndex": 0},   # Alakazam
        {"id": 1079, "serial": 2, "playerIndex": 0},  # Rare Candy
    ]
    obs["select"]["minCount"] = 1
    obs["select"]["maxCount"] = 1
    text = render_options(obs)
    assert "Rare Candy (your deck#1)" in text
    assert "Alakazam (your deck#0)" in text
    assert "?" not in text
