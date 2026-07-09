"""Belief, routing, and PIMC-PUCT tests."""

from __future__ import annotations

import random

import pytest

from ptcg_rl.mcts_expert.actions import generate_actions
from ptcg_rl.mcts_expert.belief import DeckBelief
from ptcg_rl.mcts_expert.catalog import DeckCatalog
from ptcg_rl.mcts_expert.evaluator import PolicyOutput
from ptcg_rl.mcts_expert.evaluation import (
    append_game,
    atomic_write_json,
    completed_game_keys,
    create_state,
    load_state,
    summarize,
)
from ptcg_rl.mcts_expert.history import PublicHistory, append_events
from ptcg_rl.mcts_expert.phase import Phase, PhaseClassifier


def _player(
    *,
    active=None,
    bench=None,
    discard=None,
    prize_count=6,
    deck_count=40,
    hand=None,
    hand_count=7,
):
    return {
        "active": active or [],
        "bench": bench or [],
        "discard": discard or [],
        "prize": [None] * prize_count,
        "deckCount": deck_count,
        "hand": hand,
        "handCount": hand_count,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _obs(turn=3, my=None, opp=None, options=None):
    return {
        "current": {
            "turn": turn,
            "turnActionCount": 0,
            "yourIndex": 0,
            "firstPlayer": 0,
            "supporterPlayed": False,
            "stadiumPlayed": False,
            "energyAttached": False,
            "retreated": False,
            "result": -1,
            "stadium": [],
            "looking": None,
            "players": [my or _player(), opp or _player(hand=None)],
        },
        "select": {
            "type": 0,
            "context": 0,
            "minCount": 1,
            "maxCount": 1,
            "remainDamageCounter": 0,
            "remainEnergyCost": 0,
            "option": options or [{"type": 14}, {"type": 7}, {"type": 8}],
            "deck": None,
            "contextCard": None,
            "effect": None,
        },
        "logs": [],
        "search_begin_input": "dummy",
    }


def _policy(n=4):
    probs = tuple([1.0 / n] * n)
    return PolicyOutput(
        candidate_logits=tuple(float(n - i) for i in range(n)),
        candidate_probabilities=probs,
        count_logits=(0.0, 1.0, 0.0, -1.0),
        count_probabilities=(0.1, 0.7, 0.1, 0.1),
        value=0.0,
        entropy=1.0,
        top2_gap=0.0,
    )


def test_catalog_has_equal_known_priors_and_unknown_mass():
    catalog = DeckCatalog.from_yaml("configs/meta_decks.yaml")
    assert len(catalog.variants) == 5
    assert sum(v.prior for v in catalog.variants) == pytest.approx(0.9)
    assert all(v.prior == pytest.approx(0.18) for v in catalog.variants)
    assert catalog.unknown_prior == pytest.approx(0.1)


def test_belief_uses_unique_serial_and_identifies_signature():
    catalog = DeckCatalog.from_yaml("configs/meta_decks.yaml")
    belief = DeckBelief(catalog)
    dreepy = {"id": 119, "serial": 100, "playerIndex": 1, "hp": 70,
              "maxHp": 70, "energies": [], "energyCards": [], "tools": [],
              "preEvolution": [], "appearThisTurn": False}
    obs = _obs(opp=_player(active=[dreepy], hand=None))
    obs["logs"] = [
        {"type": 1, "playerIndex": 1, "cardId": 119, "serial": 100}
    ]
    posterior = belief.update(obs, our_player=0)
    assert belief.evidence_counts[119] == 1
    assert posterior["dragapult_sample"] > posterior["alakazam_self"]
    archetypes = belief.archetype_posterior
    assert sum(archetypes.values()) == pytest.approx(1.0)


def test_history_snapshots_do_not_alias():
    history = PublicHistory(max_events=3)
    first = history.observe(_obs())
    child = append_events(first, [{"type": 9, "cardId": 741}], 3)
    sibling = append_events(first, [{"type": 9, "cardId": 743}], 3)
    assert child != sibling
    assert history.snapshot() == first


def test_action_generator_supports_variable_counts():
    obs = _obs(options=[{"type": 4}, {"type": 4}, {"type": 4}, {"type": 4}])
    obs["select"]["minCount"] = 0
    obs["select"]["maxCount"] = 2
    actions = generate_actions(obs, _policy(), max_actions=20)
    lengths = {len(action.indices) for action in actions}
    assert lengths == {0, 1, 2}
    assert sum(action.prior for action in actions) == pytest.approx(1.0)
    assert all(len(set(action.indices)) == len(action.indices) for action in actions)


def test_phase_precedence_and_critical_overlay(monkeypatch):
    # Avoid loading card metadata for this purely structural phase test.
    monkeypatch.setattr(PhaseClassifier, "_can_win_with_attack", lambda *a: False)
    monkeypatch.setattr(PhaseClassifier, "_opponent_lethal_threat", lambda *a: False)
    monkeypatch.setattr(PhaseClassifier, "_boss_win_target", lambda *a: False)
    classifier = PhaseClassifier()
    abra = {"id": 741, "hp": 70, "maxHp": 70, "energies": [],
            "energyCards": [], "tools": [], "preEvolution": []}
    opening = classifier.classify(
        _obs(turn=2, my=_player(active=[abra])),
        ppo_entropy=0.9,
        ppo_top2_gap=0.1,
        policy_disagreement=True,
    )
    assert opening.phase == Phase.OPENING
    assert opening.critical
    endgame = classifier.classify(
        _obs(turn=8, my=_player(active=[abra], prize_count=2))
    )
    assert endgame.phase == Phase.ENDGAME


def _eval_record(opponent: str, game_index: int, outcome: str) -> dict:
    return {
        "opponent": opponent,
        "game_index": game_index,
        "side": game_index % 2,
        "winner": 0,
        "outcome": outcome,
        "turns": 10 + game_index,
        "routing": {"rule": 2, "ppo": 3, "mcts": 1},
        "phases": {"opening": 2, "midgame": 3, "endgame": 1},
        "phase_policy": {
            "opening": {"rule": 2},
            "midgame": {"ppo": 3},
            "endgame": {"mcts": 1},
        },
        "critical_reasons": {"boss_prize_target": 1},
        "final_belief": {opponent: 0.9, "unknown": 0.1},
        "searches": 1,
        "search_errors": 0,
        "search_simulations": 128,
        "search_seconds": 2.5,
    }


def test_eval_state_atomic_resume_and_phase_policy(tmp_path):
    spec = {"games_per_opponent": 2, "opponents": ["dragapult"]}
    state = create_state(spec)
    append_game(state, _eval_record("dragapult", 0, "win"))
    path = tmp_path / "eval.state.json"
    atomic_write_json(path, state)
    assert path.exists()
    assert not path.with_suffix(path.suffix + ".tmp").exists()

    restored = load_state(path, spec)
    assert completed_game_keys(restored) == {("dragapult", 0)}
    append_game(restored, _eval_record("dragapult", 1, "loss"))
    summary = summarize(restored, ["dragapult"], target_games=2)["dragapult"]
    assert summary["complete"] is True
    assert summary["wins"] == 1
    assert summary["losses"] == 1
    assert summary["phase_policy"]["opening"]["rule"] == 4
    assert summary["phase_policy"]["midgame"]["ppo"] == 6
    assert summary["phase_policy"]["endgame"]["mcts"] == 2
    assert summary["search_simulations"] == 256


def test_eval_resume_rejects_mismatch_and_duplicates(tmp_path):
    spec = {"games_per_opponent": 1}
    state = create_state(spec)
    append_game(state, _eval_record("ionos", 0, "win"))
    with pytest.raises(ValueError, match="duplicate"):
        append_game(state, _eval_record("ionos", 0, "loss"))
    path = tmp_path / "eval.state.json"
    atomic_write_json(path, state)
    with pytest.raises(ValueError, match="settings do not match"):
        load_state(path, {"games_per_opponent": 2})


def test_eval_resume_without_any_artifact_starts_fresh(tmp_path):
    from ptcg_rl.mcts_expert.evaluation import prepare_state

    spec = {"games_per_opponent": 30, "opponents": ["dragapult"]}
    state, mode = prepare_state(
        spec=spec,
        state_path=tmp_path / "new.state.json",
        output_path=tmp_path / "new.json",
        resume=True,
        overwrite=False,
    )

    assert mode == "started"
    assert state["spec"] == spec
    assert state["games"] == []


def test_eval_resume_rejects_summary_without_game_state(tmp_path):
    from ptcg_rl.mcts_expert.evaluation import prepare_state

    summary_path = tmp_path / "old.json"
    summary_path.write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="summary alone"):
        prepare_state(
            spec={"games_per_opponent": 30},
            state_path=tmp_path / "old.state.json",
            output_path=summary_path,
            resume=True,
            overwrite=False,
        )


def _sdk_ready() -> bool:
    try:
        from ptcg_rl.envs import sdk_adapter

        sdk_adapter.load_sdk()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _sdk_ready(), reason="cg SDK unavailable")
def test_determinization_is_accepted_by_search_api():
    from ptcg_rl.envs import PTCGGame, load_deck, sdk_adapter

    own = load_deck("decks/Alakazam/deck.csv")
    opponent = load_deck("opponents/dragapult/deck.csv")
    game = PTCGGame(own, opponent)
    obs = game.reset()
    rng = random.Random(7)
    try:
        for _ in range(200):
            if game.is_terminal() or (
                game.acting_player == 0 and obs.get("search_begin_input")
            ):
                break
            sel = obs["select"]
            k = min(int(sel["minCount"]), len(sel["option"]))
            obs = game.step(rng.sample(range(len(sel["option"])), k) if k else [])
        assert game.acting_player == 0
        catalog = DeckCatalog.from_yaml("configs/meta_decks.yaml")
        belief = DeckBelief(catalog, seed=3)
        belief.update(obs, our_player=0)
        det = belief.sample_determinization(
            obs,
            our_player=0,
            our_deck=own,
            variant=catalog.variant("dragapult_sample"),
        )
        assert len(det.your_deck) == obs["current"]["players"][0]["deckCount"]
        assert len(det.opponent_hand) == obs["current"]["players"][1]["handCount"]
        api, _ = sdk_adapter.load_sdk()
        state = api.search_begin(api.to_observation_class(obs), **det.search_kwargs())
        assert state is not None
        api.search_end()
    finally:
        game.finish()
