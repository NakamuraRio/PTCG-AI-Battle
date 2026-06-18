"""featurizer のスモーク。実SDK必須なので未取得なら自動スキップ。"""
import os
import random
import pytest

from ptcg_rl.envs import sdk_adapter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECK = os.path.join(REPO, "configs", "deck.csv")


def _sdk_ready() -> bool:
    try:
        sdk_adapter.load_sdk()
        return os.path.exists(DECK)
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _sdk_ready(), reason="cg SDK / deck.csv 未取得")


def test_encode_shapes_consistent_over_game():
    from ptcg_rl.envs import PTCGGame, load_deck
    from ptcg_rl import features as F

    deck = load_deck(DECK)
    g = PTCGGame(deck)
    obs = g.reset()
    n_encoded = 0
    rng = random.Random(0)
    for _ in range(300):
        if g.is_terminal():
            break
        sel = obs.get("select")
        fo = F.encode_observation(obs)
        # 次元の不変条件
        assert fo.global_feats.shape == (F.GLOBAL_DIM,)
        assert fo.entity_cont.shape[1] == F.ENTITY_CONT_DIM
        assert fo.entity_card_ids.shape[0] == fo.entity_cont.shape[0] >= 1
        assert fo.option_cont.shape == (len(sel["option"]), F.OPTION_CONT_DIM)
        assert fo.option_type_ids.shape[0] == fo.n_options == len(sel["option"])
        # cardId は埋め込み範囲内
        assert int(fo.entity_card_ids.max()) < F.NUM_CARD_IDS
        assert int(fo.option_card_ids.max(initial=0)) < F.NUM_CARD_IDS
        assert int(fo.option_type_ids.max(initial=0)) < F.NUM_OPTION_TYPES
        n_encoded += 1
        n = len(sel["option"])
        k = min(rng.randint(sel["minCount"], sel["maxCount"]), n)
        obs = g.step(rng.sample(range(n), k) if k > 0 else [])
    g.finish()
    assert n_encoded > 10


def test_egocentric_and_finite():
    import numpy as np
    from ptcg_rl.envs import PTCGGame, load_deck
    from ptcg_rl import features as F
    deck = load_deck(DECK)
    g = PTCGGame(deck)
    obs = g.reset()
    rng = random.Random(1)
    for _ in range(60):
        if g.is_terminal():
            break
        fo = F.encode_observation(obs)
        for arr in (fo.entity_cont, fo.global_feats, fo.option_cont):
            assert np.all(np.isfinite(arr))
        sel = obs["select"]
        n = len(sel["option"])
        k = min(rng.randint(sel["minCount"], sel["maxCount"]), n)
        obs = g.step(rng.sample(range(n), k) if k > 0 else [])
    g.finish()
