"""実SDK自己対戦ドライバのスモーク。SDK/デッキ未取得なら自動スキップ。"""
import glob
import os
import pytest

from ptcg_rl.envs import sdk_adapter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _find_deck():
    """実在する deck.csv を解決（configs/ → decks/<deck>/ の順）。無ければ None。"""
    cands = [os.path.join(REPO, "configs", "deck.csv")]
    cands += sorted(glob.glob(os.path.join(REPO, "decks", "*", "deck.csv")))
    return next((c for c in cands if os.path.exists(c)), None)


DECK = _find_deck()


def _sdk_ready() -> bool:
    try:
        sdk_adapter.load_sdk()
        return DECK is not None
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _sdk_ready(), reason="cg SDK / deck.csv 未取得")


def test_full_selfplay_game_terminates():
    from ptcg_rl.envs import play_game, random_policy, load_deck
    import random
    deck = load_deck(DECK)
    res = play_game(random_policy(random.Random(0)),
                    random_policy(random.Random(1)), deck)
    assert res.steps > 0
    assert res.winner in (-1, 0, 1)
    assert len(res.decisions) > 0
    # 終端報酬はゼロ和（引き分け以外）
    r0, r1 = res.reward_for(0), res.reward_for(1)
    assert {r0, r1} in ({1.0, -1.0}, {0.0})


def test_card_tables_loaded():
    cards = sdk_adapter.card_table()
    attacks = sdk_adapter.attack_table()
    assert len(cards) == 1267
    assert len(attacks) > 1000


def test_option_card_resolution():
    """MAIN局面の PLAY 選択肢が手札カードのcardIdに解決できる。"""
    from ptcg_rl.envs import PTCGGame, load_deck
    deck = load_deck(DECK)
    g = PTCGGame(deck)
    obs = g.reset()
    resolved_any = False
    for _ in range(200):
        if g.is_terminal():
            break
        sel = obs.get("select")
        cur = obs.get("current")
        if sel and cur and sel["type"] == 0:  # MAIN
            for o in sel["option"]:
                cid = sdk_adapter.option_card_id(o, cur, g.acting_player)
                if cid > 0:
                    resolved_any = True
            if resolved_any:
                break
        # ランダムに進める
        n = len(sel["option"]) if sel else 0
        import random
        k = min(random.randint(sel["minCount"], sel["maxCount"]), n) if sel else 0
        obs = g.step(random.sample(range(n), k) if k > 0 else [])
    g.finish()
    assert resolved_any
