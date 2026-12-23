"""C6: 山札切れオラクルの単体テスト（関門提出物）。

指令 orders/C6.md REV:1。**手札枚数依存の式の境界**を全部固定する。
ここが1枚ずれると「リーリエで山札が増える／減る」の判定が逆になり、
回復優先の行動方針そのものが逆を向く。

期待値の出典は `decks/HydrapplePathA/デッキリスト.md` の「カード知識ベース」節。
実測との整合は 900試合63,143決定で別途確認している
（`results/board_reading/deckout_oracle_level1.json` の self_check）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
os.environ.setdefault("PTCG_SDK_DIR", str(_ROOT / "engine_seeded" / "sdk"))

from ptcg_rl.board_reading import deckout_oracle as DO   # noqa: E402


# ---------------------------------------------------------------- リーリエ

def test_lillie_net_zero_at_hand_7():
    """リーリエ: 手札7枚（リーリエ自身を含む）で山札は**増減なし**。

    戻るのは 7−1=6 枚・引くのは6枚。「手札7枚以上なら純増」は誤りで、
    純増は **8枚以上**から（この1枚のずれが最も踏みやすい罠）。
    """
    assert DO.after_refresh(deck=20, hand=7, draw=6) == 20
    assert DO.after_refresh(deck=20, hand=8, draw=6) == 21
    assert DO.after_refresh(deck=20, hand=6, draw=6) == 19


def test_lillie_draw_8_when_six_prizes():
    """サイド残6枚のときだけ8枚引く（知識ベース）。純増は手札10枚以上から。"""
    assert DO.refresh_draw_count(DO.LILLIE, my_prizes=6) == 8
    assert DO.refresh_draw_count(DO.LILLIE, my_prizes=5) == 6
    assert DO.after_refresh(20, hand=9, draw=8) == 20      # 9−1−8 = 0
    assert DO.after_refresh(20, hand=10, draw=8) == 21


def test_lillie_cannot_go_negative():
    """山札 ＋ 戻す手札 が引く枚数に足りなければ 0 になる（引けるだけ引く）。"""
    assert DO.after_refresh(deck=1, hand=3, draw=6) == 0
    assert DO.after_refresh(deck=0, hand=1, draw=6) == 0


def test_judge_and_unfair_stamp_draw_counts():
    """ジャッジマン=4枚・アンフェアスタンプ（自分が打つ側）=5枚。"""
    assert DO.refresh_draw_count(DO.JUDGE, 6) == 4
    assert DO.refresh_draw_count(DO.JUDGE, 3) == 4
    assert DO.refresh_draw_count(DO.UNFAIR_STAMP, 6) == 5
    # 手札5枚でジャッジマン → 4枚戻して4枚引く＝増減なし
    assert DO.after_refresh(10, hand=5, draw=4) == 10


def test_opponent_stamp_does_not_discard_the_played_card_from_my_hand():
    """相手が打った札は**相手の**手札から出るので、自分の手札は −1 しない。

    自分が打つ: 山札 += (H−1) − 5   /   相手が打つ: 山札 += H − 2
    この非対称を取り違えると相手ターンの符号が1枚ずれる。
    """
    mine = DO.simulate(10, [DO.Step("play", DO.UNFAIR_STAMP, hand=6)])["deck"]
    theirs = DO.simulate(10, [DO.Step("opp_play", DO.UNFAIR_STAMP, hand=6)])["deck"]
    assert mine == 10 + 6 - 1 - 5 == 10
    assert theirs == 10 + 6 - 2 == 14


def test_tr_archer_gives_me_three():
    """ロケット団のアーチャー(1217): 相手が打つと自分は3枚引く。"""
    assert DO.OPP_REFRESH_DRAW_TO_ME[DO.TR_ARCHER] == 3
    assert DO.simulate(10, [DO.Step("opp_play", DO.TR_ARCHER, hand=5)])["deck"] == 12


# ---------------------------------------------------------------- サーチ・特性

def test_search_nominal_costs():
    """名目コスト（効果テキストの上限）。"""
    assert DO.SEARCH_COST[DO.BUG_CATCHING_SET] == 2
    assert DO.SEARCH_COST[DO.DAWN] == 3
    for cid in (DO.POKE_PAD, DO.ULTRA_BALL, DO.TERA_ORB, DO.POKEGEAR):
        assert DO.SEARCH_COST[cid] == 1
    assert DO.ATTACK_SEARCH_COST[DO.TRAVERSE_TIME] == 3


def test_deck_neutral_cards_change_nothing():
    """夜のタンカ・スイレン・ボスの指令はトラッシュ/場だけを触る＝山札は不変。"""
    for cid in (DO.NIGHT_STRETCHER, DO.LANAS_AID, DO.BOSS_ORDERS):
        assert DO.simulate(15, [DO.Step("play", cid, hand=5)])["deck"] == 15


def test_search_clipped_by_deck_size():
    """山札が足りなければその分だけ縮む（負にならない）。"""
    assert DO.simulate(1, [DO.Step("play", DO.BUG_CATCHING_SET, hand=4)])["deck"] == 0
    assert DO.simulate(0, [DO.Step("play", DO.DAWN, hand=4)])["deck"] == 0


def test_ability_draw_table():
    """みどりのまい=1 / じゅくせいチャージ=0 / さかてにとる=3。"""
    assert DO.simulate(10, [DO.Step("ability", DO.OGERPON_EX)])["deck"] == 9
    assert DO.simulate(10, [DO.Step("ability", DO.HYDRAPPLE_EX)])["deck"] == 10
    assert DO.simulate(10, [DO.Step("ability", DO.FEZANDIPITI_EX)])["deck"] == 7


def test_realized_yield_override():
    """実現照合では「実際に何枚取ったか」を条件に与えられる（Step.n）。"""
    assert DO.simulate(
        10, [DO.Step("play", DO.BUG_CATCHING_SET, hand=4, n=1)])["deck"] == 9
    assert DO.simulate(
        10, [DO.Step("play", DO.BUG_CATCHING_SET, hand=4, n=0)])["deck"] == 10


def test_prizes_per_step_overrides_default():
    """ターン中にサイドを取るとリーリエの分岐が変わる。手ごとの prizes が勝つ。"""
    # 既定 my_prizes=6（8枚ドロー）だが、この手は prizes=5 なので6枚ドロー
    got = DO.simulate(20, [DO.Step("play", DO.LILLIE, hand=7, prizes=5)],
                      my_prizes=6)["deck"]
    assert got == 20 + 7 - 1 - 6 == 20


# ---------------------------------------------------------------- 順序と合成

def test_order_matters_for_refresh_then_search():
    """リーリエ→サーチ と サーチ→リーリエ は結果が違う（手札が変わるため）。

    実現照合では**実際の打順**を使わなければならない。
    """
    a = DO.simulate(20, [DO.Step("play", DO.LILLIE, hand=8, prizes=4),
                         DO.Step("play", DO.POKE_PAD, hand=6, prizes=4)])["deck"]
    b = DO.simulate(20, [DO.Step("play", DO.POKE_PAD, hand=8, prizes=4),
                         DO.Step("play", DO.LILLIE, hand=8, prizes=4)])["deck"]
    assert a == 20 + 8 - 1 - 6 - 1 == 20
    assert b == 20 - 1 + 8 - 1 - 6 == 20
    # ここは同値になるが、手札枚数がずれるケースでは差が出る
    c = DO.simulate(20, [DO.Step("play", DO.LILLIE, hand=8, prizes=4),
                         DO.Step("play", DO.POKE_PAD, hand=7, prizes=4)])["deck"]
    assert c == 20


def test_turn_composition_example_from_knowledge_base():
    """知識ベースの検算例に相当する合成（必須ドロー＋みどりのまい×2＋リーリエ）。"""
    steps = [DO.Step("draw", n=1),
             DO.Step("ability", DO.OGERPON_EX),
             DO.Step("ability", DO.OGERPON_EX),
             DO.Step("play", DO.LILLIE, hand=9, prizes=3)]
    out = DO.simulate(30, steps, my_prizes=3)
    assert [t["delta"] for t in out["trace"]] == [-1, -1, -1, 2]
    assert out["deck"] == 29


# ---------------------------------------------------------------- 追跡器

def test_deck_tracker_counts_only_deck_moves():
    tr = DO.DeckTracker(0, deck0=10)
    tr.hand = 3
    tr.feed({"type": DO.T_DRAW, "playerIndex": 0})
    assert (tr.deck, tr.hand) == (9, 4)
    tr.feed({"type": DO.T_MOVE, "playerIndex": 0, "fromArea": 2, "toArea": 1})
    assert (tr.deck, tr.hand) == (10, 3)
    tr.feed({"type": DO.T_MOVE, "playerIndex": 1, "fromArea": 1, "toArea": 2})
    assert (tr.deck, tr.hand) == (10, 3)          # 相手の移動は無視
    tr.feed({"type": DO.T_PLAY, "playerIndex": 0, "cardId": DO.LILLIE})
    assert (tr.deck, tr.hand) == (10, 2)


def test_context_ko_flag_is_one_turn_only():
    """「前の相手の番にきぜつ」は1ターン限定。次の自分の番では落ちる。"""
    ctx = DO.DeckoutContext(0)
    ctx.feed({"type": DO.T_TURN_START, "playerIndex": 1})       # 相手の番
    ctx.feed({"type": DO.T_MOVE, "playerIndex": 0, "serial": 1,
              "fromArea": 4, "toArea": 3})                      # 自分のポケがトラッシュへ
    ctx.feed({"type": DO.T_TURN_START, "playerIndex": 0})       # 自分の番
    assert ctx.ko_last_opp_turn is True
    ctx.feed({"type": DO.T_TURN_START, "playerIndex": 1})
    ctx.feed({"type": DO.T_TURN_START, "playerIndex": 0})
    assert ctx.ko_last_opp_turn is False


def test_context_ignores_ko_on_my_own_turn():
    """自分の番に自分のポケモンが落ちても「前の相手の番」ではない。"""
    ctx = DO.DeckoutContext(0)
    ctx.feed({"type": DO.T_TURN_START, "playerIndex": 0})
    ctx.feed({"type": DO.T_MOVE, "playerIndex": 0, "serial": 1,
              "fromArea": 4, "toArea": 3})
    ctx.feed({"type": DO.T_TURN_START, "playerIndex": 1})
    ctx.feed({"type": DO.T_TURN_START, "playerIndex": 0})
    assert ctx.ko_last_opp_turn is False


def test_budew_item_lock_is_one_turn_only():
    ctx = DO.DeckoutContext(0)
    ctx.feed({"type": DO.T_TURN_START, "playerIndex": 1})
    ctx.feed({"type": DO.T_ATTACK, "playerIndex": 1, "cardId": DO.BUDEW})
    ctx.feed({"type": DO.T_TURN_START, "playerIndex": 0})
    assert ctx.items_blocked is True
    ctx.feed({"type": DO.T_TURN_START, "playerIndex": 1})
    ctx.feed({"type": DO.T_TURN_START, "playerIndex": 0})
    assert ctx.items_blocked is False


# ---------------------------------------------------------------- 残りプール

def test_deck_list_is_60_cards():
    assert len(DO.deck_ids()) == 60


def _obs(deck: int, hand: list[int], discard: list[int] | None = None,
         prize: int = 6, active: list[int] | None = None) -> dict:
    """最小の観測を組む（プールの整合テスト用）。"""
    def card(i):
        return {"id": i, "serial": 0, "playerIndex": 0}
    return {"current": {
        "turn": 3, "turnActionCount": 0, "yourIndex": 0,
        "supporterPlayed": False, "energyAttached": False,
        "stadium": [], "looking": None,
        "players": [{
            "active": [{"id": (active or [149])[0], "serial": 1,
                        "playerIndex": 0, "hp": 40, "maxHp": 40,
                        "energies": [], "energyCards": [], "tools": [],
                        "preEvolution": []}],
            "bench": [], "benchMax": 5, "deckCount": deck,
            "discard": [card(i) for i in (discard or [])],
            "prize": [None] * prize, "handCount": len(hand),
            "hand": [card(i) for i in hand],
        }, {"active": [], "bench": [], "benchMax": 5, "deckCount": 40,
            "discard": [], "prize": [None] * 6, "handCount": 0, "hand": []}],
    }}


def test_remaining_pool_is_60_minus_visible():
    hand = [1, 1, 1094, 1227, 96]
    obs = _obs(deck=48, hand=hand, discard=[1121], active=[149], prize=6)
    # 60 − 手札5 − 場1 − トラッシュ1 = 53 = 山札48 + サイド6 → 54 なので不整合
    pool = DO.remaining_pool(obs)
    assert pool["pool_n"] == 53
    assert pool["consistent"] is False
    # 山札47 + サイド6 = 53 なら整合する
    pool2 = DO.remaining_pool(_obs(deck=47, hand=hand, discard=[1121],
                                   active=[149], prize=6))
    assert pool2["consistent"] is True


def test_dawn_yield_is_zero_when_no_stage_left_in_pool():
    """2進化が1枚もプールに無ければヒカリは2枚しか取れない（上界が縮む）。"""
    # 2進化 4枚（150×2・710×2）を全部トラッシュへ送る
    discard = [150, 150, 710, 710]
    hand = [1]
    obs = _obs(deck=60 - 1 - 1 - len(discard) - 6, hand=hand, discard=discard,
               active=[149], prize=6)
    pool = DO.remaining_pool(obs)
    assert pool["consistent"] is True
    y = DO.search_yield(DO.DAWN, pool)
    assert y["hi"] == 2                      # たね・1進化のみ
    assert y["detail"]["stage2"]["targets"] == 0


def test_costs_from_pool_falls_back_when_inconsistent():
    obs = _obs(deck=48, hand=[1, 1, 1094, 1227, 96], discard=[1121],
               active=[149], prize=6)
    pool = DO.remaining_pool(obs)
    assert pool["consistent"] is False
    assert DO.costs_from_pool(pool) == DO.SEARCH_COST


# ---------------------------------------------------------------- 前向き予測

def test_predict_max_is_do_nothing_line():
    """max は「山札を1枚も使わない線」。サポートで純増できるならそちらを採る。"""
    obs = _obs(deck=5, hand=[1227, 1, 1, 1, 1, 1, 1, 1, 1], prize=4,
               active=[149], discard=[])
    res = DO.board_resources(obs, None)
    out = DO.predict(res, None)
    # 手札9枚でリーリエ → 5 + 9 − 1 − 6 = 7 枚（純増）
    assert out["max"] == 7
    assert out["max_choice"] == DO.LILLIE


def test_f7_shape_and_range():
    """f7 は4列・すべて [0,1]（C1 のエンコーダがそのまま結合できる形）。"""
    obs = _obs(deck=20, hand=[1227, 1, 1094, 96], prize=4)
    f = DO.deckout_state_features(obs)
    assert f.shape == (DO.DECKOUT_STATE_DIM,) == (4,)
    assert f.dtype.name == "float32"
    assert all(0.0 <= float(x) <= 1.0 for x in f)


def test_f7d_implies_f7c():
    """回避不能（f7d）なら必ず警戒（f7c）も立つ＝はしごの整合性。"""
    for deck in range(0, 12):
        obs = _obs(deck=deck, hand=[1227, 1], prize=4)
        f = DO.deckout_state_features(obs)
        if f[3] > 0:
            assert f[2] > 0, f"deck={deck} で f7d=1 なのに f7c=0"


def test_f7_flags_monotone_in_deck_count():
    """**C1 の境界編集追随テストが参照する契約**: 山札を増やすとフラグは
    単調非増加（安全になる方向にしか動かない）。"""
    base = _obs(deck=0, hand=[1094, 1152, 1, 1], prize=4)
    prev_c = prev_d = 1.0
    for deck in range(0, 25):
        obs = _obs(deck=deck, hand=[1094, 1152, 1, 1], prize=4)
        f = DO.deckout_state_features(obs)
        assert f[2] <= prev_c, f"deck={deck} で f7c が増えた"
        assert f[3] <= prev_d, f"deck={deck} で f7d が増えた"
        prev_c, prev_d = float(f[2]), float(f[3])
    assert base is not None


def test_deckout_boundary_reports_exact_threshold():
    """閾値以下でだけフラグが立つ（`flag == (deck <= threshold)`）。"""
    obs = _obs(deck=12, hand=[1094, 1152, 1, 1], prize=4)
    b = DO.deckout_boundary(obs, max_deck=30)
    assert b["monotone_nonsafe"] and b["monotone_critical"]
    thr = b["threshold_nonsafe"]
    for c in b["curve"]:
        assert c["nonsafe"] == int(c["deck"] <= thr), c


def test_calibrated_floor_is_non_negative_and_bucketed():
    assert DO.calibrated_floor(3, 0) == 0                 # 3 − 9 → 0 で止まる
    assert DO.calibrated_floor(20, 0) == 20 - DO.FLOOR_QUANTILE_BY_NEW_CARDS["0"]
    assert DO.calibrated_floor(20, 2) == 20 - DO.FLOOR_QUANTILE_BY_NEW_CARDS["1-3"]
    assert DO.calibrated_floor(20, 5) == 20 - DO.FLOOR_QUANTILE_BY_NEW_CARDS["4-6"]
    assert DO.calibrated_floor(20, 9) == 20 - DO.FLOOR_QUANTILE_BY_NEW_CARDS["7+"]


def test_f7_works_without_log_context():
    """`ctx` 無しでも例外なく動く（実測でフラグ性能も落ちない）。"""
    obs = _obs(deck=8, hand=[1227, 1, 1094], prize=3)
    a = DO.deckout_state_features(obs, None)
    b = DO.deckout_state_features(obs, DO.DeckoutContext(0))
    assert a.shape == b.shape


def test_risk_level_critical_only_when_no_line_survives():
    """山札0でも手札が厚ければリーリエで生き延びる＝CRITICALではない。"""
    obs = _obs(deck=0, hand=[1227, 1, 1, 1, 1, 1, 1, 1, 1], prize=4)
    risk = DO.deckout_risk(obs, None)
    assert risk["max"] > 0
    assert risk["level"] != "CRITICAL"
    assert risk["recovery_available"] is True
    # 手札が薄いと回復できない
    obs2 = _obs(deck=0, hand=[1227, 1], prize=4)
    risk2 = DO.deckout_risk(obs2, None)
    assert risk2["max"] == 0
    assert risk2["level"] == "CRITICAL"
    assert risk2["recovery_available"] is False


# ================================================================ 節約オーバーライド
# orders REV:3 / D21。**候補マスクの端例**と**非常時の教師同一性**を固定する。

from ptcg_rl.board_reading import deckout_override as OV   # noqa: E402


class _View:
    """DecisionView の最小モック（carrier.py の同名フィールドだけ持つ）。"""

    def __init__(self, obs, chosen, scores, context=0, min_count=1, max_count=1):
        self.obs = obs
        self.chosen = list(chosen)
        self.scores = list(scores)
        self.context = context
        self.min_count = min_count
        self.max_count = max_count
        self.index = 0
        self.turn = int(obs["current"]["turn"])
        self.side = 0


def _obs_opts(deck, hand, options, prize=4, bench=None, active=149):
    """観測＋選択肢を組む。hand は cardId のリスト。"""
    o = _obs(deck=deck, hand=hand, prize=prize, active=[active])
    cur = o["current"]
    ps = cur["players"][0]
    ps["bench"] = [{"id": b, "serial": 100 + i, "playerIndex": 0, "hp": 210,
                    "maxHp": 210, "energies": [], "energyCards": [],
                    "tools": [], "preEvolution": []}
                   for i, b in enumerate(bench or [])]
    cur["players"][1]["active"] = [{"id": 756, "serial": 900, "playerIndex": 1,
                                    "hp": 200, "maxHp": 200, "energies": [],
                                    "energyCards": [], "tools": [],
                                    "preEvolution": []}]
    o["select"] = {"type": 0, "context": 0, "minCount": 1, "maxCount": 1,
                   "option": options}
    return o


def _always_fire(level="CRITICAL"):
    return lambda obs: {"level": level, "default": 0, "max": 0}


def test_override_off_is_identical_to_teacher():
    """OFF は常に None（教師そのまま）。不変条件の最小単位。"""
    obs = _obs_opts(3, [1094, 1], [{"type": 7, "index": 0},
                                   {"type": 14}])
    h = OV.FrugalOverride(enabled=False, risk_fn=_always_fire())
    assert h(_View(obs, [0], [100.0, 1.0])) is None
    assert h.log == []


def test_override_swaps_search_to_next_best():
    """サーチを止めて教師スコア次善（ここではターン終了）へ差し替える。"""
    obs = _obs_opts(3, [1094, 1], [{"type": 7, "index": 0}, {"type": 14}])
    h = OV.FrugalOverride(risk_fn=_always_fire())
    out = h(_View(obs, [0], [100.0, 1.0]))
    assert out == [1]
    assert h.swaps[0]["detail"]["reason"] == "search:1094"


def test_override_does_not_fire_when_risk_is_safe():
    obs = _obs_opts(30, [1094, 1], [{"type": 7, "index": 0}, {"type": 14}])
    h = OV.FrugalOverride(risk_fn=lambda o: {"level": "SAFE"})
    assert h(_View(obs, [0], [100.0, 1.0])) is None
    assert h.n_fired == 0


def test_override_never_touches_attack_evolve_attach_retreat():
    """攻撃・進化・装着・にげるは**絶対に触らない**（発火中でも）。"""
    for opt in ({"type": 13, "attackId": 195}, {"type": 9, "index": 0},
                {"type": 8, "area": 2, "index": 0, "inPlayArea": 4,
                 "inPlayIndex": 0}, {"type": 12}):
        obs = _obs_opts(1, [1094, 1], [opt, {"type": 14}])
        h = OV.FrugalOverride(risk_fn=_always_fire())
        assert h(_View(obs, [0], [100.0, 1.0])) is None, opt
        assert h.n_fired == 0


def test_override_keeps_lillie_when_net_gain():
    """リーリエがネット増（手札8枚以上）なら温存する。"""
    hand = [1227] + [1] * 8                      # 手札9枚・サイド4 → draw 6
    obs = _obs_opts(5, hand, [{"type": 7, "index": 0}, {"type": 14}], prize=4)
    gain, deck, after = OV.refresh_is_net_gain(obs, DO.LILLIE)
    assert (deck, after, gain) == (5, 5 + 9 - 1 - 6, True)
    h = OV.FrugalOverride(risk_fn=_always_fire())
    assert h(_View(obs, [0], [100.0, 1.0])) is None


def test_override_masks_lillie_when_net_loss():
    hand = [1227, 1, 1]                          # 手札3枚 → 3−1−6 = 減る
    obs = _obs_opts(20, hand, [{"type": 7, "index": 0}, {"type": 14}], prize=4)
    h = OV.FrugalOverride(risk_fn=_always_fire())
    out = h(_View(obs, [0], [100.0, 1.0]))
    assert out == [1]
    assert h.swaps[0]["detail"]["reason"].startswith("refresh_net_loss:1227")


def test_override_masks_lillie_when_net_zero():
    """**境界**: ネット0はマスク側（「ネット増のみ温存」の字義どおり）。"""
    hand = [1227] + [1] * 6                      # 手札7枚・サイド4 → 7−1−6 = 0
    obs = _obs_opts(10, hand, [{"type": 7, "index": 0}, {"type": 14}], prize=4)
    gain, deck, after = OV.refresh_is_net_gain(obs, DO.LILLIE)
    assert (deck, after, gain) == (10, 10, False)
    h = OV.FrugalOverride(risk_fn=_always_fire())
    assert h(_View(obs, [0], [100.0, 1.0])) == [1]


def test_override_lillie_net_gain_boundary_with_six_prizes():
    """サイド残6枚は8枚ドローなので、純増には手札10枚が必要。"""
    hand9 = [1227] + [1] * 8
    obs9 = _obs_opts(10, hand9, [{"type": 7, "index": 0}, {"type": 14}], prize=6)
    assert OV.refresh_is_net_gain(obs9, DO.LILLIE)[0] is False   # 9−1−8 = 0
    hand10 = [1227] + [1] * 9
    obs10 = _obs_opts(10, hand10, [{"type": 7, "index": 0}, {"type": 14}], prize=6)
    assert OV.refresh_is_net_gain(obs10, DO.LILLIE)[0] is True    # 10−1−8 = +1


def test_override_green_dance_protected_by_default():
    """みどりのまい（装着＋1ドロー）は既定で触らない（Q-C6-002）。"""
    opts = [{"type": 10, "area": 5, "index": 0}, {"type": 14}]
    obs = _obs_opts(2, [1], opts, bench=[96])
    h = OV.FrugalOverride(risk_fn=_always_fire())
    assert h(_View(obs, [0], [100.0, 1.0])) is None
    h2 = OV.FrugalOverride(mask_green_dance=True, risk_fn=_always_fire())
    assert h2(_View(obs, [0], [100.0, 1.0])) == [1]


def test_override_masks_fezandipiti_pure_draw():
    """さかてにとる（純ドロー3枚）は装着を伴わないのでマスク対象。"""
    opts = [{"type": 10, "area": 5, "index": 0}, {"type": 14}]
    obs = _obs_opts(2, [1], opts, bench=[140])
    h = OV.FrugalOverride(risk_fn=_always_fire())
    assert h(_View(obs, [0], [100.0, 1.0])) == [1]


def test_override_never_masks_hydrapple_ability():
    """じゅくせいチャージは山札を減らさないので消費分類に入らない。"""
    opts = [{"type": 10, "area": 4, "index": 0}, {"type": 14}]
    obs = _obs_opts(2, [1], opts, active=150)
    h = OV.FrugalOverride(risk_fn=_always_fire())
    assert h(_View(obs, [0], [100.0, 1.0])) is None


def test_override_no_alternative_means_no_intervention():
    """全候補がマスク対象なら介入しない（空の出力を作らない）。"""
    opts = [{"type": 7, "index": 0}, {"type": 7, "index": 1}]
    obs = _obs_opts(2, [1094, 1152], opts)
    h = OV.FrugalOverride(risk_fn=_always_fire())
    assert h(_View(obs, [0], [100.0, 50.0])) is None


def test_override_skips_multi_select():
    opts = [{"type": 7, "index": 0}, {"type": 14}]
    obs = _obs_opts(2, [1094, 1], opts)
    h = OV.FrugalOverride(risk_fn=_always_fire())
    assert h(_View(obs, [0], [100.0, 1.0], min_count=1, max_count=2)) is None


def test_override_ignores_non_main_context():
    opts = [{"type": 3, "area": 1, "index": 0}]
    obs = _obs_opts(2, [1094], opts)
    h = OV.FrugalOverride(risk_fn=_always_fire())
    assert h(_View(obs, [0], [1.0], context=7)) is None


def test_override_stable_rank_matches_teacher_tiebreak():
    """同点は小さい index 優先（教師 `sorted_scores` と同一規則）。"""
    assert OV._stable_rank([1.0, 5.0, 5.0, 2.0]) == [1, 2, 3, 0]


def test_override_exception_falls_back_to_teacher():
    """リスク判定が落ちても教師の選択を返し、件数を残す（握り潰さない）。"""
    def boom(obs):
        raise RuntimeError("boom")
    obs = _obs_opts(2, [1094, 1], [{"type": 7, "index": 0}, {"type": 14}])
    h = OV.FrugalOverride(risk_fn=boom)
    assert h(_View(obs, [0], [100.0, 1.0])) is None
    assert h.counts.get("error") == 1


def test_override_per_turn_swap_cap():
    """同一ターンで上限を超えたら介入を諦める（ループ防止の安全弁）。"""
    obs = _obs_opts(3, [1094, 1], [{"type": 7, "index": 0}, {"type": 14}])
    h = OV.FrugalOverride(risk_fn=_always_fire())
    for _ in range(OV.MAX_SWAPS_PER_TURN):
        assert h(_View(obs, [0], [100.0, 1.0])) == [1]
    assert h(_View(obs, [0], [100.0, 1.0])) is None


# ================================================================ 技テーブル（T8）
# orders REV:9（D27）: 束縛は**任意の obs を受け取れる関数**でなければならない。
# 自分側の量（弱点・残HP・どうぐ）は交代で変わるので**キャッシュしてはいけない**。

from ptcg_rl.board_reading import attack_table as AT   # noqa: E402


def _obs_threat(my_active: int, opp_active: int, opp_energies: list[int],
                my_hp: int = 200, my_tools: list[int] | None = None,
                opp_hand: int = 5) -> dict:
    """相手が opp_active で攻撃してくる盤面。my_active を差し替えれば交代後の盤面。"""
    def mon(cid, hp, energies=None, tools=None):
        return {"id": cid, "serial": cid, "playerIndex": 0, "hp": hp,
                "maxHp": hp, "appearThisTurn": False,
                "energies": list(energies or []), "energyCards": [],
                "tools": [{"id": t, "serial": t, "playerIndex": 0}
                          for t in (tools or [])],
                "preEvolution": []}
    return {"current": {
        "turn": 9, "turnActionCount": 0, "yourIndex": 0, "firstPlayer": 0,
        "supporterPlayed": False, "stadiumPlayed": False, "energyAttached": False,
        "stadium": [], "looking": None,
        "players": [
            {"active": [mon(my_active, my_hp, [], my_tools)], "bench": [],
             "benchMax": 5, "deckCount": 20, "discard": [], "prize": [None] * 4,
             "handCount": 5, "hand": []},
            {"active": [mon(opp_active, 300, opp_energies)], "bench": [],
             "benchMax": 5, "deckCount": 20, "discard": [], "prize": [None] * 4,
             "handCount": opp_hand, "hand": None},
        ]}}


def test_threat_bound_accepts_any_obs_and_rereads_my_side():
    """**REV:9 の契約**: 同じ相手・同じ技でも、自分のバトル場を差し替えれば
    弱点/残HP の読み直しにより結果が変わる（＝自分側をキャッシュしていない）。

    190 ブリジュラスex のメタルディフェンダー（鋼・220）に対し、
    弱点が【鋼】のポケモンを出すと打点が2倍になる。
    """
    cards, _ = AT._tables()
    steel = 8
    weak_to_steel = [cid for cid, c in cards.items()
                     if c.weakness is not None and int(c.weakness) == steel
                     and int(c.cardType) == 0]
    assert weak_to_steel, "テストの前提（鋼弱点のポケモンが存在する）が崩れている"
    not_weak = [cid for cid, c in cards.items()
                if int(c.cardType) == 0 and c.weakness is not None
                and int(c.weakness) != steel]
    a = AT.threat_bound(_obs_threat(not_weak[0], 190, [steel] * 3))
    b = AT.threat_bound(_obs_threat(weak_to_steel[0], 190, [steel] * 3))
    assert a["max_now"] == 220, a["max_now"]
    assert b["max_now"] == 440, b["max_now"]        # 弱点×2 を毎回読み直している


def test_threat_bound_is_pure_no_cross_call_state():
    """呼び出し順で結果が変わらない（状態を持ち越していない）。"""
    o1 = _obs_threat(93, 190, [8] * 3)
    o2 = _obs_threat(93, 190, [8])                  # エネ不足 → 撃てない
    first = AT.threat_bound(o1)["max_now"]
    _ = AT.threat_bound(o2)
    again = AT.threat_bound(o1)["max_now"]
    assert first == again


def test_readiness_usable_and_gap():
    """コスト充足は C1 の最大二部マッチングを再利用。gap_k は不足枚数。"""
    mon = {"energies": [8, 8]}
    assert AT.readiness(mon, [8, 8])["usable_now"] is True
    r = AT.readiness(mon, [8, 8, 8])
    assert r["usable_now"] is False and r["gap_k"] == 1 and r["gap_1"] is True
    r2 = AT.readiness(mon, [8, 8, 8, 8, 8])
    assert r2["gap_k"] == 3
    r3 = AT.readiness({"energies": []}, [8])
    assert r3["usable_now"] is False and r3["gap_k"] == 1
    assert AT.readiness(None, [8])["usable_now"] is False


def test_readiness_colorless_is_payable_by_any_color():
    """無色コストは任意の色で支払える（0 = COLORLESS）。"""
    assert AT.readiness({"energies": [1, 1, 1]}, [0, 0, 0])["usable_now"] is True


def test_threat_bound_unusable_attack_excluded_from_max_now():
    o = _obs_threat(93, 190, [8])                   # 鋼1個では 鋼鋼鋼 は撃てない
    r = AT.threat_bound(o)
    assert r["max_now"] == 0
    assert r["max_gap1"] == 0                       # あと2枚必要なので gap1 でも不可


def test_empirical_bound_margin_by_observation_count():
    """観測数に応じた余裕（n≥100→+0 / 20〜99→+30 / 1〜19→max(実測,印刷×2)+60）。"""
    AT.EMPIRICAL[999901] = (100, 150, 0, 90)
    AT.EMPIRICAL[999902] = (100, 50, 0, 90)
    AT.EMPIRICAL[999903] = (100, 5, 0, 90)
    try:
        assert AT.empirical_bound(999901)["bound"] == 100
        assert AT.empirical_bound(999902)["bound"] == 130
        assert AT.empirical_bound(999903, printed=80)["bound"] == 220
        assert AT.empirical_bound(999999)["layer"] == "unknown"
    finally:
        for k in (999901, 999902, 999903):
            AT.EMPIRICAL.pop(k, None)


def test_damage_counter_attacks_ignore_weakness_and_modifiers():
    """ダメカン系（1072 ハンドパワー）は弱点・抵抗・加算修整のいずれも乗らない。"""
    cards, _ = AT._tables()
    psy = 5
    weak_to_psy = next((cid for cid, c in cards.items()
                        if c.weakness is not None and int(c.weakness) == psy
                        and int(c.cardType) == 0), None)
    if weak_to_psy is None:
        return
    o = _obs_threat(weak_to_psy, 743, [psy], opp_hand=7)
    t = AT.threat_damage(o, 1, 1072)
    assert t["main"] == 20 * 7          # 弱点で2倍にならない
    assert t["add"] == 0


def test_apostrophe_normalisation():
    """カード名のアポストロフィ異体を畳む（実測で3度踏んだ罠）。"""
    assert AT._norm("Iono’s Voltorb") == "Iono's Voltorb"
    assert AT._norm("Hop's Phantump") == "Hop's Phantump"


# ---------------------------------------------------------------------------
# C7（orders REV:10）: 全コーパス照合 16,888試合で見つけた層1の欠陥5件を固定する。
# いずれも「静かに間違える」型なので、テストで戻り止めをしておく。
# ---------------------------------------------------------------------------

def test_no_weakness_attack_still_gets_additive_modifiers():
    """「弱点・抵抗力を計算しない」は**加算修整までは否定していない**。

    旧実装は `NO_WEAKNESS` の技で `add` ごと 0 にしていた（980 コスモビームの
    残差 +30/+60/+90 の一因）。本文（JP_Card_Data.csv）が否定するのは弱点と抵抗力だけ。
    """
    assert 980 in AT.NO_WEAKNESS
    assert 1072 in AT.NO_MODIFIER          # ダメカンは「ダメージ」ではない
    assert 980 not in AT.NO_MODIFIER
    assert 183 not in AT.NO_WEAKNESS       # ベンチのみ非適用＝バトル場には弱点が乗る


def test_ability_lock_stadium_suppresses_colorless_ability_modifier():
    """1256 ロケット団の監視塔 は【無】ポケモンの**特性**を消す。

    304 ホップのカビゴン（【無】・特性で +30）は、このスタジアムの下では効かない。
    ★実測の残差 −30 からたどって見つけた機構。
    """
    o = _obs_threat(93, 879, [5, 5, 5], opp_hand=5)
    opp = o["current"]["players"][1]
    opp["bench"] = [{"id": 304, "serial": 304, "playerIndex": 1, "hp": 150,
                     "maxHp": 150, "energies": [], "energyCards": [],
                     "tools": [], "preEvolution": []}]
    base = AT.additive_bonus(o, 1, check_conditions=True)
    assert 304 in base[1], base
    o["current"]["stadium"] = [{"id": 1256, "serial": 1256, "playerIndex": 1}]
    locked = AT.additive_bonus(o, 1, check_conditions=True)
    assert 304 not in locked[1]
    assert locked[0] == base[0] - 30


def test_cost_reducer_tool_makes_attack_usable():
    """1171 ホップのこだわりハチマキ は【無】1個ぶんコストを軽くする。

    未実装のときは T9-③（使われた技が usable_now か）の違反 4,059件のうち
    **3,849件（94.8%）**がこの1枚だった。
    """
    mon = {"id": 879, "energies": [5], "tools": []}          # 超1個
    assert AT.readiness(mon, [5, 0])["usable_now"] is False  # 超＋無 は払えない
    mon_band = {"id": 879, "energies": [5],
                "tools": [{"id": 1171, "serial": 1, "playerIndex": 0}]}
    r = AT.readiness(mon_band, [5, 0])
    assert r["usable_now"] is True and r["cost_reduced"] == 1
    # 色指定の枠は軽減されない（【無】枠だけ）
    assert AT.readiness(mon_band, [5, 5])["usable_now"] is False
    # 「ホップの」以外には効かない
    assert AT.readiness({"id": 93, "energies": [5],
                         "tools": [{"id": 1171, "serial": 1, "playerIndex": 0}]},
                        [5, 0])["usable_now"] is False


def test_choice_and_coin_attacks_point_vs_bound():
    """相手の選択・乱数で決まる技は **点＝最頻値 / 上界＝別値** を返す。

    608 は実測 5,231/6,988 が k=0（相手はほぼ捨てない）、上界は k=2。
    1092 のコインは点予測不可なので、上界を層2の経験上界（実測 max 750）へ委ねる。
    """
    o = _obs_threat(93, 431, [5, 5, 0], opp_hand=5)
    t = AT.threat_damage(o, 1, 608, apply_weakness=False)
    assert t["main"] == 160                       # k=0（点）
    assert t["main_bound"] == 160 + 120           # k=2（上界）
    o2 = _obs_threat(93, 756, [0, 0, 0], opp_hand=5)
    t2 = AT.threat_damage(o2, 1, 1092, apply_weakness=False)
    assert t2["main"] == 200                      # 表0回（最頻値）
    assert t2["main_bound"] >= 750                # 経験上界（実測 max）


def test_split_of_matches_c1_battery():
    """照合器の分割は C1 `battery.split_of` と**同一規則**でなければならない。"""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "_c7_verify", Path(__file__).resolve().parent.parent
        / "scripts/run_attack_table_verify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from ptcg_rl.board_reading.battery import split_of as c1_split
    for k in ("episode-1", "episode-2", "abc", "zzz", "80406484"):
        assert mod.split_of(k) == c1_split(k), k


def test_sub_modifiers_table_is_data_only():
    """軽減39枚は**表として持つが層1では適用しない**（親裁定 REV:7）。

    表がダメージ計算に混入していないことを固定する
    （混入すると束縛が下振れし、逃げ信号で最も危険な向きに外れる）。
    """
    assert len(AT.SUB_MODIFIERS) == 39
    assert 1244 in AT.SUB_MODIFIERS                # フルメタルラボ（残差−30の主機構）
    o = _obs_threat(190, 190, [8, 8, 8])           # 鋼 vs 鋼
    before = AT.threat_damage(o, 1, 253)["main"]
    o["current"]["stadium"] = [{"id": 1244, "serial": 1244, "playerIndex": 1}]
    after = AT.threat_damage(o, 1, 253)["main"]
    assert before == after                         # 軽減は計算に入っていない


# ---------------------------------------------------------------------------
# C7（orders REV:11・残タスク5）: 層1を上位39技へ拡張 ＋ 尾部の経験上界 ＋ 未観測フラグ。
# ---------------------------------------------------------------------------

def test_layer1_covers_top39_and_tail_tables_present():
    """層1は上位39技（コーパス被覆 95.07%）。尾部は2枚の経験上界表を持つ。"""
    assert len(AT.LAYER1) == 39
    assert len(AT.EMPIRICAL) == len(AT.EMPIRICAL_WF) == 215
    for aid in (1488, 583, 982, 153):          # 拡張で入った代表
        assert aid in AT.LAYER1


def test_empirical_bound_takes_max_of_raw_and_weakness_free():
    """経験上界は「生の実測max」と「素の実測max×盤面の弱点倍率」の**大きい方**。

    実測（T9-②・train で作り test で評価）: 生のみ 0.0300% / 素のみ 0.0370% /
    **max を採ると 0.0150%** と半減した。破れる集合が違うので max が支配する。
    """
    AT.EMPIRICAL[999911] = (200, 500, 0, 180)
    AT.EMPIRICAL_WF[999911] = (150, 500, 0, 140)
    try:
        assert AT.empirical_bound(999911, weakness_mult=1)["bound"] == 200
        assert AT.empirical_bound(999911, weakness_mult=2)["bound"] == 300
    finally:
        AT.EMPIRICAL.pop(999911, None)
        AT.EMPIRICAL_WF.pop(999911, None)


def test_copy_attack_pokemon_raises_has_unknown():
    """ワザをコピーするポケモンは `has_unknown` を立てる（Q-C7-002 の A 案）。

    434 ロケット団のミミッキュは「相手のバトル場の『テラスタル』のポケモンが持つワザ」を
    使うので、**そのカードが持つ技の列挙では脅威を取りこぼす**。数値は出せないため
    未知として印だけ立てる（保守化）。
    """
    plain = AT.threat_bound(_obs_threat(93, 190, [8] * 3))
    assert plain["has_unknown"] is False
    copier = AT.threat_bound(_obs_threat(93, 434, [5, 0]))
    assert copier["has_unknown"] is True
    row = [r for r in copier["per_attack"] if r["attack_id"] == -1]
    assert row and row[0]["copy_source"] == 434 and row[0]["damage"] is None


def test_main_expected_subtracts_reduction_but_main_does_not():
    """Q-C7-001 = B: `main_expected` だけが軽減を引く。`main`/`main_bound` は無改変。"""
    o = _obs_threat(190, 121, [5, 5])          # 防御側=自分が 190 ブリジュラスex（鋼）
    o["current"]["stadium"] = [{"id": 1244, "serial": 1244, "playerIndex": 1}]
    t = AT.threat_damage(o, 1, 154)            # 154 ファントムダイブ
    assert t["reduction"] == 30 and 1244 in t["reduction_ids"]
    assert t["main_expected"] == t["main"] - 30
    assert t["main_bound"] >= t["main"]        # 束縛は軽減を引かない（保守側）


def test_reduction_not_applied_to_effect_ignoring_attacks():
    """「相手のバトルポケモンにかかっている効果を計算しない」技は軽減を受けない。

    479 グレートシザーが 9,800件で一致率 100.00% だったのは、他の技を 30 過大に
    していた 1244 フルメタルラボの影響を**本文どおり受けていない**から。
    """
    o = _obs_threat(190, 190, [8] * 3)
    o["current"]["stadium"] = [{"id": 1244, "serial": 1244, "playerIndex": 1}]
    t = AT.threat_damage(o, 1, 479)
    assert 479 in AT.IGNORE_DEFENDER_EFFECTS
    assert t["reduction"] == 0 and t["main_expected"] == t["main"]


def test_aura_modifiers_stack_but_self_and_no_stack_do_not():
    """「重ならない」と書いていない場の特性は**枚数ぶん重なる**。

    ★実測: 531 スクリューダイブ（シロナのロズレイド342 が複数体）が
    重ね掛け未実装で **22.87%** しかなく、実装して **98.37%** になった。
    逆に「このポケモンが使うワザ」系（116 等）を重ねると 147 グッドパンチが壊れる。
    """
    def _bench(o, ids):
        o["current"]["players"][1]["bench"] = [
            {"id": i, "serial": 1000 + k, "playerIndex": 1, "hp": 100, "maxHp": 100,
             "energies": [], "energyCards": [], "tools": [], "preEvolution": []}
            for k, i in enumerate(ids)]
        return o
    o1 = _bench(_obs_threat(93, 381, [6, 6]), [342])          # シロナのロズレイド ×1
    o2 = _bench(_obs_threat(93, 381, [6, 6]), [342, 342])     # ×2
    a1 = AT.additive_bonus(o1, 1, check_conditions=True)[0]
    a2 = AT.additive_bonus(o2, 1, check_conditions=True)[0]
    assert a2 == a1 + 30, (a1, a2)
    # 304 ホップのカビゴンは本文が「何匹いても重ならない」と明記
    o3 = _bench(_obs_threat(93, 879, [5]), [304, 304])
    assert AT.additive_bonus(o3, 1, check_conditions=True)[0] == 30
    # 116 イイネイヌは「このポケモン」限定 → 攻撃者自身でなければ乗らない
    o4 = _bench(_obs_threat(93, 879, [5]), [116, 116])
    assert 116 not in AT.additive_bonus(o4, 1, check_conditions=True)[1]


def test_self_state_conditions_that_are_observable():
    """観測から確定できる `COND_SELF_STATE` は実装する（116 は悪エネ付きで +100）。"""
    o = _obs_threat(93, 116, [7, 7])                     # 悪エネ2個
    assert AT.additive_bonus(o, 1, check_conditions=True)[0] == 100
    o2 = _obs_threat(93, 116, [0, 0])                    # 無色エネのみ → 条件不成立
    assert AT.additive_bonus(o2, 1, check_conditions=True)[0] == 0
