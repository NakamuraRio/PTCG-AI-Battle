"""board_reading バッテリーの検定: ラベル復元・分割リーク・編集・プローブ校正。

SDK 非依存の純ロジックだけを検定する（SDK 実データに対する検査は
スモーク実行時の同期点自己検査 sync_mismatches で行う）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ptcg_rl.board_reading import battery, labels, monotonicity  # noqa: E402
from ptcg_rl.board_reading.labels import BOSS_ID  # noqa: E402


# ---------------------------------------------------------------- 分割

def test_split_is_per_game_and_deterministic():
    keys = [f"opp{i % 9}_{20260810 + i}_{i % 2}" for i in range(3000)]
    s1 = [battery.split_of(k) for k in keys]
    s2 = [battery.split_of(k) for k in keys]
    assert s1 == s2, "分割が決定的でない"
    # 同一試合の決定は（定義上）常に同じ分割へ行く＝試合単位分割
    for k in keys[:50]:
        assert len({battery.split_of(k) for _ in range(5)}) == 1
    # 比率がおおむね 70/15/15
    frac = {s: s1.count(s) / len(s1) for s in ("train", "val", "test")}
    assert 0.64 < frac["train"] < 0.76
    assert 0.10 < frac["val"] < 0.20
    assert 0.10 < frac["test"] < 0.20


def test_split_no_overlap_across_splits():
    keys = {f"g{i}" for i in range(1000)}
    by_split: dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for k in keys:
        by_split[battery.split_of(k)].add(k)
    assert not (by_split["train"] & by_split["val"])
    assert not (by_split["train"] & by_split["test"])
    assert not (by_split["val"] & by_split["test"])


# ---------------------------------------------------------------- L2 復元

def _rec(side, timeline, decisions, syncs, winner=0, opponent="mega_lucario"):
    return {
        "meta": {"opponent": opponent, "seed": 1, "side": side,
                 "winner": winner, "first_player": 0, "turns": 5, "steps": 10,
                 "game_key": f"{opponent}_1_{side}"},
        "timeline": timeline,
        "decisions": decisions,
        "opp_sync": syncs,
    }


def _dec(pos, turn=1, ctx=0, serial=None, hp=None):
    return {"pos": pos, "turn": turn, "context": ctx, "select_type": 0,
            "n_options": 2, "active_serial": serial, "active_hp": hp,
            "obs": {}, "chosen": [0]}


def test_l2_draw_play_cycle():
    """相手（p1）がボスを引く→使う。前=無し / 中=有り / 後=無し。"""
    side = 0
    tl = [
        # pos0: 相手がボスを引く（相手視点=DRAW, 自視点=DRAW_REVERSE）
        [{"type": 5, "playerIndex": 1},
         {"type": 4, "playerIndex": 1, "cardId": BOSS_ID, "serial": 101}],
        # pos1: 相手がボスを使う（公開: 両視点 PLAY）
        [{"type": 10, "playerIndex": 1, "cardId": BOSS_ID, "serial": 101},
         {"type": 10, "playerIndex": 1, "cardId": BOSS_ID, "serial": 101}],
    ]
    decs = [_dec(0), _dec(1), _dec(2)]
    rec = _rec(side, tl, decs, syncs=[])
    l2, stats = labels.compute_l2(rec)
    assert l2 == [0, 1, 0]
    assert stats["l2_missing"] == 0


def test_l2_unknown_draw_is_missing_until_sync():
    """相手視点ログの無い引き込み（DRAW_REVERSEのみ）→ 欠測。同期で回復。"""
    side = 0
    tl = [
        [{"type": 5, "playerIndex": 1}, None],                  # 不明な1枚
        [None, None],
    ]
    syncs = [{"pos": 2, "hand": [(50, 111)]}]                   # 真値: ボス無し
    decs = [_dec(1), _dec(2)]
    rec = _rec(side, tl, decs, syncs)
    l2, _ = labels.compute_l2(rec)
    assert l2[0] is None       # 不明札が1枚ある間は absent を確定できない
    assert l2[1] == 0          # 同期後は確定


def test_l2_facedown_leave_keeps_absent_but_kills_present():
    """裏向きで手札から札が出た（どれか不明）: absent は保てるが present は欠測。"""
    side = 0
    # ケースA: known にボスがある状態で裏向き離脱 → present が崩れて欠測
    tl_a = [
        [None, {"type": 4, "playerIndex": 1, "cardId": BOSS_ID, "serial": 7}],
        [{"type": 7, "playerIndex": 1, "fromArea": 2, "toArea": 1}, None],
    ]
    rec = _rec(side, tl_a, [_dec(1), _dec(2)], syncs=[])
    l2, _ = labels.compute_l2(rec)
    assert l2[0] == 1
    assert l2[1] is None
    # ケースB: ボス無しの手札から裏向き離脱 → absent のまま確定
    tl_b = [
        [None, {"type": 4, "playerIndex": 1, "cardId": 999, "serial": 8}],
        [{"type": 7, "playerIndex": 1, "fromArea": 2, "toArea": 1}, None],
    ]
    rec = _rec(side, tl_b, [_dec(2)], syncs=[])
    l2, _ = labels.compute_l2(rec)
    assert l2 == [0]


def test_l2_sync_mismatch_detected():
    """イベント追跡と同期スナップショットが矛盾したら自己検査が数える。"""
    side = 0
    tl = [[None, {"type": 4, "playerIndex": 1, "cardId": 5, "serial": 1}]]
    syncs = [{"pos": 1, "hand": [(2, 6), (3, 7)]}]   # serial 1 が居ない＝矛盾
    rec = _rec(side, tl, [_dec(1)], syncs)
    _, stats = labels.compute_l2(rec)
    assert stats["l2_sync_mismatches"] >= 1


def test_l2_ignores_my_own_hand_events():
    side = 0
    tl = [[{"type": 4, "playerIndex": 0, "cardId": BOSS_ID, "serial": 9}, None]]
    rec = _rec(side, tl, [_dec(1)], syncs=[])
    l2, _ = labels.compute_l2(rec)
    assert l2 == [0], "自分の手札イベントを相手手札に混ぜてはならない"


# ---------------------------------------------------------------- L3

def test_l3_ko_within_next_opp_turn():
    side = 0
    tl = [
        [None, None],                                            # pos0
        [{"type": 16, "playerIndex": 0, "serial": 42, "value": -60}] * 2,  # pos1
        [{"type": 16, "playerIndex": 0, "serial": 42, "value": -60}] * 2,  # pos2
        [{"type": 2, "playerIndex": 0}] * 2,                     # pos3 自分の次ターン
        [{"type": 16, "playerIndex": 0, "serial": 42, "value": -999}] * 2,
    ]
    # hp=120: pos0 決定 → pos1+pos2 で 0 → KO=1
    rec = _rec(side, tl, [_dec(0, serial=42, hp=120)], syncs=[])
    assert labels.compute_l3(rec) == [1]
    # hp=130: 窓内では 10 残る（KO は窓外 pos4）→ 0
    rec = _rec(side, tl, [_dec(0, serial=42, hp=130)], syncs=[])
    assert labels.compute_l3(rec) == [0]
    # アクティブ不在 → None
    rec = _rec(side, tl, [_dec(0, serial=None, hp=None)], syncs=[])
    assert labels.compute_l3(rec) == [None]


def test_l3_serial_handoff_on_devolve():
    side = 0
    tl = [
        [{"type": 13, "playerIndex": 0, "serialBefore": 42, "serialAfter": 43,
          "cardIdBefore": 1, "cardIdAfter": 2}] * 2,
        [{"type": 16, "playerIndex": 0, "serial": 43, "value": -200}] * 2,
    ]
    rec = _rec(side, tl, [_dec(0, serial=42, hp=100)], syncs=[])
    assert labels.compute_l3(rec) == [1]


# ---------------------------------------------------------------- ラベル統合

def test_compute_labels_l1_l4():
    rec = _rec(0, [], [_dec(0)], syncs=[], winner=1, opponent="dragapult")
    labs, _ = labels.compute_labels(rec)
    assert labs[0]["l1_opp_deck"] == labels.LEGACY9.index("dragapult")
    assert labs[0]["l4_win"] == 0
    rec = _rec(0, [], [_dec(0)], syncs=[], winner=-1)
    labs, _ = labels.compute_labels(rec)
    assert labs[0]["l4_win"] is None


# ---------------------------------------------------------------- 編集（T3）

def _obs(me=0, my_prize=3, opp_prize=3, opp_hp=120, opp_maxhp=180,
         hand_ids=(1, 2, 3), deck=30):
    def prize(n):
        return [None] * n
    return {
        "current": {
            "yourIndex": me, "turn": 6,
            "players": [
                {"prize": prize(my_prize), "deckCount": deck,
                 "hand": [{"id": i, "serial": 100 + k}
                          for k, i in enumerate(hand_ids)],
                 "handCount": len(hand_ids),
                 "active": [{"id": 500, "serial": 9, "hp": 200, "maxHp": 200}],
                 "bench": []},
                {"prize": prize(opp_prize), "deckCount": 40,
                 "hand": None, "handCount": 5,
                 "active": [{"id": 600, "serial": 10,
                             "hp": opp_hp, "maxHp": opp_maxhp}],
                 "bench": []},
            ],
        },
        "select": {"option": [], "minCount": 0, "maxCount": 1},
    }


def test_edit_damage():
    e = monotonicity.edit_opp_active_damage(_obs(opp_hp=120))
    assert e["current"]["players"][1]["active"][0]["hp"] == 60
    assert _obs()["current"]["players"][1]["active"][0]["hp"] == 120  # 原本不変
    assert monotonicity.edit_opp_active_damage(_obs(opp_hp=60)) is None  # KO圏除外


def test_edit_prizes():
    e = monotonicity.edit_my_prize_minus(_obs(my_prize=3))
    assert len(e["current"]["players"][0]["prize"]) == 2
    assert monotonicity.edit_my_prize_minus(_obs(my_prize=1)) is None
    e = monotonicity.edit_opp_prize_minus(_obs(opp_prize=2))
    assert len(e["current"]["players"][1]["prize"]) == 1


def test_edit_remove_energy():
    types = {1: 0, 2: 5, 3: 3}          # id2 だけ基本エネ
    e = monotonicity.edit_remove_hand_energy(_obs(hand_ids=(1, 2, 3)), types)
    ids = [c["id"] for c in e["current"]["players"][0]["hand"]]
    assert ids == [1, 3]
    assert e["current"]["players"][0]["handCount"] == 2
    assert monotonicity.edit_remove_hand_energy(
        _obs(hand_ids=(1, 3)), types) is None


def test_edit_deck_minus_endgame_only():
    assert monotonicity.edit_my_deck_minus(_obs(deck=40)) is None   # 終盤帯の外
    assert monotonicity.edit_my_deck_minus(_obs(deck=10)) is None   # 引き切れない
    e = monotonicity.edit_my_deck_minus(_obs(deck=20))
    assert e["current"]["players"][0]["deckCount"] == 10


# ---------------------------------------------------------------- プローブ校正

def test_probe_recovers_signal_and_shuffle_kills_it():
    """信号のある合成データで 保持bit>0、シャッフル対照で ≈0 になること。"""
    from ptcg_rl.board_reading.probes import run_probe
    rng = np.random.default_rng(0)
    n, d = 3000, 16
    x = rng.normal(size=(n, d)).astype(np.float32)
    y = (x[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(np.int64)
    groups = np.array([f"g{i // 10}" for i in range(n)])   # 10決定/試合
    sp = np.array([battery.split_of(g) for g in groups])
    xs = {s: x[sp == s] for s in ("train", "val", "test")}
    ys = {s: y[sp == s] for s in ("train", "val", "test")}
    gs = {s: groups[sp == s] for s in ("train", "val", "test")}
    ts = {s: np.ones((sp == s).sum(), dtype=np.int64) for s in ("train", "val", "test")}
    r = run_probe(xs, ys, gs, ts, n_classes=2, seed=0)
    assert r["retained_bits"] > 0.3
    assert r["auc"] > 0.85
    r0 = run_probe(xs, ys, gs, ts, n_classes=2, seed=0, shuffle_control=True)
    assert abs(r0["retained_bits"]) < 0.05
    assert abs(r0["auc"] - 0.5) < 0.1


def test_prior_ce_bits_matches_entropy_for_balanced():
    from ptcg_rl.board_reading.probes import prior_ce_bits
    y = np.array([0, 1] * 500)
    assert abs(prior_ce_bits(np.array([0.5, 0.5]), y) - 1.0) < 1e-9


def test_auc_binary_perfect_and_random():
    from ptcg_rl.board_reading.probes import auc_binary
    y = np.array([0] * 50 + [1] * 50)
    s = np.concatenate([np.zeros(50), np.ones(50)])
    assert auc_binary(s, y) == 1.0
    assert auc_binary(np.zeros(100), y) == 0.5


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


# =====================================================================
# フェーズ3: 算術ラベル L-A〜L-F（arithmetic_labels.py）
# =====================================================================

from ptcg_rl.board_reading import arithmetic_labels as AL  # noqa: E402

DPT = AL.MEASURED_DRAWS_PER_TURN


def _mon(cid=1, serial=1, hp=100, maxhp=100, energies=()):
    return {"id": cid, "serial": serial, "hp": hp, "maxHp": maxhp,
            "energies": list(energies), "tools": [], "appearThisTurn": False}


def _obs2(my_active=None, opp_active=None, my_bench=(), my_prize=6,
          opp_prize=6, deck=55, me=0):
    players = [None, None]
    players[me] = {"active": [my_active] if my_active else [],
                   "bench": list(my_bench), "hand": [], "handCount": 0,
                   "prize": [None] * my_prize, "deckCount": deck, "discard": []}
    players[1 - me] = {"active": [opp_active] if opp_active else [],
                       "bench": [], "hand": None, "handCount": 5,
                       "prize": [None] * opp_prize, "deckCount": 40, "discard": []}
    return {"current": {"yourIndex": me, "turn": 5, "players": players},
            "select": {"option": [], "minCount": 0, "maxCount": 1}}


# ---------------------------------------------------------------- エネ支払い

def test_can_pay_colorless_and_exact():
    assert AL.can_pay([0], [4])                      # 無色は何でも払える
    assert AL.can_pay([1, 1], [1, 1])
    assert not AL.can_pay([1, 1], [1])               # 枚数不足
    assert not AL.can_pay([1], [2])                  # 型違い
    assert AL.can_pay([], [])                        # コスト0


def test_can_pay_rainbow_and_team_rocket():
    assert AL.can_pay([1, 2], [AL.E_RAINBOW, AL.E_RAINBOW])
    assert AL.can_pay([AL.E_PSYCHIC], [AL.E_TEAM_ROCKET])
    assert AL.can_pay([AL.E_DARKNESS], [AL.E_TEAM_ROCKET])
    assert not AL.can_pay([1], [AL.E_TEAM_ROCKET])   # 草は払えない


def test_can_pay_needs_maximum_matching_not_greedy():
    """貪欲だと落ちる配置: 無色を先に特殊エネで潰すと特定色が払えなくなる。"""
    # コスト [草, 無色] / 装着 [草, 鋼] → 草=草, 無色=鋼 で成立
    assert AL.can_pay([1, 0], [1, 8])
    # コスト [草, 草] / 装着 [草, 鋼] → 不成立
    assert not AL.can_pay([1, 1], [1, 8])


# ---------------------------------------------------------------- クラス変換

def test_turn_class_and_cap():
    assert AL._turn_class(1) == 0
    assert AL._turn_class(3) == 2
    assert AL._turn_class(4) == 3
    assert AL._turn_class(99) == 3          # 4+ に丸める


def test_turns_to_ko():
    assert AL._turns_to_ko(100, 50) == 2
    assert AL._turns_to_ko(101, 50) == 3    # ceil
    assert AL._turns_to_ko(10, 500) == 1    # 最低1ターン
    assert AL._turns_to_ko(100, 0) == AL.INF_TURNS   # 撃てない(E1/E2)


# ---------------------------------------------------------------- ラベル本体

def test_labels_missing_when_no_active(monkeypatch):
    """E3: アクティブ不在なら L-A/L-B/L-C/L-D は欠測。"""
    lab = AL.labels_for_obs(_obs2(my_active=None, opp_active=_mon()), DPT)
    assert lab["la_survive_turns"] == -1
    assert lab["lb_lethal"] == -1
    assert lab["lc_ko_turns"] == -1
    assert lab["ld_race_sign"] == -1
    # E8: hp<=0 も不在扱い
    lab = AL.labels_for_obs(_obs2(_mon(hp=0), _mon()), DPT)
    assert lab["la_survive_turns"] == -1


def test_la_no_opponent_attack_is_4plus(monkeypatch):
    """E1: 相手が撃てない → L-A は 4+。"""
    monkeypatch.setattr(AL, "max_usable_damage",
                        lambda c, apply_weakness_vs=None: 0)
    lab = AL.labels_for_obs(_obs2(_mon(hp=100), _mon(hp=100)), DPT)
    assert lab["la_survive_turns"] == 3
    assert lab["lc_ko_turns"] == 3          # E2
    assert lab["lb_lethal"] == 0


def test_la_lc_arithmetic(monkeypatch):
    """自HP120/相手打点60 → 2ターン。相手HP150/自打点50 → 3ターン。"""
    def dmg(card, apply_weakness_vs=None):
        return 60 if card["serial"] == 2 else 50
    monkeypatch.setattr(AL, "max_usable_damage", dmg)
    lab = AL.labels_for_obs(
        _obs2(_mon(serial=1, hp=120), _mon(serial=2, hp=150)), DPT)
    assert lab["la_survive_turns"] == AL._turn_class(2)
    assert lab["lc_ko_turns"] == AL._turn_class(3)


def test_lb_requires_both_ko_and_prize_out(monkeypatch):
    """L-B は「KOできる」だけでは 1 にならない（サイド取り切りが必要）。"""
    monkeypatch.setattr(AL, "max_usable_damage",
                        lambda c, apply_weakness_vs=None: 200)
    monkeypatch.setattr(AL, "prize_value", lambda c: 1)
    # KO可能だがサイド残6 → 0
    lab = AL.labels_for_obs(_obs2(_mon(), _mon(serial=2, hp=100), my_prize=6), DPT)
    assert lab["lb_lethal"] == 0
    # サイド残1 → 1
    lab = AL.labels_for_obs(_obs2(_mon(), _mon(serial=2, hp=100), my_prize=1), DPT)
    assert lab["lb_lethal"] == 1
    # KO不能 → 0
    monkeypatch.setattr(AL, "max_usable_damage",
                        lambda c, apply_weakness_vs=None: 50)
    lab = AL.labels_for_obs(_obs2(_mon(), _mon(serial=2, hp=100), my_prize=1), DPT)
    assert lab["lb_lethal"] == 0


def test_lb_ex_takes_two_prizes(monkeypatch):
    monkeypatch.setattr(AL, "max_usable_damage",
                        lambda c, apply_weakness_vs=None: 300)
    monkeypatch.setattr(AL, "prize_value", lambda c: 2)      # ex
    lab = AL.labels_for_obs(_obs2(_mon(), _mon(serial=2, hp=100), my_prize=2), DPT)
    assert lab["lb_lethal"] == 1


def test_ld_race_sign(monkeypatch):
    """自分が先に取り切る → faster(0)。遅い → slower(2)。"""
    monkeypatch.setattr(AL, "prize_value", lambda c: 1)
    # 自打点100(相手HP100→1T/KO)・相手打点10(自HP100→10T/KO)、サイド各2
    def dmg(card, apply_weakness_vs=None):
        return 100 if card["serial"] == 1 else 10
    monkeypatch.setattr(AL, "max_usable_damage", dmg)
    lab = AL.labels_for_obs(_obs2(_mon(serial=1, hp=100), _mon(serial=2, hp=100),
                                  my_prize=2, opp_prize=2), DPT)
    assert lab["ld_race_sign"] == 0          # 自分 2T vs 相手 20T
    assert lab["ld_race_diff"] < 0
    # 逆
    def dmg2(card, apply_weakness_vs=None):
        return 10 if card["serial"] == 1 else 100
    monkeypatch.setattr(AL, "max_usable_damage", dmg2)
    lab = AL.labels_for_obs(_obs2(_mon(serial=1, hp=100), _mon(serial=2, hp=100),
                                  my_prize=2, opp_prize=2), DPT)
    assert lab["ld_race_sign"] == 2


def test_ld_tie_is_its_own_class(monkeypatch):
    monkeypatch.setattr(AL, "prize_value", lambda c: 1)
    monkeypatch.setattr(AL, "max_usable_damage",
                        lambda c, apply_weakness_vs=None: 100)
    lab = AL.labels_for_obs(_obs2(_mon(serial=1, hp=100), _mon(serial=2, hp=100),
                                  my_prize=3, opp_prize=3), DPT)
    assert lab["ld_race_sign"] == 1
    assert lab["ld_race_diff"] == 0


def test_le_empty_bench_is_missing():
    """E4: ベンチ空 → 欠測。"""
    lab = AL.labels_for_obs(_obs2(_mon(), _mon(serial=2), my_bench=()), DPT)
    assert lab["le_bench_prep"] == -1


def test_le_uses_min_over_bench():
    """実カードで: 装着0のたねポケモン2体なら「必要エネ最小の技」の枚数が答え。"""
    # Applin(cardId=?) の代わりに実データで使われた 2 体を使う
    from ptcg_rl.envs import sdk_adapter
    cards = sdk_adapter.card_table()
    atks = sdk_adapter.attack_table()
    # 打点技を持ち、コスト1の技があるカードを1枚探す
    cheap = None
    for c in cards.values():
        for aid in (c.attacks or []):
            a = atks.get(aid)
            if a and a.damage > 0 and len(a.energies) == 1:
                cheap = c
                break
        if cheap:
            break
    assert cheap is not None
    lab = AL.labels_for_obs(
        _obs2(_mon(), _mon(serial=2),
              my_bench=[_mon(cid=cheap.cardId, serial=9, energies=())]), DPT)
    assert lab["le_bench_prep"] == 1      # エネ0装着・必要1枚 → 1ターン
    lab = AL.labels_for_obs(
        _obs2(_mon(), _mon(serial=2),
              my_bench=[_mon(cid=cheap.cardId, serial=9,
                             energies=[int(atks[[a for a in cheap.attacks
                                                 if atks[a].damage > 0
                                                 and len(atks[a].energies) == 1][0]]
                                            .energies[0])])]), DPT)
    assert lab["le_bench_prep"] == 0      # 装着済み → 0ターン


def test_lf_deck_clock_bins():
    """L-F: 残り山札 ÷ 5.5021 をビンに落とす。"""
    lab = AL.labels_for_obs(_obs2(_mon(), _mon(serial=2), deck=10), DPT)
    assert lab["lf_deck_clock"] == 0                    # 1.82T
    lab = AL.labels_for_obs(_obs2(_mon(), _mon(serial=2), deck=55), DPT)
    assert lab["lf_deck_clock"] == 3                    # 10.0T
    lab = AL.labels_for_obs(_obs2(_mon(), _mon(serial=2), deck=25), DPT)
    assert lab["lf_deck_clock"] == 1                    # 4.54T
    # E7: deckCount 欠損
    o = _obs2(_mon(), _mon(serial=2))
    o["current"]["players"][0]["deckCount"] = None
    assert AL.labels_for_obs(o, DPT)["lf_deck_clock"] == -1


def test_prize_value_from_card_data():
    """A7: ex は2枚・通常は1枚（実カードデータで確認）。"""
    from ptcg_rl.envs import sdk_adapter
    cards = sdk_adapter.card_table()
    ex_card = next(c for c in cards.values() if c.ex and not c.megaEx)
    plain = next(c for c in cards.values()
                 if c.cardType == 0 and not c.ex and not c.megaEx)
    assert AL.prize_value({"id": ex_card.cardId}) == 2
    assert AL.prize_value({"id": plain.cardId}) == 1


def test_max_usable_damage_respects_energy_and_zero_damage():
    """A5/A6: エネ不足なら0・打点0技しか無くても0。"""
    from ptcg_rl.envs import sdk_adapter
    cards = sdk_adapter.card_table()
    atks = sdk_adapter.attack_table()
    # 高コスト技だけを持つカードを探し、エネ0で撃てないことを確認
    target = None
    for c in cards.values():
        ats = [atks[a] for a in (c.attacks or []) if a in atks]
        if ats and all(len(a.energies) >= 2 and a.damage > 0 for a in ats):
            target = c
            break
    assert target is not None
    assert AL.max_usable_damage({"id": target.cardId, "energies": []}) == 0
    full = [int(e) for e in atks[target.attacks[0]].energies]
    assert AL.max_usable_damage({"id": target.cardId, "energies": full}) > 0


def test_labels_deterministic_on_real_record():
    """同じ obs に2回適用して同じ値（決定的関数であることの確認）。"""
    from ptcg_rl.board_reading import battery
    rec = battery.load_game(battery.game_files(
        "results/board_reading/battery_dataset")[0])
    a = AL.compute_arithmetic_labels(rec, DPT)
    b = AL.compute_arithmetic_labels(rec, DPT)
    assert a == b
    assert len(a) == len(rec["decisions"])


# =====================================================================
# フェーズ3改: 自リーサル・オラクル（lethal_oracle.py）
# 正典: decks/HydrapplePathA/デッキリスト.md「カード知識ベース」節
# =====================================================================

from ptcg_rl.board_reading import lethal_oracle as LO  # noqa: E402


def _mon2(cid, serial=1, hp=None, energies=(), energy_cards=None, maxhp=None):
    """energies は**実効エネ型リスト**（おいしげる倍化を反映済み＝観測の仕様）。"""
    from ptcg_rl.envs import sdk_adapter
    cd = sdk_adapter.card_table().get(cid)
    return {"id": cid, "serial": serial,
            "hp": hp if hp is not None else (cd.hp if cd else 100),
            "maxHp": maxhp if maxhp is not None else (cd.hp if cd else 100),
            "energies": list(energies),
            "energyCards": ([{"id": 1, "serial": 900 + i}
                             for i in range(energy_cards)]
                            if energy_cards is not None else
                            [{"id": 1, "serial": 900 + i}
                             for i in range(len(energies))]),
            "tools": [], "appearThisTurn": False, "preEvolution": []}


def _obs3(my_active, my_bench=(), opp_active=None, opp_bench=(),
          my_prize=6, opp_prize=6, hand_ids=(), stadium=(),
          energy_attached=False, supporter_played=False, me=0, deck=40):
    players = [None, None]
    players[me] = {"active": [my_active] if my_active else [],
                   "bench": list(my_bench),
                   "hand": [{"id": i, "serial": 700 + k}
                            for k, i in enumerate(hand_ids)],
                   "handCount": len(hand_ids), "prize": [None] * my_prize,
                   "deckCount": deck, "discard": []}
    players[1 - me] = {"active": [opp_active] if opp_active else [],
                       "bench": list(opp_bench), "hand": None, "handCount": 5,
                       "prize": [None] * opp_prize, "deckCount": 40, "discard": []}
    return {"current": {"yourIndex": me, "turn": 7, "players": players,
                        "stadium": [{"id": s} for s in stadium],
                        "energyAttached": energy_attached,
                        "supporterPlayed": supporter_played},
            "select": {"option": [], "minCount": 0, "maxCount": 1}}


# ------------------------------------------------- 実効草エネ（倍化は観測側）

def test_effective_grass_uses_energies_not_double_counting():
    """観測 energies は おいしげる倍化を反映済み。式で再度2倍してはならない。"""
    ps = {"active": [_mon2(LO.HYDRAPPLE_EX, 1, energies=[1, 1], energy_cards=1)],
          "bench": [_mon2(LO.MEGANIUM, 2, energies=[1, 1], energy_cards=1)]}
    # 基本草カードは計2枚だが、メガニウム倍化で energies は計4個
    assert LO.meganium_in_play(ps) is True
    assert LO.effective_grass_total(ps) == 4
    assert LO.basic_grass_on(ps["active"][0]) == 1     # カード枚数は1


def test_effective_grass_without_meganium():
    ps = {"active": [_mon2(LO.HYDRAPPLE_EX, 1, energies=[1, 1])],
          "bench": [_mon2(LO.OGERPON_EX, 2, energies=[1, 1, 1, 1])]}
    assert LO.meganium_in_play(ps) is False
    assert LO.effective_grass_total(ps) == 6


# ------------------------------------------------- 打点式

def test_syrup_storm_formula():
    """みつあめストーム = 30 + 30 × 実効草エネ総数。"""
    act = _mon2(LO.HYDRAPPLE_EX, 1, energies=[1, 1])
    bench = [_mon2(LO.OGERPON_EX, 2, energies=[1, 1, 1, 1])]
    obs = _obs3(act, bench, opp_active=_mon2(666, 9, hp=300))  # Cinderace(無弱点)
    d = LO.damage_now(obs)
    assert LO.SYRUP_STORM in d["attacks"]
    assert d["attacks"][LO.SYRUP_STORM]["base"] == 30 + 30 * 6


def test_user_benchmark_plus_240_per_turn():
    """知識ベースの検算例: +4装着 → 実効+8 → みつあめストームが +240/ターン。

    盤面: バトル場カミツオロチex / ベンチ オーガポンex×2 + メガニウム。
    手貼り1 + じゅくせいチャージ1 + みどりのまい2 = 4枚装着、メガニウムで実効8。
    """
    # バトル場は既に撃てる状態にしておく（基準例は「打点の**増加**が+240」の主張なので、
    # 技が撃てる/撃てないの効果を混ぜないため。基本草1枚＝メガニウム倍化で草2個）
    act = _mon2(LO.HYDRAPPLE_EX, 1, energies=[1, 1], energy_cards=1)
    bench = [_mon2(LO.OGERPON_EX, 2, energies=[]),
             _mon2(LO.OGERPON_EX, 3, energies=[]),
             _mon2(LO.MEGANIUM, 4, energies=[])]
    obs = _obs3(act, bench, opp_active=_mon2(666, 9, hp=300),
                hand_ids=(1, 1, 1, 1, 1))          # 手札に基本草5枚
    clo = LO.attachable_energy_closure(obs)
    assert clo["manual_slot"] == 1
    assert clo["hydrapple"] == 1
    assert clo["ogerpon"] == 2
    assert clo["slots"] == 4                        # 手貼り+じゅくせい+みどり×2
    assert clo["deterministic_attach"] == 4         # 手札の草が足りている
    turn = LO.damage_turn(obs)
    assert turn["meganium"] is True
    # 実効 +4×2 = +8 → 打点 +240（知識ベースの検算例そのもの）
    assert turn["point"] - turn["min"] == 240


def test_closure_capped_by_hand_grass():
    """装着枠が4でも手札の草が2枚なら2枚しか貼れない。"""
    act = _mon2(LO.HYDRAPPLE_EX, 1, energies=[1, 1], energy_cards=1)
    bench = [_mon2(LO.OGERPON_EX, 2), _mon2(LO.OGERPON_EX, 3),
             _mon2(LO.MEGANIUM, 4)]
    obs = _obs3(act, bench, opp_active=_mon2(666, 9, hp=300), hand_ids=(1, 1))
    clo = LO.attachable_energy_closure(obs)
    assert clo["slots"] == 4 and clo["grass_in_hand"] == 2
    assert clo["deterministic_attach"] == 2
    # 貼れるのは2枚 → メガニウム倍化で実効+4 → +120
    assert LO.damage_turn(obs)["point"] - LO.damage_turn(obs)["min"] == 120


def test_manual_slot_consumed():
    act = _mon2(LO.HYDRAPPLE_EX, 1)
    obs = _obs3(act, opp_active=_mon2(666, 9), hand_ids=(1, 1),
                energy_attached=True)
    assert LO.attachable_energy_closure(obs)["manual_slot"] == 0


def test_myriad_counts_both_actives():
    """まんようしぐれ = 30 + 30 ×（自バトル場エネ + 相手バトル場エネ）。"""
    act = _mon2(LO.OGERPON_EX, 1, energies=[1, 1, 1])
    opp = _mon2(666, 9, hp=300, energies=[8, 8])
    obs = _obs3(act, opp_active=opp)
    d = LO.damage_now(obs)
    assert d["attacks"][LO.MYRIAD_LEAF]["base"] == 30 + 30 * (3 + 2)


def test_do_the_wave_scales_with_bench():
    """ともだちのわ = 20 × 自分のベンチ数（印刷値0）。"""
    act = _mon2(LO.DIPPLIN, 1, energies=[1])
    bench = [_mon2(LO.APPLIN, 2), _mon2(LO.APPLIN, 3), _mon2(LO.CELEBI, 4)]
    obs = _obs3(act, bench, opp_active=_mon2(666, 9, hp=300))
    assert LO.damage_now(obs)["attacks"][LO.DO_THE_WAVE]["base"] == 60


def test_fixed_damage_attacks():
    obs = _obs3(_mon2(LO.MEGANIUM, 1, energies=[1, 1, 1, 1]),
                opp_active=_mon2(666, 9, hp=300))
    assert LO.damage_now(obs)["attacks"][LO.SOLAR_BEAM]["base"] == 140
    obs = _obs3(_mon2(LO.BAYLEEF, 1, energies=[1, 1]),
                opp_active=_mon2(666, 9, hp=300))
    assert LO.damage_now(obs)["attacks"][LO.PUSH_DOWN]["base"] == 50


def test_cruel_arrow_is_100_and_zero_printed():
    obs = _obs3(_mon2(LO.FEZANDIPITI_EX, 1, energies=[1, 1, 1]),
                opp_active=_mon2(666, 9, hp=300))
    assert LO.damage_now(obs)["attacks"][LO.CRUEL_ARROW]["base"] == 100


def test_zero_damage_attacks_are_zero():
    obs = _obs3(_mon2(LO.CHIKORITA, 1, energies=[1, 1]),
                opp_active=_mon2(666, 9, hp=300))
    d = LO.damage_now(obs)
    assert d["attacks"][LO.GROWL]["base"] == 0
    assert d["attacks"][LO.SEED_BOMB]["base"] == 30


# ------------------------------------------------- 弱点・抵抗・スタジアム

def test_weakness_doubles_and_resistance_subtracts_30():
    """弱点×2 と 抵抗−30（実測で確認済みの規約）。"""
    act = _mon2(LO.HYDRAPPLE_EX, 1, energies=[1, 1])       # 草
    # Archaludon ex(190): 弱点=炎(2)・抵抗=草(1) → 草の攻撃には −30
    opp = _mon2(190, 9, hp=300)
    obs = _obs3(act, opp_active=opp)
    base = 30 + 30 * 2
    assert LO.damage_against(LO.SYRUP_STORM, obs, opp) == base - 30
    # 弱点が草のポケモン（Relicanth id57 弱点=草(1)）→ ×2
    opp2 = _mon2(57, 10, hp=100)
    obs2 = _obs3(act, opp_active=opp2)
    assert LO.damage_against(LO.SYRUP_STORM, obs2, opp2) == base * 2


def test_full_metal_lab_subtracts_30_from_metal_only():
    """Full Metal Lab(1244): 【鋼】ポケモンのみ −30（弱点抵抗の後）。"""
    act = _mon2(LO.HYDRAPPLE_EX, 1, energies=[1, 1])
    metal = _mon2(190, 9, hp=300)               # Archaludon ex は鋼
    obs_no = _obs3(act, opp_active=metal)
    obs_lab = _obs3(act, opp_active=metal, stadium=(LO.FULL_METAL_LAB,))
    assert LO.damage_against(LO.SYRUP_STORM, obs_lab, metal) \
        == LO.damage_against(LO.SYRUP_STORM, obs_no, metal) - 30
    # 非鋼には効かない
    nonmetal = _mon2(57, 10, hp=100)            # Relicanth（水）
    o1 = _obs3(act, opp_active=nonmetal)
    o2 = _obs3(act, opp_active=nonmetal, stadium=(LO.FULL_METAL_LAB,))
    assert LO.damage_against(LO.SYRUP_STORM, o1, nonmetal) \
        == LO.damage_against(LO.SYRUP_STORM, o2, nonmetal)


def test_ex_immune_blocks_damage():
    act = _mon2(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    shielded = {"id": next(iter(LO.EX_IMMUNE)), "serial": 9, "hp": 200,
                "maxHp": 200, "energies": [], "energyCards": [], "tools": [],
                "preEvolution": []}
    obs = _obs3(act, opp_active=shielded)
    assert LO.damage_against(LO.SYRUP_STORM, obs, shielded) == 0


# ------------------------------------------------- 使用可能技

def test_usable_attacks_respect_energy():
    """カミツオロチexのみつあめストームはコスト●●（無色2）。"""
    obs = _obs3(_mon2(LO.HYDRAPPLE_EX, 1, energies=[1]),
                opp_active=_mon2(666, 9))
    assert LO.SYRUP_STORM not in LO.usable_attacks(obs)     # エネ1では撃てない
    obs = _obs3(_mon2(LO.HYDRAPPLE_EX, 1, energies=[1, 1]),
                opp_active=_mon2(666, 9))
    assert LO.SYRUP_STORM in LO.usable_attacks(obs)


# ------------------------------------------------- lethal

def test_lethal_needs_ko_and_prize_out():
    act = _mon2(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])   # 30+120=150
    opp = _mon2(149, 9, hp=40)                               # Applin HP40・草弱点
    obs = _obs3(act, opp_active=opp, my_prize=1)
    r = LO.lethal(obs)
    assert r["certain_lethal"] is True
    assert r["best_route"]["route"] == "direct"
    # サイドが残り2枚なら（Applin は1枚しか取れない）成立しない
    obs = _obs3(act, opp_active=opp, my_prize=2)
    assert LO.lethal(obs)["certain_lethal"] is False


def test_lethal_boss_route_requires_boss_in_hand():
    act = _mon2(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    opp = _mon2(190, 9, hp=300)                  # 硬いバトル場
    weak_bench = [_mon2(149, 10, hp=40)]         # 落とせるベンチ
    obs = _obs3(act, opp_active=opp, opp_bench=weak_bench, my_prize=1)
    assert LO.lethal(obs)["possible_lethal"] is False          # ボス無し
    obs = _obs3(act, opp_active=opp, opp_bench=weak_bench, my_prize=1,
                hand_ids=(LO.BOSS_ORDERS,))
    r = LO.lethal(obs)
    assert r["possible_lethal"] is True
    assert any(x["route"] == "boss" for x in r["routes"])
    # ボス経由は「確定」にはしない（サポート使用済みなら不可・実行順の不確実性）
    assert all(not x["certain_closure"] for x in r["routes"] if x["route"] == "boss")


def test_lethal_boss_blocked_if_supporter_used():
    act = _mon2(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    obs = _obs3(act, opp_active=_mon2(190, 9, hp=300),
                opp_bench=[_mon2(149, 10, hp=40)], my_prize=1,
                hand_ids=(LO.BOSS_ORDERS,), supporter_played=True)
    assert LO.lethal(obs)["possible_lethal"] is False


def test_lethal_none_when_no_active():
    obs = _obs3(None, opp_active=_mon2(666, 9))
    r = LO.lethal(obs)
    assert r["certain_lethal"] is False and r["routes"] == []
