"""v3.3 オラクル特徴（f1〜f6）の不変条件（REV:13/D15・凍結解除の3点セット(c)）。

固定する性質:
  1. 攻撃候補にだけ f1〜f4 が入り、他の候補はゼロのまま（センチネル）
  2. f1 は lethal_oracle.damage_now と厳密に一致する（レベル1で実測一致率100%の値）
  3. f3/f4 は「確実KO」「確実リーサル」の述語どおり（護り効果とサイド取り切りを見る）
  4. f5 はボスの指令の対象選択でのみ入る
  5. f6 は min床と確実帯フラグ（**max・相対位置は入れない**＝較正未成立のため）
  6. **旧スキーマのチェックポイントは出力を1ビットも変えずに読める**（ゼロ埋め）
  7. オラクルが落ちても特徴量化は止まらない（全ゼロで旧挙動と同じ入力に見える）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ptcg_rl.board_reading import lethal_oracle as LO  # noqa: E402
from ptcg_rl.board_reading import oracle_features as OF  # noqa: E402
from ptcg_rl.soft_distill_v3 import features as V3  # noqa: E402
from ptcg_rl.soft_distill_v3.model import (ModelConfig, SoftDistillV3,  # noqa: E402
                                           collate_v3, load_checkpoint)
from test_soft_distill_v3 import _sample  # noqa: E402

OPT_ATTACK, OPT_END = 13, 14


def _mon(cid, serial=1, hp=None, energies=(), maxhp=None):
    from ptcg_rl.envs import sdk_adapter
    cd = sdk_adapter.card_table().get(cid)
    return {"id": cid, "serial": serial,
            "hp": hp if hp is not None else (cd.hp if cd else 100),
            "maxHp": maxhp if maxhp is not None else (cd.hp if cd else 100),
            "energies": list(energies),
            "energyCards": [{"id": 1, "serial": 900 + i}
                            for i in range(len(energies))],
            "tools": [], "appearThisTurn": False, "preEvolution": []}


def _obs(my_active, opp_active, options, my_bench=(), opp_bench=(),
         my_prize=6, hand_ids=(), context=0, effect_id=None, stadium=()):
    players = [
        {"active": [my_active] if my_active else [], "bench": list(my_bench),
         "hand": [{"id": i, "serial": 700 + k} for k, i in enumerate(hand_ids)],
         "handCount": len(hand_ids), "prize": [None] * my_prize,
         "deckCount": 40, "discard": []},
        {"active": [opp_active] if opp_active else [], "bench": list(opp_bench),
         "hand": None, "handCount": 5, "prize": [None] * 6,
         "deckCount": 40, "discard": []},
    ]
    return {"current": {"yourIndex": 0, "turn": 7, "players": players,
                        "stadium": [{"id": s} for s in stadium],
                        "energyAttached": False, "supporterPlayed": False},
            "logs": [],
            "select": {"context": context, "type": 1, "minCount": 1,
                       "maxCount": 1, "option": options,
                       "contextCard": None,
                       "effect": ({"id": effect_id} if effect_id else None)}}


# ---------------------------------------------------------------- 候補レベル

def test_only_attack_options_get_f1_f4():
    """攻撃候補にだけ f1〜f4 が入り、他はゼロ（センチネル）。"""
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    opp = _mon(666, 9, hp=300)
    opts = [{"type": OPT_END}, {"type": OPT_ATTACK, "attackId": LO.SYRUP_STORM},
            {"type": OPT_END}]
    f = OF.candidate_oracle_features(_obs(act, opp, opts))
    assert f.shape == (3, OF.CAND_ORACLE_DIM)
    assert np.allclose(f[0], 0.0) and np.allclose(f[2], 0.0)
    assert f[1, 0] > 0.0


def test_f1_matches_damage_now_exactly():
    """f1 は damage_now と厳密一致（スケールは /340）。"""
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    opp = _mon(666, 9, hp=300)
    obs = _obs(act, opp, [{"type": OPT_ATTACK, "attackId": LO.SYRUP_STORM}])
    f = OF.candidate_oracle_features(obs)
    expect = LO.damage_against(LO.SYRUP_STORM, obs, opp)
    assert abs(float(f[0, 0]) * OF.DMG_SCALE - min(expect, OF.DMG_SCALE)) < 1e-3
    # f2 はマージン
    assert abs(float(f[0, 1]) * OF.DMG_SCALE
               - max(-OF.DMG_SCALE, min(OF.DMG_SCALE, expect - 300))) < 1e-3


def test_f3_certain_ko_and_f4_lethal():
    """f3=確実KO / f4=KO∧サイド取り切り。"""
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])   # 30+120=150
    weak = _mon(149, 9, hp=40)                              # Applin HP40・草弱点
    opts = [{"type": OPT_ATTACK, "attackId": LO.SYRUP_STORM}]
    f = OF.candidate_oracle_features(_obs(act, weak, opts, my_prize=6))
    assert f[0, 2] == 1.0        # KO はできる
    assert f[0, 3] == 0.0        # だがサイド6枚は取り切れない
    f = OF.candidate_oracle_features(_obs(act, weak, opts, my_prize=1))
    assert f[0, 2] == 1.0 and f[0, 3] == 1.0


def test_f3_zero_when_defender_has_guard():
    """護り効果（コイン護り/条件付き完封）がある相手には確実KOを立てない。"""
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    guarded = _mon(878, 9, hp=10)        # Hop's Phantump（Splashing Dodge 持ち）
    opts = [{"type": OPT_ATTACK, "attackId": LO.SYRUP_STORM}]
    f = OF.candidate_oracle_features(_obs(act, guarded, opts, my_prize=1))
    assert f[0, 2] == 0.0 and f[0, 3] == 0.0


def test_f5_only_on_boss_target_selection():
    """f5 はボスの指令の対象選択でのみ入る。"""
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    opp = _mon(190, 9, hp=300)
    bench = [_mon(149, 10, hp=40)]
    opts = [{"type": 1, "area": 5, "index": 0, "playerIndex": 1}]
    # 通常の選択では入らない
    f = OF.candidate_oracle_features(_obs(act, opp, opts, opp_bench=bench,
                                          my_prize=1))
    assert np.allclose(f[:, 4:], 0.0)
    # ボスの効果選択なら入る
    f = OF.candidate_oracle_features(
        _obs(act, opp, opts, opp_bench=bench, my_prize=1,
             effect_id=LO.BOSS_ORDERS))
    assert f[0, 5] == 1.0            # 呼べば確実リーサル
    assert f[0, 4] > 0.0             # マージンは正


# ---------------------------------------------------------------- 状態レベル

def test_f6_floor_and_certain_band():
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    opp_hi = _mon(666, 9, hp=300)
    s = OF.state_oracle_features(_obs(act, opp_hi, []))
    assert s.shape == (OF.STATE_ORACLE_DIM,) and OF.STATE_ORACLE_DIM == 3
    assert s[0] > 0.0 and s[1] == 0.0          # 床はあるが確実帯ではない
    opp_lo = _mon(666, 9, hp=100)
    s = OF.state_oracle_features(_obs(act, opp_lo, []))
    assert s[1] == 1.0                          # HP <= min → 確実帯


def test_f6_zero_without_active():
    assert np.allclose(OF.state_oracle_features(_obs(None, _mon(666, 9), [])), 0.0)


# ---------------------------------------------------------------- 配線

def test_encoder_places_features_at_tail():
    """encode_observation_v3 の候補contの末尾6列＝オラクル特徴。"""
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    opp = _mon(666, 9, hp=300)
    obs = _obs(act, opp, [{"type": OPT_ATTACK, "attackId": LO.SYRUP_STORM}])
    enc = V3.encode_observation_v3(obs, None)
    assert enc["candidate_cont"].shape[1] == V3.CANDIDATE_CONT_DIM
    assert enc["global_feats"].shape[0] == V3.GLOBAL_DIM_V3
    tail = enc["candidate_cont"][:, -V3.CAND_ORACLE_DIM:]
    direct = OF.candidate_oracle_features(obs)
    assert np.allclose(tail, direct)
    # v3.4 でレイアウトは [base | f6(2) | f7(4)] になった
    f6 = enc["global_feats"][-(V3.STATE_ORACLE_DIM + V3.DECKOUT_STATE_DIM):
                             -V3.DECKOUT_STATE_DIM]
    assert np.allclose(f6, OF.state_oracle_features(obs))


def test_encoder_survives_oracle_failure(monkeypatch):
    """オラクルが落ちても特徴量化は止まらない（全ゼロ）。"""
    def boom(*a, **k):
        raise RuntimeError("oracle down")
    monkeypatch.setattr(OF, "candidate_oracle_features", boom)
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    obs = _obs(act, _mon(666, 9, hp=300),
               [{"type": OPT_ATTACK, "attackId": LO.SYRUP_STORM}])
    enc = V3.encode_observation_v3(obs, None)
    assert np.allclose(enc["candidate_cont"][:, -V3.CAND_ORACLE_DIM:], 0.0)


def test_old_checkpoint_output_is_bit_identical(tmp_path):
    """**3点セット(b)(c)**: 旧スキーマ重みはゼロ埋めで読め、出力が1ビットも変わらない。"""
    cfg = ModelConfig(hidden_dim=32, card_emb_dim=8, history_dim=16,
                      type_emb_dim=4, n_heads=2, n_entity_layers=1)
    net_new = SoftDistillV3(cfg).eval()
    state = {k: v.clone() for k, v in net_new.state_dict().items()}
    ck = "candidate_proj.0.weight"
    gk = "global_proj.0.weight"
    state[ck] = state[ck][:, :-V3.CAND_ORACLE_DIM].clone()
    n_gnew = V3.STATE_ORACLE_DIM + V3.DECKOUT_STATE_DIM
    state[gk] = state[gk][:, :-n_gnew].clone()
    torch.save({"schema": "soft_distill_v3_2", "model_config": cfg.__dict__,
                "model": state}, tmp_path / "old.pt")

    net_old, _ = load_checkpoint(str(tmp_path / "old.pt"), "cpu")
    assert torch.allclose(net_old.state_dict()[ck][:, -V3.CAND_ORACLE_DIM:],
                          torch.zeros(cfg.hidden_dim, V3.CAND_ORACLE_DIM))
    assert torch.allclose(net_old.state_dict()[gk][:, -n_gnew:],
                          torch.zeros(cfg.hidden_dim, n_gnew))

    samples = [_sample(i) for i in range(3)]
    for s in samples:
        s["candidate_cont"][:, -V3.CAND_ORACLE_DIM:] = 1.0
        s["global_feats"][-n_gnew:] = 1.0
    with torch.no_grad():
        a = net_old(collate_v3(samples))
    for s in samples:
        s["candidate_cont"][:, -V3.CAND_ORACLE_DIM:] = 0.0
        s["global_feats"][-n_gnew:] = 0.0
    with torch.no_grad():
        b = net_old(collate_v3(samples))
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_schema_version_bumped():
    assert V3.SCHEMA_VERSION == "soft_distill_v3_5"


def test_oracle_features_are_torch_free():
    """提出インライン可能性: オラクル特徴の計算経路が torch を import しない。"""
    src = Path(OF.__file__).read_text() + Path(LO.__file__).read_text()
    assert "import torch" not in src


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


# =====================================================================
# v3.4: 山札切れ特徴 f7（C6納品・REV:15/D16）
# レイアウト: global_feats = [base | f6(2) | f7(4)]
# =====================================================================

from ptcg_rl.board_reading import deckout_oracle as DO  # noqa: E402


def _f7_of(enc) -> np.ndarray:
    return enc["global_feats"][-V3.DECKOUT_STATE_DIM:]


def test_f7_dim_and_layout():
    """f7 は状態レベル4列で、global の末尾に置かれる。"""
    assert V3.DECKOUT_STATE_DIM == DO.DECKOUT_STATE_DIM == 4
    assert V3.GLOBAL_DIM_V3 == (V3.base.GLOBAL_DIM + V3.STATE_ORACLE_DIM
                                + V3.DECKOUT_STATE_DIM)


def test_f7_matches_oracle_exactly():
    """**検証層3**: エンコーダ経由の値 == オラクル直接計算（ctx なし）。"""
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1])
    obs = _obs(act, _mon(666, 9, hp=300),
               [{"type": OPT_ATTACK, "attackId": LO.SYRUP_STORM}])
    enc = V3.encode_observation_v3(obs, None)
    assert np.allclose(_f7_of(enc), DO.deckout_state_features(obs))


def test_f7_is_normalized_and_flags_are_binary():
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1])
    obs = _obs(act, _mon(666, 9, hp=300), [{"type": OPT_ATTACK,
                                            "attackId": LO.SYRUP_STORM}])
    v = DO.deckout_state_features(obs)
    assert v.dtype == np.float32 and v.shape == (4,)
    assert np.all((v >= 0.0) & (v <= 1.0))
    assert v[2] in (0.0, 1.0) and v[3] in (0.0, 1.0)


def test_f7_boundary_contract_monotone_and_threshold():
    """**検証層4**: 山札枚数の掃引で f7c/f7d が単調非増加＋閾値で反転。

    C6 の警告どおり `deckCount` を直接書き換えず、`deckout_boundary()` を使う
    （書き換えるとプール整合が崩れてコスト表が名目値へフォールバックする）。
    """
    from ptcg_rl.board_reading import battery
    rec = battery.load_game(battery.game_files(
        str(Path(__file__).resolve().parent.parent
            / "results/board_reading/battery_dataset"))[0])
    checked = 0
    for dec in rec["decisions"]:
        cur = dec["obs"].get("current") or {}
        if not cur.get("players"):
            continue
        b = DO.deckout_boundary(dec["obs"])
        assert b["monotone_nonsafe"] is True
        assert b["monotone_critical"] is True
        # 閾値の意味: f7c==1 ⟺ D <= threshold_nonsafe
        for row in b["curve"]:
            d = row["deck"]
            assert bool(row["nonsafe"]) == (d <= b["threshold_nonsafe"])
            assert bool(row["critical"]) == (d <= b["threshold_critical"])
        checked += 1
        if checked >= 5:
            break
    assert checked >= 1


def test_f7_zero_when_state_missing():
    """欠測（players 無し）でも落ちず全ゼロ。"""
    assert np.allclose(DO.deckout_state_features({"current": None}), 0.0)


def test_f7_works_without_log_context():
    """ctx=None で例外が出ない（C6 の推奨構成をこちら側でも固定）。"""
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1])
    obs = _obs(act, _mon(666, 9, hp=300), [{"type": OPT_END}])
    v = DO.deckout_state_features(obs, ctx=None)
    assert v.shape == (4,)


def test_old_v33_checkpoint_output_is_bit_identical(tmp_path):
    """**検証層1**: v3_3 の重みは f7 列をゼロ埋めで読め、出力が1ビットも変わらない。"""
    cfg = ModelConfig(hidden_dim=32, card_emb_dim=8, history_dim=16,
                      type_emb_dim=4, n_heads=2, n_entity_layers=1)
    net_new = SoftDistillV3(cfg).eval()
    state = {k: v.clone() for k, v in net_new.state_dict().items()}
    gk = "global_proj.0.weight"
    state[gk] = state[gk][:, :-V3.DECKOUT_STATE_DIM].clone()   # v3_3 相当
    torch.save({"schema": "soft_distill_v3_3", "model_config": cfg.__dict__,
                "model": state}, tmp_path / "v33.pt")

    net_old, _ = load_checkpoint(str(tmp_path / "v33.pt"), "cpu")
    assert torch.allclose(net_old.state_dict()[gk][:, -V3.DECKOUT_STATE_DIM:],
                          torch.zeros(cfg.hidden_dim, V3.DECKOUT_STATE_DIM))

    samples = [_sample(i) for i in range(3)]
    for s in samples:
        s["global_feats"][-V3.DECKOUT_STATE_DIM:] = 1.0
    with torch.no_grad():
        a = net_old(collate_v3(samples))
    for s in samples:
        s["global_feats"][-V3.DECKOUT_STATE_DIM:] = 0.0
    with torch.no_grad():
        b = net_old(collate_v3(samples))
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_deckout_oracle_is_torch_free():
    """提出インライン可能性: f7 の計算経路が torch を import しない。"""
    assert "import torch" not in Path(DO.__file__).read_text()


# =====================================================================
# v3.5 (D17): 状態マージン f6c ＋ スケール /340 → /600
# =====================================================================

def test_scale_is_600():
    """D17: 飽和解消のため打点系の正規化は /600。"""
    assert OF.DMG_SCALE == 600.0


def test_f6c_is_state_margin_and_tracks_hp():
    """f6c = (min床 − 相手残HP)/600。相手HPに**連続的に**追随する（f6bは2値）。"""
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    lo_hp, hi_hp = 100, 300
    s_lo = OF.state_oracle_features(_obs(act, _mon(666, 9, hp=lo_hp), []))
    s_hi = OF.state_oracle_features(_obs(act, _mon(666, 9, hp=hi_hp), []))
    # 相手HPが低いほどマージンは大きい
    assert s_lo[2] > s_hi[2]
    # 値そのものが式どおり
    floor = s_lo[0] * OF.DMG_SCALE
    assert abs(s_lo[2] * OF.DMG_SCALE - (floor - lo_hp)) < 1e-3


def test_f6c_dose_response_to_damage_edit():
    """**D17 の狙い**: ダメカン+30/+60 の編集に f6c が用量反応で追随する。

    f6b（2値）では +30 と +60 が同値になり用量反応が出せなかった（G1 の構造的不成立）。
    """
    from ptcg_rl.board_reading import monotonicity as MONO
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    obs = _obs(act, _mon(666, 9, hp=300), [{"type": OPT_ATTACK,
                                            "attackId": LO.SYRUP_STORM}])
    base = OF.state_oracle_features(obs)[2]
    d30 = OF.state_oracle_features(MONO.edit_opp_active_damage(obs, 30))[2] - base
    d60 = OF.state_oracle_features(MONO.edit_opp_active_damage(obs, 60))[2] - base
    assert d60 > d30 > 0
    assert abs(d30 * OF.DMG_SCALE - 30) < 1e-3
    assert abs(d60 * OF.DMG_SCALE - 60) < 1e-3


def test_global_layout_is_base_f6_f7():
    """レイアウト [base | f6(3) | f7(4)]。"""
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1])
    obs = _obs(act, _mon(666, 9, hp=300), [{"type": OPT_ATTACK,
                                            "attackId": LO.SYRUP_STORM}])
    enc = V3.encode_observation_v3(obs, None)
    assert enc["global_feats"].shape[0] == V3.GLOBAL_DIM_V3
    n6, n7 = V3.STATE_ORACLE_DIM, V3.DECKOUT_STATE_DIM
    assert np.allclose(enc["global_feats"][-(n6 + n7):-n7],
                       OF.state_oracle_features(obs))
    assert np.allclose(enc["global_feats"][-n7:], DO.deckout_state_features(obs))


def test_v32_checkpoint_still_bit_identical(tmp_path):
    """**3点セット(b)(c)**: 現存する重みは全て v3_2 以前。末尾ゼロ埋めで出力不変。"""
    cfg = ModelConfig(hidden_dim=32, card_emb_dim=8, history_dim=16,
                      type_emb_dim=4, n_heads=2, n_entity_layers=1)
    net_new = SoftDistillV3(cfg).eval()
    state = {k: v.clone() for k, v in net_new.state_dict().items()}
    ck, gk = "candidate_proj.0.weight", "global_proj.0.weight"
    n_gnew = V3.STATE_ORACLE_DIM + V3.DECKOUT_STATE_DIM
    state[ck] = state[ck][:, :-V3.CAND_ORACLE_DIM].clone()
    state[gk] = state[gk][:, :-n_gnew].clone()
    torch.save({"schema": "soft_distill_v3_2", "model_config": cfg.__dict__,
                "model": state}, tmp_path / "v32.pt")
    net_old, _ = load_checkpoint(str(tmp_path / "v32.pt"), "cpu")
    assert torch.allclose(net_old.state_dict()[gk][:, -n_gnew:],
                          torch.zeros(cfg.hidden_dim, n_gnew))
    samples = [_sample(i) for i in range(3)]
    for s2 in samples:
        s2["candidate_cont"][:, -V3.CAND_ORACLE_DIM:] = 1.0
        s2["global_feats"][-n_gnew:] = 1.0
    with torch.no_grad():
        a = net_old(collate_v3(samples))
    for s2 in samples:
        s2["candidate_cont"][:, -V3.CAND_ORACLE_DIM:] = 0.0
        s2["global_feats"][-n_gnew:] = 0.0
    with torch.no_grad():
        b = net_old(collate_v3(samples))
    for x, y in zip(a, b):
        assert torch.equal(x, y)


# =====================================================================
# フェーズ5 Tier2 (REV:17/D18): 交代リーサル f4r / 昇格リーサル f8
# 文脈IDは**実測で確定**（tier2_lethal の docstring に根拠）
# =====================================================================

from ptcg_rl.board_reading import tier2_lethal as T2  # noqa: E402


def _ecard(cid=1, serial=900):
    return {"id": cid, "serial": serial}


def _mon_cards(cid, serial=1, hp=None, n_grass=0, meganium_doubling=False,
               extra_cards=()):
    """energyCards と energies を整合させた自ポケモン。

    メガニウム在場時は観測仕様どおり `energies` 側が倍化済みになる。
    """
    from ptcg_rl.envs import sdk_adapter
    cd = sdk_adapter.card_table().get(cid)
    cards = [_ecard(1, 900 + i) for i in range(n_grass)] + list(extra_cards)
    en = []
    for c in cards:
        if int(c["id"]) == 1:
            en += [1, 1] if meganium_doubling else [1]
        else:
            en += [0]
    return {"id": cid, "serial": serial,
            "hp": hp if hp is not None else (cd.hp if cd else 100),
            "maxHp": cd.hp if cd else 100, "energies": en,
            "energyCards": cards, "tools": [], "appearThisTurn": False,
            "preEvolution": []}


def _obs_t2(active, bench, opp_active, my_prize=1, hand_ids=(), retreated=False,
            context=0, options=None, turn=7, first=0, status=None):
    ps = {"active": [active] if active else [], "bench": list(bench),
          "hand": [{"id": i, "serial": 700 + k} for k, i in enumerate(hand_ids)],
          "handCount": len(hand_ids), "prize": [None] * my_prize,
          "deckCount": 40, "discard": []}
    ps.update(status or {})
    return {"current": {"yourIndex": 0, "turn": turn, "firstPlayer": first,
                        "retreated": retreated, "energyAttached": False,
                        "supporterPlayed": False, "stadium": [],
                        "players": [ps,
                                    {"active": [opp_active] if opp_active else [],
                                     "bench": [], "hand": None, "handCount": 5,
                                     "prize": [None] * 6, "deckCount": 40,
                                     "discard": []}]},
            "logs": [],
            "select": {"context": context, "type": 1, "minCount": 1, "maxCount": 1,
                       "option": options if options is not None else [],
                       "contextCard": None, "effect": None}}


# ---------------------------------------------------------------- 捨て方の最適化

def test_discard_prefers_non_grass_first():
    """非草エネ（打点損失0）から先に捨てる。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=2,
                     extra_cards=[{"id": 999, "serial": 950}])
    plan = T2.plan_retreat_discard(act, cost=1, meganium=False)
    assert plan["cards"] == 1
    assert plan["grass_lost"] == 0          # 非草を捨てたので みつあめ打点は無傷


def test_discard_with_meganium_costs_two_effective_per_card():
    """**メガニウム倍化との連動（実測に基づく）**。

    おいしげるの倍化は にげるコストの**支払いには乗らない**（支払いは1枚=1）。
    乗るのは失う実効草エネの側だけ — コスト2は倍化の有無に関わらず2枚だが、
    メガニウム在場では2枚捨てると実効草を**4**失う（＝みつあめ-120）。
    根拠: 900試合照合で「予測1枚/実際2枚」型が28件、逆は0件。
    """
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=3, meganium_doubling=True)
    p2 = T2.plan_retreat_discard(act, cost=2, meganium=True)
    assert p2["cards"] == 2 and p2["grass_lost"] == 4
    # メガニウム無しなら枚数は同じ2枚だが、損失は実効2で済む
    act2 = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=3)
    p2b = T2.plan_retreat_discard(act2, cost=2, meganium=False)
    assert p2b["cards"] == 2 and p2b["grass_lost"] == 2


def test_discard_zero_cost_is_free():
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=2)
    p = T2.plan_retreat_discard(act, cost=0, meganium=False)
    assert p["cards"] == 0 and p["grass_lost"] == 0


def test_discard_returns_none_when_energy_insufficient():
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=1)
    assert T2.plan_retreat_discard(act, cost=3, meganium=False) is None


# ---------------------------------------------------------------- にげる可否

def test_cannot_retreat_when_already_retreated_or_no_bench():
    # カミツオロチexの にげる は 3（実測: card_table の retreatCost）
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=3)
    b = [_mon_cards(LO.OGERPON_EX, 2, n_grass=3)]
    opp = _mon_cards(666, 9, hp=100)
    assert T2.can_retreat(_obs_t2(act, b, opp))[0] is True
    assert T2.can_retreat(_obs_t2(act, b, opp, retreated=True))[1] == "already_retreated"
    assert T2.can_retreat(_obs_t2(act, [], opp))[1] == "no_bench"
    assert T2.can_retreat(_obs_t2(act, b, opp, status={"asleep": True}))[1] \
        == "status_locked"


# ---------------------------------------------------------------- 交代リーサル

def test_retreat_lethal_finds_bench_that_wins():
    """殴れないアクティブ → にげてベンチのオーガポンで倒す経路を見つける。"""
    act = _mon_cards(LO.CHIKORITA, 1, n_grass=1)          # 弱い・にげる1
    bench = [_mon_cards(LO.OGERPON_EX, 2, n_grass=3)]     # まんようしぐれが撃てる
    opp = _mon_cards(149, 9, hp=40)                        # Applin HP40・草弱点
    r = T2.retreat_lethal(_obs_t2(act, bench, opp, my_prize=1))
    assert r["lethal"] is True
    assert r["best"]["promoted"].startswith("Teal Mask Ogerpon")


def test_retreat_lethal_false_when_prizes_not_enough():
    act = _mon_cards(LO.CHIKORITA, 1, n_grass=1)
    bench = [_mon_cards(LO.OGERPON_EX, 2, n_grass=3)]
    opp = _mon_cards(149, 9, hp=40)
    r = T2.retreat_lethal(_obs_t2(act, bench, opp, my_prize=6))
    assert r["lethal"] is False and r["reason"] == "prize_not_enough"


def test_retreat_discard_reduces_syrup_damage():
    """捨てたエネのぶん、昇格後の みつあめ打点が確かに落ちる（連動の実証）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=3)
    bench = [_mon_cards(LO.HYDRAPPLE_EX, 2, n_grass=2)]
    opp = _mon_cards(666, 9, hp=300)
    obs = _obs_t2(act, bench, opp, my_prize=1)
    before = LO.damage_turn(obs)["min"]
    nxt = T2._obs_after_promote(obs, 0, [0])      # 1枚捨てて昇格
    after = LO.damage_turn(nxt)["min"]
    assert after == before - 30                   # 実効草1減 → 30減


# ---------------------------------------------------------------- 昇格リーサル

def test_promotion_context_ids_are_the_measured_ones():
    """実測で確定した文脈ID（KO後昇格=4 / にげる後昇格=3 / 捨てる=30）。"""
    assert (T2.CTX_TO_ACTIVE, T2.CTX_SWITCH, T2.CTX_DISCARD_ENERGY) == (4, 3, 30)


def test_promotion_lethal_flags_the_winning_candidate():
    opts = [{"type": 1, "area": 5, "index": 0, "playerIndex": 0},
            {"type": 1, "area": 5, "index": 1, "playerIndex": 0}]
    bench = [_mon_cards(LO.CHIKORITA, 2, n_grass=0),          # 殴れない
             _mon_cards(LO.OGERPON_EX, 3, n_grass=3)]         # 倒せる
    opp = _mon_cards(149, 9, hp=40)
    r = T2.promotion_lethal(_obs_t2(None, bench, opp, my_prize=1,
                                    context=T2.CTX_TO_ACTIVE, options=opts,
                                    turn=7, first=0))
    assert r["is_promotion"] and r["my_turn"] is True
    assert [c["lethal"] for c in r["candidates"]] == [False, True]


def test_promotion_on_opponent_turn_is_not_lethal():
    """相手ターン中の昇格は今ターン勝てない（自分の番が来ないため）。"""
    opts = [{"type": 1, "area": 5, "index": 0, "playerIndex": 0}]
    bench = [_mon_cards(LO.OGERPON_EX, 2, n_grass=3)]
    opp = _mon_cards(149, 9, hp=40)
    r = T2.promotion_lethal(_obs_t2(None, bench, opp, my_prize=1,
                                    context=T2.CTX_TO_ACTIVE, options=opts,
                                    turn=8, first=0))   # 偶数ターン＝相手の番
    assert r["my_turn"] is False and r.get("lethal") in (None, False)


def test_tier2_is_torch_free():
    assert "import torch" not in Path(T2.__file__).read_text()


# ============================================================ フェーズ5b: オーバーライド

from ptcg_rl.board_reading import lethal_override as OV   # noqa: E402


class _View:
    """carrier.DecisionView のうち hook が触るフィールドだけの替え玉。"""

    def __init__(self, obs, chosen, index=0):
        self.obs = obs
        self.chosen = list(chosen)
        # carrier は select がある決定でしか view を作らないが、合成 obs の
        # テストでは欠損も渡すので、スタブ側は落ちない読み方にしておく
        self.context = int(((obs or {}).get("select") or {}).get("context", -1))
        self.index = index
        self.turn = int(((obs or {}).get("current") or {}).get("turn", 0) or 0)
        self.side = int(((obs or {}).get("current") or {}).get("yourIndex", 0) or 0)


def _obs_bench_opp(active, bench, opp_active, opp_bench=(), my_prize=1,
                   hand_ids=(), context=0, options=None, turn=7):
    """相手ベンチを持てる観測（ボス対象のテスト用）。"""
    o = _obs_t2(active, bench, opp_active, my_prize=my_prize,
                hand_ids=hand_ids, context=context, options=options, turn=turn)
    o["current"]["players"][1]["bench"] = list(opp_bench)
    return o


def _attack_opt(aid):
    return {"type": OV.OPT_ATTACK, "attackId": aid}


def test_override_off_never_intervenes():
    """**不変条件**: OFF なら常に None（＝教師そのまま）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=4)
    opp = _mon_cards(149, 9, hp=40)
    opts = [_attack_opt(LO.SYRUP_STORM), {"type": OV.OPT_END_TURN}]
    v = _View(_obs_t2(act, [], opp, my_prize=1, options=opts), chosen=[1])
    assert OV.LethalOverride(enabled=False)(v) is None


def test_override_takes_the_winning_attack_now():
    """(a) 今勝てる技があれば、教師が終了を選んでいても奪う。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=4)
    opp = _mon_cards(149, 9, hp=40)
    opts = [{"type": OV.OPT_END_TURN}, _attack_opt(LO.SYRUP_STORM)]
    ov = OV.LethalOverride()
    assert ov(_View(_obs_t2(act, [], opp, my_prize=1, options=opts),
                    chosen=[0])) == [1]
    assert ov.counts == {"a_attack_now": 1}


def test_override_is_silent_when_teacher_already_wins():
    """教師が既に同じ勝ち技を選んでいるなら介入しない（分岐を増やさない）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=4)
    opp = _mon_cards(149, 9, hp=40)
    opts = [{"type": OV.OPT_END_TURN}, _attack_opt(LO.SYRUP_STORM)]
    ov = OV.LethalOverride()
    assert ov(_View(_obs_t2(act, [], opp, my_prize=1, options=opts),
                    chosen=[1])) is None
    assert ov.log == []


def test_override_does_not_touch_non_lethal_turns():
    """確定リーサルが無いターンには一切介入しない（可能リーサルも対象外）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=1)
    opp = _mon_cards(666, 9, hp=330)                 # 届かない
    opts = [_attack_opt(LO.SYRUP_STORM), {"type": OV.OPT_END_TURN}]
    ov = OV.LethalOverride()
    assert ov(_View(_obs_t2(act, [], opp, my_prize=1, options=opts),
                    chosen=[1])) is None
    assert ov.log == []


def test_override_waits_while_teacher_is_still_building():
    """教師がターンを閉じていない間は、閉包リーサルがあっても待つ。

    介入を「閉じる瞬間」に限る設計の要。ここで割り込むと教師の組み立てを壊す。
    """
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=3)
    opp = _mon_cards(666, 9, hp=300)
    build = {"type": OV.OPT_PLAY_CARD, "index": 0}
    attach = {"type": OV.OPT_ATTACH, "area": 2, "index": 0,
              "inPlayArea": 4, "inPlayIndex": 0}
    opts = [build, attach, {"type": OV.OPT_END_TURN}]
    obs = _obs_t2(act, [], opp, my_prize=1, hand_ids=(1,), options=opts)
    ov = OV.LethalOverride()
    assert ov(_View(obs, chosen=[0])) is None          # 組み立て中 → 静観
    assert ov.log == []


def test_override_pushes_the_closure_step_when_teacher_would_end_turn():
    """(b) 教師が終了しようとした瞬間だけ、装着を1手ぶん差し込む。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=3)
    opp = _mon_cards(666, 9, hp=300)
    attach = {"type": OV.OPT_ATTACH, "area": 2, "index": 0,
              "inPlayArea": 4, "inPlayIndex": 0}
    opts = [{"type": OV.OPT_END_TURN}, attach]
    obs = _obs_t2(act, [], opp, my_prize=1, hand_ids=(1,), options=opts)
    res = LO.lethal(obs)
    ov = OV.LethalOverride()
    got = ov(_View(obs, chosen=[0]))
    if res["certain_lethal"]:
        assert got == [1] and ov.counts == {"b_closure_step": 1}
    else:
        assert got is None                     # 閉包で届かない盤面なら静観が正しい


def test_override_discard_uses_energy_index_and_spares_grass():
    """捨てエネは `energyIndex` で指定し、非草から捨てる（打点損失を最小化）。

    `index` は場の位置で全選択肢が同値なので、そちらを見ると必ず外す。
    """
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=2,
                     extra_cards=[{"id": 999, "serial": 950}])
    opp = _mon_cards(149, 9, hp=40)
    opts = [{"type": 6, "area": 4, "index": 0, "playerIndex": 0,
             "energyIndex": k, "count": 1} for k in range(3)]
    obs = _obs_t2(act, [], opp, my_prize=1,
                  context=OV.CTX_DISCARD_ENERGY, options=opts)
    ov = OV.LethalOverride()
    ov._plan = {"bench_index": 0, "promoted": "x", "turn": 7}
    ov._turn = 7
    assert ov(_View(obs, chosen=[0])) == [2]        # 非草（energyIndex=2）
    assert ov.counts == {"c_discard": 1}


def test_override_promotes_the_planned_bench_after_retreat():
    """にげた後の昇格先は計画どおりのベンチを出す（ctx=3・playerIndex==自分）。"""
    act = _mon_cards(LO.CHIKORITA, 1, n_grass=1)
    bench = [_mon_cards(LO.CHIKORITA, 2), _mon_cards(LO.OGERPON_EX, 3, n_grass=3)]
    opp = _mon_cards(149, 9, hp=40)
    opts = [{"type": 3, "area": 5, "index": 0, "playerIndex": 0},
            {"type": 3, "area": 5, "index": 1, "playerIndex": 0}]
    obs = _obs_t2(act, bench, opp, my_prize=1,
                  context=OV.CTX_SWITCH, options=opts)
    ov = OV.LethalOverride()
    ov._plan = {"bench_index": 1, "promoted": "Ogerpon", "turn": 7}
    ov._turn = 7
    assert ov(_View(obs, chosen=[0])) == [1]
    assert ov.counts == {"c_promote": 1}


def test_override_boss_target_switches_to_the_lethal_one():
    """(d) ボスの対象選択だけを確定リーサル対象へ寄せる（ctx=3・playerIndex==相手）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=4)
    opp_act = _mon_cards(666, 9, hp=330)
    opp_bench = [_mon_cards(666, 10, hp=330), _mon_cards(149, 11, hp=40)]
    opts = [{"type": 3, "area": 5, "index": 0, "playerIndex": 1},
            {"type": 3, "area": 5, "index": 1, "playerIndex": 1}]
    obs = _obs_bench_opp(act, [], opp_act, opp_bench=opp_bench, my_prize=1,
                         context=OV.CTX_SWITCH, options=opts)
    ov = OV.LethalOverride()
    assert ov(_View(obs, chosen=[0])) == [1]        # HP40 の方が確定で落ちる
    assert ov.counts == {"d_boss_target": 1}


def test_override_boss_target_silent_without_certain_target():
    """確定で落とせるベンチが無ければボス対象には触らない。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=1)
    opp_act = _mon_cards(666, 9, hp=330)
    opp_bench = [_mon_cards(666, 10, hp=330)]
    opts = [{"type": 3, "area": 5, "index": 0, "playerIndex": 1}]
    obs = _obs_bench_opp(act, [], opp_act, opp_bench=opp_bench, my_prize=1,
                         context=OV.CTX_SWITCH, options=opts)
    ov = OV.LethalOverride()
    assert ov(_View(obs, chosen=[0])) is None and ov.log == []


def test_override_gives_up_after_step_budget():
    """安全弁: 1ターンの強制手数上限を超えたらそのターンは教師に返す。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=3)
    opp = _mon_cards(666, 9, hp=300)
    attach = {"type": OV.OPT_ATTACH, "area": 2, "index": 0,
              "inPlayArea": 4, "inPlayIndex": 0}
    obs = _obs_t2(act, [], opp, my_prize=1, hand_ids=(1,),
                  options=[{"type": OV.OPT_END_TURN}, attach])
    ov = OV.LethalOverride()
    ov._turn = 7
    ov._forced_this_turn = OV.MAX_FORCED_STEPS_PER_TURN
    assert ov(_View(obs, chosen=[0])) is None
    assert 7 in ov._given_up_turns


def test_override_is_torch_free():
    assert "import torch" not in Path(OV.__file__).read_text()


def test_override_tracks_self_shield_from_public_logs():
    """自己軽減（観測に載らない）を公開ログから復元し、境界の偽陽性を防ぐ。

    打点がちょうど HP と同じ盤面で、相手が前の番に −30 を張っていたら
    確定リーサルは**成立しない**。追跡器を繋がないとここを取り違える
    （関門スモークで実際に「打点300 vs HP300」の介入して勝てない例が出た）。
    """
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=3)      # みつあめ 30+90=120
    opp = _mon_cards(666, 9, hp=120)
    opts = [{"type": OV.OPT_END_TURN}, _attack_opt(LO.SYRUP_STORM)]
    obs = _obs_t2(act, [], opp, my_prize=1, options=opts)
    assert OV.LethalOverride()(_View(obs, chosen=[0])) == [1]   # 軽減なしなら勝てる

    shield_aid = next(iter(LO.self_shield_table()))
    obs2 = _obs_t2(act, [], opp, my_prize=1, options=opts)
    obs2["logs"] = [{"type": 2, "playerIndex": 1},                 # 相手の番
                    {"type": 15, "playerIndex": 1, "attackId": shield_aid,
                     "serial": 9},
                    {"type": 2, "playerIndex": 0}]                 # 自分の番へ
    ov = OV.LethalOverride()
    assert ov(_View(obs2, chosen=[0])) is None and ov.log == []


def test_boss_target_is_measured_after_the_drag_out():
    """ボス対象は**引きずり出した後の盤面**で測る。

    まんようしぐれは相手バトル場のエネ数でも伸びるので、前にいる相手のエネを
    数えると出ない打点を確定リーサルと判定してしまう
    （関門スモークで実際に1件出た偽陽性の再現）。
    """
    swapped = LO.obs_with_opponent_active(
        _obs_bench_opp(_mon_cards(LO.OGERPON_EX, 1, n_grass=3),
                       [], _mon_cards(666, 9, hp=150, n_grass=3),
                       opp_bench=[_mon_cards(756, 10, hp=300)], my_prize=1),
        0)
    op = swapped["current"]["players"][1]
    assert int(op["active"][0]["id"]) == 756          # 呼んだ相手が前に出ている
    assert int(op["bench"][0]["id"]) == 666           # 元のバトル場はベンチへ

    act = _mon_cards(LO.OGERPON_EX, 1, n_grass=3)
    opp_act = _mon_cards(666, 9, hp=150, n_grass=6)   # エネ持ち＝打点を水増しする
    tgt = _mon_cards(756, 10, hp=300)                 # 呼ぶ相手はエネ0
    before = LO.damage_against(LO.MYRIAD_LEAF, _obs_bench_opp(
        act, [], opp_act, opp_bench=[tgt], my_prize=1), tgt)
    after_obs = LO.obs_with_opponent_active(_obs_bench_opp(
        act, [], opp_act, opp_bench=[tgt], my_prize=1), 0)
    after = LO.damage_against(LO.MYRIAD_LEAF, after_obs, tgt)
    assert before > after                              # 前の盤面は過大評価になる

    opts = [{"type": 3, "area": 5, "index": 0, "playerIndex": 1}]
    obs = _obs_bench_opp(act, [], opp_act, opp_bench=[tgt], my_prize=1,
                         context=OV.CTX_SWITCH, options=opts)
    ov = OV.LethalOverride()
    if after < 300:
        assert ov(_View(obs, chosen=[0])) is None and ov.log == []


def test_retreat_lethal_respects_the_defenders_guard():
    """交代リーサルも**相手の**防御効果を見る（自分の昇格先ではない）。

    2026-08-11 の8,100ペア本測定で顕在化した偽陽性の再現。コイン護り持ちを
    「確定」と判定して交代し、教師のより強い手を潰して負けた例が4件出た。
    """
    act = _mon_cards(LO.CHIKORITA, 1, n_grass=1)
    bench = [_mon_cards(LO.OGERPON_EX, 2, n_grass=3)]
    guarded = _mon_cards(878, 9, hp=70)        # Hop's Phantump（Splashing Dodge）
    r = T2.retreat_lethal(_obs_t2(act, bench, guarded, my_prize=1))
    assert r["lethal"] is False
    assert r["routes"] and r["routes"][0]["shield"] is not None


def test_retreat_lethal_requires_the_immediate_basis():
    """確定は**即時基準**のみ。閉包基準（追加装着が要る）は執行できないので除く。

    「その特性を今ターン既に使ったか」は観測に載らず、閉包の前提が崩れる。
    実測: 閉包基準だけで立った交代リーサル4件は全件その手番で勝てなかった。
    """
    act = _mon_cards(LO.CHIKORITA, 1, n_grass=1)
    bench = [_mon_cards(LO.HYDRAPPLE_EX, 2, n_grass=1)]
    opp = _mon_cards(666, 9, hp=300)
    r = T2.retreat_lethal(_obs_t2(act, bench, opp, my_prize=1, hand_ids=(1, 1, 1)))
    for rt in r["routes"]:
        if rt["damage_now"] < rt["target_hp"]:
            assert rt["certain"] is False       # 閉包で届いても確定にしない
    assert r["lethal"] == any(rt["certain"] for rt in r["routes"])


# ================================================== フェーズ6 T21: 本番向け保守化

def test_unknown_card_never_claims_certain():
    """**未知のカードIDには確定を主張しない**（本番は@legacy9外の相手と当たる）。

    未知だと弱点・抵抗力・特性・完封が一切分からない。打点を過大にも過小にも
    見積もりうるので、確定側へ倒してはいけない。
    """
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=6)
    unknown = {"id": 999999, "serial": 9, "hp": 10, "maxHp": 10,
               "energies": [], "energyCards": [], "tools": [], "preEvolution": []}
    opts = [{"type": OV.OPT_END_TURN}, _attack_opt(LO.SYRUP_STORM)]
    obs = _obs_t2(act, [], unknown, my_prize=1, options=opts)
    assert LO.unmodeled_defense(unknown) is not None
    ov = OV.LethalOverride()
    assert ov(_View(obs, chosen=[0])) is None and ov.log == []


def test_cards_with_defensive_text_never_claim_certain():
    """防御的テキストを持つカードには確定を主張しない（条件成立の有無を問わない）。

    全1,267枚の走査で75枚が該当。旧実装（完封＋コイン護りのみ）は17枚しか
    検出できておらず、58枚が素通りしていた。代表例:
      117 Cornerstone Mask Ogerpon ex … **特性持ちからのダメージを全て無効**
      210 Pikachu ex / 533 Crustle    … HP満タンならKOされない（Sturdy系）
    """
    risky = LO.defensive_text_cards()
    assert len(risky) >= 70
    for cid in (117, 210, 533, 83, 175):
        assert cid in risky, f"{cid} が防御的テキスト集合に入っていない"
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=6)
    for cid in (117, 210, 533):
        tough = _mon_cards(cid, 9, hp=10)
        opts = [{"type": OV.OPT_END_TURN}, _attack_opt(LO.SYRUP_STORM)]
        obs = _obs_t2(act, [], tough, my_prize=1, options=opts)
        ov = OV.LethalOverride()
        assert ov(_View(obs, chosen=[0])) is None, f"{cid} に対して発火した"


def test_defensive_tool_blocks_certainty():
    """道具で後付けされた防御（Survival Brace 1155）も見る。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=6)
    braced = _mon_cards(666, 9, hp=10)
    braced["tools"] = [{"id": 1155, "serial": 800}]
    assert LO.unmodeled_defense(braced) == "defensive_tool(1155)"
    opts = [{"type": OV.OPT_END_TURN}, _attack_opt(LO.SYRUP_STORM)]
    ov = OV.LethalOverride()
    assert ov(_View(_obs_t2(act, [], braced, my_prize=1, options=opts),
                    chosen=[0])) is None


def test_unknown_stadium_blocks_certainty():
    """未知のスタジアムが出ている間は確定を主張しない（軽減量が分からない）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=6)
    opp = _mon_cards(666, 9, hp=10)
    obs = _obs_t2(act, [], opp, my_prize=1,
                  options=[{"type": OV.OPT_END_TURN},
                           _attack_opt(LO.SYRUP_STORM)])
    assert LO.unmodeled_defense(opp, obs) is None          # スタジアム無しなら通る
    obs["current"]["stadium"] = [{"id": 999999}]
    assert LO.unmodeled_defense(opp, obs) == "unknown_stadium(999999)"
    ov = OV.LethalOverride()
    assert ov(_View(obs, chosen=[0])) is None


def test_override_survives_malformed_observations():
    """欠損フィールドだらけの合成 obs でも落ちず、発火もしない。

    本番で例外を漏らすとエージェントが Error 扱いになる。落ちないことと
    「分からないときは介入しない」ことの両方を固定する。
    """
    broken = [
        {},
        {"current": None, "select": None},
        {"current": {}, "select": {"context": 0, "option": []}},
        {"current": {"yourIndex": 0, "players": []},
         "select": {"context": 0, "option": [{"type": 13, "attackId": 195}]}},
        {"current": {"yourIndex": 0, "turn": 3,
                     "players": [{"active": [], "bench": [], "prize": []},
                                 {"active": [], "bench": []}]},
         "select": {"context": 0, "option": [{"type": 13}]}},
        {"current": {"yourIndex": 0, "turn": 3,
                     "players": [{"active": [None]}, {"active": [None]}]},
         "select": {"context": 30, "option": [{"energyIndex": 0}]}},
    ]
    ov = OV.LethalOverride()
    for obs in broken:
        assert ov(_View(obs, chosen=[0])) is None
    assert [r for r in ov.log if r["kind"] != "error"] == []


# ============================================== フェーズ7 T23: 反実仮想API（自分側）

def test_obs_with_my_active_swaps_and_pays_retreat_cost():
    """自分側の交代後盤面。にげるコストのエネ喪失が反映される。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=3)      # にげる3
    bench = [_mon_cards(LO.OGERPON_EX, 2, n_grass=2)]
    opp = _mon_cards(666, 9, hp=300)
    obs = _obs_t2(act, bench, opp, my_prize=1)
    nxt = T2.obs_with_my_active(obs, 0)
    ps = nxt["current"]["players"][0]
    assert int(ps["active"][0]["id"]) == LO.OGERPON_EX      # 昇格した
    assert int(ps["bench"][0]["id"]) == LO.HYDRAPPLE_EX     # 元アクティブはベンチへ
    assert nxt["current"]["retreated"] is True
    # 元アクティブのエネはコストぶん減っている（energyCards と energies の両方）
    old = ps["bench"][0]
    assert len(old["energyCards"]) == 0 and len(old["energies"]) == 0
    # 元の obs は壊さない
    assert len(obs["current"]["players"][0]["active"][0]["energyCards"]) == 3


def test_obs_with_my_active_without_paying_cost():
    """`pay_retreat_cost=False` は素の入れ替え（KO後の昇格など）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=3)
    bench = [_mon_cards(LO.OGERPON_EX, 2, n_grass=2)]
    obs = _obs_t2(act, bench, _mon_cards(666, 9, hp=300), my_prize=1)
    nxt = T2.obs_with_my_active(obs, 0, pay_retreat_cost=False)
    ps = nxt["current"]["players"][0]
    assert int(ps["active"][0]["id"]) == LO.OGERPON_EX
    assert len(ps["bench"][0]["energyCards"]) == 3          # エネは減らない
    assert nxt["current"].get("retreated") is not True      # にげてはいない


def test_obs_with_my_active_refuses_when_cannot_pay():
    """エネ不足で にげられないなら盤面を動かさない（偽の交代を作らない）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=1)         # にげる3 に1枚では足りない
    bench = [_mon_cards(LO.OGERPON_EX, 2, n_grass=2)]
    obs = _obs_t2(act, bench, _mon_cards(666, 9, hp=300), my_prize=1)
    nxt = T2.obs_with_my_active(obs, 0)
    assert int(nxt["current"]["players"][0]["active"][0]["id"]) == LO.HYDRAPPLE_EX


def test_obs_with_my_active_preserves_appear_this_turn():
    """`appearThisTurn` は保存される（実測: にげてもフリップしない・504件で0）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=3)
    bench = [_mon_cards(LO.OGERPON_EX, 2, n_grass=2)]
    bench[0]["appearThisTurn"] = True
    act["appearThisTurn"] = False
    obs = _obs_t2(act, bench, _mon_cards(666, 9, hp=300), my_prize=1)
    ps = T2.obs_with_my_active(obs, 0)["current"]["players"][0]
    assert ps["active"][0]["appearThisTurn"] is True        # 昇格しても True のまま
    assert ps["bench"][0]["appearThisTurn"] is False


def test_obs_with_my_active_matches_retreat_lethal_internals():
    """`retreat_lethal` が内部で使う盤面と、公開APIの出力が一致すること。

    T23 の一本化は「同じ機能を2つ持たない」ためのものなので、
    下位関数と公開APIがずれていないことを固定する。
    """
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=3)
    bench = [_mon_cards(LO.OGERPON_EX, 2, n_grass=2)]
    obs = _obs_t2(act, bench, _mon_cards(666, 9, hp=300), my_prize=1)
    plan = T2.plan_retreat_discard(act, 3, False)
    a = T2._obs_after_promote(obs, 0, plan["discard"])
    b = T2.obs_with_my_active(obs, 0)
    assert a["current"]["players"][0] == b["current"]["players"][0]


# ================================================ フェーズ7 T24: 損失側の材料

def test_retreat_loss_features_shape_and_loss_side():
    """f9d は常に入る（逃げ可否と無関係に「失う損失」は存在する）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=4)      # ex＝サイド2・エネ4
    obs = _obs_t2(act, [], _mon_cards(666, 9, hp=300), my_prize=1)
    v = OF.retreat_loss_features(obs)
    assert v.shape == (OF.RETREAT_LOSS_DIM,) and OF.RETREAT_LOSS_DIM == 5
    assert abs(float(v[0]) - 2.0 / OF.PRIZE_SCALE) < 1e-6      # ex → 2/3
    assert abs(float(v[1]) - 4.0 / OF.ENERGY_SCALE) < 1e-6     # エネ4 → 4/12
    # ベンチが無いので にげられない → f10a/f10c は 0 のまま
    assert float(v[2]) == 0.0 and float(v[3]) == 0.0 and float(v[4]) == 0.0


def test_retreat_loss_features_damage_drop_and_post_damage():
    """f10a_dmgdrop と f10c が、実際の交代後盤面の打点と整合する。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=4)
    bench = [_mon_cards(LO.CHIKORITA, 2, n_grass=0)]     # 昇格しても殴れない
    opp = _mon_cards(666, 9, hp=300)
    obs = _obs_t2(act, bench, opp, my_prize=1)
    v = OF.retreat_loss_features(obs)
    before = max(LO.damage_against(a, obs, opp) for a in LO.usable_attacks(obs))
    nxt = T2.obs_with_my_active(obs, 0)
    after = max((LO.damage_against(a, nxt, opp) for a in LO.usable_attacks(nxt)),
                default=0)
    assert abs(float(v[3]) - (before - after) / OF.DMG_SCALE) < 1e-6
    assert abs(float(v[4]) - after / OF.DMG_SCALE) < 1e-6
    assert float(v[3]) > 0.0        # 弱い子へ替えると打点は落ちる


def test_promotion_candidate_features_only_on_promotion():
    """f11b/c は昇格の選択でのみ非ゼロ。通常の MAIN では全ゼロ。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=4)
    obs = _obs_t2(act, [], _mon_cards(666, 9, hp=300), my_prize=1,
                  options=[_attack_opt(LO.SYRUP_STORM)])
    assert np.allclose(OF.promotion_candidate_features(obs), 0.0)


def test_promotion_candidate_features_separate_power_and_loss():
    """攻撃力(f11b)と損失(f11c)を別列に持つ（線形結合で潰さない）。"""
    opts = [{"type": 3, "area": 5, "index": 0, "playerIndex": 0},
            {"type": 3, "area": 5, "index": 1, "playerIndex": 0}]
    bench = [_mon_cards(LO.CHIKORITA, 2, n_grass=0),        # 殴れない・失っても安い
             _mon_cards(LO.OGERPON_EX, 3, n_grass=3)]       # 殴れる・失うと痛い
    obs = _obs_t2(None, bench, _mon_cards(149, 9, hp=40), my_prize=1,
                  context=T2.CTX_TO_ACTIVE, options=opts)
    f = OF.promotion_candidate_features(obs)
    assert f.shape == (2, OF.PROMOTION_CAND_DIM)
    assert f[1, 0] > f[0, 0]      # オーガポンの方が攻撃力が高い
    assert f[1, 1] > f[0, 1]      # オーガポンの方が失う損失も大きい


def test_promotion_candidate_features_ignore_boss_target():
    """ctx=3 でも playerIndex が相手ならボス対象。昇格候補ではないので触らない。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=4)
    opts = [{"type": 3, "area": 5, "index": 0, "playerIndex": 1}]
    obs = _obs_bench_opp(act, [], _mon_cards(666, 9, hp=300),
                         opp_bench=[_mon_cards(149, 10, hp=40)], my_prize=1,
                         context=T2.CTX_SWITCH, options=opts)
    assert np.allclose(OF.promotion_candidate_features(obs), 0.0)


def test_t24_features_are_not_wired_into_the_schema():
    """**まだスキーマに載せない**（①材料→②ルール→③NN の順序を守る）。

    価値が確定する前に次元を動かすと C5 の再エンコードが無駄になる。
    """
    assert V3.SCHEMA_VERSION == "soft_distill_v3_5"
    act = _mon(LO.HYDRAPPLE_EX, 1, energies=[1, 1, 1, 1])
    obs = _obs(act, _mon(666, 9, hp=300),
               [{"type": OPT_ATTACK, "attackId": LO.SYRUP_STORM}])
    enc = V3.encode_observation_v3(obs, None)
    assert enc["candidate_cont"].shape[1] == V3.CANDIDATE_CONT_DIM
    assert enc["global_feats"].shape[0] == V3.GLOBAL_DIM_V3


# ============================================ フェーズ7 T25: 逃げオーバーライド

from ptcg_rl.board_reading import escape_override as EO   # noqa: E402


def test_escape_off_never_intervenes():
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=4)
    bench = [_mon_cards(LO.OGERPON_EX, 2, n_grass=1)]
    obs = _obs_t2(act, bench, _mon_cards(666, 9, hp=300), my_prize=3,
                  options=[{"type": OV.OPT_END_TURN}, {"type": OV.OPT_RETREAT}])
    assert EO.EscapeOverride(enabled=False)(_View(obs, chosen=[0])) is None


def test_escape_waits_while_teacher_is_building():
    """教師がターンを閉じていない間は評価すらしない（組み立てを壊さない）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=4)
    bench = [_mon_cards(LO.OGERPON_EX, 2, n_grass=1)]
    obs = _obs_t2(act, bench, _mon_cards(666, 9, hp=300), my_prize=3,
                  options=[{"type": OV.OPT_PLAY_CARD, "index": 0},
                           {"type": OV.OPT_RETREAT}])
    ov = EO.EscapeOverride()
    assert ov(_View(obs, chosen=[0])) is None
    assert ov.gate["candidates"] == 0        # 評価に入っていない


def test_escape_does_not_fire_without_threat():
    """束縛で落ちないなら逃げない（相手が殴れない盤面）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=4)
    bench = [_mon_cards(LO.OGERPON_EX, 2, n_grass=1)]
    opp = _mon_cards(149, 9, hp=40)          # エネ0で撃てない
    obs = _obs_t2(act, bench, opp, my_prize=3,
                  options=[{"type": OV.OPT_END_TURN}, {"type": OV.OPT_RETREAT}])
    ov = EO.EscapeOverride()
    assert ov(_View(obs, chosen=[0])) is None
    assert ov.log == []


def test_escape_respects_loss_threshold():
    """損失が閾値未満なら逃げない（安い相手のために打点を捨てない）。

    閾値は事前登録で確定: prize_value>=2（ex以上） または 積んだエネ>=3。
    """
    ov = EO.EscapeOverride()
    assert ov.min_prize == 2 and ov.min_energy == 3
    # チコリータ（非ex・prize 1）にエネ0 → どちらの条件も満たさない
    cheap = _mon_cards(LO.CHIKORITA, 1, n_grass=0)
    assert LO.prize_value(LO.CHIKORITA) < ov.min_prize


def test_escape_never_touches_boss_target():
    """ボスの対象選択には**絶対に**触らない（親クラスの機能を無効化）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=4)
    opts = [{"type": 3, "area": 5, "index": 0, "playerIndex": 1},
            {"type": 3, "area": 5, "index": 1, "playerIndex": 1}]
    obs = _obs_bench_opp(act, [], _mon_cards(666, 9, hp=330),
                         opp_bench=[_mon_cards(666, 10, hp=330),
                                    _mon_cards(149, 11, hp=40)],
                         my_prize=1, context=OV.CTX_SWITCH, options=opts)
    ov = EO.EscapeOverride()
    assert ov(_View(obs, chosen=[0])) is None and ov.log == []
    # 同じ盤面でリーサル側は差し替える（＝差分が意図どおりであることの対照）
    assert OV.LethalOverride()(_View(obs, chosen=[0])) == [1]


def test_escape_gate_counters_are_reported():
    """保守化ゲートの内訳が記録される（REV:24 条件2・報告必須）。"""
    ov = EO.EscapeOverride()
    for k in ("candidates", "unknown_skipped", "no_safe_bench",
              "below_threshold", "lethal_first", "fired"):
        assert k in ov.gate and ov.gate[k] == 0


def test_escape_survives_malformed_observations():
    ov = EO.EscapeOverride()
    for obs in ({}, {"current": None, "select": None},
                {"current": {}, "select": {"context": 0, "option": []}}):
        assert ov(_View(obs, chosen=[0])) is None
    assert [r for r in ov.log if r["kind"] != "error"] == []


def test_escape_is_torch_free():
    assert "import torch" not in Path(EO.__file__).read_text()


# ================================ フェーズ7 T25-③: obs_after_closure（C3 納品）

def test_obs_after_closure_attaches_deterministic_energy():
    """手札の基本草を決定的装着ぶんだけ貼り、energyCards と energies を整合させる。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=1)
    obs = _obs_t2(act, [], _mon_cards(666, 9, hp=300), my_prize=1,
                  hand_ids=(1, 1))                     # 手札に草2枚
    plan = LO._attach_plan(obs)
    nxt = T2.obs_after_closure(obs)
    a = nxt["current"]["players"][0]["active"][0]
    assert len(a["energyCards"]) == 1 + plan["deterministic_attach"]
    assert len(a["energies"]) == 1 + plan["deterministic_attach"]
    assert nxt["current"]["energyAttached"] is True
    assert nxt["closure"]["deterministic_attach"] == plan["deterministic_attach"]
    # 元の obs は壊さない
    assert len(obs["current"]["players"][0]["active"][0]["energyCards"]) == 1


def test_obs_after_closure_respects_meganium_doubling():
    """メガニウム在場では1枚が `energies` 2個ぶんとして載る（観測仕様どおり）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=1, meganium_doubling=True)
    bench = [_mon_cards(LO.MEGANIUM, 2, n_grass=0)]
    obs = _obs_t2(act, bench, _mon_cards(666, 9, hp=300), my_prize=1,
                  hand_ids=(1,))
    nxt = T2.obs_after_closure(obs)
    assert nxt["closure"]["meganium"] is True
    assert nxt["closure"]["per_card_energies"] == 2


def test_obs_after_closure_declares_what_it_does_not_model():
    """閉じ切っていないことを返り値に明示する（束縛側で安全に使うため）。"""
    obs = _obs_t2(_mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=1), [],
                  _mon_cards(666, 9, hp=300), my_prize=1, hand_ids=(1,))
    nm = T2.obs_after_closure(obs)["closure"]["not_modeled"]
    for k in ("evolution", "supporter", "item", "boss", "opponent_choice"):
        assert k in nm


def test_obs_after_closure_is_a_noop_without_hand_grass():
    """貼る草が無ければ盤面は変わらない（energyAttached だけが立つ）。"""
    act = _mon_cards(LO.HYDRAPPLE_EX, 1, n_grass=2)
    obs = _obs_t2(act, [], _mon_cards(666, 9, hp=300), my_prize=1, hand_ids=())
    nxt = T2.obs_after_closure(obs)
    a = nxt["current"]["players"][0]["active"][0]
    assert len(a["energyCards"]) == 2 and len(a["energies"]) == 2
    assert nxt["closure"]["deterministic_attach"] == 0
