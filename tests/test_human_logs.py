"""人間112試合ログの変換結果の自己検定（H1/T1 の G0）。

親が独立実装で得た値を**定数として直書き**し、変換のバグを検出する。
特に文脈内訳（`test_context_breakdown`）は変換の正しさに最も敏感で、
ここがずれるときは席の同定か決定の抽出のどちらかが壊れている。

前提: `.venv/bin/python scripts/convert_human_logs.py --overwrite` が実行済み。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
DATA_DIR = _REPO / "data" / "human_replay" / "pathA_user112"

# --- 親が独立実装で測った期待値（README §1 / orders/H1.md T1 自己検定） ------
EXPECTED_SAMPLES = 8030
EXPECTED_GAMES = 112
EXPECTED_RECORD = {"win": 101, "loss": 11, "draw": 0}
EXPECTED_OPPONENTS = {
    "kanga_doorman": 29, "alakD": 26, "marnie": 12, "grimm_live": 10,
    "lucario": 8, "kanga": 7, "lop_live": 5, "dragapult": 4,
    "lopunny": 4, "hydra_mirror": 3, "drag_live": 3, "archaludon": 1,
}
EXPECTED_CONTEXTS = {
    "MAIN": 4703, "TO_HAND": 1272, "ATTACH_TO": 803, "SWITCH": 233,
    "ATTACH_FROM": 230, "DISCARD_ENERGY": 229, "TO_ACTIVE": 157, "DISCARD": 123,
}

pytestmark = pytest.mark.skipif(
    not (DATA_DIR / "manifest.json").exists(),
    reason="convert_human_logs.py 未実行",
)


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((DATA_DIR / "manifest.json").read_text())


@pytest.fixture(scope="module")
def samples() -> list[dict]:
    import sys

    if str(_REPO / "src") not in sys.path:
        sys.path.insert(0, str(_REPO / "src"))
    from ptcg_rl.data.episode_convert import load_human_samples

    return load_human_samples(str(DATA_DIR / "shard_*.pt"))


# --- 1. サンプル総数 --------------------------------------------------------

def test_sample_count(samples: list[dict], manifest: dict) -> None:
    assert len(samples) == EXPECTED_SAMPLES
    assert manifest["samples"] == EXPECTED_SAMPLES


# --- 2. ユニーク game_id ----------------------------------------------------

def test_unique_game_ids(samples: list[dict], manifest: dict) -> None:
    ids = {int(s["game_id"]) for s in samples}
    assert len(ids) == EXPECTED_GAMES
    assert manifest["games"] == EXPECTED_GAMES
    # `info` が空のままだと全試合 0 になる（README F10）。0 は採番失敗の印。
    assert 0 not in ids


# --- 3. 対面内訳 ------------------------------------------------------------

def test_opponent_breakdown(samples: list[dict], manifest: dict) -> None:
    assert manifest["opponent_breakdown"] == EXPECTED_OPPONENTS
    # サンプル側からも試合単位で数え直す（manifest の自己申告を信用しない）
    by_game = {int(s["game_id"]): s["opponent"] for s in samples}
    counts: dict[str, int] = {}
    for opp in by_game.values():
        counts[opp] = counts.get(opp, 0) + 1
    assert counts == EXPECTED_OPPONENTS


# --- 4. 勝敗 ----------------------------------------------------------------

def test_record(samples: list[dict], manifest: dict) -> None:
    assert manifest["record"] == EXPECTED_RECORD
    won_by_game = {int(s["game_id"]): bool(s["won"]) for s in samples}
    assert sum(won_by_game.values()) == EXPECTED_RECORD["win"]
    assert len(won_by_game) - sum(won_by_game.values()) == EXPECTED_RECORD["loss"]


# --- 5. selected が候補範囲内 -----------------------------------------------

def test_selected_in_range(samples: list[dict]) -> None:
    for s in samples:
        n = len(s["candidate_type_ids"])
        for a in s["selected"]:
            assert 0 <= int(a) < n, f"game {s['game_id']}: {a} not in [0,{n})"


# --- 6. deck_fp が単一（本人席だけを取れている証明） ------------------------

def test_single_deck_fp(samples: list[dict], manifest: dict) -> None:
    fps = {s["deck_fp"] for s in samples}
    assert len(fps) == 1
    assert fps == {manifest["deck_fp"]}
    # 相手デッキは複数種あるはず（片側だけを取れている裏付け）
    assert len({s["opponent_deck_fp"] for s in samples}) > 1


# --- 7. 文脈内訳（変換バグに最も敏感） --------------------------------------

def test_context_breakdown(samples: list[dict], manifest: dict) -> None:
    counts: dict[str, int] = {}
    for s in samples:
        counts[s["select_context_name"]] = counts.get(s["select_context_name"], 0) + 1
    for name, expected in EXPECTED_CONTEXTS.items():
        assert counts.get(name, 0) == expected, (
            f"{name}: {counts.get(name, 0)} != {expected}（変換のバグ）"
        )
    assert manifest["context_breakdown"] == counts


# --- 追加: デッキが PathA と 60/60 一致していること（F1 の再確認） ----------

def test_deck_matches_pathA() -> None:
    from collections import Counter

    user = Counter(
        (_REPO / "data" / "human_replay" / "_raw_user112"
         / "Hydrapple_user_20260808.csv").read_text().split()
    )
    patha = Counter((_REPO / "decks" / "HydrapplePathA" / "deck.csv").read_text().split())
    assert sum(user.values()) == 60
    assert user == patha


# --- 8. teacher_scores の長さが候補数と一致（T1-b） -------------------------

def test_teacher_scores_length(samples: list[dict]) -> None:
    for s in samples:
        assert "teacher_scores" in s, f"game {s['game_id']} に teacher_scores が無い"
        assert len(s["teacher_scores"]) == len(s["candidate_type_ids"]), (
            f"game {s['game_id']} dec{s['decision_index']}: "
            f"{len(s['teacher_scores'])} != {len(s['candidate_type_ids'])}"
        )


# --- 9. 教師 vs 人間 の一致率が親の実測（46.4%）を再現 ----------------------

def test_teacher_human_agreement(samples: list[dict], manifest: dict) -> None:
    """親の実測値の定義は **順序込みの完全一致**（`selected` の列がそのまま同じ）。

    first一致(47.21%)・集合一致(47.37%)では TO_HAND / DISCARD が再現しない。
    複数選択のある文脈でだけ差が出るため、定義の違いは順序の扱いに帰着する。
    """
    tot: dict[str, int] = {}
    hit: dict[str, int] = {}
    for s in samples:
        c = s["select_context_name"]
        tot[c] = tot.get(c, 0) + 1
        same = ([int(x) for x in s["teacher_selected"]]
                == [int(x) for x in s["selected"]])
        hit[c] = hit.get(c, 0) + int(same)

    overall = 100.0 * sum(hit.values()) / sum(tot.values())
    assert abs(overall - 46.4) <= 1.0, f"全体一致率 {overall:.2f}% != 46.4%±1"

    # 文脈別も親の実測に合わせる（ここがずれるのは教師の呼び方が壊れている印）
    for ctx, expected in (("MAIN", 41.8), ("TO_HAND", 25.9),
                          ("ATTACH_TO", 82.1), ("SWITCH", 54.5),
                          ("DISCARD", 8.9)):
        got = 100.0 * hit[ctx] / tot[ctx]
        assert abs(got - expected) <= 1.0, f"{ctx}: {got:.2f}% != {expected}%±1"

    # manifest は来歴ファイルとして後からずっと参照される。**標準定義(ordered)が
    # そこに載っていること**と、値がサンプルからの再計算と一致することを固定する
    # （first定義の 47.21% を「この人間ログの一致率」と誤読させないため）
    t = manifest["teacher"]
    assert t["agree_definition_standard"] == "ordered"
    assert "AGREEMENT_DEFINITION_NOTE" in t
    assert abs(t["agree_ordered_overall"] - sum(hit.values()) / sum(tot.values())) < 1e-6
    for ctx in ("MAIN", "TO_HAND", "ATTACH_TO", "SWITCH", "DISCARD"):
        assert abs(t["agree_ordered_by_context"][ctx]
                   - hit[ctx] / tot[ctx]) < 1e-6, f"{ctx} の manifest 値がずれている"


# --- 10. 学習経路で teacher_scores が実際に使われる --------------------------

def test_teacher_input_reaches_batch(samples: list[dict]) -> None:
    """`_apply_teacher_residual` の「純粋Δを返す枝」に落ちないことの表明。

    ゲート無しの残差重みは teacher_scores が欠けても**例外を出さない**ので、
    バッチに実際に載っていることをここで固定する。
    """
    import sys

    if str(_REPO / "src") not in sys.path:
        sys.path.insert(0, str(_REPO / "src"))
    from ptcg_rl.soft_distill_v3.model import collate_v3

    batch = collate_v3(samples[:64], "cpu")
    assert batch.teacher_scores is not None
    assert batch.teacher_scores.shape[0] == 64
    # 全候補が -1e9 のまま（＝1件も書き込まれていない）ではないこと
    assert bool((batch.teacher_scores > -1e8).any())


# --- 追加: 特徴スキーマが現行 features.py と一致 ----------------------------

def test_feature_schema_current(manifest: dict) -> None:
    import sys

    if str(_REPO / "src") not in sys.path:
        sys.path.insert(0, str(_REPO / "src"))
    from ptcg_rl.soft_distill_v3 import features as V3

    assert manifest["feature_schema"] == V3.SCHEMA_VERSION == "soft_distill_v3_5"
    assert manifest["global_dim"] == V3.GLOBAL_DIM_V3
