"""人間対局インフラ（live_view / recorder / CLI入力検証）のテスト。SDK不要。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "human_play_cli", REPO / "scripts" / "human_play_cli.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------- live_view ----------

def test_build_env_json_shape():
    from ptcg_rl.eval.live_view import build_env_json
    viz = [{"select": None, "logs": [], "current": {}, "selected": []}
           for _ in range(5)]
    env = build_env_json(viz, ["p0", "p1"])
    assert env["info"]["TeamNames"] == ["p0", "p1"]
    assert env["statuses"] == ["ACTIVE", "INACTIVE"]
    assert len(env["steps"]) == 5
    assert env["steps"][0][0]["visualize"] is not viz  # コピーされている
    assert env["steps"][0][0]["visualize"] == viz
    assert all(len(pair) == 2 for pair in env["steps"])
    assert "visualize" not in env["steps"][1][0]


def test_build_env_json_done_and_empty():
    from ptcg_rl.eval.live_view import build_env_json
    env = build_env_json([], ["a", "b"], done=True, rewards=[1, -1])
    assert env["statuses"] == ["DONE", "DONE"]
    assert env["rewards"] == [1, -1]
    assert len(env["steps"]) == 1  # 空でも最低1ステップ


def _viz_item(actor: int) -> dict:
    return {
        "current": {"yourIndex": actor, "looking": [{"id": 5}], "players": [
            {"hand": [{"id": 7, "name": "A"}], "prize": [{"id": 1}, None],
             "deck": [{"id": 2}], "deckCount": 1, "handCount": 1,
             "discard": [{"id": 8}]},
            {"hand": [{"id": 9, "name": "B"}], "prize": [{"id": 3}],
             "deck": [{"id": 4}], "deckCount": 1, "handCount": 1,
             "discard": [{"id": 6}]},
        ]},
        "select": {"option": [{}]}, "selected": [0], "logs": [{"type": 4}],
    }


def test_redact_viz_opponent_turn():
    from ptcg_rl.eval.live_view import redact_viz_for_player
    item = _viz_item(actor=1)
    red = redact_viz_for_player([item], viewer=0)[0]
    p0, p1 = red["current"]["players"]
    assert p0["hand"][0]["id"] == 7                    # 自分の手札は見える
    assert p1["hand"][0]["id"] == 0                    # 相手の手札は裏向き
    assert p0["deck"] == [] and p1["deck"] == []       # 山札は両者中身なし
    assert p0["prize"] == [None, None] and p1["prize"] == [None]  # サイド裏向き
    assert p0["discard"] and p1["discard"]             # トラッシュは公開
    assert red["select"] is None and red["selected"] is None  # 相手の選択UI遮断
    assert red["logs"] == [] and red["current"]["looking"] is None
    assert item["current"]["players"][1]["hand"][0]["id"] == 9  # 元は非破壊


def test_redact_viz_own_turn_keeps_ui():
    from ptcg_rl.eval.live_view import redact_viz_for_player
    red = redact_viz_for_player([_viz_item(actor=0)], viewer=0)[0]
    assert red["select"] is not None and red["selected"] == [0]
    assert red["logs"] and red["current"]["looking"]   # 自分手番はUI/logs維持
    assert red["current"]["players"][1]["hand"][0]["id"] == 0  # 相手手札は常に裏


def test_env_template_exists():
    from ptcg_rl.eval.live_view import load_env_template
    tpl = load_env_template()
    assert "configuration" in tpl and "specification" in tpl
    assert "steps" not in tpl  # 骨格のみ


# ---------- recorder ----------

def test_recorder_roundtrip(tmp_path):
    from ptcg_rl.data.human_match_recorder import HumanMatchRecorder
    rec = HumanMatchRecorder(tmp_path / "m", meta={"opponent": "ionos"})
    obs = {"current": {"turn": 3, "yourIndex": 0},
           "select": {"context": 21, "option": [{}, {}], "minCount": 1,
                      "maxCount": 1},
           "search_begin_input": "xyz"}
    rec.record(0, obs, [1], "human", 1234.5, suggest=[0])
    rec.record(1, obs, [0], "opponent")
    result = rec.finalize(winner=0, turns=3, steps=10, viz=[{"a": 1}],
                          team_names=["x", "y"], save_html=False)
    assert result["decisions"] == 2 and not result["aborted"]

    rows = [json.loads(line)
            for line in (tmp_path / "m" / "decisions.jsonl").open()]
    assert [r["i"] for r in rows] == [0, 1]
    assert rows[0]["context"] == 21 and rows[0]["source"] == "human"
    assert rows[0]["suggest"] == [0] and rows[1]["suggest"] is None
    assert rows[0]["obs"]["search_begin_input"] == "xyz"
    meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    assert meta["opponent"] == "ionos" and meta["schema"] == "human_match_v1"
    assert json.loads((tmp_path / "m" / "visualize.json").read_text()) == [{"a": 1}]


# ---------- CLI入力検証 ----------

@pytest.fixture(scope="module")
def cli():
    return _load_cli()


def _sel(n=4, lo=1, hi=1):
    return {"option": [{} for _ in range(n)], "minCount": lo, "maxCount": hi}


def test_parse_selection_valid(cli):
    assert cli._parse_selection("2", _sel()) == [2]
    assert cli._parse_selection("0 3", _sel(lo=2, hi=2)) == [0, 3]
    assert cli._parse_selection("0,3", _sel(lo=2, hi=2)) == [0, 3]
    assert cli._parse_selection("", _sel(lo=0, hi=2)) == []


def test_parse_selection_invalid(cli):
    assert cli._parse_selection("x", _sel()) is None          # 数字でない
    assert cli._parse_selection("5", _sel()) is None          # 範囲外
    assert cli._parse_selection("1 1", _sel(hi=2)) is None    # 重複
    assert cli._parse_selection("", _sel(lo=1)) is None       # 少なすぎ
    assert cli._parse_selection("0 1 2", _sel(hi=2)) is None  # 多すぎ


def test_recorder_refuses_overwrite(tmp_path):
    from ptcg_rl.data.human_match_recorder import HumanMatchRecorder
    rec = HumanMatchRecorder(tmp_path / "m", meta={})
    rec.record(0, {"current": {}, "select": {}}, [], "human")
    rec.finalize(0, 1, 1, [], ["a", "b"], save_html=False)
    with pytest.raises(FileExistsError):
        HumanMatchRecorder(tmp_path / "m", meta={})


def test_selection_ok(cli):
    sel = _sel(n=4, lo=1, hi=2)
    assert cli._selection_ok([0], sel)
    assert cli._selection_ok([3, 0], sel)
    assert not cli._selection_ok([], sel)         # 少なすぎ
    assert not cli._selection_ok([0, 1, 2], sel)  # 多すぎ
    assert not cli._selection_ok([4], sel)        # 範囲外
    assert not cli._selection_ok([1, 1], sel)     # 重複


def test_suggest_fallback(cli):
    fb = cli._SuggestFallback()
    fb.set([2, 5])
    assert not fb.used
    assert fb({"any": "obs"}) == [2, 5]
    assert fb.used            # 呼ばれたことを検出できる（source判定に使用）
    fb.set([1])
    assert not fb.used        # setでリセット


def test_should_stop(cli):
    stop = frozenset(cli.DEFAULT_STOP_CONTEXTS)
    # ホワイトリストcontextは無条件停止
    assert cli._should_stop({"context": 21, "option": []}, stop)
    assert cli._should_stop({"context": 13, "option": []}, stop)
    # ダメカン個数決定（アドレナブレインの「何個動かすか」= ctx40）も停止
    assert cli._should_stop({"context": 40, "option": []}, stop)
    assert cli._should_stop({"context": 39, "option": []}, stop)
    # main action は特性オプションがある時だけ停止
    assert not cli._should_stop({"context": 0, "option": [{"type": 7}]}, stop)
    assert cli._should_stop(
        {"context": 0, "option": [{"type": 7}, {"type": 10}]}, stop)
    # その他contextは停止しない
    assert not cli._should_stop({"context": 7, "option": [{"type": 3}]}, stop)
