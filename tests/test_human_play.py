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


# ---------- start_pool ----------

def _mon(cid, hp, mx, energies=()):
    return {"id": cid, "hp": hp, "maxHp": mx, "energies": list(energies)}


def _pool_obs(seat=0, munki_energy=(), own_dmg=False, opp_hp=100, turn=5):
    me = {"active": [_mon(112, 110, 110, munki_energy)],
          "bench": [_mon(119, 40 if own_dmg else 70, 70)],
          "handCount": 3, "deckCount": 40, "prize": [None] * 6}
    opp = {"active": [_mon(343, opp_hp, 80)], "bench": [],
           "handCount": 4, "deckCount": 41, "prize": [None] * 6}
    players = [me, opp] if seat == 0 else [opp, me]
    return {"current": {"turn": turn, "yourIndex": seat, "players": players},
            "select": {"option": [{}], "minCount": 1, "maxCount": 1},
            "search_begin_input": "sbi"}


def test_board_tags_adrena_ready():
    from ptcg_rl.data.start_pool import board_tags
    tags = board_tags(_pool_obs(munki_energy=[7], own_dmg=True, opp_hp=20), 0)
    assert "munki_in_play" in tags and "munki_armed" in tags
    assert "own_damage" in tags and "adrena_ready" in tags
    assert "opp_low_hp" in tags
    # 悪エネなし→armedにならない
    tags2 = board_tags(_pool_obs(munki_energy=[5], own_dmg=True), 0)
    assert "munki_in_play" in tags2 and "munki_armed" not in tags2
    assert "adrena_ready" not in tags2


def test_build_pool_layers_and_dedup(tmp_path):
    import json
    from ptcg_rl.data.start_pool import build_pool
    mdir = tmp_path / "sess" / "game00"
    mdir.mkdir(parents=True)
    (mdir / "meta.json").write_text(json.dumps(
        {"decks": {"player0": [1] * 60, "player1": [2] * 60}}))
    rows = []
    for i in range(8):
        obs = _pool_obs(turn=2 + i)
        rows.append({"i": i, "player": 0, "obs": obs, "source": "policy",
                     "chosen": [0]})
    rows.append(dict(rows[-1], i=8))  # 同一盤面（turn同じ）→ dedupされる
    (mdir / "decisions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "pool.jsonl"
    manifest = build_pool([tmp_path / "sess"], out, layers=4)
    assert manifest["entries"] == 8 and manifest["duplicates_skipped"] == 1
    entries = [json.loads(line) for line in out.open()]
    layers = {e["layer"] for e in entries}
    assert layers == {0, 1, 2, 3}
    # remaining小（終局近い）ほど層番号が小さい
    by_rem = sorted(entries, key=lambda e: e["remaining"])
    assert by_rem[0]["layer"] == 0 and by_rem[-1]["layer"] == 3


def test_should_stop_attach_in_main(cli):
    stop = frozenset(cli.DEFAULT_STOP_CONTEXTS)
    # main actionに装着(type8)があれば停止（エネ手貼りの采配を渡す）
    assert cli._should_stop({"context": 0, "option": [{"type": 7}, {"type": 8}]}, stop)
    # 装着も特性も無いmain actionは停止しない
    assert not cli._should_stop({"context": 0, "option": [{"type": 7}, {"type": 13}]}, stop)


def test_should_stop_attach_advisor_scope(cli):
    stop = frozenset(cli.DEFAULT_STOP_CONTEXTS)
    sel = {"context": 0, "option": [{"type": 7}, {"type": 8}, {"type": 13}]}
    # advisor: 方策がATTACH(1番)を選ぶ時だけ停止
    assert cli._should_stop(sel, stop, suggest=[1], scope="attach-advisor")
    assert not cli._should_stop(sel, stop, suggest=[2], scope="attach-advisor")
    assert not cli._should_stop(sel, stop, suggest=[0], scope="attach-advisor")
    # 特性があればsuggestに関係なく停止
    sel2 = {"context": 0, "option": [{"type": 10}, {"type": 13}]}
    assert cli._should_stop(sel2, stop, suggest=[1], scope="attach-advisor")
    # wideは従来どおりATTACH存在で停止
    assert cli._should_stop(sel, stop, suggest=[2], scope="wide")
