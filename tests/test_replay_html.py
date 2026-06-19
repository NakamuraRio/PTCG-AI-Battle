"""HTMLリプレイ生成の単体テスト（SDK不要）。"""
import json
from ptcg_rl.eval.replay_html import render_html, json_to_html


def _fake_steps():
    return [{
        "select": {"type": "Main", "context": "Main", "minCount": 1,
                   "maxCount": 1, "option": [{"type": "End"}]},
        "logs": [{"type": "Play", "playerIndex": 0, "cardId": 1121}],
        "current": {
            "turn": 3, "yourIndex": 0, "result": -1, "stadium": [],
            "players": [
                {"active": [{"id": 354, "name": "Ethan's Typhlosion", "hp": 100,
                             "maxHp": 170, "energies": ["Fire", "Fire"], "tools": []}],
                 "bench": [], "handCount": 5, "deckCount": 40,
                 "prize": [None] * 4, "discard": []},
                {"active": [{"id": 345, "name": "Crustle", "hp": 150, "maxHp": 150,
                             "energies": [], "tools": []}],
                 "bench": [], "handCount": 6, "deckCount": 42,
                 "prize": [None] * 5, "discard": []},
            ],
        },
    }]


def test_render_html_self_contained():
    html = render_html(_fake_steps(), title="t")
    assert html.startswith("<!DOCTYPE html>") and "</html>" in html
    assert html.count("const STEPS =") == 1
    assert "Ethan's Typhlosion" in html and "Crustle" in html
    # 埋め込みJSONが妥当
    import re
    m = re.search(r"const STEPS = (\[.*?\]);\nlet i", html, re.S)
    assert m and len(json.loads(m.group(1))) == 1


def test_json_to_html_writes_file(tmp_path):
    jp = tmp_path / "step_1.json"
    jp.write_text(json.dumps(_fake_steps(), ensure_ascii=False), encoding="utf-8")
    out = json_to_html(jp)
    assert out.endswith(".html")
    assert "Ethan's Typhlosion" in open(out, encoding="utf-8").read()
