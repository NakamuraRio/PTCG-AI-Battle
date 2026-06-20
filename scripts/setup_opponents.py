#!/usr/bin/env python
"""公式サンプルエージェントのノートブックから main.py と deck.csv を抽出する一時セットアップスクリプト。

使用方法:
  # opponents/ ディレクトリに既にノートブックが pull 済みの前提
  python scripts/setup_opponents.py

  # pull からやり直す場合:
  cd opponents
  kaggle kernels pull kiyotah/a-sample-rule-based-agent-mega-lucario-ex-deck  -p mega_lucario
  kaggle kernels pull kiyotah/a-sample-rule-based-agent-iono-s-deck           -p ionos
  kaggle kernels pull kiyotah/a-sample-rule-based-agent-dragapult-ex-deck     -p dragapult
  kaggle kernels pull kiyotah/a-sample-rule-based-agent-mega-abomasnow-ex-deck -p mega_abomasnow
  cd ..
  python scripts/setup_opponents.py
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OPPONENTS_DIR = REPO_ROOT / "opponents"

NOTEBOOKS = {
    "mega_lucario":   "mega_lucario/a-sample-rule-based-agent-mega-lucario-ex-deck.ipynb",
    "ionos":          "ionos/a-sample-rule-based-agent-iono-s-deck.ipynb",
    "dragapult":      "dragapult/a-sample-rule-based-agent-dragapult-ex-deck.ipynb",
    "mega_abomasnow": "mega_abomasnow/a-sample-rule-based-agent-mega-abomasnow-ex-deck.ipynb",
}

# %%writefile main.py セルの中にある Kaggle 環境依存のデッキ読み込みブロックを
# ローカルパスに置き換える（agents/ ディレクトリからの相対パスで読む）
_DECK_LOAD_ORIGINAL = """\
# Load deck.csv in the dataset
file_path = "deck.csv"
if not os.path.exists(file_path):
    file_path = "/kaggle_simulations/agent/" + file_path
with open(file_path, "r") as file:
    csv = file.read().split("\\n")
my_deck = []
for i in range(60):
    my_deck.append(int(csv[i]))"""

_DECK_LOAD_REPLACEMENT = """\
# Load deck.csv (ローカル opponents/<name>/deck.csv から読み込む)
import pathlib as _pl
_deck_csv = _pl.Path(__file__).parent / "deck.csv"
my_deck = [int(x) for x in _deck_csv.read_text().split() if x.strip()][:60]"""


def _extract_main_cell(nb: dict) -> str:
    """%%writefile main.py セルの内容を返す（マジックコマンド行を除く）。"""
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if "%%writefile main.py" not in src:
            continue
        lines = src.split("\n")
        # 最初の %%writefile 行を除去
        return "\n".join(lines[1:])
    raise ValueError("%%writefile main.py セルが見つかりません")


def _extract_deck(src: str) -> list[int]:
    """カード定数 'Name = id  # ×count' からデッキ60枚のID列を生成する。"""
    # ×（全角）または x（半角）どちらにも対応
    matches = re.findall(r"^\w+\s*=\s*(\d+)\s*#\s*[×x](\d+)", src, re.MULTILINE)
    if not matches:
        raise ValueError("カード定数が見つかりません")
    deck: list[int] = []
    for card_id, count in matches:
        deck.extend([int(card_id)] * int(count))
    if len(deck) != 60:
        raise ValueError(f"デッキ枚数が60枚ではありません: {len(deck)} 枚")
    return deck


def _fix_deck_loading(src: str) -> str:
    """Kaggle 環境依存のデッキ読み込みをローカルパス読み込みに置き換える。"""
    if _DECK_LOAD_ORIGINAL in src:
        return src.replace(_DECK_LOAD_ORIGINAL, _DECK_LOAD_REPLACEMENT)
    # 既に置き換え済みか、形式が違う場合はそのまま返す
    print("  ⚠ デッキ読み込みブロックが見つかりません（既に変換済みの可能性）")
    return src


def setup_opponent(name: str, nb_rel_path: str) -> None:
    nb_path = OPPONENTS_DIR / nb_rel_path
    if not nb_path.exists():
        print(f"  ✗ {nb_path} が見つかりません。kaggle kernels pull を実行してください。")
        return

    out_dir = OPPONENTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    main_src = _extract_main_cell(nb)
    deck = _extract_deck(main_src)
    main_src = _fix_deck_loading(main_src)

    (out_dir / "main.py").write_text(main_src, encoding="utf-8")
    (out_dir / "deck.csv").write_text("\n".join(str(x) for x in deck) + "\n", encoding="utf-8")
    print(f"  ✓ {name}: deck={len(deck)}枚, main.py={len(main_src)} chars")


def main() -> None:
    print(f"対戦相手エージェントをセットアップ: {OPPONENTS_DIR}")
    ok = True
    for name, path in NOTEBOOKS.items():
        print(f"[{name}]")
        try:
            setup_opponent(name, path)
        except Exception as e:
            print(f"  ✗ エラー: {e}")
            ok = False
    if not ok:
        sys.exit(1)
    print("\n完了。src/ptcg_rl/eval/rule_based_opponents.py からロード可能です。")


if __name__ == "__main__":
    main()
