#!/usr/bin/env python
"""保存済みリプレイJSON(visualize_data出力) -> ブラウザ再生用HTMLに変換。

例:
  python scripts/view_replay_html.py decks/ver01/replays/step_00050000.json
  python scripts/view_replay_html.py decks/ver01/replays/step_00050000.json -o /tmp/game.html
生成したHTMLをブラウザで開くと、手番送り/スライダー/自動再生で盤面を再生できる。
（学習中は decks/<deck>/replays/ に .json と .html が自動生成される）
"""
from __future__ import annotations
import argparse
from ptcg_rl.eval.replay_html import json_to_html


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("-o", "--out", default=None, help="出力HTMLパス（既定: 同名.html）")
    args = ap.parse_args()
    out = json_to_html(args.json_path, args.out)
    print(f"HTML生成: {out}")
    print("ブラウザで開いてください（VS Codeなら右クリック→『Open with Live Server』等、"
          "またはファイルを直接開く）。")


if __name__ == "__main__":
    main()
