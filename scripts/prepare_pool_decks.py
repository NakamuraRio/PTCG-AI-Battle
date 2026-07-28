#!/usr/bin/env python
"""相手プール用 5デッキの教師提出リスト・deck.csv を生成する（Step2+Step4）。

前提: scripts/deck_archetype_census.py で archetype_census.json を作成済み。

各デッキの定義は SPECS に固定してある。選定根拠は
docs/相手プール多デッキBC要件.md を参照。

  .venv/bin/python scripts/prepare_pool_decks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deck_archetype_census import emit_teachers, load_card_meta  # noqa: E402

BASE = Path("data/episodes/pokemon-tcg-ai-battle")
CENSUS = BASE / "archetype_census.json"

# mu_min は「構築純度を保ったまま目標20万決定に届く最高の μ」（デッキ毎に可変）。
# signature は変換時の二重チェック用カード名（submission フィルタの保険）。
SPECS = [
    {
        "deck": "MarniesGrimmsnarl",
        "slug": "marnies_grimmsnarl",
        "primary": "マリィのオーロンゲ",
        "pair": "マシマシラ+マリィのオーロンゲ",
        "mu_min": 1184.0,           # top100
        "signature": "マリィのベロバー",
        "note": "悪・2進化ex+マシマシラ。99決定/試合の長期盤面操作型",
    },
    {
        "deck": "RocketsMewtwo",
        "slug": "rockets_mewtwo",
        "primary": "ロケット団のミュウツー",
        "pair": "ロケット団のミュウツー+ロケット団のワナイダー",
        "mu_min": 1150.0,           # top200
        "signature": "ロケット団のタマンチュラ",
        "note": "ロケット団サポート14枚の妨害連打型",
    },
    {
        "deck": "MegaKangaskhan",
        "slug": "mega_kangaskhan",
        "primary": "メガガルーラ",
        "pair": "イワパレス+メガガルーラ",
        "mu_min": 1131.0,           # top300
        "max_games": 4500,          # 20万決定に届いたら打ち切り（DL 20GB相当）
        "signature": "イシズマイ",
        "note": "たねメガex300HP+イワパレス。49決定/試合の高速アグロ",
    },
    {
        "deck": "Dudunsparce",
        "slug": "dudunsparce",
        "primary": "ノココッチ",
        "pair": "ノココッチ+ホップのカビゴン",
        "mu_min": 1131.0,           # top300
        "signature": "ホップのカビゴン",
        "note": "非ex1進化ビート。サイド交換レートが他と別次元",
    },
    {
        "deck": "Archaludon",
        "slug": "archaludon",
        "primary": "ブリジュラス",
        "pair": "エースバーン+ブリジュラス",
        "mu_min": 1104.0,           # top500
        "signature": "ジュラルドン",
        "note": "鋼1進化ex300HP+フルメタルラボの耐久壁型",
    },
]


def main() -> None:
    cards = load_card_meta(Path("data/raw/JP_Card_Data.csv"))
    rep = json.loads(CENSUS.read_text())
    dec = {a["archetype"]: a["avg_decisions_per_game"] for a in rep["archetypes"]}
    out = []
    for spec in SPECS:
        info = emit_teachers(CENSUS, BASE, spec, cards)
        d = dec.get(spec["primary"], 75.0)
        info["est_decisions"] = int(info["games"] * d)
        info["signature"] = spec["signature"]
        info["note"] = spec["note"]
        out.append(info)

    (BASE / "pool_deck_specs.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1)
    )
    print(
        f"{'deck':<20}{'slug':<20}{'μ下限':>7}{'提出':>5}{'チーム':>6}"
        f"{'試合':>7}{'決定数':>9}{'DLgb':>6}  deck_fp"
    )
    for i in out:
        print(
            f"{i['deck']:<20}{i['slug']:<20}{i['mu_min']:>7.0f}"
            f"{i['n_submissions']:>5}{i['n_teams']:>6}{i['games']:>7}"
            f"{i['est_decisions']:>9,}{i['games'] * 4.5 / 1024:>6.1f}  "
            f"{i['deck_fingerprint']}({i['deck_games']}試合)"
        )
    tot_g = sum(i["games"] for i in out)
    print(
        f"\n合計 {tot_g}試合 / {sum(i['est_decisions'] for i in out):,}決定 / "
        f"{tot_g * 4.5 / 1024:.0f}GB"
    )
    for i in out:
        print(f"\n[{i['deck']}] μ{i['mu_min_actual']:.0f}〜{i['mu_max']:.0f} "
              f"fp={i['deck_fingerprint']}\n  {', '.join(i['pokemon'])}")


if __name__ == "__main__":
    main()
