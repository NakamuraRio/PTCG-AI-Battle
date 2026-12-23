#!/usr/bin/env python
"""M3 専用ランチャ: `deckout_oracle` のデッキ参照を**自デッキ**に差し替えて任意のスクリプトを走らせる。

★ 何を直すか（ユーザー裁定 Q-G = 案④「私のライン内だけ monkeypatch して再学習」）

`src/ptcg_rl/board_reading/deckout_oracle.py:192` は

    _DECK_CSV = "decks/HydrapplePathA/deck.csv"

とデッキ名をハードコードしており、schema v3_5 の `global_feats` 末尾4列（山札切れオラクル f7）が
**どのデッキで学習していても PathA の60枚**から計算される。さらに提出物の中には
このパスが存在しないため `features.py` の `try/except` が全ゼロで握りつぶす。
実測: 同一観測列で `global_feats` 不一致 100% / 最終手の不一致 12.7%。

**共有ファイルは触らない**（M1・M2・PathA が同じモジュールを使っており、
朝まで走った他ラインの数値を勝手に動かすことになる）。代わりに
**このランチャ経由で起動したプロセスの中だけ**モジュール変数を差し替える。

★ 黙って失敗させない
本欠陥の本質は「例外を握りつぶして全ゼロで続行した」ことなので、
このランチャは**差し替えが効いたことを実際に `deck_ids()` を呼んで照合**し、
一致しなければ **即座に異常終了する**（`--require-patch` 既定 on）。

使い方:
  .venv/bin/python scripts/m3_run_patched.py scripts/m3_convert_meta.py -- --index ... --out-dir ...
  .venv/bin/python scripts/m3_run_patched.py scripts/paired_eval.py -- --arm-a sd:... --opponents @legacy9
"""
from __future__ import annotations

import runpy
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DECK_REL = "decks/HydrappleMeta/deck.csv"


def apply_patch(deck_rel: str = DECK_REL, require: bool = True) -> dict:
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    from ptcg_rl.board_reading import deckout_oracle as DO

    before = DO._DECK_CSV
    DO._DECK_CSV = deck_rel
    DO.deck_ids.cache_clear()          # lru_cache(maxsize=1) を必ず捨てる
    got = Counter(DO.deck_ids())
    want = Counter(int(x) for x in (REPO / deck_rel).read_text().split() if x.strip())
    ok = got == want and sum(want.values()) == 60
    info = {"before": before, "after": deck_rel, "cards": sum(got.values()), "ok": ok}
    if not ok and require:
        raise SystemExit(
            f"[m3_run_patched] deckout_oracle の差し替えが効いていない: {info}\n"
            "この状態で学習/評価すると f7 が別デッキの値になる。黙って続行しない。")
    print(f"[m3_run_patched] deckout_oracle._DECK_CSV: {before} -> {deck_rel} "
          f"（{sum(got.values())}枚・照合 {'OK' if ok else 'NG'}）", flush=True)
    return info


def main() -> None:
    argv = sys.argv[1:]
    if not argv:
        raise SystemExit(__doc__)
    target = argv[0]
    rest = argv[1:]
    if rest and rest[0] == "--":
        rest = rest[1:]
    apply_patch()
    sys.argv = [target] + rest
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    runpy.run_path(str(REPO / target), run_name="__main__")


if __name__ == "__main__":
    main()
