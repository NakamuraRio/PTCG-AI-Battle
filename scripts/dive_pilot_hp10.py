#!/usr/bin/env python
"""「HP10で止める」配分と「KOしきる」配分を、実測の勝率で直接比較する。

# 背景
ユーザーの説明では、HP10を残すのは意図的な判断である:
  - ベンチを圧迫できる（相手のベンチ枠を潰す）
  - 一度に2〜3体倒して一気にサイドを取れる
  - アンフェアスタンプを撃たれにくくなる
一方でリスクもある（進化されてHPが増える等）。

以前 PTCG_HP10 の切替で 8,100戦×4条件を測ったが、全条件が ±0.32pt 以内に収まり
差を検出できなかった。あれは「ルール1本のON/OFF」を試合勝率で測る設計で、
HP10残しが有利な局面と不利な局面が打ち消し合っていた可能性がある。

このパイロットは**同じ盤面で全配分の w を測ってある**ので、
「この局面でHP10残しは正解だったか」を局面ごとに判定できる。
打ち消し合いが起きないので、以前の測定より遥かに感度が高い。

# 判定の仕方
各フォークで、6個の配り方を次で分類する:
  KO_ALL   : 置ける相手を全部きぜつさせる配分
  LEAVE10  : 少なくとも1体を「あと1個でKO」の状態（HP10）で止める配分
  OTHER    : それ以外
それぞれの w の平均を、**同一フォーク内で**比較する（対応のある比較）。

使い方:
  python scripts/dive_pilot_hp10.py results/dive_pilot_hp/*.json
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

COUNTER = 10


def classify(alloc: tuple[int, ...], hp: list[int]) -> tuple[int, bool]:
    """(きぜつさせた体数, HP10で止めた対象がいるか) を返す。

    KO数で層別してから HP10 の有無を比べないと、2つの判断が混ざる。
    「6個で全員倒す」配分は総HPが低い局面でしか作れず、そのまま比べると
    比較可能なフォークがほとんど残らない。
    """
    ko = 0
    leave10 = False
    for cnt, h in zip(alloc, hp):
        if h is None:
            continue
        rem = h - cnt * COUNTER
        if rem <= 0:
            ko += 1
        elif rem == COUNTER:
            leave10 = True
    return ko, leave10


def main() -> None:
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit("使い方: dive_pilot_hp10.py <dive_pilot出力.json> ...")
    forks = []
    for p in paths:
        forks.extend(json.loads(Path(p).read_text(encoding="utf-8"))["forks"])
    forks = [f for f in forks if f.get("target_hp")]
    if not forks:
        raise SystemExit("target_hp を持つフォークがありません")

    # 差が出得る局面だけを見る
    live = [f for f in forks
            if 0.05 <= f["w_mean"] <= 0.95 and f.get("w_range", 0) > 0]

    print("=" * 68)
    print(f"HP10残し vs KOしきり — 全{len(forks)}フォーク中 判断の余地がある {len(live)}件")
    print("=" * 68)
    if not live:
        print("\n接戦フォークがまだありません。測定を増やしてください。")
        return

    # KO数を揃えた層内での比較（HP10残しの効果だけを取り出す）
    strata: list[tuple[int, float, int, int]] = []   # (KO数, 差, n10, n_no)
    diffs: list[float] = []
    ko_effect: list[tuple[int, float]] = []          # KO数を1増やす効果

    for f in live:
        hp = f["target_hp"]
        if any(h is None for h in hp):
            continue
        by: dict[tuple[int, bool], list[float]] = {}
        by_ko: dict[int, list[float]] = {}
        for a in f["allocs"]:
            if len(a["alloc"]) != len(hp):
                continue
            ko, l10 = classify(tuple(a["alloc"]), hp)
            by.setdefault((ko, l10), []).append(a["w"])
            by_ko.setdefault(ko, []).append(a["w"])
        for ko in sorted({k for k, _ in by}):
            v10 = by.get((ko, True))
            vno = by.get((ko, False))
            if v10 and vno:
                d = statistics.fmean(v10) - statistics.fmean(vno)
                strata.append((ko, d, len(v10), len(vno)))
                diffs.append(d)
        ks = sorted(by_ko)
        for a, b in zip(ks, ks[1:]):
            if b == a + 1:
                ko_effect.append(
                    (a, statistics.fmean(by_ko[b]) - statistics.fmean(by_ko[a])))

    if ko_effect:
        m = statistics.fmean(d for _, d in ko_effect)
        print(f"\n参考: KOを1体増やす効果 = {m*100:+.2f}pt "
              f"(n={len(ko_effect)}層)  ← これが配分の主効果")
    print(f"\nKO数を揃えた層で HP10残しの有無を比較できた層: {len(strata)}")

    def show(d: list[float], label: str) -> None:
        if len(d) < 2:
            print(f"\n{label}: 比較できるフォークが {len(d)} 件しかありません")
            return
        m = statistics.fmean(d)
        c = 1.96 * statistics.stdev(d) / math.sqrt(len(d))
        v = "有意" if abs(m) > c else "有意でない"
        print(f"\n{label}（同一フォーク内の対応比較, n={len(d)}）")
        print(f"  {m*100:+.2f}pt ± {c*100:.2f}  [{(m-c)*100:+.2f}, {(m+c)*100:+.2f}]  {v}")
        pos = sum(1 for x in d if x > 0)
        print(f"  HP10残しが勝るフォーク: {pos}/{len(d)} ({pos/len(d)*100:.0f}%)")

    show(diffs, "HP10残し − 残さない（同じKO数の中で比較）")
    if strata:
        print("\n  KO数別の内訳:")
        byko: dict[int, list[float]] = {}
        for ko, d, _, _ in strata:
            byko.setdefault(ko, []).append(d)
        for ko in sorted(byko):
            v = byko[ko]
            print(f"    KO {ko}体: n={len(v):3d}  {statistics.fmean(v)*100:+6.2f}pt")

    print("\n読み方:")
    print("  有意に正 → HP10残しは有利。ルールベースの現行挙動は正しい")
    print("  有意に負 → HP10残しは不利")
    print("  0の周りに散らばる → 局面によって正解が変わる判断であり、"
          "一律のルールでは決め打ちできない = 学習の対象になる")


if __name__ == "__main__":
    main()
