#!/usr/bin/env python
"""測定済みの w を使って、単純なルールと学習の必要性を比較する。

# 何を答えるのか
「配分に伸びしろがある」ことと「**学習が必要**」は別の主張である。
もし単純なヒューリスティック（KOを最大化する、HPの低い順に潰す等）が
最良に近い w を取れるなら、CRR-MC を組むまでもなくルールを1本足せば済む。

パイロットは各フォークで全配分の w を測ってあるので、
**追加のロールアウトなしで**任意のルールの成績を評価できる。
ルールが選ぶ配分を決めて、その w を表から引くだけ。

比較対象:
  best        : そのフォークの最良（上限。winner's curse 込みなので参考値）
  best_split  : 前半で選び後半で評価（バイアス除去済みの上限）
  rulebase    : 現行 rulebase_v4 が実際に選んだ配分
  H_ko        : KO数を最大化。余りはHPが最大の対象へ
  H_low       : HPが最も低い対象に6個
  H_high      : HPが最も高い対象に6個
  H_ko_spread : KO数を最大化。余りはHPが最小の未KO対象へ
  mean        : フォーク内平均（何も考えない基準）

使い方:
  python scripts/dive_pilot_heuristics.py results/dive_pilot_hp/*.json
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

COUNTER = 10
N = 6


def _ko_greedy(hp: list[int], spread: bool) -> tuple[int, ...]:
    """KO数を最大化する配分。余りの置き先だけ2通り。"""
    n = len(hp)
    need = [(h + COUNTER - 1) // COUNTER if h else 10**9 for h in hp]
    order = sorted(range(n), key=lambda i: need[i])
    alloc = [0] * n
    left = N
    kod = set()
    for i in order:
        if need[i] <= left:
            alloc[i] = need[i]
            left -= need[i]
            kod.add(i)
    if left > 0:
        rest = [i for i in range(n) if i not in kod]
        if not rest:
            rest = list(range(n))
        # 余りを「HP最大」へ置くか「未KOのうちHP最小」へ置くか
        j = (min(rest, key=lambda i: hp[i] or 10**9) if spread
             else max(rest, key=lambda i: hp[i] or -1))
        alloc[j] += left
    return tuple(alloc)


def _all_on(hp: list[int], lowest: bool) -> tuple[int, ...]:
    n = len(hp)
    j = (min(range(n), key=lambda i: hp[i] if hp[i] else 10**9) if lowest
         else max(range(n), key=lambda i: hp[i] if hp[i] else -1))
    a = [0] * n
    a[j] = N
    return tuple(a)


def _rb_alloc(f: dict) -> tuple[int, ...] | None:
    seq = f.get("rb_seq")
    al = f.get("allocs") or []
    if not seq or not al:
        return None
    n = len(al[0]["alloc"])
    a = [0] * n
    for i in seq:
        if 0 <= int(i) < n:
            a[int(i)] += 1
    return tuple(a)


def main() -> None:
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit("使い方: dive_pilot_heuristics.py <dive_pilot出力.json> ...")
    forks = []
    for p in paths:
        forks.extend(json.loads(Path(p).read_text(encoding="utf-8"))["forks"])
    forks = [f for f in forks if f.get("target_hp")]
    if not forks:
        raise SystemExit("target_hp を持つフォークがありません（HP記録前の出力）")

    # 判断の余地がある局面だけを見る。飽和フォークは何を選んでも同じ
    forks = [f for f in forks
             if 0.05 <= f["w_mean"] <= 0.95 and f.get("w_range", 0) > 0]
    if not forks:
        raise SystemExit("接戦フォークがありません")

    rows: dict[str, list[float]] = {k: [] for k in
                                    ("best", "best_split", "rulebase", "H_ko",
                                     "H_ko_spread", "H_low", "H_high", "mean")}
    n_used = 0
    for f in forks:
        al = f["allocs"]
        tbl = {tuple(a["alloc"]): a for a in al}
        hp = [h for h in f["target_hp"]]
        if any(h is None for h in hp) or len(hp) != len(al[0]["alloc"]):
            continue
        n_used += 1
        ws = [a["w"] for a in al]
        rows["best"].append(max(ws))
        rows["mean"].append(statistics.fmean(ws))
        best1 = max(al, key=lambda a: a.get("w1", a["w"]))
        rows["best_split"].append(best1.get("w2", best1["w"]))
        for key, alloc in (("H_ko", _ko_greedy(hp, False)),
                           ("H_ko_spread", _ko_greedy(hp, True)),
                           ("H_low", _all_on(hp, True)),
                           ("H_high", _all_on(hp, False))):
            e = tbl.get(alloc)
            rows[key].append(e["w"] if e else statistics.fmean(ws))
        rb = _rb_alloc(f)
        e = tbl.get(rb) if rb else None
        rows["rulebase"].append(e["w"] if e else statistics.fmean(ws))

    print("=" * 70)
    print(f"単純ルール vs 学習の必要性 — 接戦フォーク {n_used} 件")
    print("=" * 70)
    base = statistics.fmean(rows["mean"])
    print(f"\n{'方策':14s}{'w平均':>9s}{'平均比':>10s}{'ルールベース比':>14s}")
    rbm = statistics.fmean(rows["rulebase"])
    for k in ("best", "best_split", "H_ko", "H_ko_spread", "H_low", "H_high",
              "rulebase", "mean"):
        v = rows[k]
        if not v:
            continue
        m = statistics.fmean(v)
        se = statistics.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0
        print(f"{k:14s}{m*100:8.2f}%{(m-base)*100:+9.2f}pt"
              f"{(m-rbm)*100:+13.2f}pt   ±{1.96*se*100:.2f}")

    # 対応のある比較（同じフォークどうしの差）
    print(f"\n同じフォークどうしで差を取った場合（対応あり）:")
    for k in ("best_split", "H_ko", "H_ko_spread", "H_low", "H_high"):
        d = [a - b for a, b in zip(rows[k], rows["rulebase"])]
        if len(d) < 2:
            continue
        m = statistics.fmean(d)
        c = 1.96 * statistics.stdev(d) / math.sqrt(len(d))
        star = "有意" if abs(m) > c else "    "
        print(f"  {k:14s} ルールベース比 {m*100:+6.2f}pt ± {c*100:5.2f}  {star}")

    print("\n判定の読み方:")
    print("  H_ko 等の単純ルールが best_split に迫るなら → ルールを1本足せば済む")
    print("  best_split だけが突出するなら → 盤面依存の関数であり学習の価値がある")


if __name__ == "__main__":
    main()
