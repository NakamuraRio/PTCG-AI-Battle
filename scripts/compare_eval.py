#!/usr/bin/env python
"""2つの評価JSONを2標本比率検定で比較する（採否判定の唯一の窓口）。

なぜ専用スクリプトにするか: 過去に「400戦でメガルカリオ +1pt（勝ち）と読めたが
8,000戦では −7.7pt で符号が反転した」事故がある（rulebase_v3・2026-07-28）。
勝率の数字を目視で比べると、必ずノイズを実力と読み違える。判定は常に
「差の95%帯が0を跨ぐか」で行う。

cgエンジンは乱数種を外部指定できない（BattleStart に seed 引数なし・
std::random_device 内包）ため、ペア比較（同一シードでの対応のある検定）は
原理的に不可能。したがって独立2標本の比率検定が唯一の正しい枠組みになる。

使い方:
  python scripts/compare_eval.py results/base.json results/cand.json
  python scripts/compare_eval.py base.json cand.json --per-opponent
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


# 実メタ遭遇シェア（configs/opponent_pool.yaml のコメント由来）。
# 9体プールの均等重みは「ルールベース4体で44%の重み」だが実メタでは3.4%しかない。
# 採否判定は D11 の均等重みのまま（過去値との連続性）だが、**本番で何ptに相当するか**を
# 併記しないと「ionos が10pt伸びた」を実力向上と誤読する。
META_SHARE: dict[str, float] = {
    "bc_marnies_grimmsnarl": 20.6,
    "bc_rockets_mewtwo": 11.3,
    "bc_mega_kangaskhan": 9.0,
    "bc_dudunsparce": 4.9,
    "bc_archaludon": 4.5,
    "dragapult": 1.9,
    "mega_lucario": 1.4,
    "ionos": 0.1,
    "mega_abomasnow": 0.0,   # top300 に0件
}


def _meta_weighted(po: dict, names: list[str]) -> float | None:
    """相手別勝率を実メタシェアで加重平均する（シェア既知の相手のみ）。"""
    num = den = 0.0
    for n in names:
        w = META_SHARE.get(n)
        if w is None or n not in po:
            continue
        g = po[n]["games"]
        if g:
            num += w * (po[n]["wins"] / g)
            den += w
    return (num / den) if den > 0 else None


def _extract(path: str) -> tuple[dict, dict]:
    """eval_rulebase_pool.py / eval_rulebase.py どちらの形式も読む。"""
    d = json.loads(Path(path).read_text())
    if "per_opponent" in d:  # eval_rulebase_pool.py 形式
        po = {k: {"games": v["games"], "wins": v["wins"]}
              for k, v in d["per_opponent"].items()}
        meta = d.get("meta", {})
    else:  # eval_rulebase.py 形式（相手名がトップレベル）
        po = {k: {"games": v["games"], "wins": v["wins"]}
              for k, v in d.items()
              if isinstance(v, dict) and "games" in v and "wins" in v}
        meta = d.get("_meta", {})
    return po, meta


def two_prop(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float, float]:
    """(差, 差のSE, z, 両側p) を返す。差 = p2 - p1。"""
    if n1 == 0 or n2 == 0:
        return (0.0, 0.0, 0.0, 1.0)
    p1, p2 = k1 / n1, k2 / n2
    diff = p2 - p1
    # 検定は帰無仮説下のプール分散、区間は非プール分散（教科書どおり使い分ける）
    p_pool = (k1 + k2) / (n1 + n2)
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    se_unpooled = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = diff / se_pool if se_pool > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))  # 両側
    return (diff, se_unpooled, z, p)


def main() -> None:
    ap = argparse.ArgumentParser(description="評価JSONの2標本比率検定")
    ap.add_argument("base", help="基準（before）のJSON")
    ap.add_argument("cand", help="候補（after）のJSON")
    ap.add_argument("--per-opponent", action="store_true",
                    help="相手別の差も出す（多重比較になるので参考値扱い）")
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    b_po, b_meta = _extract(args.base)
    c_po, c_meta = _extract(args.cand)

    common = [n for n in b_po if n in c_po]
    missing = sorted(set(b_po) ^ set(c_po))
    if missing:
        print(f"[警告] 片方にしかない相手を除外: {missing}")
    if not common:
        raise SystemExit("共通の対戦相手がありません（プールが違う可能性）")

    b_n = sum(b_po[n]["games"] for n in common)
    b_k = sum(b_po[n]["wins"] for n in common)
    c_n = sum(c_po[n]["games"] for n in common)
    c_k = sum(c_po[n]["wins"] for n in common)

    print("=" * 72)
    print(f"  基準: {Path(args.base).name}"
          f"  [{b_meta.get('rulebase_dir', '?')} / tag={b_meta.get('tag')}]")
    print(f"  候補: {Path(args.cand).name}"
          f"  [{c_meta.get('rulebase_dir', '?')} / tag={c_meta.get('tag')}]")
    if c_meta.get("ablation_env"):
        print(f"  候補の環境変数: {c_meta['ablation_env']}")
    print(f"  共通相手 {len(common)}体")
    print("=" * 72)

    diff, se, z, p = two_prop(b_k, b_n, c_k, c_n)
    lo, hi = diff - 1.96 * se, diff + 1.96 * se
    print(f"\n  基準  {b_k / b_n:7.2%}  ({b_k}/{b_n})")
    print(f"  候補  {c_k / c_n:7.2%}  ({c_k}/{c_n})")
    print(f"  差    {diff * 100:+7.2f}pt   95%帯 [{lo * 100:+.2f}, {hi * 100:+.2f}]pt"
          f"   z={z:+.2f}  p={p:.4f}")

    mb, mc = _meta_weighted(b_po, common), _meta_weighted(c_po, common)
    if mb is not None and mc is not None:
        print(f"\n  [参考] 実メタシェア加重: {mb:6.2%} -> {mc:6.2%}  "
              f"({(mc - mb) * 100:+.2f}pt)")
        print("         ※採否は上の均等重みで判定する（D11・過去値との連続性）。"
              "本番相関の目安として併記")

    if p < args.alpha and diff > 0:
        verdict = "採用 — 有意に改善"
    elif p < args.alpha and diff < 0:
        verdict = "棄却 — 有意に悪化"
    else:
        # 検出力の目安: この規模で検出できる最小差
        mde = 1.96 * se * 100
        verdict = (f"判定不能 — 差は雑音の範囲。この規模で検出可能な最小差は "
                   f"±{mde:.2f}pt。採用するなら試合数を増やすこと")
    print(f"\n  判定: {verdict}")

    if args.per_opponent:
        print("\n  --- 相手別（多重比較のため参考値。単独で採否を決めないこと） ---")
        rows = []
        for n in common:
            d, s, zz, pp = two_prop(b_po[n]["wins"], b_po[n]["games"],
                                    c_po[n]["wins"], c_po[n]["games"])
            rows.append((d, n, b_po[n], c_po[n], s, pp))
        for d, n, bb, cc, s, pp in sorted(rows, reverse=True):
            mark = "*" if pp < args.alpha else " "
            print(f"  {mark} {n:<24} {bb['wins'] / bb['games']:6.2%} -> "
                  f"{cc['wins'] / cc['games']:6.2%}  "
                  f"{d * 100:+6.2f}pt (±{1.96 * s * 100:.2f})  p={pp:.3f}")


if __name__ == "__main__":
    main()
