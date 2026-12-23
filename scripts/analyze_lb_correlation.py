#!/usr/bin/env python
"""ローカル評価軸とKaggle公開スコアの相関を測る。

`eval_bundle_pool.py --opponents @union_all` の結果（相手13体ぶんの勝率）と、
`kaggle competitions submissions` のスコアCSVを突き合わせ、

  1. 各評価軸（legacy9 / legacy10 / v2 / v2_hard）の平均勝率 vs LBスコアの相関
  2. **相手1体ずつ**の勝率 vs LBスコアの相関（どの相手が本番を予測するか）

を出す。2 が本命で、「どの相手を軸に入れるべきか」をデータで決めるために使う。

n が小さいので Spearman は取りうる値が離散的（n=4 なら ±1.0/±0.8/…）。
順列検定で厳密p値を出す（全順列を数え上げる）。

使い方:
  .venv/bin/python scripts/analyze_lb_correlation.py \
      --results results/lb_corr --lb data/leaderboard/my_submissions_20260807.csv \
      --out results/lb_corr/correlation.json
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

AXES = ["legacy9", "legacy10", "v2", "v2_hard"]


def pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 2:
        return float("nan")
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return float("nan")
    return sxy / math.sqrt(sxx * syy)


def _ranks(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(_ranks(x), _ranks(y))


def perm_p(x: list[float], y: list[float], max_exact: int = 40320) -> tuple[float, int]:
    """Spearman の両側p値。n! <= max_exact なら全順列の厳密検定。"""
    n = len(x)
    if n < 3:
        return (float("nan"), 0)
    obs = abs(spearman(x, y))
    if math.factorial(n) > max_exact:
        return (float("nan"), 0)
    perms = list(itertools.permutations(y))
    hit = sum(1 for p in perms if abs(spearman(x, list(p))) >= obs - 1e-12)
    return (hit / len(perms), len(perms))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/lb_corr", help="*.json の置き場")
    ap.add_argument("--lb", required=True, help="kaggle submissions -v のCSV")
    ap.add_argument("--pool", default="configs/opponent_pool.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from ptcg_rl.eval.opponent_pool import load_pool_set

    # ---- LBスコア: 同一ファイルの複数提出は平均を使い、ばらつきを併記 ----
    lb_runs: dict[str, list[float]] = {}
    for r in csv.DictReader(open(args.lb)):
        try:
            lb_runs.setdefault(r["fileName"], []).append(float(r["publicScore"]))
        except (ValueError, KeyError):
            continue
    lb = {k: statistics.fmean(v) for k, v in lb_runs.items()}
    spread = {k: (max(v) - min(v)) for k, v in lb_runs.items() if len(v) > 1}

    # ---- ローカル測定 ----
    agents = []
    for p in sorted(Path(args.results).glob("*.json")):
        if p.name.startswith("correlation"):
            continue
        d = json.loads(p.read_text())
        if "per_opponent" not in d:
            continue
        fname = Path(d["meta"]["bundle"]).name
        if fname not in lb:
            print(f"  ! LBスコア無しのため除外: {fname}")
            continue
        agents.append({"tag": d["meta"].get("tag") or p.stem, "file": fname,
                       "lb": lb[fname], "lb_runs": lb_runs[fname],
                       "wr": {k: v["winrate"] for k, v in d["per_opponent"].items()},
                       "games_per_opp": d["meta"]["games_per_opponent"]})
    if len(agents) < 3:
        print(f"エージェントが{len(agents)}体しかない。相関は出せない。", file=sys.stderr)
        return 2

    agents.sort(key=lambda a: -a["lb"])
    y = [a["lb"] for a in agents]
    n = len(agents)

    print(f"=== 対象 {n}体 (LBスコア降順) ===")
    for a in agents:
        runs = "/".join(f"{v:.1f}" for v in a["lb_runs"])
        print(f"  {a['tag']:32s} LB {a['lb']:7.1f}  ({runs})")
    if spread:
        print("\n  同一ファイル再提出のスコア差 = LBのノイズ実測:")
        for k, v in spread.items():
            print(f"    {k}: {v:.1f}pt")

    # ---- 軸ごと ----
    print(f"\n=== 評価軸 vs LBスコア (n={n}) ===")
    axis_rows = []
    for ax in AXES:
        names = load_pool_set(args.pool, ax)
        if not all(nm in a["wr"] for a in agents for nm in names):
            print(f"  {ax:10s} 測定に欠けている相手があるためスキップ")
            continue
        x = [statistics.fmean(a["wr"][nm] for nm in names) for a in agents]
        r, rho = pearson(x, y), spearman(x, y)
        p, nperm = perm_p(x, y)
        pstr = f"p={p:.4f}({nperm}順列)" if nperm else "p=—"
        print(f"  {ax:10s} ({len(names):2d}体)  Pearson r={r:+.3f}  Spearman ρ={rho:+.3f}  {pstr}")
        axis_rows.append({"axis": ax, "n_opponents": len(names), "pearson": r,
                          "spearman": rho, "perm_p": p,
                          "winrates": dict(zip([a["tag"] for a in agents], x))})

    # ---- 相手1体ずつ ----
    print(f"\n=== 相手ごとの予測力 (ρ降順, n={n}) ===")
    opp_names = sorted(set().union(*[set(a["wr"]) for a in agents]))
    opp_rows = []
    for nm in opp_names:
        if not all(nm in a["wr"] for a in agents):
            continue
        x = [a["wr"][nm] for a in agents]
        r, rho = pearson(x, y), spearman(x, y)
        p, _ = perm_p(x, y)
        opp_rows.append({"opponent": nm, "pearson": r, "spearman": rho, "perm_p": p,
                         "winrate_range": [min(x), max(x)]})
    opp_rows.sort(key=lambda d: -(d["spearman"] if d["spearman"] == d["spearman"] else -9))
    for d in opp_rows:
        lo, hi = d["winrate_range"]
        print(f"  {d['opponent']:30s} ρ={d['spearman']:+.3f}  r={d['pearson']:+.3f}  "
              f"p={d['perm_p']:.4f}  勝率幅 {lo*100:.1f}〜{hi*100:.1f}%")

    out = {"n_agents": n, "agents": agents, "lb_spread": spread,
           "axes": axis_rows, "per_opponent": opp_rows}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
        print(f"\n保存: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
