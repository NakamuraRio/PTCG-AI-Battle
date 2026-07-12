#!/usr/bin/env python
"""§8.8.13 Gate-D 判定: 生成済みロールアウト・ラベルから探索ヘッドルームを実測する。

headroom = E_fork[ w(選ばれた最良プラン) − w(BC greedyプラン) ]
- 「最良」の選択は各プランのロールアウト結果の前半だけで行い、評価は後半で行う
  （選択と評価を同じサンプルで行うと max のノイズが正に偏る winner's curse を回避）。
- terminalプラン（ロールイン中に終局）は w がその結果そのもの（選択・評価とも同値）。

Gate-D: headroom >= +3pt。FAILなら「終盤にBCより良い代替プランが存在しない」＝
探索路線を終了する決定的証拠（モデル学習には進まない）。§8.8.13(2)。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import numpy as np


def _w_split(sample: dict) -> tuple[float, float]:
    """(選択用w, 評価用w)。outcomesを前半/後半に分ける。terminalは同値。"""
    if sample.get("terminal"):
        return float(sample["w"]), float(sample["w"])
    outs = sample.get("outcomes") or []
    if len(outs) < 2:
        return float(sample["w"]), float(sample["w"])
    half = len(outs) // 2
    to_w = lambda xs: sum(0.5 * (v + 1.0) for v in xs) / len(xs)
    return to_w(outs[:half]), to_w(outs[half:])


def load_forks(dir_path: Path) -> dict[str, list[dict]]:
    import torch

    forks: dict[str, list[dict]] = defaultdict(list)
    shards = sorted(dir_path.glob("shard_*.pt"))
    if not shards:
        raise SystemExit(f"{dir_path} に shard がありません")
    for shard in shards:
        payload = torch.load(shard, map_location="cpu", weights_only=False)
        for s in payload["samples"]:
            # 分析にはラベルとメタだけ使う（葉obsは重いので落とす）
            forks[s["fork_id"]].append({
                "plan_id": s["plan_id"], "plan_kind": s["plan_kind"],
                "opponent": s["opponent"], "turn": s["turn"],
                "terminal": s.get("terminal", False),
                "w": s["w"], "outcomes": s.get("outcomes") or [],
                "n_rollouts": s.get("n_rollouts", 0),
                "n_truncated": s.get("n_truncated", 0),
            })
    return forks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/rollout_labels/Alakazam/v1")
    ap.add_argument("--gate-pt", type=float, default=3.0, help="Gate-D 閾値(pt)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    forks = load_forks(Path(args.dir))
    headrooms: list[float] = []
    spreads: list[float] = []
    by_opp: dict[str, list[float]] = defaultdict(list)
    by_turn: dict[int, list[float]] = defaultdict(list)
    n_plans: list[int] = []
    base_w: list[float] = []
    best_kind: dict[str, int] = defaultdict(int)

    for fork_id, plans in forks.items():
        base = next((p for p in plans if p["plan_kind"] == "greedy"), None)
        if base is None or len(plans) < 2:
            continue
        split = {p["plan_id"]: _w_split(p) for p in plans}
        sel = max(plans, key=lambda p: split[p["plan_id"]][0])
        h = split[sel["plan_id"]][1] - split[base["plan_id"]][1]
        headrooms.append(h)
        ws = [p["w"] for p in plans]
        spreads.append(max(ws) - min(ws))
        by_opp[plans[0]["opponent"]].append(h)
        by_turn[int(plans[0]["turn"])].append(h)
        n_plans.append(len(plans))
        base_w.append(base["w"])
        best_kind[sel["plan_kind"]] += 1

    if not headrooms:
        raise SystemExit("greedyプランを含むforkがありません")

    hr = np.asarray(headrooms)
    rng = np.random.default_rng(0)
    boots = np.array([
        rng.choice(hr, size=len(hr), replace=True).mean()
        for _ in range(args.bootstrap)
    ])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    mean_pt = hr.mean() * 100

    print(f"=== Gate-D 判定 ({args.dir}) ===")
    print(f"forks={len(hr)}  plans/fork平均={np.mean(n_plans):.1f}  "
          f"BC基準w平均={np.mean(base_w):.3f}")
    print(f"headroom = {mean_pt:+.2f}pt  95%CI[{lo * 100:+.2f}, {hi * 100:+.2f}]  "
          f"（選択/評価split済み・winner's curse補正）")
    print(f"兄弟spread(max−min) 平均={np.mean(spreads) * 100:.1f}pt  "
          f"中央値={np.median(spreads) * 100:.1f}pt")
    print(f"選ばれた最良プランの種別: {dict(best_kind)}")
    print("\n-- 相手別 headroom --")
    for opp, hs in sorted(by_opp.items()):
        print(f"  {opp:16s} {np.mean(hs) * 100:+.2f}pt (n={len(hs)})")
    print("-- ターン帯別 headroom --")
    for t in sorted(by_turn):
        hs = by_turn[t]
        print(f"  turn{t:2d}  {np.mean(hs) * 100:+.2f}pt (n={len(hs)})")

    verdict = "PASS" if lo * 100 >= 0.0 and mean_pt >= args.gate_pt else \
              ("FAIL" if hi * 100 < args.gate_pt else "INCONCLUSIVE")
    print(f"\nGate-D（headroom >= +{args.gate_pt}pt）: **{verdict}**")
    if verdict == "INCONCLUSIVE":
        print("  → CI が閾値をまたいでいる。データ追加生成で再判定")

    if args.out:
        Path(args.out).write_text(json.dumps({
            "forks": len(hr),
            "headroom_pt": float(mean_pt),
            "ci95_pt": [float(lo * 100), float(hi * 100)],
            "spread_mean_pt": float(np.mean(spreads) * 100),
            "spread_median_pt": float(np.median(spreads) * 100),
            "base_w_mean": float(np.mean(base_w)),
            "by_opponent_pt": {k: float(np.mean(v) * 100) for k, v in by_opp.items()},
            "by_turn_pt": {str(k): float(np.mean(v) * 100) for k, v in by_turn.items()},
            "best_plan_kind": dict(best_kind),
            "verdict": verdict,
        }, ensure_ascii=False, indent=2))
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
