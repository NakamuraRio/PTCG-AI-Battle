#!/usr/bin/env python
"""複製NNの不一致を「教師スコアの損（regret）」で重み付けて分解する。

一致率(equiv)は全決定を等価に数えるため、勝率の予測子にならないことが実測で
判明している（PathA複製は一致率94.0%で勝率再現94.1%、V31複製は98.4%で88.0%）。
一致率が測れないのは「どの決定を、どれだけ外したか」で、これは**教師自身の
スコア差**で測れる。教師がスコア60000と59999で迷った2択を外すのと、
47000と-1の2択を外すのは、同じ1件の不一致でも意味がまったく違う。

regret の定義:
  教師の最良選択集合（スコア上位k個）のスコア合計 - 生徒の選択集合のスコア合計
  を、学習時と同じ状態内robust scale（IQR）で正規化した値。単位は「IQR」。
  0 = 教師と同点の選択（＝写せていないのではなく、教師にとって等価）。

出力: 文脈別・regret帯別の内訳と、1試合あたりの累積regret。
使い方:
  .venv/bin/python scripts/analyze_clone_regret.py \
      --ckpt decks/HydrapplePathA/models/bc_soft_distill_pathA.pt \
      --samples "data/expert_soft_v3/HydrapplePathA_holdout/shard_*.pt" \
      --label offline --out results/pathA_clone_regret_offline.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

CTX_NAME = {0: "MAIN/NONE", 1: "SETUP_ACTIVE", 2: "SETUP_BENCH", 3: "SWITCH",
            4: "TO_ACTIVE", 7: "TO_HAND(サーチ)", 8: "DISCARD", 13: "DAMAGE_COUNTER",
            15: "DAMAGE", 21: "ATTACH_FROM", 22: "ATTACH_TO", 30: "DISCARD_ENERGY",
            34: "SKILL_ORDER", 38: "DRAW_COUNT", 41: "IS_FIRST"}

SENTINEL = -1e6   # UNNECESSARY(-10^7) は尺度計算から除く（学習時と同じ規約）


def robust_scale(scores: np.ndarray) -> float:
    """学習時 _teacher_distribution と同じ状態内robust scale（IQR fallback=range）。"""
    usable = scores[scores > SENTINEL]
    if usable.size <= 1:
        return 1.0
    q75, q25 = np.percentile(usable, 75), np.percentile(usable, 25)
    iqr = q75 - q25
    scale = (usable.max() - usable.min()) if abs(iqr) < 1.0 else iqr
    return max(abs(float(scale)), 1.0)


def band(regret: float) -> str:
    if regret <= 1e-9:
        return "0 (教師と同点=無害)"
    if regret < 0.5:
        return "0-0.5 IQR (僅差)"
    if regret < 2.0:
        return "0.5-2 IQR (中)"
    return "2+ IQR (明確な誤り)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--samples", required=True, help="shard glob")
    ap.add_argument("--label", default="offline")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--clip", type=float, default=10.0,
                    help="regretの頭打ち(IQR)。学習の teacher_clip と揃える")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch

    from ptcg_rl.soft_distill_v3.data import load_samples
    from ptcg_rl.soft_distill_v3.model import collate_v3, load_checkpoint
    from ptcg_rl.soft_distill_v3 import features as V3

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    net, _ = load_checkpoint(args.ckpt, device)
    samples = load_samples(args.samples)
    print(f"[regret] n={len(samples)} ckpt={args.ckpt}")

    preds: list[list[int]] = []
    neg = -1e9
    with torch.no_grad():
        for start in range(0, len(samples), args.batch_size):
            chunk = samples[start:start + args.batch_size]
            batch = collate_v3(chunk, device)
            logits, count_logits, _ = net(batch)
            for i, sample in enumerate(chunk):
                n = len(sample["candidate_type_ids"])
                lo = max(0, int(sample["min_count"]))
                hi = min(int(sample["max_count"]), n, V3.MAX_SELECT_COUNT)
                mask = torch.zeros_like(count_logits[i], dtype=torch.bool)
                mask[lo:hi + 1] = True
                k = int(count_logits[i].masked_fill(~mask, neg).argmax().item())
                preds.append([] if k <= 0 else
                             logits[i, :n].topk(k=k).indices.tolist())

    rows = collections.defaultdict(lambda: {"n": 0, "mismatch": 0, "regret": 0.0,
                                            "bands": collections.Counter()})
    games: dict[tuple, float] = collections.defaultdict(float)
    all_regret: list[float] = []
    for sample, pred in zip(samples, preds):
        scores = np.asarray(sample["teacher_scores"], dtype=np.float64)
        truth = list(sample["selected"])
        equiv = sample["equiv_ids"]
        ctx_ids = sample["candidate_context_ids"]
        ctx = int(ctx_ids[truth[0]]) if truth else (
            int(ctx_ids[0]) if len(ctx_ids) else -1)
        name = CTX_NAME.get(ctx, str(ctx))
        scale = robust_scale(scores)
        # 教師の最良集合 = 生徒と同じ枚数kでのスコア上位k個（枚数一致率は100%だが保険）
        k = len(pred)
        best = float(np.sort(scores)[::-1][:k].sum()) if k else 0.0
        got = float(scores[pred].sum()) if k else 0.0
        # 学習時 teacher_clip と同じ 10 IQR で頭打ちにする。素のままだと
        # UNNECESSARY sentinel や 60000 級の外れ値が平均を支配し（実測: 1試合
        # 平均1007 IQR に対し中央値5.6）、「どこに損が集中しているか」が読めない。
        # 学習の soft target も -10 IQR 以下は等価に潰しているので規約が一致する。
        regret = min(args.clip, max(0.0, (best - got) / scale))
        same = (tuple(sorted(int(equiv[i]) for i in pred))
                == tuple(sorted(int(equiv[i]) for i in truth)))
        for key in (name, "ALL"):
            r = rows[key]
            r["n"] += 1
            r["mismatch"] += int(not same)
            r["regret"] += regret
            if not same:
                r["bands"][band(regret)] += 1
        all_regret.append(regret)
        games[(sample.get("game_id"), sample.get("side"))] += regret

    print(f"\n===== {args.label}: 文脈別 regret 分解 =====")
    print(f"{'文脈':<20}{'n':>7}{'不一致':>8}{'不一致率':>9}"
          f"{'平均regret':>11}{'regret占有':>10}")
    print("-" * 68)
    total_regret = rows["ALL"]["regret"] or 1.0
    for key in sorted(rows, key=lambda k: -rows[k]["regret"]):
        if key == "ALL":
            continue
        r = rows[key]
        print(f"{key:<20}{r['n']:>7}{r['mismatch']:>8}"
              f"{100*r['mismatch']/r['n']:>8.1f}%{r['regret']/r['n']:>11.3f}"
              f"{100*r['regret']/total_regret:>9.1f}%")
    r = rows["ALL"]
    print("-" * 68)
    print(f"{'ALL':<20}{r['n']:>7}{r['mismatch']:>8}"
          f"{100*r['mismatch']/r['n']:>8.1f}%{r['regret']/r['n']:>11.3f}"
          f"{100.0:>9.1f}%")

    print(f"\n===== 不一致 {r['mismatch']} 件の内訳（教師スコアの損で分類） =====")
    for b, c in sorted(r["bands"].items()):
        print(f"  {b:<24} {c:>6} 件 ({100*c/max(r['mismatch'],1):5.1f}%)")

    per_game = np.array(list(games.values()))
    print(f"\n  1試合あたり累積regret: 平均 {per_game.mean():.2f} IQR "
          f"/ 中央 {np.median(per_game):.2f} / 上位10% {np.percentile(per_game,90):.2f}"
          f"  (n_games={len(per_game)})")
    big = float(np.mean([x >= 2.0 for x in all_regret]))
    print(f"  2+ IQR の明確な誤りは全決定の {100*big:.2f}%"
          f" ＝ 1試合({r['n']/max(len(per_game),1):.0f}決定)あたり "
          f"{big * r['n']/max(len(per_game),1):.2f} 回")

    if args.out:
        out = {"label": args.label, "ckpt": args.ckpt, "n": r["n"],
               "by_context": {k: {"n": v["n"], "mismatch": v["mismatch"],
                                  "regret_sum": v["regret"],
                                  "bands": dict(v["bands"])}
                              for k, v in rows.items()},
               "per_game_regret_mean": float(per_game.mean()),
               "big_error_rate": big}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
