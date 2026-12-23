#!/usr/bin/env python
"""層3の診断ラウンド（orders/C5.md REV:3・裁定D10）。

「データ律速か特徴律速か」を切り分けるための、既存生成物だけで回る安価な検査。

  1. 訓練側 in-sample 回収率 … 学習に使った決定そのもので greedy gain を測る
  4. 特徴分解             … どの決定なら当てられているかが存在するか

高い in-sample 回収率 → 適合はできている＝汎化の問題（データ律速の疑い）
in-sample もゼロ     → 適合自体が不能＝特徴律速
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts"))


def mci(xs: list[float]) -> dict:
    if len(xs) < 3:
        return {"n": len(xs)}
    m = statistics.fmean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs))
    return {"n": len(xs), "mean": m, "se": se,
            "ci95": [m - 1.96 * se, m + 1.96 * se]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/board_reading/rollout_labels/v1")
    ap.add_argument("--holdout", default="mega_lucario,bc_rockets_mewtwo")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch  # noqa: F401
    from train_delta_rollout import (greedy_gain, split_by_opponent,
                                     top_decile_recovery, _split_adv)
    from ptcg_rl.board_reading.layer3.dataset import load_records
    from ptcg_rl.board_reading.layer3.targets import estimate_tau2
    from ptcg_rl.soft_distill_v3.model import load_checkpoint

    net, _ = load_checkpoint(args.ckpt, args.device)
    net.eval()
    recs = load_records(args.data.split(","))
    tr, va = split_by_opponent(recs, [s for s in args.holdout.split(",") if s])
    tau2 = estimate_tau2(tr)

    out = {"ckpt": args.ckpt, "n_train": len(tr), "n_holdout": len(va),
           "tau2": tau2}
    # --- 1. in-sample（学習に使った決定そのもの）---
    out["in_sample"] = greedy_gain(net, tr, tau2, args.device)
    out["holdout"] = greedy_gain(net, va, tau2, args.device)

    # --- 4. 特徴分解: どの決定なら当てられているか ---
    from ptcg_rl.board_reading.layer3.dataset import encode_record
    from ptcg_rl.board_reading.layer3.targets import mean_se, paired_diff
    from ptcg_rl.soft_distill_v3.model import collate_v3

    def per_decision(recs_):
        rows = []
        for i in range(0, len(recs_), 64):
            ch = recs_[i:i + 64]
            b = collate_v3([encode_record(r) for r in ch], args.device)
            with torch.no_grad():
                logits, _, _ = net(b)
            for j, r in enumerate(ch):
                cand = r["candidates"]
                idx = [int(c["action"][0]) for c in cand]
                pick = int(torch.argmax(logits[j, idx]).item())
                base = next(c for c in cand if c["rank"] == 0)
                ch_c = cand[pick]
                d = paired_diff(ch_c, base)
                gain = mean_se(d)[0] if (ch_c["rank"] != 0 and len(d) >= 3) else 0.0
                sc = sorted(r["scores"], reverse=True)
                margin = (sc[0] - sc[1]) if len(sc) >= 2 else float("inf")
                rows.append({"gain": gain, "cls": r["cls"], "turn": r["turn"],
                             "ctx": r["context"], "n_opt": r["n_options"],
                             "margin0": margin == 0.0,
                             "dev": ch_c["rank"] != 0})
        return rows

    rows = per_decision(va)
    def bucket(keyfn, name):
        b = {}
        for r in rows:
            b.setdefault(str(keyfn(r)), []).append(r["gain"])
        return {name: {k: mci(v) for k, v in sorted(b.items())}}
    out["by_class"] = bucket(lambda r: r["cls"], "cls")["cls"]
    out["by_turn"] = bucket(lambda r: ("t1-4" if r["turn"] <= 4 else
                                       "t5-8" if r["turn"] <= 8 else
                                       "t9-12" if r["turn"] <= 12 else "t13+"),
                            "turn")["turn"]
    out["by_context"] = bucket(lambda r: r["ctx"], "ctx")["ctx"]
    out["by_n_options"] = bucket(lambda r: ("2" if r["n_opt"] <= 2 else
                                            "3-4" if r["n_opt"] <= 4 else
                                            "5-8" if r["n_opt"] <= 8 else "9+"),
                                 "n")["n"]
    out["by_exact_tie"] = bucket(lambda r: r["margin0"], "tie")["tie"]
    out["overall_from_rows"] = mci([r["gain"] for r in rows])

    dest = args.out or (Path(args.ckpt).parent / "diag.json")
    Path(dest).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items()
                      if k in ("in_sample", "holdout", "n_train", "n_holdout")},
                     ensure_ascii=False, indent=1))
    print(f"保存: {dest}")


if __name__ == "__main__":
    main()
