#!/usr/bin/env python
"""学習済みΔを、**訓練側とホールドアウト側の両方**で評価する（診断ラウンド・項目1）。

再学習せずに保存済みチェックポイントを読んで測る。訓練側の in-sample 回収率が
高ければ「適合はできている＝汎化の問題（データ律速の疑い）」、訓練側もゼロなら
「そもそも適合できない＝特徴律速」と切り分けられる。

`--gain-train-n` の小標本ではなく**訓練決定の全数**で測るのが要点（n と CI を出す）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/board_reading/rollout_labels/v1")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    sys.path.insert(0, str(_REPO / "scripts"))
    from train_delta_rollout import (greedy_gain, split_by_game,
                                     split_by_opponent)

    from ptcg_rl.board_reading.layer3.dataset import load_records
    from ptcg_rl.soft_distill_v3.model import load_checkpoint

    net, payload = load_checkpoint(args.ckpt, args.device)
    cfg = payload.get("layer3_config") or {}
    recs = load_records(args.data.split(","))

    mode = cfg.get("holdout_mode") or "opponent"
    if mode == "game":
        tr, va = split_by_game(recs, cfg.get("holdout_frac", 0.2),
                               cfg.get("seed", 42))
    else:
        ho = [s for s in (cfg.get("holdout") or
                          "mega_lucario,bc_rockets_mewtwo").split(",") if s]
        tr, va = split_by_opponent(recs, ho)
    # 学習曲線の run は訓練側をさらに間引いている。同じ間引きを再現する。
    frac = cfg.get("train_frac") or 1.0
    if frac < 1.0:
        import hashlib
        tr = [r for r in tr
              if int(hashlib.sha1(
                  f"{r['opponent']}_{r['seed']}_{r['side']}".encode()
                  + b"frac").hexdigest()[:8], 16) % 1000 < int(frac * 1000)]

    net.eval()
    out = {
        "ckpt": args.ckpt, "config": cfg,
        "n_train": len(tr), "n_holdout": len(va),
        "in_sample_train": greedy_gain(net, tr, {}, args.device),
        "holdout": greedy_gain(net, va, {}, args.device),
    }
    p = args.out or str(Path(args.ckpt).parent / "eval_full.json")
    Path(p).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    t, h = out["in_sample_train"], out["holdout"]
    print(f"{args.ckpt}")
    print(f"  訓練側 n={t['n']:5d} gain={t['mean_gain']:+.5f} "
          f"[{t['ci95'][0]:+.5f},{t['ci95'][1]:+.5f}] 逸脱={t['deviation_rate']:.3f}")
    print(f"  ホールド n={h['n']:5d} gain={h['mean_gain']:+.5f} "
          f"[{h['ci95'][0]:+.5f},{h['ci95'][1]:+.5f}] 逸脱={h['deviation_rate']:.3f}")
    print(f"  保存: {p}")


if __name__ == "__main__":
    main()
