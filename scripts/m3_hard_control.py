#!/usr/bin/env python
"""M3 / G2: hard 対照(H2) 用の shard を作る。

kaihara `train_distill.py --hard` の移植:
  「soft が効いた」のか「単に再学習しただけ」なのかを分離するため、
  **同一コーパス・同一レシピで、目標だけを教師アンサンブルの最頻手 one-hot にした**
  対照を並走させる。これが無いと差の出どころが言えない。

soft ラベル付き shard の `teacher_selected`（アンサンブルの手）を `selected` に写す。
人間の手は `human_selected` に退避して残す（後から一致率を測れるように）。
"""
from __future__ import annotations
import argparse, glob, sys
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--shards", required=True)
ap.add_argument("--out-dir", required=True)
a = ap.parse_args()

import torch
from ptcg_rl.data.episode_convert import SCHEMA_VERSION_HUMAN
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
for p in out.glob("shard_*.pt"): p.unlink()
n = same = 0
for path in sorted(glob.glob(a.shards)):
    pay = torch.load(path, weights_only=False)
    assert pay.get("schema") == SCHEMA_VERSION_HUMAN, path
    for s in pay["samples"]:
        assert "teacher_selected" in s, "soft ラベル付き shard を指すこと"
        s["human_selected"] = list(s["selected"])
        s["selected"] = [int(x) for x in s["teacher_selected"]]
        same += int(s["selected"] == s["human_selected"]); n += 1
    d = out / Path(path).name
    torch.save({"schema": SCHEMA_VERSION_HUMAN, "samples": pay["samples"]}, d)
    print(f"[hard-ctrl] {d.name} {len(pay['samples']):,} 行", flush=True)
print(f"== {n:,} 行 / 教師アンサンブルの手が人間と一致: {same:,} ({same/n:.4f})")
