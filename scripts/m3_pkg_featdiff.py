#!/usr/bin/env python
"""M3 / GS: 同梱パッケージとリポジトリで **符号化した特徴そのもの** を突き合わせる。

`m3_pkg_divergence.py` は「最終的な手」を比べるので、
ずれの原因が (1) 特徴の符号化 なのか (2) 前向き計算・デコード なのかが分からない。
本スクリプトは同じ観測列に対して各決定の

  * 特徴配列ごとの sha256（entity/global/candidate/history …）
  * logits と count_logits の丸め値

を両側で出し、**最初にずれた場所**を特定する。

使い方:
  .venv/bin/python scripts/m3_pkg_featdiff.py \
      --package decks/HydrappleMeta/dist/g1b_meta-bc-v1-oracle.tar.gz --episodes 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

CHILD = r'''
import hashlib, json, os, sys
AGENT, REPO = sys.argv[1], sys.argv[2]
_ban = {os.path.realpath(REPO), os.path.realpath(os.path.join(REPO, "src")),
        os.path.realpath(os.path.join(REPO, "scripts")), ""}
sys.path = [p for p in sys.path if os.path.realpath(p) not in _ban]
sys.path.insert(0, AGENT)
os.chdir(AGENT)
os.environ.setdefault("PTCG_SDK_DIR", AGENT)
import numpy as np, torch
torch.set_num_threads(1)
from ptcg_rl.soft_distill_v3 import features as V3
from ptcg_rl.soft_distill_v3.model import collate_v3, load_checkpoint, topk_stable

net, _ = load_checkpoint(os.path.join(AGENT, "models", "soft_policy.pt"), "cpu")
net.eval()
tracker = V3.HistoryTracker(max_events=96)
out = []
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    obs = json.loads(line)
    hist = tracker.observe(obs)
    s = V3.encode_observation_v3(obs, hist)
    hs = {}
    for k, v in sorted(s.items()):
        a = np.asarray(v)
        if a.dtype == object:
            continue
        hs[k] = hashlib.sha256(np.ascontiguousarray(
            a.astype(np.float64)).tobytes()).hexdigest()[:16]
    b = collate_v3([s], "cpu")
    with torch.no_grad():
        lg, cl, _ = net(b)
    n = len(s["candidate_type_ids"])
    lo = max(0, int(s["min_count"]))
    hi = min(int(s["max_count"]), n, V3.MAX_SELECT_COUNT)
    m = torch.zeros_like(cl[0], dtype=torch.bool)
    if hi >= lo:
        m[lo:hi + 1] = True
    k = int(cl[0].masked_fill(~m, torch.finfo(torch.float32).min).argmax().item())
    out.append({"hashes": hs,
                "logits": [round(float(x), 5) for x in lg[0, :n].tolist()],
                "k": k,
                "action": [int(x) for x in (topk_stable(lg[0, :n], k) if k > 0 else [])]})
print(json.dumps(out))
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--out", default="results/hydrapple_meta/m3_gs_featdiff.json")
    args = ap.parse_args()

    import numpy as np
    import torch
    from ptcg_rl.data.episode_convert import episode_meta, iter_decisions
    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import (collate_v3, load_checkpoint,
                                               topk_stable)
    torch.set_num_threads(1)

    ref_deck = Counter(int(x) for x in
                       (REPO / "decks" / "HydrappleMeta" / "deck.csv").read_text().split())
    files = sorted((REPO / "decks" / "HydrappleMeta" / "data" / "episodes").glob("*.json"))[:200]

    with tempfile.TemporaryDirectory() as td:
        agent_dir = Path(td) / "agent"
        agent_dir.mkdir()
        with tarfile.open(args.package) as tf:
            tf.extractall(agent_dir)
        net, _ = load_checkpoint(str(agent_dir / "models" / "soft_policy.pt"), "cpu")
        net.eval()

        report = []
        used = 0
        for path in files:
            if used >= args.episodes:
                break
            ep = json.loads(path.read_text())
            meta = episode_meta(ep)
            seat = next((i for i in (0, 1) if meta.decks[i] and sum(
                (Counter(int(c) for c in meta.decks[i]) & ref_deck).values()) >= 50), None)
            if seat is None:
                continue
            obs_list = [d.observation for d in iter_decisions(ep, seat)]
            if not obs_list:
                continue
            used += 1

            tracker = V3.HistoryTracker(max_events=96)
            local = []
            for obs in obs_list:
                hist = tracker.observe(obs)
                s = V3.encode_observation_v3(obs, hist)
                hs = {}
                for k_, v in sorted(s.items()):
                    a = np.asarray(v)
                    if a.dtype == object:
                        continue
                    hs[k_] = hashlib.sha256(np.ascontiguousarray(
                        a.astype(np.float64)).tobytes()).hexdigest()[:16]
                b = collate_v3([s], "cpu")
                with torch.no_grad():
                    lg, cl, _ = net(b)
                n = len(s["candidate_type_ids"])
                lo = max(0, int(s["min_count"]))
                hi = min(int(s["max_count"]), n, V3.MAX_SELECT_COUNT)
                m = torch.zeros_like(cl[0], dtype=torch.bool)
                if hi >= lo:
                    m[lo:hi + 1] = True
                k = int(cl[0].masked_fill(
                    ~m, torch.finfo(torch.float32).min).argmax().item())
                local.append({"hashes": hs,
                              "logits": [round(float(x), 5) for x in lg[0, :n].tolist()],
                              "k": k,
                              "action": [int(x) for x in
                                         (topk_stable(lg[0, :n], k) if k > 0 else [])]})

            child_env = {k_: v for k_, v in os.environ.items() if k_ != "PTCG_SDK_DIR"}
            proc = subprocess.run(
                [sys.executable, "-c", CHILD, str(agent_dir), str(REPO)],
                input="\n".join(json.dumps(o) for o in obs_list),
                capture_output=True, text=True, timeout=3600, env=child_env)
            if proc.returncode != 0:
                print("子プロセス失敗:", proc.stderr[-900:])
                return
            pkg = json.loads(proc.stdout.strip().splitlines()[-1])

            feat_bad = Counter()
            first_bad = None
            n_logit_bad = n_act_bad = 0
            for i, (a, b) in enumerate(zip(pkg, local)):
                keys = set(a["hashes"]) | set(b["hashes"])
                d = [k_ for k_ in keys if a["hashes"].get(k_) != b["hashes"].get(k_)]
                for k_ in d:
                    feat_bad[k_] += 1
                if a["logits"] != b["logits"]:
                    n_logit_bad += 1
                if a["action"] != b["action"]:
                    n_act_bad += 1
                if first_bad is None and (d or a["action"] != b["action"]):
                    first_bad = {"index": i, "feature_keys": sorted(d),
                                 "pkg_k": a["k"], "loc_k": b["k"],
                                 "pkg_action": a["action"], "loc_action": b["action"],
                                 "logits_equal": a["logits"] == b["logits"]}
            report.append({"episode": meta.episode_id, "decisions": len(local),
                           "feature_mismatch_by_key": dict(feat_bad.most_common()),
                           "logit_mismatch": n_logit_bad,
                           "action_mismatch": n_act_bad,
                           "first_divergence": first_bad})
            print(f"  ep{meta.episode_id}: {len(local)}決定 / 特徴ずれ "
                  f"{dict(feat_bad.most_common(4))} / logitずれ {n_logit_bad} / "
                  f"手ずれ {n_act_bad}", flush=True)
            if first_bad:
                print(f"     最初のずれ: {first_bad}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
