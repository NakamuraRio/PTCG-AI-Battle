#!/usr/bin/env python
"""G2b 段3（D30）— 正準バッテリー 8,100ペア・**3腕**同時対戦。

  before(Δ0) vs head      … 「学習の価値」
  head       vs head_orc  … 「オラクル特徴の価値」

`paired_eval.py` は凍結なので**改変せず import して使う**。CLI は2腕までだが
`run_shard(arms, ...)` は N 腕を素通しで扱えるので、3腕を1パスで回す
（腕ごとに別走させると同じ試合を2度打つことになり、無駄なうえ
 「同一シード・同一相手・同一先後」の対応付けも壊れやすい）。

第二の目的: **ゲート付きで G2 と同じ 8,100ペアを回し、G2 の +1.04pt が
サーチ漏れだったのかを確定させる**（D30）。

起動:
  OMP_NUM_THREADS=1 setsid nohup .venv/bin/python scripts/run_g2b_stage3.py \
      --run-tag c5-g2b-s3-<時刻> > decks/HydrapplePathA/logs/reading_C5_g2b_s3.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for _p in (_REPO / "src", _REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RES = _REPO / "results/board_reading"
G2B = _REPO / "decks/HydrapplePathA/models/g2b"
RB = "HydrapplePathA/rulebase"
ARMS = [("before", G2B / "base_delta0_gated.pt"),
        ("head", G2B / "arm_head" / "delta.pt"),
        ("head_orc", G2B / "arm_head_orc" / "delta.pt")]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def stage_battle(workers: int, shard: int) -> Path:
    out = RES / "g2b_stage3_8100.json"
    if out.exists():
        log("8,100ペア(3腕): 既存をスキップ")
        return out
    os.environ["PTCG_SDK_DIR"] = str(_REPO / "engine_seeded" / "sdk")
    from concurrent.futures import ProcessPoolExecutor

    from paired_eval import mcnemar, run_shard, summarize
    bat = json.loads((_REPO / "results/seed_battery_v1.json").read_text())
    entries = bat["entries"]
    arms = [(n, f"res:{p}@{RB}") for n, p in ARMS]
    tasks = [entries[i:i + shard] for i in range(0, len(entries), shard)]
    log(f"3腕 × {len(entries)}エントリ = {3*len(entries)}戦 / {workers}ワーカ")
    t0 = time.time()
    recs: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_shard, arms, "decks/HydrapplePathA/deck.csv", t,
                          True, "decks/HydrapplePathA") for t in tasks]
        for i, f in enumerate(futs):
            recs.extend(f.result())
            if (i + 1) % 20 == 0:
                log(f"  [{i+1}/{len(futs)}] {time.time()-t0:.0f}s")
    labels = [n for n, _ in arms]
    out.write_text(json.dumps(
        {"meta": {"battery": bat["meta"], "arms": {n: s for n, s in arms},
                  "elapsed_sec": round(time.time() - t0, 1)},
         "per_arm": summarize(recs, labels), "games": recs},
        ensure_ascii=False))
    log(f"保存: {out}  ({time.time()-t0:.0f}s)")
    return out


def analyse(battle: Path) -> dict:
    from paired_eval import mcnemar
    b = json.loads(battle.read_text())
    idx: dict = {}
    for g in b["games"]:
        idx.setdefault((g["opponent"], g["seed"], g["side"]), {})[g["arm"]] = g
    keys = [k for k, v in idx.items() if len(v) == 3]

    def cmp(a: str, c: str) -> dict:
        pairs = [(idx[k][a]["win"], idx[k][c]["win"]) for k in keys]
        m = mcnemar(pairs)
        m["delta_pt_c_minus_a"] = -100 * m["diff_A_minus_B"]
        by = defaultdict(list)
        for k in keys:
            by[k[0]].append((idx[k][a]["win"], idx[k][c]["win"]))
        m["per_opponent"] = {o: mcnemar(v) for o, v in by.items()}
        m["flipped"] = [
            {"opponent": k[0], "seed": k[1], "side": k[2],
             "direction": "win_gained" if idx[k][c]["win"] else "win_lost"}
            for k in keys if idx[k][a]["win"] != idx[k][c]["win"]]
        return m

    out = {"n_pairs": len(keys),
           "before_vs_head": cmp("before", "head"),
           "head_vs_head_orc": cmp("head", "head_orc"),
           "before_vs_head_orc": cmp("before", "head_orc"),
           "per_arm": b["per_arm"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-tag", default="c5-g2b-s3")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shard", type=int, default=25)
    ap.add_argument("--diverg-pairs", type=int, default=50)
    args = ap.parse_args()

    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"=== G2b 段3 開始 tag={args.run_tag} ===")
    battle = stage_battle(args.workers, args.shard)
    res = analyse(battle)
    (RES / "g2b_stage3_analysis.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1))
    for k in ("before_vs_head", "head_vs_head_orc", "before_vs_head_orc"):
        m = res[k]
        log(f"{k}: {m['delta_pt_c_minus_a']:+.2f}pt "
            f"(b={m['n10_A_only']} c={m['n01_B_only']} p={m['p_value']:.4g})")
    # 分岐センサス（head_orc）は G2b 段1で取得済みなら再利用
    dv = RES / "g2b_divergence.json"
    if not dv.exists():
        subprocess.call([".venv/bin/python", "scripts/g2_divergence.py",
                         "--ckpt", str(G2B / "arm_head_orc" / "delta.pt"),
                         "--pairs", str(args.diverg_pairs),
                         "--workers", str(args.workers), "--out", str(dv)],
                        cwd=str(_REPO))
    log(f"=== 段3 完了 {time.time()-t0:.0f}s ===")


if __name__ == "__main__":
    main()
