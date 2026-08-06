#!/usr/bin/env python
"""ライブ観測の再投入で乖離KPIを取る（要件書 改訂版F1' §5 ライブ監査ループ）。

規約（v11乖離監査で確立・再現率100%実証済み）:
  - steps[N].observation への応答は steps[N+1].action
  - 自手番は status==ACTIVE かつ observation.select あり
  - エージェントは決定論なので、同じ観測を入れれば同じ手が出る

本スクリプトは候補エージェントへ観測を再投入し、**エージェント自身が持つ
層2ゲートの乖離台帳（PTCG_S1_LOG）** を書かせる。基礎との差は台帳側で
証明タグ付き/なしに分類されるので、ここでは「タグなし乖離0件」を確認する。

  .venv/bin/python scripts/reinject_live_divergence.py \
      --rulebase-dir decks/HydrappleV31/plan_probes/f1p_step1/rulebase_port \
      --episodes 90473162 90473951 --out results/s1_live_reinject.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
RAW = REPO / "data/episodes/pokemon-tcg-ai-battle/raw"


def load_agent(rb: Path):
    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    old = os.getcwd()
    os.chdir(rb)
    try:
        cands = sorted(rb.glob("rule_agent_*.py"))
        spec = importlib.util.spec_from_file_location("_reinj", cands[0])
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        os.chdir(old)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rulebase-dir", required=True)
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    m = load_agent(Path(args.rulebase_dir).resolve())
    total = matched = replayed = 0
    per_ep = []
    for eid in args.episodes:
        f = RAW / f"{eid}.json"
        if not f.exists():
            per_ep.append({"episode": eid, "error": "not found"})
            continue
        ep = json.loads(f.read_text())
        steps = ep.get("steps") or []
        # 自分のindexは「select が来ている側」から決める
        my_idx = None
        for st in steps:
            for i, pl in enumerate(st):
                if (pl.get("observation") or {}).get("select"):
                    my_idx = i
                    break
            if my_idx is not None:
                break
        n = same = 0
        for k in range(len(steps) - 1):
            pl = steps[k][my_idx] if my_idx is not None and my_idx < len(steps[k]) else None
            if not pl:
                continue
            obs = pl.get("observation") or {}
            if not obs.get("select"):
                continue
            rec = (steps[k + 1][my_idx] or {}).get("action")
            try:
                got = m.agent(obs)
            except Exception:
                got = None
            n += 1
            if rec is not None and got is not None and list(rec) == list(got):
                same += 1
        total += n
        matched += same
        replayed += 1
        per_ep.append({"episode": eid, "decisions": n, "same_as_recorded": same})
    kpi = dict(getattr(m, "_s1_kpi", {}) or {})
    out = {"rulebase_dir": args.rulebase_dir, "episodes": per_ep,
           "decisions_reinjected": total,
           "same_as_recorded": matched,
           "kpi": kpi,
           "untagged": int(kpi.get("untagged", 0)),
           "pass": int(kpi.get("untagged", 0)) == 0}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
