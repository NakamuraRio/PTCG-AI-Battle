#!/usr/bin/env python
"""Step1 乖離率KPI の集計（要件書 改訂版F1' §5・§2-2）。

一次指標は「複合エージェント vs 純基礎（層1）の行動一致率」。
ハード条件は **証明タグなし乖離 0件**、ソフト条件は総乖離 3%以内。

  .venv/bin/python scripts/analyze_s1_divergence.py --log data/s1_div/*.jsonl --out results/s1_divergence.json
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", nargs="+", required=True)
    ap.add_argument("--label", default="pool")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    files: list[str] = []
    for pat in args.log:
        files.extend(sorted(glob.glob(pat)))

    dec = same = div = untag = 0
    by_tag = Counter()
    by_ctx = Counter()
    samples: list[dict] = []
    for f in files:
        for line in Path(f).read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("event") == "kpi_summary":
                dec += int(r.get("decisions", 0))
                same += int(r.get("base_same", 0))
                div += int(r.get("diverge", 0))
                untag += int(r.get("untagged", 0))
                for k, v in (r.get("by_tag") or {}).items():
                    by_tag[k] += int(v)
                for k, v in (r.get("by_ctx") or {}).items():
                    by_ctx[k] += int(v)
            elif r.get("tag") is None and r.get("base") != r.get("final"):
                if len(samples) < 20:
                    samples.append(r)     # タグなし乖離＝バグ。実例を残す
    rate = (div / dec) if dec else 0.0
    out = {
        "label": args.label, "files": len(files),
        "decisions": dec, "base_same": same, "diverge": div,
        "divergence_rate": round(rate, 5),
        "untagged": untag,
        "by_tag": dict(by_tag), "by_ctx": dict(by_ctx),
        "untagged_samples": samples,
        "gate_untagged_zero": untag == 0,          # ハード（§2-2）
        "gate_budget_3pct": rate <= 0.03,          # ソフト（§2-2）
    }
    out["pass"] = bool(out["gate_untagged_zero"])
    print(json.dumps({k: v for k, v in out.items() if k != "untagged_samples"},
                     ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
