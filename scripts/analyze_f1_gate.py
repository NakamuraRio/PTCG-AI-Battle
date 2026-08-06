#!/usr/bin/env python
"""F1 機構ゲートの集計（docs/プラン実行フレーム要件.md §5）。

4条件を1本で出す:
  1. プラン宣言列の平均長      2.08 → **3.5以上**
  2. 委譲率                    45%  → **25%以下**
  3. 2手系プランの実行完遂率   21%  → **60%以上**
  4. 無情報時のプラン乗り換え  **0回**（構成上の保証をログで確認）

  .venv/bin/python scripts/analyze_f1_gate.py --log-dir data/plan_logs/f1 --out results/f1_gate.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

# プランナーが「担当できず既存カード層へ委譲/保留」した決定の note
DEFER_NOTES = {"opaque_defer", "hold_defer", "abandon_opaque", "hold_for_cards"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    seq_lens: list[int] = []
    main_dec = 0
    defer_dec = 0
    notes = Counter()
    commits = Counter()
    no_info_switch = 0
    turns_held: list[int] = []

    for f in sorted(Path(args.log_dir).glob("dec_*.jsonl")):
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            note = r.get("note") or ""
            if note.startswith("commit_") or note == "commit_declare":
                commits[note] += 1
                if note == "commit_switched" and not r.get("had_info", True):
                    no_info_switch += 1
                if r.get("turns_held") is not None:
                    turns_held.append(int(r["turns_held"]))
                continue
            kind = r.get("action_kind") or ""
            if not kind.startswith("MAIN"):
                continue
            # [正準トークン表] 同じ決定を v10の詰み層(src=kill)と列挙器(src=enum)が
            # 別語彙で二重記録している。プラン統治の指標は**列挙器側だけ**を数える
            # （混ぜると委譲率の分母が二重になり指標が壊れる）
            if r.get("src") not in (None, "enum"):
                continue
            main_dec += 1
            notes[note] += 1
            if note in DEFER_NOTES or kind == "MAIN/greedy" or kind == "MAIN/hold":
                defer_dec += 1
            if r.get("seq_len"):
                seq_lens.append(int(r["seq_len"]))

    declared = commits.get("commit_declare", 0)
    executed = commits.get("commit_executed", 0)
    avg_len = (sum(seq_lens) / len(seq_lens)) if seq_lens else 0.0
    defer_rate = (defer_dec / main_dec) if main_dec else 0.0
    finish = (executed / declared) if declared else None

    gates = {
        "plan_seq_len_avg": {"value": round(avg_len, 2), "target": ">=3.5",
                             "pass": avg_len >= 3.5, "n": len(seq_lens)},
        "defer_rate": {"value": round(defer_rate, 4), "target": "<=0.25",
                       "pass": defer_rate <= 0.25, "n": main_dec},
        "commit_finish_rate": {"value": (round(finish, 4) if finish is not None else None),
                               "target": ">=0.60",
                               "pass": bool(finish is not None and finish >= 0.60),
                               "declared": declared, "executed": executed},
        "no_info_switch": {"value": no_info_switch, "target": "==0",
                           "pass": no_info_switch == 0},
    }
    out = {"log_dir": args.log_dir, "gates": gates,
           "commit_outcomes": dict(commits),
           "decision_notes": dict(notes.most_common(15)),
           "turns_held_avg": (round(sum(turns_held) / len(turns_held), 2)
                              if turns_held else None),
           "all_pass": all(g["pass"] for g in gates.values())}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
