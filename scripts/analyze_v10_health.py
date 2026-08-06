#!/usr/bin/env python
"""v10 詰みパッケージの健全性監視（要件書§10-1: 3指標は採否から健全性監視へ格下げ）。

`scripts/analyze_plan_quality.py` が出す共通3指標に対し、本スクリプトは
案1の報告で「指標の水増し」と判明した点を補う:

  1. **厳格達成率** — 「対象が消えた」ではなく「プランのワザで実際に倒したか」。
     案1は緩91.3% / 厳格78.5% と 12.8pt の乖離があった（§7-5 伸び代7）。
  2. **プラン別の遵守分解** — 総合値では破綻が見えない（案4の実例: 総合96%の裏で
     `EVO>EVO>ATK` が65.9%まで落ちていた）。
  3. 参考: 発火頻度・ボス実行率（A3の修理が効いたかの直接指標）。

  .venv/bin/python scripts/analyze_v10_health.py --log-dir data/plan_logs/v10_rep1 \
      --out results/v10_health_rep1.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = Path(args.log_dir)
    dec_files = sorted(d.glob("dec_*.jsonl"))
    game_files = sorted(d.glob("games_*.jsonl"))

    # 試合ID -> 相手/勝敗
    ginfo: dict[str, dict] = {}
    for f in game_files:
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            ginfo[r.get("game", "")] = r

    dec_total = Counter()          # plan -> 決定数
    dec_relevant = Counter()       # plan -> プランが関与した決定数
    dec_consistent = Counter()     # plan -> そのうち整合
    note_total = Counter()         # note -> 関与決定数（プラン別遵守分解の実体）
    note_ok = Counter()
    boss_play = 0
    attack_dec = 0
    turns_with_plan = Counter()    # (game,turn) 単位の発火
    turns_all = set()
    goals = 0
    goals_ok = 0
    # 厳格達成: 宣言ゴール(serial)ごとに「プランのワザで攻撃した実績」があるか
    plan_attack_hits: dict[tuple, bool] = defaultdict(bool)
    goal_rows: list[tuple] = []

    for f in dec_files:
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            g = r.get("game", "")
            plan = r.get("plan")
            if "achieved" in r and r["achieved"] is not None:
                goals += 1
                if r["achieved"]:
                    goals_ok += 1
                goal_rows.append((g, r.get("goal", ""), bool(r["achieved"]),
                                  r.get("turns_taken"), plan))
                continue
            kind = r.get("action_kind") or ""
            if not kind.startswith("MAIN/"):
                continue
            key = plan or "none"
            dec_total[key] += 1
            turns_all.add((g, r.get("turn")))
            if plan:
                turns_with_plan[(g, r.get("turn"))] = 1
            if r.get("relevant"):
                dec_relevant[key] += 1
                note = r.get("note") or "?"
                note_total[note] += 1
                if r.get("consistent"):
                    dec_consistent[key] += 1
                    note_ok[note] += 1
            if kind == "MAIN/PLAY" and int(r.get("action") or 0) == 1182:
                boss_play += 1
            if kind == "MAIN/ATTACK":
                attack_dec += 1
                # プランのワザでプラン対象を殴った実績（厳格達成の材料）
                if plan and r.get("consistent") and r.get("goal"):
                    plan_attack_hits[(g, r["goal"])] = True

    strict_ok = sum(1 for (g, goal, ok, _t, _p) in goal_rows
                    if ok and plan_attack_hits.get((g, goal), False))
    out = {
        "log_dir": str(d),
        "games_indexed": len(ginfo),
        "decisions": sum(dec_total.values()),
        "decisions_by_plan": dict(dec_total),
        "relevant_decisions": sum(dec_relevant.values()),
        "consistency_rate": (sum(dec_consistent.values()) / sum(dec_relevant.values())
                             if sum(dec_relevant.values()) else None),
        "consistency_by_note": {k: {"n": note_total[k], "ok": note_ok[k],
                                    "rate": round(note_ok[k] / note_total[k], 4)}
                                for k in sorted(note_total)},
        "goals_resolved": goals,
        "achieved_loose": goals_ok,
        "achieve_rate_loose": (goals_ok / goals if goals else None),
        "achieved_strict": strict_ok,
        "achieve_rate_strict": (strict_ok / goals if goals else None),
        "plan_fire_turn_rate": (len(turns_with_plan) / len(turns_all)
                                if turns_all else None),
        "boss_plays": boss_play,
        "boss_plays_per_game": (boss_play / len(ginfo)) if ginfo else None,
        "attack_decisions": attack_dec,
    }
    # 相手別のボス実行率（A3修理の直接指標）
    per_opp: dict[str, dict] = defaultdict(lambda: {"games": 0, "boss": 0})
    for gid, gi in ginfo.items():
        per_opp[gi.get("opponent", "?")]["games"] += 1
    for f in dec_files:
        opp = f.name[len("dec_"):].rsplit("_", 1)[0]
        n = 0
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if (r.get("action_kind") == "MAIN/PLAY"
                    and int(r.get("action") or 0) == 1182):
                n += 1
        per_opp[opp]["boss"] += n
    out["boss_by_opponent"] = {k: {**v,
                                   "per_game": round(v["boss"] / v["games"], 3)
                                   if v["games"] else None}
                               for k, v in sorted(per_opp.items())}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
