#!/usr/bin/env python
"""プラン品質の数値3指標を集計する（docs/プランナー分離検証要件.md §3・§5-2）。

プランナー/エグゼキュータ分離6案の**共通判定基盤**。採用可否は勝率ではなく
「正しくプランを立て、その通り実行できているか」で決めるため、各案が吐く
プランログ（1決定1行のJSONL）から次を機械的に出す:

  1. 遵守率        = consistent=true の決定数 ÷ プラン発火中の決定数（プラン別に分解）
  2. 達成率        = 宣言ゴールが定義ターン内に実現した割合（各案が achieved を書く）
  3. プラン起因敗北率 = 敗北試合のうち (a)プラン選択が不適切 / (b)遵守失敗で崩れた 割合
     - 自動一次分類のみ。(c)プラン外要因（構造対面・運）と区別する。
     - (a) = その試合の主プランが「達成率が全体中央値未満のプラン」
     - (b) = その試合の遵守率が閾値（既定0.80）未満
     最終確定は敗北リプレイの人手サンプルレビュー（要件書§3）。
  併記する参考量: プラン発火頻度（宣言ターン率）・プラン分布・切替回数
  （「発火頻度×効果が検出限界未満」というPhase Bの失敗類型を検出するため）

入力JSONLのスキーマ（1決定1行・§3。案ごとの意味づけは要件書§1）:
  {"game","turn","decision","plan","goal","requires",
   "action_kind","action","consistent","note"}
  - plan=null の行 … プラン未発火ターンの記録（発火頻度の分母）
  - 追加フィールド（本スクリプトの規約・任意）:
      "achieved": true|false … 宣言ゴールの成否が確定した時点で1行書く（達成率の母数）
      "event": 文字列        … 補助イベント（集計は plan/consistent/achieved のみ見る）

勝敗の結合: eval_rulebase_pool.py --plan-log-dir が同ディレクトリへ書く
games_*.jsonl（{"game","opponent","result":"W|L|D",...}）を自動で読む。
無くても遵守率・達成率・参考量は出る（プラン起因敗北率だけ null になる）。

使い方:
  .venv/bin/python scripts/analyze_plan_quality.py --log-dir data/plan_logs/case4 \
      --eval results/hydv31_plan4_8100.json \
      --replay-index decks/HydrappleV31/replays/plan4_index.json \
      --out results/plan_quality_case4.json --md results/plan_quality_case4.md
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------
# 読み込み
# --------------------------------------------------------------------------
def _iter_jsonl(paths: list[Path]):
    """壊れ行（並列書き込みの切れ端等）は数えて捨てる。落とさない。"""
    bad = 0
    for p in paths:
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
    if bad:
        print(f"  [warn] JSON分解できない行を {bad} 行捨てた（並列書き込みの切れ端）",
              file=sys.stderr)


def collect_paths(log_dir: Path | None, logs: list[str]) -> tuple[list[Path], list[Path]]:
    dec: list[Path] = []
    games: list[Path] = []
    if log_dir:
        dec += sorted(log_dir.glob("dec_*.jsonl"))
        games += sorted(log_dir.glob("games_*.jsonl"))
        if not dec:  # 命名規約に従わない単発ログも拾う
            dec += [p for p in sorted(log_dir.glob("*.jsonl"))
                    if not p.name.startswith("games_")]
    for s in logs:
        p = Path(s)
        (games if p.name.startswith("games_") else dec).append(p)
    return dec, games


# --------------------------------------------------------------------------
# 集計
# --------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - hw), min(1.0, c + hw))


def analyze(dec_paths: list[Path], game_paths: list[Path],
            consistency_threshold: float = 0.80) -> dict:
    # プラン別カウンタ
    fired = Counter()            # plan -> プラン発火中の決定数
    consistent = Counter()       # plan -> consistent=true の決定数
    goal_total = Counter()       # plan -> achieved が書かれた回数
    goal_ok = Counter()          # plan -> achieved=true
    action_mix = defaultdict(Counter)   # plan -> action_kind 分布

    turns_seen: set[tuple] = set()      # (game, turn)
    turns_fired: set[tuple] = set()     # プランが宣言されたターン
    turn_plan: dict[tuple, str] = {}    # (game,turn) -> そのターンの宣言（最初の非null）

    per_game_fired = Counter()
    per_game_consistent = Counter()
    per_game_plans = defaultdict(Counter)
    games_in_log: set[str] = set()
    no_plan_decisions = 0
    total_decisions = 0

    for r in _iter_jsonl(dec_paths):
        g = str(r.get("game"))
        t = r.get("turn")
        plan = r.get("plan")
        games_in_log.add(g)
        if t is not None:
            turns_seen.add((g, t))

        if "achieved" in r and r["achieved"] is not None:
            key = plan if plan is not None else "(none)"
            goal_total[key] += 1
            if r["achieved"]:
                goal_ok[key] += 1
            # 達成イベント行は決定ではないので遵守率の母数に入れない
            if r.get("decision") is None and r.get("action_kind") is None:
                continue

        total_decisions += 1
        if plan is None:
            no_plan_decisions += 1
            continue

        fired[plan] += 1
        per_game_fired[g] += 1
        per_game_plans[g][plan] += 1
        action_mix[plan][r.get("action_kind") or "?"] += 1
        if t is not None:
            turns_fired.add((g, t))
            turn_plan.setdefault((g, t), plan)
        if r.get("consistent") is True:
            consistent[plan] += 1
            per_game_consistent[g] += 1

    # 切替回数: 1試合内でターンをまたいでプランが変わった回数
    per_game_switches: dict[str, int] = {}
    seq: dict[str, list] = defaultdict(list)
    for (g, t), plan in turn_plan.items():
        seq[g].append((t, plan))
    for g, items in seq.items():
        items.sort(key=lambda x: (x[0] is None, x[0]))
        sw = sum(1 for a, b in zip(items, items[1:]) if a[1] != b[1])
        per_game_switches[g] = sw

    # 勝敗索引
    results: dict[str, str] = {}
    opponents: dict[str, str] = {}
    for r in _iter_jsonl(game_paths):
        results[str(r.get("game"))] = r.get("result")
        if r.get("opponent"):
            opponents[str(r.get("game"))] = r["opponent"]

    # ---- 1. 遵守率 ----
    by_plan = {}
    for plan in sorted(fired, key=lambda p: -fired[p]):
        n, k = fired[plan], consistent[plan]
        lo, hi = wilson(k, n)
        gt, gk = goal_total.get(plan, 0), goal_ok.get(plan, 0)
        by_plan[str(plan)] = {
            "decisions": n, "consistent": k, "consistency_rate": k / n if n else None,
            "consistency_ci95": [lo, hi],
            "goals_resolved": gt, "goals_achieved": gk,
            "achievement_rate": (gk / gt) if gt else None,
            "action_kind_mix": dict(action_mix[plan].most_common(8)),
        }
    tot_fired = sum(fired.values())
    tot_consistent = sum(consistent.values())
    tot_goal = sum(goal_total.values())
    tot_goal_ok = sum(goal_ok.values())

    # ---- 3. プラン起因敗北率 ----
    plan_caused = None
    loss_detail = {}
    if results:
        # 達成率が全体中央値未満のプラン = 「選ぶと実らないプラン」
        rates = [v["achievement_rate"] for v in by_plan.values()
                 if v["achievement_rate"] is not None]
        med = statistics.median(rates) if rates else None
        weak_plans = {p for p, v in by_plan.items()
                      if med is not None and v["achievement_rate"] is not None
                      and v["achievement_rate"] < med}
        a = b = c = 0
        losses = [g for g, res in results.items() if res == "L"]
        for g in losses:
            nf = per_game_fired.get(g, 0)
            rate = (per_game_consistent.get(g, 0) / nf) if nf else None
            main_plan = (per_game_plans[g].most_common(1)[0][0]
                         if per_game_plans.get(g) else None)
            hit_a = main_plan is not None and str(main_plan) in weak_plans
            hit_b = rate is not None and rate < consistency_threshold
            if hit_a:
                a += 1
            elif hit_b:
                b += 1
            else:
                c += 1
        n_loss = len(losses)
        plan_caused = ((a + b) / n_loss) if n_loss else None
        loss_detail = {
            "losses": n_loss,
            "a_bad_plan_choice": a, "b_consistency_failure": b,
            "c_out_of_plan": c,
            "weak_plans(達成率が中央値未満)": sorted(weak_plans),
            "consistency_threshold": consistency_threshold,
            "note": "自動一次分類。確定には敗北リプレイの人手サンプルレビューが必要（§3）",
        }

    # ---- 参考量 ----
    n_games = len(games_in_log)
    switches = list(per_game_switches.values())
    ref = {
        "games_in_log": n_games,
        "games_with_result": len(results),
        "turns_total": len(turns_seen),
        "turns_with_plan": len(turns_fired),
        "fire_rate_by_turn": (len(turns_fired) / len(turns_seen)) if turns_seen else None,
        "decisions_total": total_decisions,
        "decisions_with_plan": tot_fired,
        "decisions_without_plan": no_plan_decisions,
        "fire_rate_by_decision": (tot_fired / total_decisions) if total_decisions else None,
        "plan_distribution": {str(p): n / tot_fired for p, n in fired.most_common()}
                             if tot_fired else {},
        "switches_per_game_mean": (sum(switches) / len(switches)) if switches else None,
        "switches_per_game_max": max(switches) if switches else None,
        "results_breakdown": dict(Counter(results.values())) if results else {},
    }

    return {
        "metrics": {
            "consistency_rate": (tot_consistent / tot_fired) if tot_fired else None,
            "consistency_ci95": list(wilson(tot_consistent, tot_fired)),
            "achievement_rate": (tot_goal_ok / tot_goal) if tot_goal else None,
            "achievement_ci95": list(wilson(tot_goal_ok, tot_goal)),
            "plan_caused_loss_rate": plan_caused,
        },
        "by_plan": by_plan,
        "loss_classification": loss_detail,
        "reference": ref,
    }


def replay_table(dec_paths: list[Path], replay_index: Path | None) -> list[dict]:
    """§5-3 プランログ↔リプレイHTML 対応表（game id → html + 宣言プラン列）。"""
    if not replay_index or not replay_index.exists():
        return []
    idx = json.loads(replay_index.read_text(encoding="utf-8"))
    by_game = {}
    for rec in idx:
        gid = rec.get("game") or Path(rec.get("file", "")).stem
        by_game[str(gid)] = rec
    plans: dict[str, list] = defaultdict(list)
    for r in _iter_jsonl(dec_paths):
        g = str(r.get("game"))
        if g in by_game and r.get("plan") is not None:
            t = r.get("turn")
            if not plans[g] or plans[g][-1][1] != r["plan"]:
                plans[g].append((t, r["plan"]))
    out = []
    for gid, rec in by_game.items():
        out.append({"game": gid, "replay": rec.get("file"),
                    "opponent": rec.get("opponent"),
                    "result": rec.get("result"),
                    "plan_sequence": [{"turn": t, "plan": p} for t, p in plans.get(gid, [])]})
    return out


# --------------------------------------------------------------------------
# 出力
# --------------------------------------------------------------------------
def to_markdown(rep: dict, title: str) -> str:
    m, ref = rep["metrics"], rep["reference"]

    def pct(x):
        return "—" if x is None else f"{x:.1%}"

    L = [f"# プラン品質レポート — {title}", "",
         "## 数値3指標（要件書§3）", "",
         "| 指標 | 値 | 95%CI | 母数 |", "|---|---|---|---|"]
    ci = m["consistency_ci95"]
    L.append(f"| 遵守率 | {pct(m['consistency_rate'])} | "
             f"[{ci[0]:.1%}, {ci[1]:.1%}] | {ref['decisions_with_plan']:,} 決定 |")
    ci = m["achievement_ci95"]
    L.append(f"| 達成率 | {pct(m['achievement_rate'])} | "
             f"[{ci[0]:.1%}, {ci[1]:.1%}] | "
             f"{sum(v['goals_resolved'] for v in rep['by_plan'].values()):,} ゴール |")
    lc = rep["loss_classification"]
    L.append(f"| プラン起因敗北率 | {pct(m['plan_caused_loss_rate'])} | (一次分類) | "
             f"{lc.get('losses', 0):,} 敗 |")

    L += ["", "## プラン別", "",
          "| プラン | 決定数 | 遵守率 | ゴール数 | 達成率 | 主な行動種別 |",
          "|---|---|---|---|---|---|"]
    for p, v in rep["by_plan"].items():
        mix = ", ".join(f"{k}:{n}" for k, n in list(v["action_kind_mix"].items())[:3])
        L.append(f"| {p} | {v['decisions']:,} | {pct(v['consistency_rate'])} | "
                 f"{v['goals_resolved']:,} | {pct(v['achievement_rate'])} | {mix} |")

    L += ["", "## 参考量（発火頻度×効果の検出）", "",
          f"- プラン発火頻度: **ターン基準 {pct(ref['fire_rate_by_turn'])}**"
          f"（{ref['turns_with_plan']:,}/{ref['turns_total']:,}ターン）/ "
          f"決定基準 {pct(ref['fire_rate_by_decision'])}"
          f"（{ref['decisions_with_plan']:,}/{ref['decisions_total']:,}決定）",
          # プラン名が行動列そのものになる案（案4）では分布が数百種になるので
          # 上位20件＋残り件数に丸める（Markdownが読めなくなるのを防ぐ）
          f"- プラン分布（上位20 / 全{len(ref['plan_distribution'])}種）: "
          + (", ".join(f"{k} {v:.1%}" for k, v in
                       list(ref["plan_distribution"].items())[:20]) or "—")
          + (f", …他{len(ref['plan_distribution']) - 20}種"
             if len(ref["plan_distribution"]) > 20 else ""),
          f"- 切替回数/試合: 平均 "
          + ("—" if ref["switches_per_game_mean"] is None
             else f"{ref['switches_per_game_mean']:.2f}")
          + f" / 最大 {ref['switches_per_game_max']}",
          f"- 試合数: ログ {ref['games_in_log']:,} / 勝敗結合 {ref['games_with_result']:,} "
          f"{ref['results_breakdown']}"]
    if lc:
        L += ["", "## 敗北の一次分類", "",
              f"- (a) プラン選択が不適切: {lc['a_bad_plan_choice']:,}",
              f"- (b) 遵守失敗で崩れた（試合内遵守率 < {lc['consistency_threshold']:.0%}）: "
              f"{lc['b_consistency_failure']:,}",
              f"- (c) プラン外要因（構造対面・運）: {lc['c_out_of_plan']:,}",
              f"- 達成率が中央値未満のプラン: {lc['weak_plans(達成率が中央値未満)'] or '—'}",
              f"- {lc['note']}"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="プラン品質3指標の集計（要件書§3）")
    ap.add_argument("--log-dir", default=None,
                    help="eval_rulebase_pool.py --plan-log-dir で作ったディレクトリ")
    ap.add_argument("--log", action="append", default=[],
                    help="個別JSONL（複数可）。games_*.jsonl は勝敗索引として扱う")
    ap.add_argument("--eval", default=None, help="8,100戦の結果JSON（勝率の併記用）")
    ap.add_argument("--replay-index", default=None,
                    help="リプレイ索引JSON（§5-3の対応表を出す）")
    ap.add_argument("--consistency-threshold", type=float, default=0.80)
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    args = ap.parse_args()

    dec, games = collect_paths(Path(args.log_dir) if args.log_dir else None, args.log)
    if not dec:
        raise SystemExit("プランログ(dec_*.jsonl)が見つかりません: "
                         f"--log-dir={args.log_dir} --log={args.log}")
    print(f"  プランログ {len(dec)}ファイル / 勝敗索引 {len(games)}ファイル")

    rep = analyze(dec, games, args.consistency_threshold)
    title = args.title or (Path(args.log_dir).name if args.log_dir else "plan")

    if args.eval:
        ev = json.loads(Path(args.eval).read_text(encoding="utf-8"))
        agg = ev.get("aggregate", {})
        rep["eval"] = {"winrate": agg.get("winrate"), "games": agg.get("games"),
                       "ci95": agg.get("ci95"), "tag": ev.get("meta", {}).get("tag"),
                       "per_opponent": {k: v.get("winrate")
                                        for k, v in (ev.get("per_opponent") or {}).items()}}
    if args.replay_index:
        rep["replay_table"] = replay_table(dec, Path(args.replay_index))

    md = to_markdown(rep, title)
    if rep.get("eval"):
        e = rep["eval"]
        md += (f"\n## 参考: 勝率（採否の決め手にしない・§8-1）\n\n"
               f"- {e['games']:,}戦 **{e['winrate']:.2%}** "
               f"[{e['ci95'][0]:.2%}, {e['ci95'][1]:.2%}]（tag={e['tag']}）\n")
    if rep.get("replay_table"):
        md += ("\n## リプレイ対応表（§5-3）\n\n| game | 相手 | 結果 | プラン列 | HTML |\n"
               "|---|---|---|---|---|\n")
        for r in rep["replay_table"]:
            ps = " → ".join(f"T{p['turn']}:{p['plan']}" for p in r["plan_sequence"][:8]) or "—"
            md += f"| {r['game']} | {r['opponent']} | {r['result']} | {ps} | {r['replay']} |\n"

    print()
    print(md)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
        print(f"保存: {args.out}")
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md, encoding="utf-8")
        print(f"保存: {args.md}")


if __name__ == "__main__":
    main()
