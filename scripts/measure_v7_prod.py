#!/usr/bin/env python
"""v7（教師＋確定リーサル・オーバーライド）の本番挙動測定。

指令: docs/board_reading/decisions.md D20/D23（v7提出）・BOARD.md「v7 提出済み」節。
`measure_prod_transfer.py` の検疫（stage_quarantine）を **3方向照合へ拡張**したもの。

why 3方向か
-----------
検疫は「記録行動 == 教師」を見るが、v7 は**わざと教師と違う手を打つ**装置なので、
教師との不一致は異常ではなく**介入そのもの**である。したがって照合先を2本にする:

  recorded vs **v7**      … 一致しなければ本番で v7 が走っていない（v3/v5 の縮退事故と同型）
  recorded vs **teacher** … 不一致の集合が「オーバーライドが発火した決定」

  ┌ recorded == v7 == teacher …… 介入なし・正常
  ├ recorded == v7 != teacher …… **介入が発火し、本番でも執行された**（狙いどおり）
  ├ recorded == teacher != v7 …… v7 が本番で発火していない（載っていない疑い）
  └ recorded != v7            …… 縮退・別物が走っている（最重要の異常）

出力: results/board_reading/v7_prod.{md,json}

使い方:
  OMP_NUM_THREADS=1 .venv/bin/python scripts/measure_v7_prod.py --sid 55372961
  OMP_NUM_THREADS=1 .venv/bin/python scripts/measure_v7_prod.py --sid 55372961 --max-episodes 5
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RAW_DIR = _REPO / "data" / "episodes" / "pokemon-tcg-ai-battle" / "raw"
TABLE_FMT = _REPO / "results" / "self_kaggle_eps_table_{sid}.json"
OUT_DIR = _REPO / "results" / "board_reading"
TEACHER_PKG = _REPO / "data" / "board_reading" / "prod_eval" / "teacher_pkg"
V7_PKG = _REPO / "data" / "board_reading" / "prod_eval" / "v7_pkg"


def _ctx(obs: dict) -> int | None:
    return (obs.get("select") or {}).get("context")


def _turn(obs: dict) -> int | None:
    return (obs.get("current") or {}).get("turn")


def _run_pair(decisions, teacher_fn, v7_fn, pkg_dir: Path) -> dict:
    """1席ぶんの決定列を教師/v7の両方に通して分類する。

    パッケージは deck.csv を相対で読むので cwd を移す（load_agent と同じ流儀）。
    """
    tally = Counter()
    interventions: list[dict] = []
    anomalies: list[dict] = []
    err = 0
    cwd = os.getcwd()
    os.chdir(pkg_dir)
    try:
        for obs, act in decisions:
            # 各エージェントに渡す観測は使い回さない（内部で破壊的に触る実装への保険）
            try:
                t = teacher_fn(json.loads(json.dumps(obs)))
            except Exception as ex:  # noqa: BLE001
                t = f"<{type(ex).__name__}>"
                err += 1
            try:
                v = v7_fn(json.loads(json.dumps(obs)))
            except Exception as ex:  # noqa: BLE001
                v = f"<{type(ex).__name__}>"
                err += 1

            same_tv = (t == v)
            if act == v and same_tv:
                tally["normal"] += 1
            elif act == v and not same_tv:
                tally["intervention_executed"] += 1
                if len(interventions) < 40:
                    interventions.append({"turn": _turn(obs), "context": _ctx(obs),
                                          "teacher": t, "v7": v, "recorded": act})
            elif act == t and not same_tv:
                tally["v7_absent"] += 1
                if len(anomalies) < 20:
                    anomalies.append({"kind": "v7_absent", "turn": _turn(obs),
                                      "context": _ctx(obs), "teacher": t,
                                      "v7": v, "recorded": act})
            else:
                tally["divergent"] += 1
                if len(anomalies) < 20:
                    anomalies.append({"kind": "divergent", "turn": _turn(obs),
                                      "context": _ctx(obs), "teacher": t,
                                      "v7": v, "recorded": act})
    finally:
        os.chdir(cwd)
    return {"tally": dict(tally), "errors": err,
            "interventions": interventions, "anomalies": anomalies}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sid", required=True, help="v7 の submissionId")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--teacher-pkg", default=str(TEACHER_PKG))
    ap.add_argument("--v7-pkg", default=str(V7_PKG))
    args = ap.parse_args()

    from fingerprint_live_agent import iter_my_decisions, load_agent

    table_path = Path(TABLE_FMT.as_posix().format(sid=args.sid))
    if not table_path.exists():
        sys.exit(f"対戦表が無い: {table_path}（先に collect_self_episodes.py を回すこと）")
    rows = json.loads(table_path.read_text())
    if isinstance(rows, dict):
        rows = rows.get("rows") or rows.get("episodes") or []

    teacher_fn, tpkg = load_agent(Path(args.teacher_pkg).resolve(), "teacher_v7cmp")
    v7_fn, vpkg = load_agent(Path(args.v7_pkg).resolve(), "v7")

    per_ep: list[dict] = []
    total = Counter()
    verdicts = Counter()
    wins = losses = draws = 0
    win_with_intervention = loss_with_intervention = 0
    n_done = 0
    t0 = time.time()

    for row in rows:
        if args.max_episodes and n_done >= args.max_episodes:
            break
        path = RAW_DIR / f"{row['id']}.json"
        if not path.exists():
            continue
        if row.get("self_play"):
            verdicts["excluded_selfplay"] += 1
            continue
        seat = int(row["my_index"])
        decisions = list(iter_my_decisions(path, seat))
        if not decisions:
            verdicts["no_decisions"] += 1
            continue
        res = _run_pair(decisions, teacher_fn, v7_fn, vpkg)
        n_done += 1
        tal = res["tally"]
        n = sum(tal.values())
        intervened = tal.get("intervention_executed", 0) > 0
        bad = tal.get("divergent", 0) + tal.get("v7_absent", 0)
        verdict = "pass" if bad == 0 else ("v7_absent" if tal.get("divergent", 0) == 0
                                           else "fail_divergent")
        verdicts[verdict] += 1
        total.update(tal)

        # 勝敗は my_reward（+1/-1/0）で読む。build_table の規約であり、
        # opp_score は相手の**レーティング**なので勝敗判定には使えない。
        rew = row.get("my_reward")
        outcome = None
        if isinstance(rew, (int, float)):
            outcome = "win" if rew > 0 else ("loss" if rew < 0 else "draw")
            wins += outcome == "win"
            losses += outcome == "loss"
            draws += outcome == "draw"
            if intervened:
                win_with_intervention += outcome == "win"
                loss_with_intervention += outcome == "loss"

        per_ep.append({"episode": row["id"], "seat": seat, "decisions": n,
                       "verdict": verdict, "outcome": outcome,
                       "intervened": intervened, **res})
        print(f"[v7] ep {row['id']} {verdict} n={n} "
              f"介入={tal.get('intervention_executed', 0)} "
              f"異常={bad} 結果={outcome}", flush=True)

    n_dec = sum(total.values())
    payload = {
        "measured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sid": args.sid, "teacher_pkg": str(tpkg), "v7_pkg": str(vpkg),
        "episodes_measured": n_done, "verdicts": dict(verdicts),
        "decisions": n_dec, "decision_tally": dict(total),
        "intervention_rate": round(total.get("intervention_executed", 0) / n_dec, 6)
        if n_dec else None,
        "record": {"win": wins, "loss": losses, "draw": draws},
        "intervened_games": sum(1 for e in per_ep if e["intervened"]),
        "intervened_win": win_with_intervention,
        "intervened_loss": loss_with_intervention,
        "elapsed_sec": round(time.time() - t0, 1),
        "per_episode": per_ep,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "v7_prod.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2))

    print("\n" + "=" * 60)
    print(f"エピソード {n_done} / 決定 {n_dec}")
    print(f"判定: {dict(verdicts)}")
    print(f"決定の内訳: {dict(total)}")
    print(f"戦績: {wins}勝 {losses}敗 {draws}分")
    print(f"介入のあった試合: {payload['intervened_games']}"
          f"（勝 {win_with_intervention} / 敗 {loss_with_intervention}）")
    print(f"→ results/board_reading/v7_prod.json")


if __name__ == "__main__":
    main()
