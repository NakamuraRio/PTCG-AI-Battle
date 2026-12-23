#!/usr/bin/env python
"""G2b 全工程チェーン（C5・D29）— setsid で走らせる1本。

凍結場面採取 → 土台+全数一致検査 → 2腕学習 → 主計器（凍結リーサル取得率）
→ [90%以上なら] 分岐センサス450ペア → 8,100ペア対戦 → レポート

**段1が90%に届かなければ段3(8,100ペア)は実行しない**（orders REV:7）。
意図した機構が働いていないのに勝率だけ動いても、G2 と同じ「説明できない+1pt」を
積み増すだけで判断材料にならないため。

起動:
  OMP_NUM_THREADS=1 setsid nohup .venv/bin/python scripts/run_g2b_chain.py \
      --run-tag c5-g2b-<時刻> > decks/HydrapplePathA/logs/reading_C5_g2b.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for _p in (_REPO / "src", _REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OUT = _REPO / "decks/HydrapplePathA/models/g2b"
RES = _REPO / "results/board_reading"
LABELS = "data/board_reading/rollout_labels/v1"
TRUNK = "decks/HydrapplePathA/models/reading_pretrain/reading_pretrain_best.pt"
RB = "HydrapplePathA/rulebase"
SCEN = "data/board_reading/g2b_lethal_frozen.pkl.gz"
GATE = "labeled_contexts"
TARGET_RATE = 0.90

ARMS = [("head", False), ("head_orc", True)]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def run(cmd: list[str]) -> int:
    env = dict(os.environ); env["OMP_NUM_THREADS"] = "1"
    log("RUN " + " ".join(cmd[1:5]) + " ...")
    return subprocess.call(cmd, cwd=str(_REPO), env=env)


def stage_scenarios(workers: int) -> None:
    if Path(_REPO / SCEN).exists():
        log("凍結場面: 既存をスキップ"); return
    run([".venv/bin/python", "scripts/g2b_lethal_frozen.py", "capture",
         "--pairs", "100", "--workers", str(workers), "--out", SCEN])


def stage_base(device: str) -> Path:
    import torch
    from train_delta_rollout import build_residual_base
    from ptcg_rl.board_reading.layer3.dataset import (check_teacher_identity,
                                                      load_records)
    base = OUT / "base_delta0_gated.pt"
    ip = RES / "g2b_identity.json"
    net, _ = build_residual_base(TRUNK, "cpu", residual_gate=GATE)
    if not base.exists():
        torch.save(net.checkpoint(note=f"G2b before-arm: delta=0, gate={GATE}"), base)
        log(f"土台を保存: {base}")
    if not ip.exists():
        recs = load_records([LABELS])
        log(f"Δ=0 一致検査（全数 {len(recs)}件・ゲート付き）…")
        r = check_teacher_identity(net, recs, "cpu", gate=GATE)
        ip.write_text(json.dumps(r, ensure_ascii=False, indent=1))
        log(f"Δ=0 一致検査: {r['n']}件中 不一致 {r['mismatch']}")
        if r["mismatch"]:
            raise SystemExit("土台が教師と一致しない。以降は無効なので中止")
    return base


def stage_train(device: str, epochs: int) -> None:
    for name, orc in ARMS:
        d = OUT / f"arm_{name}"
        if (d / "train_report.json").exists():
            log(f"学習 {name}: 既存をスキップ"); continue
        cmd = [".venv/bin/python", "scripts/train_delta_rollout.py",
               "--data", LABELS, "--trunk", TRUNK, "--device", device,
               "--epochs", str(epochs), "--batch-size", "64", "--lr", "1e-4",
               "--beta", "0.05", "--l2-weight", "0.1", "--tie-break-eps", "1.0",
               "--residual-gate", GATE, "--lethal-onehot-weight", "5.0",
               "--holdout", "", "--gain-train-n", "1500",
               "--out", str(d / "delta.pt")]
        if orc:
            cmd.append("--train-oracle-cols")
        rc = run(cmd)
        if rc != 0:
            log(f"学習 {name}: 失敗 rc={rc}（続行）")


def stage_gauge(base: Path, device: str) -> dict:
    res: dict = {}
    for label, ck in [("before", base)] + [(n, OUT / f"arm_{n}" / "delta.pt")
                                           for n, _ in ARMS]:
        if not Path(ck).exists():
            log(f"主計器 {label}: チェックポイント無し（飛ばす）"); continue
        o = RES / f"g2b_gauge_{label}.json"
        if not o.exists():
            run([".venv/bin/python", "scripts/g2b_lethal_frozen.py", "evaluate",
                 "--ckpt", str(ck), "--scenarios", SCEN,
                 "--device", device, "--out", str(o)])
        if o.exists():
            res[label] = json.load(open(o))
            log(f"主計器 {label}: {res[label]['took']}/{res[label]['n_scenarios']} "
                f"= {100*res[label]['rate']:.1f}%")
    return res


def stage_divergence(ckpt: Path, pairs: int, workers: int) -> dict:
    o = RES / "g2b_divergence.json"
    if not o.exists():
        run([".venv/bin/python", "scripts/g2_divergence.py", "--ckpt", str(ckpt),
             "--pairs", str(pairs), "--workers", str(workers), "--out", str(o)])
    return json.load(open(o)) if o.exists() else {}


def stage_battle(base: Path, after: Path, workers: int) -> Path:
    o = RES / "g2b_paired_8100.json"
    if o.exists():
        log("8,100ペア: 既存をスキップ"); return o
    run([".venv/bin/python", "scripts/paired_eval.py",
         "--battery", "results/seed_battery_v1.json",
         "--arm-a", f"res:{base}@{RB}", "--label-a", "before",
         "--arm-b", f"res:{after}@{RB}", "--label-b", "after",
         "--deck-csv", "decks/HydrapplePathA/deck.csv",
         "--deck-dir", "decks/HydrapplePathA",
         "--workers", str(workers), "--shard", "25",
         "--tag", "g2b-before-vs-after", "--out", str(o)])
    return o


def write_report(gauge: dict, diverg: dict, battle: Path | None,
                 stopped: str | None) -> None:
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "prereg": "results/prereg/2026-08-11_layer3-g2b-gated-oracle.yaml",
           "gauge": gauge, "divergence": diverg, "stopped_reason": stopped}
    ip = RES / "g2b_identity.json"
    if ip.exists():
        rep["identity_check"] = json.load(open(ip))
    if battle and Path(battle).exists():
        b = json.load(open(battle))
        rep["mcnemar"] = b.get("mcnemar")
        rep["mcnemar_per_opponent"] = b.get("mcnemar_per_opponent")
    (RES / "g2b_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))

    L = ["# G2b — 蓋つきΔ＋オラクル特徴の再学習", "",
         f"C5 / D29 / 生成 {rep['generated']}",
         f"事前登録: `{rep['prereg']}`（主計器=凍結リーサル取得率）", "",
         "## 段1（主計器）: 凍結リーサル場面での確実リーサル取得率", "",
         "同一盤面・完全同条件の静的評価。目標 **≥90%**。", "",
         "| 腕 | 取得 / 場面 | 取得率 |", "|---|---|---|"]
    for k in ("before", "head", "head_orc"):
        g = gauge.get(k)
        if g:
            L.append(f"| {k} | {g['took']} / {g['n_scenarios']} | **{100*g['rate']:.1f}%** |")
    L += ["", "腕の意味: `before`=Δ0（教師そのもの） / `head`=指令書どおり head のみ学習 /",
          "`head_orc`= head ＋ candidate_proj のオラクル入力列（実効1,536パラメータ）を解凍", ""]
    ic = rep.get("identity_check") or {}
    L += ["## 実装健全性", "",
          f"- Δ=0 土台と教師の一致: **{ic.get('n')}件中 不一致 {ic.get('mismatch')}**"]
    if diverg:
        byc = diverg.get("by_context") or {}
        srch = byc.get("to_hand", {}).get("all", 0)
        L += [f"- **サーチ文脈での分岐: {srch}件**"
              f"{'（ゲート正常）' if srch == 0 else '（★ゲートのバグ）'}",
              f"- tie_other 逸脱率: {100*diverg.get('tie_other_deviation_rate',0):.2f}%",
              f"- 分岐試合率: {100*diverg.get('diverged_game_rate',0):.1f}%"
              f"（{diverg.get('diverged_games')}/{diverg.get('games')}）"]
        if byc:
            L += ["", "| 文脈 | 最初の分岐 | 全分岐 |", "|---|---|---|"]
            for k, v in sorted(byc.items(), key=lambda x: -x[1]["all"]):
                L.append(f"| {k} | {v['first']} | {v['all']} |")
    if rep.get("mcnemar"):
        m = rep["mcnemar"]
        L += ["", "## 段3（参考）: 8,100ペア対戦", "",
              f"差 (after − before) **{-100*m['diff_A_minus_B']:+.2f}pt** "
              f"(b={m['n10_A_only']} / c={m['n01_B_only']} / p={m['p_value']:.4g})"]
    if stopped:
        L += ["", "## 停止", "", f"**{stopped}**"]
    (RES / "g2b_report.md").write_text("\n".join(L))
    log(f"レポート: {RES/'g2b_report.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-tag", default="c5-g2b")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--diverg-pairs", type=int, default=50)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"=== G2b チェーン開始 tag={args.run_tag} ===")
    stage_scenarios(args.workers)
    base = stage_base(args.device)
    stage_train(args.device, args.epochs)
    gauge = stage_gauge(base, args.device)

    trained = {k: v for k, v in gauge.items() if k != "before"}
    best = max(trained, key=lambda k: trained[k]["rate"]) if trained else None
    stopped = None
    diverg: dict = {}
    battle = None
    if best is None:
        stopped = "学習腕の評価が得られなかった"
    else:
        rate = trained[best]["rate"]
        log(f"最良腕 {best}: 取得率 {100*rate:.1f}%（目標 {100*TARGET_RATE:.0f}%）")
        ck = OUT / f"arm_{best}" / "delta.pt"
        diverg = stage_divergence(ck, args.diverg_pairs, args.workers)
        srch = (diverg.get("by_context") or {}).get("to_hand", {}).get("all", 0)
        if srch:
            stopped = (f"ゲートのバグ: サーチ文脈で分岐が {srch} 件出た"
                       "（0件でなければならない）。段3は実行しない")
            log(stopped)
        elif rate < TARGET_RATE:
            stopped = (f"主計器が目標未達（{100*rate:.1f}% < {100*TARGET_RATE:.0f}%）。"
                       "prereg の規定により段3(8,100ペア)は実行しない")
            log(stopped)
        else:
            battle = stage_battle(base, ck, args.workers)
    write_report(gauge, diverg, battle, stopped)
    log(f"=== G2b チェーン完了 {time.time()-t0:.0f}s ===")


if __name__ == "__main__":
    main()
