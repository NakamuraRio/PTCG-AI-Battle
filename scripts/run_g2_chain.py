#!/usr/bin/env python
"""G2 全工程チェーン（C5・D17）— 1本のスクリプトに束ねて setsid で走らせる。

再エンコード → 学習掃引 → best選定 → 同一腕対照 → 8,100ペア評価 →
分岐/反転抽出 → results/board_reading/g2_report.{md,json}

**セッション断に耐えることが要件**なので、各段は成果物を書いたら次へ進み、
既に成果物があれば飛ばす（再開可能）。進捗は逐次 flush してログへ。

起動（必ずこの形で）:
  OMP_NUM_THREADS=1 setsid nohup .venv/bin/python scripts/run_g2_chain.py \
      --run-tag c5-g2-<時刻> > decks/HydrapplePathA/logs/reading_C5_g2.log 2>&1 &

`--run-tag` は他者のパターンkillが構造的に命中しないようにするための固有マーカー
（分裂フォークの停止操作に巻き込まれて診断走を1本失った実績があるため）。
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
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
if str(_REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO / "scripts"))

OUT = _REPO / "decks/HydrapplePathA/models/g2"
RES = _REPO / "results/board_reading"
LABELS = "data/board_reading/rollout_labels/v1"
TRUNK = "decks/HydrapplePathA/models/reading_pretrain/reading_pretrain_best.pt"
RB = "HydrapplePathA/rulebase"
BATTERY = "results/seed_battery_v1.json"

# 掃引（prereg の best_selection 規約に対応）。tie_break_eps は全設定 1.0 固定
SWEEP = [("b05_l10", 0.05, 0.1), ("b02_l10", 0.02, 0.1), ("b05_l30", 0.05, 0.3)]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], env_extra: dict | None = None) -> int:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env.update(env_extra or {})
    log("RUN " + " ".join(cmd[:6]) + " ...")
    return subprocess.call(cmd, cwd=str(_REPO), env=env)


# ---------------------------------------------------------------- 段1: 土台

def stage_base(device: str) -> Path:
    import torch
    from train_delta_rollout import build_residual_base

    from ptcg_rl.board_reading.layer3.dataset import (check_teacher_identity,
                                                      load_records)
    base = OUT / "base_delta0.pt"
    ident_p = RES / "g2_identity.json"
    net, _ = build_residual_base(TRUNK, "cpu")
    if not base.exists():
        torch.save(net.checkpoint(note="G2 before-arm: residual base delta=0 (v3.5)"), base)
        log(f"土台を保存: {base}")
    if not ident_p.exists():
        recs = load_records([LABELS])
        log(f"Δ=0 一致検査（全数 {len(recs)}件）…")
        r = check_teacher_identity(net, recs, "cpu")
        ident_p.write_text(json.dumps(r, ensure_ascii=False, indent=1))
        log(f"Δ=0 一致検査: {r['n']}件中 不一致 {r['mismatch']}")
        if r["mismatch"]:
            raise SystemExit("土台が教師と一致しない。以降は全て無効なので中止する")
    return base


# ---------------------------------------------------------------- 段2: 学習

def stage_train(device: str, epochs: int) -> None:
    for name, beta, lam in SWEEP:
        d = OUT / f"sweep_{name}"
        if (d / "train_report.json").exists():
            log(f"掃引 {name}: 既存をスキップ")
            continue
        rc = run([".venv/bin/python", "scripts/train_delta_rollout.py",
                  "--data", LABELS, "--trunk", TRUNK, "--device", device,
                  "--epochs", str(epochs), "--batch-size", "64", "--lr", "1e-4",
                  "--beta", str(beta), "--l2-weight", str(lam),
                  "--tie-break-eps", "1.0",
                  "--holdout", "",                 # ホールドアウト廃止（全データ学習）
                  "--gain-train-n", "3000",        # 選定用の in-sample 回収（3設定の順位付けに十分）
                  "--out", str(d / "delta.pt")])
        if rc != 0:
            log(f"掃引 {name}: 失敗 rc={rc}（続行）")


def stage_select() -> tuple[str, Path, dict]:
    """prereg の規約: in-sample greedy gain 最大。ただし tie_other 逸脱 <1% を満たすもの。"""
    rows = []
    for name, beta, lam in SWEEP:
        p = OUT / f"sweep_{name}" / "train_report.json"
        if not p.exists():
            continue
        r = json.load(open(p))
        h = r["history"][-1]
        tr = h.get("train_sample", {})
        bc = tr.get("by_class", {}) or h.get("holdout", {}).get("by_class", {}) or {}
        tie = (bc.get("tie_other") or {}).get("deviation_rate", 1.0)
        rows.append({"name": name, "beta": beta, "l2": lam,
                     "in_sample_gain": tr.get("mean_gain"),
                     "ci95": tr.get("ci95"),
                     "deviation_rate": tr.get("deviation_rate"),
                     "tie_other_deviation": tie,
                     "off_candidate_rate": tr.get("off_candidate_rate"),
                     "ckpt": str(OUT / f"sweep_{name}" / "delta.pt")})
    ok = [r for r in rows if (r["tie_other_deviation"] is not None
                              and r["tie_other_deviation"] < 0.01
                              and r["in_sample_gain"] is not None)]
    pool = ok or [r for r in rows if r["in_sample_gain"] is not None]
    if not pool:
        raise SystemExit("選定できる学習結果が無い")
    best = max(pool, key=lambda r: r["in_sample_gain"])
    (RES / "g2_sweep.json").write_text(json.dumps(
        {"sweep": rows, "guard_passed": [r["name"] for r in ok],
         "best": best["name"],
         "rule": "in-sample greedy gain 最大（tie_other逸脱<1%を満たすものに限る）"},
        ensure_ascii=False, indent=1))
    log(f"best={best['name']} in-sample gain={best['in_sample_gain']:+.5f} "
        f"tie_other逸脱={best['tie_other_deviation']:.4f}")
    return best["name"], Path(best["ckpt"]), {"sweep": rows, "best": best}


# ---------------------------------------------------------------- 段3: 対戦

def _arm(ckpt: Path) -> str:
    return f"res:{ckpt}@{RB}"


def stage_control(base: Path, workers: int) -> None:
    """同一腕対照: before vs before で不一致ペアが0であること（決定論の担保）。"""
    out = RES / "g2_control_identical.json"
    if out.exists():
        log("同一腕対照: 既存をスキップ")
        return
    run([".venv/bin/python", "scripts/paired_eval.py",
         "--arm-a", _arm(base), "--label-a", "before",
         "--arm-b", _arm(base), "--label-b", "before2",
         "--deck-csv", "decks/HydrapplePathA/deck.csv",
         "--deck-dir", "decks/HydrapplePathA",
         "--opponents", "@legacy9", "--pairs", "20", "--workers", str(workers),
         "--shard", "10", "--tag", "g2-identical-control", "--out", str(out)])
    if out.exists():
        m = json.load(open(out)).get("mcnemar", {})
        log(f"同一腕対照: 不一致ペア={m.get('discordant')} ρ={m.get('rho_pair_corr')}")


def stage_battle(base: Path, after: Path, workers: int) -> Path:
    out = RES / "g2_paired_8100.json"
    if out.exists():
        log("8,100ペア評価: 既存をスキップ")
        return out
    run([".venv/bin/python", "scripts/paired_eval.py",
         "--battery", BATTERY,
         "--arm-a", _arm(base), "--label-a", "before",
         "--arm-b", _arm(after), "--label-b", "after",
         "--deck-csv", "decks/HydrapplePathA/deck.csv",
         "--deck-dir", "decks/HydrapplePathA",
         "--workers", str(workers), "--shard", "25",
         "--tag", "g2-before-vs-after", "--out", str(out)])
    return out


# ---------------------------------------------------------------- 段4: 分岐

def stage_divergence(after: Path, pairs: int, workers: int) -> Path:
    out = RES / "g2_divergence.json"
    if out.exists():
        log("分岐抽出: 既存をスキップ")
        return out
    rc = run([".venv/bin/python", "scripts/g2_divergence.py",
              "--ckpt", str(after), "--pairs", str(pairs),
              "--workers", str(workers), "--out", str(out)])
    if rc != 0:
        log(f"分岐抽出: 失敗 rc={rc}（レポートは分岐なしで続行）")
    return out


# ---------------------------------------------------------------- 段5: 報告

def stage_report(sweep: dict, battle: Path, diverg: Path) -> None:
    rep: dict = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "prereg": "results/prereg/2026-08-11_layer3-g2-oracle-delta.yaml",
                 "sweep": sweep}
    ident = RES / "g2_identity.json"
    if ident.exists():
        rep["identity_check"] = json.load(open(ident))
    ctrl = RES / "g2_control_identical.json"
    if ctrl.exists():
        rep["identical_arm_control"] = json.load(open(ctrl)).get("mcnemar")
    if battle.exists():
        b = json.load(open(battle))
        rep["mcnemar_all"] = b.get("mcnemar")
        rep["per_arm"] = {k: {kk: v[kk] for kk in ("games", "wins", "winrate", "ci95")}
                          for k, v in b.get("per_arm", {}).items()}
        rep["mcnemar_per_opponent"] = b.get("mcnemar_per_opponent")
        # 反転試合（S4素材）と、ラベル汚染44試合を除いた再集計
        idx: dict = {}
        for g in b.get("games", []):
            idx.setdefault((g["opponent"], g["seed"], g["side"]), {})[g["arm"]] = g
        flipped, pairs_all, pairs_clean = [], [], []
        contaminated = set()
        for i in range(44):                      # ラベル生成に使った mega_lucario 44試合
            contaminated.add(("mega_lucario", 20260811 + i, i % 2))
        for key, d in sorted(idx.items()):
            if "before" not in d or "after" not in d:
                continue
            t = (d["before"]["win"], d["after"]["win"])
            pairs_all.append(t)
            if key not in contaminated:
                pairs_clean.append(t)
            if d["before"]["win"] != d["after"]["win"]:
                flipped.append({
                    "opponent": key[0], "seed": key[1], "side": key[2],
                    "direction": "win_gained" if d["after"]["win"] else "win_lost",
                    "turns_before": d["before"].get("turns"),
                    "turns_after": d["after"].get("turns")})
        sys.path.insert(0, str(_REPO / "scripts"))
        from paired_eval import mcnemar
        rep["mcnemar_all_recomputed"] = mcnemar(pairs_all) if pairs_all else None
        rep["mcnemar_excluding_label_games"] = mcnemar(pairs_clean) if pairs_clean else None
        rep["n_contaminated_pairs"] = len(pairs_all) - len(pairs_clean)
        rep["flipped_games"] = flipped
        rep["flipped_summary"] = {
            "n": len(flipped),
            "win_gained": sum(1 for f in flipped if f["direction"] == "win_gained"),
            "win_lost": sum(1 for f in flipped if f["direction"] == "win_lost")}
        (RES / "g2_flipped_games.json").write_text(json.dumps(
            {"note": "S4リプレイ検証用。勝敗が反転した試合のみ",
             "games": flipped}, ensure_ascii=False, indent=1))
    if diverg.exists():
        rep["divergence"] = json.load(open(diverg))
    (RES / "g2_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))

    # --- Markdown ---
    m = rep.get("mcnemar_all") or {}
    mc = rep.get("mcnemar_excluding_label_games") or {}
    dv = rep.get("divergence") or {}
    L = ["# G2 — オラクル特徴つきΔの実戦ペア評価", "",
         f"C5 / D17 / 生成 {rep['generated']}",
         f"事前登録: `{rep['prereg']}`（**主判定=ペア勝敗**・D17による上書き）", "",
         "## 主判定: 同一シードのペア対戦（@legacy9 8,100ペア）", ""]
    if m:
        L += [f"| | 値 |", "|---|---|",
              f"| before 勝率 | {100*m['winrate_A']:.2f}% |",
              f"| after 勝率 | {100*m['winrate_B']:.2f}% |",
              f"| **差 (after − before)** | **{100*m['diff_A_minus_B']*-1:+.2f}pt** |",
              f"| 不一致ペア | {m['discordant']} / {m['n_pairs']} |",
              f"| b(beforeのみ勝ち) / c(afterのみ勝ち) | {m['n10_A_only']} / {m['n01_B_only']} |",
              f"| p値 | {m['p_value']:.4g} ({m['method']}) |",
              f"| ペア相関 ρ | {m['rho_pair_corr']:+.3f} |",
              f"| 実効MDE(95%CI半幅) | ±{m['mde_ci95_paired_pt']:.2f}pt |", ""]
    if mc:
        L += [f"ラベル生成に使った mega_lucario {rep.get('n_contaminated_pairs',0)}試合を除いた再集計: "
              f"**{100*mc['diff_A_minus_B']*-1:+.2f}pt** "
              f"(b={mc['n10_A_only']} / c={mc['n01_B_only']} / p={mc['p_value']:.4g} / n={mc['n_pairs']})", ""]
    fs = rep.get("flipped_summary") or {}
    if fs:
        L += [f"**反転試合**: {fs['n']}件（after が勝ちを得た {fs['win_gained']} / "
              f"失った {fs['win_lost']}）。一覧は `g2_flipped_games.json`（S4リプレイ検証用）", ""]
    L += ["## 実装健全性（これが破れたら上の数字は無効）", ""]
    ic = rep.get("identity_check") or {}
    ctl = rep.get("identical_arm_control") or {}
    L += [f"- Δ=0 土台と教師の一致: **{ic.get('n')}件中 不一致 {ic.get('mismatch')}**",
          f"- 同一腕対照（before vs before）: 不一致ペア **{ctl.get('discordant')}** / ρ={ctl.get('rho_pair_corr')}"]
    if dv.get("tie_other_deviation_rate") is not None:
        L += [f"- tie_other 逸脱率: **{100*dv['tie_other_deviation_rate']:.2f}%**（ガード <1%）"]
    L += ["", "## 分岐（after が教師=before と違う手を打った所）", ""]
    if dv:
        L += [f"- **分岐試合率**: {100*dv.get('diverged_game_rate', 0):.1f}% "
              f"（{dv.get('diverged_games')} / {dv.get('games')}試合・最初の分岐で1カウント）",
              f"- 分岐決定率: {100*dv.get('diverged_decision_rate', 0):.2f}% "
              f"（{dv.get('diverged_decisions')} / {dv.get('decisions')}決定）", ""]
        if dv.get("by_context"):
            L += ["| 文脈 | 最初の分岐 | 全分岐 |", "|---|---|---|"]
            for k, v in sorted(dv["by_context"].items(), key=lambda x: -x[1]["all"]):
                L.append(f"| {k} | {v['first']} | {v['all']} |")
            L.append("")
        if dv.get("by_turn"):
            L += ["| ターン帯 | 最初の分岐 |", "|---|---|"]
            for k, v in dv["by_turn"].items():
                L.append(f"| {k} | {v} |")
            L.append("")
        cl = dv.get("certain_lethal") or {}
        if cl:
            L += ["## 確実リーサル（C1オラクル f4）の取得率", "",
                  f"- 機会（f4 が立った決定）: {cl.get('opportunities')}",
                  f"- 教師(before)が取った: {cl.get('teacher_taken')} "
                  f"（{100*cl.get('teacher_rate', 0):.1f}%）",
                  f"- after が取った: {cl.get('model_taken')} "
                  f"（{100*cl.get('model_rate', 0):.1f}%）", ""]
    L += ["## 掃引と best 選定", "",
          "| 設定 | β | λ | in-sample 回収 | 逸脱率 | tie_other逸脱 |",
          "|---|---|---|---|---|---|"]
    for r in sweep.get("sweep", []):
        g = r.get("in_sample_gain")
        L.append(f"| {r['name']}{' ★' if r['name']==sweep['best']['name'] else ''} | "
                 f"{r['beta']} | {r['l2']} | "
                 f"{(f'{g:+.5f}' if g is not None else '—')} | "
                 f"{r.get('deviation_rate')} | {r.get('tie_other_deviation')} |")
    L += ["", "※ 選定は **in-sample**（ホールドアウト廃止のため）。選定基準としては弱く、",
          "真の判定は上のペア対戦である旨は prereg に明記済み。", ""]
    (RES / "g2_report.md").write_text("\n".join(L))
    log(f"レポート書き出し: {RES/'g2_report.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-tag", default="c5-g2")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--diverg-pairs", type=int, default=100)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"=== G2 チェーン開始 tag={args.run_tag} ===")
    base = stage_base(args.device)
    stage_train(args.device, args.epochs)
    name, after, sweep = stage_select()
    stage_control(base, min(args.workers, 18))
    battle = stage_battle(base, after, args.workers)
    diverg = stage_divergence(after, args.diverg_pairs, min(args.workers, 18))
    stage_report(sweep, battle, diverg)
    log(f"=== G2 チェーン完了 {time.time()-t0:.0f}s ===")


if __name__ == "__main__":
    main()
