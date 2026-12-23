#!/usr/bin/env python
"""REV5-T2/T3: 次ターン被ダメ/KO予測モデルの学習と検証。

prereg: results/prereg/reading_threat_v1.yaml（LOCKED 2026-08-11）

主ラベル: ko_at_t を **switched_out=False（stay部分集団）** で学習・評価
  （逃げ信号の使用場面＝「逃げなかったらどうなるか」。逃げた個体の実現値は介入で汚染される）
副ラベル: dmg_at_t 回帰（同部分集団）

検証の順序（この順序が本質・フェーズ2の転移失敗の教訓）:
  1. corpus held-out: AUC / ECE / 信頼度図
  2. **転移テスト（採用条件）**: battery(自ロールアウト900試合)・prod(本番50試合)で
     コーパス学習のまま測る。破れたら採用不可（D11 として停止・報告）
  3. 意思決定比較: θ掃引の誤警報/見逃し vs 最悪ケース束縛（would_die_now 系）
  4. 選択バイアス自己診断（親の追加要求・REV5）: 逃げた盤面 vs stay盤面の P(KO) 分布

分割はフェーズ1コーパスと**同一の試合単位hash**を再利用（リーク遮断の継承）。
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")

import argparse
import gzip
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from build_reading_pretrain import split_of  # noqa: E402  フェーズ1と同一分割

LAB_DIR = _REPO / "data/board_reading/threat_labels"
OUT_DIR = _REPO / "results/board_reading"


# --------------------------------------------------------------- データ

def load_source(name: str) -> tuple[np.ndarray, dict, list[str], list[str]]:
    d = np.load(LAB_DIR / f"{name}_X.npz", allow_pickle=True)
    keys, X, names = list(d["keys"]), d["X"], [str(s) for s in d["names"]]
    lab: dict[str, dict] = {}
    for line in gzip.open(LAB_DIR / f"{name}.jsonl.gz", "rt"):
        r = json.loads(line)
        k = (f"{r['game_key']}:{r['pos']}" if "game_key" in r
             else f"{r['game_id']}:{r['side']}:{r['main_index']}")
        lab[k] = r
    return X, lab, keys, names


def assemble(name: str, stay_only: bool = True):
    """(X, y_ko, y_dmg, meta) をラベル付き・(任意で)stay部分集団に絞って返す。"""
    X, lab, keys, names = load_source(name)
    idx, ys, yd, meta = [], [], [], []
    for i, k in enumerate(keys):
        r = lab.get(k)
        if not r or not r.get("has_next_opp_turn"):
            continue
        if stay_only and r.get("switched_out"):
            continue
        idx.append(i)
        ys.append(1 if r["ko_at_t"] else 0)
        yd.append(float(r["dmg_at_t"]))
        meta.append({"key": k, "turn": r.get("turn", 0),
                     "switched_out": bool(r.get("switched_out")),
                     "hp": r.get("active_hp_at_t")})
    return (X[idx], np.asarray(ys), np.asarray(yd, dtype=np.float32),
            meta, names)


def _palsystem_ids() -> set[int]:
    """palsystem（LB7位同型）の episode_id 集合。フェーズ1で全量 test 隔離した取り置き。"""
    d = _REPO / "data/episodes/pokemon-tcg-ai-battle/_palsystem_stage"
    return {int(p.stem) for p in d.glob("*.json") if p.stem.isdigit()}


def corpus_split(meta: list[dict]) -> np.ndarray:
    """フェーズ1と同一の試合単位hash分割（'train'/'val'/'test'/'test_palsystem'）。

    palsystem を is_palsystem=False で呼ぶと隔離が壊れて train に混ざるので、
    ID集合で明示的に判定する（フェーズ1 manifest の分割と厳密に一致させる）。
    """
    pal = _palsystem_ids()
    return np.asarray([
        split_of(gid, gid in pal, 5, 5)
        for gid in (int(m["key"].split(":")[0]) for m in meta)
    ])


# --------------------------------------------------------------- 指標

def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[float, list]:
    """Expected Calibration Error（等幅ビン）と信頼度図の行を返す。"""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total, rows = 0.0, []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p < hi if b < n_bins - 1 else p <= hi)
        n = int(m.sum())
        if n == 0:
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": 0,
                         "pred": None, "obs": None})
            continue
        pred, obs = float(p[m].mean()), float(y[m].mean())
        total += n * abs(pred - obs)
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": n,
                     "pred": round(pred, 4), "obs": round(obs, 4)})
    return total / max(len(y), 1), rows


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def eval_block(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "n": int(len(y)), "base_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else None,
        "ece": round(ece(y, p)[0], 4), "brier": round(brier(y, p), 4),
        "reliability": ece(y, p)[1],
    }


def tradeoff(y: np.ndarray, p: np.ndarray, thresholds=None) -> list[dict]:
    """θ掃引の誤警報率/見逃し率（意思決定比較用）。"""
    thresholds = thresholds if thresholds is not None else np.arange(0.1, 0.95, 0.1)
    out = []
    for th in thresholds:
        pred = p >= th
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int(((~pred) & (y == 1)).sum())
        tn = int(((~pred) & (y == 0)).sum())
        out.append({
            "theta": round(float(th), 2), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "miss_rate": round(fn / max(tp + fn, 1), 4),      # 見逃し率（KOを安全と誤判定）
            "false_alarm_rate": round(fp / max(fp + tn, 1), 4),  # 誤警報率（安全をKOと誤判定）
            "precision": round(tp / max(tp + fp, 1), 4),
            "alarm_rate": round((tp + fp) / max(len(y), 1), 4),
        })
    return out


# --------------------------------------------------------------- 実行

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--learning-rate", type=float, default=0.08)
    ap.add_argument("--max-leaf-nodes", type=int, default=31)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(OUT_DIR / "threat_predictor.json"))
    args = ap.parse_args()

    report: dict = {"prereg": "results/prereg/reading_threat_v1.yaml (LOCKED)",
                    "params": vars(args)}

    # ---- コーパス（学習）----
    Xc, yc, ydc, mc, names = assemble("corpus")
    split = corpus_split(mc)
    tr = split == "train"
    va = split == "val"
    te = split == "test"
    pal = split == "test_palsystem"
    print(f"[threat] corpus stay部分集団 n={len(yc)} "
          f"train={int(tr.sum())} val={int(va.sum())} test={int(te.sum())} "
          f"pal={int(pal.sum())} KO率={yc.mean():.3f}", flush=True)
    report["corpus"] = {
        "n_stay": int(len(yc)), "n_train": int(tr.sum()), "n_val": int(va.sum()),
        "n_test": int(te.sum()), "n_test_palsystem": int(pal.sum()),
        "ko_rate": round(float(yc.mean()), 4), "n_features": len(names),
    }

    clf = HistGradientBoostingClassifier(
        max_iter=args.max_iter, learning_rate=args.learning_rate,
        max_leaf_nodes=args.max_leaf_nodes, l2_regularization=args.l2,
        early_stopping=True, validation_fraction=0.1, random_state=args.seed)
    clf.fit(Xc[tr], yc[tr])
    reg = HistGradientBoostingRegressor(
        max_iter=args.max_iter, learning_rate=args.learning_rate,
        max_leaf_nodes=args.max_leaf_nodes, l2_regularization=args.l2,
        early_stopping=True, validation_fraction=0.1, random_state=args.seed)
    reg.fit(Xc[tr], ydc[tr])
    print(f"[threat] 学習完了 iter={clf.n_iter_} (reg {reg.n_iter_})", flush=True)

    # ---- 1. コーパス内較正 ----
    p_val = clf.predict_proba(Xc[va])[:, 1]
    p_test = clf.predict_proba(Xc[te])[:, 1]
    report["corpus_val"] = eval_block(yc[va], p_val)
    report["corpus_test"] = eval_block(yc[te], p_test)
    report["corpus_test_palsystem"] = eval_block(yc[pal], clf.predict_proba(Xc[pal])[:, 1])
    dmg_pred = reg.predict(Xc[te])
    report["corpus_test_dmg"] = {
        "mae": round(float(np.abs(dmg_pred - ydc[te]).mean()), 2),
        "rmse": round(float(np.sqrt(((dmg_pred - ydc[te]) ** 2).mean())), 2),
        "mean_true": round(float(ydc[te].mean()), 2),
        "mae_baseline_mean": round(
            float(np.abs(ydc[tr].mean() - ydc[te]).mean()), 2),
    }
    # ターン帯別 AUC（prereg の予測: 中終盤の方が高いはず）
    turns = np.asarray([m["turn"] for m in mc])[te]
    band = {"T1-3": turns <= 3, "T4-8": (turns > 3) & (turns <= 8), "T9+": turns > 8}
    report["corpus_test_by_turn"] = {
        k: eval_block(yc[te][m], p_test[m]) for k, m in band.items()
        if m.sum() > 50 and len(set(yc[te][m].tolist())) > 1
    }

    # isotonic 再較正器は **corpus val のみ** で学習（転移先での再学習は禁止・prereg）
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_val, yc[va])

    # ---- 2. 転移テスト（採用条件）----
    report["transfer"] = {}
    transfer_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for src in ("battery", "prod"):
        Xs, ys, yds, ms, _ = assemble(src)
        transfer_data[src] = (Xs, ys)
        ps = clf.predict_proba(Xs)[:, 1]
        blk = eval_block(ys, ps)
        blk_iso = eval_block(ys, iso.predict(ps))
        dp = reg.predict(Xs)
        blk["dmg_mae"] = round(float(np.abs(dp - yds).mean()), 2)
        report["transfer"][src] = {"raw": blk, "isotonic_corpusval": blk_iso}
        print(f"[threat] 転移 {src}: n={blk['n']} base={blk['base_rate']:.3f} "
              f"AUC={blk['auc']:.4f} ECE={blk['ece']:.4f} "
              f"(iso ECE={blk_iso['ece']:.4f})", flush=True)

    # 合格判定（prereg の基準をそのまま機械判定）
    auc_c = report["corpus_test"]["auc"]
    verdict = {}
    for src, blk in report["transfer"].items():
        best_ece = min(blk["raw"]["ece"], blk["isotonic_corpusval"]["ece"])
        verdict[src] = {
            "auc": blk["raw"]["auc"], "auc_floor": round(auc_c - 0.07, 4),
            "auc_pass": blk["raw"]["auc"] >= auc_c - 0.07,
            "ece_best": best_ece, "ece_pass": best_ece <= 0.08,
            "pass": bool(blk["raw"]["auc"] >= auc_c - 0.07 and best_ece <= 0.08),
        }
    report["transfer_verdict"] = verdict
    report["transfer_pass_all"] = all(v["pass"] for v in verdict.values())
    report["corpus_prereg_pass"] = bool(
        auc_c >= 0.80 and report["corpus_test"]["ece"] <= 0.05)

    # ---- 3. 意思決定比較（vs 最悪ケース束縛の代理）----
    i_wd = names.index("would_die_now")
    i_wdw = names.index("would_die_now_weak")
    i_g1 = names.index("opp_act_max_dmg_gap1")
    i_hp = names.index("my_act_hp")
    report["decision_comparison"] = {}
    for src, (Xs, ys) in {"corpus_test": (Xc[te], yc[te]), **transfer_data}.items():
        ps = clf.predict_proba(Xs)[:, 1]

        def bound_stats(pred: np.ndarray) -> dict:
            tp = int((pred & (ys == 1)).sum()); fp = int((pred & (ys == 0)).sum())
            fn = int(((~pred) & (ys == 1)).sum()); tn = int(((~pred) & (ys == 0)).sum())
            return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "miss_rate": round(fn / max(tp + fn, 1), 4),
                    "false_alarm_rate": round(fp / max(fp + tn, 1), 4),
                    "alarm_rate": round((tp + fp) / max(len(ys), 1), 4)}
        gap1_die = np.nan_to_num(Xs[:, i_g1], nan=-1.0) >= np.nan_to_num(
            Xs[:, i_hp], nan=1e9)
        report["decision_comparison"][src] = {
            "model_sweep": tradeoff(ys, ps),
            "bound_would_die_now": bound_stats(Xs[:, i_wd] > 0.5),
            "bound_would_die_now_weak": bound_stats(Xs[:, i_wdw] > 0.5),
            "bound_gap1_optimistic": bound_stats(gap1_die),
        }

    # ---- 4. 選択バイアス自己診断（親の追加要求）----
    diag = {}
    for src in ("corpus", "battery", "prod"):
        Xa, ya, _yd, ma, _ = assemble(src, stay_only=False)
        pa = clf.predict_proba(Xa)[:, 1]
        sw = np.asarray([m["switched_out"] for m in ma])
        if sw.sum() < 30 or (~sw).sum() < 30:
            continue
        from scipy.stats import mannwhitneyu
        u, pv = mannwhitneyu(pa[sw], pa[~sw], alternative="greater")
        diag[src] = {
            "n_switched": int(sw.sum()), "n_stay": int((~sw).sum()),
            "mean_p_switched": round(float(pa[sw].mean()), 4),
            "mean_p_stay": round(float(pa[~sw].mean()), 4),
            "median_p_switched": round(float(np.median(pa[sw])), 4),
            "median_p_stay": round(float(np.median(pa[~sw])), 4),
            "mannwhitney_u": float(u), "p_value_greater": float(pv),
            "direction_ok": bool(pa[sw].mean() > pa[~sw].mean()),
        }
        print(f"[threat] 選択バイアス診断 {src}: P(KO) 逃げた={diag[src]['mean_p_switched']:.3f} "
              f"stay={diag[src]['mean_p_stay']:.3f} "
              f"{'OK' if diag[src]['direction_ok'] else '**逆転**'} "
              f"(p={pv:.2e})", flush=True)
    report["selection_bias_check"] = diag
    report["selection_bias_ok"] = all(v["direction_ok"] for v in diag.values())

    # ---- 5. 特徴重要度（ユーザー必須要件の妥当性検証）----
    # 「エネ充足の準備状態ベクトルを入れよ」がD22の必須要件。実際に効いているかを
    # permutation importance（AUC低下量）で確認し、群別（準備状態/束縛/HP/大勢）に集計する。
    from sklearn.inspection import permutation_importance
    rng = np.random.default_rng(args.seed)
    sub = rng.choice(int(te.sum()), size=min(8000, int(te.sum())), replace=False)
    Xs_imp, ys_imp = Xc[te][sub], yc[te][sub]
    pi = permutation_importance(clf, Xs_imp, ys_imp, scoring="roc_auc",
                                n_repeats=3, random_state=args.seed, n_jobs=4)
    order = np.argsort(-pi.importances_mean)
    report["feature_importance_top20"] = [
        {"feature": names[i], "auc_drop": round(float(pi.importances_mean[i]), 5),
         "std": round(float(pi.importances_std[i]), 5)} for i in order[:20]
    ]

    def group_of(n: str) -> str:
        if "_gap" in n or "_usable" in n or "n_energy" in n or "min_gap" in n:
            return "energy_readiness(必須要件)"
        if n.startswith("margin_") or n.startswith("would_die"):
            return "bound_derived"
        if "max_dmg" in n:
            return "damage_capability"
        if n.startswith("my_act_") or n.startswith("my_"):
            return "self_state"
        if n.startswith("opp_"):
            return "opponent_board"
        return "game_state"
    groups: dict[str, float] = {}
    for i, n in enumerate(names):
        groups[group_of(n)] = groups.get(group_of(n), 0.0) + float(pi.importances_mean[i])
    report["feature_importance_by_group"] = {
        k: round(v, 5) for k, v in sorted(groups.items(), key=lambda t: -t[1])}
    print("[threat] 重要度(群): " + " / ".join(
        f"{k}={v:.4f}" for k, v in report["feature_importance_by_group"].items()),
        flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    import joblib
    mdl_dir = _REPO / "decks/HydrapplePathA/models/threat_predictor"
    mdl_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"clf": clf, "reg": reg, "iso": iso, "names": names,
                 "prereg": "reading_threat_v1 (LOCKED)"},
                mdl_dir / "threat_v1.joblib")
    print(f"[threat] corpus_test AUC={auc_c:.4f} ECE={report['corpus_test']['ece']:.4f} "
          f"| 転移合格={report['transfer_pass_all']} "
          f"| 選択バイアスOK={report['selection_bias_ok']} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
