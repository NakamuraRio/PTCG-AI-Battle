#!/usr/bin/env python
"""REV5-T4: battery を出自別サブグループに分けた**事後**再判定（再学習なし）。

裁定（orders/C3.md Q-C3-002・2026-08-11）:
  既存の battery 予測を BC 5体 / 公式サンプル系4体 に分けて AUC・ECE を正式計算し、
  prereg の転移基準（AUC ≥ corpus_test−0.07 かつ ECE ≤ 0.08）に照らす。

**手続き上の位置づけ（重要）**: これは prereg 確定後の事後サブグループ分析であり、
LOCK した転移テスト（全9体）は不合格のままである。本スクリプトの出力に
「転移テスト合格」と書いてはならない。学習・分割・モデルには一切触れない
（評価の切り口だけを変える）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from train_threat_model import assemble, ece, tradeoff

BC5 = ("bc_archaludon", "bc_dudunsparce", "bc_marnies_grimmsnarl",
       "bc_mega_kangaskhan", "bc_rockets_mewtwo")
OFFICIAL4 = ("mega_lucario", "ionos", "dragapult", "mega_abomasnow")


def boot_ci(y: np.ndarray, p: np.ndarray, fn, n_boot: int = 500,
            seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(set(y[idx].tolist())) < 2:
            continue
        vals.append(fn(y[idx], p[idx]))
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def block(y: np.ndarray, p: np.ndarray, label: str) -> dict:
    auc = float(roc_auc_score(y, p))
    e, rel = ece(y, p)
    auc_lo, auc_hi = boot_ci(y, p, lambda a, b: roc_auc_score(a, b))
    ece_lo, ece_hi = boot_ci(y, p, lambda a, b: ece(a, b)[0])
    return {
        "group": label, "n": int(len(y)), "base_rate": round(float(y.mean()), 4),
        "auc": round(auc, 4), "auc_ci95": [round(auc_lo, 4), round(auc_hi, 4)],
        "ece": round(e, 4), "ece_ci95": [round(ece_lo, 4), round(ece_hi, 4)],
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "mean_pred": round(float(p.mean()), 4),
        "calib_gap": round(float(y.mean() - p.mean()), 4),
        "reliability": rel,
    }


def main() -> None:
    m = joblib.load(_REPO / "decks/HydrapplePathA/models/threat_predictor/threat_v1.joblib")
    clf, iso, names = m["clf"], m["iso"], m["names"]
    base = json.loads((_REPO / "results/board_reading/threat_predictor.json").read_text())
    auc_corpus = base["corpus_test"]["auc"]
    floor = round(auc_corpus - 0.07, 4)

    X, y, yd, meta, _ = assemble("battery")
    p_raw = clf.predict_proba(X)[:, 1]
    p_iso = iso.predict(p_raw)
    opp = np.array([mm["key"].rsplit("_", 2)[0] for mm in meta])

    out: dict = {
        "procedural_note": (
            "prereg 確定後の**事後サブグループ分析**。LOCKした全9体の転移テストは"
            "不合格のまま。本結果をもって『転移テスト合格』と書いてはならない。"
            "独立の傍証は prod（本番実データ・事後選択ではない）。"),
        "prereg_floor_auc": floor, "prereg_max_ece": 0.08,
        "corpus_test_auc": round(auc_corpus, 4),
        "groups": {},
    }
    for label, members in (("bc5_実メタ由来", BC5), ("official4_公式サンプル系", OFFICIAL4)):
        msk = np.isin(opp, members)
        b_raw = block(y[msk], p_raw[msk], label)
        b_iso = block(y[msk], p_iso[msk], label + "+isotonic(corpus val)")
        ece_best = min(b_raw["ece"], b_iso["ece"])
        b_raw["verdict"] = {
            "auc_pass": bool(b_raw["auc"] >= floor),
            "auc_ci_lower_pass": bool(b_raw["auc_ci95"][0] >= floor),
            "ece_best": ece_best,
            "ece_pass": bool(ece_best <= 0.08),
            "both_pass": bool(b_raw["auc"] >= floor and ece_best <= 0.08),
        }
        b_raw["isotonic"] = {k: b_iso[k] for k in ("auc", "ece", "ece_ci95")}
        b_raw["members"] = list(members)
        b_raw["decision_tradeoff"] = tradeoff(y[msk], p_raw[msk])
        # 束縛（最悪ケース代理）との比較
        i_wd = names.index("would_die_now")
        pred = X[msk][:, i_wd] > 0.5
        yy = y[msk]
        tp = int((pred & (yy == 1)).sum()); fp = int((pred & (yy == 0)).sum())
        fn_ = int(((~pred) & (yy == 1)).sum()); tn = int(((~pred) & (yy == 0)).sum())
        b_raw["bound_would_die_now"] = {
            "miss_rate": round(fn_ / max(tp + fn_, 1), 4),
            "false_alarm_rate": round(fp / max(fp + tn, 1), 4),
            "alarm_rate": round((tp + fp) / max(len(yy), 1), 4)}
        out["groups"][label] = b_raw
        v = b_raw["verdict"]
        print(f"[T4] {label}: n={b_raw['n']} base={b_raw['base_rate']:.3f} "
              f"AUC={b_raw['auc']:.4f} CI[{b_raw['auc_ci95'][0]:.4f},{b_raw['auc_ci95'][1]:.4f}] "
              f"(床{floor}) ECE={b_raw['ece']:.4f} "
              f"CI[{b_raw['ece_ci95'][0]:.4f},{b_raw['ece_ci95'][1]:.4f}] "
              f"iso={b_raw['isotonic']['ece']:.4f} → "
              f"{'基準充足' if v['both_pass'] else '基準未達'}", flush=True)

    # 対面別（既報の再掲・CI付き）
    out["per_opponent"] = {}
    for o in sorted(set(opp.tolist())):
        msk = opp == o
        if msk.sum() < 200:
            continue
        b = block(y[msk], p_raw[msk], o)
        b.pop("reliability")
        out["per_opponent"][o] = b

    path = _REPO / "results/board_reading/threat_subgroups.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"[T4] -> {path}", flush=True)


if __name__ == "__main__":
    main()
