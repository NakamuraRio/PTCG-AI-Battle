#!/usr/bin/env python
"""REV8-T8/T9: v1.1（係数の元になる量＋係数種別＋履歴＋ベンチ拡張）の学習・ablation・転移再判定。

prereg は `results/prereg/reading_threat_v1.yaml`（LOCKED）を**変更せず**そのまま使う。
転移基準: AUC ≥ corpus_test−0.07 かつ ECE ≤ 0.08（全9体で判定＝事前規定）。

T8: 特徴群ごとの ablation。v1(93列) を基準に、群を1つずつ足した効果と、
    v1.1 全部から群を1つずつ抜いた効果（leave-one-out）を両方測る。
    崩壊していた対面（mega_abomasnow / bc_archaludon）の改善を必ず個別に見る。
T9: v1.1 で全9体の転移テストをやり直す。
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from ptcg_rl.board_reading.threat_features import V11_GROUPS
from train_threat_model import assemble, corpus_split, ece

BC5 = ("bc_archaludon", "bc_dudunsparce", "bc_marnies_grimmsnarl",
       "bc_mega_kangaskhan", "bc_rockets_mewtwo")


def group_masks(names: list[str]) -> dict[str, np.ndarray]:
    """特徴名 -> 群ごとの bool マスク。v1 由来はどの群にも属さない。"""
    out = {}
    claimed = np.zeros(len(names), dtype=bool)
    for g, pred in V11_GROUPS.items():
        m = np.asarray([bool(pred(n)) for n in names])
        out[g] = m
        claimed |= m
    out["v1_base"] = ~claimed
    return out


def fit(X, y, seed=42, max_iter=300):
    clf = HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        random_state=seed)
    clf.fit(X, y)
    return clf


def evaluate(clf, X, y):
    if len(set(y.tolist())) < 2:
        return {"n": int(len(y)), "auc": None, "ece": None}
    p = clf.predict_proba(X)[:, 1]
    e, _ = ece(y, p)
    return {"n": int(len(y)), "base": round(float(y.mean()), 4),
            "auc": round(float(roc_auc_score(y, p)), 4), "ece": round(e, 4),
            "mean_pred": round(float(p.mean()), 4),
            "calib_gap": round(float(y.mean() - p.mean()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(_REPO / "results/board_reading/threat_v11.json"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()

    Xc, yc, ydc, mc, names = assemble("corpus")
    sp = corpus_split(mc)
    tr, va, te = sp == "train", sp == "val", sp == "test"
    gm = group_masks(names)
    print(f"[v11] corpus stay n={len(yc)} train={int(tr.sum())} "
          f"test={int(te.sum())} 特徴={len(names)}列", flush=True)
    for g, m in gm.items():
        print(f"      {g:<18}{int(m.sum()):>4}列", flush=True)

    Xb, yb, _, mb, _ = assemble("battery")
    opp = np.asarray([x["key"].rsplit("_", 2)[0] for x in mb])
    Xp, yp, _, _, _ = assemble("prod")

    report: dict = {"n_features": len(names),
                    "groups": {g: int(m.sum()) for g, m in gm.items()},
                    "prereg": "reading_threat_v1.yaml (LOCKED・変更なし)"}

    # ---------- 本命: v1.1 全特徴 ----------
    clf_full = fit(Xc[tr], yc[tr], args.seed)
    full = {
        "corpus_test": evaluate(clf_full, Xc[te], yc[te]),
        "battery": evaluate(clf_full, Xb, yb),
        "prod": evaluate(clf_full, Xp, yp),
        "battery_BC5": evaluate(clf_full, Xb[np.isin(opp, BC5)],
                                yb[np.isin(opp, BC5)]),
        "battery_official4": evaluate(clf_full, Xb[~np.isin(opp, BC5)],
                                      yb[~np.isin(opp, BC5)]),
        "per_opponent": {},
    }
    for o in sorted(set(opp.tolist())):
        m = opp == o
        if m.sum() >= 200:
            full["per_opponent"][o] = evaluate(clf_full, Xb[m], yb[m])
    report["v11_full"] = full

    # 転移判定（prereg そのまま・全9体）
    floor = round(full["corpus_test"]["auc"] - 0.07, 4)
    p_val = clf_full.predict_proba(Xc[va])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_val, yc[va])
    verdict = {}
    for src, (Xs, ys) in (("battery", (Xb, yb)), ("prod", (Xp, yp))):
        raw = clf_full.predict_proba(Xs)[:, 1]
        e_raw, _ = ece(ys, raw)
        e_iso, _ = ece(ys, iso.predict(raw))
        auc = float(roc_auc_score(ys, raw))
        verdict[src] = {
            "auc": round(auc, 4), "auc_floor": floor,
            "auc_pass": bool(auc >= floor),
            "ece_raw": round(e_raw, 4), "ece_iso": round(e_iso, 4),
            "ece_best": round(min(e_raw, e_iso), 4),
            "ece_pass": bool(min(e_raw, e_iso) <= 0.08),
            "pass": bool(auc >= floor and min(e_raw, e_iso) <= 0.08),
        }
    report["T9_transfer_verdict"] = verdict
    report["T9_transfer_pass_all"] = all(v["pass"] for v in verdict.values())
    print(f"[v11] corpus_test AUC={full['corpus_test']['auc']} "
          f"ECE={full['corpus_test']['ece']}", flush=True)
    for s, v in verdict.items():
        print(f"[T9] {s}: AUC={v['auc']} (床{floor}) ECE={v['ece_best']} "
              f"→ {'PASS' if v['pass'] else 'FAIL'}", flush=True)

    # ---------- ablation ----------
    if not args.skip_ablation:
        abl: dict = {"add_one": {}, "leave_one_out": {}}
        base_m = gm["v1_base"]
        clf_base = fit(Xc[tr][:, base_m], yc[tr], args.seed)
        abl["v1_base_only"] = {
            "corpus_test": evaluate(clf_base, Xc[te][:, base_m], yc[te]),
            "battery": evaluate(clf_base, Xb[:, base_m], yb),
            "mega_abomasnow": evaluate(
                clf_base, Xb[opp == "mega_abomasnow"][:, base_m],
                yb[opp == "mega_abomasnow"]),
            "bc_archaludon": evaluate(
                clf_base, Xb[opp == "bc_archaludon"][:, base_m],
                yb[opp == "bc_archaludon"]),
        }
        print(f"[abl] v1_base only: corpus AUC="
              f"{abl['v1_base_only']['corpus_test']['auc']}", flush=True)
        for g in V11_GROUPS:
            m_add = base_m | gm[g]
            c = fit(Xc[tr][:, m_add], yc[tr], args.seed)
            abl["add_one"][g] = {
                "n_cols": int(m_add.sum()),
                "corpus_test": evaluate(c, Xc[te][:, m_add], yc[te]),
                "battery": evaluate(c, Xb[:, m_add], yb),
                "mega_abomasnow": evaluate(
                    c, Xb[opp == "mega_abomasnow"][:, m_add],
                    yb[opp == "mega_abomasnow"]),
                "bc_archaludon": evaluate(
                    c, Xb[opp == "bc_archaludon"][:, m_add],
                    yb[opp == "bc_archaludon"]),
            }
            print(f"[abl] +{g}: corpus AUC="
                  f"{abl['add_one'][g]['corpus_test']['auc']} "
                  f"battery AUC={abl['add_one'][g]['battery']['auc']} "
                  f"abomasnow AUC={abl['add_one'][g]['mega_abomasnow']['auc']}",
                  flush=True)
            m_out = np.ones(len(names), dtype=bool) & ~gm[g]
            c2 = fit(Xc[tr][:, m_out], yc[tr], args.seed)
            abl["leave_one_out"][g] = {
                "corpus_test": evaluate(c2, Xc[te][:, m_out], yc[te]),
                "battery": evaluate(c2, Xb[:, m_out], yb),
            }
        report["ablation"] = abl

    # 崩壊対面の改善（v1 実績との比較を明示）
    report["collapse_recovery"] = {
        "mega_abomasnow": {"v1_auc": 0.677, "v1_ece": 0.379,
                           "v11": full["per_opponent"].get("mega_abomasnow")},
        "bc_archaludon": {"v1_auc": 0.770, "v1_ece": 0.202,
                          "v11": full["per_opponent"].get("bc_archaludon")},
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    import joblib
    mdl = _REPO / "decks/HydrapplePathA/models/threat_predictor"
    joblib.dump({"clf": clf_full, "iso": iso, "names": names,
                 "version": "v1.1", "prereg": "reading_threat_v1 (LOCKED)"},
                mdl / "threat_v11.joblib")
    print(f"[v11] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
