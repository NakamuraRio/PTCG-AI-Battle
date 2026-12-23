#!/usr/bin/env python
"""REV9-①: 反実仮想盤面（自分が交代した後）での P(KO) 評価と妥当性検証。

指令（orders/C3.md REV9・D27 / 所有者は D28 で C1 に一本化）:
  逃げ判断に必要なのは「stay の脅威」と「交代後の脅威」の**差分**である。
  反実仮想盤面の生成は **C1 の `tier2_lethal.obs_with_my_active` を import**（自作しない）。
  予測モデルをその盤面に適用するのが C3 の担当。

検証（指令の指定どおり）: `switched_out=True` の決定は「実際に交代/引きずり出しが
起きた試合」であり、**交代前の盤面から交代後の在位者のKOを予測できたか**の検証データになる。
ラベルの `spot_serial`（相手ターン開始時の在位者）でどのベンチへ移ったかを同定し、
その反実仮想盤面での予測 P(KO) を実際の `ko_spot` と突き合わせる。

**stay 部分集団での学習という主設計は変えない**（モデルは v1.1/v1.2 をそのまま使う）。
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")

import argparse
import gzip
import json
import pickle
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from build_threat_features import HistoryScan
from ptcg_rl.board_reading import tier2_lethal as T2
from ptcg_rl.board_reading.threat_features import (
    build_features, feature_names, features_to_array,
)
from train_threat_model import ece


def bench_index_of_serial(obs: dict, me: int, serial: int | None) -> int | None:
    if serial is None:
        return None
    bench = (obs.get("current", {}).get("players") or [{}, {}])[me].get("bench") or []
    for i, c in enumerate(bench):
        if c and c.get("serial") == serial:
            return i
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(
        _REPO / "decks/HydrapplePathA/models/threat_predictor/threat_v11.joblib"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(
        _REPO / "results/board_reading/threat_counterfactual.json"))
    args = ap.parse_args()

    m = joblib.load(args.model)
    clf, names = m["clf"], m["names"]
    assert list(names) == list(feature_names()), (
        "特徴の列順がモデルと一致しません（先に特徴を作り直すこと）")

    lab: dict[str, dict] = {}
    for line in gzip.open(
            _REPO / "data/board_reading/threat_labels/battery.jsonl.gz", "rt"):
        r = json.loads(line)
        lab[f"{r['game_key']}:{r['pos']}"] = r

    files = sorted((_REPO / "results/board_reading/battery_dataset/games").glob(
        "*.pkl.gz"))
    if args.limit:
        files = files[: args.limit]

    rows_stay: list[tuple[np.ndarray, int]] = []      # 現盤面の予測 vs ko_at_t
    rows_cf: list[tuple[np.ndarray, int]] = []        # 交代後盤面の予測 vs ko_spot
    rows_stay_at_switch: list[tuple[np.ndarray, int]] = []  # 交代した決定の現盤面予測
    diffs: list[dict] = []
    n_switch = n_cf_ok = n_no_bench = n_retreat_fail = 0

    for path in files:
        with gzip.open(path, "rb") as f:
            d = pickle.load(f)
        me = int(d["meta"]["side"])
        gk = d["meta"]["game_key"]
        tl = [(pair[me] if pair[me] is not None else pair[1 - me]) or {}
              for pair in d["timeline"]]
        hist = HistoryScan(me)
        fed = 0
        for x in d["decisions"]:
            pos = int(x["pos"])
            if pos > fed:
                hist.feed(tl[fed:pos])
                fed = pos
            if int(x.get("context", -1) or 0) != 0:
                continue
            r = lab.get(f"{gk}:{pos}")
            if not r or not r.get("has_next_opp_turn"):
                continue
            obs = x["obs"]
            h = hist.snapshot()
            f_now = features_to_array(build_features(obs, me, h))
            if not r.get("switched_out"):
                rows_stay.append((f_now, int(bool(r["ko_at_t"]))))
                continue
            # --- 実際に交代/引きずり出しが起きた決定 ---
            n_switch += 1
            bi = bench_index_of_serial(obs, me, r.get("spot_serial"))
            if bi is None:
                n_no_bench += 1
                continue
            try:
                obs_cf = T2.obs_with_my_active(obs, bi, pay_retreat_cost=True)
            except Exception:      # noqa: BLE001
                n_retreat_fail += 1
                continue
            f_cf = features_to_array(build_features(obs_cf, me, h))
            y_spot = int(bool(r["ko_spot"]))
            rows_cf.append((f_cf, y_spot))
            rows_stay_at_switch.append((f_now, y_spot))
            n_cf_ok += 1

    def block(rows, label):
        if len(rows) < 50:
            return {"n": len(rows), "note": "サンプル不足"}
        X = np.stack([r[0] for r in rows])
        y = np.asarray([r[1] for r in rows])
        p = clf.predict_proba(X)[:, 1]
        e, _ = ece(y, p)
        return {"label": label, "n": int(len(y)),
                "base_rate": round(float(y.mean()), 4),
                "auc": round(float(roc_auc_score(y, p)), 4)
                if len(set(y.tolist())) > 1 else None,
                "ece": round(e, 4), "mean_pred": round(float(p.mean()), 4)}

    rep = {
        "model": args.model,
        "counterfactual_api": "ptcg_rl.board_reading.tier2_lethal.obs_with_my_active (C1所有・D28)",
        "n_switch_decisions": n_switch,
        "n_counterfactual_ok": n_cf_ok,
        "n_bench_not_found": n_no_bench,
        "n_retreat_infeasible": n_retreat_fail,
        "stay_subpopulation": block(rows_stay, "stay盤面 → ko_at_t（学習分布）"),
        "counterfactual_after_switch": block(
            rows_cf, "交代**後**の盤面 → ko_spot（REV9①の検証）"),
        "same_decision_before_switch": block(
            rows_stay_at_switch, "交代**前**の盤面 → ko_spot（対照）"),
    }
    a_cf = rep["counterfactual_after_switch"].get("auc")
    a_bf = rep["same_decision_before_switch"].get("auc")
    if a_cf and a_bf:
        rep["counterfactual_gain_auc"] = round(a_cf - a_bf, 4)
        rep["verdict"] = (
            "反実仮想盤面の方がよく当たる（逃げ判断に使える）" if a_cf > a_bf
            else "反実仮想盤面が現盤面を上回らない（適用位置の見直しが要る）")
    Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
