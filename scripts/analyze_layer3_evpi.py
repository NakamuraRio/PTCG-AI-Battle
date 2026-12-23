#!/usr/bin/env python
"""EVPI の集計 — 「読みが完璧なら取れる追加利得の上限」。

    EVPI = E_h[max_c Q(c|h)]  −  max_c E_h[Q(c|h)]

**勝者の呪いへの対処が肝**。`max` を取る操作は必ずノイズで上振れするので、
各手札 h の r 本を偶数/奇数に割り、**偶数側で選び奇数側で評価**する:

    informed   = mean_h  Q_odd( argmax_c Q_even(c|h) | h )
    uninformed = mean_h  Q_odd( argmax_c mean_h' Q_even(c|h') | h )
    EVPI_cv    = informed − uninformed

uninformed 側も同じ交差適合を通すので、両者は同条件で比較できる。

近似の位置づけ（レポート必須・親の条件）: h の分布は決定化＝未観測カードの
真のマルチセットからの**一様**標本で、相手の打ち回しからの履歴推論を含まない。
よって本EVPIは「**履歴推論なし**情報集合に対する完全情報価値」の近似である。
既存のQラベルも同じ決定化を使っているので測定系としては一貫している。
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import pickle
import statistics
from collections import defaultdict
from pathlib import Path


def _mean(xs):
    return statistics.fmean(xs) if xs else None


def _mci(xs: list[float]) -> dict:
    if len(xs) < 3:
        return {"n": len(xs)}
    m = statistics.fmean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs))
    return {"n": len(xs), "mean": m, "se": se,
            "ci95": [m - 1.96 * se, m + 1.96 * se]}


def decision_evpi(rec: dict) -> dict | None:
    """1決定の EVPI（交差適合）と最善手フリップ率。"""
    hands = rec["outcomes_by_hand"]
    ranks = sorted({r for h in hands for r in h})
    if len(ranks) < 2:
        return None
    ev: dict[int, dict[int, float]] = {}   # h -> rank -> Q_even
    od: dict[int, dict[int, float]] = {}   # h -> rank -> Q_odd
    full: dict[int, dict[int, float]] = {}
    for hi, h in enumerate(hands):
        if not h:
            continue
        e, o, f = {}, {}, {}
        for r, outs in h.items():
            ee = [(x + 1) / 2 for i, x in enumerate(outs)
                  if x is not None and i % 2 == 0]
            oo = [(x + 1) / 2 for i, x in enumerate(outs)
                  if x is not None and i % 2 == 1]
            aa = [(x + 1) / 2 for x in outs if x is not None]
            if ee and oo and aa:
                e[r], o[r], f[r] = _mean(ee), _mean(oo), _mean(aa)
        if len(e) >= 2:
            ev[hi], od[hi], full[hi] = e, o, f
    if len(ev) < 2:
        return None

    # 公開情報だけで決め打つ手（偶数側で平均してから argmax）
    pooled_even: dict[int, float] = defaultdict(float)
    for h in ev.values():
        for r, q in h.items():
            pooled_even[r] += q
    pooled_pick = max(pooled_even, key=lambda r: pooled_even[r])

    informed, uninformed, flips = [], [], []
    for hi in ev:
        pick_h = max(ev[hi], key=lambda r: ev[hi][r])
        if pick_h in od[hi]:
            informed.append(od[hi][pick_h])
        if pooled_pick in od[hi]:
            uninformed.append(od[hi][pooled_pick])
        flips.append(int(pick_h != pooled_pick))
    if not informed or not uninformed:
        return None

    # 記述用（交差適合なし・上振れする側）
    naive = _mean([max(full[hi].values()) for hi in full]) - \
        max((_mean([full[hi][r] for hi in full if r in full[hi]]) or 0.0)
            for r in ranks)
    return {
        "evpi_cv": _mean(informed) - _mean(uninformed),
        "evpi_naive_upper": naive,
        "flip_rate": _mean(flips),
        "pooled_pick_is_teacher": int(pooled_pick == 0),
        "cls": rec.get("cls"), "context": rec["context"], "turn": rec["turn"],
        "opponent": rec["opponent"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/board_reading/rollout_labels/evpi_v1")
    ap.add_argument("--labels", default="data/board_reading/rollout_labels/v1",
                    help="cls を引くための元ラベル")
    ap.add_argument("--expect-hands", type=int, default=8)
    ap.add_argument("--expect-rollouts", type=int, default=8)
    ap.add_argument("--expect-k", type=int, default=4)
    ap.add_argument("--out", default="results/board_reading/layer3_evpi.json")
    args = ap.parse_args()

    cls_of = {}
    for f in sorted(glob.glob(str(Path(args.labels) / "labels" / "*.pkl.gz"))):
        for r in pickle.load(gzip.open(f, "rb"))["records"]:
            cls_of[(r["opponent"], r["seed"], r["side"],
                    r["decision_index"])] = r["cls"]

    # --- 設定指紋の照合（第三の書き手対策・孤児事故で有効だった述語） -----------
    # 出力ディレクトリへ別プロセスが別パラメータで書き込むと、例外を1つも出さずに
    # 別条件のレコードが混ざる。集計前に本走パラメータと突き合わせ、
    # **不一致は除外して件数を報告する**。実際に一度これで汚染を検出している。
    want = {"n_hands": args.expect_hands, "rollouts_per_hand": args.expect_rollouts,
            "k": args.expect_k}

    def fingerprint_ok(rec: dict) -> bool:
        if any(int(rec.get(kk, -1)) != vv for kk, vv in want.items()):
            return False
        hands = rec.get("outcomes_by_hand") or []
        if len(hands) != args.expect_hands:
            return False
        for h in hands:
            for outs in h.values():
                if len(outs) != args.expect_rollouts:
                    return False
        return True

    rows, stats = [], defaultdict(int)
    n_seen = n_bad = 0
    bad_examples = []
    files = sorted(glob.glob(str(Path(args.dir) / "evpi" / "*.pkl.gz")))
    for f in files:
        d = pickle.load(gzip.open(f, "rb"))
        if d.get("schema") != "layer3_evpi_v1":
            n_bad += len(d.get("records", []))
            bad_examples.append({"file": Path(f).name, "why": "schema",
                                 "schema": d.get("schema")})
            continue
        for k, v in d["summary"]["stats"].items():
            stats[k] += v
        for rec in d["records"]:
            n_seen += 1
            if not fingerprint_ok(rec):
                n_bad += 1
                if len(bad_examples) < 5:
                    bad_examples.append({
                        "file": Path(f).name,
                        "decision_index": rec.get("decision_index"),
                        "n_hands": rec.get("n_hands"),
                        "rollouts_per_hand": rec.get("rollouts_per_hand"),
                        "k": rec.get("k")})
                continue
            rec["cls"] = cls_of.get((rec["opponent"], rec["seed"],
                                     rec["side"], rec["decision_index"]))
            r = decision_evpi(rec)
            if r:
                rows.append(r)
    if not rows:
        raise SystemExit(f"レコードがありません: {args.dir}")

    def sub(pred):
        return [r for r in rows if pred(r)]

    rep = {
        "dir": args.dir, "files": len(files), "n_decisions": len(rows),
        "fingerprint": {"expected": want, "records_seen": n_seen,
                        "records_rejected": n_bad,
                        "rejected_examples": bad_examples},
        "fork_stats": dict(stats),
        "evpi_cv": _mci([r["evpi_cv"] for r in rows]),
        "evpi_naive_upper": _mci([r["evpi_naive_upper"] for r in rows]),
        "flip_rate": _mci([r["flip_rate"] for r in rows]),
        "pooled_pick_is_teacher_rate": _mean(
            [r["pooled_pick_is_teacher"] for r in rows]),
        "by_class": {
            c: {"evpi_cv": _mci([r["evpi_cv"] for r in sub(lambda r, c=c: r["cls"] == c)]),
                "flip_rate": _mci([r["flip_rate"] for r in sub(lambda r, c=c: r["cls"] == c)])}
            for c in sorted({r["cls"] for r in rows if r["cls"]})},
        "by_turn": {
            lab: _mci([r["evpi_cv"] for r in sub(
                lambda r, lo=lo, hi=hi: lo <= r["turn"] <= hi)])
            for lab, lo, hi in (("t1-4", 0, 4), ("t5-8", 5, 8),
                                ("t9-12", 9, 12), ("t13+", 13, 999))},
        "by_opponent": {
            o: _mci([r["evpi_cv"] for r in sub(lambda r, o=o: r["opponent"] == o)])
            for o in sorted({r["opponent"] for r in rows})},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in rep.items()
                      if k not in ("by_opponent",)},
                     ensure_ascii=False, indent=1))
    print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
