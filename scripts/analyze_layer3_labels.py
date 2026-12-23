#!/usr/bin/env python
"""層3ラベルの集計＝「どの閾値でいくつ正ラベルが立つか」と「その何割が偽陽性か」。

ここで測るべき本質はコストではなく**検出力と偽陽性**である。
1決定につき k-1 本の対立候補を検定するので、素朴に α=0.05 で採ると
10,000決定 × 3検定 = 30,000検定から 1,500件の偽陽性が出る。ラベルの大半が
ノイズになりうるので、以下を必ずセットで出す。

- **対応のある差**: 同じプレイアウト番号 j は同じ決定化（共通乱数）なので、
  候補 c と教師の実選択の差は d_j = (o_c[j] - o_0[j]) / 2 ∈ {-1,-0.5,0,0.5,1}
  の**対応のある標本**として扱える。相関 ρ が高いほど検出力が上がる。
- **符号反転パーミュテーション帰無分布**: 各決定で d_j の符号を無作為に反転して
  同じ判定規則を通す。これが「本当は差が無いのに立つラベル数」の実測値になる。
  正ラベル数と並べて出すことで、閾値の意味が数字で見える。
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import pickle
import random
import statistics
from pathlib import Path

def z_for(alpha: float) -> float:
    """両側 alpha に対応する臨界 z。Bonferroni 補正後の半端な alpha でも正確に出す
    （表引き＋最近傍では補正の効き目を取り違える）。"""
    return statistics.NormalDist().inv_cdf(1.0 - alpha / 2.0)


def paired_diff(cand: dict, base: dict) -> list[float]:
    """共通のプレイアウト番号だけを使った対応のある差 d_j（勝=1/分=0.5/負=0 の差）。"""
    out: list[float] = []
    for a, b in zip(cand["outcomes"], base["outcomes"]):
        if a is None or b is None:
            continue
        out.append(((a + 1) / 2) - ((b + 1) / 2))
    return out


def paired_stats(d: list[float]) -> dict:
    n = len(d)
    if n < 2:
        return {"n": n, "mean": float("nan"), "se": float("nan"), "z": 0.0}
    mean = statistics.fmean(d)
    sd = statistics.stdev(d)
    se = sd / math.sqrt(n)
    return {"n": n, "mean": mean, "se": se,
            "z": (mean / se) if se > 0 else 0.0}


def pair_correlation(cand: dict, base: dict) -> float | None:
    xs, ys = [], []
    for a, b in zip(cand["outcomes"], base["outcomes"]):
        if a is None or b is None:
            continue
        xs.append((a + 1) / 2)
        ys.append((b + 1) / 2)
    if len(xs) < 3 or statistics.pstdev(xs) == 0 or statistics.pstdev(ys) == 0:
        return None
    return statistics.correlation(xs, ys)


def decide(rec: dict, alpha: float, min_effect: float,
           bonferroni: bool, rng: random.Random | None = None) -> dict:
    """1決定の判定。rng を渡すと d_j の符号を無作為反転する（帰無分布用）。"""
    cands = rec["candidates"]
    base = next((c for c in cands if c["rank"] == 0), None)
    if base is None:
        return {"label": "skip"}
    n_tests = max(1, len(cands) - 1)
    a = alpha / n_tests if bonferroni else alpha
    z_crit = z_for(a)
    best = None
    for c in cands:
        if c["rank"] == 0:
            continue
        d = paired_diff(c, base)
        if rng is not None:
            d = [x * rng.choice((1, -1)) for x in d]
        st = paired_stats(d)
        st["rank"] = c["rank"]
        st["action"] = c["action"]
        if best is None or st["mean"] > best["mean"]:
            best = st
    if best is None or best["n"] < 2:
        return {"label": "skip"}
    sig = (best["z"] >= z_crit) and (best["mean"] >= min_effect)
    return {"label": "positive" if sig else "negative",
            "best": best, "z_crit": z_crit}


def tau2_bootstrap(recs: list[dict], rank: int = 1, n_boot: int = 2000,
                   seed: int = 20260810) -> dict:
    """クラス別 τ²（真のアドバンテージ分散）とそのブートストラップCI。

    τ² = Var(Δ̂) − E[SE²]。分散の差なので正規近似が当てにならない。決定を
    復元抽出して τ² を n_boot 回引き直し、パーセンタイルでCIを出す。
    τ² は 0 で切り詰める（負値は「真の分散は測定ノイズで説明しきれる」の意）。

    推定は**固定の順位1候補**で行う。最大値で推定すると勝者の呪いで上振れする。
    """
    buckets: dict[str, list[tuple[float, float]]] = {}
    for r in recs:
        base = next((c for c in r["candidates"] if c["rank"] == 0), None)
        cand = next((c for c in r["candidates"] if c["rank"] == rank), None)
        if base is None or cand is None:
            continue
        st = paired_stats(paired_diff(cand, base))
        if st["n"] < 3 or math.isnan(st["mean"]) or not math.isfinite(st["se"]):
            continue
        buckets.setdefault(r["cls"], []).append((st["mean"], st["se"]))
        buckets.setdefault("all", []).append((st["mean"], st["se"]))

    def point(vals):
        obs = statistics.variance([v for v, _ in vals])
        noise = statistics.fmean([s * s for _, s in vals])
        return obs - noise, obs, noise

    rng = random.Random(seed)
    out: dict[str, dict] = {}
    for cls, vals in sorted(buckets.items()):
        if len(vals) < 10:
            out[cls] = {"n": len(vals)}
            continue
        t2, obs, noise = point(vals)
        boots = []
        n = len(vals)
        for _ in range(n_boot):
            s = [vals[rng.randrange(n)] for _ in range(n)]
            boots.append(point(s)[0])
        boots.sort()
        out[cls] = {
            "n": n, "tau2": t2, "tau2_clipped": max(0.0, t2),
            "observed_var": obs, "mean_noise_var": noise,
            "tau_sd": math.sqrt(max(0.0, t2)),
            "ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]],
            "reliability_at_mean_se": (max(0.0, t2) / (max(0.0, t2) + noise)
                                       if (t2 + noise) > 0 else 0.0),
        }
    return out


def _quantiles(xs: list[float]) -> dict:
    """分位点＋上位10%が全利得に占める割合（伸び代の集中度）。"""
    if len(xs) < 10:
        return {"n": len(xs)}
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    total = sum(x for x in s if x > 0)
    top = sum(s[int(0.9 * len(s)):])
    return {"n": len(s), "p10": q(.10), "p25": q(.25), "p50": q(.50),
            "p75": q(.75), "p90": q(.90), "p99": q(.99), "max": s[-1],
            "share_of_positive_gain_in_top_decile": (top / total) if total > 0 else None,
            "frac_positive": sum(1 for x in s if x > 0) / len(s)}


def _mean_ci(xs: list[float]) -> dict:
    if len(xs) < 3:
        return {"n": len(xs)}
    mean = statistics.fmean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs))
    return {"n": len(xs), "mean": mean, "se": se,
            "ci95": [mean - 1.96 * se, mean + 1.96 * se]}


def oracle_gain_cv(rec: dict) -> float | None:
    """**交差適合による「完璧な選択器なら何pt得するか」の不偏推定**。

    候補の実測勝率の最大値をそのまま使うと、選んだ標本で評価することになり
    必ず得に見える（勝者の呪い）。そこで m 本のプレイアウトを偶奇で2つに割り、
    **偶数側で候補を選び、奇数側で評価する**。選択と評価が独立なので、
    「教師より良い手を完璧に選べたときの利得」の不偏推定になる。

    この量が 0 と区別できないなら、その決定クラスに Δ が学ぶものは無い。
    ラベルの質でも学習設計でもなく、**題材の選び方**の問題になる。
    """
    base = next((c for c in rec["candidates"] if c["rank"] == 0), None)
    if base is None:
        return None
    def halves(c):
        ev = [(o + 1) / 2 for j, o in enumerate(c["outcomes"])
              if o is not None and j % 2 == 0]
        od = [(o + 1) / 2 for j, o in enumerate(c["outcomes"])
              if o is not None and j % 2 == 1]
        return ev, od
    b_ev, b_od = halves(base)
    if not b_ev or not b_od:
        return None
    best_c, best_v = base, statistics.fmean(b_ev)
    for c in rec["candidates"]:
        if c["rank"] == 0:
            continue
        ev, od = halves(c)
        if not ev or not od:
            continue
        v = statistics.fmean(ev)
        if v > best_v:
            best_c, best_v = c, v
    sel_od = halves(best_c)[1]
    if not sel_od:
        return None
    return statistics.fmean(sel_od) - statistics.fmean(b_od)


def oracle_gain_naive(rec: dict) -> float | None:
    """同じ32本で選んで同じ32本で評価した利得（**上振れする側の括り**）。

    交差適合版が「選択に16本しか使えない」ぶん過小評価になるのに対し、こちらは
    勝者の呪いで過大評価になる。真の値はこの2つの間にある、という括り方で読む。
    片方だけを出すと下界／上界のどちらかを真値と誤読させるので必ず並べる。
    """
    base = next((c for c in rec["candidates"] if c["rank"] == 0), None)
    if base is None:
        return None
    b = [(o + 1) / 2 for o in base["outcomes"] if o is not None]
    if not b:
        return None
    best = statistics.fmean(b)
    for c in rec["candidates"]:
        if c["rank"] == 0:
            continue
        v = [(o + 1) / 2 for o in c["outcomes"] if o is not None]
        if v:
            best = max(best, statistics.fmean(v))
    return best - statistics.fmean(b)


def rank_advantage(recs: list[dict], rank: int) -> dict:
    """「教師の順位 r をいつも選ぶ」ことの平均利得（対応のある差）と、真の分散。

    `tau2` は決定ごとの**真の**アドバンテージのばらつきの積率推定
    （観測分散 − 平均測定分散）。負なら「観測されたばらつきは全部測定ノイズで
    説明できる＝この m では真の信号が見えていない」を意味する。
    """
    ds, ses = [], []
    for r in recs:
        base = next((c for c in r["candidates"] if c["rank"] == 0), None)
        cand = next((c for c in r["candidates"] if c["rank"] == rank), None)
        if base is None or cand is None:
            continue
        st = paired_stats(paired_diff(cand, base))
        if st["n"] >= 3 and not math.isnan(st["mean"]):
            ds.append(st["mean"])
            ses.append(st["se"])
    if len(ds) < 3:
        return {"n": len(ds)}
    mean = statistics.fmean(ds)
    se = statistics.stdev(ds) / math.sqrt(len(ds))
    obs_var = statistics.variance(ds)
    noise_var = statistics.fmean([s * s for s in ses])
    return {"n": len(ds), "mean": mean, "se": se,
            "ci95": [mean - 1.96 * se, mean + 1.96 * se],
            "observed_var": obs_var, "mean_noise_var": noise_var,
            "tau2": obs_var - noise_var}


def _auc(scores: list[float], labels: list[float]) -> float | None:
    """勝ち(1)/負け(0)を score で並べたときの AUC。引き分け(0.5)は除外。"""
    pos = [s for s, y in zip(scores, labels) if y == 1.0]
    neg = [s for s, y in zip(scores, labels) if y == 0.0]
    if not pos or not neg:
        return None
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0)
               for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _fidelity(q0: list[float], y: list[float]) -> dict:
    """順位0の実測勝率 q0 が、本物の続き y をどれだけ写しているか。

    - `bias` = mean(q0) - mean(y)。相手役を素の状態から始める分だけ、
      サンドボックスは自分に甘くなるはず。その量をここで実測する
    - `auc` = q0 が実際の勝敗を並べ替えられているか（0.5 = 情報ゼロ）

    n が小さいと両方とも当てにならないので必ず n と CI を添えて読むこと。
    """
    n = len(q0)
    if n < 3:
        return {"n": n}
    d = [a - b for a, b in zip(q0, y)]
    se = statistics.stdev(d) / math.sqrt(n)
    bias = statistics.fmean(d)
    return {
        "n": n, "mean_q0": statistics.fmean(q0), "mean_real": statistics.fmean(y),
        "bias": bias, "bias_se": se,
        "bias_ci95": [bias - 1.96 * se, bias + 1.96 * se],
        "auc": _auc(q0, y),
        "corr": (statistics.correlation(q0, y)
                 if statistics.pstdev(q0) > 0 and statistics.pstdev(y) > 0 else None),
    }


def _load(d: str) -> tuple[list[dict], list[dict]]:
    recs: list[dict] = []
    sums: list[dict] = []
    for f in sorted(glob.glob(str(Path(d) / "labels" / "*.pkl.gz"))):
        p = pickle.load(gzip.open(f, "rb"))
        s = p["summary"]
        real = 0.5 if s["winner"] < 0 else float(s["winner"] == s["side"])
        for r in p["records"]:
            r.setdefault("carrier_outcome", real)
        recs.extend(p["records"])
        sums.append(s)
    return recs, sums


def _q0(rec: dict) -> float | None:
    base = next((c for c in rec["candidates"] if c["rank"] == 0), None)
    if base is None:
        return None
    v = [(o + 1) / 2 for o in base["outcomes"] if o is not None]
    return statistics.fmean(v) if v else None


def compare_dirs(a: str, b: str) -> dict:
    """2つの生成設定を**同じ決定の上で**対応づけて比べる（対照実験用）。

    比較するのは順位0（教師の実選択）の実測勝率。設定差がプレイアウトの
    「相手の強さ」を変えているなら、ここに系統差として出る。
    """
    ra, _ = _load(a)
    rb, _ = _load(b)
    key = lambda r: (r["opponent"], r["seed"], r["side"], r["decision_index"])
    ib = {key(r): r for r in rb}
    d: list[float] = []
    for r in ra:
        o = ib.get(key(r))
        if o is None:
            continue
        qa, qb = _q0(r), _q0(o)
        if qa is None or qb is None:
            continue
        d.append(qb - qa)
    if len(d) < 3:
        return {"n": len(d)}
    mean = statistics.fmean(d)
    se = statistics.stdev(d) / math.sqrt(len(d))
    return {"n": len(d), "n_a": len(ra), "n_b": len(rb),
            "mean_diff_b_minus_a": mean, "se": se,
            "ci95": [mean - 1.96 * se, mean + 1.96 * se],
            "z": mean / se if se > 0 else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/board_reading/rollout_labels/smoke")
    ap.add_argument("--compare", default=None,
                    help="別設定の出力ディレクトリ。同じ決定で順位0勝率を対比する")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--min-effect", type=float, default=0.15)
    ap.add_argument("--no-bonferroni", action="store_true")
    ap.add_argument("--perm-seed", type=int, default=11)
    ap.add_argument("--n-boot", type=int, default=2000,
                    help="τ²のブートストラップ反復数")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.dir) / "labels" / "*.pkl.gz")))
    recs: list[dict] = []
    summaries: list[dict] = []
    for f in files:
        d = pickle.load(gzip.open(f, "rb"))
        s = d["summary"]
        # キャリア対局の実結果（自分視点 勝1/分0.5/負0）。サンドボックスの
        # プレイアウトが本物の続きを写せているかを測る唯一の外部基準。
        real = 0.5 if s["winner"] < 0 else float(s["winner"] == s["side"])
        for r in d["records"]:
            r.setdefault("carrier_outcome", real)
        recs.extend(d["records"])
        summaries.append(s)
    if not recs:
        raise SystemExit(f"ラベルがありません: {args.dir}")

    # --- 素の分布 ---
    rhos, best_means, cls_count, ctx_count = [], [], {}, {}
    se_paired, se_unpaired = [], []
    q0, y_real = [], []          # 順位0の実測勝率 と キャリア対局の実結果
    n_trunc = 0
    for r in recs:
        cls_count[r["cls"]] = cls_count.get(r["cls"], 0) + 1
        ctx_count[r["context"]] = ctx_count.get(r["context"], 0) + 1
        base = next((c for c in r["candidates"] if c["rank"] == 0), None)
        n_trunc += sum(c["truncated"] for c in r["candidates"])
        if base is None:
            continue
        b_vals = [(o + 1) / 2 for o in base["outcomes"] if o is not None]
        if b_vals:
            q0.append(statistics.fmean(b_vals))
            y_real.append(float(r["carrier_outcome"]))
        bm = None
        for c in r["candidates"]:
            if c["rank"] == 0:
                continue
            rho = pair_correlation(c, base)
            if rho is not None:
                rhos.append(rho)
            st = paired_stats(paired_diff(c, base))
            if not math.isnan(st["mean"]) and (bm is None or st["mean"] > bm):
                bm = st["mean"]
            # 対応のあるSE と、同じ本数を独立に取ったときのSE（分散低減倍率）
            c_vals = [(o + 1) / 2 for o in c["outcomes"] if o is not None]
            if st["n"] >= 3 and len(c_vals) >= 3 and len(b_vals) >= 3:
                su = math.sqrt(statistics.pvariance(c_vals) / len(c_vals)
                               + statistics.pvariance(b_vals) / len(b_vals))
                if st["se"] > 0 and su > 0:
                    se_paired.append(st["se"])
                    se_unpaired.append(su)
        if bm is not None:
            best_means.append(bm)

    grid = []
    rng = random.Random(args.perm_seed)
    for alpha in (0.10, 0.05, 0.01):
        for eff in (0.0, 0.10, 0.15, 0.25):
            pos = sum(1 for r in recs
                      if decide(r, alpha, eff, not args.no_bonferroni)["label"]
                      == "positive")
            null = sum(1 for r in recs
                       if decide(r, alpha, eff, not args.no_bonferroni,
                                 rng)["label"] == "positive")
            grid.append({"alpha": alpha, "min_effect": eff,
                         "positive": pos, "positive_rate": pos / len(recs),
                         "null_positive": null,
                         "null_rate": null / len(recs),
                         "fdr_est": (null / pos) if pos else None})

    def q(xs, p):
        if not xs:
            return None
        s = sorted(xs)
        return s[min(len(s) - 1, int(p * len(s)))]

    report = {
        "dir": args.dir, "files": len(files), "labels": len(recs),
        "games": len(summaries),
        "class_count": cls_count, "context_count": ctx_count,
        "playouts_truncated": n_trunc,
        "selfcheck": {"same": sum(s["selfcheck_same"] for s in summaries),
                      "total": sum(s["selfcheck_total"] for s in summaries)},
        "pair_rho": {"n": len(rhos), "mean": statistics.fmean(rhos) if rhos else None,
                     "p25": q(rhos, .25), "p50": q(rhos, .5), "p75": q(rhos, .75)},
        # 共通乱数が実際にどれだけ効いているか（paired_eval と同じ読み方）
        "variance_reduction": {
            "n": len(se_paired),
            "se_paired_mean": statistics.fmean(se_paired) if se_paired else None,
            "se_unpaired_mean": statistics.fmean(se_unpaired) if se_unpaired else None,
            "x": (statistics.fmean(se_unpaired) / statistics.fmean(se_paired))
            if se_paired and statistics.fmean(se_paired) > 0 else None},
        # サンドボックスの忠実度: 順位0（＝教師の実選択）の実測勝率が、
        # 本物の続き（キャリア対局の実結果）とどれだけ整合するか
        "fidelity_vs_carrier": _fidelity(q0, y_real),
        "best_paired_diff": {
            "n": len(best_means),
            "mean": statistics.fmean(best_means) if best_means else None,
            "p10": q(best_means, .10), "p50": q(best_means, .5),
            "p90": q(best_means, .90), "p99": q(best_means, .99),
            "max": max(best_means) if best_means else None},
        # **本命の指標**: 完璧な選択器の利得（交差適合・勝者の呪いを除去済み）
        "oracle_gain_cv": _mean_ci([g for g in (oracle_gain_cv(r) for r in recs)
                                    if g is not None]),
        "oracle_gain_naive_upper": _mean_ci(
            [g for g in (oracle_gain_naive(r) for r in recs) if g is not None]),
        # 伸び代が一部の決定に集中しているか（Δが拾うべき的の大きさ）
        "oracle_gain_cv_quantiles": _quantiles(
            [g for g in (oracle_gain_cv(r) for r in recs) if g is not None]),
        "oracle_gain_cv_by_class": {
            cl: _mean_ci([g for g in (oracle_gain_cv(r) for r in recs
                                      if r["cls"] == cl) if g is not None])
            for cl in sorted(cls_count)},
        # どこに伸び代があるのかの分解。ターンは「序盤/中盤/終盤」で切る
        "oracle_gain_cv_by_turn": {
            lab: _mean_ci([g for g in (oracle_gain_cv(r) for r in recs
                                       if lo <= r["turn"] <= hi) if g is not None])
            for lab, lo, hi in (("t1-4", 0, 4), ("t5-8", 5, 8),
                                ("t9-12", 9, 12), ("t13+", 13, 999))},
        "oracle_gain_cv_by_opponent": {
            op: _mean_ci([g for g in (oracle_gain_cv(r) for r in recs
                                      if r["opponent"] == op) if g is not None])
            for op in sorted({r["opponent"] for r in recs})},
        "rank_advantage": {str(r): rank_advantage(recs, r) for r in (1, 2, 3)},
        "tau2_by_class": tau2_bootstrap(recs, n_boot=args.n_boot),
        "rank_advantage_by_class": {
            cl: {str(k): rank_advantage([r for r in recs if r["cls"] == cl], k)
                 for k in (1,)} for cl in sorted(cls_count)},
        "threshold_grid": grid,
        "fork_stats": {k: sum(s["stats"][k] for s in summaries)
                       for k in summaries[0]["stats"]},
        "sec_per_game": statistics.fmean([s["elapsed_sec"] for s in summaries]),
        "labels_per_game": len(recs) / len(summaries),
    }
    if args.compare:
        report["compare"] = {"a": args.dir, "b": args.compare,
                             **compare_dirs(args.dir, args.compare)}
    out = args.out or str(Path(args.dir) / "analysis.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"保存: {out}")


if __name__ == "__main__":
    main()
