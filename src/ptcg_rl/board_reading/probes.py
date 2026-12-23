"""T2: 線形プローブ＝保持ビット・較正・AUC。

設計原則:
- プローブは**ロジスティック回帰（線形）のみ**。表現の中身を測るのが目的であり、
  プローブに学力を持たせてはならない（指令書 T2）。
- 保持ビット = 事前CE − プローブCE。事前CEは「train の周辺分布を常に出す定数予測器」
  の test 上の交差エントロピー（クラス不均衡でも意味を持つ、最も誠実な分母）。
- CI は**試合単位のクラスタブートストラップ**。同一試合内の決定は強く相関するので、
  決定単位のブートストラップでは CI が過小になる。
"""
from __future__ import annotations

import numpy as np
import torch


# ---------------------------------------------------------------- 学習

def fit_logistic(x_tr: np.ndarray, y_tr: np.ndarray,
                 x_va: np.ndarray, y_va: np.ndarray,
                 n_classes: int, seed: int = 0,
                 l2_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
                 device: str = "cpu") -> dict:
    """L2 正則化をvalで選ぶロジスティック回帰。標準化は train 統計のみで行う。"""
    mu = x_tr.mean(0)
    sd = x_tr.std(0) + 1e-8

    def prep(x):
        return torch.as_tensor((x - mu) / sd, dtype=torch.float32, device=device)

    xt, xv = prep(x_tr), prep(x_va)
    yt = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    yv = torch.as_tensor(y_va, dtype=torch.long, device=device)

    best = None
    for l2 in l2_grid:
        torch.manual_seed(seed)
        lin = torch.nn.Linear(xt.shape[1], n_classes).to(device)
        opt = torch.optim.LBFGS(lin.parameters(), max_iter=200,
                                tolerance_grad=1e-8, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(lin(xt), yt)
            loss = loss + l2 * (lin.weight ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            va_ce = float(torch.nn.functional.cross_entropy(lin(xv), yv))
        if best is None or va_ce < best["val_ce"]:
            best = {"lin": lin, "l2": l2, "val_ce": va_ce}
    return {"lin": best["lin"], "l2": best["l2"], "val_ce_nats": best["val_ce"],
            "mu": mu, "sd": sd, "device": device}


def predict_proba(model: dict, x: np.ndarray) -> np.ndarray:
    xt = torch.as_tensor((x - model["mu"]) / model["sd"], dtype=torch.float32,
                         device=model["device"])
    with torch.no_grad():
        return torch.softmax(model["lin"](xt), dim=1).cpu().numpy()


# ---------------------------------------------------------------- 指標

def _ce_bits(proba: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log2(p)))


def prior_ce_bits(train_marginal: np.ndarray, y_test: np.ndarray) -> float:
    p = np.clip(train_marginal[y_test], 1e-12, 1.0)
    return float(-np.mean(np.log2(p)))


def auc_binary(score: np.ndarray, y: np.ndarray) -> float | None:
    """Mann-Whitney AUC（同点は0.5扱い）。片クラスなら None。"""
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    # 同点平均ランク
    allv = np.concatenate([pos, neg])
    sorted_v = allv[order]
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def auc_macro_ovr(proba: np.ndarray, y: np.ndarray) -> float | None:
    vals = []
    for c in range(proba.shape[1]):
        a = auc_binary(proba[:, c], (y == c).astype(int))
        if a is not None:
            vals.append(a)
    return float(np.mean(vals)) if vals else None


def ece(proba: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """top-label ECE（等幅ビン）。"""
    conf = proba.max(1)
    pred = proba.argmax(1)
    correct = (pred == y).astype(float)
    bins = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
    total = len(y)
    out = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.sum():
            out += m.sum() / total * abs(correct[m].mean() - conf[m].mean())
    return float(out)


# ---------------------------------------------------------------- 評価（クラスタCI付き）

def evaluate_probe(model: dict, x_te: np.ndarray, y_te: np.ndarray,
                   groups_te: np.ndarray, train_marginal: np.ndarray,
                   n_boot: int = 1000, seed: int = 0) -> dict:
    """test 上の保持ビット・AUC・ECE と、試合クラスタブートストラップ95%CI。"""
    proba = predict_proba(model, x_te)
    n_classes = proba.shape[1]
    prior = prior_ce_bits(train_marginal, y_te)
    ce = _ce_bits(proba, y_te)
    if n_classes == 2:
        auc = auc_binary(proba[:, 1], y_te)
    else:
        auc = auc_macro_ovr(proba, y_te)

    rng = np.random.default_rng(seed)
    uniq = np.unique(groups_te)
    idx_by_g = {g: np.where(groups_te == g)[0] for g in uniq}
    boot_bits, boot_auc = [], []
    for _ in range(n_boot):
        gs = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in gs])
        yb, pb = y_te[idx], proba[idx]
        if len(np.unique(yb)) < 2:
            continue
        boot_bits.append(prior_ce_bits(train_marginal, yb) - _ce_bits(pb, yb))
        a = (auc_binary(pb[:, 1], yb) if n_classes == 2 else auc_macro_ovr(pb, yb))
        if a is not None:
            boot_auc.append(a)

    def ci(v):
        return ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                if len(v) >= 100 else None)

    return {
        "n_test": int(len(y_te)),
        "n_test_games": int(len(uniq)),
        "prior_ce_bits": round(prior, 4),
        "probe_ce_bits": round(ce, 4),
        "retained_bits": round(prior - ce, 4),
        "retained_bits_ci95": ci(boot_bits),
        "auc": round(auc, 4) if auc is not None else None,
        "auc_ci95": ci(boot_auc),
        "ece": round(ece(proba, y_te), 4),
        "accuracy": round(float((proba.argmax(1) == y_te).mean()), 4),
        "l2_chosen": model["l2"],
    }


def paired_delta_bits_ci(proba_a: np.ndarray, proba_b: np.ndarray,
                         y: np.ndarray, groups: np.ndarray,
                         n_boot: int = 1000, seed: int = 0) -> dict:
    """同一 test 集合上の2表現のペア差 Δbits = bits(A) − bits(B) の95%CI（REV6裁定）。

    保持bit = 事前CE − プローブCE で事前CEは共通なので、Δbits = CE(B) − CE(A)。
    各ブートストラップ再標本（**試合クラスタ**）で両者のCEを同じ行集合から計算する
    ＝試合の引きの共通分散が相殺され、個別CIの重なり判定より検出力が高い。
    """
    assert proba_a.shape[0] == proba_b.shape[0] == len(y) == len(groups)
    point = _ce_bits(proba_b, y) - _ce_bits(proba_a, y)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    boots = []
    for _ in range(n_boot):
        gs = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in gs])
        boots.append(_ce_bits(proba_b[idx], y[idx]) - _ce_bits(proba_a[idx], y[idx]))
    return {
        "delta_bits": round(float(point), 4),
        "delta_ci95": [round(float(np.percentile(boots, 2.5)), 4),
                       round(float(np.percentile(boots, 97.5)), 4)],
        "pass_lower_gt_0": bool(np.percentile(boots, 2.5) > 0),
        "n": int(len(y)), "n_games": int(len(uniq)), "n_boot": n_boot,
    }


def turn_curve(model: dict, x_te: np.ndarray, y_te: np.ndarray,
               turns_te: np.ndarray,
               buckets: tuple[tuple[int, int], ...] = (
                   (1, 2), (3, 4), (5, 6), (7, 8), (9, 99)),
               ) -> list[dict]:
    """ターン帯別の AUC / 保持ビットは出さず AUC のみ（帯内 n が小さいため）。"""
    proba = predict_proba(model, x_te)
    out = []
    for lo, hi in buckets:
        m = (turns_te >= lo) & (turns_te <= hi)
        if m.sum() < 20 or len(np.unique(y_te[m])) < 2:
            out.append({"turns": f"{lo}-{hi}", "n": int(m.sum()), "auc": None})
            continue
        if proba.shape[1] == 2:
            a = auc_binary(proba[m][:, 1], y_te[m])
        else:
            a = auc_macro_ovr(proba[m], y_te[m])
        out.append({"turns": f"{lo}-{hi}", "n": int(m.sum()),
                    "auc": round(a, 4) if a is not None else None})
    return out


def run_probe(x: dict[str, np.ndarray], y: dict[str, np.ndarray],
              groups: dict[str, np.ndarray], turns: dict[str, np.ndarray],
              n_classes: int, seed: int = 0, device: str = "cpu",
              with_turn_curve: bool = False,
              shuffle_control: bool = False,
              return_proba: bool = False) -> dict:
    """1ラベルぶんのプローブ一式。x/y/groups/turns は split名 -> 配列。

    shuffle_control=True は h と ラベルの対応を split 内で乱す下限対照
    （表現に何も入っていなければ本番とこの下限が一致する）。
    """
    rng = np.random.default_rng(seed + 999)
    xs = {k: v.copy() for k, v in x.items()}
    if shuffle_control:
        for k in xs:
            xs[k] = xs[k][rng.permutation(len(xs[k]))]
    # ラプラス平滑化: train に居ないクラスが test に出ると、クリップ値(1e-12)の
    # -log2 ≈ 40bit が事前CEを爆発させ「保持ビットが事前エントロピーを超える」
    # という不可能な数値になる（スモークで実際に発生）。+1 平滑化で上界を抑える。
    marg = (np.bincount(y["train"], minlength=n_classes) + 1.0).astype(float)
    marg /= marg.sum()
    model = fit_logistic(xs["train"], y["train"], xs["val"], y["val"],
                         n_classes, seed=seed, device=device)
    res = evaluate_probe(model, xs["test"], y["test"], groups["test"], marg,
                         seed=seed)
    # train に居ないクラスが test に出ると CE が爆発する（プローブは学べないので当然
    # だが、その数値はクラス被覆の問題であって表現の問題ではない）。警告として出す。
    res["min_train_class_count"] = int(
        np.bincount(y["train"], minlength=n_classes).min())
    res["class_coverage_warning"] = bool(res["min_train_class_count"] < 10)
    if return_proba:
        # ペア差ブートストラップ（paired_delta_bits_ci）用。JSON保存前に取り除くこと
        res["_proba_test"] = predict_proba(model, xs["test"])
        res["_y_test"] = y["test"]
        res["_groups_test"] = groups["test"]
    if with_turn_curve:
        res["turn_auc"] = turn_curve(model, xs["test"], y["test"], turns["test"])
    return res
