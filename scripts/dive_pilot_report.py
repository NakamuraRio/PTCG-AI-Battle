#!/usr/bin/env python
"""dive_pilot.py の出力を集計し、CRR-MC を続けるべきか判断できる形にする。

出す数字は4つだけ。どれも「続ける/やめる」の判断に直結するものに絞る。

  ① 広がり(split)   = 最良の配分 − フォーク内平均。**学習で取り得る上限**
  ② headroom       = 最良の配分 − ルールベースが実際に選ぶ配分。**現状からの伸びしろ**
  ③ 信号/ノイズ     = 広がり ÷ N=32 の標準誤差。1未満なら測っているのは雑音
  ④ 所要時間        = 本番規模の見積り

①と②は必ず split 推定で出す。210通りの argmax を素で取ると、真の差が0でも
+2.75σ ぶん高く出る（K=210 の極値バイアス）。前半16本で選び後半16本で評価すれば
このバイアスは構造的に消える。

使い方:
  python scripts/dive_pilot_report.py results/dive_pilot_*.json
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path


def load(paths: list[str]) -> list[dict]:
    forks = []
    for p in paths:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        forks.extend(d.get("forks") or [])
    return forks


def _pooled_r(pairs: list[tuple[list[float], list[float]]]) -> float | None:
    """フォーク内中心化してプールした相関。pairs は [(w1列, w2列), ...]。"""
    a: list[float] = []
    b: list[float] = []
    for v1, v2 in pairs:
        m1, m2 = statistics.fmean(v1), statistics.fmean(v2)
        a.extend(x - m1 for x in v1)
        b.extend(y - m2 for y in v2)
    sa, sb = statistics.pstdev(a), statistics.pstdev(b)
    if sa == 0 or sb == 0:
        return None
    return statistics.fmean(x * y for x, y in zip(a, b)) / (sa * sb)


def _permutation_p(forks: list[dict], r_obs: float, n_perm: int = 2000
                   ) -> float | None:
    """フォーク内で後半だけを並べ替えた帰無分布に対する片側p値。

    配分と後半の対応だけを壊し、フォーク構造・決定化の共有・飽和は保つので、
    ペアの独立性を仮定せずに「相関が0か」を検定できる。
    """
    import random as _r
    pairs = []
    for f in forks:
        al = [a for a in (f.get("allocs") or [])
              if a.get("w1") is not None and a.get("w2") is not None]
        if len(al) < 2:
            continue
        v1 = [a["w1"] for a in al]
        v2 = [a["w2"] for a in al]
        if statistics.pstdev(v1) == 0 or statistics.pstdev(v2) == 0:
            continue
        pairs.append((v1, v2))
    if len(pairs) < 2:
        return None
    rng = _r.Random(20260730)
    ge = 0
    for _ in range(n_perm):
        shuf = []
        for v1, v2 in pairs:
            w = list(v2)
            rng.shuffle(w)
            shuf.append((v1, w))
        r = _pooled_r(shuf)
        if r is not None and r >= r_obs:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def _fork_pairs(f: dict):
    """情報を持つフォークなら (w1列, w2列) を返す。飽和なら None。"""
    al = [a for a in (f.get("allocs") or [])
          if a.get("w1") is not None and a.get("w2") is not None]
    if len(al) < 2:
        return None
    v1 = [a["w1"] for a in al]
    v2 = [a["w2"] for a in al]
    if statistics.pstdev(v1) == 0 or statistics.pstdev(v2) == 0:
        return None
    return v1, v2


def _per_fork_r(forks: list[dict]) -> list[tuple[str, float]]:
    out = []
    for f in forks:
        pr = _fork_pairs(f)
        if pr is None:
            continue
        r = _pooled_r([pr])
        if r is not None:
            out.append((f"g{f.get('game')} t{f.get('turn')}"
                        f"({len(pr[0])}通り)", r))
    return out


def _loo_pooled(forks, r_pool):
    """1件抜いたときにプール相関が最も動くフォークを返す。"""
    prs = [(f, _fork_pairs(f)) for f in forks]
    prs = [(f, p) for f, p in prs if p is not None]
    if len(prs) < 3:
        return None
    best = None
    for i, (f, _) in enumerate(prs):
        sub = [p for j, (_, p) in enumerate(prs) if j != i]
        r = _pooled_r(sub)
        if r is None:
            continue
        d = abs(r - r_pool)
        key = f"g{f.get('game')} t{f.get('turn')}({len(prs[i][1][0])}通り)"
        if best is None or d > best[0]:
            best = (d, key, r)
    return best


def _binom_p(k: int, n: int) -> float:
    """符号検定の片側p値（P[X >= k], p=0.5）。"""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)


def matched_headroom(f: dict) -> float | None:
    """最良とルールベースを**同じ後半16本どうし**で比較する。

    f['headroom_vs_rb'] は「最良の後半16本」対「RBの32本全部」で分散が揃っていない。
    RBの手は w で選ばれたわけではないのでバイアスは無いが、
    分散を揃えた方が区間が正しく出る。
    rb_seq は option index の列。legal_targets が全indexを順に返すので
    alloc[i] = rb_seq に i が現れる回数、で配分を復元できる。
    """
    seq = f.get("rb_seq")
    al = f.get("allocs") or []
    if not seq or not al or al[0].get("w2") is None:
        return None
    n = len(al[0]["alloc"])
    rb_alloc = [0] * n
    for i in seq:
        if 0 <= int(i) < n:
            rb_alloc[int(i)] += 1
    rb2 = next((a["w2"] for a in al if list(a["alloc"]) == rb_alloc), None)
    if rb2 is None:
        return None
    best = max(al, key=lambda a: a["w1"])
    return best["w2"] - rb2


def ci95(vals: list[float]) -> tuple[float, float]:
    m = statistics.fmean(vals)
    if len(vals) < 2:
        return m, 0.0
    se = statistics.stdev(vals) / math.sqrt(len(vals))
    return m, 1.96 * se


def main() -> None:
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit("使い方: dive_pilot_report.py <dive_pilot出力.json> ...")
    forks = load(paths)
    if not forks:
        raise SystemExit("フォークが0件です")

    n_det = statistics.fmean(f["n_det"] for f in forks)
    # 二値結果の1本あたり標準偏差は最大0.5。N本平均の標準誤差:
    se_w = 0.5 / math.sqrt(max(n_det, 1))
    se_half = 0.5 / math.sqrt(max(n_det / 2, 1))

    spread_split = [f["spread_split"] for f in forks]
    spread_naive = [f["spread_naive"] for f in forks]
    head = [f["headroom_vs_rb"] for f in forks if f.get("headroom_vs_rb") is not None]
    wmean = [f["w_mean"] for f in forks]
    n_alloc = statistics.fmean(f["n_allocs"] for f in forks)

    m_ss, c_ss = ci95(spread_split)
    m_sn, c_sn = ci95(spread_naive)
    m_h, c_h = ci95(head) if head else (float("nan"), float("nan"))
    m_w, c_w = ci95(wmean)

    print("=" * 72)
    print(f"ダメカン配分 CRR-MC パイロット — フォーク {len(forks)} 件 / "
          f"配分 平均{n_alloc:.0f}通り / 決定化 {n_det:.0f}本")
    print("=" * 72)
    print(f"\nフォーク時点の平均勝率 w    : {m_w*100:5.2f}% ± {c_w*100:.2f}")
    print(f"  （ハーネス健全性の確認用。プール評価の 50.8% から大きく外れていたら疑う）")

    print(f"\n① 広がり(split推定)         : {m_ss*100:+5.2f}pt ± {c_ss*100:.2f}"
          f"   ← 学習で取り得る上限")
    print(f"   参考: 素のargmax          : {m_sn*100:+5.2f}pt ± {c_sn*100:.2f}"
          f"   （極値バイアス込み。この差がバイアスの実測値）")
    if head:
        print(f"\n② headroom vs ルールベース   : {m_h*100:+5.2f}pt ± {c_h*100:.2f}"
              f"   ← 現状からの伸びしろ（n={len(head)}）")
    else:
        print("\n② headroom vs ルールベース   : 測定不能（rb_seq が取れていない）")
    mh = [v for v in (matched_headroom(f) for f in forks) if v is not None]
    if mh:
        m_mh, c_mh = ci95(mh)
        print(f"   後半16本どうしで揃えた版   : {m_mh*100:+5.2f}pt ± {c_mh*100:.2f}"
              f"   (n={len(mh)}) ← 分散を揃えた比較")

    snr = m_ss / se_half if se_half > 0 else 0.0
    print(f"\n③ 信号/ノイズ                : {snr:5.2f}"
          f"   （広がり {m_ss*100:.2f}pt ÷ 後半{n_det/2:.0f}本のSE {se_half*100:.2f}pt）")
    print(f"   1本のSE={se_w*100:.2f}pt。1未満なら測っているのは雑音")

    # --- 信号が存在するかの直接検定（プール版が主指標）---
    # フォークごとの相関を平均すると、各フォークのSE（K=7なら約0.5）に埋もれる。
    # フォーク内で前半・後半それぞれを中心化してから全配分をプールすれば、
    # 約2,000ペアで1つの相関を推定でき、SEは約0.02まで下がる。
    pool_a: list[float] = []
    pool_b: list[float] = []
    n_pool_forks = 0
    for f in forks:
        al = [a for a in (f.get("allocs") or [])
              if a.get("w1") is not None and a.get("w2") is not None]
        if len(al) < 2:
            continue
        v1 = [a["w1"] for a in al]
        v2 = [a["w2"] for a in al]
        # 飽和フォーク（どちらかの半分が全配分で同一）は情報を持たない。
        # 中心化すると全ペアが (0,0) になり相関値は変えないが、
        # n を水増しして信頼区間を不当に狭めるので除外する。
        if statistics.pstdev(v1) == 0 or statistics.pstdev(v2) == 0:
            continue
        n_pool_forks += 1
        m1, m2 = statistics.fmean(v1), statistics.fmean(v2)
        for a in al:
            pool_a.append(a["w1"] - m1)
            pool_b.append(a["w2"] - m2)
    if len(pool_a) >= 30 and statistics.pstdev(pool_a) > 0 and statistics.pstdev(pool_b) > 0:
        cov = statistics.fmean(x * y for x, y in zip(pool_a, pool_b))
        r_pool = cov / (statistics.pstdev(pool_a) * statistics.pstdev(pool_b))
        se_r = 1.0 / math.sqrt(max(len(pool_a) - 3, 1))
        print(f"\n③'' プール相関（主指標）      : {r_pool:+.4f} ± {1.96*se_r:.4f}"
              f"   (n={len(pool_a):,}ペア / 情報を持つフォーク {n_pool_forks}件)")
        print(f"   フォーク内中心化して全配分をプール。"
              f"**これが「配分に本当の優劣があるか」の答え**")
        s_pool = (se_half * math.sqrt(max(r_pool, 0) / max(1 - r_pool, 1e-9))
                  if r_pool > 0 else 0.0)
        print(f"   → 配分間の真のSD推定 = {s_pool*100:.2f}pt")
        lo = r_pool - 1.96 * se_r
        s_lo = (se_half * math.sqrt(max(lo, 0) / max(1 - lo, 1e-9))
                if lo > 0 else 0.0)
        hi = r_pool + 1.96 * se_r
        s_hi = se_half * math.sqrt(max(hi, 0) / max(1 - hi, 1e-9)) if hi > 0 else 0.0
        print(f"   → 真のSD の95%区間 = [{s_lo*100:.2f}, {s_hi*100:.2f}] pt")

        # --- 並べ替え検定 ---
        # SE = 1/sqrt(n-3) は「ペアが独立」を仮定するが、同一フォーク内の配分は
        # 決定化を共有していて独立ではない。区間が不当に狭くなっている恐れがある。
        # フォーク内で後半だけを並べ替えれば、配分と後半の対応だけが壊れ、
        # フォーク構造・決定化の共有・飽和はそのまま保たれる = 正しい帰無分布。
        p_perm = _permutation_p(forks, r_pool)
        if p_perm is not None:
            print(f"   並べ替え検定 p = {p_perm:.4f}"
                  f"   （フォーク内で後半だけ並べ替え×2000回。独立性を仮定しない）")
            print(f"   {'← 有意' if p_perm < 0.05 else '← 有意でない'}"
                  f"（こちらが正式な判定。上の±は独立仮定なので参考値）")

        # --- プール相関は配分数の多いフォークに支配される ---
        # 210通りのフォークは7通りのフォークの30倍のペアを出すので、
        # 1件の強いフォークが全体を動かし得る（実測で r 0.072→0.196 の変動を確認）。
        # フォーク単位の頑健な指標を必ず併記する。
        per = _per_fork_r(forks)
        if per:
            rs = [r for _, r in per]
            pos = sum(1 for r in rs if r > 0)
            p_sign = _binom_p(pos, len(rs))
            print(f"\n   ── 頑健性（プール相関は大きいフォークに支配される）──")
            print(f"   フォーク別相関の中央値   : {statistics.median(rs):+.4f}"
                  f"   ← 典型的なフォークの信号")
            print(f"   正の相関のフォーク       : {pos}/{len(rs)}"
                  f"   符号検定 p = {p_sign:.4f}")
            loo = _loo_pooled(forks, r_pool)
            if loo:
                (dmax, key, r_wo) = loo
                print(f"   1件抜きで最も動くフォーク : {key} を除くと r={r_wo:+.4f}"
                      f" (変化 {r_wo-r_pool:+.4f})")
            # 疎な信号の記述: 上位フォークが何件で全体をどれだけ説明するか
            strong = [k for k, r in per if r >= 0.20]
            print(f"   相関 0.20 以上のフォーク  : {len(strong)}/{len(per)} "
                  f"({len(strong)/len(per)*100:.0f}%)"
                  f"   ← 効果が明確に存在する局面の割合")
    else:
        r_pool, se_r = None, None
        print(f"\n③'' プール相関（主指標）      : 測定不能"
              f"（w1/w2 を持つペア {len(pool_a)} 件）")

    corrs = [f["split_corr"] for f in forks if f.get("split_corr") is not None]
    if corrs:
        m_c, c_c = ci95(corrs)
        print(f"\n③' 前半×後半の相関           : {m_c:+.3f} ± {c_c:.3f}  (n={len(corrs)})")
        print(f"   同じ配分を独立に2回測って順位が再現するか。**これが信号の有無そのもの**。")
        print(f"   0付近 = 210通りの差は雑音。正 = 配分に本当の優劣がある")
    else:
        m_c, c_c = float("nan"), float("nan")
        n_field = sum(1 for f in forks if "split_corr" in f)
        print(f"\n③' 前半×後半の相関           : 測定なし"
              f"（split_corr を持つフォーク {n_field}/{len(forks)} 件）")
        if n_field == 0:
            print("   ← split_corr を記録する前の出力。再測定が必要")

    # --- 飽和（学べるフォークが何%あるか）---
    # w_range は途中で追加した項目。古い出力では欠損しており、
    # 0 で埋めると「全フォーク飽和」という嘘の数字になる。欠損は欠損として扱う。
    have_rng = [f for f in forks if f.get("w_range") is not None]
    sat = sum(1 for f in forks if f["w_mean"] < 0.05 or f["w_mean"] > 0.95)
    learn = [f for f in have_rng
             if f["w_range"] > 2.0 / max(n_det, 1) and 0.05 <= f["w_mean"] <= 0.95]
    if not have_rng:
        print(f"\n⑤ 学べるフォークの割合       : 測定なし"
              f"（w_range を記録する前の出力）")
    else:
        flat = sum(1 for f in have_rng if f["w_range"] <= 1e-9)
        print(f"\n⑤ 学べるフォークの割合       : {len(learn)}/{len(have_rng)} "
              f"({len(learn)/len(have_rng)*100:.0f}%)")
        print(f"   全配分が同一結果(レンジ0) : {flat}/{len(have_rng)} "
              f"({flat/len(have_rng)*100:.0f}%)  ← 勝敗が既に決まっている")
    print(f"   w が 5%未満 or 95%超      : {sat}/{len(forks)} "
          f"({sat/len(forks)*100:.0f}%)")
    if learn:
        lc = [f["split_corr"] for f in learn if f.get("split_corr") is not None]
        lh = [f["headroom_vs_rb"] for f in learn
              if f.get("headroom_vs_rb") is not None]
        if lc:
            mlc, clc = ci95(lc)
            print(f"   学べるフォークだけの相関 : {mlc:+.3f} ± {clc:.3f} (n={len(lc)})")
        if lh:
            mlh, clh = ci95(lh)
            print(f"   学べるフォークだけの伸びしろ: {mlh*100:+.2f}pt ± {clh*100:.2f} "
                  f"(n={len(lh)})")

    # --- 候補数の分布（210通り全列挙が本当に要るか）---
    from collections import Counter
    dist = Counter(f["n_allocs"] for f in forks)
    print(f"\n⑥ 候補数の分布               : " + " / ".join(
        f"{k}通り×{v}件" for k, v in sorted(dist.items())))
    print(f"   210通りになるのは {dist.get(210,0)}/{len(forks)} 件 "
          f"({dist.get(210,0)/len(forks)*100:.0f}%)")

    # --- この設計で検出できる効果量（N=32 の物理的な限界）---
    # 相関 r は、配分ごとの真の効果のSD s と半分ぶんの測定ノイズSD σ から
    #   r = s^2 / (s^2 + σ^2)
    # で決まる。r を観測したとき s を逆算でき、逆に「s がいくつなら見えるか」も出る。
    print(f"\n④' この設計で見える効果量     : 半分16本のノイズSD = {se_half*100:.2f}pt")
    for r_t in (0.05, 0.10, 0.20):
        s = se_half * math.sqrt(r_t / (1 - r_t))
        print(f"   相関 {r_t:.2f} に相当する配分間の真のSD = {s*100:5.2f}pt")
    if corrs and m_c > 0:
        s_hat = se_half * math.sqrt(max(m_c, 0) / max(1 - m_c, 1e-9))
        print(f"   → 観測された相関 {m_c:+.3f} からの推定: 真のSD = {s_hat*100:.2f}pt")
    print(f"   参考: 真のSD を {2.0:.0f}pt まで見たいなら N = "
          f"{int(2*(0.5/0.02)**2):,}本/配分 が要る（現在の {n_det:.0f}本の "
          f"{int(2*(0.5/0.02)**2/max(n_det,1)):,}倍）")

    tot_roll = sum(f["n_rollouts"] for f in forks)
    tot_sec = sum(f["elapsed"] for f in forks)
    rps = tot_roll / max(tot_sec, 1e-9)
    per_fork = tot_sec / len(forks)
    print(f"\n④ 所要時間                   : {per_fork:.0f}秒/フォーク "
          f"({rps:.1f}本/秒・1プロセス)")
    for label, games in (("1,000試合", 1000), ("10,000試合", 10000)):
        forks_est = games * 3.27
        h1 = forks_est * per_fork / 3600
        print(f"   {label:10s} ≈ {forks_est:6.0f}フォーク = "
              f"{h1:7.1f}時間(1プロセス) / {h1/28:6.1f}時間(28並列)")

    # --- フォーク別の内訳（判断材料）---
    print(f"\n{'game':>5s} {'turn':>4s} {'opponent':16s} {'w平均':>7s} "
          f"{'最良(split)':>11s} {'広がり':>8s} {'RB':>7s} {'伸びしろ':>8s}")
    for f in sorted(forks, key=lambda x: -(x.get("headroom_vs_rb") or -9)):
        hv = f.get("headroom_vs_rb")
        rb = f.get("rb_w")
        print(f"{f.get('game',-1):5d} {f.get('turn',-1):4d} {f.get('opponent','?'):16s} "
              f"{f['w_mean']*100:6.1f}% {f['w_best_split']*100:10.1f}% "
              f"{f['spread_split']*100:+7.2f} "
              f"{('%.1f%%' % (rb*100)) if rb is not None else '   -  ':>7s} "
              f"{('%+7.2f' % (hv*100)) if hv is not None else '      -':>8s}")

    # --- 判定 ---
    # 相関を第一の判断材料にする。広がりは雑音でも正になり得るが、
    # 「独立な2回の測定で順位が再現するか」は雑音では正にならない。
    print("\n" + "-" * 72)
    if r_pool is not None:
        hi = r_pool + 1.96 * se_r
        s_hi = se_half * math.sqrt(max(hi, 0) / max(1 - hi, 1e-9)) if hi > 0 else 0.0
        # 判定は並べ替え検定の p 値で行う。±1.96/sqrt(n-3) はペアの独立性を
        # 仮定しており、同一フォーク内で決定化を共有している本設計では
        # 区間が不当に狭くなる（実測で下限が0を跨いだ）。
        p = _permutation_p(forks, r_pool) if r_pool is not None else None
        if p is None:
            print("判定: 保留 — 並べ替え検定に足るフォークが無い")
        elif p < 0.05:
            s = se_half * math.sqrt(max(r_pool, 0) / max(1 - r_pool, 1e-9))
            print(f"判定: 続行 — プール相関 {r_pool:+.4f}、並べ替え検定 p={p:.4f} < 0.05。"
                  f"配分に再現する優劣が存在する")
            print(f"        推定される配分間の真のSD = {s*100:.2f}pt")
        else:
            print(f"判定: 中止 — プール相関 {r_pool:+.4f}、並べ替え検定 p={p:.4f}。"
                  f"配分間の差は雑音と区別できない")
            print(f"        真のSD の上限は約 {s_hi*100:.2f}pt。"
                  f"210通り探しても、この上限を超える改善は取れない")
            print(f"        （素のargmaxが示す {m_sn*100:+.2f}pt は極値バイアスであって信号ではない）")
        print("-" * 72)
    if not corrs:
        print("補助: フォーク別相関は測れていない（飽和フォークばかり）")
    elif m_c - c_c > 0.0:
        print(f"判定: 続行 — 前半×後半の相関の下限が {m_c-c_c:+.3f} > 0。"
              f"配分に再現する優劣が存在する")
        if head:
            print(f"        伸びしろ {m_h*100:+.2f}pt ± {c_h*100:.2f} を取りに行く価値がある")
    elif m_c + c_c < 0.10:
        print(f"判定: 中止 — 相関の上限が {m_c+c_c:+.3f} しかない。"
              f"210通りの w の差は雑音で、学習しても勝率は動かない")
        print(f"        （広がり {m_ss*100:+.2f}pt は極値バイアスの残差であって信号ではない）")
    else:
        print(f"判定: 不確定 — 相関 {m_c:+.3f} ± {c_c:.3f}。"
              f"フォーク数を増やすか N を増やして再測定")


if __name__ == "__main__":
    main()
