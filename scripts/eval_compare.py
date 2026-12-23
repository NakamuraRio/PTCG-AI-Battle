"""ペア評価結果の多観点比較 — 「何が変わったか」を指標単位で検出する。

思想
----
勝率は1試合を1bitに潰した要約であり、+2pt の差を見るのに数千戦を要する。
一方で「サイド取得数」「攻撃機会の消化率」「ボスの使用率」などの行動指標は
**1試合ごとに連続値が取れる**ため、同じ試合数でもはるかに高い解像度で差が出る。
本スクリプトは同一バッテリー（同一シード・同一先後・同一相手）で走らせた2腕を
試合単位で突き合わせ、全指標の対応のある差を一斉に検定する。

出力
----
1. 指標テーブル: 各指標の A-B 差・95%CI・p値・BH補正q値・効果量
2. 分類の移動: end_class / result_reason の分布差（どの勝ち方・負け方が増減したか）
3. カード使用の差: 使用率（試合中に1回以上使った試合の割合）と平均使用回数
4. リプレイ候補: 「なぜそうなったか」を人/Claudeが読むべき試合の指名リスト
5. 事前登録（--prereg）があれば、宣言した方向と実測の一致判定

使い方
------
  # 2腕を同時に走らせた結果 or バッテリー受験済み2ファイル
  python scripts/eval_compare.py --a results/battery_v1_new.json --b results/battery_v1_base.json \
         --prereg results/prereg/2026-08-09_boss_relax.yaml --out results/cmp_boss_relax
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

# 差分を取らない（キーや文脈情報の）フィールド
SKIP = {"opponent", "seed", "side", "arm", "outcome", "end_class", "result_reason_name",
        "card_use", "opp_card_use", "attack_use", "plugin_error"}
# 表示順の先頭に置くコア指標
HEADLINE = ["win", "prizes_taken", "prizes_lost", "prize_diff", "deckout_loss",
            "benchout_loss", "turns_global", "damage_dealt", "damage_taken",
            "ko_dealt", "ko_conceded", "attack_turn_rate", "attach_turn_rate",
            "supporter_turn_rate", "pass_turn_rate"]


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(abs(z) / math.sqrt(2))


def load_arm(path: str, label: str | None) -> tuple[str, list[dict], dict]:
    d = json.loads(Path(path).read_text())
    games = d["games"]
    arms = sorted({g["arm"] for g in games})
    if label is None:
        if len(arms) != 1:
            raise SystemExit(f"{path} に腕が {arms} ある。--label-a/--label-b で指定せよ")
        label = arms[0]
    if label not in arms:
        raise SystemExit(f"{path} に腕 {label!r} が無い（あるのは {arms}）")
    return label, [g for g in games if g["arm"] == label], d.get("meta", {})


def key(g: dict) -> tuple:
    return (g["opponent"], int(g["seed"]), int(g["side"]))


def paired_diff(pairs: list[tuple[float, float]]) -> dict:
    """対応のある差の要約。n が十分大きい前提で正規近似する。"""
    n = len(pairs)
    if n < 2:
        return {"n": n}
    ds = [a - b for a, b in pairs]
    mean = sum(ds) / n
    var = sum((d - mean) ** 2 for d in ds) / (n - 1)
    se = math.sqrt(var / n) if var > 0 else 0.0
    ma = sum(a for a, _ in pairs) / n
    mb = sum(b for _, b in pairs) / n
    z = mean / se if se > 0 else 0.0
    return {
        "n": n, "mean_a": ma, "mean_b": mb, "diff": mean,
        "ci95": [mean - 1.96 * se, mean + 1.96 * se],
        "se": se, "z": z, "p": 2 * _norm_sf(z) if se > 0 else 1.0,
        # 標準化効果量（対応のあるCohen's d）。0.2=小 / 0.5=中 / 0.8=大
        "d": (mean / math.sqrt(var)) if var > 0 else 0.0,
        "changed_pairs": sum(1 for d in ds if d != 0),
    }


def bh_fdr(rows: list[dict], alpha: float = 0.05) -> None:
    """Benjamini-Hochberg で q 値を付与する。指標を何十個も見るので必須。"""
    live = [r for r in rows if r.get("p") is not None]
    live.sort(key=lambda r: r["p"])
    m = len(live)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        q = min(prev, live[i]["p"] * m / (i + 1))
        live[i]["q"] = q
        live[i]["sig_fdr"] = q < alpha
        prev = q


def numeric_metrics(ga: dict, gb: dict) -> list[str]:
    ks = []
    for k, v in ga.items():
        if k in SKIP or k not in gb:
            continue
        if isinstance(v, bool) or isinstance(v, (int, float)):
            ks.append(k)
    return ks


def compare_metrics(A: dict, B: dict, keys: list[tuple]) -> list[dict]:
    sample_a, sample_b = A[keys[0]], B[keys[0]]
    rows = []
    for m in numeric_metrics(sample_a, sample_b):
        pairs = []
        for k in keys:
            va, vb = A[k].get(m), B[k].get(m)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                pairs.append((float(va), float(vb)))
        r = paired_diff(pairs)
        if r.get("n", 0) < 2:
            continue
        r["metric"] = m
        rows.append(r)
    bh_fdr(rows)
    return sorted(rows, key=lambda r: (-abs(r.get("d", 0.0)), r["metric"]))


def compare_categorical(A: dict, B: dict, keys: list[tuple], field: str) -> list[dict]:
    ca, cb = Counter(), Counter()
    for k in keys:
        ca[A[k].get(field)] += 1
        cb[B[k].get(field)] += 1
    n = len(keys)
    out = []
    for v in sorted(set(ca) | set(cb), key=lambda x: (x is None, str(x))):
        pairs = [(1.0 if A[k].get(field) == v else 0.0,
                  1.0 if B[k].get(field) == v else 0.0) for k in keys]
        r = paired_diff(pairs)
        r.update({"value": v, "count_a": ca[v], "count_b": cb[v],
                  "rate_a": ca[v] / n, "rate_b": cb[v] / n})
        out.append(r)
    bh_fdr(out)
    return sorted(out, key=lambda r: -abs(r.get("diff", 0.0)))


def compare_card_use(A: dict, B: dict, keys: list[tuple], field: str,
                     names: dict) -> list[dict]:
    ids = set()
    for k in keys:
        ids |= set((A[k].get(field) or {}).keys())
        ids |= set((B[k].get(field) or {}).keys())
    out = []
    for cid in ids:
        use_pairs = [(float((A[k].get(field) or {}).get(cid, 0)),
                      float((B[k].get(field) or {}).get(cid, 0))) for k in keys]
        rate_pairs = [(1.0 if a > 0 else 0.0, 1.0 if b > 0 else 0.0) for a, b in use_pairs]
        r = paired_diff(rate_pairs)
        u = paired_diff(use_pairs)
        r.update({"card_id": cid, "name": names.get(cid, f"#{cid}"),
                  "uses_a": u.get("mean_a"), "uses_b": u.get("mean_b"),
                  "uses_diff": u.get("diff")})
        out.append(r)
    bh_fdr(out)
    return sorted(out, key=lambda r: -abs(r.get("diff", 0.0)))


# --------------------------------------------------------------- リプレイ候補

def pick_replays(A: dict, B: dict, keys: list[tuple], focus: list[str],
                 per_bucket: int = 3) -> list[dict]:
    """「読めば因果が分かる」試合を指名する。

    - flip_win/flip_loss: 同一シードで勝敗が反転したペア（変更の効果が最も濃い）
    - focus_up/focus_down: 事前登録した注目指標が最も大きく動いたペア
    - new_end_class: B に無く A に現れた決着クラス（新しい負け方の発見）
    """
    out: list[dict] = []

    flips_win = [k for k in keys if A[k].get("win") and not B[k].get("win")]
    flips_loss = [k for k in keys if not A[k].get("win") and B[k].get("win")]
    for k in flips_win[:per_bucket]:
        out.append({"key": k, "bucket": "flip_win", "why": "Aだけが勝った試合"})
    for k in flips_loss[:per_bucket]:
        out.append({"key": k, "bucket": "flip_loss", "why": "Aだけが負けた試合"})

    for m in focus:
        deltas = []
        for k in keys:
            va, vb = A[k].get(m), B[k].get(m)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va != vb:
                deltas.append((va - vb, k))
        if not deltas:
            continue
        deltas.sort()
        for d, k in deltas[-per_bucket:][::-1]:
            out.append({"key": k, "bucket": f"focus_up:{m}", "why": f"{m} が {d:+.3g}"})
        for d, k in deltas[:per_bucket]:
            out.append({"key": k, "bucket": f"focus_down:{m}", "why": f"{m} が {d:+.3g}"})

    b_classes = {B[k].get("end_class") for k in keys}
    seen: set[str] = set()
    for k in keys:
        c = A[k].get("end_class")
        if c and c not in b_classes and c not in seen:
            seen.add(c)
            out.append({"key": k, "bucket": "new_end_class", "why": f"Aにのみ出現: {c}"})

    # 同一試合の重複指名をまとめる
    merged: dict[tuple, dict] = {}
    for r in out:
        k = tuple(r["key"])
        if k in merged:
            merged[k]["why"] += f" / {r['why']}"
            merged[k]["bucket"] += f",{r['bucket']}"
        else:
            merged[k] = {"key": list(k), "bucket": r["bucket"], "why": r["why"]}
    return list(merged.values())


# --------------------------------------------------------------- レポート

def fmt_row(r: dict, name_key: str = "metric") -> str:
    lo, hi = r.get("ci95", [float("nan")] * 2)
    star = "★" if r.get("sig_fdr") else (" " if r.get("q") is None else "・")
    return (f"| {star} | {r.get(name_key)} | {r.get('mean_b', 0):.4g} | {r.get('mean_a', 0):.4g} | "
            f"{r.get('diff', 0):+.4g} | [{lo:+.3g}, {hi:+.3g}] | {r.get('d', 0):+.2f} | "
            f"{r.get('p', 1):.3g} | {r.get('q', 1):.3g} |")


def write_report(path: Path, ctx: dict) -> None:
    L: list[str] = []
    a_lab, b_lab = ctx["label_a"], ctx["label_b"]
    L.append(f"# 評価レポート: {a_lab}（変更後A） vs {b_lab}（基準B）")
    L.append("")
    L.append(f"- バッテリー: {ctx['battery']}")
    L.append(f"- 突き合わせ試合数: {ctx['n_pairs']}（相手 {ctx['n_opponents']} 体）")
    L.append(f"- 生成: {ctx['date']}")
    L.append("")
    if ctx.get("prereg"):
        p = ctx["prereg"]
        L.append("## 0. 事前登録との照合")
        L.append("")
        L.append(f"**変更**: {p.get('change', '(未記入)')}")
        L.append(f"**仮説**: {p.get('hypothesis', '(未記入)')}")
        L.append("")
        L.append("| 判定 | 指標 | 宣言 | 実測差 | 95%CI | q |")
        L.append("|---|---|---|---|---|---|")
        for r in ctx["prereg_rows"]:
            lo, hi = r["ci95"]
            L.append(f"| {r['verdict']} | {r['metric']} | {r['expected']} | {r['diff']:+.4g} | "
                     f"[{lo:+.3g}, {hi:+.3g}] | {r.get('q', 1):.3g} |")
        L.append("")
        L.append(f"**事前登録の総合判定: {ctx['prereg_verdict']}**")
        L.append("")
        L.append(f"**勝率ガード（非劣性）: {ctx['guard_verdict']}** — "
                 f"勝率差 {100*ctx['winrate_diff']:+.2f}pt "
                 f"[{100*ctx['winrate_ci'][0]:+.2f}, {100*ctx['winrate_ci'][1]:+.2f}]pt / "
                 f"許容マージン -{ctx['margin_pt']:.1f}pt")
        L.append("")

    L.append("## 1. 勝敗（参考値・判定の主役ではない）")
    L.append("")
    mc = ctx["mcnemar"]
    L.append(f"- 勝率 A={100*mc['winrate_A']:.2f}% / B={100*mc['winrate_B']:.2f}% "
             f"→ 差 {100*mc['diff_A_minus_B']:+.2f}pt (McNemar p={mc['p_value']:.4g})")
    L.append(f"- 不一致ペア {mc['discordant']}/{mc['n_pairs']} "
             f"（b=Aのみ勝ち {mc['n10_A_only']} / c=Bのみ勝ち {mc['n01_B_only']}）")
    L.append(f"- 実効MDE(95%CI半幅) ±{mc['mde_ci95_paired_pt']:.2f}pt")
    L.append("")

    L.append("## 2. コア指標の差（★=BH-FDR 5%で有意）")
    L.append("")
    L.append(f"| | 指標 | B({b_lab}) | A({a_lab}) | 差(A-B) | 95%CI | d | p | q |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    head = [r for r in ctx["metrics"] if r["metric"] in HEADLINE]
    rest = [r for r in ctx["metrics"] if r["metric"] not in HEADLINE]
    for r in head:
        L.append(fmt_row(r))
    L.append("")
    L.append("### その他の指標（効果量順・上位20）")
    L.append("")
    L.append(f"| | 指標 | B | A | 差 | 95%CI | d | p | q |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in rest[:20]:
        L.append(fmt_row(r))
    L.append("")

    L.append("## 3. 決着クラスの移動（勝ち方・負け方）")
    L.append("")
    L.append("| | クラス | B率 | A率 | 差 | 95%CI | q |")
    L.append("|---|---|---|---|---|---|---|")
    for r in ctx["end_class"]:
        if abs(r.get("diff", 0)) < 1e-9:
            continue
        lo, hi = r["ci95"]
        star = "★" if r.get("sig_fdr") else "・"
        L.append(f"| {star} | {r['value']} | {r['rate_b']:.3f} | {r['rate_a']:.3f} | "
                 f"{r['diff']:+.4f} | [{lo:+.3g}, {hi:+.3g}] | {r.get('q', 1):.3g} |")
    L.append("")

    L.append("## 4. カード使用率の差（自分・上位15）")
    L.append("")
    L.append("| | カード | B使用率 | A使用率 | 差 | 平均回数B | 平均回数A | q |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in ctx["cards"][:15]:
        if abs(r.get("diff", 0)) < 1e-9:
            continue
        star = "★" if r.get("sig_fdr") else "・"
        L.append(f"| {star} | {r['name']} | {r['mean_b']:.3f} | {r['mean_a']:.3f} | "
                 f"{r['diff']:+.4f} | {r['uses_b']:.2f} | {r['uses_a']:.2f} | "
                 f"{r.get('q', 1):.3g} |")
    L.append("")

    L.append("## 5. 相手別の勝率と主要指標")
    L.append("")
    L.append("| 相手 | 試合 | B勝率 | A勝率 | 差 | Aサイド取得 | Aサイド献上 | Aデッキ切れ負け |")
    L.append("|---|---|---|---|---|---|---|---|")
    for opp, s in ctx["per_opponent"].items():
        L.append(f"| {opp} | {s['n']} | {100*s['win_b']:.1f}% | {100*s['win_a']:.1f}% | "
                 f"{100*(s['win_a']-s['win_b']):+.1f}pt | {s['prizes_taken_a']:.2f} | "
                 f"{s['prizes_lost_a']:.2f} | {100*s['deckout_a']:.1f}% |")
    L.append("")

    L.append("## 6. リプレイ検証の指名リスト")
    L.append("")
    L.append("次のコマンドで該当試合を再生し、行動の変化が妥当か確認する（エンジンは決定的なので完全再現される）。")
    L.append("")
    L.append("```bash")
    for r in ctx["replays"]:
        o, s, sd = r["key"]
        L.append(f"# {r['bucket']}: {r['why']}")
        L.append(f"python scripts/eval_replay.py --result <A側json> --result-b <B側json> "
                 f"--opponent {o} --seed {s} --side {sd} --diff")
    L.append("```")
    L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="変更後(A)の結果json")
    ap.add_argument("--b", required=True, help="基準(B)の結果json（同じファイルで別ラベルでも可）")
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    ap.add_argument("--prereg", default=None, help="事前登録yaml/json")
    ap.add_argument("--out", required=True, help="出力の接頭辞（.md と .json を書く）")
    ap.add_argument("--replays", type=int, default=3, help="バケットあたりの指名数")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paired_eval import mcnemar

    la, ga, meta_a = load_arm(args.a, args.label_a)
    lb, gb, meta_b = load_arm(args.b, args.label_b)
    if la == lb:
        la, lb = f"{la}(A)", f"{lb}(B)"
    A = {key(g): g for g in ga}
    B = {key(g): g for g in gb}
    keys = sorted(set(A) & set(B))
    if not keys:
        raise SystemExit("突き合わせ可能な試合が0件。同じバッテリーで測ったか確認せよ")
    if len(keys) < len(A) or len(keys) < len(B):
        print(f"[警告] 片側にしかない試合を除外: A={len(A)} B={len(B)} → 共通 {len(keys)}")

    try:
        from ptcg_rl.eval.metrics import card_name_map
        names = card_name_map()
    except Exception:
        names = {}

    metrics = compare_metrics(A, B, keys)
    end_class = compare_categorical(A, B, keys, "end_class")
    cards = compare_card_use(A, B, keys, "card_use", names)
    mc = mcnemar([(A[k]["win"], B[k]["win"]) for k in keys])

    per_opp: dict[str, dict] = {}
    by_opp = defaultdict(list)
    for k in keys:
        by_opp[k[0]].append(k)
    for opp, ks in sorted(by_opp.items()):
        n = len(ks)
        per_opp[opp] = {
            "n": n,
            "win_a": sum(A[k]["win"] for k in ks) / n,
            "win_b": sum(B[k]["win"] for k in ks) / n,
            "prizes_taken_a": sum(A[k].get("prizes_taken", 0) for k in ks) / n,
            "prizes_lost_a": sum(A[k].get("prizes_lost", 0) for k in ks) / n,
            "deckout_a": sum(A[k].get("deckout_loss", 0) for k in ks) / n,
        }

    prereg = None
    prereg_rows: list[dict] = []
    prereg_verdict = guard_verdict = "—"
    margin_pt = 2.0
    focus: list[str] = []
    if args.prereg:
        text = Path(args.prereg).read_text()
        if args.prereg.endswith((".yaml", ".yml")):
            import yaml
            prereg = yaml.safe_load(text)
        else:
            prereg = json.loads(text)
        margin_pt = float(prereg.get("margin_pt", 2.0))
        expect = prereg.get("expect") or {}
        focus = list(expect.keys())
        idx = {r["metric"]: r for r in metrics}
        ok = 0
        for m, want in expect.items():
            r = idx.get(m)
            if r is None:
                prereg_rows.append({"metric": m, "expected": want, "diff": float("nan"),
                                    "ci95": [float("nan")] * 2, "verdict": "測定不能"})
                continue
            lo, hi = r["ci95"]
            if want == "up":
                v = "一致" if lo > 0 else ("不一致(逆行)" if hi < 0 else "判定不能(CIが0を跨ぐ)")
            elif want == "down":
                v = "一致" if hi < 0 else ("不一致(逆行)" if lo > 0 else "判定不能(CIが0を跨ぐ)")
            else:  # flat
                v = "一致" if (lo > -1e-9 and hi < 1e-9) or (lo < 0 < hi) else "不一致(動いた)"
            ok += 1 if v == "一致" else 0
            prereg_rows.append({"metric": m, "expected": want, "diff": r["diff"],
                                "ci95": r["ci95"], "q": r.get("q"), "verdict": v})
        prereg_verdict = ("PASS（宣言した方向にすべて動いた）" if ok == len(expect) and expect
                          else f"FAIL（{ok}/{len(expect)} のみ一致）")
        lo = mc["ci95_paired"][0]
        guard_verdict = ("PASS（非劣性）" if lo > -margin_pt / 100
                         else f"FAIL（勝率が {margin_pt:.1f}pt 以上落ちた可能性を否定できない）")

    replays = pick_replays(A, B, keys, focus or ["prize_diff"], args.replays)

    ctx = {
        "label_a": la, "label_b": lb,
        "battery": (meta_a.get("battery") or {}).get("pool_name")
        or meta_a.get("battery_path") or "(不明)",
        "n_pairs": len(keys), "n_opponents": len(by_opp),
        "date": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "mcnemar": mc, "metrics": metrics, "end_class": end_class, "cards": cards,
        "per_opponent": per_opp, "replays": replays,
        "prereg": prereg, "prereg_rows": prereg_rows, "prereg_verdict": prereg_verdict,
        "guard_verdict": guard_verdict, "margin_pt": margin_pt,
        "winrate_diff": mc["diff_A_minus_B"], "winrate_ci": mc["ci95_paired"],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_report(out.with_suffix(".md"), ctx)
    out.with_suffix(".json").write_text(json.dumps(ctx, ensure_ascii=False), encoding="utf-8")

    print(f"=== {la} vs {lb} / {len(keys)}ペア ===")
    print(f"勝率差 {100*mc['diff_A_minus_B']:+.2f}pt (p={mc['p_value']:.3g}) "
          f"実効MDE ±{mc['mde_ci95_paired_pt']:.2f}pt")
    sig = [r for r in metrics if r.get("sig_fdr")]
    print(f"有意に動いた指標 {len(sig)}/{len(metrics)} 件（BH-FDR 5%）:")
    for r in sig[:15]:
        print(f"  {r['metric']:28s} {r['mean_b']:+.4g} → {r['mean_a']:+.4g} "
              f"({r['diff']:+.4g}, d={r['d']:+.2f}, q={r['q']:.3g})")
    if prereg:
        print(f"事前登録: {prereg_verdict} / 勝率ガード: {guard_verdict}")
    print(f"リプレイ指名 {len(replays)} 件")
    print(f"保存: {out.with_suffix('.md')} / {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
