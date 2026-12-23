"""受験済み結果の **オフライン突き合わせ** で McNemar 判定する（再対戦不要）。

正準シードバッテリー（results/seed_battery_v1.json）を受験したモデルの結果jsonは
試合単位の (相手, seed, 先後, 勝敗) を全部持っている。同じバッテリーを受けた2モデルは
**その保存結果を join するだけ**でペア比較できる＝評価台帳。新しいモデルは1回受験すれば
歴代全受験者と自動的にペア比較できる。

使い方:
  scripts/paired_test.py --a results/battery_v1_s601.json --b results/battery_v1_s501.json \
      --out results/paired_s601_vs_s501_8100.json
  # 1ファイルに2腕入っている（ペアモードの出力）場合は --a だけでよい

注意（正直な限界）:
- 固定バッテリーが消すのは「再測定ブレ」と「A/B間の引き運差」。**この試験紙が母集団を
  代表するかの誤差（汎化CI）は残る**。バッテリー値を母集団勝率と混同しないこと。
- バッテリー値は「@legacy9/bat-v1」と表記し、非シードの歴史値と直接比較しない。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_eval import mcnemar, pair_up, summarize  # noqa: E402


def _load(path: str) -> tuple[list[dict], dict]:
    d = json.loads(Path(path).read_text())
    return d["games"], d["meta"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="腕Aの受験結果json（2腕入りならこれだけでよい）")
    ap.add_argument("--b", default=None, help="腕Bの受験結果json")
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    games_a, meta_a = _load(args.a)
    labels_a = sorted({g["arm"] for g in games_a})
    if args.b:
        games_b, meta_b = _load(args.b)
        labels_b = sorted({g["arm"] for g in games_b})
        bat_a, bat_b = meta_a.get("battery", {}), meta_b.get("battery", {})
        for k in ("base_seed", "opponents", "pairs_per_opponent"):
            if bat_a.get(k) != bat_b.get(k):
                raise SystemExit(f"バッテリー不一致 {k}: {bat_a.get(k)!r} vs {bat_b.get(k)!r} "
                                 "— 同一バッテリーの受験結果同士でしか join できない")
        if meta_a.get("deck_csv") != meta_b.get("deck_csv"):
            print(f"警告: デッキが違う ({meta_a.get('deck_csv')} vs {meta_b.get('deck_csv')})")
        games, meta_b_arms = games_a + games_b, meta_b.get("arms", {})
    else:
        games, labels_b, meta_b, meta_b_arms = games_a, labels_a, meta_a, {}

    la = args.label_a or labels_a[0]
    lb = args.label_b or (labels_b[-1] if args.b else
                          [x for x in labels_a if x != la][0])
    if la == lb:
        raise SystemExit(f"腕ラベルが同一 ({la})。--label-a/--label-b で指定を")

    pairs, by_opp = pair_up(games, la, lb)
    if not pairs:
        raise SystemExit("突き合わせ可能なペアが0件（バッテリーが違う可能性）")
    m = mcnemar(pairs)
    per_arm = summarize(games, [la, lb])

    print(f"=== ペア判定（オフライン join）: {la} vs {lb} ===")
    print(f"  バッテリー: base_seed={meta_a.get('battery', {}).get('base_seed')} "
          f"/ {len(pairs)}ペア（{args.a}{' + ' + args.b if args.b else ''}）")
    for lab in (la, lb):
        a = per_arm[lab]
        print(f"  [{lab}] {100*a['winrate']:.2f}% [{100*a['ci95'][0]:.1f},{100*a['ci95'][1]:.1f}] "
              f"({a['wins']}/{a['games']})")
    print(f"  分割表: 両勝 {m['n11']} / {la}のみ {m['n10_A_only']} / {lb}のみ {m['n01_B_only']} "
          f"/ 両負 {m['n00']}   不一致 {m['discordant']} ({100*m['discordant']/m['n_pairs']:.1f}%)")
    print(f"  差 {100*m['diff_A_minus_B']:+.2f}pt  95%CI [{100*m['ci95_paired'][0]:+.2f}, "
          f"{100*m['ci95_paired'][1]:+.2f}]  z={m['z']:+.2f} p={m['p_value']:.4g} ({m['method']})")
    print(f"  ρ={m['rho_pair_corr']:+.3f}  実効MDE(95%CI半幅): ペア ±{m['mde_ci95_paired_pt']:.2f}pt "
          f"/ 非ペア同n ±{m['mde_ci95_unpaired_pt']:.2f}pt ＝ **{m['variance_reduction_x']:.2f}倍**")
    print(f"  検出力80%のMDE(ペア): ±{m['mde_power80_paired_pt']:.2f}pt")
    print("  --- 対面別 ---")
    for opp, mm in by_opp.items():
        print(f"   {opp:26s} 差 {100*mm['diff_A_minus_B']:+6.2f}pt  不一致 {mm['discordant']:4d} "
              f"z={mm['z']:+5.2f} p={mm['p_value']:.3g}")

    if args.out:
        out = {"meta": {"arm_a": la, "arm_b": lb, "src_a": args.a, "src_b": args.b,
                        "battery": meta_a.get("battery", {}),
                        "arms": {**meta_a.get("arms", {}), **meta_b_arms}},
               "per_arm": per_arm, "mcnemar": m, "mcnemar_per_opponent": by_opp}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
