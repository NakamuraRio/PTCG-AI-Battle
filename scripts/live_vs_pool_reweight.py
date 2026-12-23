"""ライブ実測と9体プール値の対応づけ（子A・問1への回答生成）。

問い: 「ローカル9体プール49.7%/50.8%は、ライブで何点相当か」

方法（3つの角度から挟む）:
  A. **素の比較**: ライブ勝率とプール勝率を直接ぶつける（対面分布が違うので参考値）
  B. **分布リウェイト**: プールの対面別勝率を **ライブで実際に遭遇した頻度** で
     重み付け直す。「もしライブがプールの相手だけで構成されていたら」の期待勝率＝
     プール値を実メタ分布へ翻訳した値。ここからのズレが「プールに無い相手」の寄与
  C. **レート経済**: 勝率でなくμの増減で見る。Kaggleのレートは相手の強さで
     重み付けされるので、同じ勝率でも純益が変わる（実測で符号が逆転する）

使い方:
  .venv/bin/python scripts/live_vs_pool_reweight.py \
      --live results/live_v8_analysis_20260807.json \
             results/live_v9plan4_analysis_20260807.json \
      --pool results/hydv31_portQ_base_merged.json \
      --out results/live_vs_pool_20260807.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z, ph = 1.96, k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    m = z * sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return [round((c - m) / d, 4), round((c + m) / d, 4)]


def two_prop_z(k1, n1, k2, n2) -> float | None:
    """2標本比率のz（プール実測は桁違いにnが大きいので実質1標本検定に近い）。"""
    if not n1 or not n2:
        return None
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return round((p1 - p2) / se, 2) if se else None


def analyze_one(live: dict, pool: dict) -> dict:
    s = live["summary"]
    mus = s["matchups"]
    per_opp = pool["per_opponent"]
    n, w = s["games"], s["wins"]

    # --- B. 分布リウェイト ---
    in_games = sum(v["games"] for v in mus.values() if v["in_pool"])
    exp_wins = sum(v["games"] * per_opp[v["pool_key"]]["winrate"]
                   for v in mus.values() if v["in_pool"])
    reweighted = exp_wins / in_games if in_games else None
    actual_in = sum(v["wins"] for v in mus.values() if v["in_pool"])

    # プール外の実測
    off = s["off_pool"]

    # --- C. レート経済 ---
    eps = live["episodes"]
    winr = [e for e in eps if (e["my_reward"] or 0) > 0]
    lossr = [e for e in eps if (e["my_reward"] or 0) < 0]
    gain = sum(e["rating_delta"] or 0 for e in winr)
    drop = sum(e["rating_delta"] or 0 for e in lossr)
    # 相手が格下（自分のμ未満）だった試合の損得
    under = [e for e in eps if e.get("opp_score") is not None
             and e.get("my_before") is not None and e["opp_score"] < e["my_before"]]
    under_loss = [e for e in under if (e["my_reward"] or 0) < 0]

    # 対面ごとの ライブ vs プール 差
    deltas = []
    for k, v in mus.items():
        if not v["in_pool"]:
            continue
        deltas.append({
            "archetype": k, "pool_key": v["pool_key"], "live_games": v["games"],
            "live_winrate": v["winrate"], "pool_winrate": v["pool_winrate"],
            "delta_pt": round((v["winrate"] - v["pool_winrate"]) * 100, 1),
            "z_vs_pool": two_prop_z(v["wins"], v["games"],
                                    round(v["pool_winrate"] * v["pool_games"]), v["pool_games"]),
        })
    deltas.sort(key=lambda d: -d["live_games"])

    return {
        "label": s["label"],
        "A_raw": {
            "live_games": n, "live_winrate": s["winrate"], "live_ci95": s["winrate_ci95"],
            "pool_winrate": pool["aggregate"]["winrate"], "pool_games": pool["aggregate"]["games"],
            "z_live_vs_pool": two_prop_z(w, n, pool["aggregate"]["wins"], pool["aggregate"]["games"]),
        },
        "B_reweighted": {
            "note": "プールの対面別勝率をライブ遭遇頻度で重み付け＝プール値の実メタ翻訳",
            "in_pool_games": in_games,
            "pool_expected_winrate": round(reweighted, 4) if reweighted else None,
            "live_actual_in_pool": round(actual_in / in_games, 4) if in_games else None,
            "live_actual_ci95": wilson(actual_in, in_games),
            "delta_pt": round((actual_in / in_games - reweighted) * 100, 1) if in_games else None,
            "z": two_prop_z(actual_in, in_games, round(reweighted * in_games), in_games) if in_games else None,
            "off_pool_games": off["games"], "off_pool_winrate": off["winrate"],
            "off_pool_share": round(off["games"] / n, 3) if n else None,
            "off_pool_rating_sum": off["rating_sum"],
        },
        "C_rating": {
            "mu_start": s["rating_first"], "mu_end": s["rating_last"],
            "net": round((s["rating_last"] or 0) - (s["rating_first"] or 0), 1),
            "gain_from_wins": round(gain, 1), "loss_from_defeats": round(drop, 1),
            "mean_gain_per_win": round(gain / len(winr), 2) if winr else None,
            "mean_loss_per_defeat": round(drop / len(lossr), 2) if lossr else None,
            "games_vs_lower_rated": len(under),
            "losses_vs_lower_rated": len(under_loss),
            "rating_lost_to_lower_rated": round(sum(e["rating_delta"] or 0 for e in under_loss), 1),
        },
        "per_matchup_delta": deltas,
        "loss_clusters": s["loss_clusters"],
        "loss_cluster_rating": s["loss_cluster_rating"],
        "boss_suspect_rate": s["boss_suspect_rate"],
        "boss_turns": s["boss_turns_total"], "boss_suspect": s["boss_suspect_total"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", nargs="+", required=True)
    ap.add_argument("--pool", default="results/hydv31_portQ_base_merged.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pool = json.load(open(args.pool))
    lives = [json.load(open(p)) for p in args.live]
    out = {"pool_source": args.pool, "agents": [analyze_one(l, pool) for l in lives]}

    # 統合（ローカルで統計同一と確認済みの実体は束ねてnを稼ぐ）
    tg = sum(l["summary"]["games"] for l in lives)
    tw = sum(l["summary"]["wins"] for l in lives)
    arch = defaultdict(lambda: [0, 0])
    for l in lives:
        for k, v in l["summary"]["matchups"].items():
            arch[k][0] += v["games"]
            arch[k][1] += v["wins"]
    out["combined"] = {
        "note": "v8(49.71%)とv9plan4(49.84%)はローカルで統計同一（+0.13pt z=0.12）のため統合可",
        "games": tg, "wins": tw, "winrate": round(tw / tg, 4),
        "ci95": wilson(tw, tg),
        "z_vs_pool": two_prop_z(tw, tg, pool["aggregate"]["wins"], pool["aggregate"]["games"]),
        "by_archetype": {k: {"games": v[0], "wins": v[1], "winrate": round(v[1] / v[0], 3)}
                         for k, v in sorted(arch.items(), key=lambda kv: -kv[1][0])},
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))

    for a in out["agents"]:
        print(f"\n===== {a['label']} =====")
        A, B, Cc = a["A_raw"], a["B_reweighted"], a["C_rating"]
        print(f"A 素の比較   : ライブ {A['live_winrate']:.1%} ({A['live_games']}戦) {A['live_ci95']} "
              f"vs プール {A['pool_winrate']:.1%} ({A['pool_games']}戦)  z={A['z_live_vs_pool']}")
        print(f"B リウェイト : プール値をライブ分布へ翻訳 = {B['pool_expected_winrate']:.1%} / "
              f"同じ相手での実測 = {B['live_actual_in_pool']:.1%} ({B['in_pool_games']}戦) "
              f"差{B['delta_pt']:+.1f}pt z={B['z']}")
        print(f"             プール外 {B['off_pool_games']}戦（{B['off_pool_share']:.0%}）"
              f"勝率{B['off_pool_winrate']:.1%} Δμ{B['off_pool_rating_sum']:+.1f}")
        print(f"C レート経済 : μ {Cc['mu_start']:.0f}→{Cc['mu_end']:.1f} (純{Cc['net']:+.1f}) "
              f"勝ち平均{Cc['mean_gain_per_win']:+.1f} / 負け平均{Cc['mean_loss_per_defeat']:+.1f}")
        print(f"             格下相手 {Cc['games_vs_lower_rated']}戦中 {Cc['losses_vs_lower_rated']}敗 "
              f"= Δμ{Cc['rating_lost_to_lower_rated']:+.1f}")
        print(f"ボス誤ターゲット: {a['boss_suspect']}/{a['boss_turns']} = {a['boss_suspect_rate']}")
    c = out["combined"]
    print(f"\n===== 統合 {c['games']}戦 {c['wins']}W = {c['winrate']:.1%} {c['ci95']} "
          f"vs プール49.71%: z={c['z_vs_pool']} =====")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
