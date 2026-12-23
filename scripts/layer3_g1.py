#!/usr/bin/env python
"""G1: ラベル生成器の同値性検査（層3の最初の関門の前提）。

検査するのは3点。どれか1つでも落ちたらラベルを1件も作ってはいけない。

**G1-A 強制経路の同値性**
  「教師の実選択を強制した試合」＝「教師そのままの試合」。
  決定単位（観測指紋・全候補スコア・教師の選択・実際に打った手）で突き合わせ、
  不一致 0 を要求する。強制がビルダー/推論経路を汚していないことの証拠。

**G1-B タイブレーク同値性**
  教師の出力を `last_option_scores` から `topk_stable` 規約（安定ソート・同点は
  小さい index 優先）で再構成し、教師の実出力と全決定一致することを要求する。
  ここが割れると Δ=0 でも別の試合になる（2026-08-08 実測: 191決定中20件）。
  さらに `model.topk_stable` の実装そのものと順位が一致することも確かめる。

**G1-C インスタンス再利用の安全性**
  同じ教師インスタンスで別の試合を挟んでから同じ試合を再走し、決定列が
  1ビットも変わらないこと（試合間の簿記リセットが効いていること）。

**G1-D 強制の陰性対照（G1-A を空虚にしないための対照）**
  G1-A は「教師の選択を強制」なので、hook が黙って無視されていても通ってしまう。
  そこで1決定だけ**教師と違う手（順位1）**を強制し、試合が実際に分岐すること・
  例外なく完走することを確かめる。ラベル生成が使うのはまさにこの経路である。

使い方:
  .venv/bin/python scripts/layer3_g1.py --opponents @legacy9 --seeds 4 \
      --out results/board_reading/layer3_g1.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def _run_opponent(task: dict) -> dict:
    """1相手ぶん（seeds本）を1ワーカで検査する。"""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["PTCG_SDK_DIR"] = str(_REPO / "engine_seeded" / "sdk")
    import torch
    torch.set_num_threads(1)
    if str(_REPO / "src") not in sys.path:
        sys.path.insert(0, str(_REPO / "src"))

    from ptcg_rl.board_reading.layer3 import teacher_state as TS
    from ptcg_rl.board_reading.layer3.carrier import run_carrier, teacher_deck
    from ptcg_rl.soft_distill_v3.model import topk_stable
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances

    opponent = task["opponent"]
    seeds = task["seeds"]
    deck = teacher_deck()
    # 2体読む: A は「教師そのまま」、B は「強制」。別インスタンスにすることで
    # 片方の簿記がもう片方へ漏れていないことも同時に検査できる。
    t_a, t_b, t_c = load_teacher_instances("HydrapplePathA/rulebase", n=3)
    cache_a: dict = {}
    cache_b: dict = {}
    cache_c: dict = {}

    games: list[dict] = []
    for seed, side in seeds:
        # --- run A: 教師そのまま ---
        ra = run_carrier(opponent, seed, side, t_a, deck=deck, opponent_cache=cache_a)

        # --- run B: run A の選択を強制 ---
        script = [row["teacher_choice"] for row in ra.trace]

        def hook(view, _script=script):
            return _script[view.index] if view.index < len(_script) else None

        rb = run_carrier(opponent, seed, side, t_b, deck=deck, hook=hook,
                         opponent_cache=cache_b)

        # --- G1-A 決定単位の突き合わせ ---
        mismatches: list[dict] = []
        n_cmp = min(len(ra.trace), len(rb.trace))
        for i in range(n_cmp):
            a, b = ra.trace[i], rb.trace[i]
            bad = [k for k in ("digest", "scores", "teacher_choice", "played",
                               "ctx", "n", "min", "max", "turn")
                   if a[k] != b[k]]
            if bad:
                mismatches.append({"i": i, "fields": bad,
                                   "a": {k: a[k] for k in bad},
                                   "b": {k: b[k] for k in bad}})
        if len(ra.trace) != len(rb.trace):
            mismatches.append({"i": -1, "fields": ["n_decisions"],
                               "a": len(ra.trace), "b": len(rb.trace)})
        game_level = {
            "winner": (ra.winner, rb.winner), "turns": (ra.turns, rb.turns),
            "steps": (ra.steps, rb.steps),
        }
        game_mismatch = [k for k, (x, y) in game_level.items() if x != y]

        # --- G1-B タイブレーク再構成 ---
        tb_bad: list[dict] = []
        rank_bad: list[dict] = []
        for row in ra.trace:
            sc = row["scores"]
            if len(sc) != row["n"]:
                tb_bad.append({"i": row["i"], "why": "score_len",
                               "len": len(sc), "n": row["n"]})
                continue
            rec = TS.reconstruct_output(sc, row["min"], row["max"], row["ctx"])
            if rec != row["teacher_choice"]:
                tb_bad.append({"i": row["i"], "ctx": row["ctx"],
                               "rec": rec, "teacher": row["teacher_choice"],
                               "scores": sc})
            # topk_stable（推論側の実装）と順位が一致するか
            k = len(row["teacher_choice"])
            if k > 0:
                ts = topk_stable(torch.tensor(sc, dtype=torch.float32), k)
                ours = TS.stable_rank(sc)[:k]
                if ts != ours:
                    rank_bad.append({"i": row["i"], "topk_stable": ts,
                                     "stable_rank": ours, "scores": sc})

        # --- G1-D 陰性対照: 1決定だけ順位1を強制して分岐することを確かめる ---
        alt_i, alt_act = -1, None
        for row in ra.trace:
            if row["n"] >= 2 and len(row["teacher_choice"]) == 1 and row["max"] == 1:
                rank = TS.stable_rank(row["scores"])
                if len(rank) >= 2 and rank[1] != row["teacher_choice"][0]:
                    alt_i, alt_act = row["i"], [rank[1]]
                    break
        control: dict = {"decision": alt_i}
        if alt_i >= 0:
            def hook_alt(view, _i=alt_i, _a=alt_act, _s=script):
                if view.index == _i:
                    return _a
                return None       # 以降は強制しない＝分岐後は教師が素で打つ

            try:
                rd = run_carrier(opponent, seed, side, t_b, deck=deck,
                                 hook=hook_alt, opponent_cache=cache_b)
                same_prefix = all(ra.trace[i]["digest"] == rd.trace[i]["digest"]
                                  for i in range(min(alt_i, len(rd.trace))))
                diverged = (len(rd.trace) != len(ra.trace)
                            or any(ra.trace[i] != rd.trace[i]
                                   for i in range(min(len(ra.trace), len(rd.trace)))))
                control.update({"ok": True, "same_prefix": bool(same_prefix),
                                "diverged": bool(diverged),
                                "winner": rd.winner, "n_decisions": rd.n_decisions,
                                "forced": rd.forced})
            except Exception as exc:                       # noqa: BLE001
                control.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

        games.append({
            "opponent": opponent, "seed": seed, "side": side,
            "n_decisions": ra.n_decisions, "turns": ra.turns,
            "winner": ra.winner, "control": control,
            "n_mismatch": len(mismatches), "mismatch": mismatches[:5],
            "game_mismatch": game_mismatch,
            "n_tiebreak_bad": len(tb_bad), "tiebreak_bad": tb_bad[:5],
            "n_rank_bad": len(rank_bad), "rank_bad": rank_bad[:5],
        })

    # --- G1-C インスタンス再利用（別試合を挟んでから同じ試合を再走） ---
    reuse: list[dict] = []
    if seeds:
        seed0, side0 = seeds[0]
        first = run_carrier(opponent, seed0, side0, t_c, deck=deck,
                            opponent_cache=cache_c)
        for seed, side in seeds[1:]:
            run_carrier(opponent, seed, side, t_c, deck=deck, opponent_cache=cache_c)
        again = run_carrier(opponent, seed0, side0, t_c, deck=deck,
                            opponent_cache=cache_c)
        diff = [i for i in range(min(len(first.trace), len(again.trace)))
                if first.trace[i] != again.trace[i]]
        reuse.append({
            "seed": seed0, "side": side0,
            "n_decisions": (first.n_decisions, again.n_decisions),
            "n_diff": len(diff) + abs(len(first.trace) - len(again.trace)),
            "first_diff": diff[:3],
        })
    return {"opponent": opponent, "games": games, "reuse": reuse}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponents", default="@legacy9")
    ap.add_argument("--seeds", type=int, default=4, help="相手あたりのシード数")
    ap.add_argument("--base-seed", type=int, default=20260810)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--out", default="results/board_reading/layer3_g1.json")
    args = ap.parse_args()

    if args.opponents.startswith("@"):
        from ptcg_rl.eval.opponent_pool import load_pool_set
        opponents = load_pool_set(str(_REPO / "configs/opponent_pool.yaml"),
                                  args.opponents[1:])
    else:
        opponents = [s.strip() for s in args.opponents.split(",") if s.strip()]

    tasks = []
    for oi, opp in enumerate(opponents):
        seeds = [(args.base_seed + oi * 1000 + i, i % 2) for i in range(args.seeds)]
        tasks.append({"opponent": opp, "seeds": seeds})

    print(f"=== G1 同値性検査 ===")
    print(f"  {len(opponents)}相手 × {args.seeds}シード = "
          f"{len(opponents)*args.seeds}試合 ×（A/B/再利用）", flush=True)

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(_run_opponent, tasks):
            results.append(r)
            g = r["games"]
            mm = sum(x["n_mismatch"] for x in g) + sum(len(x["game_mismatch"]) for x in g)
            tb = sum(x["n_tiebreak_bad"] for x in g)
            rk = sum(x["n_rank_bad"] for x in g)
            ru = sum(x["n_diff"] for x in r["reuse"])
            dec = sum(x["n_decisions"] for x in g)
            cd = sum(1 for x in g if x["control"].get("diverged"))
            ce = sum(1 for x in g if x["control"].get("ok") is False)
            print(f"  [{r['opponent']:26s}] 決定{dec:5d}  A/B不一致={mm}  "
                  f"タイブレーク不一致={tb}  順位不一致={rk}  再利用差={ru}  "
                  f"対照 分岐{cd}/{len(g)} 例外{ce}", flush=True)

    all_games = [g for r in results for g in r["games"]]
    total = {
        "n_games": len(all_games),
        "n_decisions": sum(g["n_decisions"] for g in all_games),
        "ab_mismatch": sum(g["n_mismatch"] for g in all_games)
        + sum(len(g["game_mismatch"]) for g in all_games),
        "tiebreak_mismatch": sum(g["n_tiebreak_bad"] for g in all_games),
        "rank_mismatch": sum(g["n_rank_bad"] for g in all_games),
        "reuse_diff": sum(x["n_diff"] for r in results for x in r["reuse"]),
        "control_games": sum(1 for g in all_games if g["control"]["decision"] >= 0),
        "control_diverged": sum(1 for g in all_games if g["control"].get("diverged")),
        "control_prefix_ok": sum(1 for g in all_games
                                 if g["control"].get("same_prefix")),
        "control_errors": sum(1 for g in all_games
                              if g["control"].get("ok") is False),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    total["PASS"] = (total["ab_mismatch"] == 0 and total["tiebreak_mismatch"] == 0
                     and total["rank_mismatch"] == 0 and total["reuse_diff"] == 0
                     and total["control_errors"] == 0
                     and total["control_diverged"] == total["control_games"]
                     and total["control_prefix_ok"] == total["control_games"])
    out = {"meta": {"opponents": opponents, "seeds_per_opponent": args.seeds,
                    "base_seed": args.base_seed,
                    "date": time.strftime("%Y-%m-%d %H:%M:%S")},
           "total": total, "per_opponent": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("\n=== 総計 ===")
    print(json.dumps(total, ensure_ascii=False, indent=1))
    print(f"保存: {args.out}")
    sys.exit(0 if total["PASS"] else 1)


if __name__ == "__main__":
    main()
