#!/usr/bin/env python
"""H8-W2: VetoGatePolicy（blueprint + EOT拒否権ゲート）をルールベース4種でL1評価。

eval_soft_distill.py と同一形式の勝率テーブル＋JSONに、介入統計（介入率・
候補間スコア差・決定あたり時間）を追加する。--shadow で介入せずgap分布のみ
収集でき、1回の実走からδ校正カーブ（δ→介入率）を引ける。

例（smoke）:
  python scripts/eval_veto_gate.py --deck Dragapult \
      --checkpoint decks/Dragapult/models/human_bc_all_v1.pt \
      --delta 0.10 --k 3 --games 10 --opponents dragapult --out /tmp/veto.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

# 並列ワーカ内の共有状態（プロセスごとに1回構築）
_W: dict = {}


def _make_policy(args: argparse.Namespace, deck: list[int]):
    from ptcg_rl.soft_distill_v3.veto_gate import VetoGatePolicy

    return VetoGatePolicy(
        blueprint=args.checkpoint,
        our_deck=deck,
        value_source=args.value_source,
        value_ckpt=args.value_ckpt,
        catalog=args.catalog,
        k=args.k,
        p_floor_ratio=args.p_floor_ratio,
        delta=args.delta,
        n_det=args.n_det,
        time_cap_s=args.time_cap,
        min_gate_time_s=args.min_gate_time,
        early_bc_turns=args.early_bc_turns,
        history_events=args.history_events,
        device=args.device,
        seed=args.seed,
        shadow=args.shadow,
    )


def _blank_acc() -> dict:
    return {
        "wins": 0, "losses": 0, "draws": 0, "turns": [], "prizes": [],
        "gate_scalars": {}, "gaps": [], "intervention_gaps": [],
    }


def _merge_gate(acc: dict, scalars: dict, gaps: list, igaps: list) -> None:
    for key, value in scalars.items():
        if key == "max_decision_time_s":
            acc["gate_scalars"][key] = max(
                acc["gate_scalars"].get(key, 0.0), value
            )
        else:
            acc["gate_scalars"][key] = acc["gate_scalars"].get(key, 0) + value
    acc["gaps"].extend(gaps)
    acc["intervention_gaps"].extend(igaps)


def _finalize(acc: dict, games: int) -> dict:
    s = acc["gate_scalars"]
    decisions = max(int(s.get("decisions", 0)), 1)
    gated = max(int(s.get("gated", 0)), 1)
    gaps = sorted(acc["gaps"])

    def _q(p: float) -> float:
        if not gaps:
            return 0.0
        return float(gaps[min(len(gaps) - 1, int(p * len(gaps)))])

    gate = {
        **{k: (float(v) if isinstance(v, float) else int(v))
           for k, v in s.items()},
        "gate_rate": s.get("gated", 0) / decisions,
        "intervention_rate": s.get("interventions", 0) / decisions,
        "intervention_rate_gated": s.get("interventions", 0) / gated,
        "shadow_intervention_rate": s.get("shadow_interventions", 0) / decisions,
        "mean_time_per_decision_s": s.get("total_time_s", 0.0) / decisions,
        "mean_time_per_gated_s": s.get("gated_time_s", 0.0) / gated,
        "gap_mean": s.get("gap_sum", 0.0) / max(s.get("gap_count", 0), 1),
        "gap_p50": _q(0.50),
        "gap_p90": _q(0.90),
        "gap_p99": _q(0.99),
        "gap_max": (gaps[-1] if gaps else 0.0),
        "intervention_gaps": [float(x) for x in acc["intervention_gaps"]],
    }
    return {
        "games": games,
        "wins": acc["wins"], "losses": acc["losses"], "draws": acc["draws"],
        "winrate": acc["wins"] / max(games, 1),
        "mean_turns": float(np.mean(acc["turns"])) if acc["turns"] else 0.0,
        "mean_prizes_taken": (
            float(np.mean(acc["prizes"])) if acc["prizes"] else 0.0
        ),
        "gate": gate,
    }


def _play(learner, opponent_policy, opp_deck, deck, side: int):
    """1試合実行し (outcome, turns, prizes_taken) を返す。"""
    from ptcg_rl.envs import play_game

    learner.reset()
    if side == 0:
        result = play_game(learner, opponent_policy, deck, deck1=opp_deck)
    else:
        result = play_game(opponent_policy, learner, opp_deck, deck1=deck)
    if result.winner < 0:
        outcome = "draw"
    elif result.winner == side:
        outcome = "win"
    else:
        outcome = "loss"
    final = result.final_obs or {}
    players = (final.get("current") or {}).get("players") or [{}, {}]
    prize = players[side].get("prize") or []
    return outcome, int(result.turns), 6 - len(prize)


# --- 並列モード -------------------------------------------------------------

def _init_worker(args: argparse.Namespace) -> None:
    import torch
    torch.set_num_threads(1)
    global _W
    from ptcg_rl.envs import load_deck
    from ptcg_rl.eval.rule_based_opponents import load_opponent

    deck = load_deck(f"decks/{args.deck}/deck.csv")
    _W = {
        "args": args,
        "deck": deck,
        "opponents": {},
        "learners": {},
        "load_opponent": load_opponent,
    }


def _play_one(task: tuple[str, int]) -> tuple:
    name, game_index = task
    args = _W["args"]
    if name not in _W["learners"]:
        _W["opponents"][name] = _W["load_opponent"](name)
        _W["learners"][name] = _make_policy(args, _W["deck"])
    opp_deck, opp_policy = _W["opponents"][name]
    learner = _W["learners"][name]

    before = learner.stats.scalar_snapshot()
    n_gaps = len(learner.stats.gaps)
    n_igaps = len(learner.stats.intervention_gaps)
    outcome, turns, prizes = _play(
        learner, opp_policy, opp_deck, _W["deck"], game_index % 2
    )
    after = learner.stats.scalar_snapshot()
    delta = {
        k: (after[k] if k == "max_decision_time_s" else after[k] - before[k])
        for k in after
    }
    return (
        name, outcome, turns, prizes, delta,
        list(learner.stats.gaps[n_gaps:]),
        list(learner.stats.intervention_gaps[n_igaps:]),
    )


def _run_parallel(args: argparse.Namespace, names: list[str]) -> dict:
    import concurrent.futures as cf
    import multiprocessing as mp

    tasks = [(name, gi) for name in names for gi in range(args.games)]
    total = len(tasks)
    acc = {name: _blank_acc() for name in names}
    done = {name: 0 for name in names}
    completed = 0
    start = time.perf_counter()
    ctx = mp.get_context("spawn")
    print(f"[並列] workers={args.workers} tasks={total} 起動中…", flush=True)
    with cf.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=ctx,
        initializer=_init_worker, initargs=(args,),
    ) as ex:
        futures = [ex.submit(_play_one, t) for t in tasks]
        for fut in cf.as_completed(futures):
            name, outcome, turns, prizes, delta, gaps, igaps = fut.result()
            a = acc[name]
            a["wins" if outcome == "win"
              else "losses" if outcome == "loss" else "draws"] += 1
            a["turns"].append(turns)
            a["prizes"].append(prizes)
            _merge_gate(a, delta, gaps, igaps)
            done[name] += 1
            completed += 1
            if args.progress_every and (
                completed % args.progress_every == 0 or completed == total
            ):
                elapsed = time.perf_counter() - start
                rate = completed / max(elapsed, 1e-9)
                print(
                    f"  {completed}/{total} 完了 | {name}: "
                    f"{done[name]}/{args.games} "
                    f"勝率{a['wins'] / max(done[name], 1):.1%} | "
                    f"{rate * 60:.1f}戦/分 "
                    f"ETA{(total - completed) / max(rate, 1e-9) / 60:.1f}分",
                    flush=True,
                )
    return {name: _finalize(acc[name], args.games) for name in names}


# --- 逐次モード -------------------------------------------------------------

def _run_sequential(args: argparse.Namespace, names: list[str]) -> dict:
    from ptcg_rl.envs import load_deck
    from ptcg_rl.eval.rule_based_opponents import load_opponent

    deck = load_deck(f"decks/{args.deck}/deck.csv")
    results: dict[str, dict] = {}
    for name in names:
        opp_deck, opp_policy = load_opponent(name)
        learner = _make_policy(args, deck)  # 相手ごとに統計を仕切り直す
        acc = _blank_acc()
        print(f"\n[{name}] 開始 ({args.games}戦)…", flush=True)
        opp_start = time.perf_counter()
        for game_index in range(args.games):
            outcome, turns, prizes = _play(
                learner, opp_policy, opp_deck, deck, game_index % 2
            )
            acc["wins" if outcome == "win"
                else "losses" if outcome == "loss" else "draws"] += 1
            acc["turns"].append(turns)
            acc["prizes"].append(prizes)
            done = game_index + 1
            if args.progress_every and (
                done % args.progress_every == 0 or done == args.games
            ):
                st = learner.stats
                elapsed = time.perf_counter() - opp_start
                spg = elapsed / done
                print(
                    f"  [{name}] {done}/{args.games} "
                    f"勝率{acc['wins'] / done:.1%} | {spg:.1f}s/戦 "
                    f"ETA{spg * (args.games - done) / 60:.1f}分 | "
                    f"決定{st.decisions} gate={st.gated} "
                    f"介入={st.interventions}"
                    f"(shadow={st.shadow_interventions}) "
                    f"平均{st.total_time_s / max(st.decisions, 1) * 1e3:.0f}ms/決定",
                    flush=True,
                )
        _merge_gate(
            acc, learner.stats.scalar_snapshot(),
            learner.stats.gaps, learner.stats.intervention_gaps,
        )
        results[name] = _finalize(acc, args.games)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Dragapult")
    ap.add_argument(
        "--checkpoint",
        default="decks/Dragapult/models/human_bc_all_v1.pt",
        help="blueprint（SoftDistillV3系 BC/PPO checkpoint）",
    )
    ap.add_argument("--value-source", choices=["v3", "rank", "veot"],
                    default="v3",
                    help="ターン末価値源: v3=SoftDistillV3 value_head / "
                         "rank=ランキング葉 / veot=EOT勝率メーター")
    ap.add_argument("--value-ckpt", default=None,
                    help="価値源checkpoint（省略時は--checkpointと同一=v3のみ可）")
    ap.add_argument("--delta", type=float, default=0.10,
                    help="差し替え閾値。価値スケール[-1,1]なので勝率差5pt≈0.10")
    ap.add_argument("--k", type=int, default=3, help="blueprint上位候補数")
    ap.add_argument("--p-floor-ratio", type=float, default=0.03,
                    help="prior足切り比（DeepNash式 p>=ratio*p_top1）")
    ap.add_argument("--n-det", type=int, default=2,
                    help="決定化本数（全候補で共有=CRN）")
    ap.add_argument("--time-cap", type=float, default=3.0,
                    help="1決定の壁時計上限秒（超過は未評価候補を捨てtop-1優先）")
    ap.add_argument("--min-gate-time", type=float, default=0.3,
                    help="実効上限がこれ未満ならゲート自体をスキップ")
    ap.add_argument("--early-bc-turns", type=int, default=0,
                    help="このターン未満はゲートせずblueprint（0=全ターン）")
    ap.add_argument("--shadow", action="store_true",
                    help="介入せずgap分布・介入していたはずの率のみ収集（δ校正用）")
    ap.add_argument("--catalog", default="configs/meta_decks.yaml")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--opponents", default=None,
                    help="カンマ区切り相手名（既定=公式4種）")
    ap.add_argument("--workers", type=int, default=1,
                    help="試合のプロセス並列数（>1で並列）")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--history-events", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--progress-every", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.opponents:
        names = [x.strip() for x in args.opponents.split(",") if x.strip()]
    else:
        from ptcg_rl.eval.rule_based_opponents import OPPONENT_NAMES
        names = list(OPPONENT_NAMES)

    print("\n=== ポリシー評価 (VetoGate: blueprint + EOT拒否権) ===")
    print(f"  デッキ         : {args.deck}")
    print(f"  blueprint      : {args.checkpoint}")
    print(f"  価値源         : {args.value_source} "
          f"({args.value_ckpt or args.checkpoint})")
    print(f"  gate           : k={args.k} p_floor={args.p_floor_ratio} "
          f"delta={args.delta} n_det={args.n_det} "
          f"time_cap={args.time_cap}s early_bc={args.early_bc_turns} "
          f"shadow={args.shadow}")
    print(f"  試合数/相手    : {args.games} | workers={args.workers} "
          f"device={args.device}")

    if args.workers > 1:
        results = _run_parallel(args, names)
    else:
        results = _run_sequential(args, names)

    print(f"\n{'対戦相手':<22} {'勝率':>6}  {'介入率':>7}  {'ms/決定':>8}  "
          f"{'s/gate':>6}")
    print("-" * 64)
    for name, res in results.items():
        g = res["gate"]
        print(
            f"  {name:<20} {res['winrate']:>5.1%}  "
            f"{g['intervention_rate']:>6.2%}  "
            f"{g['mean_time_per_decision_s'] * 1e3:>7.1f}  "
            f"{g['mean_time_per_gated_s']:>6.2f}  "
            f"({res['wins']}/{res['games']}) "
            f"介入{g['interventions']}/決定{g['decisions']} "
            f"lethal={g['lethal_overrides']}"
        )
    mean = float(np.mean([x["winrate"] for x in results.values()]))
    total_dec = sum(r["gate"]["decisions"] for r in results.values())
    total_int = sum(r["gate"]["interventions"] for r in results.values())
    total_shadow = sum(
        r["gate"]["shadow_interventions"] for r in results.values()
    )
    print(f"\n  平均勝率 (有効対戦相手): {mean:.1%}")
    print(f"  全体介入率: {total_int / max(total_dec, 1):.2%} "
          f"(shadow: {total_shadow / max(total_dec, 1):.2%}) "
          f"[目標帯 2〜5%]")
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **results,
            "_config": {
                "deck": args.deck,
                "checkpoint": args.checkpoint,
                "value_source": args.value_source,
                "value_ckpt": args.value_ckpt or args.checkpoint,
                "delta": args.delta,
                "k": args.k,
                "p_floor_ratio": args.p_floor_ratio,
                "n_det": args.n_det,
                "time_cap_s": args.time_cap,
                "early_bc_turns": args.early_bc_turns,
                "shadow": args.shadow,
                "games": args.games,
                "seed": args.seed,
            },
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"saved -> {path}")


if __name__ == "__main__":
    main()
