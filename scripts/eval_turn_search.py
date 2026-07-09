#!/usr/bin/env python
"""H5 本実装の評価: ターン境界PUCT探索エージェントを4相手で対戦評価。

REQUIREMENTS §8.7.4。human_bc_v1 を prior、iql_turn_phi_v1 を葉評価Vに用いた
ターン境界PUCTで自分の手を選び、公式ルールベース4種と対戦して L1 を測る。
出力は eval_soft_distill と同一形式（勝率テーブル＋JSON）。

--workers N で試合をプロセス並列化（単サンプル推論のためCPU多コアが有効。
各ワーカがモデルを1回ロードし担当ゲームを回す）。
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

# ワーカ内で構築したモデル一式を保持（プロセスごと1回）
_W: dict = {}


def _build(args: argparse.Namespace) -> dict:
    from ptcg_rl.envs import load_deck
    from ptcg_rl.eval.rule_based_opponents import load_all_opponents, load_opponent
    from ptcg_rl.mcts_expert.belief import DeckBelief
    from ptcg_rl.mcts_expert.catalog import DeckCatalog
    from ptcg_rl.mcts_expert.evaluator import V3Evaluator
    from ptcg_rl.mcts_expert.turn_puct import TurnPUCTSearcher
    from ptcg_rl.mcts_expert.turn_rollout import make_judge_value_fn

    deck = load_deck(f"decks/{args.deck}/deck.csv")
    policy_eval = V3Evaluator(args.policy, device=args.device)
    judge_v = make_judge_value_fn(args.judge, device=args.device)
    belief = DeckBelief(DeckCatalog.from_yaml(args.catalog), seed=args.seed)
    searcher = TurnPUCTSearcher(
        policy_eval, judge_v, belief, deck,
        cfg={
            "max_actions": args.max_actions,
            "opponent_max_actions": args.opponent_max_actions,
        },
        history_events=args.history_events,
    )
    if args.opponents:
        names = [x.strip() for x in args.opponents.split(",") if x.strip()]
        opponents = {n: load_opponent(n) for n in names}
    else:
        opponents = load_all_opponents()
    return {
        "args": args, "deck": deck, "policy_eval": policy_eval,
        "searcher": searcher, "opponents": opponents,
    }


def _opponent_names(args: argparse.Namespace) -> list[str]:
    if args.opponents:
        return [x.strip() for x in args.opponents.split(",") if x.strip()]
    from ptcg_rl.eval.rule_based_opponents import OPPONENT_NAMES
    return list(OPPONENT_NAMES)


def _init_worker(args: argparse.Namespace) -> None:
    import torch
    torch.set_num_threads(1)  # プロセス並列時のスレッド過剰を防ぐ
    global _W
    _W = _build(args)


def _play_one(task: tuple[str, int]) -> tuple:
    from ptcg_rl.envs import play_game
    from ptcg_rl.mcts_expert.turn_puct import TurnSearchPolicy

    name, game_index = task
    a = _W["args"]
    deck = _W["deck"]
    opp_deck, opp_policy = _W["opponents"][name]
    learner = TurnSearchPolicy(
        _W["searcher"], _W["policy_eval"], history_events=a.history_events,
        time_budget_s=a.time_budget, n_det=a.n_det, sims_per_det=a.sims,
    )
    side = game_index % 2
    if side == 0:
        result = play_game(learner, opp_policy, deck, deck1=opp_deck)
    else:
        result = play_game(opp_policy, learner, opp_deck, deck1=deck)
    if result.winner < 0:
        outcome = "draw"
    elif result.winner == side:
        outcome = "win"
    else:
        outcome = "loss"
    final = result.final_obs or {}
    players = (final.get("current") or {}).get("players") or [{}, {}]
    prize = players[side].get("prize") or []
    return (name, outcome, int(result.turns), 6 - len(prize),
            learner.searches, learner.fallbacks, learner.cache_hits)


def _blank_acc() -> dict:
    return {"wins": 0, "losses": 0, "draws": 0, "turns": [], "prizes": [],
            "searches": 0, "fallbacks": 0, "cache_hits": 0}


def _apply(
    acc: dict, outcome: str, turns: int, ptk: int, s: int, f: int, ch: int = 0
) -> None:
    if outcome == "win":
        acc["wins"] += 1
    elif outcome == "loss":
        acc["losses"] += 1
    else:
        acc["draws"] += 1
    acc["turns"].append(turns)
    acc["prizes"].append(ptk)
    acc["searches"] += s
    acc["fallbacks"] += f
    acc["cache_hits"] += ch


def _finalize(acc: dict, games: int) -> dict:
    return {
        "games": games,
        "wins": acc["wins"], "losses": acc["losses"], "draws": acc["draws"],
        "winrate": acc["wins"] / max(games, 1),
        "mean_turns": float(np.mean(acc["turns"])) if acc["turns"] else 0.0,
        "mean_prizes_taken": float(np.mean(acc["prizes"])) if acc["prizes"] else 0.0,
        "searches": acc["searches"], "fallbacks": acc["fallbacks"],
        "cache_hits": acc["cache_hits"],
    }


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
    print(f"[並列] workers={args.workers} tasks={total} 起動中（各ワーカがモデルをロード）…",
          flush=True)
    with cf.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=ctx,
        initializer=_init_worker, initargs=(args,),
    ) as ex:
        futures = [ex.submit(_play_one, t) for t in tasks]
        for fut in cf.as_completed(futures):
            name, outcome, turns, ptk, s, f, ch = fut.result()
            _apply(acc[name], outcome, turns, ptk, s, f, ch)
            done[name] += 1
            completed += 1
            if args.progress_every and (completed % args.progress_every == 0 or completed == total):
                elapsed = time.perf_counter() - start
                rate = completed / max(elapsed, 1e-9)
                eta = (total - completed) / max(rate, 1e-9)
                a = acc[name]
                print(
                    f"  {completed}/{total} 完了 | {name}: {done[name]}/{args.games} "
                    f"勝率{a['wins'] / max(done[name], 1):.1%} | "
                    f"{rate * 60:.1f}戦/分 経過{elapsed / 60:.1f}分 ETA{eta / 60:.1f}分",
                    flush=True,
                )
    return {name: _finalize(acc[name], args.games) for name in names}


def _run_sequential(args: argparse.Namespace, built: dict) -> dict:
    from ptcg_rl.envs import play_game
    from ptcg_rl.mcts_expert.turn_puct import TurnSearchPolicy

    deck = built["deck"]
    results: dict[str, dict] = {}
    for name, (opponent_deck, opponent_policy) in built["opponents"].items():
        acc = _blank_acc()
        learner = TurnSearchPolicy(
            built["searcher"], built["policy_eval"],
            history_events=args.history_events, time_budget_s=args.time_budget,
            n_det=args.n_det, sims_per_det=args.sims,
        )
        print(f"\n[{name}] 開始 ({args.games}戦)…", flush=True)
        opp_start = time.perf_counter()
        for game_index in range(args.games):
            learner.reset()
            side = game_index % 2
            if side == 0:
                result = play_game(learner, opponent_policy, deck, deck1=opponent_deck)
            else:
                result = play_game(opponent_policy, learner, opponent_deck, deck1=deck)
            outcome = ("draw" if result.winner < 0
                       else ("win" if result.winner == side else "loss"))
            final = result.final_obs or {}
            players = (final.get("current") or {}).get("players") or [{}, {}]
            prize = players[side].get("prize") or []
            _apply(acc, outcome, int(result.turns), 6 - len(prize),
                   learner.searches, learner.fallbacks, learner.cache_hits)
            done = game_index + 1
            if args.progress_every and (done % args.progress_every == 0 or done == args.games):
                elapsed = time.perf_counter() - opp_start
                spg = elapsed / done
                eta = spg * (args.games - done)
                fb_rate = acc["fallbacks"] / max(acc["searches"] + acc["fallbacks"], 1)
                hit_rate = acc["cache_hits"] / max(acc["searches"] + acc["cache_hits"], 1)
                print(
                    f"  [{name}] {done}/{args.games} 勝率{acc['wins'] / done:.1%} "
                    f"| {spg:.1f}s/戦 経過{elapsed / 60:.1f}分 ETA{eta / 60:.1f}分 "
                    f"| searches={acc['searches']} fb={acc['fallbacks']}({fb_rate:.0%}) "
                    f"cache_hit={hit_rate:.0%}",
                    flush=True,
                )
        results[name] = _finalize(acc, args.games)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--policy", default="decks/Alakazam/models/human_bc_v1.pt")
    ap.add_argument("--judge", default="decks/Alakazam/models/iql_turn_phi_v1.pt")
    ap.add_argument("--catalog", default="configs/meta_decks.yaml")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--time-budget", type=float, default=2.0, help="1手の探索秒数")
    ap.add_argument("--n-det", type=int, default=6, help="決定化サンプル数M")
    ap.add_argument("--sims", type=int, default=48, help="決定化あたりのシミュレーション数")
    ap.add_argument("--max-actions", type=int, default=16, help="自分ノードの枝数上限")
    ap.add_argument("--opponent-max-actions", type=int, default=6,
                    help="相手ノードの枝数上限（汎用ヒューリスティック順で枝刈り）")
    ap.add_argument("--opponents", default=None,
                    help="カンマ区切り相手名（既定=公式4種）")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=1,
                    help="試合のプロセス並列数（>1で並列。CPU多コア推奨）")
    ap.add_argument("--history-events", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--progress-every", type=int, default=5,
                    help="N戦ごとに進捗を表示（0で無効）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print("\n=== ターン境界PUCT 評価 (H5) ===")
    print(f"  prior(policy) : {args.policy}")
    print(f"  judge(leaf V) : {args.judge}")
    print(f"  試合数/相手   : {args.games} | 予算 {args.time_budget}s/手 "
          f"M={args.n_det} sims={args.sims} | workers={args.workers} device={args.device}")

    if args.workers > 1:
        results = _run_parallel(args, _opponent_names(args))
    else:
        results = _run_sequential(args, _build(args))

    print(f"\n{'対戦相手':<22} {'勝率':>6}  {'平均ターン':>10}  {'平均サイド取得':>14}")
    print("-" * 60)
    for name, res in results.items():
        hit_rate = res["cache_hits"] / max(res["searches"] + res["cache_hits"], 1)
        print(f"  {name:<20} {res['winrate']:>5.1%}  {res['mean_turns']:>10.1f}  "
              f"{res['mean_prizes_taken']:>14.2f}  ({res['wins']}/{res['games']}) "
              f"fb={res['fallbacks']} cache_hit={hit_rate:.0%}")
    mean = float(np.mean([x["winrate"] for x in results.values()]))
    print(f"\n  平均勝率 (有効対戦相手): {mean:.1%}")
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        print(f"saved -> {path}")


if __name__ == "__main__":
    main()
