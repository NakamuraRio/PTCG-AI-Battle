#!/usr/bin/env python
"""知識ガード付き方策(GuardedPolicy)のルールベース4種L1評価。

eval_soft_distill.py と同形式の勝率表に加え、ガード発動統計
（G1禁止発動/試合、G2-G4ブースト発動率、選択が変わった決定数）を出力する。
--guards on/off で同一ハーネスのベースライン比較ができる。

実行例（CPU・学習ジョブと干渉しないようスレッドを絞る）:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 nice -n 10 \
    .venv/bin/python -u scripts/eval_guarded.py --games 100 --guards on \
      --out results/dragapult_guarded_on_l1.json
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

OPPONENTS = ["mega_lucario", "ionos", "dragapult", "mega_abomasnow"]


def run_opponent(
    opponent: str,
    games: int,
    checkpoint: str,
    deck_path: str,
    history_events: int,
    guards_on: bool,
    rules: tuple[str, ...],
    config_json: str | None,
) -> dict:
    """1対戦相手ぶんの評価（ワーカープロセスで実行）。"""
    import numpy as np
    import torch

    torch.set_num_threads(1)
    from ptcg_rl.envs import load_deck, play_game
    from ptcg_rl.eval.rule_based_opponents import load_opponent
    from ptcg_rl.soft_distill_v3.guarded_policy import GuardConfig, GuardedPolicy
    from ptcg_rl.soft_distill_v3.model import load_checkpoint

    deck = load_deck(deck_path)
    net, _ = load_checkpoint(checkpoint, "cpu")
    config = (
        GuardConfig.from_dict(json.loads(Path(config_json).read_text()))
        if config_json else GuardConfig()
    )
    learner = GuardedPolicy(
        net, device="cpu", history_events=history_events,
        config=config, rules=rules, enabled=guards_on,
    )
    opponent_deck, opponent_policy = load_opponent(opponent)

    wins = losses = draws = 0
    turns: list[int] = []
    prizes: list[int] = []
    for game_index in range(games):
        learner.reset()
        side = game_index % 2
        if side == 0:
            result = play_game(learner, opponent_policy, deck, deck1=opponent_deck)
        else:
            result = play_game(opponent_policy, learner, opponent_deck, deck1=deck)
        if result.winner < 0:
            draws += 1
        elif result.winner == side:
            wins += 1
        else:
            losses += 1
        turns.append(result.turns)
        final = result.final_obs or {}
        current = final.get("current") or {}
        players = current.get("players") or [{}, {}]
        prize = players[side].get("prize") or []
        prizes.append(6 - len(prize))
    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "winrate": wins / max(games, 1),
        "mean_turns": float(np.mean(turns)) if turns else 0.0,
        "mean_prizes_taken": float(np.mean(prizes)) if prizes else 0.0,
        "guard_stats": learner.stats.as_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deck", default="Dragapult")
    parser.add_argument(
        "--checkpoint",
        default="decks/Dragapult/models/userdeck_ppo2m/soft_ppo_best.pt",
    )
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--history-events", type=int, default=96)
    parser.add_argument("--guards", choices=["on", "off"], default="on")
    parser.add_argument(
        "--rules", default="g1,g2,g3,g4",
        help="有効化するガード規則のカンマ区切り（ablation用）",
    )
    parser.add_argument(
        "--config-json", default=None,
        help="GuardConfigを上書きするJSON（プレイブック/LLM spec供給用）",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--opponents", nargs="*", default=OPPONENTS)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    guards_on = args.guards == "on"
    rules = tuple(r.strip() for r in args.rules.split(",") if r.strip())
    t0 = time.time()

    print("\n=== ポリシー評価 (GuardedPolicy / 知識ガード) ===")
    print(f"  デッキ       : {args.deck}")
    print(f"  チェックポイント: {args.checkpoint}")
    print(f"  試合数/相手  : {args.games}")
    print(f"  ガード       : {'ON ' + str(rules) if guards_on else 'OFF'}")

    deck_path = f"decks/{args.deck}/deck.csv"
    import concurrent.futures as cf
    import multiprocessing as mp

    results: dict[str, dict] = {}
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {
            ex.submit(
                run_opponent, name, args.games, args.checkpoint, deck_path,
                args.history_events, guards_on, rules, args.config_json,
            ): name
            for name in args.opponents
        }
        for fut in cf.as_completed(futs):
            name = futs[fut]
            results[name] = fut.result()
            print(f"  [{name}] 完了 "
                  f"({results[name]['wins']}/{results[name]['games']}勝)",
                  flush=True)
    results = {name: results[name] for name in args.opponents}

    print(f"\n{'対戦相手':<22} {'勝率':>6}  {'平均ターン':>10}  {'平均サイド取得':>14}")
    print("-" * 60)
    for name, res in results.items():
        print(
            f"  {name:<20} {res['winrate']:>5.1%}  "
            f"{res['mean_turns']:>10.1f}  {res['mean_prizes_taken']:>14.2f}  "
            f"({res['wins']}/{res['games']})"
        )
    mean = sum(x["winrate"] for x in results.values()) / max(len(results), 1)
    print(f"\n  平均勝率 (有効対戦相手): {mean:.1%}")

    if guards_on:
        from ptcg_rl.soft_distill_v3.guarded_policy import GuardStats

        total = GuardStats()
        for res in results.values():
            total.merge(res["guard_stats"])
        agg = total.as_dict()
        print("\n=== ガード発動統計（全対戦相手合算） ===")
        print(f"  試合数: {agg['games']} / 学習側決定数: {agg['decisions']}")
        print(f"  {'規則':<6} {'発火決定数':>10} {'発火/試合':>10}")
        for rule in ("g1", "g2", "g3", "g4"):
            n = agg["fired"].get(rule, 0)
            print(f"  {rule:<6} {n:>10} {agg['fired_per_game'].get(rule, 0.0):>10.2f}")
        print(f"  G1禁止選択肢延べ数: {agg['g1_banned_options']}"
              f" / 素の方策の誤選択を遮断: {agg['g1_prevented']}回"
              f" ({agg['g1_prevented_per_game']:.2f}/試合)")
        print(f"  ガードで選択が変わった決定: {agg['changed_decisions']}"
              f" ({agg['changed_per_game']:.2f}/試合) 内訳(発火規則): "
              f"{agg['changed_by']}")

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": {
                "checkpoint": args.checkpoint,
                "deck": args.deck,
                "games_per_opponent": args.games,
                "guards": args.guards,
                "rules": list(rules),
                "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_sec": round(time.time() - t0, 1),
            },
            "results": results,
            "mean_winrate": mean,
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"saved -> {path}")


if __name__ == "__main__":
    main()
