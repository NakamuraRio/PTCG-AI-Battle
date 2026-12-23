"""kaihara-ptcg-ai-battle 系モデル(.pth)を、当方の9体プールで並列評価する。

- エージェント側: クローンの lib.mcts_agent(policy_agent, greedy) + sidecar自動schema
- 相手側: 当方 configs/opponent_pool.yaml のルール4+BC5（rb_hydrappleは既定で除外=従来基準と揃える）
- ループ: 当方 PTCGGame。cg は当方コピー（クローンlibはsys.modules経由で同一cgを共有）

使い方:
  .venv/bin/python scripts/eval_kaihara_pool.py \
      --model /home/nakamura/kaihara-ptcg-ai-battle/out/bc_hydrapple_coronel_v1/model_imitation.pth \
      --deck-csv decks/HydrappleCoronel/deck.csv \
      --games 900 --workers 12 --tag bc_parent --out results/hydcor_bc_parent_8100.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
CLONE = "/home/nakamura/kaihara-ptcg-ai-battle"

OPPONENTS_DEFAULT = ("mega_lucario,ionos,dragapult,mega_abomasnow,"
                     "bc_archaludon,bc_dudunsparce,bc_marnies_grimmsnarl,"
                     "bc_mega_kangaskhan,bc_rockets_mewtwo")


def _wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def run_shard(model_path: str, deck_csv: str, opponent: str, start: int, count: int) -> dict:
    import torch
    torch.set_num_threads(1)

    sys.path.insert(0, str(_HERE / "src"))
    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    if CLONE not in sys.path:
        sys.path.insert(0, CLONE)
    os.environ.setdefault("THREAT_GUARD", "0")
    from lib.mcts_agent import load_model, policy_agent  # type: ignore

    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    deck = [int(x) for x in Path(deck_csv).read_text().split() if x.strip()][:60]
    cfg_p = Path(model_path).with_suffix(".json")
    cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
    enum_s = cfg.get("enumeration_schema", 1)
    feat_s = cfg.get("feature_schema", 1)
    model = load_model(model_path, device="cpu")
    model.eval()

    def my_policy(obs_dict):
        if obs_dict.get("select") is None:
            return list(deck)
        with torch.inference_mode():
            return policy_agent(obs_dict, deck, model,
                                enumeration_schema=enum_s, feature_schema=feat_s)

    w = l = d = 0
    turns_sum = 0
    for j in range(count):
        i = start + j
        side = i % 2
        opp_deck, opp_policy = load_any_opponent(
            opponent, pool_path=str(_HERE / "configs/opponent_pool.yaml"))
        if hasattr(opp_policy, "reset"):
            opp_policy.reset()
        game = PTCGGame(deck if side == 0 else opp_deck,
                        opp_deck if side == 0 else deck)
        obs = game.reset()
        steps = 0
        while not game.is_terminal() and steps < 20000:
            if obs.get("select") is None:
                obs = game.step([]); steps += 1; continue
            obs = game.step(my_policy(obs) if game.acting_player == side
                            else opp_policy(obs))
            steps += 1
        winner = game.winner()
        turns_sum += int(game.current["turn"]) if game.current else 0
        game.finish()
        if winner < 0:
            d += 1
        elif winner == side:
            w += 1
        else:
            l += 1
    return {"opponent": opponent, "games": count, "wins": w, "losses": l,
            "draws": d, "turns_sum": turns_sum}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--deck-csv", required=True)
    ap.add_argument("--opponents", default=OPPONENTS_DEFAULT)
    ap.add_argument("--games", type=int, default=900)
    ap.add_argument("--shard-games", type=int, default=75)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.opponents.startswith("@"):
        # `@legacy9` / `@v2` は configs/opponent_pool.yaml の pools: 節を参照する。
        sys.path.insert(0, str(_HERE / "src"))
        from ptcg_rl.eval.opponent_pool import load_pool_set
        opponents = load_pool_set(str(_HERE / "configs/opponent_pool.yaml"),
                                  args.opponents[1:])
    else:
        opponents = [s.strip() for s in args.opponents.split(",") if s.strip()]
    tasks = []
    for opp in opponents:
        for start in range(0, args.games, args.shard_games):
            n = min(args.shard_games, args.games - start)
            tasks.append((opp, start, n))

    print(f"=== eval_kaihara_pool: {args.tag} ===")
    print(f"  model: {args.model}")
    print(f"  相手 {len(opponents)}体 × {args.games}戦 = {len(opponents) * args.games}戦 / "
          f"{args.workers}ワーカ", flush=True)

    t0 = time.time()
    per = defaultdict(lambda: {"games": 0, "wins": 0, "losses": 0, "draws": 0, "turns_sum": 0})
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_shard, args.model, args.deck_csv, opp, start, n)
                for opp, start, n in tasks]
        for f in futs:
            r = f.result()
            p = per[r["opponent"]]
            for k in ("games", "wins", "losses", "draws", "turns_sum"):
                p[k] += r[k]
            done += 1
            if done % 12 == 0:
                print(f"  [{done}/{len(futs)}] {time.time()-t0:.0f}s", flush=True)

    total_w = sum(p["wins"] for p in per.values())
    total_g = sum(p["games"] for p in per.values())
    out = {
        "meta": {"model": args.model, "deck_csv": args.deck_csv, "tag": args.tag,
                 "games_per_opponent": args.games, "opponents": opponents,
                 "elapsed_sec": round(time.time() - t0, 1),
                 "date": time.strftime("%Y-%m-%d %H:%M:%S")},
        "per_opponent": {},
        "aggregate": {},
    }
    for opp in opponents:
        p = per[opp]
        lo, hi = _wilson(p["wins"], p["games"])
        out["per_opponent"][opp] = {**p, "winrate": p["wins"] / max(1, p["games"]),
                                    "ci95": [lo, hi],
                                    "mean_turns": p["turns_sum"] / max(1, p["games"])}
        print(f"  vs {opp:24s} 勝率 {100*p['wins']/max(1,p['games']):6.2f}%  "
              f"({p['wins']}W {p['losses']}L {p['draws']}D / {p['games']})", flush=True)
    lo, hi = _wilson(total_w, total_g)
    out["aggregate"] = {"games": total_g, "wins": total_w,
                        "winrate": total_w / max(1, total_g), "ci95": [lo, hi],
                        "mean_winrate_over_opponents": total_w / max(1, total_g)}
    print(f"  総合勝率: {100*total_w/max(1,total_g):.2f}% [{100*lo:.1f}, {100*hi:.1f}] "
          f"({total_w}/{total_g})  所要 {time.time()-t0:.0f}s")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
