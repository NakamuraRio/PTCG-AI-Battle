"""教師モデル(kaihara系NN)の対戦を kaggle episode-replay.json 形式で記録する。

世代ループ第1周（子セッションB・2026-08-07）用。現王者 s501 を教師として
第2世代BC（蒸留）の教師コーパスを作る。

出力形式は kaihara `scripts/imitation_from_replays.py` が読める形（steps[t][player]
= {observation, action, status}）。**行動は観測の1ステップ後ろ**に記録する
（kaggle_environments が次状態生成時に state[t].action を書くため。extract_samples の
`obs_dict = prev_obs` と対応）。

サイズ最適化: 教師側(agent 0)の決定局面の観測だけを保存し、相手側(agent 1)は空にする。
- 相手はルールベース/BC混成で、その軌跡を教師にするのは禁止事項（A7/F5）なので不要
- extract_samples は「prev_obs に select が無い」ステップを自動で捨てるため無害
- 1試合あたり約0.2MB（全観測を両者分入れると約4倍）

使い方:
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 .venv/bin/python \
      scripts/gen_teacher_replays.py \
      --model /home/nakamura/kaihara-ptcg-ai-battle/out/ppo_hydcor_mb_s501/model39.pth \
      --deck-csv decks/HydrappleCoronel/deck.csv \
      --games 450 --workers 12 \
      --out-dir data/episodes/pokemon-tcg-ai-battle/_gen2_teacher_stage \
      --tag gen2_s501
"""
from __future__ import annotations

import argparse
import json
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

EMPTY_ENTRY = {"observation": {}, "action": [], "status": "INACTIVE", "reward": 0}


def run_shard(model_path: str, deck_csv: str, opponent: str, start: int, count: int,
              out_dir: str, tag: str) -> dict:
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
        with torch.inference_mode():
            return policy_agent(obs_dict, deck, model,
                                enumeration_schema=enum_s, feature_schema=feat_s)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    w = l = d = 0
    decisions = 0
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
        # 決定局面のみ (actor, observation, action) で記録する
        rec: list[tuple[bool, dict, list[int]]] = []
        while not game.is_terminal() and steps < 20000:
            if obs.get("select") is None:
                obs = game.step([])
                steps += 1
                continue
            mine = game.acting_player == side
            act = my_policy(obs) if mine else opp_policy(obs)
            rec.append((mine, obs if mine else None, list(act) if mine else []))
            obs = game.step(act)
            steps += 1
        winner = game.winner()
        game.finish()
        if winner < 0:
            d += 1
            rewards = [0, 0]
        elif winner == side:
            w += 1
            rewards = [1, -1]
        else:
            l += 1
            rewards = [-1, 1]

        n = len(rec)
        ep_steps = []
        for k in range(n + 1):
            cur_mine = rec[k][0] if k < n else False
            if k == 0:
                action = list(deck)
            elif rec[k - 1][0]:
                action = rec[k - 1][2]
            else:
                action = []
            ep_steps.append([
                {"observation": rec[k][1] if (k < n and cur_mine) else {},
                 "action": action,
                 "status": "ACTIVE" if cur_mine else "INACTIVE",
                 "reward": 0},
                dict(EMPTY_ENTRY),
            ])
        decisions += sum(1 for r in rec if r[0])

        ep = {
            "steps": ep_steps,
            "rewards": rewards,
            "info": {"TeamNames": [f"teacher_{tag}", f"opp_{opponent}"],
                     "EpisodeId": f"{tag}_{opponent}_{i}"},
            "gen_meta": {"teacher_model": model_path, "opponent": opponent,
                         "game_index": i, "teacher_side": side,
                         "winner_is_teacher": bool(winner == side),
                         "turns": int(game.current["turn"]) if game.current else 0},
        }
        (out_p / f"{tag}_{opponent}_{i:06d}.json").write_text(
            json.dumps(ep, ensure_ascii=False, separators=(",", ":")))

    return {"opponent": opponent, "games": count, "wins": w, "losses": l,
            "draws": d, "teacher_decisions": decisions}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--deck-csv", required=True)
    ap.add_argument("--opponents", default=OPPONENTS_DEFAULT)
    ap.add_argument("--games", type=int, default=450, help="相手1体あたりの試合数")
    ap.add_argument("--shard-games", type=int, default=45)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="gen2")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    opponents = [s.strip() for s in args.opponents.split(",") if s.strip()]
    tasks = []
    for opp in opponents:
        for start in range(0, args.games, args.shard_games):
            n = min(args.shard_games, args.games - start)
            tasks.append((opp, start, n))

    print(f"=== gen_teacher_replays: {args.tag} ===")
    print(f"  teacher: {args.model}")
    print(f"  相手 {len(opponents)}体 × {args.games}戦 = {len(opponents) * args.games}戦 / "
          f"{args.workers}ワーカ → {args.out_dir}", flush=True)

    t0 = time.time()
    per = defaultdict(lambda: {"games": 0, "wins": 0, "losses": 0, "draws": 0,
                               "teacher_decisions": 0})
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_shard, args.model, args.deck_csv, opp, start, n,
                          args.out_dir, args.tag) for opp, start, n in tasks]
        for f in futs:
            r = f.result()
            p = per[r["opponent"]]
            for k in ("games", "wins", "losses", "draws", "teacher_decisions"):
                p[k] += r[k]
            done += 1
            if done % 10 == 0:
                print(f"  [{done}/{len(futs)}] {time.time()-t0:.0f}s", flush=True)

    tot_g = sum(p["games"] for p in per.values())
    tot_w = sum(p["wins"] for p in per.values())
    tot_d = sum(p["teacher_decisions"] for p in per.values())
    rep = {"meta": {"model": args.model, "deck_csv": args.deck_csv, "tag": args.tag,
                    "out_dir": args.out_dir, "opponents": opponents,
                    "games_per_opponent": args.games,
                    "elapsed_sec": round(time.time() - t0, 1),
                    "date": time.strftime("%Y-%m-%d %H:%M:%S")},
           "per_opponent": {o: dict(per[o]) for o in opponents},
           "aggregate": {"games": tot_g, "wins": tot_w,
                         "winrate": tot_w / max(1, tot_g),
                         "teacher_decisions": tot_d,
                         "decisions_per_game": tot_d / max(1, tot_g)}}
    for o in opponents:
        p = per[o]
        print(f"  vs {o:24s} {100*p['wins']/max(1,p['games']):6.2f}%  "
              f"決定 {p['teacher_decisions']}", flush=True)
    print(f"  総合 {100*tot_w/max(1,tot_g):.2f}% ({tot_w}/{tot_g})  "
          f"教師決定 {tot_d}  所要 {time.time()-t0:.0f}s")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
        print(f"保存: {args.report}")


if __name__ == "__main__":
    main()
