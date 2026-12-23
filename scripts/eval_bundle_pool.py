#!/usr/bin/env python
"""**提出バンドルそのもの**（main.py + deck.csv）を相手プールで評価する。

`eval_rulebase_pool.py` はワークツリーの `decks/<deck>/<rulebase_dir>/` を測るので、
「実際にKaggleへ上げた成果物」は測れない。提出時のワークツリーが dirty だった場合
（`*.meta.json` の `worktree_dirty: true`）や、その後ソースを触った場合、ワークツリーと
提出物は別物になる。リーダーボードのスコアと突き合わせるならバンドル側を測る必要がある。

- 相手は `configs/opponent_pool.yaml`。`--opponents @<プール名>` が使える。
- 自エージェントは `validate_submission.load_agent_from` と同じ経路でロードする
  （`spec_from_file_location` + `exec_module`）。
- ルールベースのバンドルは**1試合ごとにロードし直す**（本番Kaggleは1エピソード
  1プロセスなのでモジュールグローバルは持ち越さない）。`model.pth` を同梱する
  NN系はロードが重いのでシャード単位で1回だけ（`--reload never` 相当・自動判定）。

使い方:
  .venv/bin/python scripts/eval_bundle_pool.py \
      --bundle submissions/v8_hydv31-port-q.tar.gz \
      --opponents @union_all --games 1000 --workers 26 \
      --out results/lb_corr/v8.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

DEFAULT_POOL = "configs/opponent_pool.yaml"


def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


_SEQ = 0


def _load_bundle_agent(bundle_dir: str):
    """展開済みバンドルの main.py を独立モジュールとしてロードして agent を返す。"""
    global _SEQ
    import importlib.util

    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()  # 同梱 cg ではなく当方エンジンを使う（先にsys.modulesへ載せる）

    _SEQ += 1
    p = Path(bundle_dir)
    spec = importlib.util.spec_from_file_location(f"_bundle_{_SEQ}", p / "main.py")
    mod = importlib.util.module_from_spec(spec)
    old = sys.path[:]
    sys.path.append(str(p))  # 本番も append（insert(0) ではない）
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = old
    if not hasattr(mod, "agent"):
        raise AttributeError(f"{p}/main.py に agent() がありません")
    return mod.agent


def run_shard(bundle_dir: str, opponent: str, start: int, count: int,
              pool_path: str, reload_per_game: bool, history_events: int,
              max_steps: int = 20000) -> dict:
    import torch
    torch.set_num_threads(1)

    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    deck_csv = Path(bundle_dir) / "deck.csv"
    our_deck = [int(x) for x in deck_csv.read_text().split() if x.strip()][:60]

    our_policy = None if reload_per_game else _load_bundle_agent(bundle_dir)

    # 相手側もルール系は1試合ごとに作り直す（load_any_opponent が毎回新インスタンス）。
    # BC はチェックポイント読込が重いので1回だけ作って reset() で回す。
    from ptcg_rl.eval.opponent_pool import load_bc_specs
    opp_is_bc = opponent in load_bc_specs(pool_path, {opponent})
    opp_cached = load_any_opponent(opponent, pool_path=pool_path,
                                   history_events=history_events) if opp_is_bc else None

    w = l = d = 0
    turns_sum = 0
    errors = 0
    for j in range(count):
        i = start + j
        side = i % 2
        if reload_per_game:
            our_policy = _load_bundle_agent(bundle_dir)
        if opp_is_bc:
            opp_deck, opp_policy = opp_cached
            if hasattr(opp_policy, "reset"):
                opp_policy.reset()
        else:
            opp_deck, opp_policy = load_any_opponent(
                opponent, pool_path=pool_path, history_events=history_events)

        try:
            game = PTCGGame(our_deck if side == 0 else opp_deck,
                            opp_deck if side == 0 else our_deck)
            obs = game.reset()
            steps = 0
            while not game.is_terminal() and steps < max_steps:
                if obs.get("select") is None:
                    obs = game.step([])
                    steps += 1
                    continue
                is_ours = (game.acting_player == side)
                obs = game.step((our_policy if is_ours else opp_policy)(obs))
                steps += 1
            winner = game.winner()
            turns_sum += int(game.current["turn"]) if game.current else 0
            game.finish()
        except Exception:
            # 提出物はセーフティラッパで例外を握るので、ここに来るのはエンジン側の異常。
            errors += 1
            continue

        if winner < 0:
            d += 1
        elif winner == side:
            w += 1
        else:
            l += 1
    return {"opponent": opponent, "w": w, "l": l, "d": d,
            "turns_sum": turns_sum, "errors": errors}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, help="提出物 (.tar.gz) か展開済みディレクトリ")
    ap.add_argument("--opponents", default="@v2", help="カンマ区切り or @<プール名>")
    ap.add_argument("--games", type=int, default=1000, help="相手ごとの試合数")
    ap.add_argument("--shard", type=int, default=50)
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--pool", default=DEFAULT_POOL)
    ap.add_argument("--history-events", type=int, default=96)
    ap.add_argument("--reload", choices=["auto", "always", "never"], default="auto",
                    help="自エージェントを毎試合ロードし直すか（auto: model.pth 同梱なら never）")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")

    # ---- バンドル展開 ----
    tmp = None
    b = Path(args.bundle)
    if b.is_dir():
        bundle_dir = str(b.resolve())
    else:
        tmp = tempfile.mkdtemp(prefix="bundle_")
        with tarfile.open(b) as tf:
            tf.extractall(tmp)
        bundle_dir = tmp
    if not (Path(bundle_dir) / "main.py").exists():
        print(f"main.py が無い: {bundle_dir}", file=sys.stderr)
        return 2

    reload_per_game = {"always": True, "never": False}.get(
        args.reload, not (Path(bundle_dir) / "model.pth").exists())

    # ---- 相手解決 ----
    if args.opponents.startswith("@"):
        from ptcg_rl.eval.opponent_pool import load_pool_set
        opp_names = load_pool_set(args.pool, args.opponents[1:])
    else:
        opp_names = [s.strip() for s in args.opponents.split(",") if s.strip()]

    print(f"=== eval_bundle_pool: {args.tag or b.name} ===")
    print(f"  bundle : {args.bundle}")
    print(f"  相手   : {len(opp_names)}体 × {args.games}戦 = 計 {len(opp_names)*args.games}戦")
    print(f"  自機の再ロード: {'毎試合' if reload_per_game else 'シャード単位'}")

    tasks = [(o, s, min(args.shard, args.games - s))
             for o in opp_names for s in range(0, args.games, args.shard)]

    t0 = time.time()
    acc = {o: {"w": 0, "l": 0, "d": 0, "turns_sum": 0, "errors": 0} for o in opp_names}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_shard, bundle_dir, o, s, c, args.pool,
                          reload_per_game, args.history_events)
                for o, s, c in tasks]
        for f in as_completed(futs):
            r = f.result()
            for k in ("w", "l", "d", "turns_sum", "errors"):
                acc[r["opponent"]][k] += r[k]
            done += 1
            if done % max(1, len(futs) // 10) == 0:
                print(f"  [{done}/{len(futs)}] {time.time()-t0:.0f}s", flush=True)

    per = {}
    tot_w = tot_n = 0
    for o in opp_names:
        a = acc[o]
        n = a["w"] + a["l"] + a["d"]
        wr = a["w"] / n if n else 0.0
        lo, hi = wilson(a["w"], n)
        per[o] = {"winrate": wr, "w": a["w"], "l": a["l"], "d": a["d"], "games": n,
                  "ci95": [lo, hi], "avg_turns": a["turns_sum"] / n if n else 0.0,
                  "errors": a["errors"]}
        tot_w += a["w"]
        tot_n += n
        print(f"  vs {o:30s} 勝率 {wr*100:6.2f}%  ({a['w']}W {a['l']}L {a['d']}D / {n})")

    mean_over_opp = sum(v["winrate"] for v in per.values()) / len(per)
    lo, hi = wilson(tot_w, tot_n)
    print(f"  総合勝率(全試合): {tot_w/tot_n*100:.2f}% [{lo*100:.1f}, {hi*100:.1f}] "
          f"({tot_w}/{tot_n})")
    print(f"  平均勝率(相手ごと平均): {mean_over_opp*100:.2f}%   所要 {time.time()-t0:.0f}s")
    tot_err = sum(v["errors"] for v in per.values())
    if tot_err:
        print(f"  ! エンジン例外 {tot_err} 試合")

    out = {"meta": {"bundle": str(args.bundle), "tag": args.tag,
                    "opponents_spec": args.opponents, "games_per_opponent": args.games,
                    "reload_per_game": reload_per_game,
                    "elapsed_s": round(time.time() - t0, 1)},
           "per_opponent": per,
           "aggregate": {"overall_winrate": tot_w / tot_n, "ci95": [lo, hi],
                         "mean_winrate_over_opponents": mean_over_opp,
                         "games": tot_n, "errors": tot_err}}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
        print(f"保存: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
