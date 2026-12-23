#!/usr/bin/env python
"""相手プール候補どうしの総当たり（勝率行列）で「評価軸に載せる相手」を決める。

背景
----
`eval_rulebase_pool.py` は「自分のエージェント1体 × 相手プール」を測る道具で、
**相手候補どうしの強さ比較**ができない。チームメイト(KaiharaJP)由来のルール
エージェントを取り込んだ結果、同じアーキタイプに当方案とKaihara案の2候補が
並ぶ状態（マリィのオーロンゲex / アーケルドンex）になったので、
「どちらを評価軸に載せるか」を勝率で決めるための総当たり器を用意する。

測り方
------
- 全候補の総当たり。各ペアで `--games` 戦を回し、先手/後手は試合番号の偶奇で入替。
- ルール系は**1試合ごとにモジュールを作り直す**（公式サンプル/コミュニティ製とも
  モジュールレベルのグローバル状態を持つため。Kaihara側の作法と揃えた）。
  BC系はチェックポイント読込が重いのでシャード単位でロードし、毎試合 reset()。
- 出力は勝率行列 + 平均勝率ランキング（引分は 0.5 勝として集計）。

cgエンジンは外から乱数種を与えられない（eval_rulebase_pool.py の注記と同じ）。
よって同一シードのペア比較は不可能で、比較は同一試合数・同一先後配分の独立標本比較。

使い方:
  .venv/bin/python scripts/eval_pool_matrix.py \
      --agents dragapult,ionos,rb_marnie_grimmsnarl,bc_marnies_grimmsnarl \
      --games 200 --workers 24 --out results/pool_matrix.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

DEFAULT_POOL = "configs/opponent_pool.yaml"


def wilson(w: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# --------------------------------------------------------------------------
# ワーカ
# --------------------------------------------------------------------------
def _is_bc(name: str, pool_path: str) -> bool:
    from ptcg_rl.eval.opponent_pool import load_bc_specs
    return name in load_bc_specs(pool_path, {name})


class _Side:
    """1試合ぶんの (deck, policy) を供給する。BCは使い回し、ルール系は作り直す。"""

    def __init__(self, name: str, pool_path: str, history_events: int):
        self.name, self.pool_path, self.history_events = name, pool_path, history_events
        self.reusable = _is_bc(name, pool_path)
        self._cached = None
        if self.reusable:
            self._cached = self._load()

    def _load(self):
        from ptcg_rl.eval.opponent_pool import load_any_opponent
        return load_any_opponent(self.name, pool_path=self.pool_path,
                                 history_events=self.history_events)

    def get(self):
        if self.reusable:
            deck, pol = self._cached
            if hasattr(pol, "reset"):
                pol.reset()
            return deck, pol
        return self._load()


def run_shard(a: str, b: str, start: int, count: int, pool_path: str,
              history_events: int, max_steps: int = 20000) -> dict:
    """グローバル試合番号 start..start+count-1 を回し、a から見た戦績を返す。"""
    import torch
    torch.set_num_threads(1)

    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame

    side_a, side_b = _Side(a, pool_path, history_events), _Side(b, pool_path, history_events)

    w = l = d = 0
    turns_sum = 0
    crashes = 0
    for j in range(count):
        i = start + j
        side = i % 2  # a のデッキスロット。先後はエンジンが決めるので偶奇で入替える
        try:
            a_deck, a_pol = side_a.get()
            b_deck, b_pol = side_b.get()
            game = PTCGGame(a_deck if side == 0 else b_deck,
                            b_deck if side == 0 else a_deck)
            obs = game.reset()
            steps = 0
            while not game.is_terminal() and steps < max_steps:
                if obs.get("select") is None:
                    obs = game.step([])
                    steps += 1
                    continue
                is_a = (game.acting_player == side)
                obs = game.step((a_pol if is_a else b_pol)(obs))
                steps += 1
            winner = game.winner()
            turns_sum += int(game.current["turn"]) if game.current else 0
            game.finish()
        except Exception:
            # 片側のエージェントが落ちた試合は「落ちた側の負け」ではなく除外扱い。
            # (クラッシュ率自体を別途報告する。勝率に混ぜると原因が読めなくなる)
            crashes += 1
            continue

        if winner < 0:
            d += 1
        elif winner == side:
            w += 1
        else:
            l += 1
    return {"a": a, "b": b, "w": w, "l": l, "d": d,
            "turns_sum": turns_sum, "crashes": crashes}


# --------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agents", required=True, help="カンマ区切りのプール名（総当たり対象）")
    p.add_argument("--games", type=int, default=200, help="1ペアあたりの試合数")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--shard", type=int, default=50, help="1タスクの試合数")
    p.add_argument("--pool", default=DEFAULT_POOL)
    p.add_argument("--history-events", type=int, default=96)
    p.add_argument("--out", default=None)
    p.add_argument("--tag", default="")
    args = p.parse_args()

    names = [s.strip() for s in args.agents.split(",") if s.strip()]
    if len(names) < 2:
        print("エージェントは2体以上必要", file=sys.stderr)
        return 2

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    pairs = list(itertools.combinations(names, 2))
    tasks = []
    for a, b in pairs:
        for s in range(0, args.games, args.shard):
            tasks.append((a, b, s, min(args.shard, args.games - s)))

    t0 = time.time()
    acc: dict[tuple[str, str], dict] = {(a, b): {"w": 0, "l": 0, "d": 0,
                                                 "turns_sum": 0, "crashes": 0}
                                        for a, b in pairs}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_shard, a, b, s, c, args.pool, args.history_events)
                for a, b, s, c in tasks]
        for f in as_completed(futs):
            r = f.result()
            k = (r["a"], r["b"])
            for fld in ("w", "l", "d", "turns_sum", "crashes"):
                acc[k][fld] += r[fld]
            done += 1
            if done % max(1, len(futs) // 20) == 0:
                print(f"  {done}/{len(futs)} shards  {time.time()-t0:.0f}s", flush=True)

    # 集計: 引分は 0.5勝
    score = {n: 0.0 for n in names}
    played = {n: 0 for n in names}
    matrix: dict[str, dict[str, float]] = {n: {} for n in names}
    pair_rows = []
    for (a, b), r in acc.items():
        n = r["w"] + r["l"] + r["d"]
        if n == 0:
            continue
        wa = r["w"] + 0.5 * r["d"]
        score[a] += wa
        score[b] += (n - wa)
        played[a] += n
        played[b] += n
        matrix[a][b] = wa / n
        matrix[b][a] = 1.0 - wa / n
        lo, hi = wilson(wa, n)
        pair_rows.append({"a": a, "b": b, "games": n, "a_win": r["w"], "a_loss": r["l"],
                          "draw": r["d"], "a_rate": wa / n, "ci": [lo, hi],
                          "avg_turns": r["turns_sum"] / n, "crashes": r["crashes"]})

    ranking = sorted(names, key=lambda n: -(score[n] / played[n] if played[n] else 0))
    out = {
        "tag": args.tag, "agents": names, "games_per_pair": args.games,
        "elapsed_s": round(time.time() - t0, 1),
        "ranking": [{"name": n, "avg_rate": (score[n] / played[n]) if played[n] else 0.0,
                     "games": played[n],
                     "ci": list(wilson(score[n], played[n]))} for n in ranking],
        "matrix": matrix, "pairs": pair_rows,
    }

    print(f"\n=== 平均勝率ランキング ({args.games}戦/ペア, {len(pairs)}ペア, "
          f"{time.time()-t0:.0f}s) ===")
    for row in out["ranking"]:
        lo, hi = row["ci"]
        print(f"  {row['name']:30s} {row['avg_rate']*100:6.2f}%  "
              f"[{lo*100:5.2f}, {hi*100:5.2f}]  n={row['games']}")
    tot_crash = sum(r["crashes"] for r in pair_rows)
    if tot_crash:
        print(f"  ! クラッシュ除外 {tot_crash} 試合")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
        print(f"\n書き出し: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
