"""G0（正式版）: 450ペア・試合単位の完全同一性（REV:13 親レビュー指摘の修正版）。

初版は「450**決定**」かつ教師スコアを**合成**していた。指令は
「450**ペア**＝シード固定の試合単位で、最初の分岐が1回でも起きた試合を1と数える」。
本スクリプトは:

- シード固定の (相手, seed, 先後) を 450 エントリ生成（相手9体 × 50）
- **実際の教師ルールベース**を走らせ、各決定で `last_option_scores`（実スコア）を取得
- 同じ obs から v3_3 エンコーダ＋残差土台（Δ=0・`residual_teacher=True`）の決定を計算
- 教師の選択で試合を進める（軌跡を共有）。**1回でも選択が食い違ったらその試合を「分岐」**

Δ=0 なら logits = alpha*normalize(teacher_scores) なので、v3.3 で特徴を増やしても
決定は教師と1手も変わらないはず。**新特徴が決定へ漏れていないこと**の証明になる。
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

OUT = _HERE / "results/board_reading"


def run_shard(entries: list[dict]) -> dict:
    import random

    import numpy as np
    import torch
    torch.set_num_threads(1)

    from ptcg_rl.board_reading.rollout import TEACHER_DECK_CSV, POOL_YAML
    from ptcg_rl.envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import (ModelConfig, SoftDistillV3,
                                               collate_v3, topk_stable)
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances

    teacher = load_teacher_instances("HydrapplePathA/rulebase", n=1)[0]
    net = SoftDistillV3(ModelConfig(residual_teacher=True)).eval()
    deck = [int(x) for x in TEACHER_DECK_CSV.read_text().split() if x.strip()][:60]

    n_games = n_decisions = n_branched = n_mismatch = 0
    examples = []
    for e in entries:
        opp, seed, side = e["opponent"], int(e["seed"]), int(e["side"])
        opp_deck, opp_policy = load_any_opponent(opp, pool_path=str(POOL_YAML))
        if hasattr(opp_policy, "reset"):
            opp_policy.reset()
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        torch.manual_seed(seed)
        game_mod.NEXT_SEED = seed
        game = PTCGGame(deck if side == 0 else opp_deck,
                        opp_deck if side == 0 else deck)
        obs = game.reset()
        game_mod.NEXT_SEED = None
        tracker = V3.HistoryTracker(max_events=96)
        branched = False
        steps = 0
        while not game.is_terminal() and steps < 20000:
            if obs.get("select") is None:
                obs = game.step([])
                steps += 1
                continue
            if game.acting_player == side:
                hist = tracker.observe(obs)
                chosen = list(teacher.agent(obs))
                scores = np.asarray(teacher.last_option_scores, dtype=np.float32)
                sel = obs["select"]
                n_opt = len(sel["option"])
                if len(scores) == n_opt:
                    s = V3.encode_observation_v3(obs, hist)
                    s["selected"] = chosen
                    s["teacher_scores"] = scores
                    b = collate_v3([s], "cpu")
                    with torch.no_grad():
                        logits, count_logits, _ = net(b)
                    lo = max(0, int(sel["minCount"]))
                    hi = min(int(sel["maxCount"]), n_opt, V3.MAX_SELECT_COUNT)
                    mask = torch.zeros_like(count_logits[0], dtype=torch.bool)
                    mask[lo:hi + 1] = True
                    k = int(count_logits[0].masked_fill(~mask, -1e9).argmax().item())
                    pred = [] if k <= 0 else topk_stable(logits[0, :n_opt], k)
                    n_decisions += 1
                    if sorted(pred) != sorted(chosen):
                        n_mismatch += 1
                        if not branched:
                            branched = True
                            if len(examples) < 5:
                                examples.append({
                                    "opponent": opp, "seed": seed, "side": side,
                                    "turn": int(obs["current"].get("turn", 0)),
                                    "context": int(sel.get("context", -1)),
                                    "teacher": chosen, "model": pred})
                act = chosen
            else:
                act = opp_policy(obs)
            obs = game.step(act)
            steps += 1
        game.finish()
        n_games += 1
        n_branched += int(branched)
    return {"games": n_games, "decisions": n_decisions,
            "branched_games": n_branched, "mismatched_decisions": n_mismatch,
            "examples": examples}


def main() -> None:
    from ptcg_rl.board_reading.rollout import LEGACY9

    per = int(sys.argv[1]) if len(sys.argv) > 1 else 50      # 9体 × 50 = 450ペア
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    base_seed = 20260811
    entries = []
    for oi, opp in enumerate(LEGACY9):
        for i in range(per):
            entries.append({"opponent": opp, "seed": base_seed + oi * per + i,
                            "side": i % 2})
    print(f"G0（試合単位）: {len(entries)}ペア / {workers}ワーカ", flush=True)
    shards = [entries[i::workers] for i in range(workers)]
    t0 = time.time()
    agg = {"games": 0, "decisions": 0, "branched_games": 0,
           "mismatched_decisions": 0, "examples": []}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(run_shard, shards):
            for k in ("games", "decisions", "branched_games", "mismatched_decisions"):
                agg[k] += r[k]
            agg["examples"].extend(r["examples"])
    agg["branched_rate"] = round(agg["branched_games"] / max(1, agg["games"]), 6)
    agg["elapsed_sec"] = round(time.time() - t0, 1)
    agg["base_seed"] = base_seed
    agg["pairs_per_opponent"] = per
    (OUT / "oracle_g0_paired_games.json").write_text(
        json.dumps(agg, ensure_ascii=False, indent=1))
    print(f"\n【分岐試合数 {agg['branched_games']}/{agg['games']}】"
          f"（不一致決定 {agg['mismatched_decisions']}/{agg['decisions']}）"
          f"  {agg['elapsed_sec']}s")
    print(f"保存: {OUT / 'oracle_g0_paired_games.json'}")


if __name__ == "__main__":
    main()
