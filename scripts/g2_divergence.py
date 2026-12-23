#!/usr/bin/env python
"""G2 分岐抽出 — after が教師（=before）と違う手を打った所を数える。

**1腕だけ走らせれば足りる**のがこの設計の要点。before は Δ=0 の残差土台で
教師と厳密一致することを全数検査済みなので、「before の手」＝「教師の手」である。
そして残差方策は推論のたびに内部で教師を呼ぶ（`sample["selected"]`）ので、
**after の試合を1本走らせるだけで、同じ決定における教師の手が同時に手に入る**。
2腕を並走させる必要が無く、コストが半分になる。

出すもの（orders REV:6 の必須報告）:
  - 分岐試合率（**最初の分岐で1カウント**）
  - 文脈内訳（攻撃 / ボス対象 / その他）と、最初の分岐/全分岐の別
  - ターン帯別の最初の分岐
  - tie_other 逸脱率（ガード <1%）
  - 確実リーサル（C1オラクル f4）の取得率を教師と after で前後比較
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

CTX_MAIN, CTX_SWITCH = 0, 3
# cg.api.OptionType: ATTACK=13 / ABILITY=10 / PLAY=7 / RETREAT=12。
# **6 は ENERGY であって ATTACK ではない**（最初 6 と書いて攻撃分岐を
# main_other へ誤分類した。定数は必ず列挙の実物で確かめること）。
OPT_ATTACK, OPT_ABILITY, OPT_PLAY, OPT_RETREAT = 13, 10, 7, 12
_W: dict = {}


def _init(cfg: dict) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["PTCG_SDK_DIR"] = str(_REPO / "engine_seeded" / "sdk")
    import torch
    torch.set_num_threads(1)
    if str(_REPO / "src") not in sys.path:
        sys.path.insert(0, str(_REPO / "src"))
    from ptcg_rl.board_reading.layer3.carrier import teacher_deck
    from ptcg_rl.soft_distill_v3.model import SoftDistillPolicy, load_checkpoint
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances
    net, _ = load_checkpoint(cfg["ckpt"], "cpu")
    teacher = load_teacher_instances("HydrapplePathA/rulebase", n=1)[0]
    _W.update({"cfg": cfg, "deck": teacher_deck(), "teacher": teacher,
               "pol": SoftDistillPolicy(net, device="cpu", history_events=96,
                                        teacher=teacher),
               "opps": {}})


def _ctx_label(obs: dict, act: list[int]) -> str:
    sel = obs.get("select") or {}
    ctx = int(sel.get("context", -1))
    opts = sel.get("option") or []
    if ctx == CTX_MAIN:
        types = {int(opts[i].get("type", -1)) for i in act
                 if 0 <= i < len(opts)}
        if OPT_ATTACK in types:
            return "attack"
        if OPT_ABILITY in types:
            return "ability"
        if OPT_PLAY in types:
            return "play_card"
        if OPT_RETREAT in types:
            return "retreat"
        return "main_other"
    if ctx == CTX_SWITCH:
        eff = sel.get("effect") or {}
        if int((eff or {}).get("id", 0) or 0) == 1182:
            return "boss_target"
        return "switch"
    if ctx == 22:
        return "attach_to"
    if ctx == 7:
        return "to_hand"
    return f"ctx{ctx}"


def _run_game(e: dict) -> dict:
    import numpy as np
    from ptcg_rl.board_reading.layer3 import select as SEL
    from ptcg_rl.board_reading.layer3.carrier import POOL_YAML, _seed_agent_rng
    from ptcg_rl.board_reading.oracle_features import candidate_oracle_features
    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    _, game_mod = sdk_adapter.load_sdk()
    opp_name, seed, side = e["opponent"], int(e["seed"]), int(e["side"])
    if opp_name not in _W["opps"]:
        _W["opps"][opp_name] = load_any_opponent(opp_name, pool_path=str(POOL_YAML))
    opp_deck, opp_pol = _W["opps"][opp_name]
    if hasattr(opp_pol, "reset"):
        opp_pol.reset()
    pol, teacher, deck = _W["pol"], _W["teacher"], _W["deck"]
    pol.reset()

    _seed_agent_rng(seed)
    game_mod.NEXT_SEED = seed
    game = PTCGGame(deck if side == 0 else opp_deck,
                    opp_deck if side == 0 else deck)
    obs = game.reset()
    game_mod.NEXT_SEED = None

    first_ctx = None
    first_turn = None
    n_dec = n_div = 0
    all_ctx: Counter = Counter()
    tie_dec = tie_div = 0
    cl_opp = cl_teacher = cl_model = 0
    steps = 0
    while not game.is_terminal() and steps < 20000:
        if obs.get("select") is None:
            obs = game.step([]); steps += 1; continue
        if game.acting_player == side:
            act = [int(i) for i in pol(obs)]
            t_act = [int(i) for i in (getattr(teacher, "last_option_output", []) or [])]
            t_scores = [float(s) for s in (getattr(teacher, "last_option_scores", []) or [])]
            n_dec += 1
            cur = obs.get("current") or {}
            turn = int(cur.get("turn", 0) or 0)
            # --- tie_other ガード（MAIN以外で教師スコアが完全同点の決定）---
            sel = obs["select"]
            ctxv = int(sel.get("context", -1))
            if (t_scores and ctxv != 0 and len(t_scores) >= 2
                    and SEL.gap_top2(t_scores) <= 0.0):
                tie_dec += 1
                if sorted(act) != sorted(t_act):
                    tie_div += 1
            # --- 確実リーサル（f4）の機会と取得 ---
            try:
                orc = candidate_oracle_features(obs)
                lethal_idx = {i for i in range(len(orc)) if float(orc[i][3]) > 0.5}
            except Exception:                                   # noqa: BLE001
                lethal_idx = set()
            if lethal_idx:
                cl_opp += 1
                if lethal_idx & set(t_act):
                    cl_teacher += 1
                if lethal_idx & set(act):
                    cl_model += 1
            # --- 分岐 ---
            if sorted(act) != sorted(t_act):
                n_div += 1
                lab = _ctx_label(obs, act)
                all_ctx[lab] += 1
                if first_ctx is None:
                    first_ctx, first_turn = lab, turn
        else:
            act = opp_pol(obs)
        obs = game.step(act)
        steps += 1
    winner = game.winner()
    game.finish()
    return {"opponent": opp_name, "seed": seed, "side": side,
            "win": int(winner == side), "decisions": n_dec, "diverged": n_div,
            "first_ctx": first_ctx, "first_turn": first_turn,
            "by_ctx": dict(all_ctx),
            "tie_decisions": tie_dec, "tie_diverged": tie_div,
            "cl_opportunities": cl_opp, "cl_teacher": cl_teacher,
            "cl_model": cl_model}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pairs", type=int, default=100, help="相手あたりの試合数")
    ap.add_argument("--base-seed", type=int, default=20260807)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--out", default="results/board_reading/g2_divergence.json")
    args = ap.parse_args()

    from ptcg_rl.eval.opponent_pool import load_pool_set
    opponents = load_pool_set(str(_REPO / "configs/opponent_pool.yaml"), "legacy9")
    # 正準バッテリーと同じ規約で先頭 N件/相手（後から全件と突き合わせできる）
    entries = [{"opponent": o, "seed": args.base_seed + oi * 900 + i, "side": i % 2}
               for oi, o in enumerate(opponents) for i in range(args.pairs)]
    cfg = {"ckpt": args.ckpt}
    print(f"=== G2 分岐抽出 === {len(entries)}試合 / {args.workers}ワーカ", flush=True)

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=mp.get_context("spawn"),
                             initializer=_init, initargs=(cfg,)) as ex:
        for i, r in enumerate(ex.map(_run_game, entries)):
            rows.append(r)
            if (i + 1) % max(1, len(entries) // 20) == 0:
                print(f"  [{i+1}/{len(entries)}] {time.time()-t0:.0f}s", flush=True)

    games = len(rows)
    div_games = sum(1 for r in rows if r["diverged"] > 0)
    dec = sum(r["decisions"] for r in rows)
    div = sum(r["diverged"] for r in rows)
    by_ctx: dict = defaultdict(lambda: {"first": 0, "all": 0})
    for r in rows:
        if r["first_ctx"]:
            by_ctx[r["first_ctx"]]["first"] += 1
        for k, v in r["by_ctx"].items():
            by_ctx[k]["all"] += v
    turns: Counter = Counter()
    for r in rows:
        t = r["first_turn"]
        if t is None:
            continue
        turns["t1-4" if t <= 4 else "t5-8" if t <= 8 else
              "t9-12" if t <= 12 else "t13+"] += 1
    tie_d = sum(r["tie_decisions"] for r in rows)
    tie_v = sum(r["tie_diverged"] for r in rows)
    clo = sum(r["cl_opportunities"] for r in rows)
    clt = sum(r["cl_teacher"] for r in rows)
    clm = sum(r["cl_model"] for r in rows)
    out = {
        "games": games, "decisions": dec,
        "diverged_games": div_games, "diverged_game_rate": div_games / max(1, games),
        "diverged_decisions": div, "diverged_decision_rate": div / max(1, dec),
        "by_context": {k: v for k, v in by_ctx.items()},
        "by_turn": dict(turns),
        "tie_other_decisions": tie_d, "tie_other_diverged": tie_v,
        "tie_other_deviation_rate": (tie_v / tie_d) if tie_d else 0.0,
        "certain_lethal": {
            "opportunities": clo, "teacher_taken": clt, "model_taken": clm,
            "teacher_rate": (clt / clo) if clo else None,
            "model_rate": (clm / clo) if clo else None},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "by_context"},
                     ensure_ascii=False, indent=1))
    print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
