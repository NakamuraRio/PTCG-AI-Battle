#!/usr/bin/env python
"""G2b 主計器: **凍結リーサル場面**での確実リーサル取得数（同一盤面・完全同条件）。

なぜ「凍結」なのか
------------------
モデルの手が変われば以後の盤面も変わる。試合を回して比べると before と after は
**別の盤面**を見ることになり、「同じ場面で取れるようになったか」を測れない。
そこで教師の軌跡から**リーサル場面だけを静的に切り出して固定**し、
どのモデルもその同じ盤面集合の上で評価する。

  capture : 教師で900試合回し、f4/f5b が立った決定を obs ごと保存（before もここで確定）
  evaluate: 保存した場面に任意のモデルを当て、リーサル選択肢を選べたかを数える
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

_W: dict = {}


def _init(_cfg: dict) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["PTCG_SDK_DIR"] = str(_REPO / "engine_seeded" / "sdk")
    import torch
    torch.set_num_threads(1)
    if str(_REPO / "src") not in sys.path:
        sys.path.insert(0, str(_REPO / "src"))
    from ptcg_rl.board_reading.layer3.carrier import teacher_deck
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances
    _W.update({"deck": teacher_deck(),
               "teacher": load_teacher_instances("HydrapplePathA/rulebase", n=1)[0],
               "opps": {}})


def _capture_game(e: dict) -> list[dict]:
    import copy

    from ptcg_rl.board_reading.layer3.carrier import POOL_YAML, _seed_agent_rng
    from ptcg_rl.board_reading.oracle_features import candidate_oracle_features
    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.soft_distill_v3 import features as V3

    _, game_mod = sdk_adapter.load_sdk()
    opp_name, seed, side = e["opponent"], int(e["seed"]), int(e["side"])
    if opp_name not in _W["opps"]:
        _W["opps"][opp_name] = load_any_opponent(opp_name, pool_path=str(POOL_YAML))
    opp_deck, opp_pol = _W["opps"][opp_name]
    if hasattr(opp_pol, "reset"):
        opp_pol.reset()
    teacher, deck = _W["teacher"], _W["deck"]
    tracker = V3.HistoryTracker(max_events=96)

    _seed_agent_rng(seed)
    game_mod.NEXT_SEED = seed
    game = PTCGGame(deck if side == 0 else opp_deck,
                    opp_deck if side == 0 else deck)
    obs = game.reset()
    game_mod.NEXT_SEED = None

    out: list[dict] = []
    n_dec = 0
    steps = 0
    while not game.is_terminal() and steps < 20000:
        if obs.get("select") is None:
            obs = game.step([]); steps += 1; continue
        if game.acting_player == side:
            tracker.observe(obs)
            act = [int(i) for i in teacher.agent(obs)]
            try:
                orc = candidate_oracle_features(obs)
                lethal = sorted(i for i in range(len(orc))
                                if float(orc[i][3]) > 0.5 or float(orc[i][5]) > 0.5)
            except Exception:                                   # noqa: BLE001
                lethal = []
            if lethal:
                cur = obs.get("current") or {}
                out.append({
                    "opponent": opp_name, "seed": seed, "side": side,
                    "decision_index": n_dec,
                    "turn": int(cur.get("turn", 0) or 0),
                    "context": int(obs["select"].get("context", -1)),
                    "lethal_options": lethal,
                    "teacher_choice": act,
                    "teacher_took": bool(set(lethal) & set(act)),
                    "scores": [float(x) for x in teacher.last_option_scores],
                    "history_events": [dict(x) for x in tracker.events],
                    "obs": copy.deepcopy({k: v for k, v in obs.items()
                                          if k != "search_begin_input"}),
                })
            n_dec += 1
        else:
            act = opp_pol(obs)
        obs = game.step(act)
        steps += 1
    game.finish()
    return out


def cmd_capture(args) -> None:
    from ptcg_rl.eval.opponent_pool import load_pool_set
    opponents = load_pool_set(str(_REPO / "configs/opponent_pool.yaml"), "legacy9")
    entries = [{"opponent": o, "seed": args.base_seed + oi * 900 + i, "side": i % 2}
               for oi, o in enumerate(opponents) for i in range(args.pairs)]
    print(f"=== 凍結リーサル場面の採取 === {len(entries)}試合 / {args.workers}ワーカ",
          flush=True)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=mp.get_context("spawn"),
                             initializer=_init, initargs=({},)) as ex:
        for i, r in enumerate(ex.map(_capture_game, entries)):
            rows.extend(r)
            if (i + 1) % max(1, len(entries) // 10) == 0:
                print(f"  [{i+1}/{len(entries)}] 場面{len(rows)} {time.time()-t0:.0f}s",
                      flush=True)
    took = sum(1 for r in rows if r["teacher_took"])
    meta = {"n_scenarios": len(rows), "games": len(entries),
            "teacher_took": took, "teacher_rate": took / max(1, len(rows)),
            "base_seed": args.base_seed, "pairs_per_opponent": args.pairs,
            "captured": time.strftime("%Y-%m-%d %H:%M:%S")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wb", compresslevel=6) as fh:
        pickle.dump({"meta": meta, "scenarios": rows}, fh,
                    protocol=pickle.HIGHEST_PROTOCOL)
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"保存: {args.out}")


def cmd_evaluate(args) -> None:
    import torch

    from ptcg_rl.board_reading.layer3.dataset import encode_record
    from ptcg_rl.soft_distill_v3.model import (collate_v3, load_checkpoint,
                                               topk_stable)
    d = pickle.load(gzip.open(args.scenarios, "rb"))
    scen = d["scenarios"]
    net, payload = load_checkpoint(args.ckpt, args.device)
    gate = (payload.get("model_config") or {}).get("residual_gate", "") or ""
    net.eval()
    from ptcg_rl.board_reading.layer3 import teacher_state as TS

    def _reachable(sc: dict) -> bool:
        """リーサル選択肢が教師スコアの**上位4候補内**にあるか。

        Δ は上位4候補の並べ替えしか学習していないので、外にある場面は
        構造的に届かない。主計器（D30）はこの到達可能分での取得率を正典とする。
        """
        scores = sc.get("scores") or []
        opts = sc["obs"]["select"].get("option") or []
        if len(scores) != len(opts):
            return False
        order = TS.stable_rank(scores)[:4]
        return bool(set(sc["lethal_options"]) & set(order))

    took = 0
    took_reach = 0
    n_reach = 0
    hits: list = []
    by_ctx: dict = {}
    B = 64
    for i in range(0, len(scen), B):
        chunk = scen[i:i + B]
        samples = [encode_record({"obs": s["obs"],
                                  "history_events": s["history_events"],
                                  "chosen": s["teacher_choice"],
                                  "scores": s["scores"]}, gate) for s in chunk]
        b = collate_v3(samples, args.device)
        with torch.no_grad():
            logits, count_logits, _ = net(b)
        for j, s in enumerate(chunk):
            sel = s["obs"]["select"]
            n_opt = len(sel["option"])
            lo = max(0, int(sel["minCount"]))
            hi = min(int(sel["maxCount"]), n_opt, 60)
            mask = torch.zeros_like(count_logits[j], dtype=torch.bool)
            mask[lo:hi + 1] = True
            k = int(count_logits[j].masked_fill(~mask, -1e9).argmax().item())
            act = topk_stable(logits[j, :n_opt], k) if k > 0 else []
            hit = bool(set(s["lethal_options"]) & set(act))
            took += int(hit)
            rc = _reachable(s)
            n_reach += int(rc)
            took_reach += int(rc and hit)
            hits.append({"i": i + j, "hit": hit, "reachable": rc,
                         "context": s["context"]})
            c = by_ctx.setdefault(s["context"], {"n": 0, "took": 0})
            c["n"] += 1
            c["took"] += int(hit)
    out = {"ckpt": args.ckpt, "gate": gate, "n_scenarios": len(scen),
           "took": took, "rate": took / max(1, len(scen)),
           # --- D30 で正典化された主計器: 到達可能場面での取得率 ---
           "n_reachable": n_reach, "took_reachable": took_reach,
           "rate_reachable": took_reach / max(1, n_reach),
           "hits": hits,
           "teacher_baseline": d["meta"]["teacher_took"],
           "teacher_rate": d["meta"]["teacher_rate"],
           "by_context": by_ctx}
    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--pairs", type=int, default=100)
    c.add_argument("--base-seed", type=int, default=20260807)
    c.add_argument("--workers", type=int, default=16)
    c.add_argument("--out", default="data/board_reading/g2b_lethal_frozen.pkl.gz")
    c.set_defaults(func=cmd_capture)
    e = sub.add_parser("evaluate")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--scenarios", default="data/board_reading/g2b_lethal_frozen.pkl.gz")
    e.add_argument("--device", default="cuda:1")
    e.add_argument("--out", default=None)
    e.set_defaults(func=cmd_evaluate)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
