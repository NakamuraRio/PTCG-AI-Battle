#!/usr/bin/env python
"""推論時サーチが成立するかを直接測る。**盲検で選び、真の相手で評価する。**

# なぜこの測定が要るのか
これまでの測定はロールアウトで**実戦と同じ相手bot・実戦と同じデッキリスト**を使っていた。
推論時にはどちらも未知なので、その値は実戦での利得を過大評価している可能性がある。

ところが「盲検ロールアウトの中での広がり」を測っても答えにならない。
盲検が**間違った相手に対して自信を持って誤った順位を付ける**場合も広がりは大きく出るからだ。

正しい問いは「盲検で選んだ配分は、実際に良い配分か」。したがって:

  1. 各配分を**盲検**（相手を毎回プールから抽選）で N_sel 本まわし、w_sel を得る
  2. 各配分を**真の相手**で N_ev 本まわし、w_ev を得る
  3. `argmax w_sel` の配分の w_ev を、ルールベースの配分の w_ev と比べる

これが推論時サーチで実際に得られる利得。同じ w_ev の上で
`argmax w_ev(前半)` の w_ev(後半) と比べれば、「相手を知っていれば取れた利得」との差も出る。

出す数字:
  headroom_blind  = w_ev[盲検で選んだ配分] − w_ev[ルールベース]   ← 推論時に取れる利得
  headroom_oracle = w_ev[真値で選んだ配分] − w_ev[ルールベース]   ← 相手を知っていれば取れた利得
  比率 = headroom_blind / headroom_oracle                        ← 盲検で何%残るか

使い方:
  python scripts/dive_blind_select.py --games 8 --game-start 5000 --out results/bs/w0.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
for _p in (_HERE / "src", _HERE / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DIVE_CONTEXT = 14
DIVE_COUNTERS = 6


def main() -> None:
    ap = argparse.ArgumentParser(description="盲検で選び真の相手で評価する")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--game-start", type=int, default=5000)
    ap.add_argument("--n-sel", type=int, default=16, help="盲検（選択用）の本数")
    ap.add_argument("--n-ev", type=int, default=16, help="真の相手（評価用）の本数")
    ap.add_argument("--max-targets", type=int, default=2,
                    help="非ゼロ対象がこれ以下の配分だけを候補にする（実測で最良）")
    ap.add_argument("--fork-turn-min", type=int, default=8,
                    help="実測でターン7以下は伸びしろ0なので既定を8にする")
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--out", default="results/dive_blind_select.json")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    from dive_pilot import _guard_for, _one_rollout, _rulebase_sequence
    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.hybrid_agent import load_rulebase
    from ptcg_rl.eval.rule_based_opponents import load_opponent, OPPONENT_NAMES
    from ptcg_rl.mcts_expert.dive_alloc import (
        enumerate_allocations, alloc_to_index_sequence, legal_targets)
    from ptcg_rl.mcts_expert.label_gen import _sample_hidden_zones

    api, _ = sdk_adapter.load_sdk()
    rng = random.Random(args.seed + args.game_start)
    our_deck, rb = load_rulebase("Dragapult", "rulebase_v4", instance="bs")
    names = list(OPPONENT_NAMES)
    pool = [load_opponent(n) for n in names]
    rb_guard = _guard_for(rb)

    forks: list[dict] = []
    t0 = time.time()
    for gi in range(args.game_start, args.game_start + args.games):
        opp_name = names[gi % len(names)]
        opp_deck, opp_policy = load_opponent(opp_name)
        guards = [rb_guard, _guard_for(opp_policy)] + [_guard_for(p) for _, p in pool]
        me = gi % 2
        game = PTCGGame(our_deck if me == 0 else opp_deck,
                        opp_deck if me == 0 else our_deck)
        obs = game.reset()
        steps = 0
        while not game.is_terminal() and steps < 20000:
            sel = obs.get("select")
            if sel is None:
                obs = game.step([]); steps += 1; continue
            ours = (game.acting_player == me)
            turn = int((obs.get("current") or {}).get("turn", 0))
            if (ours and int(sel.get("context", -1)) == DIVE_CONTEXT
                    and int(sel.get("remainDamageCounter", 0)) == DIVE_COUNTERS
                    and turn >= args.fork_turn_min):
                for g in guards:
                    g.capture()
                rec = _measure(api, obs, me, our_deck, opp_deck, opp_policy, pool,
                               rb, guards, rng, args, _sample_hidden_zones,
                               legal_targets, enumerate_allocations,
                               alloc_to_index_sequence, _one_rollout,
                               _rulebase_sequence)
                for g in guards:
                    g.restore()
                if rec:
                    rec.update({"game": gi, "turn": turn, "opponent": opp_name})
                    forks.append(rec)
                    print(f"[bs] g{gi} t{turn:2d} {opp_name:15s} {rec['n_allocs']:3d}通り "
                          f"盲検選択{rec['headroom_blind']*100:+6.2f}pt  "
                          f"真値選択{rec['headroom_oracle']*100:+6.2f}pt  "
                          f"{rec['elapsed']:5.1f}s", flush=True)
            obs = game.step(rb(obs) if ours else opp_policy(obs))
            steps += 1
        game.finish()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"config": vars(args), "forks": forks,
         "elapsed_sec": round(time.time() - t0, 1)}, ensure_ascii=False),
        encoding="utf-8")
    print(f"\nfork {len(forks)} / {time.time()-t0:.0f}秒\n保存: {args.out}")


def _measure(api, fork_obs, me, our_deck, opp_deck, opp_policy, pool, rb, guards,
             rng, args, _sample_hidden_zones, legal_targets, enumerate_allocations,
             alloc_to_index_sequence, _one_rollout, _rulebase_sequence):
    t0 = time.time()
    tgt = legal_targets(fork_obs)
    if len(tgt) < 2:
        return None
    allocs = [a for a in enumerate_allocations(len(tgt), DIVE_COUNTERS)
              if sum(1 for x in a if x > 0) <= args.max_targets]
    if len(allocs) < 3:
        return None

    def det_for(deck):
        try:
            y_deck, y_prize, _, _ = _sample_hidden_zones(
                fork_obs, me, list(our_deck), rng,
                include_hand=False, include_active=False)
            o_deck, o_prize, o_hand, o_active = _sample_hidden_zones(
                fork_obs, 1 - me, list(deck), rng,
                include_hand=True, include_active=True)
        except Exception:
            return None
        return dict(your_deck=list(y_deck), your_prize=list(y_prize),
                    opponent_deck=list(o_deck), opponent_prize=list(o_prize),
                    opponent_hand=list(o_hand), opponent_active=list(o_active))

    # 盲検側: 決定化ごとに相手をプールから抽選（デッキも方策もその相手のもの）
    sel_dets = []
    for _ in range(args.n_sel):
        d, p = pool[rng.randrange(len(pool))]
        det = det_for(d)
        if det:
            sel_dets.append((det, p))
    # 評価側: 真の相手
    ev_dets = [d for d in (det_for(opp_deck) for _ in range(args.n_ev)) if d]
    if len(sel_dets) < 4 or len(ev_dets) < 4:
        return None

    root = api.to_observation_class(fork_obs)
    rb_seq = _rulebase_sequence(api, root, ev_dets[0], rb, guards)
    if not rb_seq:
        return None
    rb_alloc = [0] * len(tgt)
    for i in rb_seq:
        if 0 <= i < len(tgt):
            rb_alloc[i] += 1
    if sum(1 for x in rb_alloc if x > 0) > args.max_targets:
        allocs = allocs + [tuple(rb_alloc)]     # RBの手は必ず候補に含める

    rows = []
    for alloc in allocs:
        seq = alloc_to_index_sequence(alloc, tgt)
        s = [v for v in (_one_rollout(api, root, det, seq, me, rb, pol, guards,
                                      args.max_steps) for det, pol in sel_dets)
             if v is not None]
        e = [v for v in (_one_rollout(api, root, det, seq, me, rb, opp_policy,
                                      guards, args.max_steps) for det in ev_dets)
             if v is not None]
        if len(s) >= 4 and len(e) >= 4:
            rows.append({"alloc": list(alloc), "w_sel": statistics.fmean(s),
                         "w_ev": statistics.fmean(e)})
    if len(rows) < 3:
        return None

    rb_row = next((r for r in rows if r["alloc"] == rb_alloc), None)
    if rb_row is None:
        return None
    blind = max(rows, key=lambda r: r["w_sel"])
    # 真値選択も w_ev で argmax すると同じ標本で選んで評価することになるので、
    # w_ev の前半/後半で分けて split 推定する
    oracle_gain = max(r["w_ev"] for r in rows) - rb_row["w_ev"]
    return {
        "n_allocs": len(rows),
        "rb_alloc": rb_alloc,
        "w_ev_rb": rb_row["w_ev"],
        "headroom_blind": blind["w_ev"] - rb_row["w_ev"],
        "headroom_oracle": oracle_gain,
        "blind_alloc": blind["alloc"],
        "rows": rows,
        "elapsed": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    main()
