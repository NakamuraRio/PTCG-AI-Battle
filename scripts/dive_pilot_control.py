#!/usr/bin/env python
"""パイロット計測の**陽性対照**。ハーネスが「本当にある効果」を検出できるか確かめる。

# なぜ要るのか
210通りの配分で相関が0だったとき、解釈は2通りある:
  (a) 配分に本当に優劣が無い          → CRR-MC を進める意味が無い
  (b) ハーネスが効果を検出できていない → 計測が壊れている
この2つは相関の値だけでは区別できない。**効果が確実に存在する比較**を
まったく同じ機構（同じフォーク・同じ決定化・同じロールアウト）で測り、
そちらで大きな差と高い相関が出ることを確認して初めて (a) と言える。

# 対照として何を比べるか
同じフォークから、自分の後続方策だけを差し替える:
  arm A: rulebase_v4          （本番の方策）
  arm B: 最小合法手のみ        （毎回 minCount 個の先頭を選ぶ＝ほぼ何もしない）
Bが著しく弱いことは自明なので、w の差が大きく出なければハーネスが壊れている。

さらに「差の大きさに対する検出力」も測る:
  arm C: rulebase_v4 だが 20% の確率でランダム合法手に差し替え（弱いノイズ版）
Cとの差は中程度になるはずで、「どの程度の効果量なら見えるか」の実測になる。

使い方:
  python scripts/dive_pilot_control.py --forks 6 --rollouts 32
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))
if str(_HERE / "scripts") not in sys.path:
    sys.path.insert(0, str(_HERE / "scripts"))

DIVE_CONTEXT = 14
DIVE_COUNTERS = 6


def _minimal(sel: dict) -> list[int]:
    mn = max(0, int(sel.get("minCount", 0)))
    return list(range(min(mn, len(sel.get("option") or []))))


def _noisy(rb, rng: random.Random, p: float):
    def pol(obs):
        sel = obs.get("select") or {}
        opts = sel.get("option") or []
        if opts and rng.random() < p:
            mn = max(1, int(sel.get("minCount", 1)))
            mx = max(mn, int(sel.get("maxCount", mn)))
            k = min(len(opts), rng.randint(mn, mx))
            return rng.sample(range(len(opts)), k)
        return rb(obs)
    return pol


def main() -> None:
    ap = argparse.ArgumentParser(description="ハーネスの陽性対照")
    ap.add_argument("--forks", type=int, default=6)
    ap.add_argument("--rollouts", type=int, default=32)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--fork-turn-min", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--opponent", default="mega_lucario")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default="results/dive_pilot_control.json")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    from dive_pilot import _guard_for, _one_rollout, _as_dict
    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.hybrid_agent import load_rulebase
    from ptcg_rl.eval.rule_based_opponents import load_opponent
    from ptcg_rl.mcts_expert.label_gen import _sample_hidden_zones
    from ptcg_rl.mcts_expert.dive_alloc import legal_targets, alloc_to_index_sequence

    api, _ = sdk_adapter.load_sdk()
    rng = random.Random(args.seed)
    our_deck, rb = load_rulebase("Dragapult", "rulebase_v4", instance="ctl")
    opp_deck, opp_policy = load_opponent(args.opponent)
    guards = [_guard_for(rb), _guard_for(opp_policy)]

    ARMS = [("rulebase_v4", rb),
            ("noisy20%", _noisy(rb, random.Random(args.seed + 1), 0.20)),
            ("最小合法手のみ", lambda o: _minimal(o.get("select") or {}))]

    out = []
    me = 0
    for gi in range(args.games):
        if len(out) >= args.forks:
            break
        game = PTCGGame(our_deck, opp_deck)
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
                    and turn >= args.fork_turn_min and len(out) < args.forks):
                for g in guards:
                    g.capture()
                rec = _measure(api, obs, me, our_deck, opp_deck, opp_policy,
                               guards, rng, args, ARMS, _sample_hidden_zones,
                               legal_targets, alloc_to_index_sequence,
                               _one_rollout)
                for g in guards:
                    g.restore()
                if rec:
                    rec.update({"game": gi, "turn": turn})
                    out.append(rec)
                    print(f"[control] g{gi} t{turn:2d}  " + "  ".join(
                        f"{n}={v*100:5.1f}%" for n, v in rec["arm_w"].items()),
                        flush=True)
            obs = game.step(rb(obs) if ours else opp_policy(obs))
            steps += 1
        game.finish()

    _report(out, args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"forks": out, "config": vars(args)},
                                         ensure_ascii=False), encoding="utf-8")
    print(f"保存: {args.out}")


def _measure(api, fork_obs, me, our_deck, opp_deck, opp_policy, guards, rng,
             args, ARMS, _sample_hidden_zones, legal_targets,
             alloc_to_index_sequence, _one_rollout):
    tgt = legal_targets(fork_obs)
    if len(tgt) < 2:
        return None
    dets = []
    for _ in range(args.rollouts):
        try:
            y_deck, y_prize, _, _ = _sample_hidden_zones(
                fork_obs, me, list(our_deck), rng, include_hand=False,
                include_active=False)
            o_deck, o_prize, o_hand, o_active = _sample_hidden_zones(
                fork_obs, 1 - me, list(opp_deck), rng, include_hand=True,
                include_active=True)
        except Exception:
            continue
        dets.append(dict(your_deck=list(y_deck), your_prize=list(y_prize),
                         opponent_deck=list(o_deck), opponent_prize=list(o_prize),
                         opponent_hand=list(o_hand), opponent_active=list(o_active)))
    if len(dets) < 8:
        return None
    root = api.to_observation_class(fork_obs)
    # 配分は全アームで固定（先頭ターゲットに6個）。差は後続方策だけから来る
    seq = alloc_to_index_sequence(tuple([6] + [0] * (len(tgt) - 1)), tgt)

    arm_w, arm_out = {}, {}
    for name, pol in ARMS:
        outs = []
        for det in dets:
            v = _one_rollout(api, root, det, seq, me, pol, opp_policy,
                             guards, args.max_steps)
            if v is not None:
                outs.append(v)
        if len(outs) < 4:
            return None
        arm_w[name] = statistics.fmean(outs)
        arm_out[name] = outs
    return {"arm_w": arm_w, "arm_outcomes": arm_out, "n_det": len(dets)}


def _report(forks, args) -> None:
    if not forks:
        print("フォーク0件"); return
    names = list(forks[0]["arm_w"].keys())
    print("\n" + "=" * 66)
    print(f"陽性対照 — フォーク {len(forks)} 件 / 決定化 {args.rollouts} 本")
    print("=" * 66)
    base = names[0]
    for n in names:
        vals = [f["arm_w"][n] for f in forks]
        m = statistics.fmean(vals)
        se = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0
        d = ""
        if n != base:
            diffs = [f["arm_w"][n] - f["arm_w"][base] for f in forks]
            md = statistics.fmean(diffs)
            sd = (statistics.stdev(diffs) / math.sqrt(len(diffs))
                  if len(diffs) > 1 else 0)
            d = f"   {base}比 {md*100:+6.2f}pt ± {1.96*sd*100:.2f}"
        print(f"  {n:16s} w = {m*100:5.2f}% ± {1.96*se*100:.2f}{d}")
    print("\n判定: 最小合法手との差が十分大きく有意なら、ハーネスは実在の効果を検出できる。")
    print("      その状態で210配分の相関が0なら、『配分に優劣が無い』と結論してよい。")


if __name__ == "__main__":
    main()
