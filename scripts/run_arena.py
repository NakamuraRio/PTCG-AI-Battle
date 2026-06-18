#!/usr/bin/env python
"""エージェント対戦 + TrueSkill rating のCLI。

例:
  python scripts/run_arena.py --a random --b random --games 50
  python scripts/run_arena.py --a policy --a-ckpt models/policy_latest.pt --b random
"""
from __future__ import annotations
import argparse
from ptcg_rl.agents import RandomAgent, PolicyAgent
from ptcg_rl.eval import run_arena, RatingTracker


def _build(kind: str, ckpt: str | None, obs_dim: int, num_actions: int, seed: int = 0):
    if kind == "random":
        return RandomAgent(seed=seed)
    if kind == "policy":
        if not ckpt:
            raise SystemExit("policy には --*-ckpt が必要です")
        return PolicyAgent.from_checkpoint(ckpt, obs_dim, num_actions)
    raise SystemExit(f"unknown agent kind: {kind}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="random")
    ap.add_argument("--b", default="random")
    ap.add_argument("--a-ckpt", default=None)
    ap.add_argument("--b-ckpt", default=None)
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--obs-dim", type=int, default=64)
    ap.add_argument("--num-actions", type=int, default=16)
    args = ap.parse_args()

    a = _build(args.a, args.a_ckpt, args.obs_dim, args.num_actions, seed=0)
    b = _build(args.b, args.b_ckpt, args.obs_dim, args.num_actions, seed=1)
    ek = dict(obs_dim=args.obs_dim, num_actions=args.num_actions)
    res = run_arena(a, b, games=args.games, env_kwargs=ek)
    print("arena:", res)

    rt = RatingTracker()
    for g in range(args.games):
        from ptcg_rl.eval.arena import play_match
        r = play_match(a, b, env_kwargs=ek, seed=g)
        rt.update("A", "B", r)
    print("rating:", rt.summary())


if __name__ == "__main__":
    main()
