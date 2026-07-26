#!/usr/bin/env python
"""開始状態プールの構築と復元検証（HSD-RC Phase 0）。

例:
  # デモセッションからプール構築
  .venv/bin/python scripts/build_start_pool.py build \
      data/human_matches/llm_batch_v1_* -o data/start_pool/Dragapult/v1/pool.jsonl

  # Gate-P0: サンプルをsearch_beginで復元し終局到達率を測る
  .venv/bin/python scripts/build_start_pool.py validate \
      data/start_pool/Dragapult/v1/pool.jsonl -n 30
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def cmd_build(args) -> None:
    from ptcg_rl.data.start_pool import build_pool
    manifest = build_pool([Path(s) for s in args.sessions],
                          Path(args.out), min_turn=args.min_turn,
                          layers=args.layers,
                          only_tags=set(args.tags.split(",")) if args.tags else None)
    print(json.dumps(manifest, ensure_ascii=False, indent=1))


def cmd_validate(args) -> None:
    """Gate-P0: 復元健全性。終局到達率・search_beginエラー率を実測する。"""
    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.mcts_expert.belief import _sample_hidden_zones

    entries = [json.loads(line) for line in Path(args.pool).open(encoding="utf-8")]
    rng = random.Random(args.seed)
    picks = rng.sample(entries, min(args.n, len(entries)))
    api, _ = sdk_adapter.load_sdk()
    ok = begin_fail = truncated = 0
    for e in picks:
        obs, seat = e["obs"], int(e["seat"])
        decks = [e["decks"]["player0"], e["decks"]["player1"]]
        try:
            y_deck, y_prize, _, _ = _sample_hidden_zones(
                obs, seat, list(decks[seat]), rng,
                include_hand=False, include_active=False)
            o_deck, o_prize, o_hand, o_active = _sample_hidden_zones(
                obs, 1 - seat, list(decks[1 - seat]), rng,
                include_hand=True, include_active=True)
            state = api.search_begin(
                api.to_observation_class(obs),
                your_deck=list(y_deck), your_prize=list(y_prize),
                opponent_deck=list(o_deck), opponent_prize=list(o_prize),
                opponent_hand=list(o_hand), opponent_active=list(o_active))
        except Exception:
            begin_fail += 1
            continue
        cur_obs, steps = asdict(state.observation), 0
        while steps < args.max_steps:
            cur = cur_obs.get("current") or {}
            if int(cur.get("result", -1)) >= 0:
                ok += 1
                break
            sel = cur_obs.get("select")
            if sel is None:
                idx = []
            else:
                n = len(sel.get("option") or [])
                k = min(rng.randint(int(sel.get("minCount", 0)),
                                    int(sel.get("maxCount", 0))), n)
                idx = rng.sample(range(n), k) if k > 0 else []
            try:
                state = api.search_step(state.searchId, idx)
            except Exception:
                break
            cur_obs = asdict(state.observation)
            steps += 1
        else:
            truncated += 1
        api.search_end()
    n = len(picks)
    report = {
        "sampled": n,
        "terminal_ok": ok,
        "terminal_rate": ok / n,
        "search_begin_fail": begin_fail,
        "begin_fail_rate": begin_fail / n,
        "truncated": truncated,
        "gate_p0_pass": (ok / n >= 0.95 and begin_fail / n < 0.02),
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("sessions", nargs="+")
    b.add_argument("-o", "--out", required=True)
    b.add_argument("--min-turn", type=int, default=1)
    b.add_argument("--layers", type=int, default=4)
    b.add_argument("--tags", default=None,
                   help="このタグを1つ以上持つ状態だけ採用（カンマ区切り）")
    b.set_defaults(func=cmd_build)
    v = sub.add_parser("validate")
    v.add_argument("pool")
    v.add_argument("-n", type=int, default=30)
    v.add_argument("--max-steps", type=int, default=3000)
    v.add_argument("--seed", type=int, default=7)
    v.set_defaults(func=cmd_validate)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
