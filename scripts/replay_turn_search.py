#!/usr/bin/env python
"""ターン探索エージェントの公式SDKリプレイHTMLを生成する。

eval_turn_search.py の _build() をそのまま流用して S1 構成の探索方策を組み、
kaggle_environments の cabt でルールベース各相手と1試合ずつ実行して
decks/<deck>/replays/ts_<opp>.html に保存する（人間のレビュー用）。

使い方:
  .venv/bin/python scripts/replay_turn_search.py --deck Dragapult \
      --policy decks/Dragapult/models/mix_bc_v1.pt \
      --rank decks/Dragapult/models/leaf_rank_v1.pt
"""
from __future__ import annotations
import argparse
import contextlib
import importlib.util
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

OPPONENTS = ["mega_lucario", "ionos", "dragapult", "mega_abomasnow"]


@contextlib.contextmanager
def _chdir(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_opponent_agent(name: str):
    """opponents/<name>/main.py の公式 agent(obs)->list をロードする。"""
    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    d = _HERE / "opponents" / name
    with _chdir(d):
        spec = importlib.util.spec_from_file_location(f"_opp_{name}", d / "main.py")
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.agent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Dragapult")
    ap.add_argument("--policy", default="decks/Dragapult/models/mix_bc_v1.pt")
    ap.add_argument("--rank", default="decks/Dragapult/models/leaf_rank_v1.pt")
    ap.add_argument("--opponents", default=",".join(OPPONENTS))
    ap.add_argument("--time-budget", type=float, default=20.0)
    ap.add_argument("--sims", type=int, default=300)
    ap.add_argument("--n-det", type=int, default=1)
    ap.add_argument("--early-bc-turns", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # eval_turn_search の構築器を流用（S1構成と完全一致させるため）
    sys.path.insert(0, str(_HERE / "scripts"))
    ets = importlib.import_module("eval_turn_search")
    build_args = argparse.Namespace(
        deck=args.deck, policy=args.policy, leaf="rank", rank=args.rank,
        leaf_eval="turn-end", veot=f"decks/{args.deck}/models/veot_v1.pt",
        judge="decks/Alakazam/models/iql_turn_phi_v1.pt",  # leaf=rank では未使用
        early_bc_turns=args.early_bc_turns, n_det=args.n_det, sims=args.sims,
        time_budget=args.time_budget, device="cpu", history_events=96,
        rollout_max_decisions=None, seed=args.seed,
        # 以下 eval_turn_search.py の argparse 既定値と同一
        catalog="configs/meta_decks.yaml", opponents=args.opponents,
        pw_alpha=0.5, pw_c=1.0, candidate_cap=48, pool_cap=20,
        root_pw_c=2.0, root_dirichlet_frac=0.25, dirichlet_alpha=0.3,
        max_actions=16, opponent_max_actions=6,
    )
    built = ets._build(build_args)
    from ptcg_rl.envs import load_deck
    from ptcg_rl.eval.cabt_replay import run_cabt, save_cabt_html
    from ptcg_rl.mcts_expert.turn_puct import TurnSearchPolicy

    deck_ids = load_deck(f"decks/{args.deck}/deck.csv")
    out_dir = _HERE / "decks" / args.deck / "replays"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in args.opponents.split(","):
        name = name.strip()
        policy = TurnSearchPolicy(
            built["searcher"], built["policy_eval"], history_events=96,
            time_budget_s=args.time_budget, n_det=args.n_det,
            sims_per_det=args.sims, early_bc_turns=args.early_bc_turns,
        )

        def ts_agent(obs: dict) -> list:
            if obs.get("select") is None:
                return list(deck_ids)
            return policy(obs)

        opp_agent = load_opponent_agent(name)
        print(f"[replay] vs {name} 実行中…", flush=True)
        env = run_cabt(ts_agent, opp_agent)
        out = out_dir / f"ts_{name}.html"
        save_cabt_html(env, out)
        rw = env.steps[-1][0].get("reward")
        print(f"[replay] -> {out}  (先手=探索側 reward={rw})", flush=True)


if __name__ == "__main__":
    main()
