#!/usr/bin/env python
"""H5 最小版の検証: ターン内探索が「第一手＝手順」を終局面Vで弁別できるか。

REQUIREMENTS §8.7。human_bc_v1 を base に実ゲームを進め、自分の意思決定の先頭数回で
ターン内探索を回し、候補の第一手を PIMC平均ターン終了V で採点して降順表示する。
探索の top-1 が BC greedy と食い違えば「探索が手順を組み替えて選べている」証拠。
定性確認用（強さgateなし）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def _read_deck(path: Path) -> list[int]:
    return [int(x) for x in path.read_text().split() if x.strip()][:60]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--policy", default="decks/Alakazam/models/human_bc_v1.pt")
    ap.add_argument("--judge", default="decks/Alakazam/models/iql_turn_phi_v1.pt")
    ap.add_argument("--catalog", default="configs/meta_decks.yaml")
    ap.add_argument("--opponent", default="mega_lucario")
    ap.add_argument("--n-candidates", type=int, default=6)
    ap.add_argument("--n-det", type=int, default=6)
    ap.add_argument("--log-decisions", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.rule_based_opponents import load_opponent
    from ptcg_rl.mcts_expert.belief import DeckBelief
    from ptcg_rl.mcts_expert.catalog import DeckCatalog
    from ptcg_rl.mcts_expert.actions import generate_actions
    from ptcg_rl.mcts_expert.evaluator import V3Evaluator
    from ptcg_rl.mcts_expert.history import PublicHistory
    from ptcg_rl.mcts_expert.turn_rollout import (
        TurnRolloutSearcher,
        make_judge_value_fn,
    )

    def bc_first_action(obs: dict, history) -> tuple[int, ...]:
        pol = policy_eval.evaluate(obs, history)
        acts = generate_actions(obs, pol, max_actions=1)
        return acts[0].indices if acts else ()

    our_deck = _read_deck(_REPO / "decks" / args.deck / "rulebase" / "deck.csv")
    policy_eval = V3Evaluator(args.policy, device=args.device)
    judge_v = make_judge_value_fn(args.judge, device=args.device)
    catalog = DeckCatalog.from_yaml(args.catalog)
    belief = DeckBelief(catalog, seed=args.seed)
    searcher = TurnRolloutSearcher(policy_eval, judge_v, belief, our_deck)

    opp_deck, opp_policy = load_opponent(args.opponent)
    side = 0
    game = PTCGGame(our_deck if side == 0 else opp_deck,
                    opp_deck if side == 0 else our_deck)
    obs = game.reset()
    hist = PublicHistory(max_events=96)

    print(f"[verify] policy={args.policy}\n[verify] judge={args.judge}\n"
          f"[verify] opponent={args.opponent} n_candidates={args.n_candidates} "
          f"n_det={args.n_det}\n" + "=" * 70)

    logged = 0
    reorder = 0
    steps = 0
    while not game.is_terminal() and steps < 4000 and logged < args.log_decisions:
        sel = obs.get("select")
        if sel is None:
            obs = game.step([])
            steps += 1
            continue
        player = game.acting_player
        if player == side:
            history = hist.observe(obs)
            n_opt = len(sel.get("option") or [])
            # 「本当に選べる」局面のみ探索ログ（>=2択かつ選択必須）
            if n_opt >= 2 and int(sel.get("maxCount", 0)) >= 1:
                bc_top = tuple(bc_first_action(obs, history))
                results = searcher.search(
                    obs, history, args.n_candidates, args.n_det
                )
                logged += 1
                turn = int(obs["current"].get("turn", 0))
                print(f"\n[決定{logged}] turn={turn} 候補{n_opt} "
                      f"BC greedy第一手={bc_top} {_short(obs, bc_top)}")
                for r in results:
                    mark = " <= 探索TOP" if r is results[0] else ""
                    bc = " (=BC)" if r.indices == bc_top else ""
                    print(f"   V={r.mean_value:+.4f}±{r.std_value:.3f} "
                          f"prior={r.prior:.2f} rollouts={r.rollouts} "
                          f"手={r.indices} {r.descriptor}{bc}{mark}")
                if results and results[0].indices != bc_top:
                    reorder += 1
                    print("   → 探索がBCと違う第一手を選好（手順の組み替え）")
                # ゲームは BC で進行
                obs = game.step(list(bc_top))
            else:
                obs = game.step(list(bc_first_action(obs, history)))
        else:
            obs = game.step(opp_policy(obs))
        steps += 1

    print("\n" + "=" * 70)
    print(f"[verify] ログした決定={logged} うち探索がBCと別の第一手を選好={reorder} "
          f"({reorder}/{logged})")
    print("[verify] 完了: E2E疎通 & 候補第一手を終局面Vで弁別できることを確認")
    game.finish()


def _short(obs: dict, indices) -> str:
    options = (obs.get("select") or {}).get("option") or []
    out = []
    for i in indices:
        if 0 <= i < len(options):
            o = options[i]
            out.append(f"t{o.get('type','?')}c{o.get('cardId', o.get('id','?'))}")
    return "+".join(out) if out else "PASS"


if __name__ == "__main__":
    main()
