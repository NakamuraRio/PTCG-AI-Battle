#!/usr/bin/env python
"""H5 診断: 審判V(iql_turn_phi_v1)が探索の生成する局面でも機能しているかを検証。

REQUIREMENTS §8.7.7 追加検証。V_AUC=0.808（§8.6.7）は人間の実対局の局面で
測定された値。しかし探索(turn_puct.py)がVを呼ぶのは、BC方策＋相手ヒューリスティック
のロールアウトで到達する「探索が作り出した局面」であり、同じ精度が出る保証はない。

judge_v() の全呼び出しを記録し、その試合の実際の勝敗と突き合わせてAUCを計算する。
- leaf   = 真の葉（相手ターンを分岐探索し尽くし、自分の次ターンが始まった状態）
- interim = 自ターン継続中の中間ノード評価（PUCTの初期値として使われるのみ）
IQLターン学習(§8.6.7)がVを校正したのは主に「ターン開始状態」なので、leaf/interimで
精度に差が出るかも合わせて確認する。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

_W: dict = {}


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    from ptcg_rl.soft_distill_v3.iql import _auc as _impl
    return _impl(scores, labels)


def _build(args: argparse.Namespace) -> dict:
    import ptcg_rl.mcts_expert.turn_puct as tp
    from ptcg_rl.envs import load_deck
    from ptcg_rl.eval.rule_based_opponents import load_all_opponents, load_opponent
    from ptcg_rl.mcts_expert.belief import DeckBelief
    from ptcg_rl.mcts_expert.catalog import DeckCatalog
    from ptcg_rl.mcts_expert.evaluator import V3Evaluator
    from ptcg_rl.mcts_expert.turn_rollout import make_judge_value_fn

    deck = load_deck(f"decks/{args.deck}/deck.csv")
    policy_eval = V3Evaluator(args.policy, device=args.device)
    raw_judge_v = make_judge_value_fn(args.judge, device=args.device)
    belief = DeckBelief(DeckCatalog.from_yaml(args.catalog), seed=args.seed)

    # judge_v の呼び出しコンテキスト(root_me/start_turn)を search() の入口で捕捉し、
    # leaf/interim を _expand と同一条件で分類してから記録する。
    ctx = {"root_me": None, "start_turn": None, "game_id": None}
    records: list[tuple[float, str, int]] = []

    orig_search = tp.TurnPUCTSearcher.search

    def traced_search(self, obs, history, *a, **kw):
        ctx["root_me"] = int(obs["current"]["yourIndex"])
        ctx["start_turn"] = int(obs["current"].get("turn", 0))
        return orig_search(self, obs, history, *a, **kw)

    tp.TurnPUCTSearcher.search = traced_search

    def recording_judge_v(obs, history):
        v = raw_judge_v(obs, history)
        cur = obs.get("current") or {}
        root_me = ctx["root_me"] if ctx["root_me"] is not None else int(cur.get("yourIndex", 0))
        start_turn = ctx["start_turn"] if ctx["start_turn"] is not None else int(cur.get("turn", 0))
        mover = int(cur.get("yourIndex", root_me))
        turn = int(cur.get("turn", start_turn))
        category = "leaf" if (mover == root_me and turn != start_turn) else "interim"
        # root(自分)の決定時点のターン=start_turnを「試合内の進行度」として記録する
        # （turnは葉ではopponent一巡後で+2ずれるため、序盤/中盤/終盤の区分にはstart_turnを使う）
        records.append((float(v), category, ctx["game_id"], start_turn))
        return v

    searcher = tp.TurnPUCTSearcher(
        policy_eval, recording_judge_v, belief, deck,
        cfg={"max_actions": args.max_actions, "opponent_max_actions": args.opponent_max_actions},
        history_events=args.history_events,
    )
    if args.opponents:
        names = [x.strip() for x in args.opponents.split(",") if x.strip()]
        opponents = {n: load_opponent(n) for n in names}
    else:
        opponents = load_all_opponents()
    return {
        "args": args, "deck": deck, "policy_eval": policy_eval,
        "searcher": searcher, "opponents": opponents, "ctx": ctx, "records": records,
    }


def _opponent_names(args: argparse.Namespace) -> list[str]:
    if args.opponents:
        return [x.strip() for x in args.opponents.split(",") if x.strip()]
    from ptcg_rl.eval.rule_based_opponents import OPPONENT_NAMES
    return list(OPPONENT_NAMES)


def _init_worker(args: argparse.Namespace) -> None:
    import torch
    torch.set_num_threads(1)
    global _W
    _W = _build(args)


def _play_one(task: tuple[str, int]) -> list[tuple[float, str, int, bool]]:
    """1試合ぶんの (value, category, turn, 実際に勝ったか) を返す。"""
    from ptcg_rl.envs import play_game
    from ptcg_rl.mcts_expert.turn_puct import TurnSearchPolicy

    name, game_index = task
    a = _W["args"]
    deck = _W["deck"]
    ctx = _W["ctx"]
    records = _W["records"]
    records.clear()
    ctx["game_id"] = game_index

    opp_deck, opp_policy = _W["opponents"][name]
    learner = TurnSearchPolicy(
        _W["searcher"], _W["policy_eval"], history_events=a.history_events,
        time_budget_s=a.time_budget, n_det=a.n_det, sims_per_det=a.sims,
    )
    learner.reset()
    side = game_index % 2
    if side == 0:
        result = play_game(learner, opp_policy, deck, deck1=opp_deck)
    else:
        result = play_game(opp_policy, learner, opp_deck, deck1=deck)
    won = result.winner == side  # 引き分け(-1)は False 扱い（勝敗ラベルのみ使う）
    return [(v, cat, turn, won) for v, cat, _gid, turn in records]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--policy", default="decks/Alakazam/models/human_bc_v1.pt")
    ap.add_argument("--judge", default="decks/Alakazam/models/iql_turn_phi_v1.pt")
    ap.add_argument("--catalog", default="configs/meta_decks.yaml")
    ap.add_argument("--games", type=int, default=20, help="相手ごとの試合数")
    ap.add_argument("--time-budget", type=float, default=4.0)
    ap.add_argument("--n-det", type=int, default=6)
    ap.add_argument("--sims", type=int, default=300)
    ap.add_argument("--max-actions", type=int, default=16)
    ap.add_argument("--opponent-max-actions", type=int, default=6)
    ap.add_argument("--opponents", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--history-events", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print("\n=== 審判V 探索局面キャリブレーション診断 ===")
    print(f"  judge={args.judge}")
    print(f"  試合数/相手={args.games} budget={args.time_budget}s M={args.n_det} "
          f"sims={args.sims} workers={args.workers}")

    import concurrent.futures as cf
    import multiprocessing as mp

    names = _opponent_names(args)
    tasks = [(name, gi) for name in names for gi in range(args.games)]
    ctx = mp.get_context("spawn")
    all_records: list[tuple[float, str, int, bool]] = []
    per_opponent: dict[str, list[tuple[float, str, int, bool]]] = {n: [] for n in names}
    completed = 0
    with cf.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=ctx,
        initializer=_init_worker, initargs=(args,),
    ) as ex:
        futures = {ex.submit(_play_one, t): t for t in tasks}
        for fut in cf.as_completed(futures):
            name, _gi = futures[fut]
            recs = fut.result()
            all_records.extend(recs)
            per_opponent[name].extend(recs)
            completed += 1
            if completed % 5 == 0 or completed == len(tasks):
                print(f"  {completed}/{len(tasks)} 試合完了 (累計records={len(all_records)})",
                      flush=True)

    # 序盤/中盤/終盤の区分。turnはグローバル手番カウンタ(自分のみ+2刻み)。
    # mean_turns実測(10.8〜12.9)を踏まえ、0-3/4-7/8+の3区分にする。
    _PHASES = [("序盤(turn0-3)", 0, 3), ("中盤(turn4-7)", 4, 7), ("終盤(turn8+)", 8, 10**9)]

    def _phase_of(turn: int) -> str:
        for label, lo, hi in _PHASES:
            if lo <= turn <= hi:
                return label
        return _PHASES[-1][0]

    def _auc_of(recs: list[tuple[float, str, int, bool]]) -> tuple[float, int]:
        if not recs:
            return float("nan"), 0
        arr = np.asarray([(v, 1.0 if w else 0.0) for v, _c, _t, w in recs])
        return _auc(arr[:, 0], arr[:, 1]), len(recs)

    def _report(label: str, recs: list[tuple[float, str, int, bool]]) -> dict:
        out: dict = {"n": len(recs)}
        out["auc_overall"], _ = _auc_of(recs)
        for cat in ("leaf", "interim"):
            sub = [r for r in recs if r[1] == cat]
            auc, n = _auc_of(sub)
            out[f"n_{cat}"] = n
            out[f"auc_{cat}"] = auc
            out[f"mean_v_{cat}"] = float(np.mean([v for v, *_r in sub])) if sub else float("nan")
        print(f"\n[{label}] n={out['n']} 全体AUC={out['auc_overall']:.4f} | "
              f"leaf: n={out['n_leaf']} AUC={out['auc_leaf']:.4f} | "
              f"interim: n={out['n_interim']} AUC={out['auc_interim']:.4f}")
        phase_out: dict = {}
        for phase_label, _lo, _hi in _PHASES:
            sub = [r for r in recs if _phase_of(r[2]) == phase_label]
            auc, n = _auc_of(sub)
            leaf_auc, leaf_n = _auc_of([r for r in sub if r[1] == "leaf"])
            phase_out[phase_label] = {"n": n, "auc": auc, "n_leaf": leaf_n, "auc_leaf": leaf_auc}
            print(f"    {phase_label}: n={n:>7d} AUC={auc:.4f} | "
                  f"(うちleaf n={leaf_n:>6d} AUC={leaf_auc:.4f})")
        out["by_phase"] = phase_out
        return out

    print("\n" + "=" * 70)
    results = {"overall": _report("全体", all_records)}
    for name in names:
        results[name] = _report(name, per_opponent[name])

    print(f"\n参考: 人間ログでの測定値 V_AUC=0.808（§8.6.7, 3,473ターン, 実対局の局面）")

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved -> {path}")


if __name__ == "__main__":
    main()
