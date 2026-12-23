"""指名された1試合を決定的に再現し、読める形の棋譜として出力する。

なぜ必要か
----------
指標が動いたことと、その動きが「正しい」ことは別問題である。
`prizes_taken` が増えても、それが相手の事故によるものなら再現性は無い。
集計は仮説を立てる装置であり、**因果を確定させるのは棋譜**である。

エンジンはシード固定で完全決定的なので、(相手, シード, 先後) さえ分かれば
評価時とビット単位で同じ試合を再生できる。--diff を付けると2腕を同時に走らせ、
**最初に選択が分かれたターン**を検出して、そこから両者の分岐を並べて表示する。

使い方
------
  # 単体再生
  python scripts/eval_replay.py --arm rb:decks/Hydrapple/rulebase \
      --deck-csv decks/Hydrapple/deck.csv --opponent mega_lucario --seed 20260807 --side 0

  # 2腕の分岐比較（eval_compare.py が指名した試合をそのまま貼る）
  python scripts/eval_replay.py --arm nn:new.pth --arm-b nn:base.pth \
      --deck-csv decks/Hydrapple/deck.csv --opponent mega_lucario --seed 20260809 --side 1 --diff

  # 結果jsonから腕仕様とデッキを引き継ぐ（推奨）
  python scripts/eval_replay.py --result results/x.json --result-b results/y.json \
      --opponent mega_lucario --seed 20260809 --side 1 --diff
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
SEEDED_SDK = str(_HERE / "engine_seeded" / "sdk")
os.environ.setdefault("PTCG_SDK_DIR", SEEDED_SDK)
sys.path.insert(0, str(_HERE / "src"))
sys.path.insert(0, str(_HERE / "scripts"))


def trace_game(arm_spec: str, deck_csv: str, opponent: str, seed: int, side: int,
               max_steps: int = 20000) -> dict:
    """1試合を再生し、自分の全決定を人が読める形で記録する。"""
    from paired_eval import _make_arm, _seed_agent_rng
    from ptcg_rl.envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.metrics import GameMetrics, load_plugin
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.llm_agent.serialize import (  # 既存の可読化ヘルパを再利用
        _log_line, describe_option, render_board)

    deck = [int(x) for x in Path(deck_csv).read_text().split() if x.strip()][:60]
    policy = _make_arm(arm_spec, deck)
    opp_deck, opp_policy = load_any_opponent(
        opponent, pool_path=str(_HERE / "configs/opponent_pool.yaml"))
    if hasattr(opp_policy, "reset"):
        opp_policy.reset()

    _seed_agent_rng(seed)
    game_mod.NEXT_SEED = seed
    game = PTCGGame(deck if side == 0 else opp_deck, opp_deck if side == 0 else deck)
    obs = game.reset()
    game_mod.NEXT_SEED = None

    plug, _ = load_plugin(str(Path(deck_csv).parent), {"learner": side, "deck": deck})
    rec = GameMetrics(learner_side=side, plugin=plug)
    rec.ingest(obs)

    steps = 0
    # stream は「観測順＝実際の進行順」。ログは常に直後の決定より前に起きた事象なので、
    # 1本のリストに順に積むだけで正しい時系列になる。
    stream: list[dict] = []
    events: list[dict] = []       # 中立イベント（ターン境界・攻撃・きぜつ等）
    decisions: list[dict] = []    # 自分の決定
    n_seen = 0
    pos = {0: 0, 1: 0}
    while not game.is_terminal() and steps < max_steps:
        cur = obs.get("current") or {}
        viewer = int(cur.get("yourIndex", 0))
        logs = obs.get("logs") or []
        skip = max(0, min(n_seen - pos[viewer], len(logs)))
        for lg in logs[skip:]:
            line = _log_line(lg, side)
            if line:
                e = {"turn": int(cur.get("turn", 0) or 0), "text": line}
                events.append(e)
                stream.append({"kind": "log", **e})
            n_seen += 1
        pos[viewer] = n_seen

        if obs.get("select") is None:
            obs = game.step([]); steps += 1; rec.ingest(obs); continue
        if game.acting_player == side:
            act = policy(obs)
            sel = obs["select"]
            opts = sel.get("option") or []
            me = int(cur.get("yourIndex", side))
            d = {
                "turn": int(cur.get("turn", 0) or 0),
                "context": int(sel.get("context", -1)),
                "n_options": len(opts),
                "chosen": list(act),
                "chosen_text": [describe_option(opts[i], cur, me, sel)
                                for i in act if i < len(opts)],
                "options_text": [describe_option(o, cur, me, sel) for o in opts],
                "board": render_board(cur),
            }
            decisions.append(d)
            stream.append({"kind": "dec", **d})
            rec.observe_decision(obs, act)
        else:
            act = opp_policy(obs)
        obs = game.step(act)
        rec.ingest(obs)
        steps += 1

    cur = obs.get("current") or {}
    viewer = int(cur.get("yourIndex", 0))
    for lg in (obs.get("logs") or [])[max(0, min(n_seen - pos[viewer],
                                                 len(obs.get("logs") or []))):]:
        line = _log_line(lg, side)
        if line:
            e = {"turn": int(cur.get("turn", 0) or 0), "text": line}
            events.append(e)
            stream.append({"kind": "log", **e})

    winner = game.winner()
    turns = int(game.current["turn"]) if game.current else 0
    metrics = rec.finalize(winner=winner, turns=turns, steps=steps)
    game.finish()
    return {"arm": arm_spec, "opponent": opponent, "seed": seed, "side": side,
            "winner": winner, "metrics": metrics, "events": events,
            "decisions": decisions, "stream": stream}


def print_trace(tr: dict, max_options: int = 0) -> None:
    m = tr["metrics"]
    print(f"=== {tr['arm']} vs {tr['opponent']} / seed={tr['seed']} side={tr['side']} ===")
    print(f"結果: {m['end_class']}  サイド {m['prizes_taken']}-{m['prizes_lost']}  "
          f"{m['turns_global']}ターン  与ダメ{m['damage_dealt']}/被ダメ{m['damage_taken']}")
    print()
    last_turn = None
    for it in tr["stream"]:
        if it["turn"] != last_turn:
            print(f"---------------- turn {it['turn']} ----------------")
            last_turn = it["turn"]
        if it["kind"] == "log":
            print(f"  · {it['text']}")
        else:
            for t in it["chosen_text"]:
                print(f"  ▶ {t}")
            if max_options and it["n_options"] > 1:
                for t in it["options_text"][:max_options]:
                    print(f"      候補: {t}")


def print_diff(ta: dict, tb: dict, context_turns: int = 2) -> None:
    """2腕の決定列を突き合わせ、最初の分岐点とその後を並べて表示する。"""
    da, db = ta["decisions"], tb["decisions"]
    i = 0
    while i < min(len(da), len(db)) and da[i]["chosen_text"] == db[i]["chosen_text"]:
        i += 1
    print("=" * 78)
    print(f"分岐比較 vs {ta['opponent']} / seed={ta['seed']} side={ta['side']}")
    print(f"  A: {ta['arm']} → {ta['metrics']['end_class']} "
          f"(サイド {ta['metrics']['prizes_taken']}-{ta['metrics']['prizes_lost']})")
    print(f"  B: {tb['arm']} → {tb['metrics']['end_class']} "
          f"(サイド {tb['metrics']['prizes_taken']}-{tb['metrics']['prizes_lost']})")
    if i >= min(len(da), len(db)):
        print("  ※ 決定列は完全一致（差は相手/エンジン側の分岐に由来する）")
        return
    d = da[i]
    print(f"\n--- 最初の分岐: turn {d['turn']} / {i+1}手目 / 選択肢{d['n_options']}個 ---")
    print(d["board"])
    print(f"\n  A の選択: {da[i]['chosen_text']}")
    print(f"  B の選択: {db[i]['chosen_text']}")
    print(f"\n  その手番の全候補:")
    for t in d["options_text"]:
        mark = "A" if t in da[i]["chosen_text"] else (" ")
        mark = "AB" if t in da[i]["chosen_text"] and t in db[i]["chosen_text"] else \
            ("A " if t in da[i]["chosen_text"] else ("B " if t in db[i]["chosen_text"] else "  "))
        print(f"    [{mark}] {t}")
    end_turn = d["turn"] + context_turns
    print(f"\n--- 分岐後 turn {d['turn']}〜{end_turn} の推移 ---")
    for label, tr in (("A", ta), ("B", tb)):
        print(f"  [{label}] {tr['arm']}")
        for e in tr["events"]:
            if d["turn"] <= e["turn"] <= end_turn:
                print(f"      · t{e['turn']} {e['text']}")


def _arm_from_result(path: str, label: str | None) -> tuple[str, str]:
    d = json.loads(Path(path).read_text())
    arms = (d.get("meta") or {}).get("arms") or {}
    if not arms:
        raise SystemExit(f"{path} に meta.arms が無い")
    if label is None:
        if len(arms) != 1:
            raise SystemExit(f"{path} に腕が複数（{list(arms)}）。--label で指定せよ")
        label = next(iter(arms))
    return arms[label], (d.get("meta") or {}).get("deck_csv", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=None, help="nn:<pth> / rb:<dir> / pool:<name>")
    ap.add_argument("--arm-b", default=None)
    ap.add_argument("--result", default=None, help="A腕を結果jsonから引き継ぐ")
    ap.add_argument("--result-b", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--label-b", default=None)
    ap.add_argument("--deck-csv", default=None)
    ap.add_argument("--opponent", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--side", type=int, required=True)
    ap.add_argument("--diff", action="store_true", help="2腕の分岐点を比較表示")
    ap.add_argument("--show-options", type=int, default=0,
                    help="各決定で候補を何件まで併記するか（単体再生時）")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    deck_csv = args.deck_csv
    arm_a, arm_b = args.arm, args.arm_b
    if args.result:
        arm_a, dc = _arm_from_result(args.result, args.label)
        deck_csv = deck_csv or dc
    if args.result_b:
        arm_b, dc = _arm_from_result(args.result_b, args.label_b)
        deck_csv = deck_csv or dc
    if not arm_a or not deck_csv:
        ap.error("--arm と --deck-csv（または --result）が必要")

    ta = trace_game(arm_a, deck_csv, args.opponent, args.seed, args.side)
    if arm_b:
        tb = trace_game(arm_b, deck_csv, args.opponent, args.seed, args.side)
        if args.diff:
            print_diff(ta, tb)
        else:
            print_trace(ta, args.show_options)
            print()
            print_trace(tb, args.show_options)
        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps({"a": ta, "b": tb}, ensure_ascii=False), encoding="utf-8")
    else:
        print_trace(ta, args.show_options)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(ta, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
