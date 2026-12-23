#!/usr/bin/env python
"""ルールベースの9体プール全対面リプレイ（HTML）を生成する。

`replay_rulebase.py` はサンプルルールベース4体（opponents/<name>/main.py）専用で、
実メタ遭遇シェアの 50.3% を占める BC相手5体に対応していなかった。本スクリプトは
`configs/opponent_pool.yaml` の BC相手（SoftDistillPolicy チェックポイント）も
cabt エージェントとして包み、9体すべてのリプレイを出す。

**チェリーピックはしない。** `replay_rulebase.py` は既定が `--want win` で
「勝ち試合が出るまで回して1本保存」だったが、本スクリプトは1試合を回して
出た結果をそのまま保存し、勝敗を index に記録する。弱い対面（kangaskhan 19%）で
負け方を見られることこそがレビューの目的のため。

先攻/後攻の両方を出す理由: 要素G（先攻を選ぶ）で先後の挙動が変わったため。
IS_FIRSTの選択権は常にプレイヤーslot 0 に配られる（実測4,000/4,000）ので、
  slot0 = 自分 → 自分が選択権を持つ → 要素Gで**先攻**を取る
  slot1 = 自分 → 相手が選択権を持つ → 相手が先攻を取るので自分は**後攻**
の2本で新旧どちらの状況も見られる。

使い方:
  .venv/bin/python scripts/replay_rulebase_pool.py --rulebase-dir decks/Dragapult/rulebase_v4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

RULE_OPPONENTS = ("mega_lucario", "ionos", "dragapult", "mega_abomasnow")


def _make_bc_agent(deck: list[int], checkpoint: str, history_events: int = 96):
    """BC相手（SoftDistillPolicy）を cabt エージェント(obs->list[int])に包む。"""
    from ptcg_rl.soft_distill_v3.model import SoftDistillPolicy, load_checkpoint

    net, _ = load_checkpoint(checkpoint, "cpu")
    pol = SoftDistillPolicy(net, device="cpu", history_events=history_events)

    def agent(obs: dict) -> list:
        if obs.get("select") is None:   # 初期: デッキ提出
            return list(deck)
        return pol(obs)

    return agent


def _load_opponent_agent(name: str, pool_path: str):
    """相手名から cabt エージェントを返す（ルールベース名でもBC名でも可）。"""
    from ptcg_rl.eval.opponent_pool import load_bc_specs

    specs = load_bc_specs(pool_path, {name})
    if name in specs:
        deck, ckpt = specs[name]
        return _make_bc_agent(deck, ckpt), "BC"

    from ptcg_rl.eval.opponent_pool import load_any_opponent, load_rulebase_specs
    if name in load_rulebase_specs(pool_path, {name}):
        _, agent = load_any_opponent(name, pool_path=pool_path)
        return agent, "rulebase"

    sys.path.insert(0, str(_HERE / "scripts"))
    from replay_turn_search import load_opponent_agent
    return load_opponent_agent(name), "rule"


def main() -> None:
    ap = argparse.ArgumentParser(description="9体プール全対面のリプレイHTML生成")
    ap.add_argument("--deck", default="Dragapult")
    ap.add_argument("--rulebase-dir", default="decks/Dragapult/rulebase_v4")
    ap.add_argument("--prefix", default="rbv4")
    ap.add_argument("--pool", default="configs/opponent_pool.yaml")
    ap.add_argument("--opponents", default=None,
                    help="カンマ区切り。省略時は pool yaml の9体すべて")
    ap.add_argument("--sides", default="0,1",
                    help="自分のスロット。0=自分が選択権を持つ(=先攻) / 1=後攻")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--plan-log-dir", default=None,
                    help="プラン品質ログの出力先（要件書§3/§5-3）。指定すると "
                         "PTCG_PLAN_LOG/PTCG_PLAN_GAME を立て、game id を "
                         "リプレイHTMLのファイル名に一致させる（=索引がそのまま対応表）")
    args = ap.parse_args()

    from ptcg_rl.data.expert_gen import load_rulebase
    from ptcg_rl.eval.cabt_replay import run_cabt, save_cabt_html
    from ptcg_rl.eval.opponent_pool import load_bc_specs

    if args.opponents:
        names = [s.strip() for s in args.opponents.split(",") if s.strip()]
    else:
        names = list(RULE_OPPONENTS) + sorted(load_bc_specs(args.pool))
    sides = [int(s) for s in args.sides.split(",") if s.strip()]

    out_dir = Path(args.out_dir) if args.out_dir else _HERE / "decks" / args.deck / "replays"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== {args.deck} / {args.rulebase_dir} — 全対面リプレイ ===")
    print(f"  相手 {len(names)}体 × スロット{sides} = {len(names) * len(sides)}本")
    print("  ※チェリーピックなし。出た結果をそのまま保存する\n")

    if args.plan_log_dir:
        import os
        pl = Path(args.plan_log_dir)
        pl.mkdir(parents=True, exist_ok=True)
        os.environ["PTCG_PLAN_LOG"] = str(pl / f"dec_{args.prefix}_replays.jsonl")

    index: list[dict] = []
    for name in names:
        opp_agent, kind = _load_opponent_agent(name, args.pool)
        for side in sides:
            tag0 = "first" if side == 0 else "second"
            if args.plan_log_dir:
                # game id = リプレイHTMLのstem。索引(index json)がそのまま
                # 「プランログのgame → 見るべきHTML」の対応表になる
                os.environ["PTCG_PLAN_GAME"] = f"{args.prefix}_{name}_{tag0}"
            # 毎試合ルールベースを読み直す（モジュール状態を試合間で持ち越さない）
            _, rb_agent = load_rulebase(args.deck, instance=f"s{side}",
                                        rulebase_dir=args.rulebase_dir)
            t0 = time.time()
            agents = [rb_agent, opp_agent] if side == 0 else [opp_agent, rb_agent]
            env = run_cabt(agents[0], agents[1])

            last = env.steps[-1]
            rw = last[side].get("reward")
            won = bool(rw is not None and rw > 0)
            tag = tag0
            out = out_dir / f"{args.prefix}_{name}_{tag}.html"
            res = save_cabt_html(env, out, agent_names=(
                [f"{args.prefix}(自分)", name] if side == 0
                else [name, f"{args.prefix}(自分)"]))

            rec = {"game": f"{args.prefix}_{name}_{tag}",
                   "opponent": name, "opponent_kind": kind, "my_slot": side,
                   "expected_turn_order": "先攻" if side == 0 else "後攻",
                   "reward": rw, "result": "WIN" if won else "LOSE",
                   "steps": len(env.steps),
                   "file": str(Path(res.get("output", out)).relative_to(_HERE)),
                   "elapsed_sec": round(time.time() - t0, 1)}
            index.append(rec)
            print(f"  {name:24s} slot{side}({rec['expected_turn_order']}) "
                  f"-> {rec['result']:4s} {len(env.steps):3d}steps "
                  f"{rec['elapsed_sec']:5.1f}s  {Path(rec['file']).name}", flush=True)

    idx_path = out_dir / f"{args.prefix}_index.json"
    idx_path.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    w = sum(1 for r in index if r["result"] == "WIN")
    print(f"\n  勝敗（この{len(index)}本の内訳・母数が小さいので実力の推定には使わない）: "
          f"{w}W {len(index) - w}L")
    print(f"  索引: {idx_path.relative_to(_HERE)}")


if __name__ == "__main__":
    main()
