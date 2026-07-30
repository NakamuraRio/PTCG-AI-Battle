#!/usr/bin/env python
"""Kaggle本番リプレイ（自分の提出のエピソード）をローカル解析機構で分解する。

なぜ必要か:
  ローカル評価は自作の9体プール相手で、Kaggle本番は5,000超の実提出が相手。
  ローカル44〜50%の構成が本番639〜723点（LB中央値645付近）に留まる乖離の
  原因は、ローカル評価では観測できない。本番リプレイを直接解析するのが唯一の道。

仕組み:
  Kaggleのエピソードjsonは steps[t][agent_index]["observation"] に
  ローカルの PTCGGame と同一スキーマの観測（current/logs/select）を持つ。
  よって scripts/analyze_battle_logs.py の GameAnalyzer をそのまま流用でき、
  ローカル対戦と本番対戦を**同じ指標で**比較できる。

使い方:
  python scripts/analyze_kaggle_episodes.py \
      --episode-dir <dir> --meta <my_eps_meta.json> --out results/kaggle_episode_analysis.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))
if str(_HERE / "scripts") not in sys.path:
    sys.path.insert(0, str(_HERE / "scripts"))


def analyze_one(path: Path, my_index: int, opponent_tag: str, info) -> dict | None:
    """1エピソードを GameAnalyzer に流して game_end 相当のメトリクスを返す。"""
    from analyze_battle_logs import GameAnalyzer

    try:
        d = json.loads(path.read_text())
    except Exception as e:
        return {"episode": path.stem, "error": f"parse: {e}"}
    steps = d.get("steps") or []
    if not steps:
        return {"episode": path.stem, "error": "steps 空"}

    az = GameAnalyzer(path.stem, opponent_tag, my_index, info)
    n_dec = 0
    for st in steps:
        # 各stepは [agent0_state, agent1_state]。観測を持つ側だけ ingest する。
        for idx, ag in enumerate(st):
            obs = (ag or {}).get("observation") or {}
            if not obs.get("current"):
                continue
            az.ingest(obs)
            # 自分側の決定は action に入る（次stepで反映される選択インデックス列）
            if idx == my_index and obs.get("select") is not None:
                act = ag.get("action")
                if isinstance(act, list):
                    try:
                        az.observe_learner_decision(obs, [int(x) for x in act])
                        n_dec += 1
                    except Exception:
                        pass
    rewards = d.get("rewards") or [None, None]
    my_r = rewards[my_index] if my_index < len(rewards) else None
    winner = my_index if (my_r or 0) > 0 else (1 - my_index if (my_r or 0) < 0 else -1)
    turns = az.turn_now
    try:
        m = az.finalize(winner, turns, len(steps))
    except Exception as e:
        return {"episode": path.stem, "error": f"finalize: {e}"}
    m["episode"] = path.stem
    m["n_learner_decisions"] = n_dec
    m["kaggle_reward"] = my_r
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode-dir", required=True)
    ap.add_argument("--meta", required=True, help="my_eps_meta.json（episode/my_index/tag/相手情報）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from analyze_battle_logs import CardInfo

    meta = {str(r["episode"]): r for r in json.loads(Path(args.meta).read_text())}
    files = sorted(Path(args.episode_dir).glob("*.json"))
    if args.limit:
        files = files[:args.limit]
    print(f"[kaggle] 解析対象 {len(files)} エピソード", flush=True)

    info = CardInfo()
    out = []
    for i, p in enumerate(files, 1):
        mrow = meta.get(p.stem)
        if not mrow:
            continue
        r = analyze_one(p, int(mrow["my_index"]), str(mrow.get("opp_team") or "?"), info)
        if r is None:
            continue
        r.update({k: mrow.get(k) for k in
                  ("tag", "sub", "opp_sub", "opp_team", "opp_score", "my_score", "reward")})
        out.append(r)
        if i % 20 == 0:
            print(f"  [{i}/{len(files)}] ok={sum(1 for x in out if 'error' not in x)}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False))
    ok = [x for x in out if "error" not in x]
    print(f"[kaggle] 完了 {len(ok)}/{len(out)} 解析成功 -> {args.out}", flush=True)
    if len(ok) < len(out):
        errs = {}
        for x in out:
            if "error" in x:
                errs[x["error"][:60]] = errs.get(x["error"][:60], 0) + 1
        print("  エラー内訳:", errs, flush=True)


if __name__ == "__main__":
    main()
