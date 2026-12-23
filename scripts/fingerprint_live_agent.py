"""ライブ提出の正体を「行動再現率」で同定する（どのパッケージが稼働中か）。

なぜ必要か: Kaggle側は提出ファイル名を返さないため、SubmissionIdだけでは
「その提出がどのビルドか」が分からない。デッキ指紋（deck.csv）で候補を絞り、
残った候補は **記録済み観測を各候補のmain.pyに与えて記録済み行動と一致するか**
で決める。ルールベースは決定論なので、正解の候補は一致率≈100%になる。

使い方:
  .venv/bin/python scripts/fingerprint_live_agent.py \
      --table results/self_kaggle_eps_table_55295888.json \
      --episode-dir data/episodes/pokemon-tcg-ai-battle/raw \
      --candidate v8=/path/to/pkg_v8 --candidate plan4=/path/to/pkg_plan4 \
      --max-episodes 8 --out results/live_agent_fingerprint.json

前提（実測で確定した対応関係・2026-08-07）:
  - **行動は観測の1ステップ後ろに記録される**。kaggle_environments は
    `state[i].action = actions[i]` を「次の状態」を作る過程で書き込むため、
    steps[N][idx].observation に対する応答は **steps[N+1][idx].action**。
    同一ステップで対にすると一致率が18%（≒偶然）まで落ちる（実測で検出）
  - 自手番は steps[N][idx].status == "ACTIVE" かつ select ありで特定する
    （INACTIVE側の観測はstale反復のコピーなので対象外＝デデュープ不要）
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path


def load_agent(pkg_dir: Path, name: str):
    """パッケージの main.py を独立モジュールとして読み込み、agent 関数を返す。

    main.py は deck.csv を相対パスで探すので、import 中だけ cwd をパッケージへ移す。
    """
    spec = importlib.util.spec_from_file_location(f"_live_cand_{name}", pkg_dir / "main.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    cwd = os.getcwd()
    sys.path.insert(0, str(pkg_dir))
    try:
        os.chdir(pkg_dir)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(cwd)
        sys.path.remove(str(pkg_dir))
    return mod.agent, pkg_dir


def iter_my_decisions(path: Path, my_index: int):
    """自手番の (観測dict, 記録された行動) を時系列で返す。

    観測は steps[N][my_index]、その応答は steps[N+1][my_index]["action"]。
    """
    d = json.loads(path.read_text())
    steps = d.get("steps") or []
    for n, st in enumerate(steps[:-1]):
        ag = st[my_index] if my_index < len(st) else None
        if not ag or ag.get("status") != "ACTIVE":
            continue
        obs = ag.get("observation") or {}
        if not obs.get("current") or not obs.get("select"):
            continue
        nxt = steps[n + 1]
        act = (nxt[my_index] if my_index < len(nxt) else {}).get("action")
        if not isinstance(act, list):
            continue
        yield obs, act


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--episode-dir", required=True)
    ap.add_argument("--candidate", action="append", required=True,
                    help="name=path/to/extracted/package （複数可）")
    ap.add_argument("--max-episodes", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cands = {}
    for spec in args.candidate:
        name, _, p = spec.partition("=")
        cands[name] = load_agent(Path(p).resolve(), name)

    table = [r for r in json.load(open(args.table)) if not r.get("self_play")]
    table = table[:args.max_episodes]
    ep_dir = Path(args.episode_dir)

    tally = {n: {"match": 0, "total": 0, "error": 0, "mismatch_examples": []} for n in cands}
    per_ep = []
    for row in table:
        p = ep_dir / f"{row['id']}.json"
        if not p.exists():
            continue
        decisions = list(iter_my_decisions(p, int(row["my_index"])))
        ep_row = {"episode": row["id"], "decisions": len(decisions)}
        for name, (fn, pkg) in cands.items():
            m = t = e = 0
            cwd = os.getcwd()
            os.chdir(pkg)          # deck.csv 解決のため実行中も cwd をパッケージへ
            try:
                for obs, act in decisions:
                    t += 1
                    try:
                        got = fn(json.loads(json.dumps(obs)))   # 破壊的変更の防止に深コピー
                    except Exception as ex:
                        e += 1
                        got = f"<{type(ex).__name__}>"
                    if got == act:
                        m += 1
                    elif len(tally[name]["mismatch_examples"]) < 5:
                        tally[name]["mismatch_examples"].append(
                            {"episode": row["id"], "turn": (obs.get("current") or {}).get("turn"),
                             "recorded": act, "candidate": got})
            finally:
                os.chdir(cwd)
            tally[name]["match"] += m
            tally[name]["total"] += t
            tally[name]["error"] += e
            ep_row[name] = f"{m}/{t}"
        per_ep.append(ep_row)
        print(f"ep {row['id']}: " + "  ".join(f"{n}={ep_row[n]}" for n in cands))

    out = {"per_episode": per_ep, "summary": {}}
    for name, v in tally.items():
        rate = v["match"] / v["total"] if v["total"] else 0.0
        out["summary"][name] = {"match": v["match"], "total": v["total"],
                                "rate": round(rate, 4), "error": v["error"],
                                "mismatch_examples": v["mismatch_examples"]}
        print(f"{name}: 一致 {v['match']}/{v['total']} = {rate:.2%} （例外 {v['error']}）")
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
