#!/usr/bin/env python
"""M3 / GS: 同梱エージェントとローカル実行の不一致を「同一入力」で切り分ける。

`verify_packaged_agent.py` は実対戦の中で突き合わせるので、**一度ずれると軌道自体が
分岐**し、その後の不一致が原因なのか結果なのか分からない。
本スクリプトは **保存済みリプレイから観測列を取り出し、同じ列を同じ順で**
(a) 同梱パッケージ（リポジトリを sys.path から外した子プロセス）と
(b) リポジトリ側の `SoftDistillPolicy`
に食わせて比較する。軌道が分岐しないので、**純粋にコード経路の差だけ**が出る。

履歴（`HistoryTracker`）は決定列の順序に依存するので、**必ず先頭から順に**流す。

使い方:
  .venv/bin/python scripts/m3_pkg_divergence.py \
      --package decks/HydrappleMeta/dist/g1b_meta-bc-v1-oracle.tar.gz \
      --episodes 6
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

CHILD = r'''
import json, os, sys
AGENT, REPO = sys.argv[1], sys.argv[2]
# リポジトリの**ソース**だけを排除する（.venv の site-packages は残す。
# ここを "PTCG-AI-Battle を含む全パス" にすると torch ごと消えて別の失敗になる）。
_ban = {os.path.realpath(REPO), os.path.realpath(os.path.join(REPO, "src")),
        os.path.realpath(os.path.join(REPO, "scripts")), ""}
sys.path = [p for p in sys.path if os.path.realpath(p) not in _ban]
sys.path.insert(0, AGENT)
os.chdir(AGENT)
env = {"__name__": "__main__"}
raw = open(os.path.join(AGENT, "main.py"), "rb").read()
exec(compile(raw, os.path.join(AGENT, "main.py"), "exec"), env)
agent = env["agent"]
inner = env.get("_ptcg_submission_wrapped")
out = []
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    obs = json.loads(line)
    err = None
    try:
        got = list(inner(obs)) if inner is not None else list(agent(obs))
    except Exception as e:          # ← 安全ラッパを通さず**素の例外を捕まえる**
        err = f"{type(e).__name__}: {e}"
        got = list(agent(obs))
    out.append({"action": [int(x) for x in got], "error": err})
print(json.dumps(out))
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--out", default="results/hydrapple_meta/m3_gs_divergence.json")
    args = ap.parse_args()

    import torch
    from ptcg_rl.data.episode_convert import episode_meta, iter_decisions
    from ptcg_rl.soft_distill_v3.model import SoftDistillPolicy, load_checkpoint

    ref_deck = Counter(int(x) for x in
                       (REPO / "decks" / "HydrappleMeta" / "deck.csv").read_text().split())
    epi_dir = REPO / "decks" / "HydrappleMeta" / "data" / "episodes"
    files = sorted(epi_dir.glob("*.json"))[:400]

    with tempfile.TemporaryDirectory() as td:
        agent_dir = Path(td) / "agent"
        agent_dir.mkdir()
        with tarfile.open(args.package) as tf:
            tf.extractall(agent_dir)

        net, _ = load_checkpoint(str(agent_dir / "models" / "soft_policy.pt"), "cpu")

        rows = []
        used = 0
        for path in files:
            if used >= args.episodes:
                break
            ep = json.loads(path.read_text())
            meta = episode_meta(ep)
            seat = None
            for i in (0, 1):
                d = meta.decks[i]
                if d and sum((Counter(int(c) for c in d) & ref_deck).values()) >= 50:
                    seat = i
                    break
            if seat is None:
                continue
            obs_list = [dec.observation for dec in iter_decisions(ep, seat)]
            if not obs_list:
                continue
            used += 1

            # (b) リポジトリ側
            pol = SoftDistillPolicy(net, device="cpu", history_events=96)
            pol.reset()
            local = [[int(x) for x in pol(o)] for o in obs_list]

            # (a) 同梱側（毎エピソード新しい子プロセス＝履歴も新品）
            payload = "\n".join(json.dumps(o) for o in obs_list)
            # ★ 本番条件を再現する: Kaggle 実行環境に PTCG_SDK_DIR は無い。
            #   同梱 main.py は `os.environ.setdefault("PTCG_SDK_DIR", _AGENT_DIR)` なので、
            #   **こちらが設定したまま渡すと同梱 cg/ を使わない**。しかも値が相対パス
            #   （engine_seeded/sdk）だと main.py の chdir 後に解決できず SDKNotAvailable
            #   → 安全ラッパの縮退手になる。検証環境の設定が結果を作ってしまうので必ず外す。
            child_env = {k: v for k, v in os.environ.items() if k != "PTCG_SDK_DIR"}
            proc = subprocess.run(
                [sys.executable, "-c", CHILD, str(agent_dir), str(REPO)],
                input=payload, capture_output=True, text=True, timeout=1800,
                env=child_env)
            if proc.returncode != 0:
                print("子プロセス失敗:", proc.stderr[-800:])
                return
            pkg = json.loads(proc.stdout.strip().splitlines()[-1])

            for i, (a, b) in enumerate(zip(pkg, local)):
                rows.append({"episode": meta.episode_id, "index": i,
                             "packaged": a["action"], "local": b,
                             "error": a["error"],
                             "same": a["action"] == b})
            print(f"  {path.name}: {len(obs_list)} 決定 / "
                  f"不一致 {sum(1 for r in rows[-len(obs_list):] if not r['same'])} / "
                  f"例外 {sum(1 for r in rows[-len(obs_list):] if r['error'])}",
                  flush=True)

    n = len(rows)
    bad = [r for r in rows if not r["same"]]
    errs = [r for r in rows if r["error"]]
    print(f"\n== 同一入力での比較: {n} 決定")
    print(f"   不一致 {len(bad)} ({len(bad)/max(n,1):.1%})")
    print(f"   同梱側で素の例外 {len(errs)} ({len(errs)/max(n,1):.1%})")
    if errs:
        print("   例外の内訳:", Counter(r["error"].split(":")[0] for r in errs).most_common(5))
        print("   例:", errs[0]["error"][:300])
    for r in bad[:8]:
        print(f"     ep{r['episode']} #{r['index']} 同梱={r['packaged']} ローカル={r['local']}"
              f" err={r['error']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"package": args.package, "decisions": n, "mismatch": len(bad),
         "raw_exceptions": len(errs), "rows": rows[:2000]},
        ensure_ascii=False, indent=1))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
