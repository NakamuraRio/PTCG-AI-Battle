#!/usr/bin/env python
"""提出物2つを**本番と同じ条件で**直接対戦させ、リプレイと決定ごとの診断を出す。

両方の tar.gz を別プロセスへ隔離して起動する（リポジトリのソースを sys.path から
排除し、エージェントのディレクトリだけを append、`exec(compile(...), {})` で読む）。
`verify_packaged_agent.PackagedAgent` と同じ土台なので、ローカルの ptcg_rl を
掴んで「同梱物を測っていない」事故（2026-08-09）を再現しない。

出すもの:
  1. **公式 cabt ビジュアライザ埋め込みHTML**（decks/HydrappleV31/replays と同じ形式。
     ブラウザで開くだけで Kaggle と同じ盤面再生ができる）
  2. リプレイ JSON（env.toJSON()）
  2. 決定ごとの診断: 各手番で「その席のエージェントが選んだ手」と
     「同じ盤面でルールベースなら選ぶ手」を突き合わせる
     → どちらの席がルールベースから逸れているかが1手単位で分かる

使い方:
  .venv/bin/python scripts/head2head_packages.py \\
      --pkg-a submissions/.../v2_kamitsuorochi-orig.tar.gz --label-a v2 \\
      --pkg-b submissions/.../v6_pathA-residual-inline.tar.gz --label-b v6 \\
      --deck decks/HydrapplePathA/deck.csv --rulebase-dir HydrapplePathA/rulebase \\
      --games 1 --seed 20260809 --out decks/HydrapplePathA/replays/h2h.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg-a", required=True)
    ap.add_argument("--pkg-b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--deck", required=True, help="両者が使う deck.csv")
    ap.add_argument("--rulebase-dir", default="HydrapplePathA/rulebase",
                    help="診断の基準にするルールベース（decks/ 配下の相対パス）")
    ap.add_argument("--out", required=True, help="出力HTMLのパス")
    args = ap.parse_args()

    sys.path.insert(0, str(_REPO / "scripts"))
    from verify_packaged_agent import PackagedAgent

    import os
    os.environ.setdefault("PTCG_SDK_DIR", str(_REPO / "data" / "raw" / "kaggle_cg"))
    from ptcg_rl.eval.cabt_replay import (renderer_available, run_cabt,
                                          save_cabt_html)
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances

    if not renderer_available():
        print("[warn] assets/cabt_visualizer.html が無いのでHTMLは公式描画になりません")

    work = Path(tempfile.mkdtemp(prefix="h2h_"))
    clients = []
    labels = (args.label_a, args.label_b)
    for i, (pkg, label) in enumerate(((args.pkg_a, args.label_a),
                                      (args.pkg_b, args.label_b))):
        d = work / f"agent{i}"
        d.mkdir(parents=True)
        with tarfile.open(pkg) as tf:
            tf.extractall(d)
        print(f"[h2h] {label}: {pkg} を隔離起動")
        clients.append(PackagedAgent(d, chdir_agent=True))

    # 診断用の基準ルールベース（席ごとに独立インスタンス。全域変数で状態を持つため）
    referees = load_teacher_instances(args.rulebase_dir, n=2)
    diag = [{"decisions": 0, "off_rule": 0, "cases": []} for _ in range(2)]

    def make_agent(seat: int):
        """kaggle_environments へ渡す1引数エージェント。診断もここで取る。"""
        def _agent(obs):
            plain = json.loads(json.dumps(obs, default=lambda o: None))
            chosen = clients[seat].act(plain)
            if plain.get("select") is not None:
                want = list(referees[seat].agent(plain))
                d = diag[seat]
                d["decisions"] += 1
                if sorted(chosen) != sorted(want):
                    d["off_rule"] += 1
                    if len(d["cases"]) < 20:
                        sel = plain["select"]
                        d["cases"].append({
                            "turn": int((plain.get("current") or {}).get("turn", -1)),
                            "context": int(sel.get("context", -1)),
                            "n_options": len(sel.get("option") or []),
                            "min": int(sel.get("minCount", 0)),
                            "max": int(sel.get("maxCount", 0)),
                            "chosen": chosen, "rulebase": want,
                        })
            return chosen
        return _agent

    try:
        env = run_cabt(make_agent(0), make_agent(1))
    finally:
        for c in clients:
            c.close()

    rewards = [s.get("reward") for s in env.steps[-1]] if env.steps else []
    print(f"[h2h] 完了 steps={len(env.steps)} rewards={rewards}")
    for i, label in enumerate(labels):
        d = diag[i]
        rate = 100.0 * d["off_rule"] / max(d["decisions"], 1)
        print(f"    席{i} {label:<4} 決定{d['decisions']:>4} / "
              f"ルールベースと違う手 {d['off_rule']:>4} ({rate:5.1f}%)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    info = save_cabt_html(env, out, agent_names=list(labels))
    meta = out.with_suffix(".meta.json")
    meta.write_text(json.dumps({
        "packages": [args.pkg_a, args.pkg_b], "labels": list(labels),
        "rewards": rewards, "steps": len(env.steps), "diag": diag,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {out}  ({out.stat().st_size / 1024:.0f} KB)")
    print(f"-> {meta}")
    print(f"   ブラウザで開く: file://{out.resolve()}")
    if isinstance(info, dict) and info.get("json"):
        print(f"   リプレイJSON: {info['json']}")


if __name__ == "__main__":
    main()
