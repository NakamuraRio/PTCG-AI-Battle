#!/usr/bin/env python
"""G-I2の本体: **同じ人間の決定に対してルールベースが何%当てているか**を測る。

# なぜこれが要るのか
委譲モデルの人間一致率だけ見ても意味がない。ルールベースが既に同じ決定を
同じように選んでいるなら、**委譲しても挙動が変わらない＝勝率も動かない**。
今夜のルールベース強化で「診断は正しいが対策が効かない」を2回踏んだ（要素J/K）ので、
勝率評価（8,100戦×2 = 約8分）を投じる前にここで足切りする。

エンコード済みサンプルからはルールベースを動かせない（生のobs_dictが要る）ため、
**生のエピソードJSONを歩き直して**、対象コンテキストの決定ごとに
  human  = そのとき人間が実際に選んだインデックス列
  rule   = 同じobsをルールベースに食わせた結果
を突き合わせる。

使い方:
  python scripts/rb_agreement.py --team "ZETADIVISION" --contexts 14 --limit 3000
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

RAW = _HERE / "data" / "episodes" / "pokemon-tcg-ai-battle" / "raw"
CTX_NAME = {14: "DAMAGE_COUNTER_ANY", 8: "DISCARD", 13: "DAMAGE_COUNTER",
            16: "REMOVE_DAMAGE_COUNTER"}


def main() -> None:
    ap = argparse.ArgumentParser(description="ルールベースの人間一致率")
    ap.add_argument("--team", required=True)
    ap.add_argument("--contexts", default="14")
    ap.add_argument("--rulebase-dir", default="rulebase_v4")
    ap.add_argument("--deck", default="Dragapult")
    ap.add_argument("--limit", type=int, default=3000, help="決定数の上限")
    ap.add_argument("--max-episodes", type=int, default=400)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from ptcg_rl.eval.hybrid_agent import load_rulebase

    ctxs = {int(x) for x in args.contexts.replace(";", ",").split(",") if x.strip()}
    _, rb = load_rulebase(args.deck, args.rulebase_dir, instance="agree")

    agg = collections.defaultdict(lambda: {"n": 0, "exact": 0, "overlap": 0.0,
                                           "rb_err": 0})
    n_done = 0
    n_ep = 0
    team_l = args.team.lower()

    for p in sorted(RAW.glob("*.json")):
        if n_done >= args.limit or n_ep >= args.max_episodes:
            break
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        tn = (d.get("info") or {}).get("TeamNames") or []
        idx = [i for i, t in enumerate(tn) if team_l in str(t).lower()]
        if not idx:
            continue
        n_ep += 1
        for st in d.get("steps") or []:
            for i in idx:
                a = st[i] if i < len(st) else None
                if not isinstance(a, dict):
                    continue
                obs = a.get("observation") or {}
                sel = obs.get("select")
                if not sel:
                    continue
                ctx = int(sel.get("context", -1))
                if ctx not in ctxs:
                    continue
                opts = sel.get("option") or []
                if len(opts) < 2:
                    continue
                human = sorted(int(x) for x in (a.get("action") or []))
                if not human:
                    continue
                rec = agg[ctx]
                rec["n"] += 1
                try:
                    pred = sorted(int(x) for x in rb(obs))
                except Exception:
                    rec["rb_err"] += 1
                    continue
                rec["exact"] += int(pred == human)
                # 部分一致（ダメカン配分は「どこに何個」なので集合の重なりも見る）
                inter = len(set(pred) & set(human))
                rec["overlap"] += inter / max(len(set(human)), 1)
                n_done += 1
                if n_done >= args.limit:
                    break
            if n_done >= args.limit:
                break

    print(f"=== ルールベース({args.rulebase_dir}) の人間一致率 — 教師: {args.team} ===")
    print(f"  走査エピソード {n_ep} / 決定 {n_done}")
    print(f"{'コンテキスト':26s} {'n':>6s} {'完全一致':>9s} {'部分一致':>9s} {'RB例外':>7s}")
    out = {}
    for ctx, a in sorted(agg.items(), key=lambda kv: -kv[1]["n"]):
        nm = CTX_NAME.get(ctx, str(ctx))
        ex = a["exact"] / max(a["n"], 1)
        ov = a["overlap"] / max(a["n"], 1)
        print(f"  {nm:24s} {a['n']:6d} {ex:9.3f} {ov:9.3f} {a['rb_err']:7d}")
        out[nm] = {"n": a["n"], "rb_exact": ex, "rb_overlap": ov,
                   "rb_err": a["rb_err"]}
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
        print(f"\n保存: {args.out}")


if __name__ == "__main__":
    main()
