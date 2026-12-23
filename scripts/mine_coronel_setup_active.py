#!/usr/bin/env python
"""教師Coronelの SETUP_ACTIVE_POKEMON（初手バトル場）顕示選好を抽出する。

アーム(b)の設計値を決めるための事前分析。「チコ+オガポン両持ち51場面でチコ前0件」
という既往の記述を再現し、さらに セレビィ/カジッチュ を含む全ペアの
条件付き選好（両方が選択肢にあったときにどちらを選んだか）を出す。
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

_HERE = Path("/home/nakamura/PTCG-AI-Battle")
sys.path.insert(0, str(_HERE / "src"))
from ptcg_rl.envs import sdk_adapter  # noqa: E402

sdk_adapter.load_sdk()
from cg.api import SelectContext, all_card_data  # noqa: E402

CARDNAME = {c.cardId: c.name for c in all_card_data()}
BASE = _HERE / "data/episodes/pokemon-tcg-ai-battle"
CORONEL_SUBS = {"54941043", "55095738"}

SETUP_ACTIVE = int(SelectContext.SETUP_ACTIVE_POKEMON)
SETUP_BENCH = int(SelectContext.SETUP_BENCH_POKEMON)


def main() -> None:
    episodes = {}
    with open(BASE / "meta/episode_agents_coronel.csv") as f:
        for row in csv.DictReader(f):
            if row["SubmissionId"] in CORONEL_SUBS:
                episodes[int(row["EpisodeId"])] = int(row["Index"])

    chosen = Counter()
    avail = Counter()
    pair = defaultdict(Counter)          # (A,B) -> Counter({A:n, B:m})
    n_scene = 0
    n_ep = 0
    bench_scene = 0
    bench_dup = Counter()                # 初期展開が終わった時点の同名枚数分布
    his_deck_names = Counter()

    for ep_id, pi in episodes.items():
        path = BASE / "raw" / f"{ep_id}.json"
        if not path.exists():
            continue
        try:
            d = json.loads(path.read_text())
        except Exception:
            continue
        n_ep += 1
        steps = d.get("steps", [])
        for t in range(len(steps) - 1):
            a = steps[t][pi] if pi < len(steps[t]) else None
            if not a:
                continue
            obs = a.get("observation", {})
            sel = obs.get("select")
            cur = obs.get("current")
            if not sel or not cur:
                continue
            ctx = sel.get("context")
            if ctx not in (SETUP_ACTIVE, SETUP_BENCH):
                continue
            act = steps[t + 1][pi].get("action") or []
            opts = sel.get("option") or []
            if not opts:
                continue
            hand = (cur.get("players") or [{}, {}])[cur.get("yourIndex", 0)].get("hand") or []

            def name_of(o):
                idx = o.get("index")
                if idx is None or idx >= len(hand) or not hand[idx]:
                    return None
                return CARDNAME.get(hand[idx].get("id"), str(hand[idx].get("id")))

            names = [name_of(o) for o in opts]
            for nm in names:
                if nm:
                    his_deck_names[nm] += 1

            if ctx == SETUP_ACTIVE:
                n_scene += 1
                picks = [names[i] for i in act if i < len(names) and names[i]]
                uniq = sorted({n for n in names if n})
                for nm in uniq:
                    avail[nm] += 1
                if not picks:
                    continue
                p = picks[0]
                chosen[p] += 1
                for other in uniq:
                    if other == p:
                        continue
                    key = tuple(sorted((p, other)))
                    pair[key][p] += 1
            else:
                bench_scene += 1
                picks = [names[i] for i in act if i < len(names) and names[i]]
                c = Counter(picks)
                for nm, k in c.items():
                    if k >= 2:
                        bench_dup[f"{nm}x{k}"] += 1

    print(f"episodes={n_ep} setup_active_scenes={n_scene} setup_bench_scenes={bench_scene}")
    print("\n--- 選ばれた初手バトル場（回数） ---")
    for nm, k in chosen.most_common():
        print(f"  {nm:22s} chosen={k:4d}  available={avail[nm]:4d}  "
              f"rate={k / max(1, avail[nm]) * 100:5.1f}%")
    print("\n--- 選択肢に出た札（＝彼のたね構成） ---")
    for nm, k in avail.most_common():
        print(f"  {nm:22s} {k}")
    print("\n--- 条件付きペア選好（両方が選択肢にあった場面での勝ち負け） ---")
    for key, c in sorted(pair.items(), key=lambda kv: -sum(kv[1].values())):
        tot = sum(c.values())
        a, b = key
        print(f"  {a:20s} vs {b:20s} n={tot:4d}  "
              f"{a}={c.get(a,0)} / {b}={c.get(b,0)}")
    print("\n--- 初期ベンチで同名を2枚以上同時に置いた場面 ---")
    for k, v in bench_dup.most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
