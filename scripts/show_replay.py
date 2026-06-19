#!/usr/bin/env python
"""保存したリプレイJSON(visualize_data出力)をCLIで要約表示。

例: python scripts/show_replay.py decks/ver01/replays/step_00010000.json
コンペ公式の可視化ビューアにこのJSONを読み込ませると盤面再生も可能。
"""
from __future__ import annotations
import argparse
import json
from collections import Counter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--max-turns", type=int, default=200)
    args = ap.parse_args()

    steps = json.loads(open(args.path, encoding="utf-8").read())
    print(f"=== replay: {args.path} ({len(steps)} 決定) ===")
    last_turn = -1
    sel_types: Counter = Counter()
    result = None
    for st in steps:
        cur = st.get("current") or {}
        turn = cur.get("turn", 0)
        if turn != last_turn and turn <= args.max_turns:
            who = cur.get("yourIndex")
            print(f"-- turn {turn} (player {who}) --")
            last_turn = turn
        sel = st.get("select")
        if sel:
            sel_types[sel.get("type")] += 1
        # 主要ログ（KO/サイド/勝敗）
        for lg in st.get("logs", []):
            t = lg.get("type")
            if t in ("Result", "RESULT"):
                result = lg
    # カード使用集計（logsベース・プレイヤー別）
    try:
        from ptcg_rl.envs import sdk_adapter
        names = {c.cardId: c.name for c in sdk_adapter.card_table().values()}
    except Exception:
        names = {}
    USE = {"Play": "プレイ", "Attach": "付与", "Evolve": "進化", "Attack": "ワザ"}
    usage = {0: Counter(), 1: Counter()}
    for st in steps:
        for lg in st.get("logs", []):
            if lg.get("type") in USE and lg.get("cardId"):
                pi = lg.get("playerIndex", 0)
                usage[pi][(lg["type"], lg["cardId"])] += 1
    print("\n選択タイプ分布:", dict(sel_types))
    for pi in (0, 1):
        if not usage[pi]:
            continue
        print(f"\n--- player {pi} のカード使用（名称×回数）---")
        agg = Counter()
        kinds: dict[int, Counter] = {}
        for (typ, cid), n in usage[pi].items():
            agg[cid] += n
            kinds.setdefault(cid, Counter())[USE[typ]] += n
        for cid, n in agg.most_common():
            br = " ".join(f"{k}{c}" for k, c in kinds[cid].items())
            print(f"  {n:3d}  {names.get(cid, f'#{cid}'):<24s} ({br})")
    if result:
        print("結果:", json.dumps(result, ensure_ascii=False))
    # 最終盤面のサイド枚数
    if steps:
        cur = steps[-1].get("current") or {}
        ps = cur.get("players") or []
        for i, p in enumerate(ps):
            prize = p.get("prize") or []
            print(f"player {i}: サイド残 {len(prize)} / 取得 {6 - len(prize)}")


if __name__ == "__main__":
    main()
