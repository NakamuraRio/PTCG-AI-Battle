#!/usr/bin/env python
"""A4: 上位者(Jose Coronel=カミツオロチ使い・LB上位)のボスの指令使用場面を抽出する。

data/episodes/pokemon-tcg-ai-battle/raw/ のKaggle実対戦エピソードから、
Coronel側の「ボスが手札にあり合法的に使えた」MAIN場面を全て取り出し、
  - 使った/温存した の判断と盤面特徴（ターン・サイド・相手盤面）
  - 使った場合: 呼んだ対象と、そのターンにサイドを取れたか（変換率）
を集計する。V31ルールベースのボス条件設計（Phase B 要素M/O）の教師データ。

使い方:
  .venv/bin/python scripts/extract_boss_scenes_coronel.py \
      --out results/coronel_boss_scenes.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

from ptcg_rl.envs import sdk_adapter  # noqa: E402

sdk_adapter.load_sdk()
from cg.api import OptionType, SelectContext, all_card_data  # noqa: E402

BASE = _HERE / "data/episodes/pokemon-tcg-ai-battle"
BOSS = 1182
MAIN = int(SelectContext.MAIN)
OT_PLAY = int(OptionType.PLAY)
OT_CARD = int(OptionType.CARD)

CARDINFO = {}
for c in all_card_data():
    CARDINFO[c.cardId] = {
        "name": c.name,
        "prize": 3 if getattr(c, "megaEx", False) else 2 if getattr(c, "ex", False) else 1,
    }


def g_entries(p) -> int:
    n = 0
    for e in (p.get("energies") or []):
        try:
            if int(e) == 1:
                n += 1
        except (TypeError, ValueError):
            pass
    return n


def scene_features(cur: dict, pi: int) -> dict:
    me = cur["players"][pi]
    op = cur["players"][1 - pi]
    my_mons = [p for p in (me.get("active") or []) if p] + \
              [p for p in (me.get("bench") or []) if p]
    opp_active = next((p for p in (op.get("active") or []) if p), None)
    opp_bench = [p for p in (op.get("bench") or []) if p]
    return {
        "turn": cur.get("turn"),
        "my_turn_no": (cur.get("turn", 0) + 1) // 2,
        "my_prize_left": len(me.get("prize") or []),
        "opp_prize_left": len(op.get("prize") or []),
        "my_board_grass": sum(g_entries(p) for p in my_mons),
        "opp_active": None if opp_active is None else
            {"id": opp_active.get("id"), "hp": opp_active.get("hp"),
             "energies": len(opp_active.get("energies") or [])},
        "opp_bench": [{"id": p.get("id"), "hp": p.get("hp"),
                       "energies": len(p.get("energies") or [])} for p in opp_bench],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents-csv", default=str(BASE / "meta/episode_agents_coronel.csv"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-scenes", type=int, default=4000)
    args = ap.parse_args()

    CORONEL_SUBS = {"54941043", "55095738"}  # collect_coronel_episodes.py の SUBS
    episodes = {}
    with open(args.agents_csv) as f:
        for row in csv.DictReader(f):
            # CSVは両プレイヤーの行を含むためCoronelの提出ID行のみ採用
            # （フィルタ無しだと相手側の手番が混入する: 2026-08-05検出のバグ）
            if row["SubmissionId"] in CORONEL_SUBS:
                episodes[int(row["EpisodeId"])] = int(row["Index"])

    M = defaultdict(int)
    scenes = []
    by_prize = defaultdict(lambda: defaultdict(int))   # my_prize_left -> played/held
    by_turn = defaultdict(lambda: defaultdict(int))
    conv_by_target_kind = defaultdict(lambda: defaultdict(int))
    missing = 0

    for ep_id, pi in episodes.items():
        path = BASE / "raw" / f"{ep_id}.json"
        if not path.exists():
            missing += 1
            continue
        try:
            d = json.loads(path.read_text())
        except Exception:
            continue
        steps = d.get("steps", [])
        M["episodes"] += 1

        # ボスプレイ直後のターゲット選択待ちフラグ
        pending_boss = None   # {"scene":..., "t":...}
        # ターン単位の変換測定: (turn, prize_at_play) を控え、ターンが変わったら判定
        open_plays = []       # [{"turn":..., "prize_at_play":..., "scene":..., "target":...}]
        last_turn = -1

        for t in range(len(steps) - 1):
            for a_pi, a in enumerate(steps[t]):
                if a_pi != pi:
                    continue
                obs = a.get("observation", {})
                sel = obs.get("select")
                cur = obs.get("current")
                if not sel or not cur:
                    continue
                turn = cur.get("turn", -1)
                me = cur["players"][pi]
                my_prize_now = len(me.get("prize") or [])

                # ターンが進んだら、前ターンのボスプレイの変換判定を締める
                if turn != last_turn:
                    for op_rec in open_plays:
                        if op_rec["turn"] < turn:
                            converted = my_prize_now < op_rec["prize_at_play"]
                            M["boss_plays_closed"] += 1
                            M["boss_converted"] += 1 if converted else 0
                            kind = op_rec.get("target_kind", "?")
                            conv_by_target_kind[kind]["plays"] += 1
                            conv_by_target_kind[kind]["converted"] += 1 if converted else 0
                            if len(scenes) < args.max_scenes:
                                scenes.append({"episode": ep_id, "played": True,
                                               "converted": converted, **op_rec})
                    open_plays = [r for r in open_plays if r["turn"] >= turn]
                    last_turn = turn

                action = steps[t + 1][pi].get("action") or []
                opts = sel.get("option") or []

                # ボスのターゲット選択（直前にボスをプレイした場合）
                if pending_boss is not None:
                    chosen_target = None
                    for i in action:
                        if i < len(opts) and opts[i].get("type") == OT_CARD \
                                and opts[i].get("playerIndex") is not None \
                                and opts[i].get("playerIndex") != pi:
                            idx = opts[i].get("index")
                            opp = cur["players"][1 - pi]
                            bench = [p for p in (opp.get("bench") or [])]
                            if idx is not None and idx < len(bench) and bench[idx]:
                                tgt = bench[idx]
                                chosen_target = {"id": tgt.get("id"),
                                                 "hp": tgt.get("hp"),
                                                 "energies": len(tgt.get("energies") or [])}
                    if chosen_target is not None:
                        info = CARDINFO.get(chosen_target["id"], {})
                        kind = ("system_lowhp" if (chosen_target["hp"] or 999) <= 120
                                else "fat")
                        pending_boss["target"] = {**chosen_target,
                                                  "name": info.get("name")}
                        pending_boss["target_kind"] = kind
                        open_plays.append(pending_boss)
                        pending_boss = None
                    # 1回だけ見る（次のselectがターゲットでなければ流す）
                    elif sel.get("context") == MAIN:
                        open_plays.append(pending_boss)
                        pending_boss = None

                if sel.get("context") != MAIN:
                    continue

                hand = me.get("hand") or []
                boss_opt = [i for i, o in enumerate(opts)
                            if o.get("type") == OT_PLAY and o.get("index") is not None
                            and o["index"] < len(hand) and hand[o["index"]]
                            and hand[o["index"]].get("id") == BOSS]
                if not boss_opt:
                    continue

                M["boss_playable_scenes"] += 1
                feats = scene_features(cur, pi)
                played_now = any(i in boss_opt for i in action)
                by_prize[feats["my_prize_left"]]["played" if played_now else "held"] += 1
                by_turn[min(feats["my_turn_no"], 10)]["played" if played_now else "held"] += 1
                if played_now:
                    M["boss_played"] += 1
                    pending_boss = {"turn": feats["turn"],
                                    "prize_at_play": feats["my_prize_left"],
                                    "scene": feats}
                else:
                    M["boss_held"] += 1
                    if len(scenes) < args.max_scenes and M["boss_held"] % 25 == 1:
                        scenes.append({"episode": ep_id, "played": False, "scene": feats})

    out = {
        "meta": {"episodes": M["episodes"], "missing_raw": missing},
        "aggregate": {
            "boss_playable_scenes": M["boss_playable_scenes"],
            "boss_played": M["boss_played"],
            "boss_held": M["boss_held"],
            "play_rate": M["boss_played"] / max(1, M["boss_playable_scenes"]),
            "boss_plays_closed": M["boss_plays_closed"],
            "boss_converted": M["boss_converted"],
            "conversion_rate": M["boss_converted"] / max(1, M["boss_plays_closed"]),
        },
        "by_my_prize_left": {k: dict(v) for k, v in sorted(by_prize.items())},
        "by_my_turn_no": {k: dict(v) for k, v in sorted(by_turn.items())},
        "conversion_by_target_kind": {k: dict(v) for k, v in conv_by_target_kind.items()},
        "sample_scenes": scenes[:300],
    }
    print(json.dumps({k: out[k] for k in ("meta", "aggregate", "by_my_prize_left",
                                          "by_my_turn_no", "conversion_by_target_kind")},
                     ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
