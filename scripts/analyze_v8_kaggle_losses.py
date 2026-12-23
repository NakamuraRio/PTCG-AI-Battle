#!/usr/bin/env python
"""Kaggle本番エピソードの敗因分解（v8_hydv31-port-q分析で作成・提出汎用）。

使い方:
  .venv/bin/python scripts/analyze_v8_kaggle_losses.py \
      --table results/v8_kaggle_eps_table_20260806.json \
      --episode-dir data/episodes/pokemon-tcg-ai-battle/raw \
      --out results/v8_kaggle_loss_analysis_20260806.json

前提知識（2026-08-06実測）:
  - 観測はstale反復するため (current+logs+select) キーでデデュープ必須
    （remainingOverageTimeが毎step減るのでobs全体比較は効かない）
  - current["firstPlayer"] は -1 固定で無効。先手は turn=1 の行動者から推定
  - LOG_RESULT(type23) はエピソードJSONに現れない → 終局理由は最終盤面+
    最終ログ（アクティブのfromArea4→discard移動）から推定
  - tableは ListEpisodes API {"submissionId": SID} の応答から作る
    （id/my_index/self_play/opp_score/t を持つ行のリスト。
     results/v8_kaggle_eps_table_20260806.json が実例）
"""
import json, sys
from collections import Counter
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
from ptcg_rl.envs import sdk_adapter

C = sdk_adapter.card_table()
A = sdk_adapter.attack_table()

def nm(cid):
    c = C.get(int(cid)) if cid else None
    return getattr(c, "name", f"#{cid}") if c else f"#{cid}"

def anm(aid):
    a = A.get(int(aid)) if aid else None
    return getattr(a, "name", f"atk#{aid}") if a else f"atk#{aid}"

def hp(cid):
    c = C.get(int(cid)) if cid else None
    return getattr(c, "hp", 0) or 0

def stage(cid):
    c = C.get(int(cid)) if cid else None
    return getattr(c, "stage", None) if c else None

def is_basic_pokemon(cid):
    c = C.get(int(cid)) if cid else None
    if not c or not (getattr(c, "hp", 0) or 0):
        return False
    ef = getattr(c, "evolvesFrom", None)
    return not ef

def analyze(path: Path, my_index: int):
    d = json.loads(path.read_text())
    steps = d.get("steps") or []
    rewards = d.get("rewards") or [None, None]
    my_reward = rewards[my_index]

    last_key = [None, None]
    snaps = []
    my_events = []       # (turn, log) デデュープ済み自ストリーム
    final_logs = [None, None]
    first_actor_turn1 = None
    opp_seen = Counter()
    bench_declines = 0   # ベンチ0で基本ポケをPLAY可能なのにENDを選んだ回数
    my_decisions = 0

    for st in steps:
        for idx, ag in enumerate(st):
            obs = (ag or {}).get("observation") or {}
            cur = obs.get("current")
            if not cur:
                continue
            key = json.dumps({"c": cur, "l": obs.get("logs"), "s": obs.get("select")}, sort_keys=True)
            if key == last_key[idx]:
                continue
            last_key[idx] = key
            turn = cur.get("turn") or 0
            logs = obs.get("logs") or []
            final_logs[idx] = (turn, logs)
            sel = obs.get("select") or {}
            if turn == 1 and first_actor_turn1 is None and sel:
                first_actor_turn1 = idx
            players = cur.get("players") or []
            if len(players) == 2 and turn >= 1:
                mine, opp = players[my_index], players[1 - my_index]
                my_board = list(mine.get("active") or []) + list(mine.get("bench") or [])
                op_board = list(opp.get("active") or []) + list(opp.get("bench") or [])
                snaps.append({
                    "turn": turn,
                    "my_taken": 6 - len(mine.get("prize") or []),
                    "opp_taken": 6 - len(opp.get("prize") or []),
                    "my_deck": mine.get("deckCount"), "opp_deck": opp.get("deckCount"),
                    "my_board": len(my_board), "my_bench": len(mine.get("bench") or []),
                    "opp_board": len(op_board),
                })
                for m in op_board:
                    if m and m.get("id"):
                        opp_seen[m["id"]] = max(opp_seen[m["id"]], 1)
                for dc in (opp.get("discard") or []):
                    cid = dc.get("id") if isinstance(dc, dict) else None
                    if cid and hp(cid) > 0:
                        opp_seen[cid] = max(opp_seen[cid], 1)
            if idx == my_index:
                for lg in logs:
                    my_events.append((turn, lg))
                # ベンチ機会監査
                if sel and ag.get("status") == "ACTIVE":
                    my_decisions += 1
                    mine = (cur.get("players") or [{}, {}])[my_index]
                    bench_n = len(mine.get("bench") or [])
                    hand = mine.get("hand") or []
                    opts = sel.get("option") or []
                    act = ag.get("action")
                    has_end = any(o.get("type") == 14 for o in opts)
                    playable_basics = [
                        o for o in opts if o.get("type") == 7
                        and o.get("index") is not None and o["index"] < len(hand)
                        and is_basic_pokemon(hand[o["index"]].get("id"))
                    ]
                    if bench_n == 0 and has_end and playable_basics and isinstance(act, list) and act:
                        chosen = opts[act[0]] if act[0] < len(opts) else None
                        if chosen and chosen.get("type") == 14:
                            bench_declines += 1

    my_atk = [(t, anm(lg.get("attackId"))) for t, lg in my_events
              if int(lg.get("type", -1)) == 15 and lg.get("playerIndex") == my_index]
    opp_atk = [(t, anm(lg.get("attackId"))) for t, lg in my_events
               if int(lg.get("type", -1)) == 15 and lg.get("playerIndex") != my_index]

    fin = snaps[-1] if snaps else {}
    max_turn = max((s["turn"] for s in snaps), default=0)
    my_first = (first_actor_turn1 == my_index) if first_actor_turn1 is not None else None

    first_my_turn = 1 if my_first else 2
    bench_after_t1 = None
    for s in snaps:
        if s["turn"] > first_my_turn:
            break
        bench_after_t1 = s["my_bench"]
    solo_start = max((s["my_board"] for s in snaps if s["turn"] <= 2), default=None)

    all_final = []
    for fl in final_logs:
        if fl:
            all_final.extend(fl[1])
    my_active_died_last = any(
        int(lg.get("type", -1)) == 6 and lg.get("playerIndex") == my_index
        and lg.get("fromArea") == 4 and lg.get("toArea") in (3, 6)
        for lg in all_final)
    opp_active_died_last = any(
        int(lg.get("type", -1)) == 6 and lg.get("playerIndex") != my_index
        and lg.get("fromArea") == 4 and lg.get("toArea") in (3, 6)
        for lg in all_final)
    lost = (my_reward or 0) < 0
    if lost:
        if fin.get("my_deck") == 0:
            reason = "デッキ切れ"
        elif my_active_died_last and fin.get("my_board", 9) <= 1:
            reason = "たね切れ(全滅)"
        elif fin.get("opp_taken", 0) >= 4 or my_active_died_last:
            reason = "サイド取り切られ"
        else:
            reason = "不明"
    else:
        if fin.get("opp_deck") == 0:
            reason = "相手デッキ切れ"
        elif opp_active_died_last and fin.get("opp_board", 9) <= 1:
            reason = "相手たね切れ"
        else:
            reason = "サイド取り切り"

    arch = sorted(opp_seen, key=lambda c: -hp(c))
    return {
        "episode": path.stem, "my_reward": my_reward, "turns": max_turn,
        "my_first": my_first, "reason": reason,
        "my_taken": fin.get("my_taken"), "opp_taken": fin.get("opp_taken"),
        "my_deck_end": fin.get("my_deck"), "opp_deck_end": fin.get("opp_deck"),
        "bench_after_t1": bench_after_t1, "solo_start": solo_start,
        "bench_declines": bench_declines, "my_decisions": my_decisions,
        "n_my_atk": len(my_atk), "n_opp_atk": len(opp_atk),
        "my_first_atk_turn": my_atk[0][0] if my_atk else None,
        "opp_first_atk_turn": opp_atk[0][0] if opp_atk else None,
        "my_atk_usage": dict(Counter(a for _, a in my_atk)),
        "max_lead": max((s["my_taken"] - s["opp_taken"] for s in snaps), default=0),
        "max_board": max((s["my_board"] for s in snaps), default=0),
        "opp_mons": [nm(c) for c in arch[:3]],
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True, help="エピソード表JSON（id/my_index/self_play/opp_score/t）")
    ap.add_argument("--episode-dir", required=True, help="episode raw JSONディレクトリ")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    table = {str(r["id"]): r for r in json.load(open(args.table))}
    out = []
    for p in sorted(Path(args.episode_dir).glob("*.json")):
        row = table.get(p.stem)
        if row is None or row.get("self_play"):
            continue
        m = analyze(p, int(row["my_index"]))
        m["opp_score"] = row.get("opp_score")
        m["t"] = row.get("t")
        out.append(m)
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"analyzed {len(out)} -> {args.out}")

if __name__ == "__main__":
    main()
