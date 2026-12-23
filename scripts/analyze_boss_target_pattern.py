#!/usr/bin/env python
"""ボス誤ターゲット検出（ユーザー実観戦指摘 2026-08-07）.

パターン: 「相手バトル場（例: メガルカリオex）を今KOできるのに、ボスの指令で
ベンチを呼んで倒し、脅威のアタッカーを無傷で残す」。

各自ターンで測るもの:
  - boss_played: ボスの指令を切ったか
  - active_koable_at_boss: ボスを切った時点の相手バトル場が手持ちワザでKO可能だったか
    （みつあめ/まんよう/ソーラービーム/つきとばすの算術・弱点2倍・完封壁考慮）
  - converted: そのターンにサイドを取ったか
  → 誤ターゲット疑い = boss_played AND active_koable_at_boss（取り切り勝利ターンは除外）

対応エージェント: --agent rulebase（rulebase_port） / --agent kaihara --model <pth>

使い方:
  .venv/bin/python scripts/analyze_boss_target_pattern.py --agent rulebase \
      --games-per-opp 300 --workers 12 --out results/boss_pattern_rb.json
  .venv/bin/python scripts/analyze_boss_target_pattern.py --agent kaihara \
      --model <clone>/out/ppo_hydcor_mb_s501/model39.pth \
      --deck-csv decks/HydrappleCoronel/deck.csv \
      --games-per-opp 300 --workers 12 --out results/boss_pattern_s501.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

CLONE = "/home/nakamura/kaihara-ptcg-ai-battle"
POOL_DEFAULT = ("mega_lucario", "ionos", "dragapult", "mega_abomasnow",
                "bc_archaludon", "bc_dudunsparce", "bc_marnies_grimmsnarl",
                "bc_mega_kangaskhan", "bc_rockets_mewtwo")

BOSS = 1182
SYRUP, MYRIAD, SOLAR_BEAM, PUSH_DOWN = 195, 120, 1028, 1027
EX_IMMUNE = {345, 158, 207, 330}
GRASS = 1


def g_entries(p) -> int:
    n = 0
    for e in (p.get("energies") or []):
        try:
            if int(e) == GRASS:
                n += 1
        except (TypeError, ValueError):
            pass
    return n


def run_shard(agent_kind: str, model_path: str | None, deck_csv: str | None,
              opponent: str, start: int, count: int, max_events: int = 25) -> dict:
    import torch
    torch.set_num_threads(1)

    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    from cg.api import OptionType, SelectContext, all_card_data
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    cardinfo = {}
    for c in all_card_data():
        cardinfo[c.cardId] = (
            3 if getattr(c, "megaEx", False) else 2 if getattr(c, "ex", False) else 1,
            getattr(c, "weakness", 0) or 0,
            c.name,
        )

    if agent_kind == "rulebase":
        sys.path.insert(0, str(_HERE / "scripts"))
        from analyze_v31_decisions import _load_rulebase
        my_deck, my_policy = _load_rulebase("HydrappleV31", "rulebase_port")
    else:
        if CLONE not in sys.path:
            sys.path.insert(0, CLONE)
        os.environ.setdefault("THREAT_GUARD", "0")
        from lib.mcts_agent import load_model, policy_agent  # type: ignore
        my_deck = [int(x) for x in Path(deck_csv).read_text().split() if x.strip()][:60]
        cfg_p = Path(model_path).with_suffix(".json")
        cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        enum_s = cfg.get("enumeration_schema", 1)
        feat_s = cfg.get("feature_schema", 1)
        model = load_model(model_path, device="cpu")
        model.eval()

        def my_policy(obs_dict):
            if obs_dict.get("select") is None:
                return list(my_deck)
            with torch.inference_mode():
                return policy_agent(obs_dict, my_deck, model,
                                    enumeration_schema=enum_s, feature_schema=feat_s)

    MAIN = int(SelectContext.MAIN)
    OT_PLAY, OT_ATTACK = int(OptionType.PLAY), int(OptionType.ATTACK)

    M = defaultdict(int)
    events = []

    def weak2(cid, dmg):
        return dmg * 2 if cardinfo.get(cid, (1, 0, ""))[1] == GRASS else dmg

    def prize_value(cid):
        return cardinfo.get(cid, (1, 0, ""))[0]

    for g in range(start, start + count):
        opp_deck, opp_policy = load_any_opponent(
            opponent, pool_path="configs/opponent_pool.yaml")
        if hasattr(opp_policy, "reset"):
            opp_policy.reset()
        side = g % 2
        game = PTCGGame(my_deck if side == 0 else opp_deck,
                        opp_deck if side == 0 else my_deck)
        obs = game.reset()
        steps = 0
        cur_turn = -1
        t_boss = False
        t_active_koable_at_boss = False
        t_active_id = None
        t_prize_start = 6
        game_pattern_turns = 0

        def close_turn(prize_now: int, game_over_won: bool):
            nonlocal t_boss, t_active_koable_at_boss, t_active_id, game_pattern_turns
            if t_boss:
                M["boss_turns"] += 1
                converted = prize_now < t_prize_start
                if converted:
                    M["boss_converted"] += 1
                if t_active_koable_at_boss and not game_over_won:
                    # 取り切り勝利ターンは正当（例外a）として除外
                    M["suspect_turns"] += 1
                    if converted:
                        M["suspect_converted"] += 1
                    game_pattern_turns += 1
                    if len(events) < max_events:
                        events.append({"opp": opponent, "game": g,
                                       "active_id": t_active_id,
                                       "active_name": cardinfo.get(t_active_id, (0, 0, "?"))[2],
                                       "converted": converted})
            t_boss = False
            t_active_koable_at_boss = False
            t_active_id = None

        while not game.is_terminal() and steps < 20000:
            if obs.get("select") is None:
                obs = game.step([])
                steps += 1
                continue
            cur = obs["current"]
            if game.acting_player != side:
                obs = game.step(opp_policy(obs))
                steps += 1
                continue

            sel = obs["select"]
            me = cur["players"][cur["yourIndex"]]
            op = cur["players"][1 - cur["yourIndex"]]
            my_prize_left = len(me.get("prize") or [])
            turn = cur["turn"]
            if turn != cur_turn:
                close_turn(my_prize_left, False)
                cur_turn = turn
                t_prize_start = my_prize_left
                M["my_turns"] += 1

            out = my_policy(obs)

            if sel.get("context") == MAIN:
                opts = sel.get("option") or []
                hand = me.get("hand") or []
                boss_chosen = any(
                    i < len(opts) and opts[i].get("type") == OT_PLAY
                    and opts[i].get("index") is not None
                    and opts[i]["index"] < len(hand) and hand[opts[i]["index"]]
                    and hand[opts[i]["index"]].get("id") == BOSS
                    for i in out)
                if boss_chosen and not t_boss:
                    t_boss = True
                    # ボスを切る「直前」の相手バトル場がKO可能だったか
                    opp_active = next((p for p in (op.get("active") or []) if p), None)
                    if opp_active is not None:
                        cid = opp_active.get("id", 0)
                        hp = opp_active.get("hp", 999)
                        t_active_id = cid
                        atk_ids = {o.get("attackId") for o in opts
                                   if o.get("type") == OT_ATTACK and o.get("attackId")}
                        my_mons = [p for p in (me.get("active") or []) if p] + \
                                  [p for p in (me.get("bench") or []) if p]
                        grass_all = sum(g_entries(p) for p in my_mons)
                        koable = False
                        if cid not in EX_IMMUNE:
                            if SYRUP in atk_ids and weak2(cid, 30 + 30 * grass_all) >= hp:
                                koable = True
                            if MYRIAD in atk_ids:
                                mine = next((p for p in (me.get("active") or []) if p), None)
                                d = 30 + 30 * (len((mine or {}).get("energies") or [])
                                               + len(opp_active.get("energies") or []))
                                if weak2(cid, d) >= hp:
                                    koable = True
                        if SOLAR_BEAM in atk_ids and weak2(cid, 140) >= hp:
                            koable = True
                        if PUSH_DOWN in atk_ids and weak2(cid, 50) >= hp:
                            koable = True
                        t_active_koable_at_boss = koable

            obs = game.step(out)
            steps += 1

        won = game.winner() == side
        last_me_prize = 0
        try:
            last_me_prize = len(obs["current"]["players"][side].get("prize") or [])
        except Exception:
            pass
        close_turn(last_me_prize, won)

        M["games"] += 1
        M["wins"] += 1 if won else 0
        if game_pattern_turns > 0:
            M["games_with_pattern"] += 1
            if not won:
                M["losses_with_pattern"] += 1

    return {"opponent": opponent, "M": dict(M), "events": events}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=("rulebase", "kaihara"), required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--deck-csv", default=None)
    ap.add_argument("--games-per-opp", type=int, default=300)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--shard-size", type=int, default=75)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    shards = []
    for opp in POOL_DEFAULT:
        st = 0
        while st < args.games_per_opp:
            n = min(args.shard_size, args.games_per_opp - st)
            shards.append((opp, st, n))
            st += n

    total = defaultdict(int)
    per_opp = defaultdict(lambda: defaultdict(int))
    events = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_shard, args.agent, args.model, args.deck_csv,
                          opp, st, n) for opp, st, n in shards]
        for fut in as_completed(futs):
            r = fut.result()
            for k, v in r["M"].items():
                total[k] += v
                per_opp[r["opponent"]][k] += v
            events.extend(r["events"])
            done += 1
            print(f"  [{done}/{len(shards)}] {r['opponent']} 完了", flush=True)

    rep = {
        "agent": args.agent, "games": total["games"],
        "winrate": total["wins"] / max(1, total["games"]),
        "boss_turns": total["boss_turns"],
        "suspect_turns": total["suspect_turns"],
        "suspect_rate_of_boss": total["suspect_turns"] / max(1, total["boss_turns"]),
        "suspect_converted": total["suspect_converted"],
        "games_with_pattern": total["games_with_pattern"],
        "losses_with_pattern": total["losses_with_pattern"],
        "pattern_game_loss_rate": total["losses_with_pattern"] / max(1, total["games_with_pattern"]),
        "per_opponent": {o: dict(m) for o, m in per_opp.items()},
        "sample_events": events[:60],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(json.dumps({k: rep[k] for k in ("agent", "games", "winrate", "boss_turns",
                                          "suspect_turns", "suspect_rate_of_boss",
                                          "games_with_pattern", "losses_with_pattern",
                                          "pattern_game_loss_rate")},
                     ensure_ascii=False, indent=1))
    Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
