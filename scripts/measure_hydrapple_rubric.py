"""Hydrappleルールベースの方針再現ルーブリック測定（プレイブック§8 R1-R10）.

使い方:
  .venv/bin/python scripts/measure_hydrapple_rubric.py [--games-per-opp 15] \
      [--opponents mega_lucario,ionos,...] [--rulebase-dir rulebase] [--out results/hydrapple_rubric.json]

環境変数 PTCG_ABL_ENABLE / PTCG_ABL_DISABLE はそのままルールベースへ伝わる。
"""
import argparse
import importlib.util
import json
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, "src")
from ptcg_rl.envs import sdk_adapter

api, _ = sdk_adapter.load_sdk()
from cg.api import OptionType, SelectContext  # noqa: E402
from ptcg_rl.envs.ptcg_env import PTCGGame  # noqa: E402
from ptcg_rl.eval.opponent_pool import load_any_opponent  # noqa: E402

HYD, MEG, OGER, FEZ = 150, 710, 96, 140
SYRUP = 195
POOL_DEFAULT = ("mega_lucario", "ionos", "dragapult", "mega_abomasnow",
                "bc_archaludon", "bc_dudunsparce", "bc_marnies_grimmsnarl",
                "bc_mega_kangaskhan", "bc_rockets_mewtwo")


def load_rb(rb_dir: str, deck: str = "Hydrapple"):
    old = os.getcwd()
    os.chdir(f"decks/{deck}/{rb_dir}")
    import glob
    path = sorted(glob.glob("rule_agent_*.py"))[0]
    spec = importlib.util.spec_from_file_location("_rb_hyd_rubric", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    os.chdir(old)
    return mod


def g_entries(p) -> int:
    return sum(1 for e in (p.get("energies") or []) if int(e) == 1)


def run(args):
    mod = load_rb(args.rulebase_dir, args.deck)
    my_deck = [int(x) for x in open(f"decks/{args.deck}/deck.csv").read().split()]
    opponents = args.opponents.split(",") if args.opponents else list(POOL_DEFAULT)

    M = defaultdict(int)      # 分子/分母カウンタ
    dist = defaultdict(list)  # 分布系
    wins = games = 0

    for opp_name in opponents:
        for g in range(args.games_per_opp):
            opp_deck, opp_policy = load_any_opponent(
                opp_name, pool_path="configs/opponent_pool.yaml")
            if hasattr(opp_policy, "reset"):
                opp_policy.reset()
            side = g % 2
            game = PTCGGame(my_deck if side == 0 else opp_deck,
                            opp_deck if side == 0 else my_deck)
            obs = game.reset()
            steps = 0
            meg_turn = hyd_turn = None
            my_mons_prev_opp_turn = None
            pre_ko_flag = False
            # ターン単位の状態
            cur_turn = -1
            turn_state = None  # dict per my turn

            def flush_turn(ts):
                if ts is None:
                    return
                if ts["teal_opp"]:
                    M["teal_opp_turns"] += 1
                    M["teal_used_turns"] += 1 if ts["teal_used"] else 0
                if ts["ripen_opp"]:
                    M["ripen_opp_turns"] += 1
                    M["ripen_used_turns"] += 1 if ts["ripen_used"] else 0
                if ts["atk_opp"] and ts["my_turn_no"] >= 3:
                    M["atk_opp_turns"] += 1
                    M["atk_used_turns"] += 1 if ts["attacked"] else 0
                if ts["attacked"] and ts["hand_grass_at_attack"] is not None:
                    dist["hand_grass_end"].append(ts["hand_grass_at_attack"])
                if ts["evolves"] >= 2:
                    M["chain_evo_turns"] += 1
                dist["attach_per_turn"].append(ts["attaches"])
                M["my_turns"] += 1

            last_actor = None
            while not game.is_terminal() and steps < 20000:
                if obs.get("select") is None:
                    obs = game.step([]); steps += 1; continue
                cur = obs["current"]
                acting = game.acting_player
                if acting != side:
                    # 自ターン終了時にpre_koを消費し終える（自ターン中はターン全体で有効）
                    if last_actor == "me":
                        pre_ko_flag = False
                        my_mons_prev_opp_turn = None
                    last_actor = "opp"
                    # 相手ターン: 自分の場の頭数を記録（きぜつ検出用）
                    me_now = cur["players"][side]
                    n_mons = len([p for p in (me_now.get("active") or []) if p]) \
                        + len(me_now.get("bench") or [])
                    if my_mons_prev_opp_turn is None:
                        my_mons_prev_opp_turn = n_mons
                    if n_mons < my_mons_prev_opp_turn:
                        pre_ko_flag = True
                    my_mons_prev_opp_turn = n_mons
                    obs = game.step(opp_policy(obs)); steps += 1
                    continue
                last_actor = "me"

                sel = obs["select"]
                ctx = sel.get("context")
                opts = sel.get("option") or []
                me = cur["players"][cur["yourIndex"]]
                mons = [p for p in (me.get("active") or []) if p] + list(me.get("bench") or [])
                ids = [p["id"] for p in mons]
                turn = cur["turn"]
                my_turn_no = (turn + 1) // 2
                if meg_turn is None and MEG in ids:
                    meg_turn = my_turn_no
                if hyd_turn is None and HYD in ids:
                    hyd_turn = my_turn_no

                if turn != cur_turn:
                    flush_turn(turn_state)
                    cur_turn = turn
                    hand_ids_approx = me.get("handCount")
                    turn_state = {
                        "my_turn_no": my_turn_no,
                        "teal_opp": False, "teal_used": False,
                        "ripen_opp": False, "ripen_used": False,
                        "atk_opp": False, "attacked": False,
                        "hand_grass_at_attack": None,
                        "evolves": 0, "attaches": 0,
                    }
                    my_mons_prev_opp_turn = None

                out = mod.agent(obs)

                def ability_card_id(o):
                    # AreaType: ACTIVE=4 / BENCH=5
                    area, idx = o.get("area"), o.get("index")
                    key = {4: "active", 5: "bench"}.get(area)
                    arr = me.get(key) or [] if key else []
                    if idx is not None and idx < len(arr) and arr[idx]:
                        return arr[idx].get("id")
                    return None

                if ctx == int(SelectContext.MAIN):
                    # 機会の観測
                    for i, o in enumerate(opts):
                        ot = o.get("type")
                        if ot == int(OptionType.ABILITY):
                            cid = ability_card_id(o)
                            if cid == OGER:
                                turn_state["teal_opp"] = True
                            elif cid == HYD:
                                turn_state["ripen_opp"] = True
                        elif ot == int(OptionType.ATTACK):
                            turn_state["atk_opp"] = True
                    for i in out:
                        if i >= len(opts):
                            continue
                        o = opts[i]
                        ot = o.get("type")
                        if ot == int(OptionType.ABILITY):
                            cid = ability_card_id(o)
                            if cid == OGER:
                                turn_state["teal_used"] = True
                                turn_state["attaches"] += 1
                            elif cid == HYD:
                                turn_state["ripen_used"] = True
                                turn_state["attaches"] += 1
                        elif ot == int(OptionType.ATTACH):
                            turn_state["attaches"] += 1
                        elif ot == int(OptionType.EVOLVE):
                            turn_state["evolves"] += 1
                        elif ot == int(OptionType.PLAY):
                            # キチキギスexの早出し検出
                            try:
                                card = (me.get("hand") or [])[o.get("index")]
                                if card and card.get("id") == FEZ:
                                    M["fez_plays"] += 1
                                    if not pre_ko_flag:
                                        M["fez_early_plays"] += 1
                            except Exception:
                                pass
                        elif ot == int(OptionType.ATTACK):
                            pass
                        if o.get("attackId"):
                            turn_state["attacked"] = True
                            hand = me.get("hand") or []
                            turn_state["hand_grass_at_attack"] = sum(
                                1 for c in hand if c and c.get("id") == 1)
                            if o.get("attackId") == SYRUP:
                                gp = sum(g_entries(p) for p in mons)
                                dmg = 30 + 30 * gp
                                dist["syrup_dmg"].append(dmg)
                                if MEG in ids:
                                    dist["syrup_dmg_meg"].append(dmg)
                obs = game.step(out)
                steps += 1

            flush_turn(turn_state)
            games += 1
            wins += 1 if game.winner() == side else 0
            dist["meg_turn"].append(meg_turn if meg_turn else 99)
            dist["hyd_turn"].append(hyd_turn if hyd_turn else 99)
            chain_any = M.pop("_chain_game_flag", 0)

    def med(xs):
        return statistics.median(xs) if xs else None

    def rate(num, den):
        return (M[num] / M[den]) if M[den] else None

    rubric = {
        "R1_teal_dance_rate": rate("teal_used_turns", "teal_opp_turns"),
        "R2_ripening_rate": rate("ripen_used_turns", "ripen_opp_turns"),
        "R3_meganium_turn_med": med(dist["meg_turn"]),
        "R3_meganium_fail_rate": sum(1 for x in dist["meg_turn"] if x == 99) / max(1, len(dist["meg_turn"])),
        "R4_hydrapple_turn_med": med(dist["hyd_turn"]),
        "R4_hydrapple_fail_rate": sum(1 for x in dist["hyd_turn"] if x == 99) / max(1, len(dist["hyd_turn"])),
        "R5_syrup_dmg_with_meg_avg": (statistics.mean(dist["syrup_dmg_meg"]) if dist["syrup_dmg_meg"] else None),
        "R5_syrup_count": len(dist["syrup_dmg"]),
        "R6_attack_rate_turn3plus": rate("atk_used_turns", "atk_opp_turns"),
        "R7_hand_grass_at_turn_end_avg": (statistics.mean(dist["hand_grass_end"]) if dist["hand_grass_end"] else None),
        "R8_chain_evo_turns": M["chain_evo_turns"],
        "R8_per_game": M["chain_evo_turns"] / max(1, games),
        "R9_fez_early_rate": (M["fez_early_plays"] / M["fez_plays"]) if M["fez_plays"] else None,
        "R10_attach_per_turn_avg": (statistics.mean(dist["attach_per_turn"]) if dist["attach_per_turn"] else None),
        "games": games,
        "winrate": wins / max(1, games),
        "ablation": os.environ.get("PTCG_ABL_ENABLE", ""),
    }
    print(json.dumps(rubric, ensure_ascii=False, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rubric, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games-per-opp", type=int, default=15)
    ap.add_argument("--opponents", default=None)
    ap.add_argument("--rulebase-dir", default="rulebase")
    ap.add_argument("--deck", default="Hydrapple",
                    help="decks/<deck>/ 配下の deck.csv と rulebase-dir を使う (V31移植版は HydrappleV31 --rulebase-dir rulebase_port)")
    ap.add_argument("--out", default=None)
    run(ap.parse_args())
