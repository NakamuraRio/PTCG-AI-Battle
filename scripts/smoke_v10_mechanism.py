#!/usr/bin/env python
"""v10（詰みパッケージ）の機構スモーク: **対面ごとの特殊カードを踏むまで**回す。

要件書 docs/プランナー分離検証要件.md §10-2 の「スモークは対面ごとの特殊カードを
踏むまで回すこと（防御ルールタプルの kangaskhan 限定クラッシュ前例）」に対応する。

通常の勝率スモーク（eval_rulebase_pool.py --games 3）は、機構が発火する
局面を踏まないまま終わり得る。ここでは相手ごとに「踏むべきカード/ワザ」を
宣言し、エージェントの battle_stats カウンタが立つまで試合を追加する。

  .venv/bin/python scripts/smoke_v10_mechanism.py \
      --deck HydrappleV31 --rulebase-dir plan_probes/v10_candidate \
      --max-games 40 --out results/v10_smoke_mechanism.json

出力: 相手ごとの (試合数, クラッシュ数, 発火カウンタ, 未発火の宣言) と総合PASS/FAIL。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

# 対面ごとに「この機構が動くはず」というカウンタ名（agent の battle_stats キー）。
# def_prevent_<cardId> / def_less_<cardId> は _defense_eval が実際にそのカードの
# 防御テキストを適用した回数。shield_* はワザ効果シールド（A2-a）。
REQUIRED: dict[str, list[str]] = {
    # イワパレス345(exのワザ無効)＋シェイミ343(ベンチ保護)。どちらもこのデッキだけ
    "bc_mega_kangaskhan": ["def_prevent_345"],
    "bc_dudunsparce": ["shield_attacks_seen"],           # Dunsparce75/Phantump1266
    "mega_abomasnow": ["shield_attacks_seen"],           # メガユキノオーex 1047(-30)
    "bc_archaludon": ["def_less_1244"],                  # フルメタルラボ(-30)
    "dragapult": [],       # 相手プールの dragapult に防御カードは無い（実測）
    "mega_lucario": [],
    "ionos": [],
    "bc_marnies_grimmsnarl": [],
    "bc_rockets_mewtwo": [],
}

# 「A2/A3の新機構がプール全体で1回は動くこと」の総合ゲート（対面横断）
REQUIRED_GLOBAL: list[str] = [
    "shield_up",                 # ワザ効果シールドの成立検出（A2-a）
    "a2_zero_damage_sunk",       # 確定0ダメのワザを空振り帯へ沈めた（A2-b）
    "a2_retreat_to_breaker",     # 主軸が通らない番に打点が通る個体へ交代（A2-b）
]


def _load_agent(deck: str, sub: str):
    import importlib.util

    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()

    rb = _HERE / "decks" / deck / sub / "rulebase_port"
    if not rb.exists():
        rb = _HERE / "decks" / deck / sub
    cands = sorted(rb.glob("rule_agent_*.py"))
    if not cands:
        raise FileNotFoundError(f"{rb}/rule_agent_*.py が無い")
    old = os.getcwd()
    os.chdir(rb)
    try:
        spec = importlib.util.spec_from_file_location("_v10_smoke", cands[0])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old)
    deck_csv = rb / "deck.csv"
    if not deck_csv.exists():
        deck_csv = _HERE / "decks" / deck / "deck.csv"
    ids = [int(x) for x in deck_csv.read_text().split() if x.strip()][:60]
    return ids, mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="HydrappleV31")
    ap.add_argument("--rulebase-dir", default="plan_probes/v10_candidate")
    ap.add_argument("--pool", default="configs/opponent_pool.yaml")
    ap.add_argument("--max-games", type=int, default=40,
                    help="相手ごとの上限試合数（宣言カウンタが立てば早期終了）")
    ap.add_argument("--min-games", type=int, default=3)
    ap.add_argument("--opponents", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    names = ([s.strip() for s in args.opponents.split(",") if s.strip()]
             if args.opponents else list(REQUIRED))
    our_deck, mod = _load_agent(args.deck, args.rulebase_dir)
    our_policy = mod.agent

    report = {"deck": args.deck, "rulebase_dir": args.rulebase_dir,
              "opponents": {}, "crashes": 0, "pass": True}
    t0 = time.time()
    for name in names:
        opp_deck, opp_policy = load_any_opponent(name, pool_path=args.pool)
        need = list(REQUIRED.get(name, []))
        before = {k: int(mod.battle_stats.get(k, 0)) for k in need}
        games = crashes = wins = 0
        errs: list[str] = []
        for i in range(args.max_games):
            side = i % 2
            for pol in (our_policy, opp_policy):
                if hasattr(pol, "reset"):
                    pol.reset()
            game = PTCGGame(our_deck if side == 0 else opp_deck,
                            opp_deck if side == 0 else our_deck)
            obs = game.reset()
            steps = 0
            try:
                while not game.is_terminal() and steps < 20000:
                    if obs.get("select") is None:
                        obs = game.step([])
                        steps += 1
                        continue
                    is_ours = (game.acting_player == side)
                    obs = game.step((our_policy if is_ours else opp_policy)(obs))
                    steps += 1
                wins += 1 if game.winner() == side else 0
                game.finish()
            except Exception:
                crashes += 1
                errs.append(traceback.format_exc()[-800:])
            games += 1
            fired = {k: int(mod.battle_stats.get(k, 0)) - before[k] for k in need}
            if games >= args.min_games and all(v > 0 for v in fired.values()):
                break
        fired = {k: int(mod.battle_stats.get(k, 0)) - before[k] for k in need}
        missing = [k for k, v in fired.items() if v <= 0]
        ok = (crashes == 0 and not missing)
        report["opponents"][name] = {
            "games": games, "crashes": crashes, "wins": wins,
            "fired": fired, "missing": missing, "ok": ok,
            "errors": errs[:2],
        }
        report["crashes"] += crashes
        report["pass"] = report["pass"] and ok
        print(f"[{name}] games={games} crash={crashes} win={wins} "
              f"fired={fired} missing={missing}", flush=True)

    # 機構カウンタ（A2/A3 の発火状況）を丸ごと添付
    report["battle_stats"] = {k: int(v) for k, v in sorted(mod.battle_stats.items())}
    miss_g = [k for k in REQUIRED_GLOBAL if int(mod.battle_stats.get(k, 0)) <= 0]
    report["missing_global"] = miss_g
    report["pass"] = report["pass"] and not miss_g
    report["elapsed_s"] = round(time.time() - t0, 1)
    print(json.dumps({k: v for k, v in report.items() if k != "opponents"},
                     ensure_ascii=False, indent=1))
    print("PASS" if report["pass"] else "FAIL")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
