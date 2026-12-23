#!/usr/bin/env python
"""対面別RL（M1）の評価ハーネス — 正準化した方策を凍結ハーネスと同じ条件で測る。

## なぜ新規ファイルなのか

`scripts/paired_eval.py` は凍結されており、腕の種類は `nn:/rb:/sd:/res:/pool:/pkg:` に
限られている。正準化方策（`matchup_rl.canonical.CanonicalResidualPolicy`）はどれにも
当たらないので、`paired_eval` を**書き換えずに**同じ契約の走行部だけをここに持つ。

## 測定器具を増やすことの危険と、その潰し方

器具が2つになると「どちらで測ったか」で値が動きうる。そこで **verify モード**を用意した:
このスクリプトの走行部で `res:` 腕（＝正準化なし・凍結 `SoftDistillPolicy`）を走らせ、
**凍結ハーネスが保存した同じバッテリーの記録と1試合ずつ突き合わせる**。
勝敗・ターン数・主要指標が**全試合一致**しなければ、この器具は使わない。

統計関数（Wilson / McNemar / summarize）は `paired_eval` から **import して再利用**する
（定義を二重に持たない）。

使い方:
  # 器具の同一性検査（必須・最初に1回）
  python scripts/eval_matchup_rl.py verify \
      --battery results/matchup_rl/m1_battery.json \
      --ckpt decks/HydrapplePathA/models/matchup/s42/matchup_step202838.pt \
      --reference results/matchup_rl/m1_g2_200k_s42.json

  # 正準化ありの腕を受験させる
  python scripts/eval_matchup_rl.py run --battery results/matchup_rl/m1_battery.json \
      --ckpt <ckpt> --canonicalize --label s42c_200k --out results/matchup_rl/x.json

  # 教師との分岐の質を分類する（(i)同一手 / (ii)場の別個体 / (iii)本当の方策変化）
  python scripts/eval_matchup_rl.py divergence --battery results/matchup_rl/m1_battery.json \
      --ckpt <ckpt> --canonicalize --reference results/matchup_rl/m1_baseline_alakazam.json \
      --games 40 --out results/matchup_rl/y.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
SEEDED_SDK = str(_HERE / "engine_seeded" / "sdk")
sys.path.insert(0, str(_HERE / "src"))
sys.path.insert(0, str(_HERE / "scripts"))

DECK_CSV = str(_HERE / "decks/HydrapplePathA/deck.csv")
DECK_DIR = str(_HERE / "decks/HydrapplePathA")
RB_REL = "HydrapplePathA/rulebase"


# ----------------------------------------------------------------- 腕
def _make_policy(kind: str, ckpt: str, deck: list[int]):
    """kind: canon（正準化あり）/ plain（正準化なし＝res: と同一経路）/ teacher。"""
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances
    if kind == "teacher":
        mod = load_teacher_instances(RB_REL, n=1)[0]

        def agent(obs):
            return mod.agent(obs) if obs.get("select") is not None else list(deck)
        agent.reset = lambda: None
        return agent
    from ptcg_rl.matchup_rl.canonical import CanonicalResidualPolicy
    from ptcg_rl.soft_distill_v3.model import load_checkpoint
    net, _ = load_checkpoint(ckpt, "cpu")
    pol = CanonicalResidualPolicy(
        net, device="cpu", history_events=96,
        teacher=load_teacher_instances(RB_REL, n=1)[0],
        canonicalize=(kind == "canon"))

    def agent(obs):
        return pol(obs) if obs.get("select") is not None else list(deck)
    agent.reset = pol.reset
    agent.stats = pol.stats
    return agent


# ----------------------------------------------------------------- 1シャード
def run_shard(entries: list[dict], arms: list[tuple[str, str, str]]) -> list[dict]:
    """`paired_eval.run_shard` と**同じ順序・同じ契約**で1シャードを走らせる。

    arms: [(label, kind, ckpt), ...]
    """
    os.environ["PTCG_SDK_DIR"] = SEEDED_SDK
    import torch
    torch.set_num_threads(1)
    from paired_eval import _seed_agent_rng
    from ptcg_rl.envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.metrics import GameMetrics, load_plugin
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    deck = [int(x) for x in Path(DECK_CSV).read_text().split() if x.strip()][:60]
    policies = {label: _make_policy(kind, ck, deck) for label, kind, ck in arms}
    recs: list[dict] = []
    for e in entries:
        opp, seed, side = e["opponent"], int(e["seed"]), int(e["side"])
        for label, _kind, _ck in arms:
            my_policy = policies[label]
            if hasattr(my_policy, "reset"):
                my_policy.reset()
            opp_deck, opp_policy = load_any_opponent(
                opp, pool_path=str(_HERE / "configs/opponent_pool.yaml"))
            if hasattr(opp_policy, "reset"):
                opp_policy.reset()
            _seed_agent_rng(seed)
            game_mod.NEXT_SEED = seed
            game = PTCGGame(deck if side == 0 else opp_deck,
                            opp_deck if side == 0 else deck)
            obs = game.reset()
            game_mod.NEXT_SEED = None
            plug, _ = load_plugin(DECK_DIR, {"learner": side, "deck": deck})
            rec = GameMetrics(learner_side=side, plugin=plug)
            rec.ingest(obs)
            first = int(obs["current"]["yourIndex"]) if obs.get("current") else -1
            steps = 0
            while not game.is_terminal() and steps < 20000:
                if obs.get("select") is None:
                    obs = game.step([]); steps += 1
                    rec.ingest(obs)
                    continue
                if game.acting_player == side:
                    act = my_policy(obs)
                    rec.observe_decision(obs, act)
                else:
                    act = opp_policy(obs)
                obs = game.step(act)
                rec.ingest(obs)
                steps += 1
            winner = game.winner()
            turns = int(game.current["turn"]) if game.current else 0
            game.finish()
            row = {"opponent": opp, "seed": seed, "side": side, "arm": label,
                   "win": int(winner == side), "draw": int(winner < 0),
                   "turns": turns, "steps": steps, "first": first}
            row.update(rec.finalize(winner=winner, turns=turns, steps=steps))
            row["win"] = int(winner == side)
            recs.append(row)
    for label, _k, _c in arms:
        p = policies[label]
        if hasattr(p, "stats"):
            recs.append({"arm": label, "_policy_stats": p.stats()})
    return recs


def _run(entries, arms, workers: int, shard: int, tag: str) -> list[dict]:
    tasks = [entries[i:i + shard] for i in range(0, len(entries), shard)]
    print(f"=== eval_matchup_rl: {tag} ===")
    for label, kind, ck in arms:
        print(f"  腕 {label}: kind={kind} {ck}")
    print(f"  {len(entries)}エントリ × {len(arms)}腕 = {len(entries)*len(arms)}戦 / "
          f"{workers}ワーカ", flush=True)
    t0 = time.time()
    recs: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_shard, t, arms) for t in tasks]
        for i, f in enumerate(futs):
            recs.extend(f.result())
            if (i + 1) % 12 == 0:
                print(f"  [{i+1}/{len(futs)}] {time.time()-t0:.0f}s", flush=True)
    print(f"  完了 {time.time()-t0:.0f}s")
    return recs


# ----------------------------------------------------------------- verify
CMP_KEYS = ["win", "draw", "turns", "steps", "first", "prizes_taken",
            "prizes_lost", "attacks", "damage_dealt", "attack_missed_turns",
            "my_turns", "plays", "attaches", "evolves", "abilities", "retreats"]


def cmd_verify(args) -> None:
    """この器具で `res:` 相当（正準化なし）を走らせ、凍結ハーネスの記録と突き合わせる。"""
    bat = json.loads(Path(args.battery).read_text())
    entries = bat["entries"]
    if args.limit:
        entries = entries[:args.limit]
    ref = {(g["opponent"], g["seed"], g["side"]): g
           for g in json.loads(Path(args.reference).read_text())["games"]
           if not args.reference_label or g["arm"] == args.reference_label}
    recs = _run(entries, [("plain", "plain", args.ckpt)], args.workers,
                args.shard, "verify(同一性検査)")
    rows = [r for r in recs if "_policy_stats" not in r]
    mism = {k: 0 for k in CMP_KEYS}
    missing = 0
    n = 0
    examples = []
    for r in rows:
        key = (r["opponent"], r["seed"], r["side"])
        g = ref.get(key)
        if g is None:
            missing += 1
            continue
        n += 1
        for k in CMP_KEYS:
            a, b = r.get(k), g.get(k)
            if a is None and b is None:
                continue
            if a != b:
                mism[k] += 1
                if len(examples) < 5:
                    examples.append({"key": list(key), "field": k,
                                     "mine": a, "frozen": b})
    total = sum(mism.values())
    out = {"battery": args.battery, "reference": args.reference,
           "n_compared": n, "n_missing_in_reference": missing,
           "mismatch_by_field": {k: v for k, v in mism.items() if v},
           "total_mismatch": total, "examples": examples,
           "PASS": total == 0 and missing == 0 and n > 0}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n照合 {n}試合 / 参照に無い {missing} / **不一致 {total}**")
    if total:
        print("  不一致の内訳:", {k: v for k, v in mism.items() if v})
        for e in examples:
            print("   ", e)
    print(f"=== verify {'PASS' if out['PASS'] else 'FAIL'} -> {args.out} ===")
    if not out["PASS"]:
        raise SystemExit(1)


# ----------------------------------------------------------------- run
def cmd_run(args) -> None:
    from paired_eval import summarize
    bat = json.loads(Path(args.battery).read_text())
    entries = bat["entries"]
    if args.limit:
        entries = entries[:args.limit]
    kind = "canon" if args.canonicalize else "plain"
    recs = _run(entries, [(args.label, kind, args.ckpt)], args.workers,
                args.shard, args.tag or args.label)
    stats = [r["_policy_stats"] for r in recs if "_policy_stats" in r]
    rows = [r for r in recs if "_policy_stats" not in r]
    agg = {"decisions": sum(s["decisions"] for s in stats),
           "dedup_decisions": sum(s["dedup_decisions"] for s in stats),
           "dedup_options": sum(s["dedup_options"] for s in stats)}
    agg["dedup_rate"] = agg["dedup_decisions"] / max(agg["decisions"], 1)
    out = {"meta": {"tag": args.tag, "arm": args.label, "kind": kind,
                    "ckpt": args.ckpt, "battery": bat["meta"],
                    "battery_path": args.battery,
                    "policy_stats": agg,
                    "date": time.strftime("%Y-%m-%d %H:%M:%S")},
           "per_arm": summarize(rows, [args.label]),
           "games": sorted(rows, key=lambda r: (r["opponent"], r["seed"]))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False))
    a = out["per_arm"][args.label]
    print(f"  [{args.label}] 総合 {100*a['winrate']:.2f}% "
          f"[{100*a['ci95'][0]:.1f},{100*a['ci95'][1]:.1f}] ({a['wins']}/{a['games']})")
    for opp, p in a["per_opponent"].items():
        print(f"      vs {opp:26s} {100*p['winrate']:6.2f}%  ({p['wins']}/{p['games']})")
    print(f"  正準化: 決定{agg['decisions']} 中 {agg['dedup_decisions']} で発火 "
          f"({100*agg['dedup_rate']:.1f}%) ・落とした候補 {agg['dedup_options']}")
    print(f"保存: {args.out}")


# ----------------------------------------------------------------- divergence
def _trace(kind: str, ckpt: str, opp: str, seed: int, side: int) -> dict:
    """1試合を再生し、自分の全決定の (equiv_id, 選択, 候補) を記録する。"""
    os.environ["PTCG_SDK_DIR"] = SEEDED_SDK
    import torch
    torch.set_num_threads(1)
    from paired_eval import _seed_agent_rng
    from ptcg_rl.envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.soft_distill_v3 import features as V3

    deck = [int(x) for x in Path(DECK_CSV).read_text().split() if x.strip()][:60]
    pol = _make_policy(kind, ckpt, deck)
    opp_deck, opp_policy = load_any_opponent(
        opp, pool_path=str(_HERE / "configs/opponent_pool.yaml"))
    if hasattr(opp_policy, "reset"):
        opp_policy.reset()
    if hasattr(pol, "reset"):
        pol.reset()
    _seed_agent_rng(seed)
    game_mod.NEXT_SEED = seed
    game = PTCGGame(deck if side == 0 else opp_deck,
                    opp_deck if side == 0 else deck)
    obs = game.reset()
    game_mod.NEXT_SEED = None
    tracker = V3.HistoryTracker(96)
    dec = []
    steps = 0
    while not game.is_terminal() and steps < 20000:
        if obs.get("select") is None:
            obs = game.step([]); steps += 1; continue
        if game.acting_player == side:
            s = V3.encode_observation_v3(obs, tracker.observe(obs))
            act = pol(obs)
            eq = [int(x) for x in s["equiv_ids"]]
            dec.append({"turn": int((obs.get("current") or {}).get("turn", -1)),
                        "ctx": int(obs["select"].get("context", -1)),
                        "chosen": list(act),
                        "chosen_eq": sorted(eq[i] for i in act if i < len(eq)),
                        "n_opts": len(obs["select"].get("option") or [])})
            obs = game.step(act)
        else:
            obs = game.step(opp_policy(obs))
        steps += 1
    winner = game.winner()
    game.finish()
    return {"winner": winner, "decisions": dec}


def _one_div(job):
    kind, ckpt, opp, seed, side = job
    try:
        a = _trace(kind, ckpt, opp, seed, side)
        b = _trace("teacher", "", opp, seed, side)
    except Exception as e:
        return {"opponent": opp, "seed": seed, "side": side, "error": str(e)}
    da, db = a["decisions"], b["decisions"]
    for i in range(min(len(da), len(db))):
        if da[i]["chosen"] == db[i]["chosen"]:
            continue
        # equiv_id が同じ ＝ 盤面上まったく同じ手（＝畳めていない置換）
        same = da[i]["chosen_eq"] == db[i]["chosen_eq"]
        return {"opponent": opp, "seed": seed, "side": side, "diverge_index": i,
                "turn": da[i]["turn"], "ctx": da[i]["ctx"],
                "a": da[i]["chosen"], "b": db[i]["chosen"],
                "a_eq": da[i]["chosen_eq"], "b_eq": db[i]["chosen_eq"],
                "same_equiv": same, "winner_a": a["winner"], "winner_b": b["winner"]}
    return {"opponent": opp, "seed": seed, "side": side, "diverge_index": None,
            "winner_a": a["winner"], "winner_b": b["winner"]}


def cmd_divergence(args) -> None:
    """教師と勝敗が割れた試合を再生し、最初の分岐が『同じ手か』を分類する。

    分類は `equiv_ids` で行う（自前の同値キーを作らない）。
    same_equiv=True ＝ 盤面上まったく同じ手＝正準化が畳み損ねた置換。
    """
    ref = {(g["opponent"], g["seed"], g["side"]): g
           for g in json.loads(Path(args.reference).read_text())["games"]
           if g["arm"] == "teacher"}
    arm = {(g["opponent"], g["seed"], g["side"]): g
           for g in json.loads(Path(args.arm_result).read_text())["games"]}
    kind = "canon" if args.canonicalize else "plain"
    jobs = []
    per = max(1, args.games // 4)
    for opp in sorted({k[0] for k in arm}):
        for want in [(1, 0), (0, 1)]:
            ks = sorted(k for k in arm if k[0] == opp and k in ref
                        and (arm[k]["win"], ref[k]["win"]) == want)
            jobs += [(kind, args.ckpt, *k) for k in ks[:per]]
    print(f"{len(jobs)}試合を再生して最初の分岐を分類（kind={kind}）", flush=True)
    out = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_one_div, jobs):
            out.append(r)
    ok = [r for r in out if r.get("diverge_index") is not None]
    same = [r for r in ok if r.get("same_equiv")]
    res = {"kind": kind, "ckpt": args.ckpt, "n_games": len(out),
           "n_diverged": len(ok), "n_same_equiv": len(same),
           "same_equiv_rate": len(same) / max(len(ok), 1), "games": out}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"再生 {len(out)}試合 / 分岐あり {len(ok)} / "
          f"**盤面上まったく同じ手（equiv_id 一致）** {len(same)} "
          f"= {100*len(same)/max(len(ok),1):.1f}%")
    print(f"保存: {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify", help="凍結ハーネスとの同一性検査")
    v.add_argument("--battery", required=True)
    v.add_argument("--ckpt", required=True)
    v.add_argument("--reference", required=True)
    v.add_argument("--reference-label", default=None)
    v.add_argument("--limit", type=int, default=0)
    v.add_argument("--workers", type=int, default=12)
    v.add_argument("--shard", type=int, default=25)
    v.add_argument("--out", default="results/matchup_rl/m1_harness_verify.json")
    v.set_defaults(func=cmd_verify)

    r = sub.add_parser("run", help="バッテリー受験")
    r.add_argument("--battery", required=True)
    r.add_argument("--ckpt", required=True)
    r.add_argument("--canonicalize", action="store_true")
    r.add_argument("--label", default="arm")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--workers", type=int, default=12)
    r.add_argument("--shard", type=int, default=25)
    r.add_argument("--tag", default="")
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_run)

    d = sub.add_parser("divergence", help="分岐の質を分類")
    d.add_argument("--ckpt", required=True)
    d.add_argument("--canonicalize", action="store_true")
    d.add_argument("--reference", required=True, help="教師の受験記録json")
    d.add_argument("--arm-result", required=True, help="この腕の受験記録json")
    d.add_argument("--games", type=int, default=40)
    d.add_argument("--workers", type=int, default=10)
    d.add_argument("--out", required=True)
    d.set_defaults(func=cmd_divergence)

    args = ap.parse_args()
    if os.environ.get("OMP_NUM_THREADS") != "1":
        print("[警告] OMP_NUM_THREADS=1 で起動してください")
    args.func(args)


if __name__ == "__main__":
    main()
