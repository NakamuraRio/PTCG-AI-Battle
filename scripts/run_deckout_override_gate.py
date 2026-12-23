"""C6 T5（orders REV:3 / D21）: 節約オーバーライドの関門。

事前登録 `results/prereg/2026-08-11_deckout-frugal-override.yaml`（LOCK済）。

1エントリ（相手・シード・先後）ごとに**同一シードで5本**回す:

  none_ref … `carrier.run_carrier`（C5所有・参照実装）で hook 無し
  none_mir … 本ファイルの鏡像ドライバで hook 無し  ← **参照実装との同一性を assert**
  off      … 鏡像 ＋ hook を差すが `enabled=False`
  on       … 鏡像 ＋ hook 有効（既定＝みどりのまいは保護）
  on_gd    … 鏡像 ＋ hook 有効（**みどりのまいもマスク**。Q-C6-002 の対照）

鏡像ドライバを持つ理由は1つだけ: **`run_carrier` は終局の理由（RESULT.reason）を
返さない**。この測定の主役は「救えた試合数 vs 失った試合数」＋「山札切れ負けの増減」で、
後者には理由が要る。C1 が反実仮想リプレイで採った「同一契約の鏡像ドライバを立てて
(winner, turns, steps) と決定列の一致を assert する」方式をそのまま踏襲する。

検査するもの（prereg の P1〜P6）:
  (1) 鏡像 == 参照実装（分岐0）… 器具の同一性
  (2) OFF == none（分岐0）      … hook を差すこと自体が教師を動かしていない
  (3) 分岐した試合の**全件**で、最初の分岐決定が介入記録と一致する
  (4) **救えた試合 / 失った試合**の対照（McNemar）と、失った試合の機構分類
"""
from __future__ import annotations

import collections
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

OUT = _HERE / "results/board_reading"
OUT_NAME = os.environ.get("FRUGAL_OUT", "deckout_override_gate.json")

RESULT_REASON = {1: "サイド0枚", 2: "山札切れ", 3: "場のポケモン枯渇", 4: "カード効果"}


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963985
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def mcnemar(b: int, c: int) -> dict:
    """対応のある2腕の不一致 (b=Aのみ勝ち, c=Bのみ勝ち) の両側厳密二項検定。"""
    n = b + c
    if n == 0:
        return {"discordant": 0, "p_value": 1.0, "method": "degenerate(b+c=0)"}
    from math import comb
    pk = comb(n, b) * 0.5 ** n
    tot = sum(comb(n, i) * 0.5 ** n for i in range(n + 1)
              if comb(n, i) * 0.5 ** n <= pk + 1e-15)
    return {"discordant": n, "b_A_only": b, "c_B_only": c,
            "p_value": round(min(1.0, tot), 6), "method": "exact binomial"}


# ------------------------------------------------------------------ 鏡像ドライバ

def mirror_carrier(opponent: str, seed: int, side: int, teacher, hook=None,
                   opponent_cache=None, max_steps: int = 20000,
                   history_events: int = 96):
    """`carrier.run_carrier` と同一契約のドライバ ＋ **終局理由の捕捉**。

    行の順序・乱数の種まき・observe のタイミングをすべて参照実装に合わせている
    （どれか1つでもずれると別の試合になる）。同一性は毎エントリで assert する。
    """
    from ptcg_rl.board_reading.layer3 import carrier as C
    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.soft_distill_v3 import features as V3

    _, game_mod = sdk_adapter.load_sdk()
    tracker = V3.HistoryTracker(max_events=history_events)
    deck = C.teacher_deck()
    if opponent_cache is not None and opponent in opponent_cache:
        opp_deck, opp_policy = opponent_cache[opponent]
    else:
        opp_deck, opp_policy = load_any_opponent(opponent,
                                                 pool_path=str(C.POOL_YAML))
        if opponent_cache is not None:
            opponent_cache[opponent] = (opp_deck, opp_policy)
    if hasattr(opp_policy, "reset"):
        opp_policy.reset()

    C._seed_agent_rng(seed)
    game_mod.NEXT_SEED = seed
    game = PTCGGame(deck if side == 0 else opp_deck,
                    opp_deck if side == 0 else deck)
    obs = game.reset()
    game_mod.NEXT_SEED = None

    sig: list[tuple] = []
    n_dec = n_forced = steps = 0
    reason = None
    my_deck_min = 60
    deck_at_last_decision = None
    while not game.is_terminal() and steps < max_steps:
        for ev in (obs.get("logs") or []):
            if int(ev.get("type", -1)) == 23:
                reason = int(ev.get("reason", -1))
        if obs.get("select") is None:
            obs = game.step([])
            steps += 1
            continue
        if game.acting_player == side:
            tracker.observe(obs)
            chosen = [int(i) for i in teacher.agent(obs)]
            scores = [float(s) for s in teacher.last_option_scores]
            sel = obs["select"]
            cur = obs.get("current") or {}
            ps = (cur.get("players") or [{}])[side] if cur.get("players") else {}
            dcount = int(ps.get("deckCount", 60) or 0)
            my_deck_min = min(my_deck_min, dcount)
            deck_at_last_decision = dcount
            view = C.DecisionView(
                index=n_dec, step=steps, turn=int(cur.get("turn", 0) or 0),
                context=int(sel.get("context", -1)),
                n_options=len(sel.get("option") or []),
                min_count=int(sel.get("minCount", 0)),
                max_count=int(sel.get("maxCount", 0)),
                scores=scores, chosen=chosen, obs=obs,
                digest=C.obs_digest(obs), teacher=teacher,
                opponent=opponent, side=side, history_events=tracker.events)
            act = chosen
            if hook is not None:
                forced = hook(view)
                if forced is not None:
                    act = [int(i) for i in forced]
                    if act != chosen:
                        n_forced += 1
            sig.append((view.digest, tuple(act)))
            n_dec += 1
        else:
            act = opp_policy(obs)
        obs = game.step(act)
        steps += 1
    for ev in (obs.get("logs") or []):
        if int(ev.get("type", -1)) == 23:
            reason = int(ev.get("reason", -1))

    winner = game.winner()
    turns = int(game.current["turn"]) if game.current else 0
    game.finish()
    return {"winner": int(winner), "turns": turns, "steps": steps,
            "n_decisions": n_dec, "forced": n_forced, "sig": sig,
            "reason": reason, "my_deck_min": my_deck_min,
            "deck_at_last_decision": deck_at_last_decision}


def _first_diff(a: list[tuple], b: list[tuple]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


# ------------------------------------------------------------------ ワーカ

def run_shard(entries: list[dict]) -> dict:
    import torch
    torch.set_num_threads(1)

    from ptcg_rl.board_reading import layer3
    from ptcg_rl.board_reading.layer3 import carrier as C
    from ptcg_rl.board_reading.deckout_override import FrugalOverride
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances
    _ = layer3

    ARMS = ("on", "on_gd", "on_keep0")
    agg: dict = {
        "games": 0, "mirror_mismatch": 0, "mirror_checked": 0,
        "off_identity_branched": 0,
        "driver_errors": [], "mirror_mismatch_examples": [],
        "off_wins": 0, "off_deckout_losses": 0,
        "arms": {a: {"wins": 0, "branched": 0, "bad_branch": 0,
                     "saved": 0, "lost": 0, "same": 0,
                     "deckout_losses": 0, "intervened_games": 0,
                     "n_swaps": 0, "n_fired": 0, "n_decisions": 0,
                     "oracle_errors": 0, "reasons_lost": {},
                     "swap_reasons": {}, "risk_levels": {},
                     "alt_types": {}, "saved_examples": [],
                     "lost_examples": [], "bad_examples": [],
                     "extra_turns": []} for a in ARMS},
        "by_opponent": {},
    }
    ref_limit = int(os.environ.get("FRUGAL_REF_LIMIT", "1000000000"))
    for ei, e in enumerate(entries):
        opp, seed, side = e["opponent"], int(e["seed"]), int(e["side"])
        cache: dict = {}
        do_ref = ei < ref_limit
        try:
            r_ref = None
            if do_ref:
                t0 = load_teacher_instances(C.TEACHER_REL, n=1)[0]
                r_ref = C.run_carrier(opp, seed, side, t0, opponent_cache=cache)
            t1 = load_teacher_instances(C.TEACHER_REL, n=1)[0]
            r_mir = mirror_carrier(opp, seed, side, t1, opponent_cache=cache)
            t2 = load_teacher_instances(C.TEACHER_REL, n=1)[0]
            h_off = FrugalOverride(enabled=False)
            r_off = mirror_carrier(opp, seed, side, t2, hook=h_off,
                                   opponent_cache=cache)
            runs = {}
            for a in ARMS:
                t = load_teacher_instances(C.TEACHER_REL, n=1)[0]
                h = FrugalOverride(
                    enabled=True, mask_green_dance=(a == "on_gd"),
                    mask_refresh_net_zero=(a != "on_keep0"))
                runs[a] = (h, mirror_carrier(opp, seed, side, t, hook=h,
                                             opponent_cache=cache))
        except Exception as exc:                       # noqa: BLE001
            agg["driver_errors"].append(
                {"opponent": opp, "seed": seed, "side": side,
                 "error": f"{type(exc).__name__}: {exc}"})
            continue

        agg["games"] += 1
        bo = agg["by_opponent"].setdefault(
            opp, {"games": 0, "off_wins": 0,
                  **{f"{a}_wins": 0 for a in ARMS},
                  **{f"{a}_saved": 0 for a in ARMS},
                  **{f"{a}_lost": 0 for a in ARMS},
                  "off_deckout_losses": 0,
                  **{f"{a}_deckout_losses": 0 for a in ARMS}})
        bo["games"] += 1

        # (1) 鏡像 == 参照実装（本測定では先頭 FRUGAL_REF_LIMIT 件だけ突き合わせる。
        #     900ペア関門で 900/900 一致を確認済みなので、本測定は抜き取りで足りる）
        if r_ref is None:
            ref_sig = None
        else:
            agg["mirror_checked"] = agg.get("mirror_checked", 0) + 1
            ref_sig = [(r["digest"], tuple(r["played"])) for r in r_ref.trace]
        if r_ref is not None and (
                ref_sig != r_mir["sig"] or r_ref.winner != r_mir["winner"]
                or r_ref.turns != r_mir["turns"]
                or r_ref.steps != r_mir["steps"]):
            agg["mirror_mismatch"] += 1
            if len(agg["mirror_mismatch_examples"]) < 10:
                agg["mirror_mismatch_examples"].append({
                    "opponent": opp, "seed": seed, "side": side,
                    "first_diff": _first_diff(ref_sig, r_mir["sig"]),
                    "ref": [r_ref.winner, r_ref.turns, r_ref.steps],
                    "mir": [r_mir["winner"], r_mir["turns"], r_mir["steps"]]})
        # (2) OFF == none
        if r_mir["sig"] != r_off["sig"] or r_mir["winner"] != r_off["winner"]:
            agg["off_identity_branched"] += 1

        off_win = int(r_off["winner"] == side)
        off_deckout = int(off_win == 0 and r_off["reason"] == 2)
        agg["off_wins"] += off_win
        agg["off_deckout_losses"] += off_deckout
        bo["off_wins"] += off_win
        bo["off_deckout_losses"] += off_deckout

        for a in ARMS:
            h, r = runs[a]
            st = agg["arms"][a]
            st["n_decisions"] += h.n_decisions
            st["n_fired"] += h.n_fired
            st["oracle_errors"] += h.counts.get("error", 0)
            swaps = h.swaps
            st["n_swaps"] += len(swaps)
            if swaps:
                st["intervened_games"] += 1
            for s in swaps:
                d = s["detail"]
                st["swap_reasons"][d["reason"]] = \
                    st["swap_reasons"].get(d["reason"], 0) + 1
                st["risk_levels"][d["risk_level"]] = \
                    st["risk_levels"].get(d["risk_level"], 0) + 1
                at = str((d.get("alt_option") or {}).get("type"))
                st["alt_types"][at] = st["alt_types"].get(at, 0) + 1

            on_win = int(r["winner"] == side)
            st["wins"] += on_win
            bo[f"{a}_wins"] += on_win
            dko = int(on_win == 0 and r["reason"] == 2)
            st["deckout_losses"] += dko
            bo[f"{a}_deckout_losses"] += dko

            # (3) 分岐点の性質
            d0 = _first_diff(r_off["sig"], r["sig"])
            if d0 != -1:
                st["branched"] += 1
                forced_at = {s["decision"] for s in swaps}
                if d0 not in forced_at:
                    st["bad_branch"] += 1
                    if len(st["bad_examples"]) < 20:
                        st["bad_examples"].append({
                            "opponent": opp, "seed": seed, "side": side,
                            "first_diff_decision": d0,
                            "forced_decisions": sorted(forced_at)[:12],
                            "off_played": list(r_off["sig"][d0][1])
                            if d0 < len(r_off["sig"]) else None,
                            "on_played": list(r["sig"][d0][1])
                            if d0 < len(r["sig"]) else None})

            # (4) 救えた / 失った
            if on_win and not off_win:
                st["saved"] += 1
                bo[f"{a}_saved"] += 1
                st["saved_examples"].append({
                    "opponent": opp, "seed": seed, "side": side,
                    "off_reason": RESULT_REASON.get(r_off["reason"] or -1),
                    "off_turns": r_off["turns"], "on_turns": r["turns"],
                    "n_swaps": len(swaps),
                    "swaps": [{"turn": s["turn"], **s["detail"]}
                              for s in swaps][:8]})
            elif off_win and not on_win:
                st["lost"] += 1
                bo[f"{a}_lost"] += 1
                rn = RESULT_REASON.get(r["reason"] or -1, "不明")
                st["reasons_lost"][rn] = st["reasons_lost"].get(rn, 0) + 1
                if len(st["lost_examples"]) < 40:
                    st["lost_examples"].append({
                        "opponent": opp, "seed": seed, "side": side,
                        "on_reason": rn, "off_turns": r_off["turns"],
                        "on_turns": r["turns"], "n_swaps": len(swaps),
                        "first_diff_decision": d0,
                        "swaps": [{"turn": s["turn"], **s["detail"]}
                                  for s in swaps][:8]})
            else:
                st["same"] += 1
            if swaps:
                st["extra_turns"].append(r["turns"] - r_off["turns"])
    return agg


# ------------------------------------------------------------------ 集約

def merge(parts: list[dict]) -> dict:
    out = parts[0]
    for p in parts[1:]:
        for k, v in p.items():
            if k == "arms":
                for a, st in v.items():
                    for kk, vv in st.items():
                        cur = out["arms"][a][kk]
                        if isinstance(vv, dict):
                            for k3, v3 in vv.items():
                                cur[k3] = cur.get(k3, 0) + v3
                        elif isinstance(vv, list):
                            cur.extend(vv)
                        else:
                            out["arms"][a][kk] = cur + vv
            elif k == "by_opponent":
                for opp, st in v.items():
                    cur = out["by_opponent"].setdefault(opp, {})
                    for kk, vv in st.items():
                        cur[kk] = cur.get(kk, 0) + vv
            elif isinstance(v, list):
                out[k].extend(v)
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    out[k][kk] = out[k].get(kk, 0) + vv
            else:
                out[k] = out[k] + v
    return out


def main() -> None:
    from ptcg_rl.board_reading.rollout import LEGACY9

    per = int(sys.argv[1]) if len(sys.argv) > 1 else 50       # 9体 × 50 = 450
    workers = int(os.environ.get("FRUGAL_WORKERS", "8"))
    base_seed = int(os.environ.get("FRUGAL_BASE_SEED", "20260811"))
    if os.environ.get("FRUGAL_CANONICAL", "0") == "1":
        # **正準シードバッテリー**（results/seed_battery_v1.json）。
        # pathA-v5.json（教師の山札切れ236件の基準）と**同一シード・同一先後**なので、
        # 「山札切れ負けの増減（教師236件基準）」を直接比較できる。
        bat = json.loads((_HERE / "results/seed_battery_v1.json").read_text())
        entries = [{"opponent": e["opponent"], "seed": int(e["seed"]),
                    "side": int(e["side"])} for e in bat["entries"]]
    elif os.environ.get("FRUGAL_USE_BATTERY", "1") == "1":
        # **既存900試合と同一シード**にする（既知の山札切れ25敗を必ず含めるため）。
        # ファイル名 `{opponent}_{seed}_{side}.pkl.gz` から復元する。
        from ptcg_rl.board_reading import battery as B
        entries = []
        per_opp: dict[str, int] = {}
        for f in B.game_files(str(_HERE / "results/board_reading/battery_dataset")):
            stem = f.name[:-len(".pkl.gz")]
            side = int(stem[-1])
            rest = stem[:-2]
            seed = int(rest.rsplit("_", 1)[1])
            opp = rest.rsplit("_", 1)[0]
            if per_opp.get(opp, 0) >= per:
                continue
            per_opp[opp] = per_opp.get(opp, 0) + 1
            entries.append({"opponent": opp, "seed": seed, "side": side})
        entries.sort(key=lambda e: (e["opponent"], e["seed"]))
    else:
        entries = []
        for oi, opp in enumerate(LEGACY9):
            for i in range(per):
                entries.append({"opponent": opp,
                                "seed": base_seed + oi * 1000 + i,
                                "side": i % 2})
    print(f"節約オーバーライド関門: {len(entries)}ペア × 6本 / {workers}ワーカ",
          flush=True)
    shards = [entries[i::workers] for i in range(workers)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(run_shard, shards))
    agg = merge([p for p in parts if p])
    agg["elapsed_sec"] = round(time.time() - t0, 1)
    agg["n_entries"] = len(entries)
    agg["per_opponent"] = per
    agg["base_seed"] = base_seed

    n = agg["games"]
    for a, st in agg["arms"].items():
        st["saved_minus_lost"] = st["saved"] - st["lost"]
        st["mcnemar_on_vs_off"] = mcnemar(st["saved"], st["lost"])
        st["winrate_off"] = round(agg["off_wins"] / n, 5) if n else None
        st["winrate_on"] = round(st["wins"] / n, 5) if n else None
        st["winrate_diff"] = round((st["wins"] - agg["off_wins"]) / n, 5) \
            if n else None
        et = sorted(st["extra_turns"])
        st["extra_turns_stats"] = {
            "n": len(et), "p50": et[len(et) // 2] if et else None,
            "mean": round(sum(et) / len(et), 3) if et else None,
            "min": et[0] if et else None, "max": et[-1] if et else None}
        st.pop("extra_turns", None)
        st["fire_but_no_swap"] = st["n_fired"] - st["n_swaps"]
    p = OUT / OUT_NAME
    p.write_text(json.dumps(agg, ensure_ascii=False, indent=1, default=str))

    print(f"\n試合 {n} / 所要 {agg['elapsed_sec']}s")
    print(f"[器具] 鏡像≠参照 {agg['mirror_mismatch']}/{agg.get('mirror_checked', 0)} / "
          f"OFF≠none {agg['off_identity_branched']}/{n}")
    print(f"[教師] 勝ち {agg['off_wins']}/{n} = "
          f"{100*agg['off_wins']/n:.2f}% / 山札切れ負け {agg['off_deckout_losses']}")
    for a, st in agg["arms"].items():
        print(f"\n=== 腕 {a} ===")
        print(f"  勝ち {st['wins']}/{n} = {100*st['wins']/n:.2f}% "
              f"（教師比 {100*st['winrate_diff']:+.2f}pt）")
        print(f"  **救えた {st['saved']} / 失った {st['lost']}** "
              f"（差 {st['saved_minus_lost']:+d} / "
              f"McNemar p={st['mcnemar_on_vs_off']['p_value']}）")
        print(f"  山札切れ負け {st['deckout_losses']} "
              f"(教師 {agg['off_deckout_losses']})")
        print(f"  介入 {st['n_swaps']}回 / {st['intervened_games']}試合 / "
              f"発火 {st['n_fired']}回（空振り {st['fire_but_no_swap']}）/ "
              f"分岐 {st['branched']} / **不正分岐 {st['bad_branch']}** / "
              f"例外 {st['oracle_errors']}")
        print(f"  差し替え理由 {st['swap_reasons']}")
        print(f"  差し替え先の型 {st['alt_types']} / リスク {st['risk_levels']}")
        print(f"  失った試合の終局理由 {st['reasons_lost']}")
        print(f"  介入試合の決着ターン差 {st['extra_turns_stats']}")
    print(f"\n保存: {p}")


if __name__ == "__main__":
    main()
