#!/usr/bin/env python
"""シード固定エンジンによる**ペア評価**（デュプリケート方式）。

engine_seeded/（BattleStartSeeded・決定論ALL PASS）を使い、同一シード集合・
同一相手・同一先後（デッキスロット）で「アーム側」「基底側」を1シードずつ
対戦させ、勝敗の分割表（両勝/両負/アームのみ勝/基底のみ勝）と
McNemar検定（不一致ペアの正確二項検定）・ペア差の点推定を出す。

設計（decks/HydrappleV31/検証履歴.md「シードペア評価」節に記帳）:
- シード集合: seed = --seed-base + pair_index（既定 1000001 から連番）。
  相手ごとに pair_index は 0..N-1 ＝ 全相手・全アームで同一シード集合を共有
  （＝同一基底に対する複数アームの測定は基底側の試合が共通＝相関することに注意）
- 先後: デッキスロット slot = pair_index % 2（eval_rulebase_pool と同じ規約）。
  実際の先攻はシード従属のコイン＋IS_FIRST選択で決まるが、同一シード・同一スロット
  なら同一条件＝ペア内で完全に揃う
- 決定論の契約: 同一(seed, デッキ2つ, 行動列) ⇒ 完全同一のゲーム。両側の全選択列を
  記録して比較し「勝敗が割れたペアは必ずどこかで行動が分かれている」ことを常時検証する
  （破れたら手法の欠陥＝integrity violation として結果に記録）
- 観測の search_begin_input は実時計を含むため一切参照しない（行動列のみ比較）
- エンジンはローカル専用。提出物に混入させないこと

検定:
- McNemar 正確版: 不一致ペア n01(アームのみ勝) vs n10(基底のみ勝) の二項検定
  （両側・p = 2*min(cdf, sf) を1でクリップ）
- ペア差: diff = (n01 - n10)/n、SE_paired = sqrt(n01 + n10 - (n01-n10)^2/n)/n

使い方:
  nice -n 10 .venv/bin/python scripts/compare_paired.py --deck HydrappleV31 \
      --arm plan_probes/arm_a_exwall/rulebase_port \
      --base plan_probes/v10_candidate/rulebase_port \
      --opponents bc_mega_kangaskhan --pairs 2700 --workers 12 \
      --out results/paired_a_vs_v10_kang2700.json

  # @v2 11体 × 300ペア
  ... --opponents @v2 --pairs 300 --out results/paired_b_vs_v10_v2.json

  # 決定論プリフライト（1ペアを同一プロセス内で2回＋順序反転で再実行し完全一致を確認）
  ... --preflight
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

DEFAULT_POOL = "configs/opponent_pool.yaml"
SEEDED_SDK = str(_HERE / "engine_seeded" / "sdk")


# --------------------------------------------------------------------------
# ワーカ（子プロセスでのみ SDK / torch をロードする）
# --------------------------------------------------------------------------
def _load_rulebase(deck: str, sub: str):
    """decks/<deck>/<sub>/rule_agent_*.py を (deck_ids, policy) で返す。

    eval_rulebase_pool.py と同一の流儀（module_from_spec = 独立モジュール）。
    """
    import importlib.util

    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()

    rb = _HERE / "decks" / deck / sub
    cands = sorted(rb.glob("rule_agent_*.py"))
    if not cands:
        raise FileNotFoundError(f"{rb}/rule_agent_*.py が見つかりません")

    old = os.getcwd()
    os.chdir(rb)  # rule_agent_*.py は冒頭で cwd の deck.csv を読む
    try:
        spec = importlib.util.spec_from_file_location(
            f"_rb_{deck}_{sub.replace('/', '_')}", cands[0])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old)

    deck_csv = rb / "deck.csv"
    if not deck_csv.exists():
        deck_csv = _HERE / "decks" / deck / "deck.csv"
    deck_ids = [int(x) for x in deck_csv.read_text().split() if x.strip()][:60]
    return deck_ids, mod.agent


def _play_seeded(game_mod, our_deck, our_policy, opp_deck, opp_policy,
                 seed: int, slot: int, max_steps: int = 20000):
    """NEXT_SEED=seed で1試合。(result, went_first, steps, turns, actions) を返す。

    actions は (acting_player, chosen...) をフラットに並べた决定列（分岐検出用）。
    result: 'W'/'L'/'D'（our 側から見て）。
    """
    from ptcg_rl.envs.ptcg_env import PTCGGame

    for pol in (our_policy, opp_policy):
        if hasattr(pol, "reset"):
            pol.reset()

    game_mod.NEXT_SEED = int(seed)
    try:
        game = PTCGGame(our_deck if slot == 0 else opp_deck,
                        opp_deck if slot == 0 else our_deck)
        obs = game.reset()
    finally:
        game_mod.NEXT_SEED = None

    actions: list[tuple] = []
    steps = 0
    we_went_first = None
    while not game.is_terminal() and steps < max_steps:
        cur = obs.get("current") or {}
        if we_went_first is None and int(cur.get("firstPlayer", -1)) >= 0:
            we_went_first = (int(cur["firstPlayer"]) == slot)
        if obs.get("select") is None:
            obs = game.step([])
            steps += 1
            continue
        p = game.acting_player
        chosen = (our_policy if p == slot else opp_policy)(obs)
        actions.append((p, *chosen))
        obs = game.step(chosen)
        steps += 1

    winner = game.winner()
    turns = int(game.current["turn"]) if game.current else 0
    game.finish()
    res = "D" if winner < 0 else ("W" if winner == slot else "L")
    return res, bool(we_went_first), steps, turns, actions


def run_pair_shard(deck: str, arm_sub: str, base_sub: str, opponent: str,
                   start: int, count: int, seed_base: int,
                   pool_path: str | None, history_events: int) -> dict:
    """ペア pair_index = start..start+count-1 を回し、1ペア1レコードで返す。"""
    import torch
    torch.set_num_threads(1)

    from ptcg_rl.envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    assert hasattr(game_mod, "NEXT_SEED"), (
        "SDKに NEXT_SEED フックがありません。PTCG_SDK_DIR=engine_seeded/sdk を確認")

    arm_deck, arm_policy = _load_rulebase(deck, arm_sub)
    base_deck, base_policy = _load_rulebase(deck, base_sub)
    assert arm_deck == base_deck, "アームと基底のデッキが異なる（ペア前提が崩れる）"

    from ptcg_rl.eval.opponent_pool import load_any_opponent
    opp_deck, opp_policy = load_any_opponent(
        opponent, pool_path=pool_path, history_events=history_events)

    records = []
    for j in range(count):
        idx = start + j
        seed = seed_base + idx
        slot = idx % 2
        ra, fa, sa, ta, acts_a = _play_seeded(
            game_mod, arm_deck, arm_policy, opp_deck, opp_policy, seed, slot)
        rb, fb, sb, tb, acts_b = _play_seeded(
            game_mod, base_deck, base_policy, opp_deck, opp_policy, seed, slot)
        # 分岐検出: 最初に選択列が割れた决定番号（同一なら None）
        fd = None
        for k in range(min(len(acts_a), len(acts_b))):
            if acts_a[k] != acts_b[k]:
                fd = k
                break
        if fd is None and len(acts_a) != len(acts_b):
            fd = min(len(acts_a), len(acts_b))
        records.append({
            "i": idx, "seed": seed, "slot": slot,
            "a": ra, "b": rb, "fa": fa, "fb": fb,
            "sa": sa, "sb": sb, "ta": ta, "tb": tb,
            "div": fd is not None, "fd": fd,
            "na": len(acts_a), "nb": len(acts_b),
        })
    return {"opponent": opponent, "records": records}


def run_preflight(deck: str, arm_sub: str, base_sub: str, opponent: str,
                  seed: int, pool_path: str | None, history_events: int) -> dict:
    """決定論チェック: 同一シードのペアを (arm→base)×2 ＋ (base→arm)×1 実行し、
    行動列と勝敗が3回とも完全一致することを確認する（順序独立性も含む）。"""
    import torch
    torch.set_num_threads(1)
    from ptcg_rl.envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    assert hasattr(game_mod, "NEXT_SEED")

    arm_deck, arm_policy = _load_rulebase(deck, arm_sub)
    base_deck, base_policy = _load_rulebase(deck, base_sub)
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    opp_deck, opp_policy = load_any_opponent(
        opponent, pool_path=pool_path, history_events=history_events)

    def one(which: str):
        pol = arm_policy if which == "arm" else base_policy
        return _play_seeded(game_mod, arm_deck, pol, opp_deck, opp_policy,
                            seed, slot=0)

    a1, b1 = one("arm"), one("base")     # arm→base
    a2, b2 = one("arm"), one("base")     # 再実行
    b3, a3 = one("base"), one("arm")     # 順序反転
    ok_arm = (a1[0] == a2[0] == a3[0]) and (a1[4] == a2[4] == a3[4])
    ok_base = (b1[0] == b2[0] == b3[0]) and (b1[4] == b2[4] == b3[4])
    return {"seed": seed, "opponent": opponent,
            "arm_identical_3runs": ok_arm, "base_identical_3runs": ok_base,
            "arm_result": a1[0], "base_result": b1[0],
            "arm_steps": a1[2], "base_steps": b1[2],
            "pair_diverged": a1[4] != b1[4]}


# --------------------------------------------------------------------------
# 統計
# --------------------------------------------------------------------------
def mcnemar_exact(n01: int, n10: int) -> float:
    """不一致ペアの正確二項検定（両側）。n01+n10=0 なら p=1.0。"""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    if n > 500:  # 大標本は正確計算がオーバーフローするため正規近似(連続性補正付き)
        z = (abs(k - n / 2) - 0.5) / math.sqrt(n / 4)
        return math.erfc(z / math.sqrt(2))
    cdf = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * cdf)


def paired_stats(recs: list[dict]) -> dict:
    n = len(recs)
    wa = sum(1 for r in recs if r["a"] == "W")
    wb = sum(1 for r in recs if r["b"] == "W")
    n11 = sum(1 for r in recs if r["a"] == "W" and r["b"] == "W")
    n00 = sum(1 for r in recs if r["a"] != "W" and r["b"] != "W")
    n01 = sum(1 for r in recs if r["a"] == "W" and r["b"] != "W")  # アームのみ勝
    n10 = sum(1 for r in recs if r["a"] != "W" and r["b"] == "W")  # 基底のみ勝
    div = sum(1 for r in recs if r["div"])
    outcome_diff = sum(1 for r in recs if r["a"] != r["b"])
    # integrity: 勝敗が割れたのに行動列が同一（決定論の契約違反）
    violations = [r["i"] for r in recs if r["a"] != r["b"] and not r["div"]]
    diff = (n01 - n10) / n if n else 0.0
    se = (math.sqrt(max(n01 + n10 - (n01 - n10) ** 2 / n, 0.0)) / n) if n else 0.0
    z = (n01 - n10) / math.sqrt(n01 + n10) if (n01 + n10) else 0.0
    return {
        "pairs": n,
        "arm_wins": wa, "base_wins": wb,
        "arm_winrate": wa / n if n else 0.0,
        "base_winrate": wb / n if n else 0.0,
        "draws_arm": sum(1 for r in recs if r["a"] == "D"),
        "draws_base": sum(1 for r in recs if r["b"] == "D"),
        "table": {"both_win": n11, "both_lose": n00,
                  "arm_only_win": n01, "base_only_win": n10},
        "diff_pt": diff * 100,
        "diff_ci95_pt": [(diff - 1.96 * se) * 100, (diff + 1.96 * se) * 100],
        "mcnemar_z": z,
        "mcnemar_p_exact": mcnemar_exact(n01, n10),
        "diverged_pairs": div,
        "diverged_rate": div / n if n else 0.0,
        "outcome_diff_pairs": outcome_diff,
        "integrity_violations": violations,
    }


# --------------------------------------------------------------------------
# 親プロセス
# --------------------------------------------------------------------------
def resolve_opponents(spec: str, pool_path: str | None) -> list[str]:
    if spec.startswith("@"):
        from ptcg_rl.eval.opponent_pool import load_pool_set
        return load_pool_set(pool_path, spec[1:])
    return [o.strip() for o in spec.split(",") if o.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="シード固定ペア評価（McNemar）")
    ap.add_argument("--deck", default="HydrappleV31")
    ap.add_argument("--arm", required=True, help="アーム側 rulebase dir（decks/<deck>/ 相対）")
    ap.add_argument("--base", required=True, help="基底側 rulebase dir（decks/<deck>/ 相対）")
    ap.add_argument("--opponents", required=True, help="@v2 等のプール名 or カンマ区切り")
    ap.add_argument("--pairs", type=int, default=300, help="相手ごとのペア数")
    ap.add_argument("--seed-base", type=int, default=1000001)
    ap.add_argument("--pool", default=DEFAULT_POOL)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--shard-pairs", type=int, default=50)
    ap.add_argument("--history-events", type=int, default=96)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--preflight", action="store_true",
                    help="決定論チェックのみ（1ペア×3実行の完全一致確認）")
    args = ap.parse_args()
    t0 = time.time()

    # シード対応SDKへ切替（ワーカは環境変数を継承する）。ローカル専用・提出物混入禁止。
    os.environ.setdefault("PTCG_SDK_DIR", SEEDED_SDK)
    if "engine_seeded" not in os.environ["PTCG_SDK_DIR"]:
        print(f"[WARN] PTCG_SDK_DIR={os.environ['PTCG_SDK_DIR']} は seeded SDK ではない")

    opp_names = resolve_opponents(args.opponents, args.pool)

    if args.preflight:
        r = run_preflight(args.deck, args.arm, args.base, opp_names[0],
                          args.seed_base, args.pool, args.history_events)
        print(json.dumps(r, indent=1, ensure_ascii=False))
        ok = r["arm_identical_3runs"] and r["base_identical_3runs"]
        print("PREFLIGHT " + ("PASS" if ok else "FAIL"))
        sys.exit(0 if ok else 1)

    tasks = []
    for name in opp_names:
        s = 0
        while s < args.pairs:
            n = min(args.shard_pairs, args.pairs - s)
            tasks.append((name, s, n))
            s += n

    print(f"=== ペア評価: {args.arm} vs {args.base} ({args.deck}) ===")
    print(f"  相手: {len(opp_names)}体 {opp_names}")
    print(f"  ペア: {args.pairs}/相手 = 計 {args.pairs * len(opp_names)}ペア "
          f"({args.pairs * len(opp_names) * 2}試合)")
    print(f"  シード: {args.seed_base} + pair_index / 先後: slot = pair_index % 2")
    print(f"  並列: {args.workers}ワーカ / {len(tasks)}シャード\n")

    by_opp: dict[str, list[dict]] = {n: [] for n in opp_names}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_pair_shard, args.deck, args.arm, args.base,
                          name, s, n, args.seed_base, args.pool,
                          args.history_events): (name, s, n)
                for (name, s, n) in tasks}
        for fut in as_completed(futs):
            name, s, n = futs[fut]
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  [ERROR] {name} shard@{s} ({n}ペア): {e}")
                continue
            by_opp[r["opponent"]].extend(r["records"])
            done += 1
            d = sum(1 for x in r["records"] if x["a"] != x["b"])
            print(f"  [{done}/{len(tasks)}] {name} shard@{s} ({n}ペア) "
                  f"不一致{d}", flush=True)

    print()
    per_opponent = {}
    all_recs: list[dict] = []
    for name in opp_names:
        recs = sorted(by_opp[name], key=lambda r: r["i"])
        if not recs:
            continue
        st = paired_stats(recs)
        per_opponent[name] = st
        all_recs.extend(recs)
        print(f"  vs {name:<28} arm {st['arm_winrate']:6.2%} / base "
              f"{st['base_winrate']:6.2%}  Δ{st['diff_pt']:+.2f}pt  "
              f"不一致 {st['table']['arm_only_win']}/{st['table']['base_only_win']}  "
              f"p={st['mcnemar_p_exact']:.4f}  分岐率{st['diverged_rate']:.1%}")
        if st["integrity_violations"]:
            print(f"    [INTEGRITY FAIL] 勝敗が割れたのに行動同一: "
                  f"{st['integrity_violations'][:10]}")

    agg = paired_stats(all_recs)
    print("-" * 72)
    print(f"  統合 {agg['pairs']}ペア: arm {agg['arm_winrate']:6.2%} / base "
          f"{agg['base_winrate']:6.2%}  Δ{agg['diff_pt']:+.2f}pt "
          f"[{agg['diff_ci95_pt'][0]:+.2f},{agg['diff_ci95_pt'][1]:+.2f}] "
          f"z={agg['mcnemar_z']:+.2f} p={agg['mcnemar_p_exact']:.5f}")
    print(f"  不一致ペア: arm勝ち {agg['table']['arm_only_win']} / "
          f"base勝ち {agg['table']['base_only_win']} "
          f"(分岐ペア {agg['diverged_pairs']} / {agg['pairs']})")
    if agg["integrity_violations"]:
        print(f"  [INTEGRITY FAIL] {len(agg['integrity_violations'])}件 — 手法の欠陥")
    print(f"  所要 {time.time() - t0:.1f}秒")

    out = {
        "meta": {
            "deck": args.deck, "arm": args.arm, "base": args.base,
            "tag": args.tag, "opponents": opp_names,
            "pairs_per_opponent": args.pairs,
            "seed_base": args.seed_base,
            "seed_rule": "seed = seed_base + pair_index (相手ごとに0..N-1で共通)",
            "side_rule": "slot = pair_index % 2",
            "sdk": os.environ["PTCG_SDK_DIR"],
            "test": "McNemar exact (two-sided binomial on discordant pairs)",
            "pool": args.pool,
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 1),
            "workers": args.workers,
        },
        "per_opponent": per_opponent,
        "aggregate": agg,
        "pairs": all_recs,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False),
                                  encoding="utf-8")
        print(f"\n結果を保存: {args.out}")


if __name__ == "__main__":
    main()
