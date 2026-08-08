#!/usr/bin/env python
"""同一シードのペア対戦で「勝率以外」の行動指標を差分比較する。

勝率は結果の要約でしかなく、**何が変わったのか**は説明しない。ここでは
engine_seeded（NEXT_SEEDで決定論）を使い、アーム側と基底側に**完全に同じ試合**
（同じシード・同じ相手・同じ先後スロット）を戦わせ、試合ログから行動指標を
取り出してペア差を出す。同じ初期手札・同じ山順から始まるので、差分は
**方策の違いだけ**に由来する（引き運の差が相殺される）。

出す指標:
  結果系   … 勝敗・ターン数・自分/相手のサイド取得数・サイドレース差
  攻撃系   … 攻撃回数・攻撃/ターン・与ダメージ合計/平均・0ダメ攻撃率・被ダメージ
  盤面系   … 進化回数・エネ貼り回数・入れ替え回数・KO獲得/被KO
  資源系   … 1試合のカード使用枚数・ドロー枚数
  カード別 … カードIDごとの使用回数/試合（使用率が動いた札の特定）
  分岐     … 両者の行動列が最初に分かれたターン（＝方策差が出始める局面）

検定:
  勝敗はMcNemarの正確二項検定、連続量はペア差のブートストラップ（試合単位）。

使い方:
  PTCG_SDK_DIR=engine_seeded/sdk .venv/bin/python scripts/compare_behavior_paired.py \
      --deck HydrapplePal \
      --arm  ckpt:decks/HydrapplePal/models/lora_sweep/r16_lr0.003_default.pt \
      --base ckpt:decks/HydrappleV31/models/bc_soft_distill_v31.pt \
      --opponents @legacy9 --pairs 100 --workers 18 \
      --out results/behavior_lora_vs_base.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

SEEDED_SDK = str(_HERE / "engine_seeded" / "sdk")
DEFAULT_POOL = "configs/opponent_pool.yaml"

# 集計する連続量（キー: 表示名）
METRICS = {
    "turns": "ターン数",
    "prizes_taken": "自サイド取得",
    "prizes_given": "相手サイド取得",
    "prize_margin": "サイドレース差(自-相手)",
    "attacks": "攻撃回数",
    "attacks_per_turn": "攻撃/自ターン",
    "damage_dealt": "与ダメージ合計",
    "damage_per_attack": "攻撃あたり与ダメ",
    "zero_damage_rate": "0ダメ攻撃率",
    "damage_taken": "被ダメージ合計",
    "ko_dealt": "KO獲得",
    "ko_taken": "被KO",
    "evolves": "進化回数",
    "energy_attached": "エネ貼り回数",
    "switches": "入れ替え回数",
    "cards_played": "カード使用枚数",
    "draws": "ドロー枚数",
    "first_divergence_turn": "行動が分岐した最初のターン",
}


def _load_rulebase_module(rel: str):
    """`<deck>/<dir>` の rule_agent_*.py を独立インスタンスとして読む。

    ルールベースはモジュール全域変数で試合状態を持つので、同一プロセスで2体
    使うときは**別モジュールとして読み直す**こと（同じモジュールを共有すると
    互いの pre_turn_log を踏み合う）。
    """
    import importlib.util
    rb = _HERE / "decks" / rel
    cands = sorted(rb.glob("rule_agent_*.py"))
    if not cands:
        raise FileNotFoundError(f"{rb}/rule_agent_*.py が無い")
    old = os.getcwd()
    os.chdir(rb)          # rule_agent は cwd の deck.csv を読む
    try:
        name = f"_rb_behav_{rel.replace('/', '_')}_{id(cands)}"
        s = importlib.util.spec_from_file_location(name, cands[0])
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
    finally:
        os.chdir(old)
    return mod


def _load_policy(spec: str, deck: str, history_events: int):
    """`ckpt:<path>` / `rb:<deck>/<dir>` / `res:<path>@<deck>/<dir>` から
    (deck_ids, policy) を作る。`res:` は残差蒸留（教師同梱NN）。"""
    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()

    deck_ids = [int(x) for x in
                (_HERE / "decks" / deck / "deck.csv").read_text().split()][:60]
    if spec.startswith("res:"):
        from ptcg_rl.soft_distill_v3.model import (SoftDistillPolicy,
                                                   load_checkpoint)
        ckpt_path, _, rb_rel = spec[4:].partition("@")
        if not rb_rel:
            raise ValueError("res: は <ckpt>@<deck>/<rulebase_dir> の形で書くこと")
        net, _ = load_checkpoint(ckpt_path, "cpu")
        return deck_ids, SoftDistillPolicy(
            net, device="cpu", history_events=history_events,
            teacher=_load_rulebase_module(rb_rel))
    if spec.startswith("ckpt:"):
        from ptcg_rl.soft_distill_v3.model import (SoftDistillPolicy,
                                                   load_checkpoint)
        net, _ = load_checkpoint(spec[5:], "cpu")
        return deck_ids, SoftDistillPolicy(net, device="cpu",
                                           history_events=history_events)
    if spec.startswith("rb:"):
        return deck_ids, _load_rulebase_module(spec[3:]).agent
    raise ValueError(f"未知のspec: {spec}（ckpt: / rb: / res: で始めること）")


def _play_and_measure(game_mod, our_deck, our_policy, opp_deck, opp_policy,
                      seed: int, slot: int, max_steps: int = 20000) -> dict:
    """1試合を打ち切り、我々(slot側)視点の行動指標を返す。"""
    from cg.api import AreaType, LogType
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

    me = slot
    m = defaultdict(float)
    card_plays: dict[int, int] = defaultdict(int)
    attack_damage: list[int] = []   # 攻撃ごとの与ダメージ
    pending_attack = False
    my_turns = 0
    last_turn_owner = None
    actions: list[tuple] = []
    steps = 0
    # 場のポケモンを serial で追跡してKOを数える。MOVE_CARD の
    # ACTIVE/BENCH→DISCARD は**進化スタックの各段が別イベントで出る**ため、
    # そのまま数えると2進化1体で3KOに膨れる（実測で確認済み）。
    on_field: list[set[int]] = [set(), set()]

    def field_serials(state: dict, player: int) -> set[int]:
        p = (state.get("players") or [{}, {}])[player]
        out = set()
        for slot_list in ("active", "bench"):
            for mon in (p.get(slot_list) or []):
                if mon:
                    out.add(int(mon.get("serial", -1)))
        return out

    while not game.is_terminal() and steps < max_steps:
        cur = game.current or {}
        turn_now = int(cur.get("turn", 0))
        for lg in (obs.get("logs") or []):
            t = int(lg.get("type", -1))
            p = lg.get("playerIndex")
            p = int(p) if p is not None else -1
            if t == LogType.TURN_START:
                if p == me:
                    my_turns += 1
                last_turn_owner = p
                pending_attack = False
            elif t == LogType.ATTACK and p == me:
                m["attacks"] += 1
                attack_damage.append(0)
                pending_attack = True
            elif t == LogType.ATTACK and p != me:
                pending_attack = False
            elif t == LogType.HP_CHANGE:
                # value は負＝HP減少。putDamageCounter=False は攻撃の直接ダメージ、
                # True はダメカン設置（ファントムダイブ等）。**どちらも実ダメージ**。
                dmg = -int(lg.get("value", 0) or 0)
                if dmg <= 0:
                    continue          # 回復・ダメカン除去は数えない
                if p == 1 - me:       # 相手のポケモンが受けた＝与ダメージ
                    m["damage_dealt"] += dmg
                    if pending_attack and attack_damage:
                        attack_damage[-1] += dmg
                elif p == me:
                    m["damage_taken"] += dmg
            elif t == LogType.EVOLVE and p == me:
                m["evolves"] += 1
            elif t == LogType.ATTACH and p == me:
                m["energy_attached"] += 1
            elif t == LogType.SWITCH and p == me:
                m["switches"] += 1
            elif t == LogType.DRAW and p == me:
                m["draws"] += 1
            elif t == LogType.PLAY and p == me:
                m["cards_played"] += 1
                card_plays[int(lg.get("cardId", 0) or 0)] += 1
            elif t == LogType.MOVE_CARD:
                fa, ta = int(lg.get("fromArea", -1)), int(lg.get("toArea", -1))
                if fa == AreaType.PRIZE and ta == AreaType.HAND:
                    m["prizes_taken" if p == me else "prizes_given"] += 1

        # 盤面差分でKOを数える（スタック多重計上を避ける）
        for player in (0, 1):
            now = field_serials(cur, player)
            if on_field[player]:
                gone = len(on_field[player] - now)
                if gone:
                    m["ko_taken" if player == me else "ko_dealt"] += gone
            on_field[player] = now

        if obs.get("select") is None:
            obs = game.step([])
            steps += 1
            continue
        p = game.acting_player
        chosen = (our_policy if p == slot else opp_policy)(obs)
        actions.append((p, turn_now, *chosen))
        obs = game.step(chosen)
        steps += 1

    winner = game.winner()
    turns = int(game.current["turn"]) if game.current else 0
    game.finish()

    m["turns"] = turns
    m["prize_margin"] = m["prizes_taken"] - m["prizes_given"]
    m["attacks_per_turn"] = m["attacks"] / max(1, my_turns)
    m["damage_per_attack"] = (sum(attack_damage) / len(attack_damage)
                              if attack_damage else 0.0)
    m["zero_damage_rate"] = (sum(1 for d in attack_damage if d == 0)
                             / len(attack_damage) if attack_damage else 0.0)
    return {
        "result": "D" if winner < 0 else ("W" if winner == slot else "L"),
        "metrics": dict(m),
        "card_plays": dict(card_plays),
        "actions": actions,
    }


def run_shard(deck: str, arm: str, base: str, opponent: str, start: int,
              count: int, seed_base: int, pool_path: str,
              history_events: int) -> list[dict]:
    os.environ["PTCG_SDK_DIR"] = SEEDED_SDK
    # 1ワーカ = 1コア。既定のままだとワーカごとにtorchが全コア分のスレッドを
    # 立て、18ワーカ×32スレッドでコア数を1桁超過して総スループットが崩壊する
    # （実測: load average 271 / 32コアで55分間1シャードも完了しなかった）。
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    import torch
    torch.set_num_threads(1)

    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    _, game_mod = sdk_adapter.load_sdk()
    if not hasattr(game_mod, "NEXT_SEED"):
        raise RuntimeError("seeded SDKではありません（PTCG_SDK_DIRを確認）")

    arm_deck, arm_pol = _load_policy(arm, deck, history_events)
    base_deck, base_pol = _load_policy(base, deck, history_events)
    opp_deck, opp_pol = load_any_opponent(opponent, pool_path=pool_path,
                                          history_events=history_events)
    out = []
    for idx in range(start, start + count):
        seed, slot = seed_base + idx, idx % 2
        a = _play_and_measure(game_mod, arm_deck, arm_pol, opp_deck, opp_pol,
                              seed, slot)
        b = _play_and_measure(game_mod, base_deck, base_pol, opp_deck, opp_pol,
                              seed, slot)
        # 行動列が最初に分かれたターン（同一シードなので比較が意味を持つ）
        div = None
        for x, y in zip(a["actions"], b["actions"]):
            if x != y:
                div = x[1]
                break
        n = min(len(a["actions"]), len(b["actions"]))
        if div is None and len(a["actions"]) != len(b["actions"]):
            div = (a["actions"][n - 1][1] if n else 0)
        a["metrics"]["first_divergence_turn"] = float(div) if div is not None else float("nan")
        b["metrics"]["first_divergence_turn"] = float(div) if div is not None else float("nan")
        out.append({
            "i": idx, "seed": seed, "slot": slot, "opponent": opponent,
            "identical": div is None,
            "arm": {"result": a["result"], "metrics": a["metrics"],
                    "card_plays": a["card_plays"]},
            "base": {"result": b["result"], "metrics": b["metrics"],
                     "card_plays": b["card_plays"]},
        })
    return out


def mcnemar_exact(n01: int, n10: int) -> float:
    from math import comb
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def paired_bootstrap(diffs: list[float], n_boot: int = 5000,
                     seed: int = 0) -> tuple[float, float, float]:
    import numpy as np
    arr = np.asarray([d for d in diffs if not math.isnan(d)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, (n_boot, arr.size))].mean(axis=1)
    return (float(arr.mean()), float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deck", default="HydrapplePal")
    ap.add_argument("--arm", required=True, help="ckpt:<path> か rb:<deck>/<dir>")
    ap.add_argument("--base", required=True)
    ap.add_argument("--opponents", required=True, help="@legacy9 等 or カンマ区切り")
    ap.add_argument("--pairs", type=int, default=100, help="相手ごとのペア数")
    ap.add_argument("--seed-base", type=int, default=1000001)
    ap.add_argument("--pool", default=DEFAULT_POOL)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--shard-pairs", type=int, default=25)
    ap.add_argument("--history-events", type=int, default=96)
    ap.add_argument("--top-cards", type=int, default=25)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    os.environ["PTCG_SDK_DIR"] = SEEDED_SDK
    from ptcg_rl.eval.opponent_pool import load_pool_set

    names = []
    for tok in args.opponents.split(","):
        tok = tok.strip()
        if tok.startswith("@"):
            names.extend(load_pool_set(args.pool, tok[1:]))
        elif tok:
            names.append(tok)

    tasks = [(name, s, min(args.shard_pairs, args.pairs - s))
             for name in names
             for s in range(0, args.pairs, args.shard_pairs)]
    print(f"[behav] arm={args.arm}\n[behav] base={args.base}")
    print(f"[behav] deck={args.deck} 相手{len(names)}体 × {args.pairs}ペア "
          f"= {len(names) * args.pairs}ペア(= {2 * len(names) * args.pairs}試合)")

    recs: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_shard, args.deck, args.arm, args.base, name, s,
                          n, args.seed_base, args.pool, args.history_events):
                (name, s) for name, s, n in tasks}
        done = 0
        for fut in as_completed(futs):
            name, s = futs[fut]
            try:
                recs.extend(fut.result())
            except Exception as e:      # noqa: BLE001
                print(f"  [ERROR] {name}@{s}: {e}")
            done += 1
            print(f"  [{done}/{len(tasks)}] {name}@{s} 完了 "
                  f"(累計{len(recs)}ペア)", flush=True)

    if not recs:
        raise SystemExit("結果が空です")

    # --- 勝敗（McNemar） ---
    n01 = sum(1 for r in recs if r["arm"]["result"] == "W"
              and r["base"]["result"] != "W")
    n10 = sum(1 for r in recs if r["base"]["result"] == "W"
              and r["arm"]["result"] != "W")
    n = len(recs)
    arm_wr = sum(1 for r in recs if r["arm"]["result"] == "W") / n
    base_wr = sum(1 for r in recs if r["base"]["result"] == "W") / n
    p = mcnemar_exact(n01, n10)
    identical = sum(1 for r in recs if r["identical"])

    print(f"\n===== ペア {n} 件（同一シード・同一相手・同一スロット） =====")
    print(f"完全同一試合: {identical} ({100 * identical / n:.1f}%)"
          "  ← 方策差が一切出なかったペア")
    print(f"勝率: アーム {arm_wr:.1%} / 基底 {base_wr:.1%} "
          f"→ Δ{arm_wr - base_wr:+.1%}  (n01={n01} n10={n10} McNemar p={p:.2e})")

    # --- 連続量のペア差 ---
    print(f"\n{'指標':<24}{'アーム':>10}{'基底':>10}{'ペア差':>10}   95%CI")
    print("-" * 76)
    metric_rows = {}
    for key, label in METRICS.items():
        # 記録が無い＝その試合で0回。NaN扱いにすると arm と base で分母がずれ、
        # 平均とペア差が食い違う（分岐ターンだけは「未定義」があり得るのでNaN可）。
        miss = float("nan") if key == "first_divergence_turn" else 0.0
        a = [r["arm"]["metrics"].get(key, miss) for r in recs]
        b = [r["base"]["metrics"].get(key, miss) for r in recs]
        diffs = [x - y for x, y in zip(a, b)]
        mean, lo, hi = paired_bootstrap(diffs)
        am = sum(v for v in a if not math.isnan(v)) / max(
            1, sum(1 for v in a if not math.isnan(v)))
        bm = sum(v for v in b if not math.isnan(v)) / max(
            1, sum(1 for v in b if not math.isnan(v)))
        sig = "*" if (lo > 0 or hi < 0) else " "
        metric_rows[key] = {"arm": am, "base": bm, "diff": mean, "ci": [lo, hi],
                            "significant": bool(lo > 0 or hi < 0)}
        print(f"{label:<24}{am:>10.2f}{bm:>10.2f}{mean:>+10.3f}{sig}  "
              f"[{lo:+.3f}, {hi:+.3f}]")

    # --- カード別使用率 ---
    from ptcg_rl.data.kaggle_episodes import load_card_names
    try:
        names_map = load_card_names(_HERE / "data" / "raw" / "JP_Card_Data.csv")
    except Exception:      # noqa: BLE001
        names_map = {}
    card_diffs: dict[int, list[float]] = defaultdict(list)
    for r in recs:
        keys = set(r["arm"]["card_plays"]) | set(r["base"]["card_plays"])
        for cid in keys:
            card_diffs[cid].append(
                r["arm"]["card_plays"].get(cid, 0)
                - r["base"]["card_plays"].get(cid, 0))
    card_rows = []
    for cid, ds in card_diffs.items():
        # 使わなかった試合も0として数えるため全ペアで平均する
        full = ds + [0.0] * (n - len(ds))
        mean, lo, hi = paired_bootstrap(full, n_boot=2000)
        arm_rate = sum(r["arm"]["card_plays"].get(cid, 0) for r in recs) / n
        base_rate = sum(r["base"]["card_plays"].get(cid, 0) for r in recs) / n
        card_rows.append({"card_id": cid, "name": names_map.get(cid, "?"),
                          "arm_per_game": arm_rate, "base_per_game": base_rate,
                          "diff": mean, "ci": [lo, hi],
                          "significant": bool(lo > 0 or hi < 0)})
    card_rows.sort(key=lambda x: -abs(x["diff"]))
    print(f"\n===== カード使用回数/試合（差の大きい順 上位{args.top_cards}） =====")
    print(f"{'カード':<26}{'アーム':>8}{'基底':>8}{'差':>9}   95%CI")
    print("-" * 74)
    for row in card_rows[:args.top_cards]:
        sig = "*" if row["significant"] else " "
        print(f"{row['name'][:24]:<26}{row['arm_per_game']:>8.2f}"
              f"{row['base_per_game']:>8.2f}{row['diff']:>+9.3f}{sig}  "
              f"[{row['ci'][0]:+.3f}, {row['ci'][1]:+.3f}]")

    # --- 相手別の勝敗内訳 ---
    print("\n===== 相手別 =====")
    by_opp = defaultdict(lambda: {"n": 0, "arm": 0, "base": 0, "same": 0})
    for r in recs:
        row = by_opp[r["opponent"]]
        row["n"] += 1
        row["arm"] += int(r["arm"]["result"] == "W")
        row["base"] += int(r["base"]["result"] == "W")
        row["same"] += int(r["identical"])
    for name in sorted(by_opp, key=lambda k: -(by_opp[k]["arm"] - by_opp[k]["base"])):
        row = by_opp[name]
        print(f"  {name:<24} n={row['n']:<5} アーム{row['arm'] / row['n']:>6.1%} "
              f"基底{row['base'] / row['n']:>6.1%} "
              f"Δ{(row['arm'] - row['base']) / row['n']:>+6.1%} "
              f"同一試合{row['same'] / row['n']:>5.1%}")

    out = args.out or "results/behavior_paired.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({
        "arm": args.arm, "base": args.base, "deck": args.deck,
        "pairs": n, "seed_base": args.seed_base,
        "identical_rate": identical / n,
        "winrate": {"arm": arm_wr, "base": base_wr, "n01": n01, "n10": n10,
                    "mcnemar_p": p},
        "metrics": metric_rows,
        "cards": card_rows,
        "by_opponent": {k: dict(v) for k, v in by_opp.items()},
    }, ensure_ascii=False, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
