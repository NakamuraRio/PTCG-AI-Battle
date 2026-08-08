#!/usr/bin/env python
"""ルールベース複製NNの忠実度ゲート（L1）。

測るのは2種類で、**2つ目が本質**:

  offline … 教師が作ったホールドアウト状態での一致率。学習が回ったかの確認。
  onpolicy… 生徒が自分で打った局面で「同じ状態を教師に見せたら何を選ぶか」と
            比べた一致率。ここが下がる＝共変量シフトで教師から離れており、
            offline がいくら高くても勝率は再現しない。

一致の定義も2段階に分ける:
  strict … 選択インデックス集合が完全一致
  equiv  … 同値行動グループ（同じカードのコピー等）で一致。**こちらが本命**。
           手札の2枚目のハイパーボールを選んでも「違う手」ではない。

使い方:
  python scripts/measure_clone_fidelity.py --deck HydrappleV31 \
      --ckpt decks/HydrappleV31/models/bc_soft_distill_v31.pt \
      --rulebase-dir rulebase --pool configs/opponent_pool.yaml \
      --opponents @legacy9 --holdout-games 300 --onpolicy-games 90
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

# 決定文脈の内訳表示用（未知IDはそのまま数値で出す）
CTX_NAME = {0: "NONE", 8: "DISCARD", 13: "DAMAGE_COUNTER",
            14: "DAMAGE_COUNTER_ANY", 16: "REMOVE_SPECIAL_CONDITION"}


def _equiv_key(sample: dict, idx_list: list[int]) -> tuple:
    """選択を同値グループの多重集合へ落とす。"""
    equiv = sample["equiv_ids"]
    return tuple(sorted(int(equiv[i]) for i in idx_list))


def _agg_row() -> dict:
    return {"n": 0, "strict": 0, "equiv": 0, "count_ok": 0}


def _update(agg: dict, key, strict: bool, equiv: bool, count_ok: bool) -> None:
    row = agg[key]
    row["n"] += 1
    row["strict"] += int(strict)
    row["equiv"] += int(equiv)
    row["count_ok"] += int(count_ok)


def _rate(row: dict, field: str) -> float:
    return 100.0 * row[field] / row["n"] if row["n"] else 0.0


def _predict(net, samples: list[dict], device: str, batch_size: int) -> list[list[int]]:
    """生徒の選択（count head × 非復元top-k）をサンプルごとに返す。"""
    import torch
    from ptcg_rl.soft_distill_v3.model import collate_v3
    from ptcg_rl.soft_distill_v3 import features as V3

    out: list[list[int]] = []
    neg = -1e9
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start:start + batch_size]
            batch = collate_v3(chunk, device)
            logits, count_logits, _ = net(batch)
            for i, sample in enumerate(chunk):
                n = len(sample["candidate_type_ids"])
                lo = max(0, int(sample["min_count"]))
                hi = min(int(sample["max_count"]), n, V3.MAX_SELECT_COUNT)
                mask = torch.zeros_like(count_logits[i], dtype=torch.bool)
                mask[lo:hi + 1] = True
                k = int(count_logits[i].masked_fill(~mask, neg).argmax().item())
                if k <= 0:
                    out.append([])
                    continue
                out.append(
                    logits[i, :n].topk(k=k, largest=True, sorted=True)
                    .indices.tolist()
                )
    return out


def _score(samples: list[dict], preds: list[list[int]]) -> dict:
    """一致率を全体／文脈別／候補数別に集計する。"""
    overall = collections.defaultdict(_agg_row)
    by_ctx = collections.defaultdict(_agg_row)
    by_ncand = collections.defaultdict(_agg_row)
    by_turn = collections.defaultdict(_agg_row)
    for sample, pred in zip(samples, preds):
        truth = list(sample["selected"])
        strict = sorted(pred) == sorted(truth)
        equiv = _equiv_key(sample, pred) == _equiv_key(sample, truth)
        count_ok = len(pred) == len(truth)
        ctx_ids = sample["candidate_context_ids"]
        ctx = int(ctx_ids[truth[0]]) if truth else int(ctx_ids[0]) if len(ctx_ids) else -1
        n = len(sample["candidate_type_ids"])
        bucket = "1" if n <= 1 else "2-4" if n <= 4 else "5-9" if n <= 9 else "10+"
        turn = int(sample.get("turn", 0))
        tb = "T1-3" if turn <= 3 else "T4-8" if turn <= 8 else "T9+"
        _update(overall, "all", strict, equiv, count_ok)
        _update(by_ctx, CTX_NAME.get(ctx, str(ctx)), strict, equiv, count_ok)
        _update(by_ncand, bucket, strict, equiv, count_ok)
        _update(by_turn, tb, strict, equiv, count_ok)
    return {"overall": dict(overall), "by_context": dict(by_ctx),
            "by_n_candidates": dict(by_ncand), "by_turn": dict(by_turn)}


def _print_table(title: str, agg: dict) -> None:
    print(f"  {title}")
    for key in sorted(agg, key=lambda k: -agg[k]["n"]):
        row = agg[key]
        print(f"    {key:<24} n={row['n']:>6}  equiv={_rate(row,'equiv'):5.1f}%"
              f"  strict={_rate(row,'strict'):5.1f}%"
              f"  枚数={_rate(row,'count_ok'):5.1f}%")


def collect_onpolicy(
    deck: str, rulebase_dir: str, pool_path: str | None,
    opponents: list[str] | None, games: int, ckpt: str,
    device: str, history_events: int, seed: int,
) -> list[dict]:
    """生徒に打たせ、同じ局面での教師の答えを正解ラベルとして集める（DAgger形式）。"""
    import random

    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.soft_distill_v3.data import (_resolve_opponent_names,
                                              load_scored_rulebase)
    from ptcg_rl.soft_distill_v3.features import (HistoryTracker,
                                                  encode_observation_v3)
    from ptcg_rl.soft_distill_v3.model import SoftDistillPolicy, load_checkpoint

    names = _resolve_opponent_names(opponents, pool_path)
    our_deck, teacher = load_scored_rulebase(deck, "teacher", rulebase_dir)
    net, _ = load_checkpoint(ckpt, device)
    student = SoftDistillPolicy(net, device=device, history_events=history_events)

    table: dict[str, tuple] = {}
    for name in names:
        if pool_path:
            from ptcg_rl.eval.opponent_pool import load_any_opponent
            table[name] = load_any_opponent(
                name, pool_path=pool_path, history_events=history_events)
        else:
            from ptcg_rl.eval.rule_based_opponents import load_opponent
            table[name] = load_opponent(name)

    rng = random.Random(seed)
    samples: list[dict] = []
    game_samples: list[dict] = []
    for game_id in range(games):
        name = names[game_id % len(names)]
        opp_deck, opp_policy = table[name]
        if hasattr(opp_policy, "reset"):
            opp_policy.reset()
        student.reset()
        side = game_id % 2
        deck0 = our_deck if side == 0 else opp_deck
        deck1 = opp_deck if side == 0 else our_deck
        game = PTCGGame(deck0, deck1)
        obs = game.reset()
        tracker = HistoryTracker(max_events=history_events)
        steps = 0
        while not game.is_terminal() and steps < 20000:
            sel = obs.get("select")
            if sel is None:
                obs = game.step([])
                steps += 1
                continue
            if game.acting_player == side:
                history = tracker.observe(obs)
                # 教師を先に呼ぶ（教師側のログ簿記を実戦と同じ順序で進めるため）
                expert = list(teacher.agent(obs))
                encoded = encode_observation_v3(obs, history)
                encoded["selected"] = expert
                # スコアも保持する＝この収集物はそのままDAggerラウンドの
                # soft蒸留教師データになる（生徒の分布上で教師に注釈させる）。
                encoded["teacher_scores"] = np.asarray(
                    teacher.last_option_scores, dtype=np.float32)
                encoded["turn"] = int(obs["current"].get("turn", 0))
                encoded["opponent"] = name
                encoded["side"] = int(side)
                encoded["game_id"] = int(game_id)
                encoded["decision_index"] = len(game_samples)
                encoded["value"] = 0.0
                game_samples.append(encoded)
                obs = game.step(student(obs))
            else:
                obs = game.step(opp_policy(obs))
            steps += 1
        winner = game.winner()
        reward = 0.0 if winner < 0 else (1.0 if winner == side else -1.0)
        for sample in game_samples:
            sample["value"] = reward
        samples.extend(game_samples)
        game_samples = []
        game.finish()
        if (game_id + 1) % 20 == 0:
            print(f"[fidelity] onpolicy {game_id + 1}/{games} "
                  f"decisions={len(samples)}")
    return samples


def main() -> None:
    ap = argparse.ArgumentParser(description="ルールベース複製NNの忠実度")
    ap.add_argument("--deck", default="HydrappleV31")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rulebase-dir", default="rulebase")
    ap.add_argument("--pool", default=None)
    ap.add_argument("--opponents", default=None,
                    help="カンマ区切り。@legacy9 のような名前付き軸も可")
    ap.add_argument("--holdout-games", type=int, default=300,
                    help="教師分布側の検証に使う新規生成ゲーム数（0でスキップ）")
    ap.add_argument("--onpolicy-games", type=int, default=90,
                    help="生徒分布側の検証ゲーム数（0でスキップ）")
    ap.add_argument("--holdout-dir", default=None)
    ap.add_argument("--seed", type=int, default=20260807,
                    help="学習データ(seed=42)と必ず変えること")
    ap.add_argument("--history-events", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dagger-out", default=None,
                    help="on-policy収集をv3 shardとして保存する先ディレクトリ。"
                         "そのままDAggerラウンドの追加教師データに使える")
    args = ap.parse_args()

    import torch
    from ptcg_rl.soft_distill_v3.model import load_checkpoint

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    opponents = ([x.strip() for x in args.opponents.split(",") if x.strip()]
                 if args.opponents else None)
    net, _ = load_checkpoint(args.ckpt, device)
    report: dict = {"deck": args.deck, "ckpt": args.ckpt,
                    "rulebase_dir": args.rulebase_dir,
                    "opponents": opponents, "seed": args.seed}

    if args.holdout_games > 0:
        from ptcg_rl.soft_distill_v3.data import generate, load_samples
        out_dir = args.holdout_dir or (
            f"data/expert_soft_v3/{args.deck}_holdout")
        print(f"[fidelity] ホールドアウト生成 {args.holdout_games}戦 -> {out_dir}")
        generate(deck=args.deck, games=args.holdout_games, epsilon=0.05,
                 opponents=opponents, out_dir=out_dir, seed=args.seed,
                 history_events=args.history_events, overwrite=True,
                 rulebase_dir=args.rulebase_dir, pool_path=args.pool)
        samples = load_samples(f"{out_dir}/shard_*.pt")
        preds = _predict(net, samples, device, args.batch_size)
        report["offline"] = _score(samples, preds)
        print(f"\n[offline] 教師分布 n={len(samples)}")
        _print_table("全体", report["offline"]["overall"])
        _print_table("候補数別", report["offline"]["by_n_candidates"])
        _print_table("ターン帯別", report["offline"]["by_turn"])
        _print_table("文脈別", report["offline"]["by_context"])

    if args.onpolicy_games > 0:
        print(f"\n[fidelity] on-policy {args.onpolicy_games}戦")
        samples = collect_onpolicy(
            args.deck, args.rulebase_dir, args.pool, opponents,
            args.onpolicy_games, args.ckpt, device, args.history_events,
            args.seed + 1)
        if args.dagger_out:
            from ptcg_rl.soft_distill_v3.features import SCHEMA_VERSION
            out_dir = Path(args.dagger_out)
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / "shard_0000.pt"
            torch.save({"schema": SCHEMA_VERSION, "samples": samples}, path)
            print(f"[fidelity] DAgger教師データ {len(samples)}件 -> {path}")
        preds = _predict(net, samples, device, args.batch_size)
        report["onpolicy"] = _score(samples, preds)
        print(f"\n[onpolicy] 生徒分布 n={len(samples)}")
        _print_table("全体", report["onpolicy"]["overall"])
        _print_table("候補数別", report["onpolicy"]["by_n_candidates"])
        _print_table("ターン帯別", report["onpolicy"]["by_turn"])
        _print_table("文脈別", report["onpolicy"]["by_context"])

    off = report.get("offline", {}).get("overall", {}).get("all")
    on = report.get("onpolicy", {}).get("overall", {}).get("all")
    if off and on:
        gap = _rate(off, "equiv") - _rate(on, "equiv")
        print(f"\n[判定] equiv一致率 offline {_rate(off,'equiv'):.1f}% / "
              f"onpolicy {_rate(on,'equiv'):.1f}% / 乖離 {gap:+.1f}pt")
        print("  乖離が大きいほど共変量シフト＝DAggerラウンドの追加が効く")
        report["gap_equiv_pt"] = gap

    out = args.out or f"results/{args.deck.lower()}_clone_fidelity.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
