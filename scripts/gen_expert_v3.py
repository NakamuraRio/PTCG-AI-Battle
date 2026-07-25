#!/usr/bin/env python
"""ルールベースを教師に human_replay_v1 スキーマ(v3)の教師シャードを生成する。

gen_expert_data.py（旧形式 option_*キー・履歴なし）の v3 版。cg エンジン上で
rule-base を 4種サンプル相手＋ミラーに当て、自分側の select 決定を
episode_convert.py / soft_ppo と同一の v3 エンコード（HistoryTracker +
encode_observation_v3）でサンプル化し、data/human_replay/<deck>_rule/ に
{"schema": "human_replay_v1", "samples": [...]} 形式で保存する。
生成物はそのまま scripts/train_human_bc.py（load_human_samples）に食わせられる。

設計上の必須事項:
  - サンプルのキー集合は convert_episode()（人間リプレイshardの一次情報）と
    完全一致させる: encode_observation_v3 の全キー + selected/value/game_id/
    opponent/side/turn/decision_index/team/won/deck_fp/opponent_deck_fp。
    PPO収集専用の特権キー opp_hand_ids は入れない。
  - HistoryTracker は試合ごとに生成し、自分の決定時 obs だけを observe する
    （soft_ppo._act / convert_episode と同一。ライブ推論時と同じ履歴になる）。
  - v3 に STOP トークンは無い（旧 expert_gen._augment_label は移植しない）。
    パスは selected=[] のまま学習対象（count=0 を学習する）。
  - rule-base はモジュールグローバル状態を持つため、ε置換時も含め自分側の
    決定ごとに必ず agent(obs) を呼ぶ（ラベル取得 + 内部ログ追従）。
    ミラー戦は独立2インスタンス（expert_gen.load_rulebase の instance 引数）。
  - PTCGGame はループ中 select=None を経由しないため、サンプル相手の
    グローバル状態は毎試合 policy.reset() で明示リセットする（soft_ppo と同じ）。

使い方:
  # 配線確認（小規模）
  python scripts/gen_expert_v3.py --deck Dragapult --games 50

  # 本番: 4種+ミラーへ均等・ε=0.15 ロールイン
  python scripts/gen_expert_v3.py --deck Dragapult --games 3000
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

MIRROR = "mirror"
TEAM_NAME = "rulebase"


def _random_choice(sel: dict, rng: random.Random) -> list[int]:
    """合法手から一様ランダムに選ぶ（ε探索ロールイン用・expert_genと同じ）。"""
    n = len(sel["option"])
    if n == 0:
        return []
    k = min(rng.randint(int(sel["minCount"]), int(sel["maxCount"])), n)
    return rng.sample(range(n), k) if k > 0 else []


def _rollout(
    our_agent,
    opp_policy,
    deck_our: list[int],
    deck_opp: list[int],
    our_side: int,
    epsilon: float,
    rng: random.Random,
    game_id: int,
    opp_name: str,
    deck_fp: str,
    opp_deck_fp: str,
    history_events: int = 96,
    max_steps: int = 20000,
) -> tuple[list[dict], int]:
    """1ゲーム回し、自分側の各決定を v3 サンプル化して (samples, winner) を返す。

    ラベルは常に rule-base の手。実行手のみ確率 ε で一様ランダムに置換し、
    状態分布を多様化する（covariate shift 対策・DAgger と同じ発想）。
    value/won は終端確定後に全サンプルへ書き戻す。
    """
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.soft_distill_v3.features import (HistoryTracker,
                                                  encode_observation_v3)

    deck0 = deck_our if our_side == 0 else deck_opp
    deck1 = deck_opp if our_side == 0 else deck_our
    # サンプル相手はモジュールグローバル状態を持つ。select=None を経由しない
    # ループのため、開始前に明示リセットする（rule_based_opponents の契約）。
    opp_reset = getattr(opp_policy, "reset", None)
    if callable(opp_reset):
        opp_reset()

    game = PTCGGame(deck0, deck1)
    obs = game.reset()
    tracker = HistoryTracker(max_events=history_events)
    pending: list[dict] = []
    decision_index = 0
    steps = 0
    while not game.is_terminal() and steps < max_steps:
        sel = obs.get("select")
        if sel is None:
            obs = game.step([])
            steps += 1
            continue
        if game.acting_player == our_side:
            # rule-base を必ず呼ぶ（ラベル取得 + 内部ログ追従）
            label = [int(a) for a in our_agent(obs)]
            history = tracker.observe(obs)
            encoded = encode_observation_v3(obs, history)
            n = len(encoded["candidate_type_ids"])
            if any(not 0 <= a < n for a in label):
                raise ValueError(
                    f"game{game_id}: rule-base の選択 {label} が"
                    f"候補数 {n} の範囲外"
                )
            pending.append({
                **encoded,
                "selected": label,
                "value": 0.0,          # 終端確定後に書き戻す
                "game_id": int(game_id),
                "opponent": opp_name,
                "side": int(our_side),
                "turn": int(obs["current"].get("turn", 0)),
                "decision_index": decision_index,
                # 人間リプレイ互換 provenance
                "team": TEAM_NAME,
                "won": False,          # 終端確定後に書き戻す
                "deck_fp": deck_fp,
                "opponent_deck_fp": opp_deck_fp,
            })
            decision_index += 1
            # 実行手: 確率 ε で一様ランダム、それ以外は教師手
            executed = (_random_choice(sel, rng)
                        if rng.random() < epsilon else label)
            obs = game.step(executed)
        else:
            obs = game.step(opp_policy(obs))
        steps += 1

    winner = game.winner()
    game.finish()
    won = winner == our_side
    reward = 0.0 if winner < 0 else (1.0 if won else -1.0)
    for s in pending:
        s["value"] = float(reward)
        s["won"] = bool(won)
    return pending, winner


def generate(
    deck: str,
    n_games: int,
    epsilon: float,
    out_dir: Path,
    seed: int,
    shard_size: int,
    history_events: int = 96,
) -> None:
    """教師データを生成して human_replay_v1 shard + manifest.json に保存する。"""
    from ptcg_rl.data.episode_convert import SCHEMA_VERSION_HUMAN
    from ptcg_rl.data.expert_gen import load_rulebase
    from ptcg_rl.data.kaggle_episodes import deck_fingerprint
    from ptcg_rl.eval.rule_based_opponents import load_all_opponents

    existing = sorted(out_dir.glob("shard_*.pt")) if out_dir.exists() else []
    if existing:
        raise FileExistsError(
            f"{out_dir} に既存shardがあります。上書き事故防止のため、"
            "削除するか --out を変えてください。"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    deck_our, our_agent = load_rulebase(deck, instance="a")
    deck_fp = deck_fingerprint(tuple(sorted(deck_our)))

    # 相手 = サンプル4種 + ミラー（独立モジュールインスタンス）
    opp_table = dict(load_all_opponents())
    opp_table[MIRROR] = load_rulebase(deck, instance="b")
    opp_names = list(opp_table)
    opp_fps = {
        name: deck_fingerprint(tuple(sorted(d)))
        for name, (d, _) in opp_table.items()
    }

    print(f"=== {deck} rule-base → human_replay_v1(v3) 教師データ生成 ===",
          flush=True)
    print(f"  games={n_games} ε={epsilon} seed={seed} "
          f"shard_size={shard_size} 相手={opp_names}", flush=True)
    print(f"  出力: {out_dir}", flush=True)

    import torch

    buffer: list[dict] = []
    shard_index = 0
    total_samples = 0
    won_samples = 0
    results = {n: {"wins": 0, "losses": 0, "draws": 0, "samples": 0}
               for n in opp_names}

    def flush() -> None:
        nonlocal buffer, shard_index, total_samples
        if not buffer:
            return
        path = out_dir / f"shard_{shard_index:04d}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save({"schema": SCHEMA_VERSION_HUMAN, "samples": buffer}, tmp)
        os.replace(tmp, path)
        print(f"[gen-v3] shard {path} samples={len(buffer)}", flush=True)
        total_samples += len(buffer)
        shard_index += 1
        buffer = []

    t0 = time.time()
    for g in range(n_games):
        name = opp_names[g % len(opp_names)]
        deck_opp, opp_policy = opp_table[name]
        our_side = g % 2  # 先攻/後攻を交互に
        samples, winner = _rollout(
            our_agent, opp_policy, deck_our, deck_opp, our_side,
            epsilon, rng, game_id=g, opp_name=name,
            deck_fp=deck_fp, opp_deck_fp=opp_fps[name],
            history_events=history_events,
        )
        r = results[name]
        r["samples"] += len(samples)
        if winner < 0:
            r["draws"] += 1
        elif winner == our_side:
            r["wins"] += 1
            won_samples += len(samples)
        else:
            r["losses"] += 1
        buffer.extend(samples)
        if len(buffer) >= shard_size:
            flush()
        if (g + 1) % 50 == 0:
            done = total_samples + len(buffer)
            print(f"[gen-v3] 進捗 {g + 1}/{n_games} ゲーム "
                  f"累計 {done} サンプル ({time.time() - t0:.0f}s)", flush=True)
    flush()

    win_total = sum(r["wins"] for r in results.values())
    game_total = sum(r["wins"] + r["losses"] + r["draws"]
                     for r in results.values())
    print("-" * 60, flush=True)
    for name, r in results.items():
        n_g = r["wins"] + r["losses"] + r["draws"]
        wr = r["wins"] / n_g if n_g else 0.0
        print(f"  vs {name:<16} 勝率 {wr:6.1%} "
              f"({r['wins']}W {r['losses']}L {r['draws']}D) "
              f"samples={r['samples']}", flush=True)
    print(f"  総合勝率 {win_total / max(game_total, 1):.1%} / "
          f"総サンプル {total_samples} / "
          f"勝者側サンプル比 {won_samples / max(total_samples, 1):.1%} / "
          f"所要 {time.time() - t0:.0f}s", flush=True)

    manifest = {
        "schema": SCHEMA_VERSION_HUMAN,
        "generator": "scripts/gen_expert_v3.py",
        "deck": deck,
        "team": TEAM_NAME,
        "games": n_games,
        "epsilon": epsilon,
        "seed": seed,
        "opponents": opp_names,
        "results": results,
        "samples": total_samples,
        "won_samples": won_samples,
        "shards": shard_index,
        "history_events": history_events,
        "deck_fp": deck_fp,
    }
    manifest_path = out_dir / "manifest.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(tmp, manifest_path)
    print(f"  manifest: {manifest_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="rule-base教師のv3(human_replay_v1)データ生成"
    )
    ap.add_argument("--deck", default="Dragapult",
                    help="デッキ名 (decks/<deck>/rulebase/ を使用)")
    ap.add_argument("--games", type=int, default=3000,
                    help="総ゲーム数（4種+ミラーで均等割り・先後交互）")
    ap.add_argument("--epsilon", type=float, default=0.15,
                    help="実行手をランダム合法手に置換する探索ロールイン率")
    ap.add_argument("--out", default=None,
                    help="出力ディレクトリ（既定 data/human_replay/<deck小文字>_rule）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-size", type=int, default=20000)
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else (
        _HERE / "data" / "human_replay" / f"{args.deck.lower()}_rule"
    )
    generate(
        deck=args.deck, n_games=args.games, epsilon=args.epsilon,
        out_dir=out_dir, seed=args.seed, shard_size=args.shard_size,
    )


if __name__ == "__main__":
    main()
