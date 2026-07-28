#!/usr/bin/env python
"""rule-base または ターン探索(S1) を教師に human_replay_v1 スキーマ(v3)の教師シャードを生成する。

gen_expert_data.py（旧形式 option_*キー・履歴なし）の v3 版。cg エンジン上で
教師方策を 4種サンプル相手＋ミラーに当て、自分側の select 決定を
episode_convert.py / soft_ppo と同一の v3 エンコード（HistoryTracker +
encode_observation_v3）でサンプル化し、data/human_replay/<deck>_*/ に
{"schema": "human_replay_v1", "samples": [...]} 形式で保存する。
生成物はそのまま scripts/train_human_bc.py（load_human_samples）に食わせられる。

教師モード（--teacher）:
  - rulebase（既定・従来互換）: decks/<deck>/rulebase の rule-base が教師。
    ラベルは常に rule-base 手、実行手のみ確率 ε で一様ランダム置換（DAgger式）。
  - turn-search: S1構成のターン探索（TurnSearchPolicy）が教師。
    構築は scripts/replay_turn_search.py と同一の eval_turn_search._build() 流用
    （leaf=rank / leaf-eval=turn-end / early_bc_turns / n_det / sims / time_budget）。
    ラベル＝探索の選択。探索自体が決定化サンプリング＋Dirichletノイズで確率的な
    ため ε置換は不要（既定 ε=0）。TurnSearchPolicy はゲーム毎に新インスタンス化
    （replay_turn_search.py と同じ）。team="turnsearch"。
    近似方策反復の2周目 = AlphaZero流 search distillation のデータ生成に使う。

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
  - --workers >1 でゲームをプロセス並列化（spawn・ワーカ毎に教師を1回構築、
    torch.set_num_threads(1)）。乱数はゲームIDから導出するため並列でも決定的
    だが、shard 内のサンプル順は完了順（学習時にシャッフルされるため無害）。

使い方:
  # 配線確認（小規模・従来 rule-base 教師）
  python scripts/gen_expert_v3.py --deck Dragapult --games 50

  # 従来本番: 4種+ミラーへ均等・ε=0.15 ロールイン
  python scripts/gen_expert_v3.py --deck Dragapult --games 3000

  # 探索教師（S1構成・repo rootで実行すること）
  python scripts/gen_expert_v3.py --deck Dragapult --teacher turn-search \
      --games 1200 --workers 12
"""
from __future__ import annotations

import argparse
import importlib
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
TEAM_TURNSEARCH = "turnsearch"

# プロセス（ワーカ or 逐次実行）ごとの教師コンテキスト。_build_context() で1回構築。
_W: dict = {}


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
    team: str = TEAM_NAME,
    rollin_fn=None,
    p_teacher: float = 1.0,
    counters: dict | None = None,
) -> tuple[list[dict], int]:
    """1ゲーム回し、自分側の各決定を v3 サンプル化して (samples, winner) を返す。

    ラベルは常に教師方策の手。実行手のみ確率 ε で一様ランダムに置換し、
    状態分布を多様化する（covariate shift 対策・DAgger と同じ発想）。
    探索教師では ε=0 が既定（探索自体が確率的で多様）。
    value/won は終端確定後に全サンプルへ書き戻す。

    真のDAggerロールイン（rollin_fn 指定時）:
      実行手を確率 (1 - p_teacher) で**学習方策**に委ね、ラベルは教師のまま置く。
      これにより「学習方策が実際に訪れる状態」で教師の正解を教えられる。
      p_teacher=1.0（既定）は従来挙動＝教師ロールイン。
      2026-07-26 の蒸留ループ崩壊（Gate-S2 FAIL: L1 16.75%）は ε=0 かつ
      教師ロールインで状態分布が狭まったことが死因であり、本経路がその処方。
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
    try:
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
                # 教師方策を必ず呼ぶ（ラベル取得 + 内部状態追従）
                label = [int(a) for a in our_agent(obs)]
                history = tracker.observe(obs)
                encoded = encode_observation_v3(obs, history)
                n = len(encoded["candidate_type_ids"])
                if any(not 0 <= a < n for a in label):
                    raise ValueError(
                        f"game{game_id}: 教師の選択 {label} が"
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
                    "team": team,
                    "won": False,          # 終端確定後に書き戻す
                    "deck_fp": deck_fp,
                    "opponent_deck_fp": opp_deck_fp,
                })
                decision_index += 1
                # 実行手の決定順:
                #   ε: 一様ランダム / (1-p_teacher): 学習方策 / 残り: 教師手
                # tracker.observe(obs) は上で済んでおり tracker.events は最新の
                # 生イベント列（V3Evaluator は内部で encode_history するため、
                # encode 済みの `history` ではなく生列を渡すのが正しい）。
                if rng.random() < epsilon:
                    executed = _random_choice(sel, rng)
                elif rollin_fn is not None and rng.random() >= p_teacher:
                    try:
                        rolled = rollin_fn(obs, tuple(tracker.events))
                    except Exception:
                        rolled = None
                    if rolled is None or any(not 0 <= a < n for a in rolled):
                        rolled = None  # 不正手は教師手へフォールバック
                        if counters is not None:
                            counters["rollin_invalid"] = counters.get("rollin_invalid", 0) + 1
                    executed = label if rolled is None else rolled
                    if counters is not None:
                        # DAggerの収束診断: 学習方策が教師と割れた率。
                        # 反復が進むほど下がるのが正常（＝教師に追いついている）。
                        counters["rollin_decisions"] = counters.get("rollin_decisions", 0) + 1
                        if list(executed) != list(label):
                            counters["rollin_disagree"] = counters.get("rollin_disagree", 0) + 1
                else:
                    executed = label
                obs = game.step(executed)
            else:
                obs = game.step(opp_policy(obs))
            steps += 1

        winner = game.winner()
    finally:
        # 例外時も battle_finish してワーカのSDK状態を汚さない
        game.finish()
    won = winner == our_side
    reward = 0.0 if winner < 0 else (1.0 if won else -1.0)
    for s in pending:
        s["value"] = float(reward)
        s["won"] = bool(won)
    return pending, winner


def _build_context(cfg: dict) -> dict:
    """教師方策・相手プール・fingerprint 等の実行文脈を構築する（プロセスごと1回）。

    turn-search 教師は scripts/replay_turn_search.py と同一の流用パターンで
    eval_turn_search._build() を呼び、S1構成（leaf=rank / leaf-eval=turn-end）と
    完全一致させる。_build は repo 相対パス前提のため repo root へ chdir する。
    """
    os.chdir(_HERE)  # eval_turn_search._build / load_deck は repo 相対パス前提
    from ptcg_rl.data.expert_gen import load_rulebase
    from ptcg_rl.data.kaggle_episodes import deck_fingerprint

    if cfg["teacher"] == "turn-search":
        if str(_HERE / "scripts") not in sys.path:
            sys.path.insert(0, str(_HERE / "scripts"))
        ets = importlib.import_module("eval_turn_search")
        build_args = argparse.Namespace(
            deck=cfg["deck"], policy=cfg["policy"], leaf="rank",
            rank=cfg["rank"], leaf_eval="turn-end",
            veot=f"decks/{cfg['deck']}/models/veot_v1.pt",
            judge="decks/Alakazam/models/iql_turn_phi_v1.pt",  # leaf=rank では未使用
            early_bc_turns=cfg["early_bc_turns"], n_det=cfg["n_det"],
            sims=cfg["sims"], time_budget=cfg["time_budget"], device="cpu",
            history_events=cfg["history_events"], rollout_max_decisions=None,
            seed=cfg["seed"],
            # 以下 eval_turn_search.py の argparse 既定値と同一（replay と同じ）
            catalog="configs/meta_decks.yaml", opponents=None,
            pw_alpha=0.5, pw_c=1.0, candidate_cap=48, pool_cap=20,
            root_pw_c=2.0, root_dirichlet_frac=0.25, dirichlet_alpha=0.3,
            max_actions=16, opponent_max_actions=6,
        )
        built = ets._build(build_args)
        from ptcg_rl.mcts_expert.turn_puct import TurnSearchPolicy

        deck_our = list(built["deck"])
        opp_table = dict(built["opponents"])

        def make_agent():
            # ゲーム毎に新インスタンス（replay_turn_search.py と同じ）
            return TurnSearchPolicy(
                built["searcher"], built["policy_eval"],
                history_events=cfg["history_events"],
                time_budget_s=cfg["time_budget"], n_det=cfg["n_det"],
                sims_per_det=cfg["sims"],
                early_bc_turns=cfg["early_bc_turns"],
            )

        team = TEAM_TURNSEARCH
    else:
        from ptcg_rl.eval.rule_based_opponents import load_all_opponents

        deck_our, agent = load_rulebase(cfg["deck"], instance="a", rulebase_dir=cfg.get("rulebase_dir"))
        opp_table = dict(load_all_opponents())

        def make_agent():
            # rule-base は従来通り1インスタンスを全ゲームで使い回す
            return agent

        team = TEAM_NAME

    # 相手 = サンプル4種 + ミラー（独立モジュールインスタンス）
    opp_table[MIRROR] = load_rulebase(cfg["deck"], instance="b", rulebase_dir=cfg.get("rulebase_dir"))
    deck_fp = deck_fingerprint(tuple(sorted(deck_our)))
    opp_fps = {
        name: deck_fingerprint(tuple(sorted(d)))
        for name, (d, _) in opp_table.items()
    }
    # --- DAggerロールイン用の学習方策（省略時 None＝従来の教師ロールイン） ---
    rollin_fn = None
    if cfg.get("rollin_policy"):
        from ptcg_rl.mcts_expert.actions import generate_actions
        from ptcg_rl.mcts_expert.evaluator import V3Evaluator

        _ev = V3Evaluator(cfg["rollin_policy"], device=cfg.get("rollin_device", "cpu"))

        def rollin_fn(obs: dict, events: tuple) -> list[int] | None:
            """学習方策の greedy 手。events は生イベント列（encode前）。"""
            pol = _ev.evaluate(obs, events)
            acts = generate_actions(obs, pol, max_actions=1)
            return list(acts[0].indices) if acts else None

    return {"cfg": cfg, "deck_our": deck_our, "opp_table": opp_table,
            "make_agent": make_agent, "team": team,
            "deck_fp": deck_fp, "opp_fps": opp_fps, "rollin_fn": rollin_fn}


def _init_worker(cfg: dict) -> None:
    """プロセスワーカ初期化: スレッド数を絞り、教師コンテキストを1回構築する。"""
    import torch
    torch.set_num_threads(1)  # プロセス並列時のスレッド過剰を防ぐ
    global _W
    _W = _build_context(cfg)


def _play_task(task: tuple[int, str, int]) -> dict:
    """1ゲーム実行タスク。(game_id, opp_name, our_side) を受けて結果dictを返す。

    rng はゲームIDから導出（ワーカ割当や完了順に依らず決定的）。
    1ゲームの失敗で全体を落とさないため、例外は error 文字列にして返す。
    """
    game_id, opp_name, our_side = task
    cfg = _W["cfg"]
    rng = random.Random((cfg["seed"] + 1) * 1_000_003 + game_id)
    deck_opp, opp_policy = _W["opp_table"][opp_name]
    agent = _W["make_agent"]()
    out = {"game_id": game_id, "opponent": opp_name, "side": our_side,
           "samples": [], "winner": -1, "error": None,
           "searches": 0, "fallbacks": 0, "cache_hits": 0, "counters": {}}
    try:
        samples, winner = _rollout(
            agent, opp_policy, _W["deck_our"], deck_opp, our_side,
            cfg["epsilon"], rng, game_id=game_id, opp_name=opp_name,
            deck_fp=_W["deck_fp"], opp_deck_fp=_W["opp_fps"][opp_name],
            history_events=cfg["history_events"], team=_W["team"],
            rollin_fn=_W.get("rollin_fn"),
            p_teacher=float(cfg.get("p_teacher", 1.0)),
            counters=out["counters"],
        )
        out["samples"] = samples
        out["winner"] = winner
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    # 探索教師の統計（rule-base教師では属性が無く 0 のまま）
    out["searches"] = int(getattr(agent, "searches", 0))
    out["fallbacks"] = int(getattr(agent, "fallbacks", 0))
    out["cache_hits"] = int(getattr(agent, "cache_hits", 0))
    return out


def generate(
    deck: str,
    n_games: int,
    epsilon: float,
    out_dir: Path,
    seed: int,
    shard_size: int,
    history_events: int = 96,
    teacher: str = "rulebase",
    workers: int = 1,
    policy: str | None = None,
    rank: str | None = None,
    rulebase_dir: str | None = None,
    time_budget: float = 20.0,
    sims: int = 300,
    n_det: int = 1,
    early_bc_turns: int = 8,
    rollin_policy: str | None = None,
    p_teacher: float = 1.0,
    rollin_device: str = "cpu",
) -> None:
    """教師データを生成して human_replay_v1 shard + manifest.json に保存する。"""
    from ptcg_rl.data.episode_convert import SCHEMA_VERSION_HUMAN
    from ptcg_rl.data.kaggle_episodes import deck_fingerprint
    from ptcg_rl.eval.rule_based_opponents import OPPONENT_NAMES

    # manifest 用 deck_fp（ワーカ側と同じデッキ定義から計算。モデル構築は不要）
    deck_csv = (_HERE / "decks" / deck / "deck.csv"
                if teacher == "turn-search"
                else _HERE / "decks" / deck / "rulebase" / "deck.csv")
    deck_ids = [int(x) for x in deck_csv.read_text().split() if x.strip()][:60]
    deck_fp = deck_fingerprint(tuple(sorted(deck_ids)))

    existing = sorted(out_dir.glob("shard_*.pt")) if out_dir.exists() else []
    if existing:
        raise FileExistsError(
            f"{out_dir} に既存shardがあります。上書き事故防止のため、"
            "削除するか --out を変えてください。"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "deck": deck, "teacher": teacher, "epsilon": epsilon, "seed": seed,
        "history_events": history_events,
        "policy": policy or f"decks/{deck}/models/mix_bc_v1.pt",
        "rank": rank or f"decks/{deck}/models/leaf_rank_v1.pt",
        "time_budget": time_budget, "sims": sims, "n_det": n_det,
        "early_bc_turns": early_bc_turns, "rulebase_dir": rulebase_dir,
        "rollin_policy": rollin_policy, "p_teacher": p_teacher,
        "rollin_device": rollin_device,
    }
    team = TEAM_TURNSEARCH if teacher == "turn-search" else TEAM_NAME
    opp_names = list(OPPONENT_NAMES) + [MIRROR]
    # ゲーム割当は従来と同一: 相手はラウンドロビン・先攻/後攻は交互
    tasks = [(g, opp_names[g % len(opp_names)], g % 2) for g in range(n_games)]

    print(f"=== {deck} {teacher} → human_replay_v1(v3) 教師データ生成 ===",
          flush=True)
    print(f"  games={n_games} ε={epsilon} seed={seed} "
          f"shard_size={shard_size} workers={workers} 相手={opp_names}",
          flush=True)
    if teacher == "turn-search":
        print(f"  S1構成: policy={cfg['policy']} rank={cfg['rank']} "
              f"leaf=rank leaf-eval=turn-end early_bc_turns={early_bc_turns} "
              f"n_det={n_det} sims={sims} time_budget={time_budget}s",
              flush=True)
    print(f"  出力: {out_dir}", flush=True)

    import torch

    buffer: list[dict] = []
    shard_index = 0
    total_samples = 0
    won_samples = 0
    errors: list[str] = []
    stats = {"searches": 0, "fallbacks": 0, "cache_hits": 0}
    rollin_stats: dict = {}   # DAggerロールインの不一致率（--rollin-policy 指定時のみ）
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
    # 探索教師は1ゲーム数分かかるため毎ゲーム進捗を出す
    progress_every = 1 if teacher == "turn-search" else 50
    completed = 0

    def consume(res: dict) -> None:
        nonlocal completed, won_samples
        completed += 1
        name = res["opponent"]
        for k in stats:
            stats[k] += res[k]
        for k, v in (res.get("counters") or {}).items():
            rollin_stats[k] = rollin_stats.get(k, 0) + int(v)
        if res["error"] is not None:
            errors.append(f"game{res['game_id']} vs {name}: {res['error']}")
            print(f"[gen-v3] WARN game{res['game_id']} vs {name} 失敗: "
                  f"{res['error']}", flush=True)
            return
        samples = res["samples"]
        r = results[name]
        r["samples"] += len(samples)
        if res["winner"] < 0:
            r["draws"] += 1
        elif res["winner"] == res["side"]:
            r["wins"] += 1
            won_samples += len(samples)
        else:
            r["losses"] += 1
        buffer.extend(samples)
        if len(buffer) >= shard_size:
            flush()
        if completed % progress_every == 0 or completed == n_games:
            done = total_samples + len(buffer)
            elapsed = time.time() - t0
            eta = elapsed / completed * (n_games - completed)
            print(f"[gen-v3] 進捗 {completed}/{n_games} ゲーム "
                  f"累計 {done} サンプル ({elapsed:.0f}s, ETA {eta / 60:.0f}分)",
                  flush=True)

    if workers <= 1:
        global _W
        _W = _build_context(cfg)
        for task in tasks:
            consume(_play_task(task))
    else:
        import concurrent.futures as cf
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        print(f"[gen-v3] 並列 {workers} ワーカ起動（各ワーカが教師を構築）…",
              flush=True)
        with cf.ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx,
            initializer=_init_worker, initargs=(cfg,),
        ) as ex:
            futures = [ex.submit(_play_task, t) for t in tasks]
            for fut in cf.as_completed(futures):
                consume(fut.result())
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
    if rollin_stats.get("rollin_decisions"):
        nd = rollin_stats["rollin_decisions"]
        dis = rollin_stats.get("rollin_disagree", 0)
        inv = rollin_stats.get("rollin_invalid", 0)
        print(f"  ロールイン: 学習方策が実行した決定 {nd} / "
              f"教師と不一致 {dis} ({dis / nd:.1%}) / "
              f"不正手フォールバック {inv} ({inv / nd:.2%})", flush=True)
    if teacher == "turn-search":
        n_calls = stats["searches"] + stats["fallbacks"] + stats["cache_hits"]
        fb = stats["fallbacks"] / max(n_calls, 1)
        print(f"  探索統計: searches={stats['searches']} "
              f"fallbacks={stats['fallbacks']}({fb:.1%}) "
              f"cache_hits={stats['cache_hits']}", flush=True)
    if errors:
        print(f"  失敗ゲーム {len(errors)} 件（manifestに記録）", flush=True)

    manifest = {
        "schema": SCHEMA_VERSION_HUMAN,
        "generator": "scripts/gen_expert_v3.py",
        "deck": deck,
        "team": team,
        "teacher": teacher,
        "games": n_games,
        "epsilon": epsilon,
        "seed": seed,
        "workers": workers,
        "opponents": opp_names,
        "results": results,
        "samples": total_samples,
        "won_samples": won_samples,
        "shards": shard_index,
        "history_events": history_events,
        "rollin_policy": rollin_policy,
        "p_teacher": p_teacher,
        "rollin_stats": rollin_stats,
        "deck_fp": deck_fp,
        "errors": errors[:20],
        "error_count": len(errors),
    }
    if teacher == "turn-search":
        manifest["search_config"] = {
            "policy": cfg["policy"], "rank": cfg["rank"],
            "leaf": "rank", "leaf_eval": "turn-end",
            "early_bc_turns": early_bc_turns, "n_det": n_det, "sims": sims,
            "time_budget": time_budget,
        }
        manifest["search_stats"] = stats
    manifest_path = out_dir / "manifest.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(tmp, manifest_path)
    print(f"  manifest: {manifest_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="rule-base/ターン探索教師のv3(human_replay_v1)データ生成"
    )
    ap.add_argument("--deck", default="Dragapult",
                    help="デッキ名 (decks/<deck>/rulebase/ を使用)")
    ap.add_argument("--teacher", choices=["rulebase", "turn-search"],
                    default="rulebase",
                    help="教師方策: rulebase=従来 / turn-search=S1構成の"
                         "ターン探索（近似方策反復2周目のsearch distillation）")
    ap.add_argument("--games", type=int, default=3000,
                    help="総ゲーム数（4種+ミラーで均等割り・先後交互）")
    ap.add_argument("--epsilon", type=float, default=None,
                    help="実行手をランダム合法手に置換する探索ロールイン率"
                         "（既定: rulebase=0.15 / turn-search=0.0。"
                         "探索教師は探索自体が確率的なためε不要）")
    ap.add_argument("--workers", type=int, default=1,
                    help="ゲームのプロセス並列数（>1で並列。turn-search推奨）")
    ap.add_argument("--out", default=None,
                    help="出力ディレクトリ（既定 data/human_replay/"
                         "<deck小文字>_rule または <deck小文字>_turnsearch）")
    ap.add_argument("--rulebase-dir", default=None,
                help="教師rule-baseのディレクトリ明示指定(例 decks/Dragapult/rulebase_v2)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-size", type=int, default=20000)
    # --- turn-search 教師の構成（S1既定。replay_turn_search.py と同一） ---
    ap.add_argument("--policy", default=None,
                    help="turn-search: BC prior ckpt"
                         "（既定 decks/<deck>/models/mix_bc_v1.pt）")
    ap.add_argument("--rank", default=None,
                    help="turn-search: ランキング葉 ckpt"
                         "（既定 decks/<deck>/models/leaf_rank_v1.pt）")
    ap.add_argument("--time-budget", type=float, default=20.0,
                    help="turn-search: 1決定の探索秒数上限")
    ap.add_argument("--sims", type=int, default=300,
                    help="turn-search: 決定化あたりシミュレーション数")
    ap.add_argument("--n-det", type=int, default=1,
                    help="turn-search: 決定化サンプル数M")
    ap.add_argument("--early-bc-turns", type=int, default=8,
                    help="turn-search: このターン未満は探索せずBC")
    # --- 真のDAggerロールイン（ラベルは教師のまま、実行手を学習方策に委ねる） ---
    ap.add_argument("--rollin-policy", default=None,
                    help="ロールインに使う学習方策ckpt（省略時=従来の教師ロールイン）")
    ap.add_argument("--p-teacher", type=float, default=1.0,
                    help="実行手を教師手にする確率。1.0=従来挙動、"
                         "0.0=完全に学習方策でロールイン（DAgger標準は0.0〜0.3）")
    ap.add_argument("--rollin-device", default="cpu",
                    help="ロールイン方策の推論デバイス（並列時はcpu推奨）")
    args = ap.parse_args()

    suffix = "turnsearch" if args.teacher == "turn-search" else "rule"
    out_dir = (Path(args.out).resolve() if args.out else
               _HERE / "data" / "human_replay" / f"{args.deck.lower()}_{suffix}")
    epsilon = (args.epsilon if args.epsilon is not None
               else (0.0 if args.teacher == "turn-search" else 0.15))
    generate(
        deck=args.deck, n_games=args.games, epsilon=epsilon,
        out_dir=out_dir, seed=args.seed, shard_size=args.shard_size,
        teacher=args.teacher, workers=args.workers,
        policy=args.policy, rank=args.rank, time_budget=args.time_budget,
        sims=args.sims, n_det=args.n_det, early_bc_turns=args.early_bc_turns,
        rulebase_dir=args.rulebase_dir,
        rollin_policy=args.rollin_policy, p_teacher=args.p_teacher,
        rollin_device=args.rollin_device,
    )


if __name__ == "__main__":
    main()
