#!/usr/bin/env python
"""H7-P0: LLM単体エージェントを公式ルールベース4種と対戦評価する（Gate-LLM0）。

docs/LLM_PoC要件.md。全意思決定を vLLM 上のローカルLLMが行い、失敗時のみ
human_bc_v1 に退避する。出力は eval_turn_search と同一形式（勝率テーブル＋JSON）。

**並列はプロセス**: 意思決定の実体はHTTP待ちのI/Oバウンドなのでスレッドが自然だが、
**cg SDK のネイティブ実装(`libcg.so`)はスレッドセーフではない**（スレッド並列で
`double free or corruption` を実測）。eval_turn_search.py と同じくプロセス並列にする。
各ワーカが担当ゲームを直列に回し、GPU側のvLLMがワーカ間の同時リクエストを
連続バッチングで捌く。2レプリカへは game_index の偶奇で静的に振り分ける（§3.2）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def _blank_acc() -> dict:
    return {
        "wins": 0, "losses": 0, "draws": 0, "turns": [], "prizes": [],
        "decisions": 0, "trivial_skips": 0, "llm_ok_first": 0, "llm_ok_retry": 0,
        "bc_fallbacks": 0, "parse_errors": 0, "transport_errors": 0,
        "llm_calls": 0, "token_cap_hits": 0, "latency_s": 0.0,
        "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
    }


def _apply(acc: dict, outcome: str, turns: int, prizes: int,
           pstats: dict, cstats: dict) -> None:
    acc["wins" if outcome == "win" else ("losses" if outcome == "loss" else "draws")] += 1
    acc["turns"].append(turns)
    acc["prizes"].append(prizes)
    for k in ("decisions", "trivial_skips", "llm_ok_first", "llm_ok_retry",
              "bc_fallbacks", "parse_errors", "transport_errors"):
        acc[k] += pstats[k]
    acc["llm_calls"] += cstats["calls"]
    acc["token_cap_hits"] += cstats["token_cap_hits"]
    acc["latency_s"] += cstats["latency_mean_s"] * cstats["calls"]
    acc["prompt_tokens"] += cstats["prompt_tokens"]
    acc["completion_tokens"] += cstats["completion_tokens"]
    acc["cached_tokens"] += cstats["cached_tokens"]


def _finalize(acc: dict, games: int) -> dict:
    # LLMを実際に呼んだ意思決定のみを分母にする（1択スキップを混ぜると率が薄まる）
    asked = max(acc["decisions"] - acc["trivial_skips"], 1)
    calls = max(acc["llm_calls"], 1)
    return {
        "games": games,
        "wins": acc["wins"], "losses": acc["losses"], "draws": acc["draws"],
        "winrate": acc["wins"] / max(games, 1),
        "mean_turns": float(np.mean(acc["turns"])) if acc["turns"] else 0.0,
        "mean_prizes_taken": float(np.mean(acc["prizes"])) if acc["prizes"] else 0.0,
        "decisions": acc["decisions"],
        "llm_asked": acc["decisions"] - acc["trivial_skips"],
        "trivial_skips": acc["trivial_skips"],
        # 要件§7の中核KPI。fallback_rate > 0.05 なら勝率は無効と見なす。
        "fallback_rate": acc["bc_fallbacks"] / asked,
        "first_try_rate": acc["llm_ok_first"] / asked,
        "retry_rate": acc["llm_ok_retry"] / asked,
        "parse_errors": acc["parse_errors"],
        "transport_errors": acc["transport_errors"],
        "llm_calls": acc["llm_calls"],
        "token_cap_rate": acc["token_cap_hits"] / calls,
        "latency_mean_s": acc["latency_s"] / calls,
        "prompt_cache_hit_rate": acc["cached_tokens"] / max(acc["prompt_tokens"], 1),
        "mean_completion_tokens": acc["completion_tokens"] / calls,
    }


# ワーカプロセス内で一度だけ構築する重い資材（BCモデル・相手方策・デッキ）
_W: dict = {}


def _init_worker(args, cfg) -> None:
    """ワーカ1プロセスにつき1回だけ実行。torchスレッドは1に固定する。"""
    import torch

    torch.set_num_threads(1)
    _W["cfg"] = cfg
    from ptcg_rl.envs import load_deck
    from ptcg_rl.eval.rule_based_opponents import load_all_opponents, load_opponent
    from ptcg_rl.llm_agent.policy import BCFallbackFactory
    from ptcg_rl.llm_agent.serialize import build_system_prompt

    names = [x.strip() for x in args.opponents.split(",") if x.strip()] if args.opponents else None
    _W["args"] = args
    _W["deck"] = load_deck(f"decks/{args.deck}/deck.csv")
    _W["opponents"] = ({n: load_opponent(n) for n in names} if names
                       else load_all_opponents())
    _W["system_prompt"] = build_system_prompt(f"decks/{args.deck}/deck.csv")
    _W["bc_factory"] = (None if args.no_bc else BCFallbackFactory(
        args.bc or f"decks/{args.deck}/models/human_bc_v1.pt"))


def _play_one(task: tuple[str, int]) -> tuple:
    from ptcg_rl.envs import play_game
    from ptcg_rl.llm_agent.client import LLMClient
    from ptcg_rl.llm_agent.policy import DecisionLogger, LLMPolicy

    args = _W["args"]
    deck = _W["deck"]
    bc_factory = _W["bc_factory"]
    system_prompt = _W["system_prompt"]
    cfg = _W["cfg"]
    name, game_index = task
    opp_deck, opp_policy = _W["opponents"][name]
    # レプリカへの静的振り分け: 同じゲームは常に同じレプリカ = prefix cache が効く
    client = LLMClient(cfg, endpoint_index=game_index)
    learner = LLMPolicy(
        client=client,
        system_prompt=system_prompt,
        deck_csv=f"decks/{args.deck}/deck.csv",
        bc_fallback=bc_factory.for_game() if bc_factory else None,
        logger=DecisionLogger(args.log_jsonl) if args.log_jsonl else None,
        recent_turns=args.recent_turns,
        game_id=f"{name}#{game_index}",
    )
    side = game_index % 2
    if side == 0:
        result = play_game(learner, opp_policy, deck, deck1=opp_deck)
    else:
        result = play_game(opp_policy, learner, opp_deck, deck1=deck)
    outcome = ("draw" if result.winner < 0
               else ("win" if result.winner == side else "loss"))
    final = result.final_obs or {}
    players = (final.get("current") or {}).get("players") or [{}, {}]
    prize = players[side].get("prize") or []
    import dataclasses

    return (name, outcome, int(result.turns), 6 - len(prize),
            dataclasses.asdict(learner.stats), client.stats.summary())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--games", type=int, default=10, help="相手ごとの試合数")
    ap.add_argument("--opponents", default=None, help="カンマ区切り。未指定=公式4種")
    ap.add_argument("--workers", type=int, default=16, help="同時進行する試合数（スレッド）")
    ap.add_argument("--endpoints", default="http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default=None, help="未指定ならサーバの既定モデル名を使う")
    ap.add_argument("--thinking", action="store_true", default=True)
    ap.add_argument("--no-thinking", dest="thinking", action="store_false")
    ap.add_argument("--think-tokens", type=int, default=4096,
                    help="思考上限。実測で自然な思考長は2.6k-3.6kトークン。1024では全件が途中切断される")
    ap.add_argument("--answer-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--no-guided-json", dest="guided_json", action="store_false", default=True)
    ap.add_argument("--recent-turns", type=int, default=2, help="生ログを載せる直近ターン数")
    ap.add_argument("--bc", default=None,
                    help="フォールバックBC。既定=decks/<deck>/models/human_bc_v1.pt")
    ap.add_argument("--no-bc", action="store_true", help="BC退避を使わない（純LLM実力の測定）")
    ap.add_argument("--log-jsonl", default=None, help="全応答の保存先（蒸留用の資産）")
    ap.add_argument("--out", default=None, help="集計JSONの保存先")
    ap.add_argument("--progress-every", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    from ptcg_rl.envs import load_deck
    from ptcg_rl.eval.rule_based_opponents import (
        OPPONENT_NAMES, load_all_opponents, load_opponent,
    )
    from ptcg_rl.llm_agent.client import LLMClient, LLMConfig
    from ptcg_rl.llm_agent.policy import BCFallbackFactory
    from ptcg_rl.llm_agent.serialize import build_system_prompt

    endpoints = tuple(x.strip() for x in args.endpoints.split(",") if x.strip())
    cfg = LLMConfig(
        endpoints=endpoints,
        thinking=args.thinking,
        max_thinking_tokens=args.think_tokens,
        max_answer_tokens=args.answer_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        guided_json=args.guided_json,
        timeout_s=args.timeout,
    )
    # モデル名はサーバに問い合わせて自動解決する（起動引数との食い違い事故を防ぐ）
    if args.model:
        cfg.model = args.model
    else:
        try:
            import requests

            data = requests.get(f"{endpoints[0]}/models", timeout=10).json()
            cfg.model = data["data"][0]["id"]
        except Exception as e:
            print(f"モデル名の自動解決に失敗: {e}. --model を指定してください。", flush=True)
            sys.exit(2)
    for i, ep in enumerate(endpoints):
        ok = LLMClient(cfg, i).health()
        print(f"[endpoint] {ep} -> {'OK' if ok else 'NG'}", flush=True)
        if not ok:
            print("サーバが応答しません。vLLMの起動を確認してください。", flush=True)
            sys.exit(2)
    print(f"[model] {cfg.model} | thinking={cfg.thinking} "
          f"think_tokens={cfg.max_thinking_tokens} guided_json={cfg.guided_json}", flush=True)

    names = ([x.strip() for x in args.opponents.split(",") if x.strip()]
             if args.opponents else list(OPPONENT_NAMES))
    system_prompt = build_system_prompt(f"decks/{args.deck}/deck.csv")
    print(f"[system prompt] {len(system_prompt)} chars (~{len(system_prompt)//4} tokens)",
          flush=True)

    import concurrent.futures as cf
    import multiprocessing as mp

    tasks = [(n, gi) for n in names for gi in range(args.games)]
    acc = {n: _blank_acc() for n in names}
    done = {n: 0 for n in names}
    completed = 0
    start = time.perf_counter()
    print(f"[並列] processes={args.workers} tasks={len(tasks)} "
          f"起動中（各ワーカがBCモデルをロード）…", flush=True)

    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=ctx,
        initializer=_init_worker, initargs=(args, cfg),
    ) as ex:
        futures = [ex.submit(_play_one, t) for t in tasks]
        for fut in cf.as_completed(futures):
            name, outcome, turns, prizes, pstats, cstats = fut.result()
            _apply(acc[name], outcome, turns, prizes, pstats, cstats)
            done[name] += 1
            completed += 1
            if args.progress_every and completed % args.progress_every == 0:
                a = acc[name]
                elapsed = time.perf_counter() - start
                rate = completed / max(elapsed, 1e-9)
                eta = (len(tasks) - completed) / max(rate, 1e-9)
                asked = max(a["decisions"] - a["trivial_skips"], 1)
                print(
                    f"  {completed}/{len(tasks)} | {name}: {done[name]}/{args.games} "
                    f"勝率{a['wins'] / max(done[name], 1):.1%} "
                    f"| fb{a['bc_fallbacks'] / asked:.1%} "
                    f"| {rate * 60:.1f}戦/分 経過{elapsed / 60:.1f}分 ETA{eta / 60:.1f}分",
                    flush=True,
                )

    results = {n: _finalize(acc[n], args.games) for n in names}
    _report(results, args, cfg, time.perf_counter() - start)


def _report(results: dict, args, cfg, elapsed: float) -> None:
    print("\n" + "=" * 92)
    print(f"{'相手':<18}{'勝率':>8}{'勝/負/分':>12}{'平均T':>7}"
          f"{'退避率':>8}{'一発率':>8}{'上限率':>8}{'秒/手':>8}{'cache':>8}")
    print("-" * 92)
    for name, r in results.items():
        print(f"{name:<18}{r['winrate']:>8.1%}"
              f"{f'{r["wins"]}/{r["losses"]}/{r["draws"]}':>12}"
              f"{r['mean_turns']:>7.1f}{r['fallback_rate']:>8.1%}"
              f"{r['first_try_rate']:>8.1%}{r['token_cap_rate']:>8.1%}"
              f"{r['latency_mean_s']:>8.1f}{r['prompt_cache_hit_rate']:>8.1%}")
    print("-" * 92)
    mean_wr = float(np.mean([r["winrate"] for r in results.values()]))
    mean_fb = float(np.mean([r["fallback_rate"] for r in results.values()]))
    print(f"{'平均':<18}{mean_wr:>8.1%}")
    print("=" * 92)

    # Gate-LLM0 の判定（docs/LLM_PoC要件.md §1）
    print(f"\n実行時間: {elapsed / 60:.1f}分")
    if mean_fb > 0.05:
        verdict = f"判定不能（退避率{mean_fb:.1%} > 5% → 勝率はBCとの混合物）"
    elif mean_wr >= 0.582:
        verdict = f"PASS+ 平均{mean_wr:.1%} ≥ human-BC 58.2% → 蒸留ライン(案1/案4)へ"
    elif mean_wr >= 0.50:
        verdict = f"PASS 平均{mean_wr:.1%} ≥ 50% → 部分教師(案2 DAgger)へ"
    else:
        verdict = f"FAIL 平均{mean_wr:.1%} < 50% → 案3(コード合成)/案5/案7へ転換"
    print(f"Gate-LLM0: {verdict}")

    if args.out:
        payload = {
            "config": {
                "deck": args.deck, "games": args.games, "model": cfg.model,
                "thinking": cfg.thinking, "think_tokens": cfg.max_thinking_tokens,
                "guided_json": cfg.guided_json, "temperature": cfg.temperature,
                "recent_turns": args.recent_turns, "no_bc": args.no_bc,
                "endpoints": list(cfg.endpoints),
            },
            "results": results,
            "mean_winrate": mean_wr,
            "mean_fallback_rate": mean_fb,
            "elapsed_s": elapsed,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
