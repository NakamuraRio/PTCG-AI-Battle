#!/usr/bin/env python
"""§8.8.13 案1: ロールアウト・ラベル生成CLI（ランキング葉の教師データ工場）。

ブロック実行方式: SHARD_GAMES件のゲームを並列実行→全完了でshardをatomic保存→
manifest更新→次ブロック。resumeはブロック単位（中断されたブロックは再実行）。
config指紋が一致しないディレクトリへのresumeは拒否する。

例:
  python scripts/gen_rollout_labels.py --games 500 --workers 15 --device cuda:1 \
      --out-dir data/rollout_labels/Alakazam/v1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

_W: dict = {}


def _init_worker(cfg_dict: dict) -> None:
    import torch

    torch.set_num_threads(1)
    from ptcg_rl.mcts_expert.label_gen import LabelGenConfig, LabelGenerator

    global _W
    cfg = LabelGenConfig(**cfg_dict)
    _W = {"gen": LabelGenerator(cfg)}


def _run_game(task: tuple[int, str]) -> tuple[dict, list[dict]]:
    game_index, run_id = task
    return _W["gen"].run_game(game_index, run_id)


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    os.replace(tmp, path)


def _atomic_save_shard(path: Path, payload: dict) -> None:
    import torch

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _merge_stats(total: dict, s: dict) -> None:
    for k, v in s.items():
        total[k] = total.get(k, 0) + v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--policy", default="decks/Alakazam/models/human_bc_v1.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--fork-turn", type=int, default=8)
    ap.add_argument("--plans", type=int, default=6)
    ap.add_argument("--rollouts", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-games", type=int, default=25)
    ap.add_argument("--out-dir", default="data/rollout_labels/Alakazam/v1")
    # --- ライン②(MC実測+CRR)向け。既定は従来挙動と完全一致 ---
    ap.add_argument("--rollout-actor", choices=["bc", "teacher"], default="bc",
                    help="葉から先を読む自分側の方策。teacher=教師rule-base"
                         "（ロールアウト方策改善の基底を強い方に置く）")
    ap.add_argument("--rulebase-dir", default=None,
                    help="--rollout-actor teacher / --teacher-plan 用の教師ディレクトリ")
    ap.add_argument("--teacher-plan", action="store_true",
                    help="教師の打ち回しを候補プランに必ず1本入れる")
    ap.add_argument("--record-decisions", action="store_true",
                    help="各プランの決定列をBC形式で保存（方策学習=CRRに必須）")
    ap.add_argument("--opponent-pool", default=None,
                    help="BC相手プールの宣言 yaml（例 configs/opponent_pool.yaml）")
    ap.add_argument("--plan-kinds", default=None,
                    help="候補プランの提案者をカンマ区切りで明示指定（F10）。"
                         "例 greedy,teacher,teacher2,temp,alt,random。"
                         "省略時は従来の自動構成(greedy+temp*(K-2)+random)")
    ap.add_argument("--teacher2-dir", default=None,
                    help="plan_kinds の teacher2 用（別実装のrule-baseディレクトリ）")
    ap.add_argument("--alt-policy", default=None,
                    help="plan_kinds の alt 用（別系統の学習方策ckpt）")
    ap.add_argument("--opponents", default=None,
                    help="対戦相手のカンマ区切り（省略時=ルールベース4種+mirror）。"
                         "BC相手名は --opponent-pool の bc: 節で解決される")
    ap.add_argument("--overwrite", action="store_true",
                    help="既存出力があっても新規作成し直す（既定はresume）")
    args = ap.parse_args()

    from ptcg_rl.mcts_expert.label_gen import SCHEMA, LabelGenConfig

    cfg = LabelGenConfig(
        deck_name=args.deck,
        deck_csv=f"decks/{args.deck}/deck.csv",
        policy_ckpt=args.policy,
        device=args.device,
        fork_turn_min=args.fork_turn,
        plans_per_fork=args.plans,
        rollouts_per_plan=args.rollouts,
        temperature=args.temperature,
        seed=args.seed,
        rollout_actor=args.rollout_actor,
        rulebase_dir=args.rulebase_dir,
        include_teacher_plan=bool(args.teacher_plan),
        record_decisions=bool(args.record_decisions),
        opponent_pool=args.opponent_pool,
        teacher2_dir=args.teacher2_dir,
        alt_policy_ckpt=args.alt_policy,
        **({"plan_kinds": tuple(x.strip() for x in args.plan_kinds.split(",") if x.strip())}
           if args.plan_kinds else {}),
        **({"opponents": tuple(x.strip() for x in args.opponents.split(",") if x.strip())}
           if args.opponents else {}),
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    run_id = f"rl{args.seed}"

    # --- resume / overwrite ---
    blocks_done = 0
    totals: dict = {}
    per_opp: dict = {}
    if manifest_path.exists() and not args.overwrite:
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("config_fingerprint") != cfg.fingerprint():
            raise SystemExit(
                f"[中止] {manifest_path} は別configの出力です "
                f"(既存={manifest.get('config_fingerprint')} 今回={cfg.fingerprint()}). "
                "--overwrite で作り直すか --out-dir を変えてください")
        blocks_done = int(manifest.get("blocks_done", 0))
        totals = manifest.get("totals", {})
        per_opp = manifest.get("per_opponent", {})
        print(f"[resume] blocks_done={blocks_done} samples={totals.get('samples', 0)}")
    elif manifest_path.exists():
        for old in sorted(out_dir.glob("shard_*.pt")):
            old.unlink()
        manifest_path.unlink()
        print("[overwrite] 既存shardとmanifestを削除")

    shard_games = max(1, args.shard_games)
    n_blocks = (args.games + shard_games - 1) // shard_games
    print(f"=== ロールアウト・ラベル生成 (§8.8.13) ===")
    print(f"  games={args.games} blocks={n_blocks}(x{shard_games}) "
          f"workers={args.workers} device={args.device}")
    print(f"  fork: turn>={cfg.fork_turn_min} K={cfg.plans_per_fork} "
          f"N={cfg.rollouts_per_plan} T={cfg.temperature} seed={cfg.seed}")
    print(f"  out : {out_dir} (config={cfg.fingerprint()})")

    import concurrent.futures as cf
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    start = time.perf_counter()

    def _flush_block(block: int, results: list[tuple[dict, list[dict]]]) -> None:
        """揃った1ブロック分をshardへatomic保存しmanifest更新・進捗表示。"""
        lo = block * shard_games
        hi = min(args.games, lo + shard_games)
        block_samples: list[dict] = []
        summaries: list[dict] = []
        for summary, samples in results:
            summaries.append(summary)
            block_samples.extend(samples)
            _merge_stats(totals, summary["stats"])
            opp = summary["opponent"]
            per_opp.setdefault(opp, {"games": 0, "samples": 0, "we_won": 0})
            per_opp[opp]["games"] += 1
            per_opp[opp]["samples"] += len(samples)
            per_opp[opp]["we_won"] += int(summary["we_won"])
        totals["games"] = totals.get("games", 0) + len(summaries)
        _atomic_save_shard(out_dir / f"shard_{block:04d}.pt", {
            "schema": SCHEMA,
            "block": block,
            "game_range": [lo, hi],
            "samples": block_samples,
            "summaries": summaries,
        })
        _atomic_write_json(manifest_path, {
            "schema": SCHEMA,
            "config": asdict(cfg),
            "config_fingerprint": cfg.fingerprint(),
            "run_id": run_id,
            "blocks_done": block + 1,
            "shard_games": shard_games,
            "totals": totals,
            "per_opponent": per_opp,
        })
        elapsed = (time.perf_counter() - start) / 60
        done_games = totals.get("games", 0)
        headroom = (totals.get("headroom_sum", 0.0)
                    / max(totals.get("headroom_n", 1), 1))
        trunc = (totals.get("rollout_truncated", 0)
                 / max(totals.get("rollouts", 1), 1))
        fb = (totals.get("opp_fallbacks", 0)
              / max(totals.get("opp_calls", 1), 1))
        rate = done_games / max(elapsed, 1e-9)
        print(
            f"[block {block + 1}/{n_blocks}] games={done_games} "
            f"forks={totals.get('forks', 0)} samples={totals.get('samples', 0)} "
            f"| headroom(preview)={headroom * 100:+.1f}pt "
            f"(n={totals.get('headroom_n', 0)}) "
            f"| trunc={trunc:.1%} opp_fb={fb:.1%} "
            f"dup={totals.get('duplicates', 0)} "
            f"| {rate:.1f}games/分 経過{elapsed:.0f}分",
            flush=True,
        )

    # ストリーミング実行: 残り全ゲームを一括投入し、完了した順に受け取る。
    # ブロック境界での全員同期待ち（早く終わったワーカーが最長ゲームを待つ
    # tail idle）を排除する。shardは「連続したブロックが揃った時点」で書くため
    # resume 互換（blocks_done=先頭からの連続完了数）はそのまま維持される。
    first_game = blocks_done * shard_games
    with cf.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=ctx,
        initializer=_init_worker, initargs=(asdict(cfg),),
    ) as ex:
        futures = {
            ex.submit(_run_game, (gi, run_id)): gi
            for gi in range(first_game, args.games)
        }
        pending: dict[int, tuple[dict, list[dict]]] = {}
        next_block = blocks_done
        for fut in cf.as_completed(futures):
            pending[futures[fut]] = fut.result()
            # 先頭から連続したブロックが揃うたびに書き出す
            while next_block < n_blocks:
                lo = next_block * shard_games
                hi = min(args.games, lo + shard_games)
                if not all(g in pending for g in range(lo, hi)):
                    break
                _flush_block(next_block, [pending.pop(g) for g in range(lo, hi)])
                next_block += 1

    print("\n=== 完了 ===")
    print(json.dumps({"totals": totals, "per_opponent": per_opp},
                     ensure_ascii=False, indent=2))
    print(f"Gate-D本判定は scripts/analyze_rollout_labels.py --dir {out_dir} で実行")


if __name__ == "__main__":
    main()
