#!/usr/bin/env python
"""ライン②: MC実測ロールアウトラベル → CRR学習用の human_replay_v1 データセット。

docs/RL手法選定_3ライン比較要件.md §3ライン②。

入力: scripts/gen_rollout_labels.py --record-decisions の出力shard。
      1サンプル = 「1つのfork（＝あるターン開始）で試した1つのターン計画」で、
      その計画が実際に打った決定列(decisions)と、そこからN回ロールアウトして
      実測した勝率 w を持つ。

出力: train_human_bc.py がそのまま読める human_replay_v1 shard。
      各決定に turn_adv（＝そのターン計画の実測アドバンテージ）を付与する。
      soft_distill_v3.train の crr_mode がこれを読んで方策損失を重み付ける。

なぜ学習クリティックではなく実測なのか:
  学習クリティックの誤差は系統誤差（バイアス）でサンプルを増やしても消えない。
  MCロールアウトの誤差は不偏なノイズなので数で消える。1手の価値(≈0.01)が
  PPOのバッチ雑音(±0.072)に埋もれていた問題を、これで直接殺す。

ベースライン（V(s)の推定）の選択:
  mean   : A = w − (fork内の全プランのwの平均)。既定。分散最小。
  greedy : A = w − w(greedyプラン)。「現方策より良いか」を直接測る。
  teacher: A = w − w(teacherプラン)。「教師より良いか」。--teacher-plan 必須。

使い方:
  python scripts/build_crr_dataset.py \
      --label-dir data/rollout_labels/Dragapult/mc_v1 \
      --out-dir data/human_replay/dragapult_mc_v1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label-dir", required=True, help="gen_rollout_labels の出力ディレクトリ")
    ap.add_argument("--out-dir", required=True, help="human_replay_v1 shard の出力先")
    ap.add_argument("--baseline", choices=["mean", "greedy", "teacher"], default="mean")
    ap.add_argument("--min-plans", type=int, default=2,
                    help="fork内のプラン数がこれ未満なら破棄（比較対象が無いとAが定義できない）")
    ap.add_argument("--min-rollouts", type=int, default=8,
                    help="ロールアウト数がこれ未満のプランは破棄（wが荒すぎる）")
    ap.add_argument("--shard-size", type=int, default=20000)
    ap.add_argument("--max-shards-in", type=int, default=0,
                    help="読み込む入力shard数の上限（0=全部）。メモリ制約下の分割処理用")
    ap.add_argument("--min-spread", type=float, default=0.0,
                    help="fork内のw幅(max-min)がこれ未満のforkを破棄する。"
                         "w幅≈0のforkは『どう打っても結果が変わらない』盤面で、"
                         "平均ベースラインを引くとA≈0→CRR重みexp(0)=1＝通常BCと"
                         "同じ重みで無差別に模倣してしまう（実測で全forkの42%）。"
                         "0.0=無効（従来挙動）")
    ap.add_argument("--exclude-opponents", default="",
                    help="学習から除く相手（カンマ区切り）。未知の相手への汎化を"
                         "測るためのホールドアウト用")
    ap.add_argument("--exclude-kinds", default="",
                    help="学習から除くplan_kind（カンマ区切り。例 random）。"
                         "randomは探索用の意図的に悪い手(実測w=0.252)で、"
                         "アドバンテージ重みだけでは薄めきれず方策を汚す。"
                         "※ベースラインは除外前の全プランで計算する（Vの推定を歪めないため）")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    import torch
    from ptcg_rl.data.episode_convert import SCHEMA_VERSION_HUMAN

    shards = sorted(glob.glob(str(Path(args.label_dir) / "shard_*.pt")))
    if not shards:
        raise SystemExit(f"ラベルshardがありません: {args.label_dir}")

    if args.max_shards_in > 0:
        shards = shards[:args.max_shards_in]
    print(f"[crr] 入力 {len(shards)} shard")

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.glob("shard_*.pt")) and not args.overwrite:
        raise SystemExit(f"{out_dir} に既存shardがあります。--overwrite するか --out-dir を変えてください。")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shard_*.pt"):
        old.unlink()

    # --- shard単位のストリーミング処理 ---
    # 1つのforkのプランは必ず同一shardに収まる（gen_rollout_labels はゲーム単位で
    # ブロックを構成し、fork_id が game_id を含むため）。shardを跨いだ集約が不要
    # なので1shardずつ読んで捨てられる＝ラベル全体をメモリに載せずに済む。
    out: list[dict] = []
    adv_all: list[float] = []
    dropped_forks = 0
    used_forks = 0
    n_plans_seen = 0
    n_with_dec = 0
    n_excluded = 0
    dropped_lowsig = 0
    n_excl_opp = 0
    exclude_kinds = {k.strip() for k in args.exclude_kinds.split(",") if k.strip()}
    exclude_opps = {k.strip() for k in args.exclude_opponents.split(",") if k.strip()}
    games: set[int] = set()
    n_shard = 0

    def flush(force: bool = False) -> None:
        nonlocal out, n_shard
        while len(out) >= args.shard_size or (force and out):
            chunk = out[:args.shard_size]
            out = out[args.shard_size:]
            path = out_dir / f"shard_{n_shard:04d}.pt"
            tmp = path.with_suffix(".pt.tmp")
            torch.save({"schema": SCHEMA_VERSION_HUMAN, "samples": chunk}, tmp)
            os.replace(tmp, path)
            n_shard += 1

    n_dec_written = 0
    for si, path_in in enumerate(shards):
        raw = torch.load(path_in, weights_only=False)["samples"]
        n_plans_seen += len(raw)
        by_fork: dict[str, list[dict]] = defaultdict(list)
        for s in raw:
            if s.get("terminal"):
                continue  # ロールイン中に終局＝葉も決定列も学習に使えない
            if int(s.get("n_rollouts", 0)) < args.min_rollouts:
                continue
            if not s.get("decisions"):
                continue
            if s.get("opponent") in exclude_opps:
                n_excl_opp += 1
                continue
            n_with_dec += 1
            by_fork[s["fork_id"]].append(s)

        for fork_id, plans in by_fork.items():
            if len(plans) < args.min_plans:
                dropped_forks += 1
                continue
            ws = [float(x["w"]) for x in plans]
            if args.min_spread > 0.0 and (max(ws) - min(ws)) < args.min_spread:
                dropped_lowsig += 1
                continue
            if args.baseline == "mean":
                base = statistics.fmean(ws)
            else:
                kind = "greedy" if args.baseline == "greedy" else "teacher"
                ref = [x for x in plans if x["plan_kind"] == kind]
                if not ref:
                    dropped_forks += 1
                    continue
                base = float(ref[0]["w"])
            used_forks += 1
            for pl in plans:
                # ベースラインは全プランで計算済み。除外はサンプル化の段階だけ行う
                if pl.get("plan_kind") in exclude_kinds:
                    n_excluded += 1
                    continue
                adv = float(pl["w"]) - base
                adv_all.append(adv)
                # game_id は int 必須（train.split_by_game が int() する）。
                # "rl42_g000123" 末尾の連番を使う＝shardを跨いでも一意で安定。
                gid = int(str(pl["game_id"]).rsplit("_g", 1)[-1])
                games.add(gid)
                for d in pl["decisions"]:
                    out.append({
                        **{k: v for k, v in d.items()
                           if k not in ("turn", "decision_index", "selected")},
                        "selected": d["selected"],
                        "turn": int(d["turn"]),
                        "decision_index": int(d["decision_index"]),
                        # value head の教師: 終端±1ではなく実測勝率。分散が桁で小さい
                        "value": 2.0 * float(pl["w"]) - 1.0,
                        "turn_adv": adv,
                        "game_id": gid,
                        "side": int(pl.get("side", 0)),
                        "opponent": pl.get("opponent", "?"),
                        "team": "mc_rollout",
                        "won": bool(float(pl["w"]) > 0.5),
                        "deck_fp": "mc_rollout",
                        "opponent_deck_fp": pl.get("opponent", "?"),
                        "fork_id": fork_id,
                        "plan_kind": pl.get("plan_kind", "?"),
                        "w": float(pl["w"]),
                    })
        del raw, by_fork
        flush()
        n_dec_written = n_shard * args.shard_size + len(out)
        print(f"[crr] shard {si + 1}/{len(shards)} 済 "
              f"fork={used_forks} 決定={n_dec_written}", flush=True)

    flush(force=True)
    if not n_with_dec:
        raise SystemExit(
            "decisions が空です。gen_rollout_labels.py に --record-decisions を"
            "付けて生成し直してください（従来形式は葉と勝率のみで行動を持たない）。")
    if n_shard == 0 or not adv_all:
        raise SystemExit("出力サンプルが0件です。--min-plans/--min-rollouts を確認してください。")

    pos = sum(1 for a in adv_all if a > 0)
    summary = {
        "label_dir": args.label_dir,
        "input_shards": len(shards),
        "baseline": args.baseline,
        "plans_seen": n_plans_seen,
        "excluded_kinds": sorted(exclude_kinds),
        "plans_excluded": n_excluded,
        "min_spread": args.min_spread,
        "forks_dropped_lowsignal": dropped_lowsig,
        "excluded_opponents": sorted(exclude_opps),
        "plans_excluded_by_opponent": n_excl_opp,
        "forks_used": used_forks,
        "forks_dropped": dropped_forks,
        "plans": len(adv_all),
        "decisions": n_dec_written,
        "games": len(games),
        "shards": n_shard,
        "adv_mean": statistics.fmean(adv_all),
        "adv_std": statistics.pstdev(adv_all) if len(adv_all) > 1 else 0.0,
        "adv_frac_pos": pos / len(adv_all),
        "adv_abs_mean": statistics.fmean(abs(a) for a in adv_all),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[crr] 出力 {out_dir} ({n_shard} shard / {len(out)} 決定)")


if __name__ == "__main__":
    main()
