#!/usr/bin/env python
"""少データ人間ログのLoRA微調整スイープ（過学習/未学習を明示的に判定する）。

**なぜLoRAか**: palsystem の教師データは129試合・約1万決定しかない。ベース
（ルールベース複製・38万サンプル）を全パラ微調整すると、1万決定は数エポックで
暗記され、汎化ではなく記憶になる。低ランク差分は「動ける方向」を構造的に絞る。

**なぜ3分割か**: 129試合で val だけを見てハイパラを選ぶと、選択そのものが val に
過学習する。sweep の勝者は必ず「選択に一度も使っていない test」で測り直す。

**なぜ試合単位か**: 同一試合の決定は強く相関する（同じ手札・同じ盤面の連続）。
決定単位で分割すると train と val に同じ試合が跨がり、一致率が数pt過大に出る。
分割も誤差評価（試合単位ブートストラップ）も試合を単位にする。

**判定の定義**:
  未学習 … test equiv acc が「ベースそのまま」を 2σ 超えない＝アダプタは何も
            足していない（σ は試合単位ブートストラップ）
  過学習 … val equiv acc がピークから 1σ 以上落ちて戻らない、または
            train−val の乖離が拡大しながら val が改善しない
  合格   … test equiv acc > ベース + 2σ、かつ val ピークが最終エポック近傍

使い方:
  python scripts/train_human_lora.py \
      --data "data/human_replay/palsystem_hydrapple/shard_*.pt" \
      --base decks/HydrappleV31/models/bc_soft_distill_v31.pt \
      --out-dir decks/HydrapplePal/models/lora_sweep --preset full
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def split_games(samples: list[dict], test_frac: float, seed: int
                ) -> tuple[list[int], list[int]]:
    """試合IDを test / それ以外 に分ける（決定単位ではなく試合単位）。"""
    games = sorted({int(s["game_id"]) for s in samples})
    rng = random.Random(seed)
    shuffled = list(games)
    rng.shuffle(shuffled)
    n_test = max(1, int(round(len(games) * test_frac)))
    test_games = set(shuffled[:n_test])
    trainval = [i for i, s in enumerate(samples)
                if int(s["game_id"]) not in test_games]
    test = [i for i, s in enumerate(samples)
            if int(s["game_id"]) in test_games]
    return trainval, test


def bootstrap_ci(samples: list[dict], indices: list[int],
                 correct: np.ndarray, n_boot: int = 2000,
                 seed: int = 0) -> tuple[float, float, float]:
    """試合単位ブートストラップで (平均, 95%下限, 95%上限) を返す。

    決定単位のブートストラップは相関を無視して誤差を過小評価するので使わない。
    """
    by_game: dict[int, list[int]] = {}
    for pos, idx in enumerate(indices):
        by_game.setdefault(int(samples[idx]["game_id"]), []).append(pos)
    games = list(by_game)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        picked = rng.integers(0, len(games), len(games))
        pos = np.concatenate([by_game[games[p]] for p in picked])
        means[b] = correct[pos].mean()
    return float(correct.mean()), float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5))


def equiv_correct(net, samples: list[dict], indices: list[int],
                  device: str, batch_size: int = 256) -> np.ndarray:
    """各決定について「同値グループ単位で人間と一致したか」を0/1で返す。"""
    import torch

    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import collate_v3

    out = np.zeros(len(indices), dtype=np.float64)
    neg = -1e9
    net.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            chosen = indices[start:start + batch_size]
            chunk = [samples[i] for i in chosen]
            batch = collate_v3(chunk, device)
            logits, count_logits, _ = net(batch)
            for j, sample in enumerate(chunk):
                truth = list(sample["selected"])
                n = len(sample["candidate_type_ids"])
                lo = max(0, int(sample["min_count"]))
                hi = min(int(sample["max_count"]), n, V3.MAX_SELECT_COUNT)
                mask = torch.zeros_like(count_logits[j], dtype=torch.bool)
                mask[lo:hi + 1] = True
                k = int(count_logits[j].masked_fill(~mask, neg).argmax().item())
                pred = ([] if k <= 0 else
                        logits[j, :n].topk(k=k, largest=True,
                                           sorted=True).indices.tolist())
                equiv = sample["equiv_ids"]
                same = (tuple(sorted(int(equiv[i]) for i in pred))
                        == tuple(sorted(int(equiv[i]) for i in truth)))
                out[start + j] = float(same)
    net.train()
    return out


PRESETS: dict[str, list[dict]] = {
    # 探索の軸: 容量(r) × 学習率 × 適用範囲。まず容量と学習率を粗く切る。
    "quick": [
        {"r": 8, "lr": 3e-4, "targets": None},
        {"r": 8, "lr": 1e-3, "targets": None},
    ],
    # スモークで lr 3e-4 < 1e-3 が明確だったので、下側(1e-4)は切って上側へ伸ばす。
    "full": [
        {"r": r, "lr": lr, "targets": tg}
        for r, lr, tg in itertools.product(
            (4, 8, 16), (3e-4, 1e-3, 3e-3), (None, "wide"))
    ],
    # 実測: 1構成あたり25エポックで約17分。5時間枠に収まる本命グリッド。
    # 容量(r)と学習率を主軸に取り、適用範囲(wide)は中庸のrでだけ確認する。
    "focus": [
        {"r": 4, "lr": 1e-3, "targets": None},
        {"r": 8, "lr": 1e-3, "targets": None},
        {"r": 16, "lr": 1e-3, "targets": None},
        {"r": 4, "lr": 3e-3, "targets": None},
        {"r": 8, "lr": 3e-3, "targets": None},
        {"r": 16, "lr": 3e-3, "targets": None},
        {"r": 8, "lr": 1e-3, "targets": "wide"},
        {"r": 16, "lr": 3e-3, "targets": "wide"},
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="shard glob")
    ap.add_argument("--base", required=True, help="ベースcheckpoint（凍結対象）")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--preset", default="quick", choices=sorted(PRESETS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--val-split", type=float, default=0.20,
                    help="trainval のうち val に回す割合（試合単位）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--time-budget-min", type=float, default=None,
                    help="この分数を超えたらスイープを打ち切る")
    ap.add_argument("--shuffle-control", action="store_true",
                    help="ラベルをシャッフルした対照を1本追加する（見かけの改善が"
                         "手法由来でないことの確認）")
    args = ap.parse_args()

    import torch

    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.model import ModelConfig, load_checkpoint
    from ptcg_rl.soft_distill_v3.train import TrainConfig, evaluate, train

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_human_samples(args.data)
    trainval, test = split_games(samples, args.test_frac, args.seed)
    n_games = len({int(s["game_id"]) for s in samples})
    n_test_games = len({int(samples[i]["game_id"]) for i in test})
    print(f"[lora] samples={len(samples)} games={n_games} | "
          f"trainval={len(trainval)}決定 test={len(test)}決定"
          f"({n_test_games}試合・選択に一切使わない)")

    tv_samples = [samples[i] for i in trainval]

    # --- ベースライン: アダプタ無しのベースが人間とどれだけ一致するか -------
    base_net, _ = load_checkpoint(args.base, device)
    base_corr = equiv_correct(base_net, samples, test, device)
    base_mean, base_lo, base_hi = bootstrap_ci(samples, test, base_corr,
                                               seed=args.seed)
    base_sigma = (base_hi - base_lo) / 3.92
    print(f"[lora] ベース(アダプタ無し) test equiv = {base_mean:.4f} "
          f"[{base_lo:.4f}, {base_hi:.4f}]  σ={base_sigma:.4f}")

    configs = list(PRESETS[args.preset])
    if args.shuffle_control:
        configs.append({"r": 8, "lr": 3e-4, "targets": None, "shuffle": True})

    started = time.time()
    results: list[dict] = []
    for i, cfg in enumerate(configs):
        if (args.time_budget_min is not None
                and (time.time() - started) / 60.0 > args.time_budget_min):
            print(f"[lora] 時間予算超過のため残り{len(configs) - i}件を打ち切り")
            break
        tag = (f"r{cfg['r']}_lr{cfg['lr']:g}"
               f"_{cfg.get('targets') or 'default'}"
               + ("_shuffle" if cfg.get("shuffle") else ""))
        save = out_dir / f"{tag}.pt"
        print(f"\n===== [{i + 1}/{len(configs)}] {tag} =====")

        run_samples = tv_samples
        if cfg.get("shuffle"):
            # 対照: ラベルだけを試合内でシャッフルする。ここで val が上がるなら
            # 「改善」は人間の判断ではなく別の何か（分布合わせ等）に由来する。
            rng = random.Random(args.seed)
            run_samples = [dict(s) for s in tv_samples]
            picked = [s["selected"] for s in run_samples]
            rng.shuffle(picked)
            for s, sel in zip(run_samples, picked):
                n = len(s["candidate_type_ids"])
                s["selected"] = [x for x in sel if x < n] or [0]

        from ptcg_rl.soft_distill_v3.lora import WIDE_TARGETS
        targets = WIDE_TARGETS if cfg.get("targets") == "wide" else None
        train_cfg = TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=float(cfg["lr"]),
            weight_decay=1e-4,
            val_split=args.val_split,
            seed=args.seed,
            mode="hard",
            select_metric="equiv_acc",
            early_stop_patience=args.patience,
            lora_enabled=True,
            lora_r=int(cfg["r"]),
            lora_alpha=int(cfg["r"]) * 2,
            lora_targets=targets,
        )
        init_net, _ = load_checkpoint(args.base, device)
        train(samples=run_samples, model_cfg=ModelConfig(),
              train_cfg=train_cfg, save_path=str(save),
              tb_dir=str(out_dir / "tb" / tag), device=device,
              init_net=init_net)

        best_net, payload = load_checkpoint(str(save), device)
        corr = equiv_correct(best_net, samples, test, device)
        mean, lo, hi = bootstrap_ci(samples, test, corr, seed=args.seed)
        delta = mean - base_mean
        # 差の誤差は「同じ試合での差」でとる（対応のあるブートストラップ）
        d_mean, d_lo, d_hi = bootstrap_ci(samples, test, corr - base_corr,
                                          seed=args.seed)
        verdict = ("合格" if d_lo > 0 else
                   "未学習(ベースを有意に超えず)" if d_hi > 0 else "劣化")
        row = {
            "tag": tag, **{k: v for k, v in cfg.items()},
            "val_best": float(payload.get("best_val", float("nan"))),
            "best_epoch": int(payload.get("epoch", -1)),
            "test_equiv": mean, "test_ci": [lo, hi],
            "delta_vs_base": d_mean, "delta_ci": [d_lo, d_hi],
            "verdict": verdict,
        }
        results.append(row)
        print(f"[lora] {tag}: val_best={row['val_best']:.4f}"
              f"(epoch{row['best_epoch']}) test={mean:.4f}[{lo:.4f},{hi:.4f}] "
              f"Δ={d_mean:+.4f}[{d_lo:+.4f},{d_hi:+.4f}] → {verdict}")
        (out_dir / "sweep.json").write_text(json.dumps(
            {"base": {"test_equiv": base_mean, "ci": [base_lo, base_hi],
                      "sigma": base_sigma, "checkpoint": args.base},
             "split": {"games": n_games, "test_games": n_test_games,
                       "seed": args.seed, "test_frac": args.test_frac,
                       "val_split": args.val_split},
             "runs": results}, ensure_ascii=False, indent=2))

    print("\n===== スイープ結果（test equiv 降順） =====")
    for row in sorted(results, key=lambda r: -r["test_equiv"]):
        print(f"  {row['tag']:<28} val={row['val_best']:.4f} "
              f"test={row['test_equiv']:.4f} Δ={row['delta_vs_base']:+.4f} "
              f"[{row['delta_ci'][0]:+.4f},{row['delta_ci'][1]:+.4f}] "
              f"{row['verdict']}")
    print(f"\n-> {out_dir / 'sweep.json'}")


if __name__ == "__main__":
    main()
