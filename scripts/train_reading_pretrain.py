#!/usr/bin/env python
"""層2マルチタスク事前学習（盤面読みライン C3・フェーズ2）。

損失 = 蒸留（自デッキ・教師スコアsoft目標, soft_distill_v3.train.batch_loss）
     + Σ λ_t · 補助タスク損失（(a)アーキ / (b)隠れ手札 / (c)次手 / (d)サイド収支）

データフロー（混合ステップ方式）:
  蒸留 414,800 sample（全量RAM・試合単位でtrain/val分割）─┐
                                                          ├→ 1 step = 蒸留1バッチ
  補助 1.32Mレコード（shardストリーミング・無限循環）  ──┘   + 補助1バッチを同時にbackward
  → 両ソースとも「1パス終了で再シャッフルして続行」なので枯れない。
  epoch は補助側の1パス（=131 shard走査）で定義する。

非劣性ガード: val蒸留equiv < 0.965 の checkpoint は納品しない。
best = ガードを満たす中で補助val合計loss最小（eval毎に判定）。

λ 自動正規化(--auto-lambda): 初期モデルで各タスクの損失スケール L_t0 を実測し、
  λ_t = share_t × (aux_ratio × L_distill0) / L_t0
  とする（補助の合計寄与 ≈ aux_ratio × 蒸留損失 から開始し、タスク間は share 比）。

チェックポイント形式: SoftDistillV3.checkpoint() 準拠 + "aux_heads" 別キー。
  → C1 の load_checkpoint / FrozenEncoder がそのまま読める（h抽出互換）。
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import numpy as np
import torch

from ptcg_rl.board_reading.pretrain.data import (
    AuxLabels, ShardStream, build_arch_vocab, collate_aux_labels,
    load_all_samples,
)
from ptcg_rl.board_reading.pretrain.heads import (
    AuxHeads, aux_losses, aux_metrics,
)
from ptcg_rl.soft_distill_v3.features import SCHEMA_VERSION
from ptcg_rl.soft_distill_v3.model import collate_v3, load_checkpoint
from ptcg_rl.soft_distill_v3.train import (
    TrainConfig, batch_loss, split_by_game,
)
from ptcg_rl.utils.logging import TBLogger

AUX_TASKS = ("arch", "hand", "next_type", "next_card",
             "prize2", "prize4", "result")
DEFAULT_SHARES = {
    "arch": 0.15, "hand": 0.40, "next_type": 0.15, "next_card": 0.10,
    "prize2": 0.07, "prize4": 0.07, "result": 0.06,
}


def _cycle_distill(samples: list[dict], idx: list[int], batch_size: int,
                   rng: random.Random):
    """蒸留バッチの無限イテレータ（1パス毎に再シャッフル）。"""
    while True:
        rng.shuffle(idx)
        for start in range(0, len(idx), batch_size):
            chosen = idx[start:start + batch_size]
            if len(chosen) >= batch_size // 2:
                yield [samples[i] for i in chosen]


@torch.no_grad()
def eval_distill(net, samples, idx, cfg, device, cap=20000):
    net.eval()
    sums, count = {}, 0
    use = idx[:cap]
    for start in range(0, len(use), cfg.batch_size):
        chosen = use[start:start + cfg.batch_size]
        b = collate_v3([samples[i] for i in chosen], device)
        _, stats = batch_loss(net, b, cfg)
        for k, v in stats.items():
            sums[k] = sums.get(k, 0.0) + v * len(chosen)
        count += len(chosen)
    net.train()
    return {k: v / max(count, 1) for k, v in sums.items()}


@torch.no_grad()
def eval_aux(net, heads, val_samples, arch_vocab, device, batch_size,
             lambdas, hand_pos_weight=32.0, cap=20000):
    net.eval()
    heads.eval()
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    metric_sums: dict[str, float] = {}
    n_batches = 0
    for start in range(0, min(len(val_samples), cap), batch_size):
        chunk = val_samples[start:start + batch_size]
        b = collate_v3(chunk, device)
        lab = collate_aux_labels(chunk, arch_vocab).to(device)
        h = net.state_embed(b)
        losses, cnts = aux_losses(heads, h, lab, hand_pos_weight)
        for k in AUX_TASKS:
            sums[k] = sums.get(k, 0.0) + float(losses[k]) * cnts[k]
            counts[k] = counts.get(k, 0) + cnts[k]
        for k, v in aux_metrics(heads, h, lab).items():
            metric_sums[k] = metric_sums.get(k, 0.0) + v
        n_batches += 1
    net.train()
    heads.train()
    out = {k: sums[k] / max(counts.get(k, 0), 1) for k in AUX_TASKS}
    out["aux_weighted_total"] = sum(lambdas[k] * out[k] for k in AUX_TASKS)
    for k, v in metric_sums.items():
        out[k] = v / max(n_batches, 1)
    return out


def self_test(net, heads, arch_vocab, val_samples, device) -> None:
    """マスクの有効性テスト: マスク対象が混ざっても損失寄与が厳密に0である証拠。

    known/欠測混在バッチの (known部分のみの損失×有効数) と
    (混在バッチ全体の損失×有効数) が一致することを実測で示す。
    """
    known = [s for s in val_samples if s.get("lab_opp_hand_ids") is not None][:16]
    missing = [s for s in val_samples if s.get("lab_opp_hand_ids") is None][:16]
    sent = [s for s in val_samples if int(s.get("lab_next_opp_type", -1)) == -1][:16]
    nonsent = [s for s in val_samples
               if int(s.get("lab_next_opp_type", -1)) != -1][:16]
    assert missing and sent, "検定用の欠測/センチネルレコードが見つからない"

    def hand_sum(chunk):
        b = collate_v3(chunk, device)
        lab = collate_aux_labels(chunk, arch_vocab).to(device)
        h = net.state_embed(b)
        losses, cnts = aux_losses(heads, h, lab)
        return float(losses["hand"]) * cnts["hand"], cnts["hand"], \
            float(losses["next_type"]) * cnts["next_type"], cnts["next_type"]

    net.eval(); heads.eval()
    with torch.no_grad():
        hk, nk, _, _ = hand_sum(known)
        hm, nm, _, _ = hand_sum(known + missing)
        assert nm == nk, f"(b) 欠測が有効数に混入: {nk} vs {nm}"
        assert abs(hm - hk) < 1e-3 * max(abs(hk), 1.0), \
            f"(b) 欠測レコードが損失に寄与している: {hk} vs {hm}"
        _, _, tk, ck = hand_sum(nonsent)
        _, _, tm, cm = hand_sum(nonsent + sent)
        assert cm == ck, f"(c) センチネルが有効数に混入: {ck} vs {cm}"
        assert abs(tm - tk) < 1e-3 * max(abs(tk), 1.0), \
            f"(c) センチネルが損失に寄与している: {tk} vs {tm}"
        # 全欠測バッチでも損失0で落ちない
        b = collate_v3(missing, device)
        lab = collate_aux_labels(missing, arch_vocab).to(device)
        losses, cnts = aux_losses(heads, net.state_embed(b), lab)
        assert cnts["hand"] == 0 and float(losses["hand"]) == 0.0
    net.train(); heads.train()
    print("[self-test] PASS: (b)欠測マスク / (c)センチネルマスク の寄与は厳密に0")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--distill-glob",
                    default=str(_REPO / "data/expert_soft_v3/HydrapplePathA/shard_*.pt"))
    ap.add_argument("--corpus-dir",
                    default=str(_REPO / "data/board_reading/pretrain"))
    ap.add_argument("--init-ckpt",
                    default=str(_REPO / "decks/HydrapplePathA/models/bc_soft_distill_pathA_v3_2.pt"))
    ap.add_argument("--out-dir",
                    default=str(_REPO / "decks/HydrapplePathA/models/reading_pretrain"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aux-ratio", type=float, default=0.5,
                    help="補助損失合計の初期寄与 = aux_ratio × 蒸留損失")
    ap.add_argument("--lambdas", default=None,
                    help='JSON文字列で明示指定（省略時 --auto-lambda 動作）')
    ap.add_argument("--equiv-floor", type=float, default=0.965)
    ap.add_argument("--hand-pos-weight", type=float, default=32.0)
    ap.add_argument("--distill-limit", type=int, default=None)
    ap.add_argument("--corpus-max-shards", type=int, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="蒸留2万+補助5shard・1000step・self-test付き")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.distill_limit = args.distill_limit or 20000
        args.corpus_max_shards = args.corpus_max_shards or 5
        args.steps = min(args.steps, 1000)
        args.eval_every = min(args.eval_every, 200)

    device = args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    rng = random.Random(args.seed)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- データ ----
    print(f"[pretrain] 蒸留データ読込: {args.distill_glob}", flush=True)
    distill = load_all_samples(args.distill_glob, schema=None,
                               limit=args.distill_limit)
    d_train, d_val = split_by_game(distill, val_split=0.05, seed=args.seed)
    print(f"[pretrain] 蒸留 {len(distill)} (train={len(d_train)} val={len(d_val)})",
          flush=True)

    manifest = json.loads((Path(args.corpus_dir) / "manifest.json").read_text())
    arch_vocab = build_arch_vocab(manifest)
    aux_stream = iter(ShardStream(f"{args.corpus_dir}/train", args.batch_size,
                                  seed=args.seed,
                                  max_shards=args.corpus_max_shards))
    # val は全量読み→乱択2万（先頭shardだけ取ると初期エピソードのアーキに
    # 偏る。スモークで実測: 先頭2万はイワパレス系ばかりで recall@k が常に0）
    aux_val_all = load_all_samples(f"{args.corpus_dir}/val/shard_*.pt")
    aux_val = random.Random(args.seed).sample(
        aux_val_all, min(20000, len(aux_val_all)))
    del aux_val_all
    print(f"[pretrain] 補助 arch語彙={len(arch_vocab)} val={len(aux_val)}",
          flush=True)

    # ---- モデル ----
    net, payload = load_checkpoint(args.init_ckpt, device)
    net.train()
    heads = AuxHeads(net.config.hidden_dim, len(arch_vocab)).to(device)
    heads.train()
    d_cfg = TrainConfig(batch_size=args.batch_size)  # soft蒸留の既定重みを踏襲

    if args.self_test_only or args.smoke:
        self_test(net, heads, arch_vocab, aux_val, device)
        if args.self_test_only:
            return

    # ---- λ 決定（実測スケール正規化） ----
    if args.lambdas:
        lambdas = json.loads(args.lambdas)
    else:
        with torch.no_grad():
            db = collate_v3([distill[i] for i in d_train[:args.batch_size]],
                            device)
            _, d_stats = batch_loss(net, db, d_cfg)
            ab = next(aux_stream)
            b = collate_v3(ab, device)
            lab = collate_aux_labels(ab, arch_vocab).to(device)
            losses, _ = aux_losses(heads, net.state_embed(b), lab,
                                   args.hand_pos_weight)
        l_d0 = d_stats["loss"]
        lambdas = {
            k: DEFAULT_SHARES[k] * args.aux_ratio * l_d0
            / max(float(losses[k]), 1e-3)
            for k in AUX_TASKS
        }
        print(f"[pretrain] auto-λ: L_distill0={l_d0:.3f} "
              + " ".join(f"{k}={lambdas[k]:.4f}(L0={float(losses[k]):.3f})"
                         for k in AUX_TASKS), flush=True)

    opt = torch.optim.AdamW(
        list(net.parameters()) + list(heads.parameters()),
        lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    tb = TBLogger(out / "tb")
    csv_path = out / ("metrics_smoke.csv" if args.smoke else "metrics.csv")
    csv_f = open(csv_path, "w", newline="")
    csv_w = None

    d_iter = _cycle_distill(distill, list(d_train), args.batch_size, rng)
    best = {"score": float("inf"), "step": -1, "equiv": 0.0}
    t0 = time.time()
    running: dict[str, float] = {}

    for step in range(1, args.steps + 1):
        db = collate_v3(next(d_iter), device)
        d_loss, d_stats = batch_loss(net, db, d_cfg)

        ab = next(aux_stream)
        b = collate_v3(ab, device)
        lab = collate_aux_labels(ab, arch_vocab).to(device)
        h = net.state_embed(b)
        a_losses, _ = aux_losses(heads, h, lab, args.hand_pos_weight)
        a_total = sum(lambdas[k] * a_losses[k] for k in AUX_TASKS)

        loss = d_loss + a_total
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(net.parameters()) + list(heads.parameters()), args.grad_clip)
        opt.step()
        sched.step()

        running["distill"] = running.get("distill", 0.0) + float(d_loss.detach())
        running["aux"] = running.get("aux", 0.0) + float(a_total.detach())
        for k in AUX_TASKS:
            running[k] = running.get(k, 0.0) + float(a_losses[k].detach())

        if step % args.eval_every == 0:
            dv = eval_distill(net, distill, d_val, d_cfg, device)
            av = eval_aux(net, heads, aux_val, arch_vocab, device,
                          args.batch_size, lambdas, args.hand_pos_weight)
            n = args.eval_every
            row = {
                "step": step,
                "train_distill": running.get("distill", 0.0) / n,
                "train_aux": running.get("aux", 0.0) / n,
                **{f"train_{k}": running.get(k, 0.0) / n for k in AUX_TASKS},
                "val_distill_loss": dv["loss"],
                "val_equiv": dv["equiv_acc"],
                "val_strict": dv["strict_acc"],
                **{f"val_{k}": av[k] for k in AUX_TASKS},
                "val_aux_total": av["aux_weighted_total"],
                **{f"val_{k}": v for k, v in av.items()
                   if k not in AUX_TASKS and k != "aux_weighted_total"},
                "sec": round(time.time() - t0, 1),
            }
            running = {}
            if csv_w is None:
                csv_w = csv.DictWriter(csv_f, fieldnames=list(row))
                csv_w.writeheader()
            csv_w.writerow(row)
            csv_f.flush()
            for k, v in row.items():
                if k != "step":
                    tb.log_scalar(f"pretrain/{k}", float(v), step)
            guard = dv["equiv_acc"] >= args.equiv_floor
            marker = ""
            if guard and av["aux_weighted_total"] < best["score"]:
                best = {"score": av["aux_weighted_total"], "step": step,
                        "equiv": dv["equiv_acc"]}
                ck = net.checkpoint(
                    train_config={"lambdas": lambdas, "lr": args.lr,
                                  "steps": args.steps, "step": step,
                                  "init_ckpt": args.init_ckpt,
                                  "hand_pos_weight": args.hand_pos_weight},
                    best_val=dv["loss"], epoch=step, schema=SCHEMA_VERSION)
                ck["aux_heads"] = heads.state_dict()
                ck["aux_arch_vocab"] = arch_vocab
                ck["val_metrics"] = row
                name = "reading_pretrain_smoke.pt" if args.smoke \
                    else "reading_pretrain_best.pt"
                tmp = out / (name + ".tmp")
                torch.save(ck, tmp)
                tmp.replace(out / name)
                marker = " *best"
            print(f"[pretrain] step={step}/{args.steps} "
                  f"d={row['train_distill']:.4f} aux={row['train_aux']:.4f} "
                  f"| val_equiv={dv['equiv_acc']:.4f}"
                  f"{'(GUARD-NG)' if not guard else ''} "
                  f"val_aux={av['aux_weighted_total']:.4f} "
                  f"hand={av['hand']:.4f} arch={av['arch']:.4f} "
                  f"({row['sec']:.0f}s){marker}", flush=True)

    csv_f.close()
    print(f"[pretrain] 完了: best step={best['step']} "
          f"aux_total={best['score']:.4f} equiv={best['equiv']:.4f} "
          f"VRAM={torch.cuda.max_memory_allocated() / 2**30:.1f}GB"
          if device.startswith("cuda") else "", flush=True)


if __name__ == "__main__":
    main()
