#!/usr/bin/env python
"""腕B（全パラFT）のスイープ + 2腕共通の「推論忠実」評価（H1/T3）。

**なぜ腕Bを別スクリプトにするか**: 腕Aは `train_human_lora.py`（＝`train()`）を
そのまま使うが、腕Bには `train()` に無い条件が2つ要る:
  1. **土台へのKLアンカー**（Δ=0土台の出力分布へのKL項）
  2. 土台からのパラメータ移動量など、全パラFT固有の診断
`TrainConfig` にKL項は無く、凍結ファイルは触らないため、ここに学習ループを持つ。
**損失本体は凍結側の `hard_batch_loss` をそのまま呼ぶ**ので、腕Aと腕Bで
policy/count/value の定義は同一である（違うのはKL項と学習対象パラメータだけ）。

**推論忠実条件（親の条件1）**
`collate_v3` は count バイアスを `len(sample["selected"])` から作る。学習・評価で
`selected` に人間ラベルを渡すと、**正解の枚数が teacher_beta=4.0 のバイアスとして
入力に混ざる**（推論時はそこに教師の枚数が入るので、学習時と入力が違う）。
そこで主報告は `teacher_count` を教師の枚数にした条件で測る。
**差し替えるのは count バイアスの入力だけで、突き合わせる正解ラベルは人間のまま**
（教師に差し替えたら「教師との一致率」を測ってしまう）。`_ASSERT_TRUTH_IS_HUMAN`
でこれを実装上固定している。

**報告しないもの（親の条件2）**: `count_acc`。リークあり条件では答えを見ているだけで
100%になる。`count_weight=0.5` の項は実質ゼロ損失＝実効的には score + value しか
学習していない。

使い方:
  OMP_NUM_THREADS=1 .venv/bin/python scripts/run_human_lora_sweep.py \
      --data "data/human_replay/pathA_user112/shard_*.pt" \
      --base decks/HydrapplePathA/models/g2/base_delta0.pt \
      --out-dir decks/HydrapplePathA/models/human_lora/armB --device cuda:1
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
if str(_REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO / "scripts"))

# 「正解ラベルは人間のまま」を実装上固定するための番兵（親の条件1）
_ASSERT_TRUTH_IS_HUMAN = "selected"


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt(x) -> str:
    return "—" if x is None else f"{x:.3f}"


def _wide_targets():
    from ptcg_rl.soft_distill_v3.lora import WIDE_TARGETS
    return WIDE_TARGETS


# ---------------------------------------------------------------------------
# 共通分割（全腕で同一。腕Aの train_human_lora.py と同じ関数・同じ seed を使う）
# ---------------------------------------------------------------------------

def shared_split(samples: list[dict], seed: int, test_frac: float,
                 val_split: float) -> dict:
    """test / train / val を**試合単位**で切る。

    腕Aは `split_games(samples, test_frac, seed)` で test を切り、残りを
    `train()` 内の `split_by_game(tv, val_split, seed)` で train/val に割る。
    腕Bもまったく同じ2段で切ることで、**2腕が同一の train/val/test を見る**。
    """
    from ptcg_rl.soft_distill_v3.train import split_by_game
    from train_human_lora import split_games

    trainval, test = split_games(samples, test_frac, seed)
    tv_samples = [samples[i] for i in trainval]
    tr_local, val_local = split_by_game(tv_samples, val_split, seed)
    return {
        "trainval": trainval,
        "test": test,
        "train": [trainval[i] for i in tr_local],
        "val": [trainval[i] for i in val_local],
    }


# ---------------------------------------------------------------------------
# 評価: equiv acc（推論忠実 / リークあり の2条件）
# ---------------------------------------------------------------------------

def equiv_correct(net, samples: list[dict], indices: list[int], device: str,
                  faithful: bool, batch_size: int = 256) -> np.ndarray:
    """各決定が「等価グループ単位で人間と一致したか」を 0/1 で返す。

    faithful=True のとき、**前向き計算に渡す `selected` だけ**を教師の選択に
    差し替える（＝`collate_v3` が作る count バイアスを推論時と同じにする）。
    突き合わせる正解は常に人間の `selected`。
    """
    import torch

    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import collate_v3, topk_stable

    out = np.zeros(len(indices), dtype=np.float64)
    was_training = net.training
    net.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            chosen = indices[start:start + batch_size]
            chunk = [samples[i] for i in chosen]
            fwd = ([{**s, "selected": list(s["teacher_selected"])} for s in chunk]
                   if faithful else chunk)
            logits, count_logits, _ = net(collate_v3(fwd, device))
            for j, sample in enumerate(chunk):
                # 正解は必ず人間ラベル（faithful でも差し替えない）
                truth = list(sample[_ASSERT_TRUTH_IS_HUMAN])
                n = len(sample["candidate_type_ids"])
                lo = max(0, int(sample["min_count"]))
                hi = min(int(sample["max_count"]), n, V3.MAX_SELECT_COUNT)
                mask = torch.zeros_like(count_logits[j], dtype=torch.bool)
                mask[lo:hi + 1] = True
                k = int(count_logits[j].masked_fill(~mask, -1e9).argmax().item())
                pred = [] if k <= 0 else topk_stable(logits[j, :n], k)
                equiv = sample["equiv_ids"]
                out[start + j] = float(
                    tuple(sorted(int(equiv[i]) for i in pred))
                    == tuple(sorted(int(equiv[i]) for i in truth))
                )
    if was_training:
        net.train()
    return out


def strata(samples: list[dict], indices: list[int], correct: np.ndarray,
           seed: int) -> dict:
    """文脈別・行動別の内訳（総合の equiv acc だけでは何も言えないため）。"""
    from train_human_lora import bootstrap_ci

    out: dict[str, dict] = {}

    def add(name: str, positions: list[int]) -> None:
        if not positions:
            out[name] = {"n": 0, "acc": None, "ci": None}
            return
        sub_idx = [indices[p] for p in positions]
        mean, lo, hi = bootstrap_ci(samples, sub_idx, correct[positions], seed=seed)
        out[name] = {"n": len(positions), "acc": mean, "ci": [lo, hi]}

    by_ctx: dict[str, list[int]] = {}
    for p, idx in enumerate(indices):
        by_ctx.setdefault(samples[idx]["select_context_name"], []).append(p)
    for ctx, pos in sorted(by_ctx.items(), key=lambda kv: -len(kv[1])):
        add(f"ctx:{ctx}", pos)

    # にげる（SWITCH文脈）は F6/F7 の主題。人間194件・教師との一致は少ない
    add("action:RETREAT(SWITCH)", by_ctx.get("SWITCH", []))
    return out


# ---------------------------------------------------------------------------
# 行動タイプ別の再現（F6/F7 にげる・F8 キチキギスex）
# ---------------------------------------------------------------------------

OPT_RETREAT = 12          # にげるの宣言は MAIN 文脈に type=12 で出る
FEZANDIPITI_EX = 140      # キチキギスex（rulebase の Fezandipiti_ex）


def predict_selection(net, samples: list[dict], indices: list[int], device: str,
                      batch_size: int = 256) -> list[list[int]]:
    """推論忠実条件での予測選択列（行動タイプ別の集計に使う）。"""
    import torch

    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import collate_v3, topk_stable

    preds: list[list[int]] = []
    net.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            chunk = [samples[i] for i in indices[start:start + batch_size]]
            fwd = [{**s, "selected": list(s["teacher_selected"])} for s in chunk]
            logits, count_logits, _ = net(collate_v3(fwd, device))
            for j, s in enumerate(chunk):
                n = len(s["candidate_type_ids"])
                lo = max(0, int(s["min_count"]))
                hi = min(int(s["max_count"]), n, V3.MAX_SELECT_COUNT)
                mask = torch.zeros_like(count_logits[j], dtype=torch.bool)
                mask[lo:hi + 1] = True
                k = int(count_logits[j].masked_fill(~mask, -1e9).argmax().item())
                preds.append([] if k <= 0 else topk_stable(logits[j, :n], k))
    return preds


#: この母数の定義。H2 のターン単位指標と**名前が同じで母集団が違う**ため、
#: 数字を出すときは必ずこの文言を添える（本ラインで既に3回起きた取り違えの型）。
DENOMINATOR_NOTE = (
    "決定単位。分母は『その行動が候補に並んだ決定数』であって、ターン数ではない。"
    "実測で決定単位の分母はターン単位の約4.2倍（test 540決定/22試合=24.5 per試合 "
    "vs 親のターン単位 650ターン/112試合=5.8 per試合）。"
    "**H2 の retreat_take_rate（ターン単位）とは母集団が違い比較不能。**"
)


def action_rates(samples: list[dict], indices: list[int],
                 preds: list[list[int]]) -> dict:
    """にげる / キチキギスex を「選べた場面でどれだけ選んだか」で測る。

    equiv acc は総合値なので、狙った行動が動いたかは分からない。ここでは
    **選択肢に出ていた決定だけ**を母数にして、人間・モデルそれぞれの採用率を出す。

    **母数は決定単位**（`DENOMINATOR_NOTE`）。H2 のターン単位 take_rate とは
    別物なので、同じ表に並べてはならない。
    """
    def rates(avail_fn, chose_fn) -> dict:
        avail = [p for p, i in enumerate(indices) if avail_fn(samples[i])]
        if not avail:
            return {"n_available": 0}
        h = [chose_fn(samples[indices[p]], list(samples[indices[p]]["selected"]))
             for p in avail]
        m = [chose_fn(samples[indices[p]], preds[p]) for p in avail]
        human = sum(h)
        model = sum(m)
        both = sum(1 for a, b in zip(h, m) if a and b)
        # 偽陽性: 人間が採らなかった場面でモデルが採った割合。再現率だけを見ると
        # 「常に採る」方策が満点になるので、必ず対で報告する。
        neg = len(avail) - human
        fp = sum(1 for a, b in zip(h, m) if (not a) and b)
        return {
            "n_available": len(avail),
            "human_take": human, "human_rate": human / len(avail),
            "model_take": model, "model_rate": model / len(avail),
            # 人間が採った場面でモデルも採った割合（再現率）
            "recall": (both / human) if human else None,
            "recall_hits": both, "recall_n": human,
            "false_positive": (fp / neg) if neg else None,
            "fp_hits": fp, "fp_n": neg,
        }

    def has_type(s, t):
        return t in [int(x) for x in s["candidate_type_ids"]]

    def chose_type(s, sel, t):
        return any(int(s["candidate_type_ids"][a]) == t for a in sel)

    def has_card(s, cid):
        return cid in [int(x) for x in s["candidate_source_card_ids"]]

    def chose_card(s, sel, cid):
        return any(int(s["candidate_source_card_ids"][a]) == cid for a in sel)

    return {
        "_denominator": DENOMINATOR_NOTE,
        "retreat": rates(lambda s: has_type(s, OPT_RETREAT),
                         lambda s, sel: chose_type(s, sel, OPT_RETREAT)),
        "fezandipiti_ex": rates(lambda s: has_card(s, FEZANDIPITI_EX),
                                lambda s, sel: chose_card(s, sel,
                                                          FEZANDIPITI_EX)),
    }


def actions_train_and_test(net, samples: list[dict], split: dict,
                           device: str) -> dict:
    """train の**当てはめ**と test の**汎化**を分けて出す。

    診断としては train が先に効く: train でも土台とほぼ同じなら、その方策は
    そもそも「にげる」を学んでいない（＝G2 を待たずに結論が出る）。
    train で大きく再現できているのに test で戻るなら、それは暗記である。
    """
    out = {}
    for name in ("train", "test"):
        idx = split[name]
        out[name] = action_rates(samples, idx,
                                 predict_selection(net, samples, idx, device))
        out[name]["n_decisions"] = len(idx)
        out[name]["n_games"] = len({int(samples[i]["game_id"]) for i in idx})
    return out


# ---------------------------------------------------------------------------
# 腕B: 全パラFT（KLアンカーつき）
# ---------------------------------------------------------------------------

def kl_to_base(logits, base_logits, mask):
    """土台の出力分布へのKL（候補マスク内のみ）。

    全パラFTは**教師を写している胴体まで動かす**ので、土台から離れすぎると
    `teacher_alpha` の効き方そのものが変わる。KLで土台へ引き戻す条件を作る。
    """
    import torch
    import torch.nn.functional as F

    neg = torch.finfo(logits.dtype).min
    lp = F.log_softmax(logits.masked_fill(~mask, neg), dim=-1)
    with torch.no_grad():
        bp = F.softmax(base_logits.masked_fill(~mask, neg), dim=-1)
        bp = bp * mask
    return (bp * (torch.log(bp.clamp_min(1e-12)) - lp) * mask).sum(-1).mean()


def tensor_drift(before: dict, net) -> list[dict]:
    """土台からのテンソル別ノルム変化（何本が実際に動いたか）。"""
    import torch

    rows = []
    for name, p in net.named_parameters():
        if name not in before:
            continue
        b = before[name]
        d = float(torch.linalg.vector_norm(p.detach().cpu() - b))
        rows.append({
            "tensor": name,
            "base_norm": float(torch.linalg.vector_norm(b)),
            "delta_norm": d,
            "rel": d / max(float(torch.linalg.vector_norm(b)), 1e-12),
        })
    rows.sort(key=lambda r: -r["rel"])
    return rows


def train_arm_b(cfg_row: dict, samples: list[dict], split: dict, base_path: str,
                device: str, save_path: Path, seed: int) -> dict:
    import torch

    from ptcg_rl.soft_distill_v3.model import collate_v3, load_checkpoint
    from ptcg_rl.soft_distill_v3.train import TrainConfig, compute_loss

    torch.manual_seed(seed)
    np.random.seed(seed)

    net, _ = load_checkpoint(base_path, device)
    base_net, _ = load_checkpoint(base_path, device)
    base_net.eval()
    for p in base_net.parameters():
        p.requires_grad_(False)

    before = {n: p.detach().cpu().clone() for n, p in net.named_parameters()}
    alpha0 = float(net.teacher_alpha.detach())
    beta0 = float(net.teacher_beta.detach())

    train_cfg = TrainConfig(
        mode="hard",
        epochs=int(cfg_row["epochs"]),
        batch_size=128,
        lr=float(cfg_row["lr"]),
        weight_decay=float(cfg_row["wd"]),
        value_weight=float(cfg_row.get("value_weight", 0.1)),
        select_metric="equiv_acc",
        seed=seed,
    )
    kl_coef = float(cfg_row["kl"])

    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=train_cfg.lr,
                            weight_decay=train_cfg.weight_decay)
    n_updates = max(1, (len(split["train"]) // train_cfg.batch_size + 1)
                    * train_cfg.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_updates)

    rng = np.random.default_rng(seed)
    history: list[dict] = []
    best = {"val": -float("inf"), "epoch": -1}
    for epoch in range(1, train_cfg.epochs + 1):
        order = rng.permutation(len(split["train"]))
        tr_loss = tr_kl = 0.0
        nb = 0
        for st in range(0, len(order), train_cfg.batch_size):
            chosen = [split["train"][i] for i in order[st:st + train_cfg.batch_size]]
            batch = collate_v3([samples[i] for i in chosen], device)
            loss, _ = compute_loss(net, batch, train_cfg)
            kl = torch.zeros((), device=loss.device)
            if kl_coef > 0.0:
                logits, _, _ = net(batch)
                with torch.no_grad():
                    base_logits, _, _ = base_net(batch)
                kl = kl_to_base(logits, base_logits, batch.candidate_mask)
                loss = loss + kl_coef * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), train_cfg.grad_clip)
            opt.step()
            sched.step()
            tr_loss += float(loss.detach())
            tr_kl += float(kl.detach())
            nb += 1

        # val は主報告と同じ「推論忠実」条件で測る（親の条件1）
        v = equiv_correct(net, samples, split["val"], device, faithful=True).mean()
        t = equiv_correct(net, samples, split["train"][:len(split["val"])],
                          device, faithful=True).mean()
        history.append({"epoch": epoch, "train_loss": tr_loss / max(nb, 1),
                        "kl": tr_kl / max(nb, 1), "val_equiv": float(v),
                        "train_equiv": float(t), "gap": float(t - v)})
        print(f"  epoch {epoch:>2}/{train_cfg.epochs} loss={tr_loss / max(nb, 1):.4f} "
              f"kl={tr_kl / max(nb, 1):.4f} train_equiv={t:.4f} val_equiv={v:.4f} "
              f"gap={t - v:+.4f}", flush=True)
        if v > best["val"]:
            best = {"val": float(v), "epoch": epoch}
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(net.checkpoint(best_val=float(v), epoch=epoch),
                       str(save_path))

    return {
        "val_best": best["val"],
        "best_epoch": best["epoch"],
        "history": history,
        "teacher_alpha": {"before": alpha0,
                          "after": float(net.teacher_alpha.detach())},
        "teacher_beta": {"before": beta0,
                         "after": float(net.teacher_beta.detach())},
        "drift_top": tensor_drift(before, net)[:12],
        "drift_moved": sum(1 for r in tensor_drift(before, net)
                           if r["rel"] > 1e-6),
        "drift_total": sum(1 for _ in net.named_parameters()),
    }


# F14: ログ同梱 README の本人レシピ（wd 3e-2 / 12ep / lr 1e-4）を必ず含める
GRID: list[dict] = [
    {"tag": "F14_owner_recipe", "lr": 1e-4, "wd": 3e-2, "epochs": 12, "kl": 0.0},
    {"tag": "lr1e-4_wd1e-2", "lr": 1e-4, "wd": 1e-2, "epochs": 12, "kl": 0.0},
    {"tag": "lr3e-5_wd3e-2", "lr": 3e-5, "wd": 3e-2, "epochs": 12, "kl": 0.0},
    {"tag": "lr3e-5_wd1e-2", "lr": 3e-5, "wd": 1e-2, "epochs": 12, "kl": 0.0},
    # KLアンカーあり（土台へ引き戻す条件）。係数は0.0と正値の2条件が必須。
    {"tag": "F14_kl0.1", "lr": 1e-4, "wd": 3e-2, "epochs": 12, "kl": 0.1},
    {"tag": "F14_kl1.0", "lr": 1e-4, "wd": 3e-2, "epochs": 12, "kl": 1.0},
    # W5: value_weight=0（終端±1だけの value を切った条件・任意）
    {"tag": "F14_value0", "lr": 1e-4, "wd": 3e-2, "epochs": 12, "kl": 0.0,
     "value_weight": 0.0},
]


def cross_validate(args) -> None:
    """腕A/腕Bの**勝者レシピ1本ずつだけ**を5分割の試合単位CVに掛ける。

    test 1,630決定（22試合）では実効分解能が 1/1630 = 0.06pt しかなく、
    腕どうしの対応差が2σ未満で埋もれる。out-of-fold を全試合ぶんプールすれば
    実効 n が 8,030決定/112試合になり、CIは約2.2倍狭くなる。

    **CV内部でハイパラ選択は一切しない**（レシピは外から固定して渡す）ので、
    分割をまたいだ選択リークは構造的に起きない。各foldの学習側から val を
    切って早期打ち切りにだけ使う。
    """
    import random

    import torch

    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.model import ModelConfig, load_checkpoint
    from ptcg_rl.soft_distill_v3.train import TrainConfig, split_by_game, train
    from train_human_lora import bootstrap_ci

    samples = load_human_samples(args.data)
    games = sorted({int(s["game_id"]) for s in samples})
    rng = random.Random(args.seed)
    shuffled = list(games)
    rng.shuffle(shuffled)
    folds = [set(shuffled[i::args.cv_folds]) for i in range(args.cv_folds)]
    out_dir = Path(args.out_dir) / "cv"
    out_dir.mkdir(parents=True, exist_ok=True)

    recipe_a = json.loads(args.cv_arm_a)   # {"r":4,"lr":3e-4,"targets":"wide","epochs":40}
    recipe_b = json.loads(args.cv_arm_b)   # {"lr":1e-4,"wd":1e-2,"epochs":12,"kl":0.0}
    print(f"[cv] 腕A レシピ {recipe_a}\n[cv] 腕B レシピ {recipe_b}")
    print(f"[cv] {args.cv_folds}分割・{len(games)}試合 "
          f"（各foldのout-of-foldを最後にプールする）")

    base_net, _ = load_checkpoint(args.base, args.device)
    pooled: dict[str, np.ndarray] = {
        k: np.zeros(len(samples)) for k in ("base", "armA", "armB")}
    covered = np.zeros(len(samples), dtype=bool)
    fold_diag: list[dict] = []

    for f, test_games in enumerate(folds, 1):
        te = [i for i, s in enumerate(samples)
              if int(s["game_id"]) in test_games]
        tv = [i for i, s in enumerate(samples)
              if int(s["game_id"]) not in test_games]
        tv_samples = [samples[i] for i in tv]
        print(f"\n===== fold {f}/{len(folds)}  "
              f"test {len(te)}決定/{len(test_games)}試合 =====", flush=True)

        pooled["base"][te] = equiv_correct(base_net, samples, te, args.device,
                                           faithful=True)

        # --- 腕A（LoRA・凍結側の train() をそのまま使う） ---
        save_a = out_dir / f"armA_fold{f}.pt"
        cfg_a = TrainConfig(
            mode="hard", select_metric="equiv_acc",
            epochs=int(recipe_a.get("epochs", 40)), batch_size=128,
            lr=float(recipe_a["lr"]), weight_decay=1e-4,
            val_split=args.val_split, seed=args.seed,
            early_stop_patience=int(recipe_a.get("patience", 6)),
            lora_enabled=True, lora_r=int(recipe_a["r"]),
            lora_alpha=int(recipe_a["r"]) * 2,
            lora_targets=(_wide_targets()
                          if recipe_a.get("targets") == "wide" else None),
        )
        init_a, _ = load_checkpoint(args.base, args.device)
        train(samples=tv_samples, model_cfg=ModelConfig(), train_cfg=cfg_a,
              save_path=str(save_a), device=args.device, init_net=init_a)
        net_a, _ = load_checkpoint(str(save_a), args.device)
        pooled["armA"][te] = equiv_correct(net_a, samples, te, args.device,
                                           faithful=True)

        # --- 腕B（全パラFT・自前ループ） ---
        tr_local, val_local = split_by_game(tv_samples, args.val_split, args.seed)
        split_b = {"train": [tv[i] for i in tr_local],
                   "val": [tv[i] for i in val_local], "test": te}
        save_b = out_dir / f"armB_fold{f}.pt"
        train_arm_b({**recipe_b, "tag": f"cv{f}"}, samples, split_b, args.base,
                    args.device, save_b, args.seed)
        net_b, _ = load_checkpoint(str(save_b), args.device)
        pooled["armB"][te] = equiv_correct(net_b, samples, te, args.device,
                                           faithful=True)
        covered[te] = True

        # fold ごとの train/test 乖離。特定foldだけ極端なら、112試合という
        # 規模そのものの限界を示す材料になる（負の知見として価値がある）。
        tr_only = split_b["train"]
        fold_rec = {"fold": f, "n_test": len(te), "n_test_games": len(test_games)}
        for k, net in (("armA", net_a), ("armB", net_b), ("base", base_net)):
            fit = equiv_correct(net, samples, tr_only, args.device,
                                faithful=True).mean()
            te_acc = pooled[k][te].mean()
            rt = action_rates(samples, tr_only,
                              predict_selection(net, samples, tr_only,
                                                args.device))["retreat"]
            rs = action_rates(samples, te,
                              predict_selection(net, samples, te,
                                                args.device))["retreat"]
            fold_rec[k] = {
                "train_fit_equiv": float(fit), "test_equiv": float(te_acc),
                "gap": float(fit - te_acc),
                "retreat_recall_train": rt["recall"],
                "retreat_recall_test": rs["recall"],
                "retreat_fp_train": rt["false_positive"],
                "retreat_fp_test": rs["false_positive"],
            }
            print(f"  fold{f} {k:<5} train_fit={fit:.4f} test={te_acc:.4f} "
                  f"gap={fit - te_acc:+.4f} | RETREAT再現 train="
                  f"{_fmt(rt['recall'])} test={_fmt(rs['recall'])} "
                  f"偽陽性 test={_fmt(rs['false_positive'])}")
        fold_diag.append(fold_rec)

    idx = [i for i in range(len(samples)) if covered[i]]
    if len(idx) != len(samples):
        raise SystemExit(f"FAIL: out-of-fold が全決定を覆っていない "
                         f"({len(idx)}/{len(samples)})")

    res: dict = {"folds": args.cv_folds, "recipe_armA": recipe_a,
                 "recipe_armB": recipe_b, "n_decisions": len(idx),
                 "n_games": len(games), "fold_diagnostics": fold_diag,
                 "arms": {}}
    print(f"\n===== CV out-of-fold プール（{len(idx)}決定 / {len(games)}試合） =====")
    for k in ("base", "armA", "armB"):
        m, lo, hi = bootstrap_ci(samples, idx, pooled[k][idx], seed=args.seed)
        res["arms"][k] = {"acc": m, "ci": [lo, hi]}
        print(f"  {k:<5} equiv={m:.4f} [{lo:.4f}, {hi:.4f}]")
    for a, b in (("armA", "base"), ("armB", "base"), ("armB", "armA")):
        d, lo, hi = bootstrap_ci(samples, idx, pooled[a][idx] - pooled[b][idx],
                                 seed=args.seed)
        res[f"{a}_minus_{b}"] = {"delta": d, "ci": [lo, hi],
                                 "sigma": (hi - lo) / 3.92,
                                 "significant": bool(lo > 0 or hi < 0)}
        print(f"  {a} − {b} = {d:+.4f} [{lo:+.4f}, {hi:+.4f}] "
              f"{'有意' if (lo > 0 or hi < 0) else '有意でない'}")

    p = Path(args.cv_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {p}")


def _raw_observation_index(deck_csv: str, raw_dir: str) -> dict:
    """(game_id, decision_index) → 生の observation を引く索引を作る。

    盤面条件（HP・エネ数・ベンチ枚数・サイド差）は encode 後の特徴からは
    人間が読める形で復元できないので、**元のリプレイJSONを読み直す**。
    採番規則は `convert_human_logs.py` と同一でなければならない。
    """
    import json as _json
    import re as _re
    from collections import Counter as _Counter

    from ptcg_rl.data.episode_convert import episode_meta, iter_decisions

    deck = tuple(sorted(int(x) for x in Path(deck_csv).read_text().split()))
    pat = _re.compile(r"^episode-(?P<ts>\d{8}T\d{6})-\d{4}-(?P<opp>.+)-replay\.json$")
    index: dict[tuple[int, int], dict] = {}
    for path in sorted(Path(raw_dir).rglob("*-replay.json")):
        m = pat.match(path.name)
        if m is None:
            continue
        gid = int(m["ts"].replace("T", ""))
        ep = _json.loads(path.read_text(encoding="utf-8"))
        meta = episode_meta(ep)
        hits = [i for i in (0, 1) if meta.decks[i] == deck]
        if len(hits) != 1:
            raise SystemExit(f"FAIL: {path.name} の本人席が一意でない")
        for dec in iter_decisions(ep, hits[0]):
            index[(gid, dec.decision_index)] = dec.observation
    return index


def board_conditions(obs: dict) -> dict:
    """にげる判断に効く盤面条件を生の観測から取り出す。

    「相手の攻撃圏内か」は攻撃力データが観測に無く、カードDBを引く必要がある。
    ここでは**引かずに残HP割合で代用**し、真の被KO圏判定は未計算と明示する
    （測れていないものを測れたように書かない）。
    """
    cur = obs["current"]
    me = cur["players"][cur["yourIndex"]]
    op = cur["players"][1 - cur["yourIndex"]]
    act = me.get("active")
    act = act[0] if isinstance(act, list) and act else act
    if not act:
        return {}
    hp, mx = int(act.get("hp", 0)), max(1, int(act.get("maxHp", 1)))
    op_act = op.get("active")
    op_act = op_act[0] if isinstance(op_act, list) and op_act else op_act
    return {
        "card_id": int(act.get("id", -1)),
        "intact": hp >= mx,                      # F7: 人間の逃げの63%が無傷
        "hp_frac": round(hp / mx, 3),
        "energy_on_active": len(act.get("energyCards") or []),
        "bench": len(me.get("bench") or []),
        # 残サイド枚数は少ないほど有利。自分のリードは「相手の残 − 自分の残」
        "prize_lead": len(op.get("prize") or []) - len(me.get("prize") or []),
        "turn": int(cur.get("turn", 0)),
        "appeared_this_turn": bool(act.get("appearThisTurn", False)),
        "opp_active_id": int((op_act or {}).get("id", -1)),
    }


def threat_class(obs: dict) -> str:
    """相手バトル場が自分のバトル場をKOできるかを **圏内/圏外/不明** の3値で返す。

    判定は board_reading線の検証済み資産 `attack_table.threat_bound` を使う
    （39技・コーパス被覆95.07%・経験上界の破れ率0.0150%）。**読むだけ・改変しない。**

    運用規律（同線 D33/D36・親の条件）: **`has_unknown` が真なら確定を言わない。**
    未知の技が混じる局面で「圏内」と断定すると保守側に倒れないため、
    圏内・圏外いずれも主張せず `unknown` に落とす。
    """
    from ptcg_rl.board_reading.attack_table import threat_bound

    try:
        tb = threat_bound(obs)
    except Exception as e:                                   # noqa: BLE001
        return f"error:{type(e).__name__}"
    if tb.get("has_unknown"):
        return "unknown"
    return "in_range" if tb.get("ko_now") else "out_of_range"


def _summarize(rows: list[dict]) -> dict:
    """条件の分布を要約する（n が小さいので率と実数を必ず併記）。"""
    from collections import Counter as _Counter

    n = len(rows)
    if not n:
        return {"n": 0}
    intact = sum(1 for r in rows if r["intact"])
    return {
        "n": n,
        "intact_rate": round(intact / n, 3), "intact_n": intact,
        "hp_frac_mean": round(sum(r["hp_frac"] for r in rows) / n, 3),
        "energy_mean": round(sum(r["energy_on_active"] for r in rows) / n, 2),
        "energy_zero_rate": round(
            sum(1 for r in rows if r["energy_on_active"] == 0) / n, 3),
        "bench_mean": round(sum(r["bench"] for r in rows) / n, 2),
        "prize_lead_mean": round(sum(r["prize_lead"] for r in rows) / n, 2),
        "behind_rate": round(sum(1 for r in rows if r["prize_lead"] < 0) / n, 3),
        "turn_mean": round(sum(r["turn"] for r in rows) / n, 1),
        "top_cards": _Counter(r["card_id"] for r in rows).most_common(6),
        # 圏内/圏外/不明（unknown が混じる局面では確定を言わない）
        "threat": dict(_Counter(r.get("threat", "n/a") for r in rows).most_common()),
    }


def diagnose(args) -> None:
    """診断3（偽陽性の盤面条件）と診断1（対面別）。**追加対戦ゼロ。**

    焦点（親の指示）: 勝者が誤って逃げている39件が、F7 が示した人間の逃げ方
    （63%が無傷・オーガポン中心）と**同じ分布なのか別物なのか**。
    同じなら「人間の癖を強く出しすぎた」、別物なら「別の何かを学んだ」で
    意味がまったく違う。
    """
    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.model import load_checkpoint

    samples = load_human_samples(args.data)
    split = shared_split(samples, args.seed, args.test_frac, args.val_split)
    idx_obs = _raw_observation_index(args.deck_csv, args.raw_dir)
    print(f"[diag] 生観測 索引 {len(idx_obs)} 件")

    win, _ = load_checkpoint(args.best, args.device)
    base, _ = load_checkpoint(args.base, args.device)

    def chose_retreat(s, sel) -> bool:
        return any(int(s["candidate_type_ids"][a]) == OPT_RETREAT for a in sel)

    out: dict = {
        "_denominator": DENOMINATOR_NOTE,
        "_kO_range_note": (
            "『相手の攻撃圏内か』は攻撃力データが観測に無いため**未計算**。"
            "残HP割合 hp_frac で代用している。"
        ),
        "best": args.best, "splits": {},
    }
    for name in ("train", "test"):
        indices = split[name]
        pw = predict_selection(win, samples, indices, args.device)
        pb = predict_selection(base, samples, indices, args.device)
        groups: dict[str, list[dict]] = {
            "human_retreat": [], "winner_fp": [], "winner_tp": [],
            "base_retreat": [], "winner_missed": [],
        }
        per_opp: dict[str, dict] = {}
        for p, i in enumerate(indices):
            s = samples[i]
            if OPT_RETREAT not in [int(x) for x in s["candidate_type_ids"]]:
                continue
            obs = idx_obs.get((int(s["game_id"]), int(s["decision_index"])))
            if obs is None:
                continue
            cond = board_conditions(obs)
            if not cond:
                continue
            cond["threat"] = threat_class(obs)
            h = chose_retreat(s, list(s["selected"]))
            w = chose_retreat(s, pw[p])
            b = chose_retreat(s, pb[p])
            if h:
                groups["human_retreat"].append(cond)
            if b:
                groups["base_retreat"].append(cond)
            if w and not h:
                groups["winner_fp"].append(cond)
            if w and h:
                groups["winner_tp"].append(cond)
            if h and not w:
                groups["winner_missed"].append(cond)
            o = per_opp.setdefault(s["opponent"],
                                   {"avail": 0, "human": 0, "winner": 0, "fp": 0})
            o["avail"] += 1
            o["human"] += int(h)
            o["winner"] += int(w)
            o["fp"] += int(w and not h)
        out["splits"][name] = {
            "groups": {k: _summarize(v) for k, v in groups.items()},
            "per_opponent": per_opp,
        }

        print(f"\n===== {name} — にげるの盤面条件（決定単位） =====")
        hdr = (f"{'群':<16}{'n':>5}{'無傷率':>9}{'HP割合':>9}{'エネ平均':>9}"
               f"{'ベンチ':>8}{'サイド差':>9}{'劣勢率':>8}{'ターン':>8}")
        print(hdr)
        for k in ("human_retreat", "base_retreat", "winner_tp", "winner_fp",
                  "winner_missed"):
            g = out["splits"][name]["groups"][k]
            if not g.get("n"):
                print(f"{k:<16}{0:>5}")
                continue
            print(f"{k:<16}{g['n']:>5}{g['intact_rate']:>9.3f}"
                  f"{g['hp_frac_mean']:>9.3f}{g['energy_mean']:>9.2f}"
                  f"{g['bench_mean']:>8.2f}{g['prize_lead_mean']:>9.2f}"
                  f"{g['behind_rate']:>8.3f}{g['turn_mean']:>8.1f}")
        for k in ("human_retreat", "winner_fp"):
            g = out["splits"][name]["groups"][k]
            if g.get("n"):
                print(f"  {k} の駒(card_id, 件数): {g['top_cards']}")
        print(f"-- 被KO圏（threat_bound・圏内/圏外/不明。unknown時は確定を言わない） --")
        for k in ("human_retreat", "base_retreat", "winner_tp", "winner_fp",
                  "winner_missed"):
            g = out["splits"][name]["groups"][k]
            if not g.get("n"):
                continue
            t = g["threat"]
            n = g["n"]
            ir, orr, un = (t.get("in_range", 0), t.get("out_of_range", 0),
                           t.get("unknown", 0))
            print(f"  {k:<16}n={n:<5} 圏内 {ir:>3} ({ir / n:.1%})  "
                  f"圏外 {orr:>3} ({orr / n:.1%})  不明 {un:>3} ({un / n:.1%})"
                  + ("" if ir + orr + un == n else f"  ※他 {n - ir - orr - un}"))

    print(f"\n===== 対面別（診断1・**train を主**・test は n が一桁のため参考） =====")
    for name in ("train", "test"):
        print(f"-- {name} --")
        po = out["splits"][name]["per_opponent"]
        print(f"{'対面':<18}{'にげる可能':>10}{'人間':>7}{'勝者':>7}{'偽陽性':>8}"
              f"{'人間率':>9}{'勝者率':>9}")
        for opp, v in sorted(po.items(), key=lambda kv: -kv[1]["avail"]):
            print(f"{opp:<18}{v['avail']:>10}{v['human']:>7}{v['winner']:>7}"
                  f"{v['fp']:>8}{v['human'] / max(v['avail'], 1):>9.3f}"
                  f"{v['winner'] / max(v['avail'], 1):>9.3f}")

    p = Path(args.diag_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {p}")


def finalize(args) -> None:
    """D10: 勝者を固定名 `best.pt` で納品し、来歴を `best.json` に残す。

    H2 の事前登録は LOCKED で `arm_a` にプレースホルダが残っている。yaml を
    編集すると sha256 の意味が消えるため、**固定パスで受け渡す**という切り分け。
    `best.pt` が元ファイルの**コピーであって別物でない**ことを sha256 で示す。
    """
    import shutil

    g1 = json.loads(Path(args.report_json).read_text())
    winner = args.winner or (g1.get("G1b") or {}).get("winner", "armA")
    winner = "armB" if winner.startswith("armB") else "armA"
    rec = g1["arms"][winner]
    src = Path(rec["ckpt"])
    dst = Path(args.arm_a_dir).parent / "best.pt"
    shutil.copyfile(src, dst)

    src_sha = sha256_file(src)
    dst_sha = sha256_file(dst)
    if src_sha != dst_sha:
        raise SystemExit("FAIL: best.pt が元ファイルと一致しない")

    cv = None
    if Path(args.cv_json).exists():
        cv = json.loads(Path(args.cv_json).read_text())

    payload = {
        "winner_arm": winner,
        "winner_config": rec["tag"],
        "winner_reason": args.winner_reason,
        "selected_by": "val（test は選択に一度も使っていない）",
        "val": rec["val"],
        "test_faithful": {
            "acc": rec["test"]["faithful"]["acc"],
            "ci": rec["test"]["faithful"]["ci"],
            "delta_vs_base": rec["test"]["faithful"]["delta"],
            "delta_ci": rec["test"]["faithful"]["delta_ci"],
            "verdict": rec["test"]["faithful"]["verdict"],
        },
        "test_leak_note": "併記のみ・勝者決定には未使用",
        "test_leak": rec["test"]["leak"],
        "sign_agree_both_conditions": rec["sign_agree"],
        "base": {"checkpoint": g1["base"]["checkpoint"],
                 "faithful": g1["base"]["faithful"]},
        "G1b_paired_armB_minus_armA": g1.get("G1b"),
        "cv": cv,
        "source_checkpoint": str(src),
        "source_sha256": src_sha,
        "best_pt_sha256": dst_sha,
        "inference_spec": (
            f"res:{dst}@HydrapplePathA/rulebase"
            "（LoRAは merge 済みの通常v3ckptとして保存されるため res: が直接読める。"
            "実測で compare_behavior_paired が読み込み対戦できることを確認済み）"
        ),
        "split": g1["split"],
    }
    out = dst.with_suffix(".json")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"[finalize] 勝者 {winner}/{rec['tag']}")
    print(f"[finalize] {src} -> {dst}")
    print(f"[finalize] sha256 一致: {src_sha[:16]}… == {dst_sha[:16]}…")
    print(f"[finalize] -> {out}")


def compare(args) -> None:
    """G1 / G1-b: 2腕の勝者を **val で選び**、同一 test で一度だけ比べる。

    親の条件3: 判定量（腕−土台の対応差）を推論忠実／リークありの**両条件**で
    計算し、**符号が一致すること**を確認する。食い違えば相殺の前提が崩れている。
    """
    import torch

    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.model import load_checkpoint
    from train_human_lora import bootstrap_ci

    samples = load_human_samples(args.data)
    split = shared_split(samples, args.seed, args.test_frac, args.val_split)
    test = split["test"]
    dev = args.device

    # --- 各腕の勝者を val で選ぶ（test は一切見ない） ---------------------
    cands: dict[str, dict] = {}
    a_json = Path(args.arm_a_dir) / "sweep.json"
    if a_json.exists():
        runs = json.loads(a_json.read_text())["runs"]
        real = [r for r in runs if not r.get("shuffle")]
        shuf = [r for r in runs if r.get("shuffle")]
        best_a = max(real, key=lambda r: r["val_best"])
        cands["armA"] = {"tag": best_a["tag"], "val": best_a["val_best"],
                         "ckpt": str(Path(args.arm_a_dir) / f"{best_a['tag']}.pt"),
                         "n_configs": len(real)}
        if shuf:
            s = shuf[0]
            cands["armA_shuffle"] = {
                "tag": s["tag"], "val": s["val_best"],
                "ckpt": str(Path(args.arm_a_dir) / f"{s['tag']}.pt"),
                "n_configs": len(shuf)}
    b_json = Path(args.arm_b_dir) / "sweep_armB.json"
    if b_json.exists():
        runs = json.loads(b_json.read_text())["runs"]
        best_b = max(runs, key=lambda r: r["val_best"])
        cands["armB"] = {"tag": best_b["tag"], "val": best_b["val_best"],
                         "ckpt": str(Path(args.arm_b_dir) / f"{best_b['tag']}.pt"),
                         "n_configs": len(runs)}

    base_net, _ = load_checkpoint(args.base, dev)
    base_corr = {c: equiv_correct(base_net, samples, test, dev,
                                  faithful=(c == "faithful"))
                 for c in ("faithful", "leak")}

    report: dict = {
        "split": {"seed": args.seed, "test_games": len(
            {int(samples[i]["game_id"]) for i in test}),
            "test_decisions": len(test),
            "test_game_ids": sorted({int(samples[i]["game_id"]) for i in test})},
        "base": {"checkpoint": args.base},
        "arms": {},
    }
    for c, corr in base_corr.items():
        m, lo, hi = bootstrap_ci(samples, test, corr, seed=args.seed)
        report["base"][c] = {"acc": m, "ci": [lo, hi], "sigma": (hi - lo) / 3.92}
    report["base"]["strata"] = strata(samples, test, base_corr["faithful"],
                                      args.seed)
    # 親の指示: train の当てはめと test の汎化を分けて出す
    report["base"]["actions"] = actions_train_and_test(base_net, samples,
                                                       split, dev)

    corr_by_arm: dict[str, np.ndarray] = {}
    for name, info in cands.items():
        net, _ = load_checkpoint(info["ckpt"], dev)
        rec = {**info, "test": {}}   # info に ckpt/tag/val が入っている
        for c in ("faithful", "leak"):
            corr = equiv_correct(net, samples, test, dev, faithful=(c == "faithful"))
            m, lo, hi = bootstrap_ci(samples, test, corr, seed=args.seed)
            d, dlo, dhi = bootstrap_ci(samples, test, corr - base_corr[c],
                                       seed=args.seed)
            rec["test"][c] = {"acc": m, "ci": [lo, hi], "delta": d,
                              "delta_ci": [dlo, dhi],
                              "verdict": ("合格" if dlo > 0 else
                                          "未学習(土台を有意に超えず)" if dhi > 0
                                          else "劣化")}
            if c == "faithful":
                corr_by_arm[name] = corr
                rec["strata"] = strata(samples, test, corr, args.seed)
                rec["actions"] = actions_train_and_test(net, samples, split, dev)
        f, lk = rec["test"]["faithful"], rec["test"]["leak"]
        rec["sign_agree"] = bool(np.sign(f["delta"]) == np.sign(lk["delta"]))
        report["arms"][name] = rec
        print(f"[G1] {name:<14} ({info['tag']}) val={info['val']:.4f} "
              f"test忠実={f['acc']:.4f}[{f['ci'][0]:.4f},{f['ci'][1]:.4f}] "
              f"Δ={f['delta']:+.4f}[{f['delta_ci'][0]:+.4f},{f['delta_ci'][1]:+.4f}]"
              f" {f['verdict']} | リークΔ={lk['delta']:+.4f} "
              f"符号一致={rec['sign_agree']}")

    # --- G1-b: 腕Aと腕Bの直接比較（同一 test・対応のあるブートストラップ） ---
    if "armA" in corr_by_arm and "armB" in corr_by_arm:
        d, lo, hi = bootstrap_ci(samples, test,
                                 corr_by_arm["armB"] - corr_by_arm["armA"],
                                 seed=args.seed)
        sigma = (hi - lo) / 3.92
        distinguishable = (lo > 0 or hi < 0)
        report["G1b"] = {
            "delta_B_minus_A": d, "ci": [lo, hi], "sigma": sigma,
            "distinguishable_2sigma": bool(distinguishable),
            "winner": ("armB" if (distinguishable and d > 0)
                       else "armA" if distinguishable
                       else "armA(区別がつかないため単純な方)"),
        }
        print(f"\n[G1-b] 腕B − 腕A = {d:+.4f} [{lo:+.4f}, {hi:+.4f}] σ={sigma:.4f}"
              f" → {report['G1b']['winner']}")

    out = Path(args.report_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n-> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/human_replay/pathA_user112/shard_*.pt")
    ap.add_argument("--base", default="decks/HydrapplePathA/models/g2/base_delta0.pt")
    ap.add_argument("--out-dir", default="decks/HydrapplePathA/models/human_lora/armB")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--val-split", type=float, default=0.20)
    ap.add_argument("--only", default=None, help="タグをカンマ区切りで絞る（スモーク用）")
    ap.add_argument("--compare", action="store_true",
                    help="学習はせず、2腕の勝者を val で選んで test で比較（G1/G1-b）")
    ap.add_argument("--arm-a-dir",
                    default="decks/HydrapplePathA/models/human_lora/armA")
    ap.add_argument("--arm-b-dir",
                    default="decks/HydrapplePathA/models/human_lora/armB")
    ap.add_argument("--report-json",
                    default="results/human_lora/train_g1.json")
    ap.add_argument("--cv", action="store_true",
                    help="勝者レシピ1本ずつを試合単位5分割CVに掛ける（腕の識別力を上げる）")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--cv-arm-a", default='{"r":4,"lr":3e-4,"targets":"wide"}')
    ap.add_argument("--cv-arm-b",
                    default='{"lr":1e-4,"wd":1e-2,"epochs":12,"kl":0.0}')
    ap.add_argument("--cv-json", default="results/human_lora/train_cv.json")
    ap.add_argument("--finalize", action="store_true",
                    help="D10: 勝者を best.pt に固定名で納品し best.json を書く")
    ap.add_argument("--winner", default=None,
                    help="armA / armB を明示（省略時は G1b の判定に従う）")
    ap.add_argument("--winner-reason", default="")
    ap.add_argument("--diagnose", action="store_true",
                    help="診断3(偽陽性の盤面条件)+診断1(対面別)。追加対戦ゼロ")
    ap.add_argument("--best",
                    default="decks/HydrapplePathA/models/human_lora/best.pt")
    ap.add_argument("--deck-csv", default="decks/HydrapplePathA/deck.csv")
    ap.add_argument("--raw-dir", default="data/human_replay/_raw_user112")
    ap.add_argument("--diag-json", default="results/human_lora/train_diag3.json")
    ap.add_argument("--diag2", action="store_true",
                    help="診断2: 反転試合を決定単位へ落とす（対照群つき）")
    ap.add_argument("--eval-json", default="results/human_lora/eval_main.json")
    ap.add_argument("--diag2-json", default="results/human_lora/train_diag2.json")
    ap.add_argument("--diag2-n", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pool", default="configs/opponent_pool.yaml")
    args = ap.parse_args()

    if args.compare:
        compare(args)
        return
    if args.cv:
        cross_validate(args)
        return
    if args.finalize:
        finalize(args)
        return
    if args.diagnose:
        diagnose(args)
        return
    if args.diag2:
        diag2(args)
        return

    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.model import load_checkpoint
    from train_human_lora import bootstrap_ci

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = load_human_samples(args.data)
    split = shared_split(samples, args.seed, args.test_frac, args.val_split)
    games = {k: len({int(samples[i]["game_id"]) for i in v})
             for k, v in split.items()}
    print(f"[armB] samples={len(samples)} | "
          f"train {len(split['train'])}決定/{games['train']}試合 "
          f"val {len(split['val'])}決定/{games['val']}試合 "
          f"test {len(split['test'])}決定/{games['test']}試合（選択に一切使わない）")

    # --- 土台のベースライン（両条件） ---
    base_net, _ = load_checkpoint(args.base, args.device)
    base_corr = {
        cond: equiv_correct(base_net, samples, split["test"], args.device,
                            faithful=(cond == "faithful"))
        for cond in ("faithful", "leak")
    }
    base_stat = {}
    for cond, corr in base_corr.items():
        m, lo, hi = bootstrap_ci(samples, split["test"], corr, seed=args.seed)
        base_stat[cond] = {"acc": m, "ci": [lo, hi], "sigma": (hi - lo) / 3.92}
        print(f"[armB] 土台 test equiv ({cond}) = {m:.4f} [{lo:.4f},{hi:.4f}] "
              f"σ={base_stat[cond]['sigma']:.4f}")

    grid = GRID
    if args.only:
        keep = set(args.only.split(","))
        grid = [g for g in grid if g["tag"] in keep]

    results = []
    started = time.time()
    for i, row in enumerate(grid, 1):
        print(f"\n===== [armB {i}/{len(grid)}] {row['tag']} "
              f"lr={row['lr']:g} wd={row['wd']:g} kl={row['kl']:g} "
              f"vw={row.get('value_weight', 0.1)} =====", flush=True)
        save = out_dir / f"{row['tag']}.pt"
        diag = train_arm_b(row, samples, split, args.base, args.device,
                           save, args.seed)
        net, _ = load_checkpoint(str(save), args.device)
        rec = {"arm": "B", **row, **{k: v for k, v in diag.items()
                                     if k != "history"},
               "history": diag["history"], "test": {}}
        for cond in ("faithful", "leak"):
            corr = equiv_correct(net, samples, split["test"], args.device,
                                 faithful=(cond == "faithful"))
            m, lo, hi = bootstrap_ci(samples, split["test"], corr, seed=args.seed)
            d, dlo, dhi = bootstrap_ci(samples, split["test"],
                                       corr - base_corr[cond], seed=args.seed)
            rec["test"][cond] = {
                "acc": m, "ci": [lo, hi],
                "delta": d, "delta_ci": [dlo, dhi],
                "verdict": ("合格" if dlo > 0 else
                            "未学習(土台を有意に超えず)" if dhi > 0 else "劣化"),
            }
            if cond == "faithful":
                rec["strata"] = strata(samples, split["test"], corr, args.seed)
        f, lk = rec["test"]["faithful"], rec["test"]["leak"]
        rec["sign_agree"] = bool(np.sign(f["delta"]) == np.sign(lk["delta"]))
        print(f"[armB] {row['tag']}: val_best={diag['val_best']:.4f}"
              f"(ep{diag['best_epoch']}) "
              f"test忠実={f['acc']:.4f} Δ={f['delta']:+.4f}"
              f"[{f['delta_ci'][0]:+.4f},{f['delta_ci'][1]:+.4f}] {f['verdict']} | "
              f"リークあり Δ={lk['delta']:+.4f} 符号一致={rec['sign_agree']}")
        print(f"       teacher_alpha {diag['teacher_alpha']['before']:.5f}"
              f"→{diag['teacher_alpha']['after']:.5f} / "
              f"teacher_beta {diag['teacher_beta']['before']:.5f}"
              f"→{diag['teacher_beta']['after']:.5f} / "
              f"動いたテンソル {diag['drift_moved']}/{diag['drift_total']}")
        results.append(rec)
        (out_dir / "sweep_armB.json").write_text(json.dumps(
            {"base": {**base_stat, "checkpoint": args.base},
             "split": {"seed": args.seed, "test_frac": args.test_frac,
                       "val_split": args.val_split, "games": games,
                       "test_game_ids": sorted(
                           {int(samples[i]["game_id"]) for i in split["test"]})},
             "runs": results}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n===== 腕B 結果（test忠実 降順・{time.time() - started:.0f}秒） =====")
    for r in sorted(results, key=lambda x: -x["test"]["faithful"]["acc"]):
        f = r["test"]["faithful"]
        print(f"  {r['tag']:<20} test={f['acc']:.4f} Δ={f['delta']:+.4f} "
              f"[{f['delta_ci'][0]:+.4f},{f['delta_ci'][1]:+.4f}] {f['verdict']}")
    print(f"\n-> {out_dir / 'sweep_armB.json'}")




# ===========================================================================
# 診断2: 反転試合の決定単位への落とし込み（親の指令・対照群つき）
# ===========================================================================

_DIAG2_CACHE: dict = {}


def _diag2_setup(opponent: str, pool_path: str, history_events: int):
    """プロセスごとに方策と相手を1度だけ構築する（毎試合作り直すと遅い）。"""
    import os as _os

    _os.environ["PTCG_SDK_DIR"] = str(_REPO / "engine_seeded" / "sdk")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        _os.environ[var] = "1"
    import torch
    torch.set_num_threads(1)

    if "policies" not in _DIAG2_CACHE:
        from compare_behavior_paired import _load_policy
        deck, arm_pol = _load_policy(
            "res:decks/HydrapplePathA/models/human_lora/best.pt"
            "@HydrapplePathA/rulebase", "HydrapplePathA", history_events)
        _, base_pol = _load_policy("rb:HydrapplePathA/rulebase",
                                   "HydrapplePathA", history_events)
        _DIAG2_CACHE["policies"] = (deck, arm_pol, base_pol)
    if opponent not in _DIAG2_CACHE:
        from ptcg_rl.eval.opponent_pool import load_any_opponent
        _DIAG2_CACHE[opponent] = load_any_opponent(
            opponent, pool_path=pool_path, history_events=history_events)
    return _DIAG2_CACHE["policies"], _DIAG2_CACHE[opponent]


def _diag2_run_one(policy, deck, opp_deck, opp_pol, seed: int, side: int,
                   max_steps: int = 20000) -> dict:
    """1試合を再生し、**自分の決定だけ**を順に記録する。

    `paired_eval.py` と同一の組み立て（NEXT_SEED → PTCGGame(side順) →
    acting_player == side のとき自方策）にしてあるので、同じ試合が再現される。
    """
    import copy as _copy

    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.envs.ptcg_env import PTCGGame

    _, game_mod = sdk_adapter.load_sdk()
    for pol in (policy, opp_pol):
        if hasattr(pol, "reset"):
            pol.reset()
    game_mod.NEXT_SEED = int(seed)
    try:
        game = PTCGGame(deck if side == 0 else opp_deck,
                        opp_deck if side == 0 else deck)
        obs = game.reset()
    finally:
        game_mod.NEXT_SEED = None

    decisions: list[dict] = []
    prize_track: list[tuple[int, int, int]] = []
    last_turn = None
    steps = 0
    while not game.is_terminal() and steps < max_steps:
        cur = game.current or {}
        turn = int(cur.get("turn", 0))
        if turn != last_turn and cur.get("players"):
            pl = cur["players"]
            prize_track.append((turn, len(pl[side].get("prize") or []),
                                len(pl[1 - side].get("prize") or [])))
            last_turn = turn
        if obs.get("select") is None:
            obs = game.step([])
            steps += 1
            continue
        p = game.acting_player
        chosen = (policy if p == side else opp_pol)(obs)
        if p == side:
            decisions.append({
                "turn": turn,
                "chosen": [int(x) for x in chosen],
                # 分岐点でしか使わないが、engine が dict を使い回す可能性が
                # あるので記録時に複製する（後から読むと壊れている恐れ）
                "obs": _copy.deepcopy({"current": obs.get("current"),
                                       "select": obs.get("select")}),
            })
        obs = game.step(chosen)
        steps += 1
    winner = game.winner()
    game.finish()
    return {"decisions": decisions, "prize_track": prize_track,
            "win": int(winner == side), "draw": int(winner < 0)}


def _diag2_worker(task: dict) -> dict:
    """1ペアを両方策で再生し、最初に分岐した決定を特定して分類する。"""
    (deck, arm_pol, base_pol), (opp_deck, opp_pol) = _diag2_setup(
        task["opponent"], task["pool"], task["history_events"])
    a = _diag2_run_one(arm_pol, deck, opp_deck, opp_pol, task["seed"],
                       task["side"])
    b = _diag2_run_one(base_pol, deck, opp_deck, opp_pol, task["seed"],
                       task["side"])

    div = None
    for i, (x, y) in enumerate(zip(a["decisions"], b["decisions"])):
        if x["chosen"] != y["chosen"]:
            div = i
            break
    if div is None and len(a["decisions"]) != len(b["decisions"]):
        div = min(len(a["decisions"]), len(b["decisions"]))

    out = {**{k: task[k] for k in ("opponent", "seed", "side", "group")},
           "arm_win": a["win"], "base_win": b["win"],
           "arm_draw": a["draw"], "base_draw": b["draw"],
           "n_decisions_arm": len(a["decisions"]),
           "n_decisions_base": len(b["decisions"]),
           "diverged": div is not None}
    if div is None or div >= len(a["decisions"]):
        out["first_divergence"] = None
        return out

    da = a["decisions"][div]
    db = b["decisions"][div] if div < len(b["decisions"]) else None
    obs = da["obs"]
    sel = obs.get("select") or {}
    opts = sel.get("option") or []

    def types_of(chosen):
        return [int((opts[i] or {}).get("type", -1))
                for i in chosen if 0 <= i < len(opts)]

    ta = types_of(da["chosen"])
    tb = types_of(db["chosen"]) if db else []
    ctx = int(sel.get("context", 0) or 0)

    # 分岐からサイドが動くまでの距離（腕側の軌跡で測る。自分の決定の
    # 粒度ではなくターン粒度）
    dturn = int(da["turn"])
    at_div = next((p for p in a["prize_track"] if p[0] >= dturn), None)
    dist = None
    if at_div is not None:
        for t, mine, opp in a["prize_track"]:
            if t >= dturn and (mine, opp) != (at_div[1], at_div[2]):
                dist = t - dturn
                break

    out["first_divergence"] = {
        "decision_index": div,
        "turn": dturn,
        "context": ctx,
        "context_name": CTX_NAME_D2.get(ctx, f"CTX_{ctx}"),
        "arm_types": ta, "base_types": tb,
        "arm_is_retreat": OPT_RETREAT in ta,
        "base_is_retreat": OPT_RETREAT in tb,
        "n_options": len(opts),
        "board": board_conditions(obs),
        "threat": threat_class(obs),
        "turns_to_prize_change": dist,
    }
    return out


CTX_NAME_D2 = {
    0: "MAIN", 1: "SETUP_ACTIVE", 2: "SETUP_BENCH", 3: "SWITCH",
    4: "TO_ACTIVE", 5: "TO_BENCH", 7: "TO_HAND", 8: "DISCARD",
    9: "TO_DECK", 13: "DAMAGE_COUNTER", 15: "DAMAGE",
    21: "ATTACH_FROM", 22: "ATTACH_TO", 30: "DISCARD_ENERGY",
    34: "SKILL_ORDER", 38: "DRAW_COUNT", 41: "IS_FIRST",
}


def diag2(args) -> None:
    """反転試合を決定単位へ落とす。**対照群（基準率）つき。**

    なぜ対照群が要るか: 勝者は土台と全体で 3,467/8,030 の決定が違う。RETREAT での
    分岐は反転と無関係にも高頻度で起きるので、**基準率が無ければ「反転群の N% が
    RETREAT 分岐」という数字は解釈できない**（基準率の無視）。

    なぜ両方向を対称に見るか: 悪化側だけを深掘りすると**失敗の理由だけが集まり**、
    「逃げすぎが悪い」へ構造的に傾く（選択バイアス）。
    """
    import random
    from collections import Counter, defaultdict
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ev = json.loads(Path(args.eval_json).read_text())
    pairs: dict[tuple, dict] = defaultdict(dict)
    for g in ev["games"]:
        pairs[(g["opponent"], g["seed"], g["side"])][g["arm"]] = g

    regress, improve, same = [], [], []
    n_draw = 0
    for key, v in pairs.items():
        if len(v) < 2:
            continue
        bw, aw = int(v["base"]["win"]), int(v["new"]["win"])
        if v["base"].get("draw") or v["new"].get("draw"):
            n_draw += 1
        (regress if (bw and not aw) else
         improve if (aw and not bw) else same).append(key)
    print(f"[diag2] 悪化(教師勝ち→腕A負け)={len(regress)} "
          f"改善(教師負け→腕A勝ち)={len(improve)} 同一={len(same)} "
          f"（うち引き分けを含むペア={n_draw}）")

    rng = random.Random(args.seed)
    pick_r = rng.sample(regress, min(args.diag2_n, len(regress)))
    pick_i = rng.sample(improve, min(args.diag2_n, len(improve)))

    # 対照群は **(opponent, side) を反転群の構成に層化**して抽出する。
    # 反転は対面に偏っているので、無作為抽出だと対面構成の違いが基準率を汚す。
    want = Counter((k[0], k[2]) for k in pick_r + pick_i)
    by_cell: dict[tuple, list] = defaultdict(list)
    for k in same:
        by_cell[(k[0], k[2])].append(k)
    for cell in by_cell:
        rng.shuffle(by_cell[cell])
    pick_c, total = [], sum(want.values())
    for cell, cnt in want.most_common():
        take = max(0, round(args.diag2_n * cnt / total))
        pick_c.extend(by_cell.get(cell, [])[:take])
    print(f"[diag2] 抽出: 悪化{len(pick_r)} 改善{len(pick_i)} "
          f"対照{len(pick_c)}（(相手,先後)で層化）")

    tasks = ([{"opponent": k[0], "seed": k[1], "side": k[2], "group": g,
               "pool": args.pool, "history_events": 96}
              for g, ks in (("regress", pick_r), ("improve", pick_i),
                            ("control", pick_c)) for k in ks])
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_diag2_worker, t) for t in tasks]
        for n, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if n % 20 == 0:
                print(f"  {n}/{len(tasks)} 完了", flush=True)

    # --- 再現性の検算: 再生した勝敗が eval_main.json と一致するか -----------
    mism = 0
    for r in rows:
        rec = pairs[(r["opponent"], r["seed"], r["side"])]
        if r["arm_win"] != int(rec["new"]["win"]) or \
           r["base_win"] != int(rec["base"]["win"]):
            mism += 1
    print(f"\n[diag2] 再現検算: 勝敗が本測定と食い違ったペア {mism}/{len(rows)}")
    if mism:
        print("  ※食い違いがある＝同じ試合を再現できていない。以降の解釈は無効。")

    out = {"_note": DENOMINATOR_NOTE, "n_draw_pairs": n_draw,
           "population": {"regress": len(regress), "improve": len(improve),
                          "same": len(same)},
           "replay_mismatch": mism, "rows": rows, "summary": {}}
    print(f"\n{'群':<10}{'n':>5}{'分岐あり':>9}{'RETREAT分岐':>12}{'率':>8}"
          f"{'サイド変動まで':>14}{'圏内':>7}{'圏外':>7}{'不明':>7}")
    for g in ("regress", "improve", "control"):
        sub = [r for r in rows if r["group"] == g and r.get("first_divergence")]
        n = len([r for r in rows if r["group"] == g])
        if not sub:
            print(f"{g:<10}{n:>5}{0:>9}")
            continue
        ret = [r for r in sub if r["first_divergence"]["arm_is_retreat"]
               or r["first_divergence"]["base_is_retreat"]]
        dists = [r["first_divergence"]["turns_to_prize_change"] for r in sub
                 if r["first_divergence"]["turns_to_prize_change"] is not None]
        th = Counter(r["first_divergence"]["threat"] for r in sub)
        out["summary"][g] = {
            "n": n, "n_diverged": len(sub), "n_retreat_div": len(ret),
            "retreat_div_rate": len(ret) / len(sub),
            "dist_median": (sorted(dists)[len(dists) // 2] if dists else None),
            "dist_n": len(dists), "threat": dict(th),
            "ctx": dict(Counter(r["first_divergence"]["context_name"]
                                for r in sub).most_common()),
        }
        s = out["summary"][g]
        print(f"{g:<10}{n:>5}{len(sub):>9}{len(ret):>12}"
              f"{s['retreat_div_rate']:>8.3f}"
              f"{str(s['dist_median']):>14}"
              f"{th.get('in_range', 0):>7}{th.get('out_of_range', 0):>7}"
              f"{th.get('unknown', 0):>7}")
    for g in ("regress", "improve", "control"):
        if g in out["summary"]:
            print(f"  {g} 分岐の文脈: {out['summary'][g]['ctx']}")

    p = Path(args.diag2_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
