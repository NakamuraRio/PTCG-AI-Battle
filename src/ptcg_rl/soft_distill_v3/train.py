"""Soft Rule-Score Distillation BC v3 学習。"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..utils.logging import TBLogger
from .features import MAX_SELECT_COUNT, SCHEMA_VERSION
from .model import BatchV3, ModelConfig, SoftDistillV3, collate_v3


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    val_split: float = 0.1
    seed: int = 42
    teacher_temperature: float = 0.7
    teacher_clip: float = 10.0
    soft_weight: float = 1.0
    equiv_weight: float = 0.5
    count_weight: float = 0.5
    value_weight: float = 0.1


def _teacher_distribution(
    scores: torch.Tensor,
    valid: torch.Tensor,
    temperature: float,
    clip: float,
) -> torch.Tensor:
    """rule-base固有のスコア尺度を状態内robust scaleで正規化する（バッチ一括版）。

    旧・per-sampleループ（torch.quantileをサンプル毎に発行）はGPUで大量の小カーネル
    起動になり律速したため、行方向のnan-opsで完全ベクトル化した。数値挙動は旧版と一致
    （tests/test_soft_distill_v3.py の等価テストで担保）。
    """
    dtype = scores.dtype
    neg = torch.finfo(dtype).min
    big = torch.finfo(dtype).max

    # 尺度計算に使う値: valid かつ UNNECESSARY sentinel(<=-1e6) を除外
    usable_mask = valid & (scores > -1e6)
    q_in = scores.masked_fill(~usable_mask, float("nan"))
    probs = torch.tensor([0.25, 0.75], device=scores.device, dtype=dtype)
    quant = torch.nanquantile(q_in, probs, dim=1)          # [2, B]（全nan行はnan）
    iqr = quant[1] - quant[0]                                # [B]
    umax = q_in.nan_to_num(nan=-big).max(dim=1).values
    umin = q_in.nan_to_num(nan=big).min(dim=1).values
    fallback = umax - umin
    scale = torch.where(iqr.abs() < 1.0, fallback, iqr).abs().clamp(min=1.0)
    # usable が1個以下の行は尺度=1.0（旧版の numel<=1 分岐）
    scale = torch.where(usable_mask.sum(1) <= 1, torch.ones_like(scale), scale)

    row_max = scores.masked_fill(~valid, neg).max(dim=1, keepdim=True).values
    normalized = (scores - row_max) / scale.unsqueeze(1)
    normalized = normalized.clamp(min=-clip, max=0.0) / max(temperature, 1e-4)
    normalized = normalized.masked_fill(~valid, neg)
    target = torch.softmax(normalized, dim=1)
    # 有効候補ゼロの行（理論上出ないが保険）は0で埋める
    no_valid = valid.sum(1) == 0
    if bool(no_valid.any()):
        target = target.masked_fill(no_valid.unsqueeze(1), 0.0)
    return target


def _equivalence_loss(logits: torch.Tensor, batch: BatchV3) -> torch.Tensor:
    if batch.selected is None or batch.equiv_ids is None:
        return logits.new_zeros(())
    losses: list[torch.Tensor] = []
    for i, selected in enumerate(batch.selected):
        if not selected:
            continue
        valid_logits = logits[i].masked_fill(~batch.candidate_mask[i], -1e9)
        denominator = torch.logsumexp(valid_logits, dim=0)
        seen_groups: set[int] = set()
        for option_index in selected:
            group = int(batch.equiv_ids[i, option_index].item())
            if group in seen_groups:
                continue
            seen_groups.add(group)
            group_mask = (
                (batch.equiv_ids[i] == group) & batch.candidate_mask[i]
            )
            numerator = torch.logsumexp(
                logits[i].masked_fill(~group_mask, -1e9), dim=0
            )
            losses.append(denominator - numerator)
    return torch.stack(losses).mean() if losses else logits.new_zeros(())


def _masked_count_logits(
    count_logits: torch.Tensor,
    batch: BatchV3,
) -> torch.Tensor:
    counts = torch.arange(
        MAX_SELECT_COUNT + 1, device=count_logits.device
    ).unsqueeze(0)
    valid = (counts >= batch.min_count.unsqueeze(1)) & (
        counts <= batch.max_count.unsqueeze(1)
    )
    return count_logits.masked_fill(~valid, -1e9)


def batch_loss(
    net: SoftDistillV3,
    batch: BatchV3,
    cfg: TrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    if (
        batch.teacher_scores is None
        or batch.selected is None
        or batch.values is None
    ):
        raise ValueError("教師ラベルのないbatchです")
    logits, count_logits, value = net(batch)
    teacher = _teacher_distribution(
        batch.teacher_scores,
        batch.candidate_mask,
        cfg.teacher_temperature,
        cfg.teacher_clip,
    )
    log_policy = torch.log_softmax(
        logits.masked_fill(~batch.candidate_mask, -1e9), dim=-1
    )
    soft_loss = -(teacher * log_policy).sum(dim=-1).mean()
    equiv_loss = _equivalence_loss(logits, batch)
    count_target = torch.as_tensor(
        [len(x) for x in batch.selected],
        dtype=torch.long,
        device=logits.device,
    ).clamp(max=MAX_SELECT_COUNT)
    masked_counts = _masked_count_logits(count_logits, batch)
    count_loss = F.cross_entropy(masked_counts, count_target)
    value_loss = F.mse_loss(value, batch.values)
    loss = (
        cfg.soft_weight * soft_loss
        + cfg.equiv_weight * equiv_loss
        + cfg.count_weight * count_loss
        + cfg.value_weight * value_loss
    )

    pred = logits.argmax(dim=-1)
    strict_ok = equiv_ok = labelled = 0
    for i, selected in enumerate(batch.selected):
        if not selected:
            continue
        labelled += 1
        strict_ok += int(int(pred[i]) == selected[0])
        if batch.equiv_ids is not None:
            equiv_ok += int(
                int(batch.equiv_ids[i, pred[i]])
                == int(batch.equiv_ids[i, selected[0]])
            )
    count_acc = float((masked_counts.argmax(dim=-1) == count_target).float().mean())
    stats = {
        "loss": float(loss.detach()),
        "soft": float(soft_loss.detach()),
        "equiv_loss": float(equiv_loss.detach()),
        "count_loss": float(count_loss.detach()),
        "value_loss": float(value_loss.detach()),
        "strict_acc": strict_ok / max(labelled, 1),
        "equiv_acc": equiv_ok / max(labelled, 1),
        "count_acc": count_acc,
    }
    return loss, stats


def split_by_game(
    samples: list[dict],
    val_split: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    games = sorted({int(s["game_id"]) for s in samples})
    rng = random.Random(seed)
    rng.shuffle(games)
    n_val = max(1, int(len(games) * val_split)) if len(games) > 1 else 0
    val_games = set(games[:n_val])
    train_idx = [
        i for i, sample in enumerate(samples)
        if int(sample["game_id"]) not in val_games
    ]
    val_idx = [
        i for i, sample in enumerate(samples)
        if int(sample["game_id"]) in val_games
    ]
    return train_idx, val_idx


@torch.no_grad()
def evaluate(
    net: SoftDistillV3,
    samples: list[dict],
    indices: list[int],
    cfg: TrainConfig,
    device: str,
) -> dict[str, float]:
    net.eval()
    sums: dict[str, float] = {}
    count = 0
    for start in range(0, len(indices), cfg.batch_size):
        chosen = indices[start:start + cfg.batch_size]
        batch = collate_v3([samples[i] for i in chosen], device)
        _, stats = batch_loss(net, batch, cfg)
        n = len(chosen)
        for key, value in stats.items():
            sums[key] = sums.get(key, 0.0) + value * n
        count += n
    net.train()
    return {key: value / max(count, 1) for key, value in sums.items()}


def train(
    samples: list[dict],
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    save_path: str,
    tb_dir: str | None = None,
    device: str = "auto",
) -> SoftDistillV3:
    if not samples:
        raise ValueError("Soft Distillation教師データが空です")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda"):
        # A6000（Ampere）でTF32を有効化し matmul/畳み込みを高速化（精度影響は軽微）
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    random.seed(train_cfg.seed)

    train_idx, val_idx = split_by_game(
        samples, train_cfg.val_split, train_cfg.seed
    )
    net = SoftDistillV3(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )
    total_updates = max(
        1, math.ceil(len(train_idx) / train_cfg.batch_size) * train_cfg.epochs
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_updates
    )
    tb = TBLogger(tb_dir) if tb_dir else None
    save = Path(save_path)
    save.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    global_step = 0

    print(
        f"[soft-v3] samples={len(samples)} train={len(train_idx)} "
        f"val={len(val_idx)} games={len({s['game_id'] for s in samples})} "
        f"device={device}"
    )
    # 教師soft分布のサニティ: one-hotに潰れていないか（潰れると hard BC と等価）
    with torch.no_grad():
        probe = collate_v3(
            [samples[i] for i in train_idx[:min(train_cfg.batch_size, len(train_idx))]],
            device,
        )
        td = _teacher_distribution(
            probe.teacher_scores, probe.candidate_mask,
            train_cfg.teacher_temperature, train_cfg.teacher_clip,
        )
        ent = -(td.clamp_min(1e-9).log() * td).sum(1)
        n_valid = probe.candidate_mask.sum(1).clamp(min=1).float()
        print(
            f"[soft-v3] teacher分布 平均エントロピー={float(ent.mean()):.3f} "
            f"(一様上限≈{float(n_valid.log().mean()):.3f}) "
            f"平均最大確率={float(td.max(1).values.mean()):.3f} "
            f"平均候補数={float(n_valid.mean()):.1f} "
            f"→ エントロピーが0近傍なら temperature を上げること"
        )
    for epoch in range(train_cfg.epochs):
        random.shuffle(train_idx)
        running: dict[str, float] = {}
        batches = 0
        for start in range(0, len(train_idx), train_cfg.batch_size):
            chosen = train_idx[start:start + train_cfg.batch_size]
            batch = collate_v3([samples[i] for i in chosen], device)
            loss, stats = batch_loss(net, batch, train_cfg)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), train_cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            for key, value in stats.items():
                running[key] = running.get(key, 0.0) + value
                if tb:
                    tb.log_scalar(f"soft_v3/train_{key}", value, global_step)
            batches += 1
            global_step += 1

        val = (
            evaluate(net, samples, val_idx, train_cfg, device)
            if val_idx else {
                key: value / max(batches, 1)
                for key, value in running.items()
            }
        )
        train_mean = {
            key: value / max(batches, 1) for key, value in running.items()
        }
        print(
            f"[soft-v3] epoch={epoch + 1}/{train_cfg.epochs} "
            f"train_loss={train_mean.get('loss', 0):.4f} "
            f"val_loss={val.get('loss', 0):.4f} "
            f"val_strict={val.get('strict_acc', 0):.3f} "
            f"val_equiv={val.get('equiv_acc', 0):.3f} "
            f"val_count={val.get('count_acc', 0):.3f}"
        )
        if tb:
            for key, value in val.items():
                tb.log_scalar(f"soft_v3/val_{key}", value, global_step)
        if val.get("loss", float("inf")) < best_val:
            best_val = val["loss"]
            payload = net.checkpoint(
                train_config=asdict(train_cfg),
                best_val=best_val,
                epoch=epoch + 1,
                schema=SCHEMA_VERSION,
            )
            temp = save.with_suffix(save.suffix + ".tmp")
            torch.save(payload, temp)
            temp.replace(save)
            print(f"[soft-v3] best checkpoint -> {save}")
    if tb:
        tb.close()
    return net
