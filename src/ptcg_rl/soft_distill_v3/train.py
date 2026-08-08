"""Soft Rule-Score Distillation BC v3 学習。"""
from __future__ import annotations

import contextlib
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..utils.logging import TBLogger
from .features import MAX_SELECT_COUNT, SCHEMA_VERSION
from .model import (BatchV3, ModelConfig, SoftDistillV3, collate_v3,
                    normalize_teacher_scores)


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
    # value target (-1/0/1) regression: "mse" keeps v1 behavior,
    # "bce" treats Phi as a bounded win-probability head.
    value_loss_type: str = "mse"
    # 学習モード: "soft"=rule-base soft蒸留（teacher_scores必須）,
    #             "hard"=人間リプレイのhard-label BC + MARWIL（H2a）
    mode: str = "soft"
    # hardモード専用（MARWIL: w=clamp(exp(beta*A), wclip), A=R-V(s)）
    marwil_beta: float = 0.0
    marwil_wclip: float = 20.0
    # P2: ターン単位CRR重み付け（§8.6.7）。外部IQL審判の A_turn を各サンプルに
    # 事前付与（batch.turn_adv）し、その符号/指数で方策損失を重み付ける。
    # "none"=MARWIL/純BCのまま。"binary"=1[A_turn>0]。"exp"=clamp(exp(beta*A_turn),wclip)。
    # crr_mode!="none" は MARWIL より優先。
    crr_mode: str = "none"
    crr_beta: float = 1.0
    pol_weight: float = 1.0
    # checkpoint選択指標。"loss"=val_loss最小（soft蒸留の既定）。
    # "strict_acc"=人間top-1一致率最大（human-BCではNLLが早期に過学習反転するため）。
    select_metric: str = "loss"
    # --- LoRA微調整（少データ用）。既定offで完全後方互換 -----------------
    # ベース（ルールベース複製など）を凍結し、低ランク差分だけを学習する。
    # 1万決定規模の人間ログを全パラ微調整すると即座に過学習するため、
    # 「動ける方向」を構造的に絞る。挿入時の出力はベースと厳密一致。
    lora_enabled: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_targets: tuple[str, ...] | None = None
    # 早期終了: val指標がpatienceエポック改善しなければ打ち切る（過学習の停止条件）
    early_stop_patience: int = 0


def _teacher_distribution(
    scores: torch.Tensor,
    valid: torch.Tensor,
    temperature: float,
    clip: float,
) -> torch.Tensor:
    """教師スコアを状態内robust scaleで正規化してsoft目標にする。

    正規化そのものは `model.normalize_teacher_scores` に一本化してある
    （残差蒸留のバイアスと同一定義でなければならない。定義が割れると
    「Δ=0でも教師と一致しない」という気づきにくい破綻になる）。
    """
    normalized = normalize_teacher_scores(scores, valid, clip)
    normalized = normalized / max(temperature, 1e-4)
    normalized = normalized.masked_fill(~valid, torch.finfo(scores.dtype).min)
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


def _value_loss(
    value: torch.Tensor,
    raw_value: torch.Tensor,
    target: torch.Tensor,
    cfg: TrainConfig,
) -> torch.Tensor:
    if cfg.value_loss_type == "mse":
        return F.mse_loss(value, target)
    if cfg.value_loss_type == "bce":
        target_prob = target.add(1.0).mul(0.5).clamp(0.0, 1.0)
        return F.binary_cross_entropy_with_logits(raw_value, target_prob)
    raise ValueError(f"unknown value_loss_type: {cfg.value_loss_type!r}")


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
    logits, count_logits, value, raw_value = net(batch, return_value_raw=True)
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
    value_loss = _value_loss(value, raw_value, batch.values, cfg)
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


def _policy_logprob_per_sample(
    logits: torch.Tensor,
    batch: BatchV3,
) -> list[torch.Tensor | None]:
    """各サンプルの log P(選択された意味的行動) を返す。ラベル無しは None。

    equiv_ids があれば「選択optionと同値グループ」の log-prob（同一カードコピーを
    まとめる）。multi-selectは選択された distinct group の log-prob 和を非復元BCの
    surrogateとする。equiv_ids が無ければ selected[0] への通常 log-softmax。
    """
    assert batch.selected is not None
    out: list[torch.Tensor | None] = []
    for i, selected in enumerate(batch.selected):
        if not selected:
            out.append(None)
            continue
        valid_logits = logits[i].masked_fill(~batch.candidate_mask[i], -1e9)
        denom = torch.logsumexp(valid_logits, dim=0)
        if batch.equiv_ids is None:
            out.append(valid_logits[selected[0]] - denom)
            continue
        seen: set[int] = set()
        lp = logits.new_zeros(())
        for option_index in selected:
            group = int(batch.equiv_ids[i, option_index].item())
            if group in seen:
                continue
            seen.add(group)
            group_mask = (batch.equiv_ids[i] == group) & batch.candidate_mask[i]
            numer = torch.logsumexp(
                logits[i].masked_fill(~group_mask, -1e9), dim=0
            )
            lp = lp + (numer - denom)
        out.append(lp)
    return out


def hard_batch_loss(
    net: SoftDistillV3,
    batch: BatchV3,
    cfg: TrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """人間リプレイのhard-label BC損失（H2a）。

    policy = -E[w * log P(選択行動)]（wはMARWILアドバンテージ重み）
           + count_weight * CE(count head, k=選択枚数、パスは0)
           + value_weight * MSE(value, 終端報酬)
    teacher_scores は使わない。パス（selected=[]）はpolicy対象外だがcount=0を学習する。
    """
    if batch.selected is None or batch.values is None:
        raise ValueError("hardモードには selected と value が必要です")
    logits, count_logits, value, raw_value = net(batch, return_value_raw=True)

    lps = _policy_logprob_per_sample(logits, batch)
    labelled_idx = [i for i, lp in enumerate(lps) if lp is not None]
    if labelled_idx:
        lp_stack = torch.stack([lps[i] for i in labelled_idx])
        if cfg.crr_mode != "none":
            if batch.turn_adv is None:
                raise ValueError(
                    "crr_mode!='none' には batch.turn_adv が必要です"
                    "（annotate_turn_advantage で事前付与すること）"
                )
            adv = batch.turn_adv[labelled_idx]
            if cfg.crr_mode == "binary":
                w = (adv > 0).to(lp_stack.dtype)
            elif cfg.crr_mode == "exp":
                w = torch.clamp(
                    torch.exp(cfg.crr_beta * adv), max=cfg.marwil_wclip
                )
            else:
                raise ValueError(f"unknown crr_mode: {cfg.crr_mode!r}")
            w = w / (w.mean() + 1e-8)  # 平均1に正規化（LRスケール不変）
        elif cfg.marwil_beta > 0.0:
            adv = batch.values[labelled_idx] - value[labelled_idx].detach()
            w = torch.clamp(
                torch.exp(cfg.marwil_beta * adv), max=cfg.marwil_wclip
            )
            w = w / (w.mean() + 1e-8)  # 平均1に正規化（LRスケール不変）
        else:
            w = torch.ones_like(lp_stack)
        pol_loss = -(w * lp_stack).mean()
    else:
        pol_loss = logits.new_zeros(())

    count_target = torch.as_tensor(
        [len(x) for x in batch.selected],
        dtype=torch.long,
        device=logits.device,
    ).clamp(max=MAX_SELECT_COUNT)
    masked_counts = _masked_count_logits(count_logits, batch)
    count_loss = F.cross_entropy(masked_counts, count_target)
    value_loss = _value_loss(value, raw_value, batch.values, cfg)
    loss = (
        cfg.pol_weight * pol_loss
        + cfg.count_weight * count_loss
        + cfg.value_weight * value_loss
    )

    pred = logits.masked_fill(~batch.candidate_mask, -1e9).argmax(dim=-1)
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
    count_acc = float(
        (masked_counts.argmax(dim=-1) == count_target).float().mean()
    )
    stats = {
        "loss": float(loss.detach()),
        "pol": float(pol_loss.detach()),
        "count_loss": float(count_loss.detach()),
        "value_loss": float(value_loss.detach()),
        "strict_acc": strict_ok / max(labelled, 1),  # = 人間top-1一致率
        "equiv_acc": equiv_ok / max(labelled, 1),
        "count_acc": count_acc,
    }
    # F6: CRR学習のckpt選択に strict_acc（全行動を等重みで数える一致率）を使うと、
    # 目的関数（高A行動を選好）と母集団が乖離する。実測でA<0行動はval母集団の
    # 38.9%を占めるのに目的関数上の重みはβ=3で18.3%しかなく、選択epochが
    # 重み付きval_loss最小点から+3〜+9エポック後方にずれ超過損失+3.8〜6.9%だった。
    # → 学習と同一の重みで測った方策損失を選択指標として併記する。
    if cfg.crr_mode != "none" and batch.turn_adv is not None and labelled_idx:
        stats["weighted_pol"] = float(pol_loss.detach())
        # 正Aサンプルに限った一致率（「良い手を再現できているか」の直接指標）
        pos_ok = pos_n = 0
        for i, selected in enumerate(batch.selected):
            if not selected or float(batch.turn_adv[i]) <= 0:
                continue
            pos_n += 1
            pos_ok += int(int(pred[i]) == selected[0])
        stats["pos_adv_acc"] = pos_ok / max(pos_n, 1)
    return loss, stats


def compute_loss(
    net: SoftDistillV3,
    batch: BatchV3,
    cfg: TrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """cfg.mode に応じて soft / hard の損失へ振り分ける。"""
    if cfg.mode == "hard":
        return hard_batch_loss(net, batch, cfg)
    return batch_loss(net, batch, cfg)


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
    # 残差蒸留では eval時に dropout が切れて教師入力が常に入るため、通常の
    # val指標は「教師をそのまま写しているか」しか見ておらず必ず満点に張り付く。
    # **単独経路（教師入力を落とした枝）**を別に測らないと学習が進んだか分からない。
    solo = bool(getattr(net.config, "residual_teacher", False))
    for start in range(0, len(indices), cfg.batch_size):
        chosen = indices[start:start + cfg.batch_size]
        batch = collate_v3([samples[i] for i in chosen], device)
        _, stats = compute_loss(net, batch, cfg)
        if solo:
            solo_batch = replace(batch, teacher_count=None)
            # teacher_scores は soft目標の生成に要るので残し、残差バイアスだけ殺す。
            with _teacher_input_disabled(net):
                _, solo_stats = compute_loss(net, solo_batch, cfg)
            stats = {**stats, **{f"solo_{k}": v for k, v in solo_stats.items()}}
        n = len(chosen)
        for key, value in stats.items():
            sums[key] = sums.get(key, 0.0) + value * n
        count += n
    net.train()
    return {key: value / max(count, 1) for key, value in sums.items()}


@contextlib.contextmanager
def _teacher_input_disabled(net: SoftDistillV3):
    """残差バイアスだけを一時的に無効化する（soft目標の生成には手を触れない）。"""
    saved = net.config.residual_teacher
    object.__setattr__(net.config, "residual_teacher", False)
    try:
        yield
    finally:
        object.__setattr__(net.config, "residual_teacher", saved)


def train(
    samples: list[dict],
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    save_path: str,
    tb_dir: str | None = None,
    device: str = "auto",
    init_net: SoftDistillV3 | None = None,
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
    net = init_net.to(device) if init_net is not None else SoftDistillV3(model_cfg).to(device)
    lora_layers: list[str] = []
    if train_cfg.lora_enabled:
        if init_net is None:
            raise ValueError(
                "LoRAはベース重み前提です。--init でチェックポイントを渡してください"
            )
        from .lora import DEFAULT_TARGETS, apply_lora, mark_only_lora_trainable
        targets = tuple(train_cfg.lora_targets or DEFAULT_TARGETS)
        lora_layers = apply_lora(
            net, r=train_cfg.lora_r, alpha=train_cfg.lora_alpha,
            dropout=train_cfg.lora_dropout, targets=targets,
        )
        net.to(device)
        n_train, n_all = mark_only_lora_trainable(net)
        print(f"[soft-v3] LoRA r={train_cfg.lora_r} alpha={train_cfg.lora_alpha} "
              f"targets={','.join(targets)} | 学習対象 {n_train}/{n_all} "
              f"({100.0 * n_train / max(1, n_all):.2f}%) ・{len(lora_layers)}層")
    # load_checkpoint() returns eval() for inference safety. Fine-tuning must
    # switch back before the first cuDNN GRU backward pass.
    net.train()
    optimizer = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad],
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
    # select_metric="loss"/"weighted_pol" は最小化、それ以外（strict_acc等）は最大化。
    higher_better = train_cfg.select_metric not in ("loss", "weighted_pol")
    best_score = -float("inf") if higher_better else float("inf")
    since_improved = 0
    global_step = 0

    print(
        f"[soft-v3] samples={len(samples)} train={len(train_idx)} "
        f"val={len(val_idx)} games={len({s['game_id'] for s in samples})} "
        f"device={device}"
    )
    # 教師soft分布のサニティ: one-hotに潰れていないか（潰れると hard BC と等価）
    # hardモード（人間リプレイBC）は teacher_scores を持たないため実施しない。
    if train_cfg.mode == "soft":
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
            loss, stats = compute_loss(net, batch, train_cfg)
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
            + (f"val_wpol={val['weighted_pol']:.4f} "
               f"val_posacc={val.get('pos_adv_acc', 0):.3f} "
               if 'weighted_pol' in val else "")
            +
            f"val_equiv={val.get('equiv_acc', 0):.3f} "
            f"val_count={val.get('count_acc', 0):.3f}"
            + (f" | solo_equiv={val['solo_equiv_acc']:.3f} "
               f"solo_strict={val['solo_strict_acc']:.3f} "
               f"solo_loss={val['solo_loss']:.4f}"
               if 'solo_equiv_acc' in val else "")
        )
        if tb:
            for key, value in val.items():
                tb.log_scalar(f"soft_v3/val_{key}", value, global_step)
        metric_key = "loss" if train_cfg.select_metric == "loss" else train_cfg.select_metric
        default = -float("inf") if higher_better else float("inf")
        score = val.get(metric_key, default)
        improved = score > best_score if higher_better else score < best_score
        if improved:
            best_score = score
            since_improved = 0
            if lora_layers:
                # LoRA学習中は state_dict のキーが base.* にずれるため、
                # **畳み込み済みの複製**を保存する（評価・提出経路は無改造のまま）。
                import copy as _copy

                from .lora import lora_state_dict, merge_lora
                adapter = lora_state_dict(net)
                merged = _copy.deepcopy(net)
                merge_lora(merged)
                payload = merged.checkpoint(
                    train_config=asdict(train_cfg),
                    best_val=best_score,
                    epoch=epoch + 1,
                    schema=SCHEMA_VERSION,
                )
                payload["lora"] = {"adapter": adapter, "layers": lora_layers}
            else:
                payload = net.checkpoint(
                    train_config=asdict(train_cfg),
                    best_val=best_score,
                    epoch=epoch + 1,
                    schema=SCHEMA_VERSION,
                )
            temp = save.with_suffix(save.suffix + ".tmp")
            torch.save(payload, temp)
            temp.replace(save)
            print(
                f"[soft-v3] best checkpoint ({metric_key}={best_score:.4f}) "
                f"-> {save}"
            )
        else:
            since_improved += 1
            if (train_cfg.early_stop_patience > 0
                    and since_improved >= train_cfg.early_stop_patience):
                print(f"[soft-v3] 早期終了: {metric_key} が "
                      f"{since_improved}エポック非改善 (best={best_score:.4f})")
                break
    if tb:
        tb.close()
    return net
