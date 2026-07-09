#!/usr/bin/env python
"""Calibrate Phi probability-head checkpoints with temperature/bias scaling."""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def _load_shard(path: str) -> list[dict]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "samples" in obj:
        return list(obj["samples"])
    return list(obj)


def _split_games(samples: list[dict], val_split: float, seed: int) -> set[int]:
    games = sorted({int(s["game_id"]) for s in samples})
    rng = random.Random(seed)
    rng.shuffle(games)
    n_val = max(1, int(len(games) * val_split)) if len(games) > 1 else len(games)
    return set(games[:n_val])


@torch.no_grad()
def _collect_logits(
    net,
    samples: list[dict],
    batch_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    from ptcg_rl.soft_distill_v3.model import collate_v3

    logits: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for start in range(0, len(samples), batch_size):
        chunk = samples[start:start + batch_size]
        batch = collate_v3(chunk, device)
        *_, raw_value = net(batch, return_value_raw=True)
        logits.append(raw_value.detach().cpu())
        targets.append(torch.tensor([float(s["value"]) for s in chunk]))
    raw = torch.cat(logits).float()
    target = torch.cat(targets).float().add(1.0).mul(0.5).clamp(0.0, 1.0)
    return raw, target


def _ece(labels: torch.Tensor, probs: torch.Tensor, bins: int = 10) -> float:
    total = max(int(labels.numel()), 1)
    err = 0.0
    for i in range(bins):
        lo = i / bins
        hi = (i + 1) / bins
        mask = (probs >= lo) & (probs <= hi if i == bins - 1 else probs < hi)
        if bool(mask.any()):
            err += float(mask.sum()) / total * abs(float(probs[mask].mean() - labels[mask].mean()))
    return err


def _fit_calibration(raw: torch.Tensor, target: torch.Tensor, steps: int) -> dict:
    raw = raw.float()
    target = target.float()
    log_temp = torch.zeros((), requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([log_temp, bias], lr=0.2, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        temp = log_temp.exp().clamp(min=1e-4, max=100.0)
        loss = F.binary_cross_entropy_with_logits((raw + bias) / temp, target)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        temp = float(log_temp.exp().clamp(min=1e-4, max=100.0))
        b = float(bias)
        before_probs = torch.sigmoid(raw)
        after_logits = (raw + b) / temp
        after_probs = torch.sigmoid(after_logits)
        return {
            "temperature": temp,
            "bias": b,
            "before_bce": float(F.binary_cross_entropy_with_logits(raw, target)),
            "after_bce": float(F.binary_cross_entropy_with_logits(after_logits, target)),
            "before_brier": float(((before_probs - target) ** 2).mean()),
            "after_brier": float(((after_probs - target) ** 2).mean()),
            "before_ece": _ece(target, before_probs),
            "after_ece": _ece(target, after_probs),
            "n": int(target.numel()),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--expert-glob", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--metrics-out", default=None)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()

    from ptcg_rl.soft_distill_v3.model import load_checkpoint

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(glob.glob(args.expert_glob))
    if not paths:
        raise FileNotFoundError(args.expert_glob)
    samples: list[dict] = []
    for path in paths:
        samples.extend(_load_shard(path))
    val_games = _split_games(samples, args.val_split, args.seed)
    val_samples = [s for s in samples if int(s["game_id"]) in val_games]

    net, payload = load_checkpoint(args.checkpoint, device)
    net.eval()
    raw, target = _collect_logits(net, val_samples, args.batch_size, str(device))
    metrics = _fit_calibration(raw, target, args.steps)

    cfg = replace(
        net.config,
        value_output="prob",
        value_temperature=metrics["temperature"],
        value_bias=metrics["bias"],
    )
    payload = dict(payload)
    payload["model_config"] = asdict(cfg)
    payload["calibration"] = {
        **metrics,
        "source_checkpoint": args.checkpoint,
        "expert_glob": args.expert_glob,
        "val_split": args.val_split,
        "seed": args.seed,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    metrics_out = Path(args.metrics_out) if args.metrics_out else out.with_suffix(".calibration.json")
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(payload["calibration"], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[calibrate-phi] wrote {out}")
    print(f"[calibrate-phi] wrote {metrics_out}")
    print(
        "[calibrate-phi] "
        f"temp={metrics['temperature']:.4f} bias={metrics['bias']:.4f} "
        f"brier {metrics['before_brier']:.4f}->{metrics['after_brier']:.4f} "
        f"ece {metrics['before_ece']:.4f}->{metrics['after_ece']:.4f}"
    )


if __name__ == "__main__":
    main()
