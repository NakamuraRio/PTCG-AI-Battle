#!/usr/bin/env python
"""Evaluate Phi checkpoints for PBRS potential quality."""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


TURN_BINS = (
    ("turn0", -10**9, 0),
    ("turn1_4", 1, 4),
    ("turn5_8", 5, 8),
    ("turn9_12", 9, 12),
    ("turn13p", 13, 10**9),
)


def _load_shard(path: str) -> list[dict]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "samples" in obj:
        return list(obj["samples"])
    return list(obj)


def _shard_paths(pattern: str) -> list[str]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no shards matched: {pattern}")
    return paths


def _split_games(paths: list[str], val_split: float, seed: int) -> set[int]:
    games: set[int] = set()
    for path in paths:
        for sample in _load_shard(path):
            games.add(int(sample["game_id"]))
    ordered = sorted(games)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    n_val = max(1, int(len(ordered) * val_split)) if len(ordered) > 1 else len(ordered)
    return set(ordered[:n_val])


def _turn_bin(turn: int) -> str:
    for name, lo, hi in TURN_BINS:
        if lo <= turn <= hi:
            return name
    return "turn13p"


def _rank_auc(labels: np.ndarray, probs: np.ndarray) -> float | None:
    labels = labels.astype(np.float64)
    probs = probs.astype(np.float64)
    pos = labels == 1.0
    neg = labels == 0.0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(probs, kind="mergesort")
    ranks = np.empty_like(probs, dtype=np.float64)
    sorted_probs = probs[order]
    i = 0
    while i < len(probs):
        j = i + 1
        while j < len(probs) and sorted_probs[j] == sorted_probs[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _ece(labels: np.ndarray, probs: np.ndarray, bins: int = 10) -> float | None:
    if len(labels) == 0:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(len(labels))
    err = 0.0
    for i in range(bins):
        if i == bins - 1:
            mask = (probs >= edges[i]) & (probs <= edges[i + 1])
        else:
            mask = (probs >= edges[i]) & (probs < edges[i + 1])
        if not bool(mask.any()):
            continue
        err += float(mask.sum()) / total * abs(float(probs[mask].mean()) - float(labels[mask].mean()))
    return err


def _basic_stats(values: np.ndarray) -> dict[str, float | int | None]:
    if len(values) == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _prediction_metrics(rows: list[dict]) -> dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "auc": None,
            "brier": None,
            "ece": None,
            "return_mse": None,
            "return_mae": None,
        }
    target = np.asarray([r["target"] for r in rows], dtype=np.float64)
    pred = np.asarray([r["phi"] for r in rows], dtype=np.float64)
    labels = np.clip((target + 1.0) * 0.5, 0.0, 1.0)
    probs = np.clip((pred + 1.0) * 0.5, 0.0, 1.0)
    return {
        "n": int(len(rows)),
        "auc": _rank_auc(labels, probs),
        "brier": float(np.mean((probs - labels) ** 2)),
        "ece": _ece(labels, probs),
        "return_mse": float(np.mean((pred - target) ** 2)),
        "return_mae": float(np.mean(np.abs(pred - target))),
    }


def _delta_metrics(rows: list[dict], gamma: float) -> dict[str, Any]:
    by_seq: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        by_seq.setdefault((row["game_id"], row["side"]), []).append(row)

    deltas: list[dict] = []
    for seq in by_seq.values():
        seq.sort(key=lambda r: r["decision_index"])
        for i, row in enumerate(seq):
            next_phi = seq[i + 1]["phi"] if i + 1 < len(seq) else 0.0
            delta = gamma * next_phi - row["phi"]
            deltas.append({
                "delta": float(delta),
                "abs_delta": abs(float(delta)),
                "target": row["target"],
                "turn_bin": row["turn_bin"],
            })

    def summarize(items: list[dict]) -> dict[str, float | int | None]:
        if not items:
            return {
                "n": 0,
                "mean": None,
                "std": None,
                "abs_mean": None,
                "p50": None,
                "p90": None,
                "p99": None,
            }
        arr = np.asarray([x["delta"] for x in items], dtype=np.float64)
        abs_arr = np.abs(arr)
        return {
            "n": int(len(items)),
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "abs_mean": float(abs_arr.mean()),
            "p50": float(np.quantile(abs_arr, 0.50)),
            "p90": float(np.quantile(abs_arr, 0.90)),
            "p99": float(np.quantile(abs_arr, 0.99)),
        }

    by_outcome = {
        "win": summarize([d for d in deltas if d["target"] > 0]),
        "loss": summarize([d for d in deltas if d["target"] < 0]),
        "draw": summarize([d for d in deltas if d["target"] == 0]),
    }
    by_turn = {
        name: summarize([d for d in deltas if d["turn_bin"] == name])
        for name, _, _ in TURN_BINS
    }
    return {"overall": summarize(deltas), "by_outcome": by_outcome, "by_turn": by_turn}


@torch.no_grad()
def evaluate_phi(args: argparse.Namespace) -> dict[str, Any]:
    from ptcg_rl.soft_distill_v3.model import collate_v3, load_checkpoint

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    paths = _shard_paths(args.expert_glob)
    val_games = _split_games(paths, args.val_split, args.seed)
    net, payload = load_checkpoint(args.checkpoint, device)
    net.eval()

    rows: list[dict] = []
    for path in paths:
        samples = [s for s in _load_shard(path) if int(s["game_id"]) in val_games]
        for start in range(0, len(samples), args.batch_size):
            chunk = samples[start:start + args.batch_size]
            batch = collate_v3(chunk, device)
            _, _, phi = net(batch)
            phi_np = phi.detach().cpu().numpy()
            for sample, pred in zip(chunk, phi_np, strict=True):
                turn = int(sample.get("turn", 0))
                rows.append({
                    "game_id": int(sample["game_id"]),
                    "side": int(sample.get("side", 0)),
                    "decision_index": int(sample.get("decision_index", len(rows))),
                    "turn": turn,
                    "turn_bin": _turn_bin(turn),
                    "target": float(sample["value"]),
                    "phi": float(pred),
                    "won": bool(sample.get("won", float(sample["value"]) > 0)),
                })

    pred_arr = np.asarray([r["phi"] for r in rows], dtype=np.float64)
    metrics = {
        "checkpoint": args.checkpoint,
        "expert_glob": args.expert_glob,
        "device": str(device),
        "history_events": args.history_events,
        "gamma": args.gamma,
        "val_split": args.val_split,
        "seed": args.seed,
        "model_config": payload.get("model_config", {}),
        "n_val_games": len(val_games),
        "n_val_samples": len(rows),
        "overall": _prediction_metrics(rows),
        "turn_bins": {
            name: _prediction_metrics([r for r in rows if r["turn_bin"] == name])
            for name, _, _ in TURN_BINS
        },
        "prediction_range": _basic_stats(pred_arr),
        "delta_phi": _delta_metrics(rows, args.gamma),
    }
    return metrics


def _format_metric(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_markdown(metrics: dict[str, Any], path: Path) -> None:
    lines = [
        "# Phi Evaluation",
        "",
        f"- checkpoint: `{metrics['checkpoint']}`",
        f"- samples: {metrics['n_val_samples']} / games: {metrics['n_val_games']}",
        f"- gamma: {metrics['gamma']}",
        "",
        "## Prediction",
        "",
        "| split | n | AUC | Brier | ECE | return MSE | return MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    splits = {"overall": metrics["overall"], **metrics["turn_bins"]}
    for name, vals in splits.items():
        lines.append(
            "| {name} | {n} | {auc} | {brier} | {ece} | {mse} | {mae} |".format(
                name=name,
                n=vals["n"],
                auc=_format_metric(vals["auc"]),
                brier=_format_metric(vals["brier"]),
                ece=_format_metric(vals["ece"]),
                mse=_format_metric(vals["return_mse"]),
                mae=_format_metric(vals["return_mae"]),
            )
        )
    pr = metrics["prediction_range"]
    delta = metrics["delta_phi"]["overall"]
    lines += [
        "",
        "## Range And Delta",
        "",
        f"- Phi range: min={_format_metric(pr['min'])}, max={_format_metric(pr['max'])}, "
        f"mean={_format_metric(pr['mean'])}, std={_format_metric(pr['std'])}",
        f"- abs DeltaPhi: mean={_format_metric(delta['abs_mean'])}, "
        f"p90={_format_metric(delta['p90'])}, p99={_format_metric(delta['p99'])}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--expert-glob", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--out-md", default=None)
    parser.add_argument("--history-events", type=int, default=96)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    metrics = evaluate_phi(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    md = Path(args.out_md) if args.out_md else out.with_suffix(".md")
    write_markdown(metrics, md)
    print(f"[eval-phi] wrote {out}")
    print(f"[eval-phi] wrote {md}")


if __name__ == "__main__":
    main()
