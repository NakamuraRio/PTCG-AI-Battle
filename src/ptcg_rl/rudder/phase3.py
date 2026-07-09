"""RUDDER Phase 3: fixed attributionを使ったオフライン方策評価。

Phase 2の学習から独立したraw held-out test上で、各target checkpointが
実行済み行動へ与えるexact log-probを再計算する。収集方策のlog-probとの
比からtrajectory WISとRUDDER-WPDISを求め、各方策のon-policy実測値を
正解基準として誤差・順位・ESSを評価する。

Phase 2 gateを通過していない寄与をPPOへ接続しないため、本実行は
completeなPhase 1とpassしたPhase 2を必須とする。部分データの配線確認は
明示的なallow_provisional指定時だけ許可する。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ..soft_distill_v3.model import collate_v3, load_checkpoint
from ..soft_distill_v3.ppo import action_logprob_entropy
from .collector import PHASE1_SCHEMA, sha256_file
from .phase0 import _json_safe
from .phase2 import PHASE2_SCHEMA

PHASE3_SCHEMA = "rudder-phase3-v1"


@dataclass(frozen=True)
class Phase3Config:
    phase1_dir: str = "data/rudder/Alakazam/phase1_v1"
    phase2_metrics_path: str = "results/alakazam_rudder_phase2_metrics.json"
    attributions_path: str = "data/rudder/Alakazam/phase2_attributions.pt"
    cache_path: str = "data/rudder/Alakazam/phase3_ope_cache.pt"
    metrics_path: str = "results/alakazam_rudder_phase3_metrics.json"
    report_path: str = "results/alakazam_rudder_phase3_report.md"
    batch_size: int = 256
    bootstrap_samples: int = 500
    bootstrap_seed: int = 73
    ci_alpha: float = 0.05
    log_weight_clip: float = 8.0
    device: str = "auto"
    max_games: int | None = None
    allow_provisional: bool = False


def _device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _validate_inputs(cfg: Phase3Config) -> tuple[dict, dict, dict]:
    root = Path(cfg.phase1_dir)
    manifest = _read_json(root / "manifest.json")
    if manifest.get("schema") != PHASE1_SCHEMA:
        raise ValueError("Phase 1 manifest schema mismatch")
    phase2 = _read_json(cfg.phase2_metrics_path)
    if phase2.get("schema") != PHASE2_SCHEMA:
        raise ValueError("Phase 2 metrics schema mismatch")
    artifact = torch.load(
        cfg.attributions_path, map_location="cpu", weights_only=False
    )
    if artifact.get("schema") != PHASE2_SCHEMA:
        raise ValueError("Phase 2 attribution schema mismatch")
    if not cfg.allow_provisional:
        if manifest.get("status") != "complete":
            raise RuntimeError("Phase 1が未完了です")
        if phase2.get("data", {}).get("phase1_status_at_build") != "complete":
            raise RuntimeError("Phase 2がcompleteなPhase 1を使用していません")
        if phase2.get("phase2_config", {}).get("max_games") is not None:
            raise RuntimeError("Phase 2が部分データで実行されています")
        if not bool(phase2.get("phase2_passed", False)):
            raise RuntimeError(
                "Phase 2 gate未通過のためPhase 3本評価を禁止します"
            )
        if artifact.get("subset") != "raw_heldout_test_natural_outcomes":
            raise RuntimeError("Phase 3にはraw held-out attributionが必要です")
    return manifest, phase2, artifact


def _artifact_signature(path: str | Path) -> dict:
    value = Path(path)
    return {
        "path": str(value),
        "size": value.stat().st_size,
        "mtime_ns": value.stat().st_mtime_ns,
        "sha256": sha256_file(value),
    }


def _load_logged_games(
    phase1_dir: str,
    wanted_ids: set[int],
) -> dict[int, dict]:
    games: dict[int, dict] = {}
    for path in sorted(Path(phase1_dir).glob("shard_*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        for game in payload.get("games") or []:
            game_id = int(game["game_id"])
            if game_id in wanted_ids:
                games[game_id] = game
        if len(games) == len(wanted_ids):
            break
    missing = wanted_ids - games.keys()
    if missing:
        raise ValueError(f"Phase 1にartifact game_idがありません: {sorted(missing)[:10]}")
    return games


@torch.no_grad()
def _target_log_probs(
    decisions: Sequence[dict],
    checkpoint: str,
    temperature: float,
    *,
    batch_size: int,
    device: str,
) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    model, _ = load_checkpoint(checkpoint, device)
    model.eval()
    output = np.empty(len(decisions), dtype=np.float32)
    for start in range(0, len(decisions), batch_size):
        chunk = decisions[start:start + batch_size]
        batch = collate_v3([decision["sample"] for decision in chunk], device)
        candidate_logits, count_logits, _ = model(batch)
        candidate_logits = candidate_logits / temperature
        count_logits = count_logits / temperature
        for offset, decision in enumerate(chunk):
            row = start + offset
            logp, _ = action_logprob_entropy(
                candidate_logits[offset],
                count_logits[offset],
                batch.candidate_mask[offset],
                int(decision["min_count"]),
                int(decision["max_count"]),
                int(decision["executed_count"]),
                [int(index) for index in decision["executed_action"]],
            )
            output[row] = float(logp)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return output


def build_phase3_cache(
    cfg: Phase3Config,
    *,
    rebuild: bool = False,
) -> tuple[list[dict], list[str], dict]:
    manifest, phase2, artifact = _validate_inputs(cfg)
    artifact_games = list(artifact.get("games") or [])
    if cfg.max_games is not None:
        artifact_games = artifact_games[:cfg.max_games]
    if not artifact_games:
        raise ValueError("Phase 2 attribution gameがありません")
    behavior_specs = {
        str(spec["name"]): {
            "checkpoint": str(spec["checkpoint"]),
            "temperature": float(spec["temperature"]),
        }
        for spec in manifest["config"]["behaviors"]
    }
    behavior_names = sorted(behavior_specs)
    behavior_hashes = dict(manifest["behavior_hashes"])
    for name, spec in behavior_specs.items():
        digest = sha256_file(spec["checkpoint"])
        if digest != behavior_hashes[name]:
            raise ValueError(f"target checkpoint hash mismatch: {name}")
        spec["sha256"] = digest
    expected = {
        "schema": PHASE3_SCHEMA,
        "phase1_fingerprint": manifest.get("config_fingerprint"),
        "phase2_split_hash": phase2.get("split", {}).get("split_hash"),
        "artifact_signature": _artifact_signature(cfg.attributions_path),
        "behavior_specs": behavior_specs,
        "max_games": cfg.max_games,
    }
    cache = Path(cfg.cache_path)
    if cache.exists() and not rebuild:
        payload = torch.load(cache, map_location="cpu", weights_only=False)
        if all(payload.get(key) == value for key, value in expected.items()):
            print(
                f"[RUDDER Phase3] OPE cacheを再利用: {cache} "
                f"games={len(payload['games'])}",
                flush=True,
            )
            return payload["games"], payload["behaviors"], payload["metadata"]

    artifact_by_id = {
        int(game["game_id"]): game for game in artifact_games
    }
    logged = _load_logged_games(cfg.phase1_dir, set(artifact_by_id))
    games: list[dict] = []
    flat_decisions: list[dict] = []
    slices: list[tuple[int, int]] = []
    max_conservation_error = 0.0
    for game_id in sorted(artifact_by_id):
        source = logged[game_id]
        attribution = artifact_by_id[game_id]
        decisions = list(source.get("decisions") or [])
        if len(decisions) != len(attribution["redistributed_advantage"]):
            raise ValueError(f"decision length mismatch: game_id={game_id}")
        if str(source["behavior_name"]) != str(attribution["behavior"]):
            raise ValueError(f"behavior mismatch: game_id={game_id}")
        terminal_reward = float(source["terminal_reward"])
        if terminal_reward != float(attribution["terminal_reward"]):
            raise ValueError(f"terminal reward mismatch: game_id={game_id}")
        behavior_logp = np.asarray([
            float(decision["behavior_log_prob"]) for decision in decisions
        ], dtype=np.float32)
        artifact_logp = np.asarray(
            attribution["behavior_log_probs"], dtype=np.float32
        )
        if not np.allclose(behavior_logp, artifact_logp, atol=1e-6):
            raise ValueError(f"behavior log-prob mismatch: game_id={game_id}")
        redistributed = np.asarray(
            attribution["redistributed_advantage"], dtype=np.float32
        )
        baseline = float(attribution["baseline_return"])
        error = abs(float(redistributed.sum()) + baseline - terminal_reward)
        max_conservation_error = max(max_conservation_error, error)
        start = len(flat_decisions)
        flat_decisions.extend(decisions)
        end = len(flat_decisions)
        slices.append((start, end))
        games.append({
            "game_id": game_id,
            "behavior": str(source["behavior_name"]),
            "opponent": str(source["opponent"]),
            "side": int(source["learner_side"]),
            "terminal_reward": terminal_reward,
            "baseline_return": baseline,
            "redistributed_advantage": redistributed,
            "behavior_log_probs": behavior_logp,
            "target_log_probs": {},
        })

    device = _device(cfg.device)
    identity_differences: dict[str, list[np.ndarray]] = {
        name: [] for name in behavior_names
    }
    for target in behavior_names:
        spec = behavior_specs[target]
        print(
            f"[RUDDER Phase3] target log-prob: {target} "
            f"decisions={len(flat_decisions)}",
            flush=True,
        )
        scores = _target_log_probs(
            flat_decisions,
            spec["checkpoint"],
            spec["temperature"],
            batch_size=cfg.batch_size,
            device=device,
        )
        for game, (start, end) in zip(games, slices):
            values = scores[start:end].copy()
            game["target_log_probs"][target] = values
            if game["behavior"] == target:
                identity_differences[target].append(
                    values - game["behavior_log_probs"]
                )
    identity = {}
    for target, rows in identity_differences.items():
        values = np.concatenate(rows) if rows else np.empty(0)
        identity[target] = {
            "decisions": int(len(values)),
            "mean_abs_error": (
                float(np.abs(values).mean()) if len(values) else float("nan")
            ),
            "max_abs_error": (
                float(np.abs(values).max()) if len(values) else float("nan")
            ),
        }
    metadata = {
        **expected,
        "games": len(games),
        "decisions": len(flat_decisions),
        "phase1_status": manifest.get("status"),
        "phase2_passed": bool(phase2.get("phase2_passed", False)),
        "phase2_max_games": phase2.get("phase2_config", {}).get("max_games"),
        "artifact_subset": artifact.get("subset"),
        "max_conservation_error": max_conservation_error,
        "identity_log_prob": identity,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(cache.suffix + ".tmp")
    torch.save({
        **expected,
        "games": games,
        "behaviors": behavior_names,
        "metadata": metadata,
    }, temp)
    temp.replace(cache)
    return games, behavior_names, metadata


def _normalized_weights(
    log_weights: np.ndarray,
    clip: float | None = None,
) -> tuple[np.ndarray, float]:
    values = np.asarray(log_weights, dtype=np.float64)
    if clip is not None:
        values = np.clip(values, -clip, clip)
    shifted = values - values.max()
    weights = np.exp(shifted)
    normalized = weights / weights.sum()
    ess = float(1.0 / np.square(normalized).sum())
    return normalized, ess


def trajectory_wis(
    games: Sequence[dict],
    target: str,
    *,
    clip: float | None = None,
) -> dict:
    log_weights = np.asarray([
        float(np.sum(
            game["target_log_probs"][target] - game["behavior_log_probs"]
        ))
        for game in games
    ])
    rewards = np.asarray([game["terminal_reward"] for game in games])
    weights, ess = _normalized_weights(log_weights, clip)
    return {
        "estimate": float(np.dot(weights, rewards)),
        "ess": ess,
        "ess_ratio": ess / max(len(games), 1),
        "log_weight": {
            "min": float(log_weights.min()),
            "median": float(np.median(log_weights)),
            "max": float(log_weights.max()),
        },
    }


def rudder_wpdis(
    games: Sequence[dict],
    target: str,
    *,
    clip: float | None = None,
) -> dict:
    estimate = float(np.mean([game["baseline_return"] for game in games]))
    cumulative = [
        np.cumsum(
            game["target_log_probs"][target] - game["behavior_log_probs"]
        ).astype(np.float64)
        for game in games
    ]
    max_length = max(len(row) for row in cumulative)
    ess_rows: list[float] = []
    active_rows: list[int] = []
    for step in range(max_length):
        # 終了済みtrajectoryも吸収状態として最終weightを保持し、
        # 報酬0で正規化分母へ残す。除外すると可変長ゲーム間で
        # 正負の寄与キャンセルが壊れ、identity policyでも保存則を失う。
        log_weights = np.asarray([
            row[min(step, len(row) - 1)] for row in cumulative
        ])
        weights, ess = _normalized_weights(log_weights, clip)
        rewards = np.asarray([
            (
                game["redistributed_advantage"][step]
                if step < len(game["redistributed_advantage"])
                else 0.0
            )
            for game in games
        ])
        estimate += float(np.dot(weights, rewards))
        ess_rows.append(ess)
        active_rows.append(sum(
            step < len(game["redistributed_advantage"]) for game in games
        ))
    ess_ratios = np.asarray(ess_rows) / max(len(games), 1)
    return {
        "estimate": estimate,
        "steps": max_length,
        "ess": {
            "minimum": float(np.min(ess_rows)),
            "minimum_ratio": float(np.min(ess_ratios)),
            "median_ratio": float(np.median(ess_ratios)),
            "final": float(ess_rows[-1]),
            "final_ratio": float(ess_ratios[-1]),
            "active_games_final": int(active_rows[-1]),
        },
    }


def _on_policy_reference(games: Sequence[dict], target: str) -> dict:
    rewards = np.asarray([
        game["terminal_reward"]
        for game in games
        if game["behavior"] == target
    ], dtype=np.float64)
    if not len(rewards):
        raise ValueError(f"on-policy gameがありません: {target}")
    mean = float(rewards.mean())
    standard_error = float(rewards.std(ddof=1) / math.sqrt(len(rewards)))
    return {
        "games": int(len(rewards)),
        "estimate": mean,
        "standard_error": standard_error,
        "normal_95ci": [
            max(-1.0, mean - 1.96 * standard_error),
            min(1.0, mean + 1.96 * standard_error),
        ],
    }


def _bootstrap_indices(
    games: Sequence[dict],
    samples: int,
    seed: int,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, str, int], list[int]] = {}
    for index, game in enumerate(games):
        key = (game["behavior"], game["opponent"], int(game["side"]))
        strata.setdefault(key, []).append(index)
    output: list[np.ndarray] = []
    for _ in range(samples):
        rows = [
            rng.choice(indices, size=len(indices), replace=True)
            for indices in strata.values()
        ]
        output.append(np.concatenate(rows))
    return output


def _confidence_interval(
    values: Sequence[float],
    alpha: float,
) -> list[float]:
    return [
        float(np.quantile(values, alpha / 2)),
        float(np.quantile(values, 1 - alpha / 2)),
    ]


def _rank_agreement(reference: dict[str, float], estimate: dict[str, float]) -> float:
    names = sorted(reference)
    agreements: list[float] = []
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            expected = np.sign(reference[first] - reference[second])
            actual = np.sign(estimate[first] - estimate[second])
            if expected == 0:
                continue
            agreements.append(float(expected == actual))
    return float(np.mean(agreements)) if agreements else float("nan")


def evaluate_ope(
    games: Sequence[dict],
    behaviors: Sequence[str],
    cfg: Phase3Config,
) -> dict:
    bootstrap = _bootstrap_indices(
        games, cfg.bootstrap_samples, cfg.bootstrap_seed
    )
    targets: dict[str, dict] = {}
    for target in behaviors:
        reference = _on_policy_reference(games, target)
        identity_games = [
            game for game in games if game["behavior"] == target
        ]
        identity_wis = trajectory_wis(identity_games, target)
        identity_wpdis = rudder_wpdis(identity_games, target)
        wis = trajectory_wis(games, target)
        clipped_wis = trajectory_wis(
            games, target, clip=cfg.log_weight_clip
        )
        wpdis = rudder_wpdis(games, target)
        clipped_wpdis = rudder_wpdis(
            games, target, clip=cfg.log_weight_clip
        )
        wis_samples: list[float] = []
        wpdis_samples: list[float] = []
        for indices in bootstrap:
            sampled = [games[int(index)] for index in indices]
            wis_samples.append(trajectory_wis(
                sampled, target, clip=cfg.log_weight_clip
            )["estimate"])
            wpdis_samples.append(rudder_wpdis(
                sampled, target, clip=cfg.log_weight_clip
            )["estimate"])
        clipped_wis["bootstrap_ci"] = _confidence_interval(
            wis_samples, cfg.ci_alpha
        )
        clipped_wpdis["bootstrap_ci"] = _confidence_interval(
            wpdis_samples, cfg.ci_alpha
        )
        for estimate in (wis, clipped_wis, wpdis, clipped_wpdis):
            estimate["absolute_error_vs_on_policy"] = abs(
                estimate["estimate"] - reference["estimate"]
            )
        targets[target] = {
            "on_policy": reference,
            "identity_subset_wis": identity_wis,
            "identity_subset_wpdis": identity_wpdis,
            "trajectory_wis": wis,
            "trajectory_wis_clipped": clipped_wis,
            "rudder_wpdis": wpdis,
            "rudder_wpdis_clipped": clipped_wpdis,
        }
    reference_ranking = {
        name: values["on_policy"]["estimate"]
        for name, values in targets.items()
    }
    wis_ranking = {
        name: values["trajectory_wis_clipped"]["estimate"]
        for name, values in targets.items()
    }
    wpdis_ranking = {
        name: values["rudder_wpdis_clipped"]["estimate"]
        for name, values in targets.items()
    }
    return {
        "targets": targets,
        "ranking": {
            "on_policy": reference_ranking,
            "trajectory_wis_clipped": wis_ranking,
            "rudder_wpdis_clipped": wpdis_ranking,
            "wis_pairwise_agreement": _rank_agreement(
                reference_ranking, wis_ranking
            ),
            "wpdis_pairwise_agreement": _rank_agreement(
                reference_ranking, wpdis_ranking
            ),
        },
    }


def _markdown_report(metrics: dict) -> str:
    lines = [
        "# RUDDER Phase 3 オフライン方策評価",
        "",
        "> held-out自然分布上でtarget log-probを再計算し、",
        "> on-policy実測値に対してWIS/RUDDER-WPDISを検証する。",
        "",
        "## データ",
        "",
        f"- ゲーム数: {metrics['data']['games']}",
        f"- 意思決定数: {metrics['data']['decisions']}",
        f"- attribution subset: {metrics['data']['artifact_subset']}",
        "",
        "## 方策価値",
        "",
        "| target | On-policy | WIS clipped | RUDDER-WPDIS clipped | WPDIS ESS比(min) |",
        "|---|---:|---:|---:|---:|",
    ]
    for target, result in metrics["ope"]["targets"].items():
        lines.append(
            f"| {target} | {result['on_policy']['estimate']:.3f} "
            f"| {result['trajectory_wis_clipped']['estimate']:.3f} "
            f"| {result['rudder_wpdis_clipped']['estimate']:.3f} "
            f"| {result['rudder_wpdis_clipped']['ess']['minimum_ratio']:.3f} |"
        )
    lines.extend(["", "## Gate判定", ""])
    for name, gate in metrics["gates"].items():
        lines.append(
            f"- {'PASS' if gate['passed'] else 'FAIL'} `{name}`: "
            f"{gate['value']:.4f}（基準 {gate['criterion']}）"
        )
    lines.extend([
        "",
        "## 判定",
        "",
        (
            "**Phase 3 gate通過。限定的なPPO接続実験へ進めます。**"
            if metrics["phase3_passed"]
            else "**Phase 3 gate未通過。寄与をPPOへ接続しません。**"
        ),
        "",
    ])
    return "\n".join(lines)


def run_phase3(cfg: Phase3Config, *, rebuild_cache: bool = False) -> dict:
    games, behaviors, data_meta = build_phase3_cache(
        cfg, rebuild=rebuild_cache
    )
    ope = evaluate_ope(games, behaviors, cfg)
    identity_max = max(
        row["max_abs_error"]
        for row in data_meta["identity_log_prob"].values()
    )
    identity_mean = max(
        row["mean_abs_error"]
        for row in data_meta["identity_log_prob"].values()
    )
    wpdis_errors = [
        result["rudder_wpdis_clipped"]["absolute_error_vs_on_policy"]
        for result in ope["targets"].values()
    ]
    wpdis_ess = [
        result["rudder_wpdis_clipped"]["ess"]["minimum_ratio"]
        for result in ope["targets"].values()
    ]
    identity_estimator_errors = [
        abs(
            result["identity_subset_wpdis"]["estimate"]
            - result["on_policy"]["estimate"]
        )
        for result in ope["targets"].values()
    ]
    ci_coverage = []
    for result in ope["targets"].values():
        reference = result["on_policy"]["estimate"]
        low, high = result["rudder_wpdis_clipped"]["bootstrap_ci"]
        ci_coverage.append(float(low <= reference <= high))
    gates = {
        "identity_log_prob_mean_error": {
            "value": identity_mean,
            "criterion": "<= 1e-4",
            "passed": identity_mean <= 1e-4,
        },
        "identity_log_prob_max_error": {
            "value": identity_max,
            "criterion": "<= 2e-2",
            "passed": identity_max <= 2e-2,
        },
        "reward_conservation_error": {
            "value": data_meta["max_conservation_error"],
            "criterion": "<= 1e-5",
            "passed": data_meta["max_conservation_error"] <= 1e-5,
        },
        "identity_wpdis_error": {
            "value": max(identity_estimator_errors),
            "criterion": "<= 0.02",
            "passed": max(identity_estimator_errors) <= 0.02,
        },
        "max_wpdis_error": {
            "value": max(wpdis_errors),
            "criterion": "<= 0.10",
            "passed": max(wpdis_errors) <= 0.10,
        },
        "min_wpdis_ess_ratio": {
            "value": min(wpdis_ess),
            "criterion": ">= 0.01",
            "passed": min(wpdis_ess) >= 0.01,
        },
        "wpdis_rank_agreement": {
            "value": ope["ranking"]["wpdis_pairwise_agreement"],
            "criterion": ">= 1.00",
            "passed": ope["ranking"]["wpdis_pairwise_agreement"] >= 1.0,
        },
        "wpdis_ci_coverage": {
            "value": float(np.mean(ci_coverage)),
            "criterion": ">= 2/3",
            "passed": float(np.mean(ci_coverage)) >= 2 / 3,
        },
    }
    metrics = {
        "schema": PHASE3_SCHEMA,
        "phase3_config": asdict(cfg),
        "data": data_meta,
        "behaviors": behaviors,
        "ope": ope,
        "gates": gates,
        "phase3_passed": all(gate["passed"] for gate in gates.values()),
        "limitations": [
            "WIS/WPDISはsequential ignorabilityと十分なaction supportを仮定する",
            "clipped estimatorは分散を下げる代わりにbiasを導入する",
            "Phase 3通過後もPPO接続は小規模A/Bとterminal reward併用から始める",
        ],
    }
    safe = _json_safe(metrics)
    metrics_path = Path(cfg.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(safe, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path = Path(cfg.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_markdown_report(metrics), encoding="utf-8")
    return metrics
