"""RUDDER Phase 2: exact-action trajectoryによるオフライン行動寄与検証。

Phase 1 collectorが保存した実行行動だけを用い、公開情報系列から
終端勝敗を予測する。State-onlyとState+Actionを同一splitで比較し、
行動を追加することに予測上の増分があるか、予測差分による寄与が
seed間で再現するかを判定する。

behavior名・behavior log-probはReturn Predictorへ入力しない。これらはsplitの
層別化とoff-policy support診断にだけ用い、
収集方策の識別によるリークを防ぐ。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ..soft_distill_v3 import features as v3
from .collector import PHASE1_SCHEMA, validate_shard_payload
from .phase0 import (
    Normalizer,
    ReturnPredictor,
    Split,
    _device,
    _json_safe,
    _opponent_prior,
    _prior_predictions,
    _progress_predictions,
    attribution_report,
    attribution_stability,
    evaluate_predictions,
    fit_normalizer,
    predict_games,
    train_predictor,
    vectorize_sample,
)

PHASE2_SCHEMA = "rudder-phase2-v1"
EVENT_ACTOR_CLASSES = 3


@dataclass(frozen=True)
class Phase2Config:
    phase1_dir: str = "data/rudder/Alakazam/phase1_v1"
    cache_path: str = "data/rudder/Alakazam/phase2_compact.pt"
    attributions_path: str = "data/rudder/Alakazam/phase2_attributions.pt"
    checkpoint_dir: str = "decks/Alakazam/models/rudder_phase2"
    metrics_path: str = "results/alakazam_rudder_phase2_metrics.json"
    report_path: str = "results/alakazam_rudder_phase2_report.md"
    hidden_dim: int = 128
    opponent_emb_dim: int = 8
    num_layers: int = 1
    dropout: float = 0.0
    card_hash_bins: int = 32
    attack_hash_bins: int = 32
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    epochs: int = 15
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 4
    seeds: tuple[int, ...] = (41, 42, 43)
    device: str = "auto"
    max_games: int | None = None
    balance_strata: bool = False
    label_shuffle_control: bool = True
    label_shuffle_epochs: int = 5
    inverse_propensity_clip: float = 100.0


@dataclass
class Phase2GameSequence:
    game_id: int
    opponent: str
    opponent_id: int
    behavior: str
    behavior_id: int
    side: int
    target: float
    terminal_reward: float
    state: np.ndarray
    action: np.ndarray
    turns: np.ndarray
    decision_indices: np.ndarray
    primary_action_types: np.ndarray
    selected_counts: np.ndarray
    selected_source_ids: np.ndarray
    behavior_log_probs: np.ndarray
    behavior_entropies: np.ndarray

    @property
    def length(self) -> int:
        return int(self.state.shape[0])


@dataclass
class Phase2Run:
    variant: str
    seed: int
    checkpoint: str
    metrics: dict
    predictions: dict[int, np.ndarray] = field(repr=False)


def _source_signature(paths: Sequence[Path]) -> list[dict]:
    return [
        {
            "path": str(path),
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in paths
    ]


def _event_features(events: dict) -> np.ndarray:
    """公開イベントをSELF/OPP/CHANCE×イベント種別へ固定長化する。"""
    actor = np.asarray(
        events.get("history_player_ids", []), dtype=np.int64
    )
    event_type = np.asarray(
        events.get("history_type_ids", []), dtype=np.int64
    )
    cont = np.asarray(events.get("history_cont", []), dtype=np.float32)
    if cont.size:
        cont = cont.reshape(-1, v3.HISTORY_CONT_DIM)
    else:
        cont = np.empty((0, v3.HISTORY_CONT_DIM), dtype=np.float32)
    if not len(actor) == len(event_type) == len(cont):
        raise ValueError(
            "公開イベント配列長が不一致です: "
            f"actor={len(actor)} type={len(event_type)} cont={len(cont)}"
        )
    valid = (
        (actor >= 0)
        & (actor < EVENT_ACTOR_CLASSES)
        & (event_type >= 0)
        & (event_type < v3.NUM_LOG_TYPES)
    )
    actor = actor[valid]
    event_type = event_type[valid]
    cont = cont[valid]
    actor_hist = np.zeros(EVENT_ACTOR_CLASSES, dtype=np.float32)
    actor_type = np.zeros(
        (EVENT_ACTOR_CLASSES, v3.NUM_LOG_TYPES), dtype=np.float32
    )
    if len(actor):
        np.add.at(actor_hist, actor, 1.0)
        np.add.at(actor_type, (actor, event_type), 1.0)
        actor_hist /= len(actor)
        actor_type /= len(actor)
    mean_cont = (
        cont.mean(axis=0)
        if len(cont)
        else np.zeros(v3.HISTORY_CONT_DIM, dtype=np.float32)
    )
    last_cont = (
        cont[-1]
        if len(cont)
        else np.zeros(v3.HISTORY_CONT_DIM, dtype=np.float32)
    )
    counts = np.asarray([
        len(actor) / 96.0,
        float(np.any(actor == 0)),
        float(np.any(actor == 1)),
        float(np.any(actor == 2)),
    ], dtype=np.float32)
    return np.concatenate([
        actor_hist,
        actor_type.reshape(-1),
        mean_cont.astype(np.float32),
        last_cont.astype(np.float32),
        counts,
    ]).astype(np.float32)


def vectorize_phase2_decision(
    decision: dict,
    *,
    side: int,
    card_hash_bins: int = 32,
    attack_hash_bins: int = 32,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Phase 1のexact actionと公開イベントだけを固定長化する。"""
    sample = dict(decision["sample"])
    sample["selected"] = [
        int(index) for index in decision["executed_action"]
    ]
    sample["turn"] = int(decision.get("turn", 0))
    sample["side"] = int(side)
    state, action, meta = vectorize_sample(
        sample, card_hash_bins, attack_hash_bins
    )
    cumulative_events = {
        key: sample.get(key, [])
        for key in (
            "history_player_ids",
            "history_type_ids",
            "history_cont",
        )
    }
    recent_events = decision.get("events_before_action") or {}
    state = np.concatenate([
        state,
        _event_features(cumulative_events),
        _event_features(recent_events),
    ]).astype(np.float32)
    return state, action, meta


def _load_manifest(root: Path) -> dict:
    path = root / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Phase 1 manifestがありません: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != PHASE1_SCHEMA:
        raise ValueError(f"Phase 1 manifest schema不一致: {manifest.get('schema')}")
    return manifest


def build_phase2_cache(
    cfg: Phase2Config,
    *,
    rebuild: bool = False,
) -> tuple[list[Phase2GameSequence], list[str], list[str], dict]:
    root = Path(cfg.phase1_dir)
    manifest = _load_manifest(root)
    if manifest.get("status") != "complete" and cfg.max_games is None:
        raise RuntimeError(
            "Phase 1収集中です。本判定は完了manifestだけを使用します。"
            "スモークは--max-gamesを指定してください。"
        )
    paths = sorted(root.glob("shard_*.pt"))
    if not paths:
        raise FileNotFoundError(f"Phase 1 shardがありません: {root}")
    source_signature = _source_signature(paths)
    opponents = sorted(str(name) for name in manifest["config"]["opponents"])
    behaviors = sorted(
        str(spec["name"]) for spec in manifest["config"]["behaviors"]
    )
    opponent_to_id = {name: i for i, name in enumerate(opponents)}
    behavior_to_id = {name: i for i, name in enumerate(behaviors)}
    expected = {
        "schema": PHASE2_SCHEMA,
        "source_schema": PHASE1_SCHEMA,
        "source_fingerprint": manifest.get("config_fingerprint"),
        "source_signature": source_signature,
        "card_hash_bins": cfg.card_hash_bins,
        "attack_hash_bins": cfg.attack_hash_bins,
        "max_games": cfg.max_games,
    }
    cache = Path(cfg.cache_path)
    if cache.exists() and not rebuild:
        payload = torch.load(cache, map_location="cpu", weights_only=False)
        if all(payload.get(key) == value for key, value in expected.items()):
            print(
                f"[RUDDER Phase2] compact cacheを再利用: {cache} "
                f"games={payload['metadata']['games']}",
                flush=True,
            )
            return (
                payload["games"],
                payload["opponents"],
                payload["behaviors"],
                payload["metadata"],
            )

    games: list[Phase2GameSequence] = []
    excluded_draws = 0
    excluded_timeouts = 0
    for path in paths:
        if cfg.max_games is not None and len(games) >= cfg.max_games:
            break
        print(f"[RUDDER Phase2] compact: {path.name}", flush=True)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        validate_shard_payload(payload)
        for game in payload["games"]:
            if cfg.max_games is not None and len(games) >= cfg.max_games:
                break
            if bool(game.get("timed_out", False)):
                excluded_timeouts += 1
                continue
            reward = float(game["terminal_reward"])
            if reward == 0.0:
                excluded_draws += 1
                continue
            opponent = str(game["opponent"])
            behavior = str(game["behavior_name"])
            if opponent not in opponent_to_id or behavior not in behavior_to_id:
                raise ValueError(
                    f"manifestにないstratum: opponent={opponent} "
                    f"behavior={behavior}"
                )
            state_rows: list[np.ndarray] = []
            action_rows: list[np.ndarray] = []
            action_types: list[int] = []
            selected_counts: list[int] = []
            source_ids: list[int] = []
            turns: list[int] = []
            decision_indices: list[int] = []
            log_probs: list[float] = []
            entropies: list[float] = []
            for decision in game.get("decisions") or []:
                state, action, meta = vectorize_phase2_decision(
                    decision,
                    side=int(game["learner_side"]),
                    card_hash_bins=cfg.card_hash_bins,
                    attack_hash_bins=cfg.attack_hash_bins,
                )
                state_rows.append(state)
                action_rows.append(action)
                action_types.append(meta["primary_action_type"])
                selected_counts.append(meta["selected_count"])
                source_ids.append(meta["selected_source_id"])
                turns.append(int(decision.get("turn", 0)))
                decision_indices.append(int(decision["decision_index"]))
                log_probs.append(float(decision["behavior_log_prob"]))
                entropies.append(float(decision["behavior_entropy"]))
            if not state_rows:
                continue
            games.append(Phase2GameSequence(
                game_id=int(game["game_id"]),
                opponent=opponent,
                opponent_id=opponent_to_id[opponent],
                behavior=behavior,
                behavior_id=behavior_to_id[behavior],
                side=int(game["learner_side"]),
                target=1.0 if reward > 0 else 0.0,
                terminal_reward=reward,
                state=np.stack(state_rows).astype(np.float16),
                action=np.stack(action_rows).astype(np.float16),
                turns=np.asarray(turns, dtype=np.int16),
                decision_indices=np.asarray(decision_indices, dtype=np.int16),
                primary_action_types=np.asarray(action_types, dtype=np.int16),
                selected_counts=np.asarray(selected_counts, dtype=np.int16),
                selected_source_ids=np.asarray(source_ids, dtype=np.int32),
                behavior_log_probs=np.asarray(log_probs, dtype=np.float32),
                behavior_entropies=np.asarray(entropies, dtype=np.float32),
            ))
        del payload
    games.sort(key=lambda item: item.game_id)
    if not games:
        raise ValueError("Phase 2 compact化後のゲームが0件です")
    metadata = {
        **expected,
        "phase1_status_at_build": manifest.get("status"),
        "phase1_completed_games_at_build": manifest.get("completed_games"),
        "games": len(games),
        "decisions": sum(game.length for game in games),
        "state_dim": int(games[0].state.shape[1]),
        "action_dim": int(games[0].action.shape[1]),
        "excluded_draws": excluded_draws,
        "excluded_timeouts": excluded_timeouts,
        "exact_executed_action": True,
        "predictor_excludes_behavior_and_propensity": True,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(cache.suffix + ".tmp")
    torch.save({
        **expected,
        "games": games,
        "opponents": opponents,
        "behaviors": behaviors,
        "metadata": metadata,
    }, temp)
    temp.replace(cache)
    print(
        f"[RUDDER Phase2] compact cache保存: {cache} "
        f"games={metadata['games']} decisions={metadata['decisions']}",
        flush=True,
    )
    return games, opponents, behaviors, metadata


def stratified_phase2_split(
    games: Sequence[Phase2GameSequence],
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> Split:
    """behavior×opponent×side×outcomeをゲーム単位で層別分割する。"""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be in (0,1)")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0,1)")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train_fraction + val_fraction must be < 1")
    rng = random.Random(seed)
    strata: dict[tuple[int, int, int, int], list[int]] = defaultdict(list)
    for index, game in enumerate(games):
        key = (
            game.behavior_id,
            game.opponent_id,
            game.side,
            int(game.target),
        )
        strata[key].append(index)
    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for indices in strata.values():
        rng.shuffle(indices)
        n = len(indices)
        if n < 3:
            train.extend(indices)
            continue
        n_train = max(1, int(n * train_fraction))
        n_val = max(1, int(n * val_fraction))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        train.extend(indices[:n_train])
        val.extend(indices[n_train:n_train + n_val])
        test.extend(indices[n_train + n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return Split(tuple(train), tuple(val), tuple(test))


def balance_phase2_evaluation(
    games: Sequence[Phase2GameSequence],
    split: Split,
    seed: int,
) -> tuple[Split, dict]:
    """val/testをbehavior×opponent×side内で勝敗1:1へ揃える。

    behavior自体はモデルへ入力しないが、行動分布から収集方策を識別して
    matchup固有勝率を当てる交絡が残り得る。評価集合だけをcontext内で
    outcome-balancedにし、action増分をこの近道から分離する。
    """
    rng = random.Random(seed)

    def balanced(indices: Sequence[int]) -> tuple[int, ...]:
        groups: dict[tuple[int, int, int], dict[int, list[int]]] = defaultdict(
            lambda: {0: [], 1: []}
        )
        for index in indices:
            game = games[index]
            context = (game.behavior_id, game.opponent_id, game.side)
            groups[context][int(game.target)].append(index)
        selected: list[int] = []
        for outcomes in groups.values():
            zeros = outcomes[0]
            ones = outcomes[1]
            rng.shuffle(zeros)
            rng.shuffle(ones)
            count = min(len(zeros), len(ones))
            if count:
                selected.extend(zeros[:count])
                selected.extend(ones[:count])
        rng.shuffle(selected)
        return tuple(selected)

    val = balanced(split.val)
    test = balanced(split.test)
    return (
        Split(train=split.train, val=val, test=test),
        {
            "raw_val_games": len(split.val),
            "raw_test_games": len(split.test),
            "balanced_val_games": len(val),
            "balanced_test_games": len(test),
            "context": "behavior×opponent×side",
            "outcome_ratio": "1:1",
        },
    )


def evaluate_phase2_predictions(
    games: Sequence[Phase2GameSequence],
    indices: Sequence[int],
    predictions: dict[int, np.ndarray],
    opponents: Sequence[str],
    behaviors: Sequence[str],
) -> dict:
    result = evaluate_predictions(games, indices, predictions, opponents)
    result["by_behavior"] = {}
    for behavior_id, name in enumerate(behaviors):
        subset = [i for i in indices if games[i].behavior_id == behavior_id]
        if subset:
            progress = _progress_predictions(games, subset, predictions)
            result["by_behavior"][name] = {
                "mid_060": progress["060%"],
                "final_100": progress["100%"],
            }
    result["by_side"] = {}
    for side in (0, 1):
        subset = [i for i in indices if games[i].side == side]
        if subset:
            progress = _progress_predictions(games, subset, predictions)
            result["by_side"][str(side)] = {
                "mid_060": progress["060%"],
                "final_100": progress["100%"],
            }
    return result


def propensity_diagnostics(
    games: Sequence[Phase2GameSequence],
    indices: Sequence[int],
    *,
    inverse_clip: float,
) -> dict:
    def summarize(subset: Sequence[int]) -> dict:
        logp = np.concatenate([games[i].behavior_log_probs for i in subset])
        entropy = np.concatenate([
            games[i].behavior_entropies for i in subset
        ])
        counts = np.concatenate([games[i].selected_counts for i in subset])
        max_log_weight = math.log(max(inverse_clip, 1.0))
        weights = np.exp(np.minimum(-logp.astype(np.float64), max_log_weight))
        ess = float(np.square(weights.sum()) / np.square(weights).sum())
        return {
            "decisions": int(len(logp)),
            "log_prob": {
                "min": float(logp.min()),
                "p01": float(np.quantile(logp, 0.01)),
                "p10": float(np.quantile(logp, 0.10)),
                "median": float(np.median(logp)),
                "p90": float(np.quantile(logp, 0.90)),
                "max": float(logp.max()),
            },
            "entropy": {
                "mean": float(entropy.mean()),
                "p10": float(np.quantile(entropy, 0.10)),
                "median": float(np.median(entropy)),
                "p90": float(np.quantile(entropy, 0.90)),
            },
            "low_support_rate_p_lt_1e-4": float(
                np.mean(logp < math.log(1e-4))
            ),
            "inverse_propensity_clip": float(inverse_clip),
            "inverse_propensity_ess": ess,
            "inverse_propensity_ess_ratio": ess / max(len(logp), 1),
            "selected_count": {
                str(int(value)): int(count)
                for value, count in zip(*np.unique(counts, return_counts=True))
            },
        }

    result = {"overall": summarize(indices), "by_behavior": {}}
    behavior_ids = sorted({games[i].behavior_id for i in indices})
    for behavior_id in behavior_ids:
        subset = [i for i in indices if games[i].behavior_id == behavior_id]
        result["by_behavior"][games[subset[0]].behavior] = summarize(subset)
    return result


def _save_checkpoint(
    model: ReturnPredictor,
    normalizer: Normalizer,
    path: Path,
    *,
    cfg: Phase2Config,
    opponents: Sequence[str],
    behaviors: Sequence[str],
    variant: str,
    seed: int,
    train_info: dict,
) -> None:
    payload = model.checkpoint(normalizer)
    payload.update({
        "schema": PHASE2_SCHEMA,
        "phase2_config": asdict(cfg),
        "opponents": list(opponents),
        "behaviors": list(behaviors),
        "variant": variant,
        "seed": seed,
        "train_info": train_info,
        "predictor_inputs": {
            "public_state": True,
            "executed_action": bool(model.use_action),
            "behavior_id": False,
            "behavior_log_prob": False,
        },
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def _save_attributions(
    games: Sequence[Phase2GameSequence],
    indices: Sequence[int],
    predictions: dict[int, np.ndarray],
    prior: dict[int, float],
    path: str,
    *,
    subset: str = "heldout_test",
) -> dict:
    rows: list[dict] = []
    max_conservation_error = 0.0
    for index in indices:
        game = games[index]
        probs = predictions[game.game_id].astype(np.float64)
        predicted_returns = 2.0 * probs - 1.0
        prior_return = 2.0 * float(prior[game.opponent_id]) - 1.0
        contributions = np.diff(np.concatenate([
            np.asarray([prior_return]), predicted_returns
        ]))
        residual = float(game.terminal_reward - predicted_returns[-1])
        redistributed = contributions.copy()
        redistributed[-1] += residual
        conservation = float(
            redistributed.sum() + prior_return - game.terminal_reward
        )
        max_conservation_error = max(
            max_conservation_error, abs(conservation)
        )
        rows.append({
            "game_id": game.game_id,
            "behavior": game.behavior,
            "opponent": game.opponent,
            "side": game.side,
            "terminal_reward": game.terminal_reward,
            "baseline_return": prior_return,
            "decision_indices": game.decision_indices,
            "turns": game.turns,
            "primary_action_types": game.primary_action_types,
            "selected_counts": game.selected_counts,
            "behavior_log_probs": game.behavior_log_probs,
            "predicted_win_probabilities": probs.astype(np.float32),
            "contributions": contributions.astype(np.float32),
            "terminal_residual": residual,
            "redistributed_advantage": redistributed.astype(np.float32),
        })
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".tmp")
    torch.save({
        "schema": PHASE2_SCHEMA,
        "meaning": (
            "redistributed_advantage + baseline_return conserves "
            "terminal_reward; PPO接続前の分析用"
        ),
        "subset": subset,
        "games": rows,
    }, temp)
    temp.replace(output)
    return {
        "path": str(output),
        "games": len(rows),
        "decisions": sum(len(row["decision_indices"]) for row in rows),
        "max_conservation_error": max_conservation_error,
    }


def _markdown_report(metrics: dict) -> str:
    state = metrics["state_summary"]
    action = metrics["action_summary"]
    propensity = metrics["propensity"]["overall"]
    lines = [
        "# RUDDER Phase 2 exact-action オフライン検証",
        "",
        "> Phase 1で保存した実行行動だけを使用。behavior/log-probは",
        "> Return Predictorへ入力せず、層別splitとsupport診断にのみ使用する。",
        "",
        "## データ",
        "",
        f"- Phase 1 status: {metrics['data']['phase1_status_at_build']}",
        f"- ゲーム数: {metrics['data']['games']}",
        f"- 意思決定数: {metrics['data']['decisions']}",
        f"- behavior: {', '.join(metrics['behaviors'])}",
        f"- 相手: {', '.join(metrics['opponents'])}",
        "",
        "## 主要結果（test）",
        "",
        "| モデル | 60% AUC | 60% Brier | 最終AUC | 最終Brier |",
        "|---|---:|---:|---:|---:|",
        (
            f"| State-only | {state['progress']['060%']['auc']:.3f} "
            f"| {state['progress']['060%']['brier']:.4f} "
            f"| {state['progress']['100%']['auc']:.3f} "
            f"| {state['progress']['100%']['brier']:.4f} |"
        ),
        (
            f"| State+Action | {action['progress']['060%']['auc']:.3f} "
            f"| {action['progress']['060%']['brier']:.4f} "
            f"| {action['progress']['100%']['auc']:.3f} "
            f"| {action['progress']['100%']['brier']:.4f} |"
        ),
        "",
        "## Gate判定",
        "",
    ]
    for name, result in metrics["gates"].items():
        lines.append(
            f"- {'PASS' if result['passed'] else 'FAIL'} `{name}`: "
            f"{result['value']:.4f}（基準 {result['criterion']}）"
        )
    lines.extend([
        "",
        "## Propensity support（診断専用）",
        "",
        (
            f"- log-prob中央値: {propensity['log_prob']['median']:.3f}"
        ),
        (
            f"- P(a|s)<1e-4率: "
            f"{propensity['low_support_rate_p_lt_1e-4']:.3f}"
        ),
        (
            f"- clipped inverse-propensity ESS比: "
            f"{propensity['inverse_propensity_ess_ratio']:.3f}"
        ),
        "",
        "## 寄与安定性",
        "",
        (
            f"- seed間Spearman: "
            f"{metrics['attribution_stability']['mean_spearman']:.3f}"
        ),
        (
            f"- 上位10%寄与の重複率: "
            f"{metrics['attribution_stability']['mean_top10_overlap']:.3f}"
        ),
        (
            f"- 最後10%への絶対寄与集中率: "
            f"{metrics['attribution']['last10_abs_mass_ratio']:.3f}"
        ),
        "",
        "## 判定",
        "",
        (
            (
                "**Phase 2 gate通過。次は寄与を固定して"
                "オフライン方策評価へ進む。**"
            )
            if metrics["phase2_passed"]
            else (
                "**Phase 2 gate未通過。寄与をPPO報酬へ接続しない。**"
            )
        ),
        "",
    ])
    return "\n".join(lines)


def run_phase2(cfg: Phase2Config, *, rebuild_cache: bool = False) -> dict:
    games, opponents, behaviors, data_meta = build_phase2_cache(
        cfg, rebuild=rebuild_cache
    )
    raw_split = stratified_phase2_split(
        games, cfg.train_fraction, cfg.val_fraction, cfg.seeds[0]
    )
    split, evaluation_balance = balance_phase2_evaluation(
        games, raw_split, cfg.seeds[0] + 1
    )
    if not split.val or not split.test:
        raise ValueError(
            "validation/testゲームが不足しています。"
            "MAX_GAMESを増やしてください"
        )
    normalizer = fit_normalizer(games, split.train)
    prior = _opponent_prior(games, split.train)
    baseline_predictions = _prior_predictions(games, split.test, prior)
    baseline_metrics = evaluate_phase2_predictions(
        games, split.test, baseline_predictions, opponents, behaviors
    )

    state_runs: list[Phase2Run] = []
    action_runs: list[Phase2Run] = []
    checkpoint_dir = Path(cfg.checkpoint_dir)
    for use_action, variant, target in (
        (False, "state", state_runs),
        (True, "action", action_runs),
    ):
        for seed in cfg.seeds:
            print(
                f"[RUDDER Phase2] train variant={variant} seed={seed}",
                flush=True,
            )
            model, train_info = train_predictor(
                games,
                split,
                normalizer,
                opponents,
                cfg,
                use_action=use_action,
                seed=seed,
                phase_label="Phase2",
            )
            predictions = predict_games(
                model,
                games,
                split.test,
                normalizer,
                batch_size=cfg.batch_size,
                device=_device(cfg.device),
            )
            run_metrics = evaluate_phase2_predictions(
                games, split.test, predictions, opponents, behaviors
            )
            checkpoint = checkpoint_dir / f"{variant}_seed{seed}.pt"
            _save_checkpoint(
                model,
                normalizer,
                checkpoint,
                cfg=cfg,
                opponents=opponents,
                behaviors=behaviors,
                variant=variant,
                seed=seed,
                train_info=train_info,
            )
            target.append(Phase2Run(
                variant=variant,
                seed=seed,
                checkpoint=str(checkpoint),
                metrics=run_metrics,
                predictions=predictions,
            ))

    state_rep = state_runs[0]
    action_rep = action_runs[0]
    payload = torch.load(
        action_rep.checkpoint, map_location="cpu", weights_only=False
    )
    action_model = ReturnPredictor(**payload["model_config"])
    action_model.load_state_dict(payload["model"])
    action_model.to(_device(cfg.device))
    zero_predictions = predict_games(
        action_model,
        games,
        split.test,
        normalizer,
        batch_size=cfg.batch_size,
        device=_device(cfg.device),
        action_mode="zero",
    )
    shuffled_predictions = predict_games(
        action_model,
        games,
        split.test,
        normalizer,
        batch_size=cfg.batch_size,
        device=_device(cfg.device),
        action_mode="shuffle",
        seed=cfg.seeds[0],
    )
    zero_metrics = evaluate_phase2_predictions(
        games, split.test, zero_predictions, opponents, behaviors
    )
    shuffled_metrics = evaluate_phase2_predictions(
        games, split.test, shuffled_predictions, opponents, behaviors
    )

    label_shuffle_metrics = None
    if cfg.label_shuffle_control:
        rng = random.Random(cfg.seeds[0] + 10000)
        override: dict[int, float] = {}

        def shuffle_labels(indices: Sequence[int]) -> None:
            strata: dict[tuple[int, int, int], list[int]] = defaultdict(list)
            for index in indices:
                game = games[index]
                strata[
                    (game.behavior_id, game.opponent_id, game.side)
                ].append(index)
            for stratum_indices in strata.values():
                labels = [games[index].target for index in stratum_indices]
                rng.shuffle(labels)
                for index, label in zip(stratum_indices, labels):
                    override[games[index].game_id] = float(label)

        # controlのearly stoppingが正解validation labelを見ないよう、
        # trainとvalidationを独立にshuffleする。
        shuffle_labels(split.train)
        shuffle_labels(split.val)
        print("[RUDDER Phase2] train label-shuffle control", flush=True)
        shuffled_model, _ = train_predictor(
            games,
            split,
            normalizer,
            opponents,
            cfg,
            use_action=True,
            seed=cfg.seeds[0] + 10000,
            labels_override=override,
            phase_label="Phase2-control",
        )
        predictions = predict_games(
            shuffled_model,
            games,
            split.test,
            normalizer,
            batch_size=cfg.batch_size,
            device=_device(cfg.device),
        )
        label_shuffle_metrics = evaluate_phase2_predictions(
            games, split.test, predictions, opponents, behaviors
        )

    test_game_ids = [games[index].game_id for index in split.test]
    stability = attribution_stability(
        [run.predictions for run in action_runs], test_game_ids
    )
    attribution = attribution_report(
        games, split.test, action_rep.predictions, prior
    )
    # Gateは交絡を除いたbalanced testで判定する。一方、Phase 3 OPEは
    # 方策価値の自然な差を必要とするため、学習から独立なraw test全体へ
    # 同じ固定モデルを適用してartifact化する。
    raw_test_predictions = predict_games(
        action_model,
        games,
        raw_split.test,
        normalizer,
        batch_size=cfg.batch_size,
        device=_device(cfg.device),
    )
    attribution_artifact = _save_attributions(
        games,
        raw_split.test,
        raw_test_predictions,
        prior,
        cfg.attributions_path,
        subset="raw_heldout_test_natural_outcomes",
    )
    propensity = propensity_diagnostics(
        games,
        split.test,
        inverse_clip=cfg.inverse_propensity_clip,
    )

    state_mid = state_rep.metrics["mid_brier"]
    action_mid = action_rep.metrics["mid_brier"]
    action_gain = (state_mid - action_mid) / max(state_mid, 1e-12)
    shuffle_degradation = (
        shuffled_metrics["mid_brier"] - action_mid
    ) / max(action_mid, 1e-12)
    action_final = action_rep.metrics["progress"]["100%"]
    behavior_aucs = [
        item["final_100"]["auc"]
        for item in action_rep.metrics["by_behavior"].values()
        if math.isfinite(item["final_100"]["auc"])
    ]
    label_shuffle_auc = (
        label_shuffle_metrics["progress"]["100%"]["auc"]
        if label_shuffle_metrics is not None
        else float("nan")
    )
    gates = {
        "final_auc": {
            "value": action_final["auc"],
            "criterion": ">= 0.70",
            "passed": action_final["auc"] >= 0.70,
        },
        "final_ece": {
            "value": action_final["ece"],
            "criterion": "<= 0.05",
            "passed": action_final["ece"] <= 0.05,
        },
        "action_mid_brier_relative_gain": {
            "value": action_gain,
            "criterion": ">= 0.05",
            "passed": action_gain >= 0.05,
        },
        "action_shuffle_degradation": {
            "value": shuffle_degradation,
            "criterion": ">= 0.02",
            "passed": shuffle_degradation >= 0.02,
        },
        "min_behavior_final_auc": {
            "value": min(behavior_aucs) if behavior_aucs else float("nan"),
            "criterion": ">= 0.65",
            "passed": bool(behavior_aucs) and min(behavior_aucs) >= 0.65,
        },
        "label_shuffle_final_auc": {
            "value": label_shuffle_auc,
            "criterion": (
                "<= 0.60"
                if cfg.label_shuffle_control
                else "not run (disabled)"
            ),
            "passed": (
                not cfg.label_shuffle_control
                or label_shuffle_auc <= 0.60
            ),
        },
        "seed_spearman": {
            "value": stability["mean_spearman"],
            "criterion": ">= 0.50",
            "passed": stability["mean_spearman"] >= 0.50,
        },
        "top10_overlap": {
            "value": stability["mean_top10_overlap"],
            "criterion": ">= 0.60",
            "passed": stability["mean_top10_overlap"] >= 0.60,
        },
        "late_contribution_mass": {
            "value": attribution["last10_abs_mass_ratio"],
            "criterion": "<= 0.70",
            "passed": attribution["last10_abs_mass_ratio"] <= 0.70,
        },
        "inverse_propensity_ess_ratio": {
            "value": propensity["overall"]["inverse_propensity_ess_ratio"],
            "criterion": "diagnostic only",
            "passed": True,
        },
    }
    required = (
        "final_auc",
        "action_mid_brier_relative_gain",
        "action_shuffle_degradation",
        "min_behavior_final_auc",
        "label_shuffle_final_auc",
        "seed_spearman",
        "late_contribution_mass",
    )
    metrics = {
        "schema": PHASE2_SCHEMA,
        "phase2_config": asdict(cfg),
        "data": data_meta,
        "opponents": opponents,
        "behaviors": behaviors,
        "split": {
            "train_games": len(split.train),
            "val_games": len(split.val),
            "test_games": len(split.test),
            "stratification": "behavior×opponent×side×outcome",
            "evaluation_balance": evaluation_balance,
            "split_hash": hashlib.sha256(
                json.dumps(asdict(split), sort_keys=True).encode()
            ).hexdigest(),
        },
        "baseline": baseline_metrics,
        "state_summary": state_rep.metrics,
        "action_summary": action_rep.metrics,
        "state_runs": [
            {
                "seed": run.seed,
                "checkpoint": run.checkpoint,
                "metrics": run.metrics,
            }
            for run in state_runs
        ],
        "action_runs": [
            {
                "seed": run.seed,
                "checkpoint": run.checkpoint,
                "metrics": run.metrics,
            }
            for run in action_runs
        ],
        "controls": {
            "action_zero": zero_metrics,
            "action_shuffle": shuffled_metrics,
            "label_shuffle": label_shuffle_metrics,
        },
        "propensity": propensity,
        "attribution_stability": stability,
        "attribution": attribution,
        "attribution_artifact": attribution_artifact,
        "gates": gates,
        "phase2_passed": all(gates[name]["passed"] for name in required),
        "limitations": [
            (
                "寄与は観測系列上の予測差分であり"
                "反実仮想的因果効果ではない"
            ),
            "behavior propensityはsupport診断専用でReturn Predictorへ入力しない",
            (
                "Phase 2通過後もPPO接続前に"
                "固定データでオフライン方策評価が必要"
            ),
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
