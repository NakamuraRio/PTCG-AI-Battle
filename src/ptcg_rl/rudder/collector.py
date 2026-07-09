"""RUDDER Phase 1: 実行行動とpropensityを保存する専用trajectory collector。

設計原則:

- learnerが実際に実行した行動だけを ``executed_action`` として保存する。
- temperature付き方策からのlog-probと候補/count logitsを保存する。
- opponentの私有観測は保存しない。learner自身の観測に含まれるログだけを
  SELF/OPP/CHANCEへ符号化する。
- ゲームを跨いだ混在や中断時の破損を避けるため、ゲーム単位shardをatomic保存する。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from ..envs.ptcg_env import PTCGGame, load_deck
from ..eval.rule_based_opponents import OPPONENT_NAMES, load_all_opponents
from ..soft_distill_v3 import features as v3
from ..soft_distill_v3.model import (
    collate_v3,
    load_checkpoint,
)
from ..soft_distill_v3.ppo import (
    _bounds,
    action_logprob_entropy,
    sample_action,
)

PHASE1_SCHEMA = "rudder-trajectory-v1"
Policy = Callable[[dict], list[int]]


@dataclass(frozen=True)
class BehaviorSpec:
    name: str
    checkpoint: str
    temperature: float = 1.0


@dataclass(frozen=True)
class CollectorConfig:
    deck: str = "Alakazam"
    games: int = 8000
    shard_games: int = 100
    seed: int = 42
    history_events: int = 96
    max_steps: int = 20000
    device: str = "auto"
    out_dir: str = "data/rudder/Alakazam/phase1_v1"
    opponents: tuple[str, ...] = tuple(OPPONENT_NAMES)
    behaviors: tuple[BehaviorSpec, ...] = ()


def _device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temp.replace(path)


def _event_features(obs: dict, learner_side: int) -> dict[str, np.ndarray]:
    """learnerの現在観測に含まれる新規イベントだけを符号化する。"""
    return v3.encode_history(list(obs.get("logs") or []), learner_side)


def _action_semantics(sample: dict, chosen: Sequence[int]) -> list[dict]:
    fields = {
        "type": "candidate_type_ids",
        "source_card_id": "candidate_source_card_ids",
        "target_card_id": "candidate_target_card_ids",
        "context": "candidate_context_ids",
        "select_type": "candidate_select_type_ids",
        "context_card_id": "candidate_context_card_ids",
        "effect_card_id": "candidate_effect_card_ids",
        "attack_id": "candidate_attack_ids",
        "equiv_id": "equiv_ids",
    }
    out: list[dict] = []
    for index in chosen:
        row = {"index": int(index)}
        for name, key in fields.items():
            values = np.asarray(sample[key])
            row[name] = int(values[index])
        out.append(row)
    return out


class BehaviorActor:
    """固定checkpointをtemperature付きでサンプルする収集専用Actor。"""

    def __init__(
        self,
        spec: BehaviorSpec,
        *,
        device: str,
        history_events: int,
    ) -> None:
        if spec.temperature <= 0:
            raise ValueError(f"temperature must be > 0: {spec}")
        checkpoint = Path(spec.checkpoint)
        if not checkpoint.exists():
            raise FileNotFoundError(f"behavior checkpointがありません: {checkpoint}")
        self.spec = spec
        self.device = device
        self.net, _ = load_checkpoint(str(checkpoint), device)
        self.net.eval()
        self.checkpoint_sha256 = sha256_file(checkpoint)
        self.history = v3.HistoryTracker(max_events=history_events)

    def reset(self) -> None:
        self.history.reset()

    @torch.no_grad()
    def act(
        self,
        obs: dict,
        *,
        learner_side: int,
        decision_index: int,
    ) -> tuple[dict, list[int]]:
        sel = obs["select"]
        public_events = _event_features(obs, learner_side)
        cumulative_history = self.history.observe(obs)
        sample = v3.encode_observation_v3(obs, cumulative_history)
        # Phase 1には教師ラベル・最終勝敗・特権情報を混ぜない。
        forbidden = {"teacher_scores", "value", "opp_hand_ids"}
        if forbidden & sample.keys():
            raise ValueError(
                f"public sampleに禁止キーがあります: {forbidden & sample.keys()}"
            )
        batch = collate_v3([sample], self.device)
        candidate_logits, count_logits, _ = self.net(batch)
        temperature = float(self.spec.temperature)
        scaled_candidates = candidate_logits[0] / temperature
        scaled_counts = count_logits[0] / temperature
        n = int(batch.candidate_mask[0].sum().item())
        lo, hi = _bounds(sel, n)
        k, chosen, logp = sample_action(
            scaled_candidates,
            scaled_counts,
            batch.candidate_mask[0],
            lo,
            hi,
        )
        recomputed_logp, entropy = action_logprob_entropy(
            scaled_candidates,
            scaled_counts,
            batch.candidate_mask[0],
            lo,
            hi,
            k,
            chosen,
        )
        if not torch.allclose(logp, recomputed_logp, atol=1e-5):
            raise RuntimeError(
                f"behavior log-prob mismatch: {float(logp)} != "
                f"{float(recomputed_logp)}"
            )
        decision = {
            "decision_index": int(decision_index),
            "turn": int(obs["current"].get("turn", 0)),
            "sample": sample,
            "events_before_action": public_events,
            "executed_action": list(chosen),
            "executed_count": int(k),
            "min_count": int(lo),
            "max_count": int(hi),
            "behavior_log_prob": float(logp),
            "behavior_entropy": float(entropy),
            "behavior_temperature": temperature,
            "candidate_logits": (
                scaled_candidates[:n].detach().cpu().numpy().astype(np.float16)
            ),
            "count_logits": (
                scaled_counts.detach().cpu().numpy().astype(np.float16)
            ),
            "action_semantics": _action_semantics(sample, chosen),
        }
        return decision, chosen


def _reset_opponent(policy: Policy) -> None:
    """ルールベースのモジュール状態をゲーム間で初期化する。"""
    try:
        policy({"select": None})
    except Exception:
        # 一部の外部方策が初期化用obsを受け付けない場合でも、
        # ゲーム本体の収集は継続する。
        pass


def collect_game(
    *,
    game_id: int,
    game_seed: int,
    learner_deck: list[int],
    actor: BehaviorActor,
    opponent_name: str,
    opponent_deck: list[int],
    opponent_policy: Policy,
    learner_side: int,
    max_steps: int,
) -> dict:
    """1ゲームを完走し、learner意思決定だけを合法観測から保存する。"""
    random.seed(game_seed)
    np.random.seed(game_seed % (2**32 - 1))
    torch.manual_seed(game_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(game_seed)
    actor.reset()
    _reset_opponent(opponent_policy)

    deck0 = learner_deck if learner_side == 0 else opponent_deck
    deck1 = opponent_deck if learner_side == 0 else learner_deck
    game = PTCGGame(deck0, deck1)
    obs = game.reset()
    decisions: list[dict] = []
    steps = 0
    while not game.is_terminal() and steps < max_steps:
        sel = obs.get("select")
        if sel is None:
            obs = game.step([])
            steps += 1
            continue
        acting_player = game.acting_player
        if acting_player == learner_side:
            decision, chosen = actor.act(
                obs,
                learner_side=learner_side,
                decision_index=len(decisions),
            )
            decisions.append(decision)
            obs = game.step(chosen)
        else:
            obs = game.step(opponent_policy(obs))
        steps += 1

    winner = game.winner()
    if winner not in (-1, 0, 1):
        winner = -1
    turns = int(game.current["turn"]) if game.current else 0
    terminal_reward = (
        0.0 if winner < 0
        else (1.0 if winner == learner_side else -1.0)
    )
    timed_out = not game.is_terminal()
    game.finish()
    return {
        "game_id": int(game_id),
        "game_seed": int(game_seed),
        "behavior_name": actor.spec.name,
        "behavior_checkpoint": actor.spec.checkpoint,
        "behavior_checkpoint_sha256": actor.checkpoint_sha256,
        "behavior_temperature": float(actor.spec.temperature),
        "opponent": opponent_name,
        "learner_side": int(learner_side),
        "winner": int(winner),
        "terminal_reward": float(terminal_reward),
        "turns": int(turns),
        "environment_steps": int(steps),
        "timed_out": bool(timed_out),
        "decisions": decisions,
    }


def _expected_reward(game: dict) -> float:
    winner = int(game["winner"])
    if winner < 0:
        return 0.0
    return 1.0 if winner == int(game["learner_side"]) else -1.0


def _stored_action_statistics(decision: dict) -> tuple[float, float]:
    """保存logitsだけから実行行動のlog-prob/entropyを再計算する。"""
    candidate_logits = torch.as_tensor(
        np.asarray(decision["candidate_logits"], dtype=np.float32)
    )
    count_logits = torch.as_tensor(
        np.asarray(decision["count_logits"], dtype=np.float32)
    )
    valid = torch.ones(candidate_logits.shape[0], dtype=torch.bool)
    logp, entropy = action_logprob_entropy(
        candidate_logits,
        count_logits,
        valid,
        int(decision["min_count"]),
        int(decision["max_count"]),
        int(decision["executed_count"]),
        [int(index) for index in decision["executed_action"]],
    )
    return float(logp), float(entropy)


def validate_game(game: dict, behavior_hashes: dict[str, str]) -> list[str]:
    errors: list[str] = []
    if float(game.get("terminal_reward", math.nan)) != _expected_reward(game):
        errors.append("terminal_reward mismatch")
    behavior = str(game.get("behavior_name"))
    if behavior not in behavior_hashes:
        errors.append(f"unknown behavior: {behavior}")
    elif game.get("behavior_checkpoint_sha256") != behavior_hashes[behavior]:
        errors.append("checkpoint hash mismatch")
    decisions = game.get("decisions") or []
    for expected_index, decision in enumerate(decisions):
        prefix = f"decision[{expected_index}]"
        if int(decision.get("decision_index", -1)) != expected_index:
            errors.append(f"{prefix}: non-contiguous decision_index")
        sample = decision.get("sample") or {}
        if {"teacher_scores", "value", "opp_hand_ids"} & sample.keys():
            errors.append(f"{prefix}: forbidden privileged/label field")
        n = len(sample.get("candidate_type_ids", []))
        action = [int(i) for i in decision.get("executed_action", [])]
        if len(action) != int(decision.get("executed_count", -1)):
            errors.append(f"{prefix}: executed_count mismatch")
        if len(set(action)) != len(action):
            errors.append(f"{prefix}: duplicate action index")
        if any(i < 0 or i >= n for i in action):
            errors.append(f"{prefix}: invalid action index")
        lo = int(decision.get("min_count", -1))
        hi = int(decision.get("max_count", -1))
        if not lo <= len(action) <= hi:
            errors.append(f"{prefix}: action count outside [{lo},{hi}]")
        logp = float(decision.get("behavior_log_prob", math.nan))
        entropy = float(decision.get("behavior_entropy", math.nan))
        if not math.isfinite(logp) or logp > 1e-5:
            errors.append(f"{prefix}: invalid behavior_log_prob")
        if not math.isfinite(entropy) or entropy < 0:
            errors.append(f"{prefix}: invalid behavior_entropy")
        if len(decision.get("candidate_logits", [])) != n:
            errors.append(f"{prefix}: candidate_logits length mismatch")
        if len(decision.get("count_logits", [])) != v3.MAX_SELECT_COUNT + 1:
            errors.append(f"{prefix}: count_logits length mismatch")
        semantics = decision.get("action_semantics") or []
        if len(semantics) != len(action):
            errors.append(f"{prefix}: action_semantics length mismatch")
        elif any(
            int(row.get("index", -1)) != index
            for row, index in zip(semantics, action)
        ):
            errors.append(f"{prefix}: action_semantics index mismatch")
        try:
            recomputed_logp, recomputed_entropy = _stored_action_statistics(
                decision
            )
            tolerance = 0.02 * (1 + len(action))
            if not math.isclose(
                logp, recomputed_logp, rel_tol=2e-3, abs_tol=tolerance
            ):
                errors.append(f"{prefix}: propensity mismatch")
            if not math.isclose(
                entropy,
                recomputed_entropy,
                rel_tol=2e-3,
                abs_tol=0.02,
            ):
                errors.append(f"{prefix}: entropy mismatch")
        except (IndexError, KeyError, RuntimeError, ValueError) as exc:
            errors.append(f"{prefix}: propensity recompute failed: {exc}")
        events = decision.get("events_before_action") or {}
        players = np.asarray(events.get("history_player_ids", []))
        if players.size and not np.isin(players, [0, 1, 2]).all():
            errors.append(f"{prefix}: invalid event actor class")
    return errors


def validate_shard_payload(payload: dict) -> dict:
    if payload.get("schema") != PHASE1_SCHEMA:
        raise ValueError(f"invalid Phase 1 schema: {payload.get('schema')!r}")
    metadata = payload.get("metadata") or {}
    behavior_hashes = dict(metadata.get("behavior_hashes") or {})
    games = payload.get("games") or []
    errors: list[str] = []
    seen: set[int] = set()
    decisions = 0
    for game in games:
        game_id = int(game.get("game_id", -1))
        if game_id in seen:
            errors.append(f"duplicate game_id: {game_id}")
        seen.add(game_id)
        errors.extend(
            f"game[{game_id}]: {error}"
            for error in validate_game(game, behavior_hashes)
        )
        decisions += len(game.get("decisions") or [])
    if errors:
        raise ValueError(
            f"Phase 1 shard validation failed ({len(errors)}):\n"
            + "\n".join(errors[:20])
        )
    return {
        "games": len(games),
        "decisions": decisions,
        "game_ids": sorted(seen),
    }


def validate_dataset(out_dir: str | Path) -> dict:
    root = Path(out_dir)
    paths = sorted(root.glob("shard_*.pt"))
    if not paths:
        raise FileNotFoundError(f"Phase 1 shardがありません: {root}")
    manifest_path = root / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else None
    )
    all_ids: set[int] = set()
    total_games = 0
    total_decisions = 0
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if (
            manifest is not None
            and payload.get("metadata", {}).get("config_fingerprint")
            != manifest.get("config_fingerprint")
        ):
            raise ValueError(f"manifestとshardのfingerprint不一致: {path.name}")
        result = validate_shard_payload(payload)
        overlap = all_ids & set(result["game_ids"])
        if overlap:
            raise ValueError(f"shard間game_id重複: {sorted(overlap)[:10]}")
        all_ids.update(result["game_ids"])
        total_games += result["games"]
        total_decisions += result["decisions"]
    expected_ids = set(range(total_games))
    if all_ids != expected_ids:
        missing = sorted(expected_ids - all_ids)
        extra = sorted(all_ids - expected_ids)
        raise ValueError(
            f"game_idが0から連続していません: "
            f"missing={missing[:10]} extra={extra[:10]}"
        )
    if manifest is not None:
        if manifest.get("schema") != PHASE1_SCHEMA:
            raise ValueError("manifest schema mismatch")
        if int(manifest.get("completed_games", -1)) != total_games:
            raise ValueError("manifest completed_games mismatch")
        if int(manifest.get("completed_decisions", -1)) != total_decisions:
            raise ValueError("manifest completed_decisions mismatch")
        if int(manifest.get("shards", -1)) != len(paths):
            raise ValueError("manifest shards mismatch")
    return {
        "schema": PHASE1_SCHEMA,
        "shards": len(paths),
        "games": total_games,
        "decisions": total_decisions,
        "min_game_id": min(all_ids),
        "max_game_id": max(all_ids),
    }


def _config_fingerprint(
    cfg: CollectorConfig,
    behavior_hashes: dict[str, str],
) -> str:
    relevant = {
        "schema": PHASE1_SCHEMA,
        "deck": cfg.deck,
        "seed": cfg.seed,
        "history_events": cfg.history_events,
        "max_steps": cfg.max_steps,
        "opponents": list(cfg.opponents),
        "behaviors": [asdict(spec) for spec in cfg.behaviors],
        "behavior_hashes": behavior_hashes,
    }
    return hashlib.sha256(
        json.dumps(relevant, sort_keys=True).encode()
    ).hexdigest()


def _manifest_stats(games: Sequence[dict]) -> dict:
    by_behavior: Counter = Counter()
    by_opponent: Counter = Counter()
    outcomes: Counter = Counter()
    for game in games:
        by_behavior[game["behavior_name"]] += 1
        by_opponent[game["opponent"]] += 1
        outcomes[str(game["terminal_reward"])] += 1
    return {
        "by_behavior": dict(by_behavior),
        "by_opponent": dict(by_opponent),
        "outcomes": dict(outcomes),
    }


def collect_dataset(
    cfg: CollectorConfig,
    *,
    overwrite: bool = False,
    resume: bool = False,
) -> dict:
    if cfg.games <= 0:
        raise ValueError("games must be positive")
    if cfg.shard_games <= 0:
        raise ValueError("shard_games must be positive")
    if not cfg.behaviors:
        raise ValueError("behaviorsが空です")
    if len({spec.name for spec in cfg.behaviors}) != len(cfg.behaviors):
        raise ValueError("behavior nameが重複しています")
    unknown = set(cfg.opponents) - set(OPPONENT_NAMES)
    if unknown:
        raise ValueError(f"未知のopponent: {sorted(unknown)}")

    device = _device(cfg.device)
    actors = {
        spec.name: BehaviorActor(
            spec, device=device, history_events=cfg.history_events
        )
        for spec in cfg.behaviors
    }
    behavior_hashes = {
        name: actor.checkpoint_sha256 for name, actor in actors.items()
    }
    fingerprint = _config_fingerprint(cfg, behavior_hashes)
    opponents = load_all_opponents()
    learner_deck = load_deck(f"decks/{cfg.deck}/deck.csv")
    root = Path(cfg.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    existing = sorted(root.glob("shard_*.pt"))

    if overwrite:
        for path in existing:
            path.unlink()
        if manifest_path.exists():
            manifest_path.unlink()
        existing = []
    elif existing and not resume:
        raise FileExistsError(
            f"{root} に既存shardがあります。--resume または --overwriteを指定"
        )

    completed_games = 0
    completed_decisions = 0
    shard_index = len(existing)
    cumulative_stats = {
        "by_behavior": Counter(),
        "by_opponent": Counter(),
        "outcomes": Counter(),
    }
    if resume:
        if not manifest_path.exists():
            raise FileNotFoundError("resume用manifest.jsonがありません")
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("config_fingerprint") != fingerprint:
            raise ValueError("resume設定またはcheckpoint hashが既存manifestと不一致")
        validated = validate_dataset(root)
        completed_games = int(validated["games"])
        completed_decisions = int(validated["decisions"])
        if completed_games != int(old.get("completed_games", -1)):
            raise ValueError("manifestとshardのcompleted_gamesが不一致")
        for key in cumulative_stats:
            cumulative_stats[key].update(old.get("stats", {}).get(key, {}))

    manifest = {
        "schema": PHASE1_SCHEMA,
        "status": "running",
        "config": {
            **asdict(cfg),
            "behaviors": [asdict(spec) for spec in cfg.behaviors],
        },
        "config_fingerprint": fingerprint,
        "behavior_hashes": behavior_hashes,
        "completed_games": completed_games,
        "completed_decisions": completed_decisions,
        "target_games": cfg.games,
        "shards": shard_index,
        "stats": {
            key: dict(counter) for key, counter in cumulative_stats.items()
        },
    }
    _atomic_json(manifest_path, manifest)

    buffer: list[dict] = []

    def flush() -> None:
        nonlocal buffer, shard_index, completed_games, completed_decisions
        if not buffer:
            return
        metadata = {
            "schema": PHASE1_SCHEMA,
            "config_fingerprint": fingerprint,
            "behavior_hashes": behavior_hashes,
            "opponents": list(cfg.opponents),
        }
        payload = {
            "schema": PHASE1_SCHEMA,
            "metadata": metadata,
            "games": buffer,
        }
        result = validate_shard_payload(payload)
        path = root / f"shard_{shard_index:05d}.pt"
        temp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temp)
        temp.replace(path)
        stats = _manifest_stats(buffer)
        for key in cumulative_stats:
            cumulative_stats[key].update(stats[key])
        completed_games += result["games"]
        completed_decisions += result["decisions"]
        shard_index += 1
        manifest.update({
            "completed_games": completed_games,
            "completed_decisions": completed_decisions,
            "shards": shard_index,
            "stats": {
                key: dict(counter)
                for key, counter in cumulative_stats.items()
            },
        })
        _atomic_json(manifest_path, manifest)
        print(
            f"[RUDDER Phase1] shard={path.name} "
            f"games={completed_games}/{cfg.games} "
            f"decisions={completed_decisions}",
            flush=True,
        )
        buffer = []

    behavior_names = [spec.name for spec in cfg.behaviors]
    combinations = [
        (behavior_name, opponent_name)
        for behavior_name in behavior_names
        for opponent_name in cfg.opponents
    ]
    for game_id in range(completed_games, cfg.games):
        combo_cycle, combo_index = divmod(game_id, len(combinations))
        behavior_name, opponent_name = combinations[combo_index]
        learner_side = combo_cycle % 2
        opponent_deck, opponent_policy = opponents[opponent_name]
        game_seed = cfg.seed + game_id * 1009
        game = collect_game(
            game_id=game_id,
            game_seed=game_seed,
            learner_deck=learner_deck,
            actor=actors[behavior_name],
            opponent_name=opponent_name,
            opponent_deck=opponent_deck,
            opponent_policy=opponent_policy,
            learner_side=learner_side,
            max_steps=cfg.max_steps,
        )
        buffer.append(game)
        if len(buffer) >= cfg.shard_games:
            flush()
    flush()
    manifest["status"] = "complete"
    _atomic_json(manifest_path, manifest)
    return manifest
