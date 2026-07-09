"""RUDDER Phase 0: 既存v3教師軌跡を使ったオフライン成立確認。

この段階ではPPO報酬を変更しない。ゲーム単位で保存済みの
公開状態・選択行動・
最終勝敗から、次を検証する。

1. prefixから最終勝敗を予測できるか。
2. State-onlyよりState+Actionが有意に予測を改善するか。
3. 予測差分による寄与がseed間で再現するか。

既存soft-v3データはepsilon roll-in時の実行行動ではなく
教師行動を保存している。したがって本モジュールの寄与値は
「本採用」せず、
Phase 1 collectorへ進むための
feasibility判定にだけ使う。
"""
from __future__ import annotations

import copy
import glob
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .. import features as base
from ..soft_distill_v3 import features as v3

PHASE0_SCHEMA = "rudder-phase0-v1"
PROGRESS_POINTS = (0.2, 0.4, 0.6, 0.8, 1.0)
HISTORY_EVENT_SCALE = 96.0


@dataclass(frozen=True)
class Phase0Config:
    expert_glob: str = "data/expert_soft_v3/Alakazam/shard_*.pt"
    cache_path: str = "data/rudder/Alakazam/phase0_compact.pt"
    checkpoint_dir: str = "decks/Alakazam/models/rudder_phase0"
    metrics_path: str = "results/rudder_phase0_metrics.json"
    report_path: str = "results/rudder_phase0_report.md"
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


@dataclass
class GameSequence:
    game_id: int
    opponent: str
    opponent_id: int
    side: int
    target: float
    state: np.ndarray
    action: np.ndarray
    turns: np.ndarray
    decision_indices: np.ndarray
    primary_action_types: np.ndarray
    selected_counts: np.ndarray
    selected_source_ids: np.ndarray

    @property
    def length(self) -> int:
        return int(self.state.shape[0])


@dataclass(frozen=True)
class Normalizer:
    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray


@dataclass(frozen=True)
class Split:
    train: tuple[int, ...]
    val: tuple[int, ...]
    test: tuple[int, ...]


@dataclass
class ModelRun:
    variant: str
    seed: int
    checkpoint: str
    metrics: dict
    predictions: dict[int, np.ndarray] = field(repr=False)


def _device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _source_signature(paths: Sequence[Path]) -> list[dict]:
    return [
        {
            "path": str(path),
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in paths
    ]


def _hist(ids: np.ndarray, bins: int, *, normalize: bool = True) -> np.ndarray:
    out = np.zeros(bins, dtype=np.float32)
    if ids.size == 0:
        return out
    valid = ids[ids >= 0]
    if valid.size == 0:
        return out
    np.add.at(out, np.mod(valid, bins), 1.0)
    if normalize:
        out /= max(float(valid.size), 1.0)
    return out


def _safe_mean(arr: np.ndarray, width: int) -> np.ndarray:
    if arr.size == 0:
        return np.zeros(width, dtype=np.float32)
    return np.asarray(arr, dtype=np.float32).reshape(-1, width).mean(axis=0)


def _safe_max(arr: np.ndarray, width: int) -> np.ndarray:
    if arr.size == 0:
        return np.zeros(width, dtype=np.float32)
    return np.asarray(arr, dtype=np.float32).reshape(-1, width).max(axis=0)


def vectorize_sample(
    sample: dict,
    card_hash_bins: int = 32,
    attack_hash_bins: int = 32,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """1意思決定を固定長の公開状態・選択行動ベクトルへ変換する。"""
    entity_cont = np.asarray(sample["entity_cont"], dtype=np.float32)
    entity_pos = np.asarray(sample["entity_pos"], dtype=np.float32)
    candidate_types = np.asarray(sample["candidate_type_ids"], dtype=np.int64)
    history_types = np.asarray(sample["history_type_ids"], dtype=np.int64)
    history_cont = np.asarray(sample["history_cont"], dtype=np.float32)
    entity_ids = np.asarray(sample["entity_card_ids"], dtype=np.int64)

    state = np.concatenate([
        np.asarray(sample["global_feats"], dtype=np.float32),
        _safe_mean(entity_cont, base.ENTITY_CONT_DIM),
        _safe_max(entity_cont, base.ENTITY_CONT_DIM),
        _safe_mean(entity_pos, v3.ENTITY_POS_DIM),
        _hist(entity_ids, card_hash_bins),
        _hist(candidate_types, base.NUM_OPTION_TYPES),
        _hist(history_types, v3.NUM_LOG_TYPES),
        _safe_mean(history_cont, v3.HISTORY_CONT_DIM),
        (
            history_cont[-1].astype(np.float32)
            if history_cont.size
            else np.zeros(v3.HISTORY_CONT_DIM, dtype=np.float32)
        ),
        np.asarray([
            math.log1p(len(entity_ids)) / 5.0,
            math.log1p(len(candidate_types)) / 5.0,
            len(history_types) / HISTORY_EVENT_SCALE,
            float(sample.get("turn", 0)) / 60.0,
            float(sample.get("side", 0)),
            float(sample.get("min_count", 0)) / 60.0,
            float(sample.get("max_count", 0)) / 60.0,
        ], dtype=np.float32),
    ]).astype(np.float32)

    selected = [
        int(i) for i in sample.get("selected", [])
        if 0 <= int(i) < len(candidate_types)
    ]
    chosen_cont = (
        np.asarray(sample["candidate_cont"], dtype=np.float32)[selected]
        if selected
        else np.empty((0, v3.CANDIDATE_CONT_DIM), dtype=np.float32)
    )

    def chosen_ids(key: str) -> np.ndarray:
        values = np.asarray(sample[key], dtype=np.int64)
        return values[selected] if selected else np.empty(0, dtype=np.int64)

    chosen_types = chosen_ids("candidate_type_ids")
    source_ids = chosen_ids("candidate_source_card_ids")
    target_ids = chosen_ids("candidate_target_card_ids")
    context_ids = np.concatenate([
        chosen_ids("candidate_context_card_ids"),
        chosen_ids("candidate_effect_card_ids"),
    ])
    attack_ids = chosen_ids("candidate_attack_ids")
    action = np.concatenate([
        _hist(chosen_types, base.NUM_OPTION_TYPES, normalize=False),
        _safe_mean(chosen_cont, v3.CANDIDATE_CONT_DIM),
        _safe_max(chosen_cont, v3.CANDIDATE_CONT_DIM),
        _hist(source_ids, card_hash_bins, normalize=False),
        _hist(target_ids, card_hash_bins, normalize=False),
        _hist(context_ids, card_hash_bins, normalize=False),
        _hist(attack_ids, attack_hash_bins, normalize=False),
        np.asarray([
            len(selected) / 60.0,
            1.0 if not selected else 0.0,
            len(set(chosen_types.tolist())) / max(1.0, float(len(selected))),
            len(candidate_types) / 60.0,
        ], dtype=np.float32),
    ]).astype(np.float32)
    meta = {
        "primary_action_type": int(chosen_types[0]) if len(chosen_types) else -1,
        "selected_count": len(selected),
        "selected_source_id": int(source_ids[0]) if len(source_ids) else 0,
    }
    return state, action, meta


def _compact_shard(
    path: Path,
    opponent_to_id: dict[str, int],
    card_hash_bins: int,
    attack_hash_bins: int,
) -> list[GameSequence]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    samples = payload.get("samples", payload)
    grouped: dict[int, list[dict]] = defaultdict(list)
    for sample in samples:
        grouped[int(sample["game_id"])].append(sample)

    games: list[GameSequence] = []
    for game_id, items in grouped.items():
        items.sort(key=lambda x: int(x["decision_index"]))
        state_rows: list[np.ndarray] = []
        action_rows: list[np.ndarray] = []
        action_types: list[int] = []
        selected_counts: list[int] = []
        source_ids: list[int] = []
        turns: list[int] = []
        indices: list[int] = []
        for item in items:
            state, action, meta = vectorize_sample(
                item, card_hash_bins, attack_hash_bins
            )
            state_rows.append(state)
            action_rows.append(action)
            action_types.append(meta["primary_action_type"])
            selected_counts.append(meta["selected_count"])
            source_ids.append(meta["selected_source_id"])
            turns.append(int(item.get("turn", 0)))
            indices.append(int(item["decision_index"]))
        if not state_rows:
            continue
        opponent = str(items[0]["opponent"])
        games.append(GameSequence(
            game_id=game_id,
            opponent=opponent,
            opponent_id=opponent_to_id[opponent],
            side=int(items[0]["side"]),
            target=1.0 if float(items[0]["value"]) > 0 else 0.0,
            state=np.stack(state_rows).astype(np.float16),
            action=np.stack(action_rows).astype(np.float16),
            turns=np.asarray(turns, dtype=np.int16),
            decision_indices=np.asarray(indices, dtype=np.int16),
            primary_action_types=np.asarray(action_types, dtype=np.int16),
            selected_counts=np.asarray(selected_counts, dtype=np.int16),
            selected_source_ids=np.asarray(source_ids, dtype=np.int16),
        ))
    return games


def build_compact_cache(
    pattern: str,
    cache_path: str,
    *,
    card_hash_bins: int = 32,
    attack_hash_bins: int = 32,
    max_games: int | None = None,
    rebuild: bool = False,
) -> tuple[list[GameSequence], list[str], dict]:
    paths = [Path(p) for p in sorted(glob.glob(pattern))]
    if not paths:
        raise FileNotFoundError(f"RUDDER入力データがありません: {pattern}")
    signature = _source_signature(paths)
    cache = Path(cache_path)
    expected_meta = {
        "schema": PHASE0_SCHEMA,
        "source_signature": signature,
        "card_hash_bins": card_hash_bins,
        "attack_hash_bins": attack_hash_bins,
        "max_games": max_games,
    }
    if cache.exists() and not rebuild:
        payload = torch.load(cache, map_location="cpu", weights_only=False)
        if all(payload.get(key) == value for key, value in expected_meta.items()):
            print(
                f"[RUDDER Phase0] compact cacheを再利用: {cache} "
                f"games={payload['metadata']['games']}",
                flush=True,
            )
            return payload["games"], payload["opponents"], payload["metadata"]

    # 相手名だけは軽い先頭走査で確定する。
    # 各shardは後段で一度だけ本ロードする。
    opponents: set[str] = set()
    for path in paths:
        print(f"[RUDDER Phase0] schema scan: {path.name}", flush=True)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        opponents.update(str(s["opponent"]) for s in payload.get("samples", payload))
        del payload
    opponent_names = sorted(opponents)
    opponent_to_id = {name: i for i, name in enumerate(opponent_names)}

    games: list[GameSequence] = []
    for path in paths:
        print(f"[RUDDER Phase0] compact: {path.name}", flush=True)
        games.extend(_compact_shard(
            path, opponent_to_id, card_hash_bins, attack_hash_bins
        ))
        if max_games is not None and len(games) >= max_games:
            games = games[:max_games]
            break
    games.sort(key=lambda g: g.game_id)
    if not games:
        raise ValueError("compact化後のゲームが0件です")
    metadata = {
        **expected_meta,
        "games": len(games),
        "decisions": sum(game.length for game in games),
        "state_dim": int(games[0].state.shape[1]),
        "action_dim": int(games[0].action.shape[1]),
        "warning": (
            "既存soft-v3データはepsilon探索時の実行行動ではなく"
            "教師行動を保存。"
            "Phase 0 feasibility専用で、寄与値の本採用は禁止。"
        ),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(cache.suffix + ".tmp")
    torch.save({
        **expected_meta,
        "games": games,
        "opponents": opponent_names,
        "metadata": metadata,
    }, temp)
    temp.replace(cache)
    print(
        f"[RUDDER Phase0] compact cache保存: {cache} "
        f"games={metadata['games']} decisions={metadata['decisions']}",
        flush=True,
    )
    return games, opponent_names, metadata


def stratified_game_split(
    games: Sequence[GameSequence],
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> Split:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be in (0,1)")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0,1)")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train_fraction + val_fraction must be < 1")
    rng = random.Random(seed)
    strata: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, game in enumerate(games):
        strata[(game.opponent_id, int(game.target))].append(index)
    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for indices in strata.values():
        rng.shuffle(indices)
        n = len(indices)
        n_train = max(1, int(n * train_fraction)) if n >= 3 else max(1, n - 2)
        n_val = max(1, int(n * val_fraction)) if n >= 3 else int(n >= 2)
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = int(n >= 2)
        train.extend(indices[:n_train])
        val.extend(indices[n_train:n_train + n_val])
        test.extend(indices[n_train + n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return Split(tuple(train), tuple(val), tuple(test))


def fit_normalizer(
    games: Sequence[GameSequence], indices: Sequence[int]
) -> Normalizer:
    def moments(attr: str) -> tuple[np.ndarray, np.ndarray]:
        first = np.asarray(getattr(games[indices[0]], attr), dtype=np.float64)
        total = np.zeros(first.shape[1], dtype=np.float64)
        total_sq = np.zeros_like(total)
        count = 0
        for index in indices:
            values = np.asarray(getattr(games[index], attr), dtype=np.float64)
            total += values.sum(axis=0)
            total_sq += np.square(values).sum(axis=0)
            count += len(values)
        mean = total / max(count, 1)
        var = np.maximum(total_sq / max(count, 1) - np.square(mean), 1e-8)
        return mean.astype(np.float32), np.sqrt(var).astype(np.float32)

    state_mean, state_std = moments("state")
    action_mean, action_std = moments("action")
    return Normalizer(state_mean, state_std, action_mean, action_std)


class _SequenceDataset(Dataset):
    def __init__(self, games: Sequence[GameSequence], indices: Sequence[int]) -> None:
        self.games = games
        self.indices = tuple(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> GameSequence:
        return self.games[self.indices[index]]


def _collate(games: Sequence[GameSequence]) -> dict[str, torch.Tensor]:
    batch = len(games)
    max_len = max(game.length for game in games)
    state_dim = games[0].state.shape[1]
    action_dim = games[0].action.shape[1]
    state = torch.zeros(batch, max_len, state_dim, dtype=torch.float32)
    action = torch.zeros(batch, max_len, action_dim, dtype=torch.float32)
    mask = torch.zeros(batch, max_len, dtype=torch.bool)
    targets = torch.zeros(batch, dtype=torch.float32)
    opponents = torch.zeros(batch, dtype=torch.long)
    game_ids = torch.zeros(batch, dtype=torch.long)
    lengths = torch.zeros(batch, dtype=torch.long)
    for i, game in enumerate(games):
        n = game.length
        state[i, :n] = torch.from_numpy(game.state.astype(np.float32))
        action[i, :n] = torch.from_numpy(game.action.astype(np.float32))
        mask[i, :n] = True
        targets[i] = game.target
        opponents[i] = game.opponent_id
        game_ids[i] = game.game_id
        lengths[i] = n
    return {
        "state": state,
        "action": action,
        "mask": mask,
        "target": targets,
        "opponent": opponents,
        "game_id": game_ids,
        "lengths": lengths,
    }


class ReturnPredictor(nn.Module):
    """公開状態・選択行動のprefixから最終勝率を予測するcausal GRU。"""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        n_opponents: int,
        *,
        hidden_dim: int = 128,
        opponent_emb_dim: int = 8,
        num_layers: int = 1,
        dropout: float = 0.0,
        use_action: bool = True,
    ) -> None:
        super().__init__()
        self.use_action = use_action
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.n_opponents = n_opponents
        self.hidden_dim = hidden_dim
        self.opponent_emb_dim = opponent_emb_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        if use_action:
            self.action_proj = nn.Sequential(
                nn.Linear(action_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
            )
        else:
            self.action_proj = None
        self.opponent_emb = nn.Embedding(n_opponents, opponent_emb_dim)
        input_dim = hidden_dim + opponent_emb_dim
        if use_action:
            input_dim += hidden_dim
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        opponent: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        parts = [self.state_proj(state)]
        if self.use_action:
            assert self.action_proj is not None
            parts.append(self.action_proj(action))
        opp = self.opponent_emb(opponent).unsqueeze(1).expand(
            -1, state.shape[1], -1
        )
        parts.append(opp)
        x = torch.cat(parts, dim=-1)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
        )
        encoded, _ = self.gru(packed)
        padded, _ = nn.utils.rnn.pad_packed_sequence(
            encoded, batch_first=True, total_length=state.shape[1]
        )
        return self.head(padded).squeeze(-1)

    def checkpoint(self, normalizer: Normalizer, **extra) -> dict:
        return {
            "schema": PHASE0_SCHEMA,
            "model": self.state_dict(),
            "model_config": {
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "n_opponents": self.n_opponents,
                "hidden_dim": self.hidden_dim,
                "opponent_emb_dim": self.opponent_emb_dim,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "use_action": self.use_action,
            },
            "normalizer": {
                "state_mean": normalizer.state_mean,
                "state_std": normalizer.state_std,
                "action_mean": normalizer.action_mean,
                "action_std": normalizer.action_std,
            },
            **extra,
        }


def _normalize_batch(
    batch: dict[str, torch.Tensor],
    normalizer: Normalizer,
    device: str,
) -> dict[str, torch.Tensor]:
    out = {key: value.to(device) for key, value in batch.items()}
    sm = torch.as_tensor(normalizer.state_mean, device=device)
    ss = torch.as_tensor(normalizer.state_std, device=device)
    am = torch.as_tensor(normalizer.action_mean, device=device)
    action_std = torch.as_tensor(normalizer.action_std, device=device)
    out["state"] = (out["state"] - sm) / ss
    out["action"] = (out["action"] - am) / action_std
    mask = out["mask"].unsqueeze(-1)
    out["state"] = out["state"].masked_fill(~mask, 0.0)
    out["action"] = out["action"].masked_fill(~mask, 0.0)
    return out


def _stratum_weights(
    games: Sequence[GameSequence], indices: Sequence[int]
) -> dict[tuple[int, int], float]:
    counts = Counter(
        (games[i].opponent_id, int(games[i].target)) for i in indices
    )
    raw = {key: 1.0 / count for key, count in counts.items()}
    mean = sum(raw[key] * counts[key] for key in raw) / max(sum(counts.values()), 1)
    return {key: value / max(mean, 1e-12) for key, value in raw.items()}


def _batch_loss(
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    weights: dict[tuple[int, int], float],
) -> torch.Tensor:
    labels = batch["target"].unsqueeze(1).expand_as(logits)
    per_step = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    mask = batch["mask"].to(per_step.dtype)
    per_game = (per_step * mask).sum(1) / mask.sum(1).clamp(min=1.0)
    game_weights = torch.as_tensor([
        weights[(int(o), int(y))]
        for o, y in zip(batch["opponent"].tolist(), batch["target"].tolist())
    ], dtype=per_game.dtype, device=per_game.device)
    return (per_game * game_weights).sum() / game_weights.sum().clamp(min=1e-8)


def _binary_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    start = 0
    while start < len(p):
        end = start + 1
        while end < len(p) and sorted_p[end] == sorted_p[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    return float(
        (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2)
        / (n_pos * n_neg)
    )


def binary_metrics(y: Sequence[float], p: Sequence[float]) -> dict[str, float]:
    yy = np.asarray(y, dtype=np.float64)
    pp = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    if len(yy) == 0:
        return {"n": 0, "auc": float("nan"), "brier": float("nan"),
                "nll": float("nan"), "ece": float("nan"), "accuracy": float("nan")}
    brier = float(np.mean(np.square(pp - yy)))
    nll = float(-np.mean(yy * np.log(pp) + (1 - yy) * np.log(1 - pp)))
    accuracy = float(np.mean((pp >= 0.5) == yy))
    ece = 0.0
    for lo in np.linspace(0.0, 0.9, 10):
        hi = lo + 0.1
        selected = (pp >= lo) & (pp < hi if hi < 1.0 else pp <= hi)
        if selected.any():
            ece += float(selected.mean()) * abs(
                float(pp[selected].mean()) - float(yy[selected].mean())
            )
    return {
        "n": int(len(yy)),
        "auc": _binary_auc(yy, pp),
        "brier": brier,
        "nll": nll,
        "ece": float(ece),
        "accuracy": accuracy,
    }


def _progress_predictions(
    games: Sequence[GameSequence],
    indices: Sequence[int],
    predictions: dict[int, np.ndarray],
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for fraction in PROGRESS_POINTS:
        labels: list[float] = []
        probs: list[float] = []
        for index in indices:
            game = games[index]
            pred = predictions[game.game_id]
            position = min(
                len(pred) - 1, max(0, math.ceil(len(pred) * fraction) - 1)
            )
            labels.append(game.target)
            probs.append(float(pred[position]))
        out[f"{int(fraction * 100):03d}%"] = binary_metrics(labels, probs)
    return out


def evaluate_predictions(
    games: Sequence[GameSequence],
    indices: Sequence[int],
    predictions: dict[int, np.ndarray],
    opponent_names: Sequence[str],
) -> dict:
    progress = _progress_predictions(games, indices, predictions)
    by_opponent: dict[str, dict] = {}
    for opponent_id, name in enumerate(opponent_names):
        subset = [i for i in indices if games[i].opponent_id == opponent_id]
        if subset:
            subset_progress = _progress_predictions(games, subset, predictions)
            by_opponent[name] = {
                "mid_060": subset_progress["060%"],
                "final_100": subset_progress["100%"],
            }
    return {
        "progress": progress,
        "by_opponent": by_opponent,
        "mid_brier": float(np.mean([
            progress["040%"]["brier"], progress["060%"]["brier"],
            progress["080%"]["brier"],
        ])),
    }


@torch.no_grad()
def predict_games(
    model: ReturnPredictor,
    games: Sequence[GameSequence],
    indices: Sequence[int],
    normalizer: Normalizer,
    *,
    batch_size: int,
    device: str,
    action_mode: str = "normal",
    seed: int = 0,
) -> dict[int, np.ndarray]:
    dataset = _SequenceDataset(games, indices)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate
    )
    model.eval()
    output: dict[int, np.ndarray] = {}
    rng = np.random.default_rng(seed)
    for raw in loader:
        if action_mode == "zero":
            raw["action"].zero_()
        elif action_mode == "shuffle":
            shape = raw["action"].shape
            flat = raw["action"].reshape(-1, shape[-1])
            valid = raw["mask"].reshape(-1).numpy()
            valid_tensor = torch.from_numpy(valid)
            values = flat[valid_tensor].clone()
            perm = torch.from_numpy(rng.permutation(len(values)))
            flat[valid_tensor] = values[perm]
        batch = _normalize_batch(raw, normalizer, device)
        logits = model(
            batch["state"], batch["action"], batch["opponent"], batch["lengths"]
        )
        probs = torch.sigmoid(logits).cpu().numpy()
        for row, game_id, length in zip(
            probs, raw["game_id"].tolist(), raw["lengths"].tolist()
        ):
            output[int(game_id)] = row[:int(length)].astype(np.float32)
    return output


def train_predictor(
    games: Sequence[GameSequence],
    split: Split,
    normalizer: Normalizer,
    opponent_names: Sequence[str],
    cfg: Phase0Config,
    *,
    use_action: bool,
    seed: int,
    labels_override: dict[int, float] | None = None,
    phase_label: str = "Phase0",
) -> tuple[ReturnPredictor, dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = _device(cfg.device)
    model = ReturnPredictor(
        state_dim=games[0].state.shape[1],
        action_dim=games[0].action.shape[1],
        n_opponents=len(opponent_names),
        hidden_dim=cfg.hidden_dim,
        opponent_emb_dim=cfg.opponent_emb_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        use_action=use_action,
    ).to(device)
    train_games = list(games)
    if labels_override is not None:
        train_games = copy.copy(list(games))
        for index, original in enumerate(train_games):
            if original.game_id in labels_override:
                game = copy.copy(original)
                game.target = labels_override[game.game_id]
                train_games[index] = game
    dataset = _SequenceDataset(train_games, split.train)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=_collate,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    weights = (
        _stratum_weights(train_games, split.train)
        if cfg.balance_strata
        else {
            (train_games[i].opponent_id, int(train_games[i].target)): 1.0
            for i in split.train
        }
    )
    best_brier = float("inf")
    best_state: dict | None = None
    best_epoch = 0
    stale = 0
    history: list[dict] = []
    epochs = cfg.label_shuffle_epochs if labels_override is not None else cfg.epochs
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batches = 0
        for raw in loader:
            batch = _normalize_batch(raw, normalizer, device)
            logits = model(
                batch["state"], batch["action"],
                batch["opponent"], batch["lengths"],
            )
            loss = _batch_loss(logits, batch, weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        val_pred = predict_games(
            model, train_games, split.val, normalizer,
            batch_size=cfg.batch_size, device=device,
        )
        val_metrics = evaluate_predictions(
            train_games, split.val, val_pred, opponent_names
        )
        val_brier = val_metrics["mid_brier"]
        history.append({
            "epoch": epoch + 1,
            "train_loss": total_loss / max(batches, 1),
            "val_mid_brier": val_brier,
            "val_final_auc": val_metrics["progress"]["100%"]["auc"],
        })
        print(
            f"[RUDDER {phase_label}] {'action' if use_action else 'state'} "
            f"seed={seed} epoch={epoch + 1}/{epochs} "
            f"loss={history[-1]['train_loss']:.4f} "
            f"val_mid_brier={val_brier:.4f}",
            flush=True,
        )
        if val_brier < best_brier - 1e-5:
            best_brier = val_brier
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_epoch = epoch + 1
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    if best_state is None:
        raise RuntimeError("Return Predictorのbest stateが作成されませんでした")
    model.load_state_dict(best_state)
    model.to(device)
    return model, {
        "best_epoch": best_epoch,
        "best_val_mid_brier": best_brier,
        "history": history,
    }


def _opponent_prior(
    games: Sequence[GameSequence], train_indices: Sequence[int]
) -> dict[int, float]:
    labels: dict[int, list[float]] = defaultdict(list)
    for index in train_indices:
        labels[games[index].opponent_id].append(games[index].target)
    return {key: float(np.mean(values)) for key, values in labels.items()}


def _prior_predictions(
    games: Sequence[GameSequence],
    indices: Sequence[int],
    prior: dict[int, float],
) -> dict[int, np.ndarray]:
    return {
        games[index].game_id: np.full(
            games[index].length, prior[games[index].opponent_id], dtype=np.float32
        )
        for index in indices
    }


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def attribution_stability(
    predictions: Sequence[dict[int, np.ndarray]],
    game_ids: Sequence[int],
) -> dict:
    if len(predictions) < 2:
        return {"pairs": [], "mean_spearman": float("nan"),
                "mean_top10_overlap": float("nan")}
    contributions: list[np.ndarray] = []
    for pred in predictions:
        rows: list[np.ndarray] = []
        for game_id in game_ids:
            p = pred[game_id]
            prior = np.asarray([0.5], dtype=np.float32)
            rows.append(2.0 * np.diff(np.concatenate([prior, p])))
        contributions.append(np.concatenate(rows))
    pairs: list[dict] = []
    for i in range(len(contributions)):
        for j in range(i + 1, len(contributions)):
            a, b = contributions[i], contributions[j]
            ra, rb = _rankdata(a), _rankdata(b)
            spearman = float(np.corrcoef(ra, rb)[0, 1])
            k = max(1, int(0.1 * len(a)))
            top_a = set(np.argpartition(np.abs(a), -k)[-k:].tolist())
            top_b = set(np.argpartition(np.abs(b), -k)[-k:].tolist())
            overlap = len(top_a & top_b) / k
            pairs.append({
                "models": [i, j],
                "spearman": spearman,
                "top10_overlap": overlap,
            })
    return {
        "pairs": pairs,
        "mean_spearman": float(np.mean([p["spearman"] for p in pairs])),
        "mean_top10_overlap": float(np.mean([
            p["top10_overlap"] for p in pairs
        ])),
    }


def attribution_report(
    games: Sequence[GameSequence],
    indices: Sequence[int],
    predictions: dict[int, np.ndarray],
    train_prior: dict[int, float],
    *,
    top_k: int = 100,
) -> dict:
    by_type: dict[int, list[float]] = defaultdict(list)
    records: list[dict] = []
    abs_total = 0.0
    abs_last10 = 0.0
    for index in indices:
        game = games[index]
        pred = predictions[game.game_id]
        start = float(train_prior[game.opponent_id])
        contribution = 2.0 * np.diff(
            np.concatenate([np.asarray([start], dtype=np.float32), pred])
        )
        threshold = max(0, math.floor(game.length * 0.9))
        abs_total += float(np.abs(contribution).sum())
        abs_last10 += float(np.abs(contribution[threshold:]).sum())
        for t, value in enumerate(contribution):
            action_type = int(game.primary_action_types[t])
            by_type[action_type].append(float(value))
            records.append({
                "game_id": game.game_id,
                "decision_index": int(game.decision_indices[t]),
                "turn": int(game.turns[t]),
                "opponent": game.opponent,
                "target": int(game.target),
                "action_type": action_type,
                "selected_count": int(game.selected_counts[t]),
                "selected_source_id": int(game.selected_source_ids[t]),
                "p_before": start if t == 0 else float(pred[t - 1]),
                "p_after": float(pred[t]),
                "contribution": float(value),
            })
    records.sort(key=lambda row: abs(row["contribution"]), reverse=True)
    type_summary = {
        str(action_type): {
            "count": len(values),
            "mean": float(np.mean(values)),
            "mean_abs": float(np.mean(np.abs(values))),
            "positive_rate": float(np.mean(np.asarray(values) > 0)),
        }
        for action_type, values in sorted(by_type.items())
    }
    return {
        "last10_abs_mass_ratio": abs_last10 / max(abs_total, 1e-12),
        "by_primary_action_type": type_summary,
        "top_attributions": records[:top_k],
    }


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _save_checkpoint(
    model: ReturnPredictor,
    normalizer: Normalizer,
    path: Path,
    *,
    cfg: Phase0Config,
    opponents: Sequence[str],
    variant: str,
    seed: int,
    train_info: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = model.checkpoint(
        normalizer,
        phase0_config=asdict(cfg),
        opponents=list(opponents),
        variant=variant,
        seed=seed,
        train_info=train_info,
    )
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def _markdown_report(metrics: dict) -> str:
    baseline = metrics["baseline"]["progress"]["100%"]
    state = metrics["state_summary"]
    action = metrics["action_summary"]
    gates = metrics["gates"]
    lines = [
        "# RUDDER Phase 0 オフライン成立確認",
        "",
        "> 既存soft-v3データにはepsilon探索時の実行行動不一致があるため、",
        "> 本結果はfeasibility判定専用。寄与値をPPO報酬へ直接使用しない。",
        "",
        "## データ",
        "",
        f"- ゲーム数: {metrics['data']['games']}",
        f"- 意思決定数: {metrics['data']['decisions']}",
        f"- 相手: {', '.join(metrics['opponents'])}",
        "",
        "## 主要結果（test）",
        "",
        "| モデル | 60% AUC | 60% Brier | 最終AUC | 最終Brier |",
        "|---|---:|---:|---:|---:|",
        (
            f"| Opponent prior | {metrics['baseline']['progress']['060%']['auc']:.3f} "
            f"| {metrics['baseline']['progress']['060%']['brier']:.4f} "
            f"| {baseline['auc']:.3f} | {baseline['brier']:.4f} |"
        ),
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
    for name, result in gates.items():
        lines.append(
            f"- {'PASS' if result['passed'] else 'FAIL'} `{name}`: "
            f"{result['value']:.4f}（基準 {result['criterion']}）"
        )
    lines.extend([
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
            "**Phase 1 collectorへ進む条件を満たしました。**"
            if metrics["phase0_passed"]
            else (
                "**現状ではPhase 1へ進まず、"
                "予測・行動表現を再検討します。**"
            )
        ),
        "",
    ])
    return "\n".join(lines)


def run_phase0(cfg: Phase0Config, *, rebuild_cache: bool = False) -> dict:
    games, opponents, data_meta = build_compact_cache(
        cfg.expert_glob,
        cfg.cache_path,
        card_hash_bins=cfg.card_hash_bins,
        attack_hash_bins=cfg.attack_hash_bins,
        max_games=cfg.max_games,
        rebuild=rebuild_cache,
    )
    split = stratified_game_split(
        games, cfg.train_fraction, cfg.val_fraction, cfg.seeds[0]
    )
    if not split.val or not split.test:
        raise ValueError("validation/testゲームが不足しています")
    normalizer = fit_normalizer(games, split.train)
    prior = _opponent_prior(games, split.train)
    baseline_pred = _prior_predictions(games, split.test, prior)
    baseline_metrics = evaluate_predictions(
        games, split.test, baseline_pred, opponents
    )

    state_runs: list[ModelRun] = []
    action_runs: list[ModelRun] = []
    checkpoint_dir = Path(cfg.checkpoint_dir)
    for use_action, variant, target in (
        (False, "state", state_runs),
        (True, "action", action_runs),
    ):
        for seed in cfg.seeds:
            print(
                f"[RUDDER Phase0] train variant={variant} seed={seed}",
                flush=True,
            )
            model, train_info = train_predictor(
                games, split, normalizer, opponents, cfg,
                use_action=use_action, seed=seed,
            )
            predictions = predict_games(
                model, games, split.test, normalizer,
                batch_size=cfg.batch_size, device=_device(cfg.device),
            )
            metrics = evaluate_predictions(
                games, split.test, predictions, opponents
            )
            checkpoint = checkpoint_dir / f"{variant}_seed{seed}.pt"
            _save_checkpoint(
                model, normalizer, checkpoint, cfg=cfg, opponents=opponents,
                variant=variant, seed=seed, train_info=train_info,
            )
            target.append(ModelRun(
                variant=variant,
                seed=seed,
                checkpoint=str(checkpoint),
                metrics=metrics,
                predictions=predictions,
            ))

    # 代表モデルは固定先頭seedとし、
    # test上のモデル選択バイアスを避ける。
    state_rep = state_runs[0]
    action_rep = action_runs[0]
    action_model_payload = torch.load(
        action_rep.checkpoint, map_location="cpu", weights_only=False
    )
    action_model = ReturnPredictor(**action_model_payload["model_config"])
    action_model.load_state_dict(action_model_payload["model"])
    action_model.to(_device(cfg.device))
    masked_pred = predict_games(
        action_model, games, split.test, normalizer,
        batch_size=cfg.batch_size, device=_device(cfg.device), action_mode="zero",
    )
    shuffled_pred = predict_games(
        action_model, games, split.test, normalizer,
        batch_size=cfg.batch_size, device=_device(cfg.device),
        action_mode="shuffle", seed=cfg.seeds[0],
    )

    label_shuffle_metrics = None
    if cfg.label_shuffle_control:
        rng = random.Random(cfg.seeds[0] + 10000)
        # 相手固有の基礎勝率は保ったまま、
        # 同一相手内で勝敗と系列の対応だけを壊す。
        by_opponent: dict[int, list[int]] = defaultdict(list)
        for index in split.train:
            by_opponent[games[index].opponent_id].append(index)
        override: dict[int, float] = {}
        for indices in by_opponent.values():
            labels = [games[index].target for index in indices]
            rng.shuffle(labels)
            for index, label in zip(indices, labels):
                override[games[index].game_id] = float(label)
        print("[RUDDER Phase0] train label-shuffle control", flush=True)
        shuffled_model, _ = train_predictor(
            games, split, normalizer, opponents, cfg,
            use_action=True, seed=cfg.seeds[0] + 10000,
            labels_override=override,
        )
        shuffled_labels_pred = predict_games(
            shuffled_model, games, split.test, normalizer,
            batch_size=cfg.batch_size, device=_device(cfg.device),
        )
        label_shuffle_metrics = evaluate_predictions(
            games, split.test, shuffled_labels_pred, opponents
        )

    test_game_ids = [games[i].game_id for i in split.test]
    stability = attribution_stability(
        [run.predictions for run in action_runs], test_game_ids
    )
    attribution = attribution_report(
        games, split.test, action_rep.predictions, prior
    )

    state_mid = state_rep.metrics["mid_brier"]
    action_mid = action_rep.metrics["mid_brier"]
    improvement = (state_mid - action_mid) / max(state_mid, 1e-12)
    action_final = action_rep.metrics["progress"]["100%"]
    masked_metrics = evaluate_predictions(
        games, split.test, masked_pred, opponents
    )
    shuffled_metrics = evaluate_predictions(
        games, split.test, shuffled_pred, opponents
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
            "value": improvement,
            "criterion": ">= 0.05",
            "passed": improvement >= 0.05,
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
    }
    required = (
        "final_auc", "action_mid_brier_relative_gain",
        "seed_spearman", "late_contribution_mass",
    )
    metrics = {
        "schema": PHASE0_SCHEMA,
        "phase0_config": asdict(cfg),
        "data": data_meta,
        "opponents": opponents,
        "split": {
            "train_games": len(split.train),
            "val_games": len(split.val),
            "test_games": len(split.test),
            "split_hash": hashlib.sha256(
                json.dumps(asdict(split), sort_keys=True).encode()
            ).hexdigest(),
        },
        "baseline": baseline_metrics,
        "state_summary": state_rep.metrics,
        "action_summary": action_rep.metrics,
        "state_runs": [
            {"seed": run.seed, "checkpoint": run.checkpoint,
             "metrics": run.metrics}
            for run in state_runs
        ],
        "action_runs": [
            {"seed": run.seed, "checkpoint": run.checkpoint,
             "metrics": run.metrics}
            for run in action_runs
        ],
        "controls": {
            "action_zero": masked_metrics,
            "action_shuffle": shuffled_metrics,
            "label_shuffle": label_shuffle_metrics,
        },
        "attribution_stability": stability,
        "attribution": attribution,
        "gates": gates,
        "phase0_passed": all(gates[name]["passed"] for name in required),
        "limitations": [
            (
                "既存soft-v3データはepsilon探索時に"
                "保存行動と実行行動が不一致になり得る"
            ),
            "寄与は観測相関であり、反実仮想的な因果効果ではない",
            "Phase 0では公開イベントをSELF/OPP/CHANCEへ分離していない",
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
