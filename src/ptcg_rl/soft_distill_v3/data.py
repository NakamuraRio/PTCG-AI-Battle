"""Soft Rule-Score教師データ生成・読込。

出力先は data/expert_soft_v3/<deck>/ で、旧 data/expert/<deck>/ と混在しない。
"""
from __future__ import annotations

import contextlib
import glob
import importlib.util
import os
import random
from pathlib import Path
from types import ModuleType
from typing import Callable

import numpy as np
import torch

from ..envs import sdk_adapter
from ..envs.ptcg_env import PTCGGame
from ..eval.rule_based_opponents import OPPONENT_NAMES, load_opponent
from .features import SCHEMA_VERSION, HistoryTracker, encode_observation_v3

Policy = Callable[[dict], list[int]]
MIRROR = "mirror"
_REPO = Path(__file__).resolve().parents[3]


@contextlib.contextmanager
def _chdir(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_scored_rulebase(
    deck: str,
    instance: str,
    rulebase_dir: str = "rulebase",
) -> tuple[list[int], ModuleType]:
    """decks/<deck>/<rulebase_dir>/rule_agent_*.py を教師として読む。

    `rulebase_dir` は同一デッキに複数実装がある場合の指定用（HydrappleV31 は
    `rulebase`＝kamitsuorochi実装 / `rulebase_port`＝本家移植 の2本を持つ）。
    どちらを写したかで生徒の天井が決まるので、生成時に必ず記録すること。
    """
    sdk_adapter.load_sdk()
    root = _REPO / "decks" / deck / rulebase_dir
    candidates = sorted(root.glob("rule_agent_*.py"))
    if not candidates:
        raise FileNotFoundError(f"{root}/rule_agent_*.py が見つかりません")
    with _chdir(root):
        spec = importlib.util.spec_from_file_location(
            f"_soft_teacher_{deck}_{instance}", candidates[0]
        )
        if spec is None or spec.loader is None:
            raise ImportError(candidates[0])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    if not hasattr(module, "last_option_scores"):
        raise RuntimeError(
            "rule-baseにlast_option_scores計測口がありません。"
            "Soft Distillation対応版を使用してください。"
        )
    deck_ids = [
        int(x) for x in (root / "deck.csv").read_text().split() if x.strip()
    ][:60]
    return deck_ids, module


def _random_choice(sel: dict, rng: random.Random) -> list[int]:
    n = len(sel["option"])
    if n == 0:
        return []
    count = min(rng.randint(sel["minCount"], sel["maxCount"]), n)
    return rng.sample(range(n), count) if count else []


def _sample(
    obs: dict,
    history: dict[str, np.ndarray],
    scores: list[float],
    selected: list[int],
    game_id: int,
    opponent: str,
    side: int,
    decision_index: int,
) -> dict:
    encoded = encode_observation_v3(obs, history)
    n = len(encoded["candidate_type_ids"])
    if len(scores) != n:
        raise ValueError(f"teacher score count mismatch: {len(scores)} != {n}")
    if any(not 0 <= i < n for i in selected):
        raise ValueError(f"teacher selected invalid option: {selected}, n={n}")
    return {
        **encoded,
        "teacher_scores": np.asarray(scores, dtype=np.float32),
        "selected": list(selected),
        "value": 0.0,
        "game_id": int(game_id),
        "opponent": opponent,
        "side": int(side),
        "turn": int(obs["current"].get("turn", 0)),
        "decision_index": int(decision_index),
    }


def _rollout(
    teacher: ModuleType,
    opponent_policy: Policy,
    our_deck: list[int],
    opponent_deck: list[int],
    side: int,
    epsilon: float,
    rng: random.Random,
    game_id: int,
    opponent_name: str,
    history_events: int,
    max_steps: int = 20000,
) -> list[dict]:
    deck0 = our_deck if side == 0 else opponent_deck
    deck1 = opponent_deck if side == 0 else our_deck
    game = PTCGGame(deck0, deck1)
    obs = game.reset()
    tracker = HistoryTracker(max_events=history_events)
    pending: list[dict] = []
    steps = 0
    decision_index = 0
    while not game.is_terminal() and steps < max_steps:
        sel = obs.get("select")
        if sel is None:
            obs = game.step([])
            steps += 1
            continue
        player = game.acting_player
        if player == side:
            history = tracker.observe(obs)
            selected = list(teacher.agent(obs))
            scores = list(teacher.last_option_scores)
            pending.append(_sample(
                obs, history, scores, selected, game_id,
                opponent_name, side, decision_index,
            ))
            decision_index += 1
            executed = (
                _random_choice(sel, rng)
                if epsilon > 0.0 and rng.random() < epsilon
                else selected
            )
            obs = game.step(executed)
        else:
            obs = game.step(opponent_policy(obs))
        steps += 1
    winner = game.winner()
    game.finish()
    reward = 0.0 if winner < 0 else (1.0 if winner == side else -1.0)
    for sample in pending:
        sample["value"] = reward
    return pending


def _resolve_opponent_names(
    opponents: list[str] | None,
    pool_path: str | None,
) -> list[str]:
    """相手名リストを解決する。`@<名前>` は pool yaml の名前付き軸に展開する。"""
    if not opponents:
        return list(OPPONENT_NAMES) + [MIRROR]
    out: list[str] = []
    for name in opponents:
        if name.startswith("@"):
            if not pool_path:
                raise ValueError(f"{name} の解決には pool yaml が必要です")
            from ..eval.opponent_pool import load_pool_set
            out.extend(load_pool_set(pool_path, name[1:]))
        else:
            out.append(name)
    return out


def generate(
    deck: str = "Alakazam",
    games: int = 3000,
    epsilon: float = 0.05,
    opponents: list[str] | None = None,
    out_dir: str | None = None,
    seed: int = 42,
    shard_size: int = 20000,
    history_events: int = 96,
    overwrite: bool = False,
    rulebase_dir: str = "rulebase",
    pool_path: str | None = None,
) -> int:
    """教師ロールアウトを生成する。

    `pool_path` を渡すと相手名を `configs/opponent_pool.yaml` 側で解決する
    （BC相手・取込ルールベースも指定可、`@legacy9` のような名前付き軸も可）。
    **教師データの相手分布は評価軸と揃えること**: 4体で集めて9体で測ると、
    生徒は「測る場所とは違う分布」でしか教師を写していない。
    """
    out = Path(out_dir or (_REPO / "data" / "expert_soft_v3" / deck))
    existing = sorted(out.glob("shard_*.pt")) if out.exists() else []
    if existing and not overwrite:
        raise FileExistsError(
            f"{out} に既存v3 shardがあります。混在防止のため停止しました。"
            "再生成する場合は --overwrite を明示してください。"
        )
    out.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for path in existing:
            path.unlink()

    rng = random.Random(seed)
    names = _resolve_opponent_names(opponents, pool_path)
    our_deck, teacher = load_scored_rulebase(deck, "teacher", rulebase_dir)
    opponent_table: dict[str, tuple[list[int], Policy]] = {}
    for name in names:
        if name == MIRROR:
            mirror_deck, mirror_module = load_scored_rulebase(
                deck, "mirror", rulebase_dir)
            opponent_table[name] = (mirror_deck, mirror_module.agent)
        elif pool_path:
            from ..eval.opponent_pool import load_any_opponent
            opponent_table[name] = load_any_opponent(
                name, pool_path=pool_path, history_events=history_events)
        else:
            opponent_table[name] = load_opponent(name)
    print(f"[soft-v3] teacher=decks/{deck}/{rulebase_dir} "
          f"opponents={len(names)}: {','.join(names)}")

    buffer: list[dict] = []
    total = 0
    shard_index = 0

    def flush() -> None:
        nonlocal buffer, total, shard_index
        if not buffer:
            return
        path = out / f"shard_{shard_index:04d}.pt"
        torch.save({
            "schema": SCHEMA_VERSION,
            "samples": buffer,
        }, path)
        print(f"[soft-v3] shard {path} samples={len(buffer)}")
        total += len(buffer)
        shard_index += 1
        buffer = []

    for game_id in range(games):
        name = names[game_id % len(names)]
        opponent_deck, opponent_policy = opponent_table[name]
        # BC相手(SoftDistillPolicy)は試合内履歴を持つので、試合ごとに落とす。
        if hasattr(opponent_policy, "reset"):
            opponent_policy.reset()
        side = game_id % 2
        buffer.extend(_rollout(
            teacher=teacher,
            opponent_policy=opponent_policy,
            our_deck=our_deck,
            opponent_deck=opponent_deck,
            side=side,
            epsilon=epsilon,
            rng=rng,
            game_id=game_id,
            opponent_name=name,
            history_events=history_events,
        ))
        if len(buffer) >= shard_size:
            flush()
        if (game_id + 1) % 100 == 0:
            print(
                f"[soft-v3] games={game_id + 1}/{games} "
                f"samples={total + len(buffer)}"
            )
    flush()
    return total


def load_samples(pattern: str) -> list[dict]:
    samples: list[dict] = []
    for path in sorted(glob.glob(pattern)):
        payload = torch.load(path, weights_only=False)
        if not isinstance(payload, dict) or payload.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"非互換データ: {path}")
        samples.extend(payload["samples"])
    return samples
