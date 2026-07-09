"""Kaggleエピソード（他チームリプレイ）→ 学習サンプル変換（H1）。

2層構成:
  1. 生決定レコード層 `iter_decisions()` — エピソードJSONの意思決定を
     用途非依存に列挙する安定API。BC以外（人間一致率KPI、belief教師、
     コンボ分析等）もこの層を使う。
  2. v3エンコード層 `convert_episode()` — HistoryTracker +
     encode_observation_v3 で soft_distill_v3 互換のサンプルへ変換する。
     教師スコアは無い（hard label）ため schema は human_replay_v1。

エピソードJSONの実測仕様（81487460等で検証済み）:
  - steps[t][i].action は steps[t-1][i].observation への応答
  - 意思決定 = status(t-1)=='ACTIVE' かつ select(t-1) が存在
  - action が60要素のstepはデッキリスト提出（両者の60枚が平文で載る）
  - 空action + minCount==0 は正当なパス（selected=[] として学習対象）
  - obs.logs は「そのagentの前回決定以降のイベント」。決定時のobsだけを
    HistoryTracker.observe に渡せばライブ時と同じ履歴になる
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch

from ..soft_distill_v3.features import HistoryTracker, encode_observation_v3
from .kaggle_episodes import DECK_SIZE, deck_fingerprint, extract_decklists

SCHEMA_VERSION_HUMAN = "human_replay_v1"


# ---------------------------------------------------------------------------
# 1. 生決定レコード層
# ---------------------------------------------------------------------------

@dataclass
class EpisodeMeta:
    episode_id: int
    teams: list[str]
    rewards: list[float]
    decks: list[tuple[int, ...] | None]

    def deck_fp(self, agent: int) -> str:
        return deck_fingerprint(self.decks[agent])

    def won(self, agent: int) -> bool:
        r_me = self.rewards[agent] or 0
        r_op = self.rewards[1 - agent] or 0
        return r_me > r_op


@dataclass
class Decision:
    agent_index: int
    step: int                 # actionが記録されたstep t（観測は t-1）
    observation: dict         # steps[t-1][agent].observation（生）
    action: list[int]         # select.option への index列（パスは空）
    decision_index: int       # そのagent内の通し番号


def episode_meta(episode: dict) -> EpisodeMeta:
    info = episode.get("info") or {}
    rewards = [
        0.0 if r is None else float(r)
        for r in (episode.get("rewards") or [0, 0])
    ]
    return EpisodeMeta(
        episode_id=int(info.get("EpisodeId", 0) or 0),
        teams=list(info.get("TeamNames") or ["?", "?"]),
        rewards=rewards,
        decks=extract_decklists(episode),
    )


def iter_decisions(
    episode: dict,
    agent_index: int,
) -> Iterator[Decision]:
    """1 agentの意思決定を時系列で列挙する（デッキ提出は除外）。

    action と観測のstepずれ・パス行動・範囲外actionの検証を含む。
    範囲外actionを含むエピソードは壊れているとみなしValueError。
    """
    steps = episode.get("steps") or []
    decision_index = 0
    for t in range(1, len(steps)):
        prev = steps[t - 1][agent_index]
        obs = prev.get("observation") or {}
        sel = obs.get("select")
        if prev.get("status") != "ACTIVE" or not sel:
            continue
        action = steps[t][agent_index].get("action")
        if action is None or len(action) == DECK_SIZE:
            continue
        n_opt = len(sel.get("option") or [])
        if any(not 0 <= a < n_opt for a in action):
            raise ValueError(
                f"agent{agent_index} step{t}: action {action} が"
                f"選択肢数 {n_opt} の範囲外"
            )
        yield Decision(
            agent_index=agent_index,
            step=t,
            observation=obs,
            action=[int(a) for a in action],
            decision_index=decision_index,
        )
        decision_index += 1


# ---------------------------------------------------------------------------
# 2. v3エンコード層
# ---------------------------------------------------------------------------

def convert_episode(
    episode: dict,
    agent_indices: tuple[int, ...] = (0, 1),
    history_events: int = 96,
) -> list[dict]:
    """1エピソードを soft_distill_v3 互換サンプル列へ変換する。

    サンプル = encode_observation_v3 の全キー
      + selected(hard label) + value(終端報酬) + provenance メタデータ。
    teacher_scores は存在しない（hard-label BC / MARWIL用）。
    """
    meta = episode_meta(episode)
    samples: list[dict] = []
    for agent in agent_indices:
        tracker = HistoryTracker(max_events=history_events)
        reward = meta.rewards[agent]
        for dec in iter_decisions(episode, agent):
            history = tracker.observe(dec.observation)
            encoded = encode_observation_v3(dec.observation, history)
            n = len(encoded["candidate_type_ids"])
            if any(not 0 <= a < n for a in dec.action):
                raise ValueError(
                    f"encode後の候補数 {n} と action {dec.action} が不整合"
                )
            samples.append({
                **encoded,
                "selected": dec.action,
                "value": float(reward),
                "game_id": meta.episode_id,
                "opponent": meta.teams[1 - agent],
                "side": int(agent),
                "turn": int(dec.observation["current"].get("turn", 0)),
                "decision_index": dec.decision_index,
                # 人間リプレイ固有 provenance
                "team": meta.teams[agent],
                "won": bool(meta.won(agent)),
                "deck_fp": meta.deck_fp(agent),
                "opponent_deck_fp": meta.deck_fp(1 - agent),
            })
    return samples


# ---------------------------------------------------------------------------
# 3. ディレクトリ一括変換（shard書き出し）
# ---------------------------------------------------------------------------

@dataclass
class ConvertReport:
    episodes_seen: int = 0
    episodes_converted: int = 0
    episodes_skipped: int = 0
    episodes_failed: int = 0
    samples: int = 0
    shards: int = 0


def _deck_matches(
    deck: tuple[int, ...] | None, required_card_ids: set[int]
) -> bool:
    if not required_card_ids:
        return True
    if deck is None:
        return False
    return bool(required_card_ids & set(deck))


def convert_dir(
    episode_dir: str | Path,
    out_dir: str | Path,
    teams: set[str] | None = None,
    required_card_ids: set[int] | None = None,
    winners_only: bool = False,
    approved_agents: set[tuple[int, int]] | None = None,
    shard_size: int = 20000,
    max_episodes: int | None = None,
    history_events: int = 96,
    overwrite: bool = False,
) -> ConvertReport:
    """ダウンロード済みエピソードdirをv3互換shardへ一括変換する。

    agent単位のフィルタ（すべて満たすagentのみ採用）:
      - teams: このチームのプレイだけ学習対象にする（Noneで全agent）
      - required_card_ids: デッキにこのカードを含むagentのみ（例: ケーシィ）
      - winners_only: 勝った側のみ
      - approved_agents: (episode_id, agent_index) の許可集合（承認submission限定用）
    """
    episode_dir = Path(episode_dir)
    out = Path(out_dir)
    existing = sorted(out.glob("shard_*.pt")) if out.exists() else []
    if existing and not overwrite:
        raise FileExistsError(
            f"{out} に既存shardがあります。--overwrite を明示してください。"
        )
    out.mkdir(parents=True, exist_ok=True)
    for path in existing:
        path.unlink()

    report = ConvertReport()
    buffer: list[dict] = []
    shard_index = 0
    converted_ids: list[int] = []

    def flush() -> None:
        nonlocal buffer, shard_index
        if not buffer:
            return
        path = out / f"shard_{shard_index:04d}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save({"schema": SCHEMA_VERSION_HUMAN, "samples": buffer}, tmp)
        os.replace(tmp, path)
        print(f"[convert] shard {path} samples={len(buffer)}", flush=True)
        report.samples += len(buffer)
        report.shards += 1
        shard_index += 1
        buffer = []

    files = [
        p for p in sorted(episode_dir.glob("*.json"))
        if p.stem.isdigit()
    ]
    if max_episodes is not None:
        files = files[:max_episodes]
    for path in files:
        report.episodes_seen += 1
        try:
            with open(path, encoding="utf-8") as f:
                episode = json.load(f)
            meta = episode_meta(episode)
            agents = tuple(
                i for i in (0, 1)
                if (teams is None or meta.teams[i] in teams)
                and _deck_matches(meta.decks[i], required_card_ids or set())
                and (not winners_only or meta.won(i))
                and (
                    approved_agents is None
                    or (meta.episode_id, i) in approved_agents
                )
            )
            if not agents:
                report.episodes_skipped += 1
                continue
            samples = convert_episode(
                episode, agents, history_events=history_events
            )
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            print(f"[convert] FAIL {path.name}: {e}", flush=True)
            report.episodes_failed += 1
            continue
        buffer.extend(samples)
        converted_ids.append(meta.episode_id)
        report.episodes_converted += 1
        if len(buffer) >= shard_size:
            flush()
        if report.episodes_converted % 50 == 0:
            print(
                f"[convert] episodes={report.episodes_converted} "
                f"samples={report.samples + len(buffer)}",
                flush=True,
            )
    flush()

    manifest = {
        "schema": SCHEMA_VERSION_HUMAN,
        "source_dir": str(episode_dir),
        "episodes_converted": report.episodes_converted,
        "episodes_skipped": report.episodes_skipped,
        "episodes_failed": report.episodes_failed,
        "samples": report.samples,
        "shards": report.shards,
        "filters": {
            "teams": sorted(teams) if teams else None,
            "required_card_ids": sorted(required_card_ids or []),
            "winners_only": winners_only,
            "approved_agents": len(approved_agents) if approved_agents else None,
        },
        "history_events": history_events,
        "episode_ids_sha256": hashlib.sha256(
            json.dumps(sorted(converted_ids)).encode()
        ).hexdigest(),
    }
    manifest_path = out / "manifest.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(tmp, manifest_path)
    return report


def load_human_samples(pattern: str) -> list[dict]:
    """human_replay_v1 shardの読込（schema検証付き）。"""
    import glob

    samples: list[dict] = []
    for path in sorted(glob.glob(pattern)):
        payload = torch.load(path, weights_only=False)
        if (
            not isinstance(payload, dict)
            or payload.get("schema") != SCHEMA_VERSION_HUMAN
        ):
            raise ValueError(f"非互換データ: {path}")
        samples.extend(payload["samples"])
    return samples
