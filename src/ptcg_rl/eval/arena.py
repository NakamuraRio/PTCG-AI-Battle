"""agent対agent の対戦ランナー。

dummy_env は単一エージェント環境のため、ここでは「両者が同一環境で別個に
プレイし累積報酬を比較する」簡易対戦としてスモーク可能にしてある。
実SDK(2人対戦)導入時は play_match を SDK の対戦ループに差し替える。
"""
from __future__ import annotations
from typing import Optional
import numpy as np

from ..agents.base import Agent
from ..envs import make_env


def _rollout(agent: Agent, env_name: str, env_kwargs: dict, seed: int) -> float:
    env = make_env(env_name, **env_kwargs)
    obs, info = env.reset(seed=seed)
    mask = info["action_mask"]
    agent.reset()
    total = 0.0
    done = False
    while not done:
        a = agent.act(obs, mask)
        obs, r, term, trunc, info = env.step(a)
        mask = info["action_mask"]
        total += r
        done = term or trunc
    return total


def play_match(agent_a: Agent, agent_b: Agent, env_name: str = "dummy",
               env_kwargs: Optional[dict] = None, seed: int = 0) -> int:
    """1試合。戻り値: 1=a勝ち, -1=b勝ち, 0=引分。

    両者を同一シード環境で走らせ、累積報酬の大小で勝敗を決める（dummy用）。
    """
    env_kwargs = env_kwargs or {}
    ra = _rollout(agent_a, env_name, env_kwargs, seed)
    rb = _rollout(agent_b, env_name, env_kwargs, seed)
    if abs(ra - rb) < 1e-9:
        return 0
    return 1 if ra > rb else -1


def run_arena(agent_a: Agent, agent_b: Agent, games: int = 50,
              env_name: str = "dummy", env_kwargs: Optional[dict] = None,
              base_seed: int = 0) -> dict:
    """複数試合の集計（勝率など）。"""
    wins = losses = draws = 0
    for g in range(games):
        res = play_match(agent_a, agent_b, env_name, env_kwargs, seed=base_seed + g)
        if res > 0:
            wins += 1
        elif res < 0:
            losses += 1
        else:
            draws += 1
    return {
        "games": games, "a_wins": wins, "b_wins": losses, "draws": draws,
        "a_winrate": wins / games if games else 0.0,
    }
