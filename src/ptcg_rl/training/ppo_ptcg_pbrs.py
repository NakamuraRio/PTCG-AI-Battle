"""PBRS (Potential-Based Reward Shaping) 付き PPO 自己対戦トレーナ。

ppo_ptcg.py の PPOPTCGTrainer を継承し、_play_one() と _gae() のみオーバーライド。
既存コードは一切変更せず、新設定ファイル (configs/ppo_pbrs.yaml) で係数を調整できる。

整形ポテンシャル (Ng et al., 1999):
  φ(s) = prize_coef × (prize_opp_remaining − prize_me_remaining)
        + hand_coef  × hand_me_count

  r_shaped(s,a,s') = r(s,a,s') + γ·φ(s') − φ(s)
  この形を守る限り最適方策は数学的に不変（ポリシーインバリアンス保証）。

features.py の global_feats インデックス:
  [7]  = prize_me_remaining  / 6.0  (低いほど自分有利)
  [8]  = prize_opp_remaining / 6.0  (高いほど自分有利)
  [11] = hand_me_count       / 12.0

サイド差の符号付き設計:
  φ_prize(s) = α × (prize_opp − prize_me)
  - 自分 KO 成功: prize_me↓  → φ↑ → 正の整形報酬 ✓
  - KO 被弾:      prize_opp↓ → φ↓ → 負の整形報酬 ✓
  絶対値差分 |prize_me − prize_opp| を使うと両方で差が増えてしまい区別不可。
"""
from __future__ import annotations
from dataclasses import dataclass

import torch

from .. import features as F
from ..agents.pointer_policy import collate, sample_action, env_action
from ..envs import PTCGGame
from .ppo_ptcg import PPOPTCGTrainer, Transition


@dataclass
class TransitionPBRS(Transition):
    """PBRS 用に min_count / max_count を追加した Transition。"""
    min_count: int = 1
    max_count: int = 1


def _phi(fo: F.FeaturizedObs, prize_coef: float, hand_coef: float) -> float:
    """ポテンシャル φ(s)。global_feats から直接読む。"""
    g = fo.global_feats
    prize_diff = float(g[8]) - float(g[7])  # prize_opp - prize_me (符号付き)
    hand_me = float(g[11])
    return prize_coef * prize_diff + hand_coef * hand_me


class PPOPTCGTrainerPBRS(PPOPTCGTrainer):
    """PBRS + ドロー枚数ボーナス付きトレーナ。

    cfg に以下を追加することで有効化（ppo_pbrs.yaml で設定）:
      pbrs_prize_coef:      サイド差のポテンシャル係数
      pbrs_hand_coef:       手札枚数のポテンシャル係数
      pbrs_draw_bonus_coef: maxCount まで引いた際のボーナス係数

    collect() / update() / fit() / save() / load_full() は全て親クラスを継承。
    """

    @torch.no_grad()
    def _play_one(self) -> tuple[list[TransitionPBRS], list[TransitionPBRS], int, int]:
        g = PTCGGame(self.deck)
        obs = g.reset()
        bufs: tuple[list[TransitionPBRS], list[TransitionPBRS]] = ([], [])
        steps = 0
        while not g.is_terminal() and steps < 20000:
            sel = obs.get("select")
            if sel is None:
                obs = g.step([]); steps += 1; continue
            p = g.acting_player
            fo = F.encode_observation(obs)
            b = collate([fo], self.device)
            logits, value = self.net(b)
            min_cnt = int(sel["minCount"]); max_cnt = int(sel["maxCount"])
            stop_index = F.stop_index_of(fo)
            chosen, lp = sample_action(logits[0], b.opt_mask[0], min_cnt, max_cnt,
                                       stop_index=stop_index)
            bufs[p].append(TransitionPBRS(
                fo=fo, chosen=chosen, logp=float(lp), value=float(value[0]),
                min_count=min_cnt, max_count=max_cnt,
            ))
            obs = g.step(env_action(chosen, stop_index)); steps += 1
        winner = g.winner()
        turns = int(g.current["turn"]) if g.current else 0
        g.finish()
        for p in (0, 1):
            r = 0.0 if winner < 0 else (1.0 if winner == p else -1.0)
            for t in bufs[p]:
                t.reward = 0.0
            if bufs[p]:
                bufs[p][-1].reward = r
        return bufs[0], bufs[1], winner, turns

    def _gae(self, traj: list[TransitionPBRS]) -> None:  # type: ignore[override]
        gamma = float(self.cfg["gamma"])
        lam = float(self.cfg["gae_lambda"])
        prize_coef = float(self.cfg.get("pbrs_prize_coef", 0.0))
        hand_coef = float(self.cfg.get("pbrs_hand_coef", 0.0))
        draw_coef = float(self.cfg.get("pbrs_draw_bonus_coef", 0.0))

        # Step 1: 整形報酬を t.reward に加算してから GAE を回す
        for i, t in enumerate(traj):
            # ドロー枚数ボーナス: maxCount まで引いた割合に比例
            if draw_coef > 0.0 and t.max_count > t.min_count:
                denom = t.max_count - t.min_count
                util = (len(t.chosen) - t.min_count) / denom
                t.reward += draw_coef * util

            # PBRS: γ·φ(s') − φ(s)
            if prize_coef > 0.0 or hand_coef > 0.0:
                phi_s = _phi(t.fo, prize_coef, hand_coef)
                phi_next = (
                    _phi(traj[i + 1].fo, prize_coef, hand_coef)
                    if i + 1 < len(traj)
                    else 0.0  # 終端: φ(terminal) = 0 (PBRS 慣例)
                )
                t.reward += gamma * phi_next - phi_s

        # Step 2: 標準 GAE（親クラスと同一ロジック）
        gae = 0.0
        for t in reversed(range(len(traj))):
            nv = 0.0 if t == len(traj) - 1 else traj[t + 1].value
            nonterminal = 0.0 if t == len(traj) - 1 else 1.0
            delta = traj[t].reward + gamma * nv * nonterminal - traj[t].value
            gae = delta + gamma * lam * nonterminal * gae
            traj[t].adv = gae
            traj[t].ret = gae + traj[t].value
