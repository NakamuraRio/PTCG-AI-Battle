"""マスク付きPPO自己対戦トレーナ（CleanRL風・自作・単一プロセス同期版）。

設計意図:
  - 不完全情報ゲームのため action masking を全工程で徹底（収集・更新の両方）。
  - GAEで優位推定、クリップ付き代理目的でPPO更新。
  - League と接続し、過去スナップショット相手との自己対戦で安定化（本ファイルは
    収集ループの骨格を提供。実対戦は env が2人対戦に対応した時点で拡張）。
依存は torch + 自作環境のみ。重量級RLライブラリには依存しない。
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn as nn

from ..agents.policy import MaskedActorCritic
from ..envs import make_env
from ..utils.logging import get_logger, TBLogger
from .league import League

log = get_logger("ppo")


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class RolloutBuffer:
    """1反復分の遷移を貯めるバッファ（観測・行動・マスク・報酬・価値・logp）。"""

    def __init__(self, steps: int, obs_dim: int, num_actions: int, device: str) -> None:
        self.obs = torch.zeros(steps, obs_dim, device=device)
        self.actions = torch.zeros(steps, dtype=torch.long, device=device)
        self.masks = torch.zeros(steps, num_actions, dtype=torch.bool, device=device)
        self.logps = torch.zeros(steps, device=device)
        self.values = torch.zeros(steps, device=device)
        self.rewards = torch.zeros(steps, device=device)
        self.dones = torch.zeros(steps, device=device)
        self.ptr = 0

    def add(self, obs, action, mask, logp, value, reward, done) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.masks[i] = mask
        self.logps[i] = logp
        self.values[i] = value
        self.rewards[i] = reward
        self.dones[i] = done
        self.ptr += 1


class PPOTrainer:
    def __init__(self, cfg, env_name: str = "dummy") -> None:
        self.cfg = cfg
        self.device = _resolve_device(cfg.get("device", "auto"))
        ek = dict(obs_dim=cfg.env.obs_dim, num_actions=cfg.env.num_actions)
        self.env = make_env(env_name, **ek)
        self.obs_dim = cfg.env.obs_dim
        self.num_actions = cfg.env.num_actions
        self.net = MaskedActorCritic(
            self.obs_dim, self.num_actions,
            cfg.policy.hidden_dim, cfg.policy.num_layers,
        ).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(cfg.ppo.lr))
        self.league = League(
            pool_size=cfg.get("league", {}).get("pool_size", 10),
            sampling=cfg.get("league", {}).get("opponent_sampling", "prioritized_quality"),
            seed=cfg.get("seed", 0),
        )
        self.tb = TBLogger(cfg.get("log", {}).get("dir", "runs"))
        self.global_step = 0

    def load_init(self, ckpt: str) -> None:
        """IL温め重み等で初期化。"""
        self.net.load_state_dict(torch.load(ckpt, map_location=self.device))
        log.info("loaded init weights <- %s", ckpt)

    # ---- ロールアウト収集 ----
    def _collect(self, steps: int) -> tuple[RolloutBuffer, torch.Tensor]:
        buf = RolloutBuffer(steps, self.obs_dim, self.num_actions, self.device)
        obs, info = self.env.reset()
        mask = info["action_mask"]
        for _ in range(steps):
            o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            m = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
            action, logp, value = self.net.act(o, m)
            nobs, reward, term, trunc, info = self.env.step(int(action.item()))
            done = float(term or trunc)
            buf.add(o.squeeze(0), action.squeeze(0), m.squeeze(0),
                    logp.squeeze(0), value.squeeze(0), float(reward), done)
            self.global_step += 1
            if term or trunc:
                obs, info = self.env.reset()
                mask = info["action_mask"]
            else:
                obs, mask = nobs, info["action_mask"]
        last_o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        last_m = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        with torch.no_grad():
            _, last_value = self.net(last_o, last_m)
        return buf, last_value.squeeze(0)

    # ---- GAE ----
    def _gae(self, buf: RolloutBuffer, last_value: torch.Tensor):
        gamma, lam = self.cfg.ppo.gamma, self.cfg.ppo.gae_lambda
        n = buf.ptr
        adv = torch.zeros(n, device=self.device)
        gae = torch.zeros((), device=self.device)
        for t in reversed(range(n)):
            next_value = last_value if t == n - 1 else buf.values[t + 1]
            next_nonterminal = 1.0 - buf.dones[t]
            delta = buf.rewards[t] + gamma * next_value * next_nonterminal - buf.values[t]
            gae = delta + gamma * lam * next_nonterminal * gae
            adv[t] = gae
        returns = adv + buf.values[:n]
        return adv, returns

    # ---- PPO更新 ----
    def _update(self, buf: RolloutBuffer, adv: torch.Tensor, returns: torch.Tensor) -> dict:
        n = buf.ptr
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        idx = np.arange(n)
        mb = int(self.cfg.ppo.minibatch_size)
        clip = float(self.cfg.ppo.clip_eps)
        stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0}
        nb = 0
        for _ in range(int(self.cfg.ppo.epochs)):
            np.random.shuffle(idx)
            for s in range(0, n, mb):
                b = idx[s:s + mb]
                new_logp, entropy, value = self.net.evaluate(
                    buf.obs[b], buf.actions[b], buf.masks[b])
                ratio = torch.exp(new_logp - buf.logps[b])
                a = adv[b]
                pg = -torch.min(ratio * a,
                                torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
                vf = 0.5 * (returns[b] - value).pow(2).mean()
                ent = entropy.mean()
                loss = (pg + float(self.cfg.ppo.vf_coef) * vf
                        - float(self.cfg.ppo.ent_coef) * ent)
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(),
                                         float(self.cfg.ppo.max_grad_norm))
                self.opt.step()
                stats["pg"] += pg.item(); stats["vf"] += vf.item(); stats["ent"] += ent.item()
                nb += 1
        return {k: v / max(nb, 1) for k, v in stats.items()}

    def train(self, total_steps: Optional[int] = None) -> None:
        total = int(total_steps or self.cfg.ppo.total_steps)
        rollout = int(self.cfg.ppo.rollout_len)
        save_dir = Path(self.cfg.get("log", {}).get("save_dir", "models"))
        snap_every = self.cfg.get("league", {}).get("snapshot_every", 20000)
        save_every = self.cfg.get("log", {}).get("save_every", 50000)
        last_snap = last_save = 0
        while self.global_step < total:
            buf, last_value = self._collect(rollout)
            adv, returns = self._gae(buf, last_value)
            stats = self._update(buf, adv, returns)
            mean_r = buf.rewards[:buf.ptr].mean().item()
            self.tb.log_scalar("train/mean_reward", mean_r, self.global_step)
            for k, v in stats.items():
                self.tb.log_scalar(f"loss/{k}", v, self.global_step)
            log.info("step %d  reward=%.3f  pg=%.4f vf=%.4f ent=%.4f",
                     self.global_step, mean_r, stats["pg"], stats["vf"], stats["ent"])
            if self.global_step - last_snap >= snap_every:
                self.league.add_snapshot(self.net.state_dict())
                last_snap = self.global_step
                log.info("league snapshot added (pool=%d)", len(self.league))
            if self.global_step - last_save >= save_every:
                save_dir.mkdir(parents=True, exist_ok=True)
                torch.save(self.net.state_dict(), save_dir / "policy_latest.pt")
                last_save = self.global_step
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), save_dir / "policy_latest.pt")
        self.tb.close()
        log.info("training done. saved -> %s", save_dir / "policy_latest.pt")
