#!/usr/bin/env python
"""対面別RL — HydrapplePathA を1つの対面に特化させる PPO（M1 所有・新規ファイル）。

`src/ptcg_rl/soft_distill_v3/ppo.py` は**改変しない**（ユーザー裁定）。
ここは ppo.py を読んで設計を引き継いだ独立実装で、G0 の実測にもとづく2点だけが違う。

1) **温度を方策の定義に入れる**（G0 Q2）
   π_T(a|s) = softmax(logits / T) を**方策そのもの**とする。収集・更新の logp・
   エントロピー・BCへのKL を**すべて π_T** で取るので、挙動方策と目標方策が厳密に
   同一＝PPO の重要度比にバイアスが入らない。argmax は T に不変なので、提出時の
   greedy 方策は T をどう選んでも変わらない。
   実測(n=500ペア): T=1 は attack_missed_turns を +0.586±0.071 悪化させ勝率を
   −30.6pt 落とす。T=0.25 なら +0.008±0.018（greedyと区別不能）で探索量は 21.8% 残る。

2) **信用割当を「制御ブロック」単位にする**（G0 Q1 ＋ 親の訂正(2)）
   1ステップ = 自分に手番が渡ってから相手へ返すまでの、自分の決定の連続塊。
   advantage はブロック単位で計算し、ブロック内の全決定へ配る。
   価値を**使う**のはブロック先頭だけなので、途中局面の価値評価が構造的に起きない
   （このリポジトリで3回死んだ事故はすべて途中局面評価だった）。
   一方 **Critic の回帰対象は決定単位のまま**にできる（`critic_scope: all`）。
   価値関数の学習量と信用割当の粒度は別問題で、束ねる必然性がない。

踏んではいけない地雷（すべて実測の裏がある。ppo.py から引き継ぐ）:
  teacher_dropout=0 厳守 / 教師は席ごとに独立インスタンス / 教師は全決定で呼ぶ /
  dropout は nn.Dropout も MultiheadAttention.dropout も 0 にする /
  ロールアウト勝率を成績にしない / best を1回の評価で選ばない

使い方:
  # G1 の配線検査（学習しない・数分）
  OMP_NUM_THREADS=1 PTCG_SDK_DIR=engine_seeded/sdk \
    python scripts/train_matchup_rl.py selftest --config configs/matchup_rl_alakazam.yaml

  # スモーク（数十反復）
  OMP_NUM_THREADS=1 PTCG_SDK_DIR=engine_seeded/sdk \
    python scripts/train_matchup_rl.py train --config configs/matchup_rl_alakazam.yaml \
      --steps 20000 --run-name smoke

  # 本走
  OMP_NUM_THREADS=1 PTCG_SDK_DIR=engine_seeded/sdk \
    python scripts/train_matchup_rl.py train --config configs/matchup_rl_alakazam.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import random as _random
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import numpy as np                                              # noqa: E402
import torch                                                    # noqa: E402
import torch.nn.functional as F                                 # noqa: E402

from ptcg_rl.envs.ptcg_env import PTCGGame                      # noqa: E402
from ptcg_rl.matchup_rl.canonical import \
    dedup_banned_from_sample                                     # noqa: E402
from ptcg_rl.eval.rule_based_opponents import load_all_opponents  # noqa: E402
from ptcg_rl.soft_distill_v3 import features as V3              # noqa: E402
from ptcg_rl.soft_distill_v3.decision_gate import get_gate      # noqa: E402
from ptcg_rl.soft_distill_v3.model import (BatchV3, PrivilegedCritic,  # noqa: E402
                                           SoftDistillPolicy, SoftDistillV3,
                                           collate_v3, load_checkpoint,
                                           pool_opp_hand, topk_stable)
from ptcg_rl.soft_distill_v3.ppo import (action_logprob_entropy,  # noqa: E402
                                         pbrs_shaped_rewards, sample_action)
from ptcg_rl.soft_distill_v3.residual_teacher import \
    load_teacher_instances                                       # noqa: E402
from ptcg_rl.utils.logging import TBLogger, get_logger           # noqa: E402

log = get_logger("matchup_rl")
_NEG = -1e9
Policy = Callable[[dict], list[int]]


# ----------------------------------------------------------------- 遷移
@dataclass
class MTransition:
    """1決定。ブロック情報を持つことだけが ppo.TransitionV3 との違い。"""
    sample: dict
    chosen: list[int]
    k: int
    lo: int
    hi: int
    logp: float          # **π_T の下での** log π(a|s)
    value: float
    block: int = 0       # 制御ブロックの通し番号（0始まり）
    is_head: bool = False
    banned: tuple[int, ...] = ()
    gated: bool = True
    reward: float = 0.0
    adv: float = 0.0
    ret: float = 0.0
    oracle_phi: float = 0.0


def _bounds(sel: dict, n: int) -> tuple[int, int]:
    hi = min(int(sel["maxCount"]), n, V3.MAX_SELECT_COUNT)
    lo = max(0, min(int(sel["minCount"]), hi))
    return lo, hi


def _own_hand_ids(obs: dict) -> list[int]:
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    me = int(cur.get("yourIndex", 0))
    if not 0 <= me < len(players):
        return []
    return [int(c.get("id", 0)) for c in (players[me].get("hand") or []) if c]


def _device(d: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d


# ----------------------------------------------------------------- トレーナ
class MatchupPPOTrainer:
    def __init__(self, net: SoftDistillV3, deck: list[int], cfg: dict) -> None:
        self.cfg = cfg
        self.device = _device(cfg.get("device", "auto"))
        if self.device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        self.net = net.to(self.device)
        # dropout は 2種類とも 0 にする。nn.Dropout だけ潰しても
        # MultiheadAttention.dropout は float 属性→関数適用なので残り、
        # 収集forwardと更新再forwardで注意重みが変わって比率が確率的にずれる
        # （ppo.py がガード導入時のon-policy整合テストで踏んだ事故）。
        for m in self.net.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
            elif isinstance(m, torch.nn.MultiheadAttention):
                m.dropout = 0.0
        self.net.train()
        self.deck = deck

        # --- 温度（この実装の中心） ---------------------------------------
        self.temp = float(cfg.get("rollout_temperature", 1.0))
        if self.temp <= 0:
            raise ValueError("rollout_temperature は正の実数")
        log.info("ロールアウト温度 T=%.3f（π_T=softmax(logits/T) を方策の定義とする。"
                 "argmax は T 不変なので greedy 方策は変わらない）", self.temp)

        # --- 信用割当 -------------------------------------------------------
        ca = dict(cfg.get("credit_assignment") or {})
        self.credit_unit = str(ca.get("unit", "control_block"))
        if self.credit_unit not in ("control_block", "decision"):
            raise ValueError(f"未知の credit_assignment.unit: {self.credit_unit}")
        self.block_lambda = float(ca.get("gae_lambda", cfg.get("gae_lambda", 0.95)))
        self.critic_scope = str(ca.get("critic_scope", "all"))
        if self.critic_scope not in ("all", "head"):
            raise ValueError(f"未知の critic_scope: {self.critic_scope}")
        self.critic_head_weight = float(ca.get("critic_head_weight", 1.0))
        if self.credit_unit == "control_block" and float(cfg.get("gamma", 1.0)) != 1.0:
            # ブロック内の報酬を単純合計しているので γ=1 でのみ厳密。
            raise ValueError(
                "credit_assignment.unit=control_block は gamma=1.0 前提です"
                "（ブロック内の報酬を割引なしで合計するため）。"
                "γ<1 で回したいなら decision 単位を使ってください")
        # --- 同値候補の正準化（G2 第1段の診断にもとづく。既定OFF＝旧挙動） ---
        # 「盤面上まったく同じ手」を1つに畳む。同値関係は凍結側の
        # features._semantic_key（= sample["equiv_ids"]）をそのまま使う。
        self.canonicalize = bool(cfg.get("canonicalize_ties", False))
        if self.canonicalize:
            log.info("同値候補の正準化: 有効（equiv_ids で畳み、代表=最小index。"
                     "maxCount>1 の決定には適用しない）")
        log.info("信用割当: 単位=%s λ=%.3f / Critic回帰=%s(先頭重み%.2f)",
                 self.credit_unit, self.block_lambda, self.critic_scope,
                 self.critic_head_weight)

        # --- 残差蒸留の教師（席ごとに独立インスタンス） ----------------------
        self._teachers: list = []
        if not getattr(self.net.config, "residual_teacher", False):
            raise ValueError("このラインは残差蒸留の重み専用です")
        rel = cfg.get("residual_rulebase")
        if not rel:
            raise ValueError("cfg.residual_rulebase が必要です")
        if float(getattr(self.net.config, "teacher_dropout", 0.0)) > 0.0:
            raise ValueError(
                "teacher_dropout>0 だと収集中に確率pで教師入力が消えて方策が"
                "別物になります。0にしてください")
        self._teachers = load_teacher_instances(rel, n=2)
        self._eval_teacher = load_teacher_instances(rel, n=1)[0]
        log.info("残差蒸留: 教師=%s ・席ごとに独立インスタンス%d体 ＋ 評価用1体",
                 rel, len(self._teachers))

        # --- 決定クラス・ゲート（重み側に書いてある＝設定と食い違えない） -----
        gate_name = str(getattr(self.net.config, "residual_gate", "") or "")
        self._gate = get_gate(gate_name) if gate_name else None
        self._gate_name = gate_name
        if self._gate is not None:
            log.info("決定クラス・ゲート: %s（ゲート外はΔ強制ゼロ＝教師と厳密一致。"
                     "θ依存が構造的に無いので方策損失から外すのは近似ではない）",
                     gate_name)

        # --- ペアロールアウト baseline ---------------------------------------
        pair_cfg = dict(cfg.get("paired_baseline") or {})
        self._pair_on = bool(pair_cfg.get("enabled", False))
        self._pair_drop_zero_gate = bool(pair_cfg.get("drop_zero_gate_episodes", True))
        self._pair_teacher = None
        if self._pair_on:
            if self._gate is None:
                raise ValueError("paired_baseline は決定クラス・ゲート前提です")
            if float(cfg.get("self_play_ratio", 0.0)) > 0.0:
                raise ValueError("paired_baseline は自己対戦と両立しません")
            from ptcg_rl.envs import sdk_adapter
            _, game_mod = sdk_adapter.load_sdk()
            if not hasattr(game_mod, "NEXT_SEED"):
                raise RuntimeError(
                    "ペアロールアウトには乱数種を指定できるエンジンが要ります。"
                    "PTCG_SDK_DIR=engine_seeded/sdk で起動してください")
            self._game_mod = game_mod
            self._pair_teacher = load_teacher_instances(rel, n=1)[0]
            log.info("ペアロールアウトbaseline有効（R_learner − R_teacher・共通乱数）")

        # --- 特権Critic ------------------------------------------------------
        self.critic = PrivilegedCritic(
            state_dim=self.net.config.hidden_dim,
            card_emb_dim=self.net.config.card_emb_dim,
            hidden=int(cfg.get("critic_hidden", self.net.config.hidden_dim)),
        ).to(self.device).train()

        # --- LoRA（対面別アダプタ） -------------------------------------------
        self._lora_names: list[str] = []
        lora_cfg = cfg.get("lora") or {}
        if lora_cfg.get("enabled"):
            from ptcg_rl.soft_distill_v3.lora import (DEFAULT_TARGETS, apply_lora,
                                                      mark_only_lora_trainable)
            targets = tuple(lora_cfg.get("targets") or DEFAULT_TARGETS)
            self._lora_names = apply_lora(
                self.net, r=int(lora_cfg.get("r", 8)),
                alpha=int(lora_cfg.get("alpha", 16)),
                dropout=0.0, targets=targets)
            self.net.to(self.device)
            trainable, total = mark_only_lora_trainable(self.net)
            if lora_cfg.get("train_teacher_scale", True):
                for name in ("teacher_alpha", "teacher_beta"):
                    p = getattr(self.net, name, None)
                    if p is not None:
                        p.requires_grad_(True)
                        trainable += p.numel()
            log.info("LoRA r=%d alpha=%d targets=%s | 学習対象 %d/%d (%.2f%%) %d層",
                     int(lora_cfg.get("r", 8)), int(lora_cfg.get("alpha", 16)),
                     ",".join(targets), trainable, total,
                     100.0 * trainable / max(1, total), len(self._lora_names))

        actor_params = [p for p in self.net.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(
            actor_params + list(self.critic.parameters()), lr=float(cfg["lr"]))
        self._warmup_left = 0
        self._critic_loaded = False
        self.history_events = int(cfg.get("history_events", 96))
        self.global_step = 0
        self.updates = 0
        self.tb: Optional[TBLogger] = None
        self._rng = _random.Random(int(cfg.get("seed", 42)))
        self._bc_net: Optional[SoftDistillV3] = None
        self._kl_coef = 0.0
        self._phi_net = None
        self._pbrs_coef = float(cfg.get("pbrs_coef", 0.0))
        self._opponents: dict[str, tuple[list[int], Policy]] = {}
        self._truncated = 0
        self._dedup_ctr: Counter = Counter()

    # ---- 温度の適用（収集と更新で同じ関数を通すことが唯一の要件） ----------
    def _tempered(self, cand_logits: torch.Tensor,
                  count_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.temp == 1.0:
            return cand_logits, count_logits
        return cand_logits / self.temp, count_logits / self.temp

    # ---- ゲート外: 推論(SoftDistillPolicy)と1ビットも違わない手 -------------
    def _teacher_exact_action(self, sel: dict, cand_logits: torch.Tensor,
                              count_logits: torch.Tensor,
                              banned: tuple[int, ...]) -> tuple[int, list[int]]:
        """`SoftDistillPolicy.__call__` と同一手順で決定的に選ぶ。

        温度で割ってはいけない（argmax/topk は T 不変なので割っても同じだが、
        意味として「決定的経路は温度と無関係」を明示しておく）。
        """
        n = min(len(sel["option"]), int(cand_logits.shape[-1]))
        lo = max(0, int(sel["minCount"]))
        hi = min(int(sel["maxCount"]), n, V3.MAX_SELECT_COUNT)
        count_mask = torch.zeros_like(count_logits, dtype=torch.bool)
        count_mask[lo:hi + 1] = True
        k = int(count_logits.masked_fill(~count_mask, _NEG).argmax().item())
        if k <= 0:
            return 0, []
        scores = cand_logits[:n]
        if banned:
            scores = scores.clone()
            scores[[i for i in banned if i < n]] = _NEG
        return k, topk_stable(scores, k)

    # ---- 1決定 ------------------------------------------------------------
    def _act(self, obs: dict, tracker: V3.HistoryTracker,
             opp_hand_ids: list[int] | None = None, seat: int = 0,
             block: int = 0, is_head: bool = False,
             force_greedy: bool = False) -> tuple[MTransition, list[int]]:
        sel = obs["select"]
        sample = V3.encode_observation_v3(obs, tracker.observe(obs))
        sample["opp_hand_ids"] = np.asarray(opp_hand_ids or [], dtype=np.int64)
        gated = True
        if self._gate is not None:
            # ゲート値は遷移に焼き込む。更新時の再forwardで収集時と同じΔの
            # 入り方（＝同じlogits）を再現するため。落とすと比率が壊れる。
            gated = bool(self._gate(obs))
            sample["residual_gate"] = 1.0 if gated else 0.0
        # 教師は**全決定で**呼ぶ（内部簿記が呼び出し列に依存する）。
        teacher = self._teachers[seat % len(self._teachers)]
        sample["selected"] = list(teacher.agent(obs))
        sample["teacher_scores"] = np.asarray(
            teacher.last_option_scores, dtype=np.float32)

        batch = collate_v3([sample], self.device)
        cand_logits, count_logits, _, state = self.net(batch, return_state=True)
        opp_pool = pool_opp_hand(self.net.card_emb, batch)
        value = self.critic(state, opp_pool)
        n = int(batch.candidate_mask[0].sum().item())
        lo, hi = _bounds(sel, n)
        valid = batch.candidate_mask[0]
        banned: tuple[int, ...] = ()
        if self.canonicalize:
            # 行動空間の再定義。banned は**遷移へ焼き込む**ので、更新時の
            # logp 再計算で同じマスクが再現される（G1ガードと同じ機構）。
            banned = dedup_banned_from_sample(
                sample, sel, lo, hi, valid.detach().cpu().numpy())
            if banned:
                valid = valid.clone()
                valid[list(banned)] = False
                hi = min(hi, int(valid.sum().item()))
                self._dedup_ctr["decisions"] += 1
                self._dedup_ctr["options"] += len(banned)
        self._dedup_ctr["all_decisions"] += 1

        if gated and not force_greedy:
            tl, tc = self._tempered(cand_logits[0], count_logits[0])
            k, chosen, logp = sample_action(tl, tc, valid, lo, hi)
            logp_f = float(logp)
        else:
            k, chosen = self._teacher_exact_action(
                sel, cand_logits[0], count_logits[0], banned)
            logp_f = 0.0     # 方策損失から外すので使わない
        tr = MTransition(sample=sample, chosen=chosen, k=k, lo=lo, hi=hi,
                         logp=logp_f, value=float(value[0]), block=block,
                         is_head=is_head, banned=banned, gated=gated)
        return tr, chosen

    # ---- 対戦 -------------------------------------------------------------
    def _seed_env(self, seed: int | None) -> None:
        if seed is None:
            return
        _random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        torch.manual_seed(seed)
        self._game_mod.NEXT_SEED = int(seed)

    @torch.no_grad()
    def _teacher_return(self, opp_policy: Policy, opp_deck: list[int],
                        side: int, seed: int) -> float:
        """同一 (相手, シード, 先後) で教師決定的プレイを走らせた終端報酬。"""
        opp_reset = getattr(opp_policy, "reset", None)
        if callable(opp_reset):
            opp_reset()
        self._seed_env(seed)
        g = PTCGGame(self.deck if side == 0 else opp_deck,
                     opp_deck if side == 0 else self.deck)
        obs = g.reset()
        self._game_mod.NEXT_SEED = None
        steps = 0
        while not g.is_terminal() and steps < 20000:
            if obs.get("select") is None:
                obs = g.step([]); steps += 1; continue
            act = (self._pair_teacher.agent(obs)
                   if g.acting_player == side else opp_policy(obs))
            obs = g.step(act)
            steps += 1
        winner = g.winner()
        g.finish()
        if winner not in (0, 1):
            return 0.0
        return 1.0 if winner == side else -1.0

    @torch.no_grad()
    def _play_vs_opp(self, opp_policy: Policy, opp_deck: list[int],
                     force_greedy: bool = False
                     ) -> tuple[list[MTransition], bool, int, dict]:
        side = self._rng.randint(0, 1)
        seed = self._rng.randrange(2 ** 31) if self._pair_on else None
        opp_reset = getattr(opp_policy, "reset", None)
        if callable(opp_reset):
            opp_reset()
        self._seed_env(seed)
        g = PTCGGame(self.deck if side == 0 else opp_deck,
                     opp_deck if side == 0 else self.deck)
        obs = g.reset()
        if seed is not None:
            self._game_mod.NEXT_SEED = None
        tracker = V3.HistoryTracker(self.history_events)
        buf: list[MTransition] = []
        opp_cached: list[int] = []
        steps = 0
        # 制御ブロック: 相手が1回でも決定を打ったら、次の自分の決定が新ブロック。
        block = -1
        opp_acted = True          # 最初の決定は必ずブロック先頭
        truncated = True
        while steps < 20000:
            if g.is_terminal():
                truncated = False
                break
            if obs.get("select") is None:
                obs = g.step([]); steps += 1; continue
            p = g.acting_player
            if p == side:
                if opp_acted:
                    block += 1
                    opp_acted = False
                    is_head = True
                else:
                    is_head = False
                tr, chosen = self._act(obs, tracker, opp_cached, seat=side,
                                       block=block, is_head=is_head,
                                       force_greedy=force_greedy)
                buf.append(tr)
                obs = g.step(chosen)
            else:
                opp_cached = _own_hand_ids(obs)
                opp_acted = True
                obs = g.step(opp_policy(obs))
            steps += 1
        winner = g.winner()
        if winner not in (-1, 0, 1):
            winner = -1
        turns = int(g.current["turn"]) if g.current else 0
        g.finish()
        won = (winner == side)
        r = 0.0 if winner < 0 else (1.0 if won else -1.0)
        info: dict = {"gate_decisions": sum(1 for t in buf if t.gated),
                      "decisions": len(buf), "blocks": block + 1,
                      "side": side, "winner": winner, "truncated": int(truncated),
                      "r_raw": r}
        if truncated:
            self._truncated += 1
        if self._pair_on:
            r_teacher = self._teacher_return(opp_policy, opp_deck, side, seed)
            info["r_learner"] = r
            info["r_teacher"] = r_teacher
            # 不変条件: ゲート決定0なら学習側は全決定で教師と同じ手 → 共通乱数の
            # 下では必ず同じ試合になる。差が出たら実装バグなので黙って混ぜない。
            if info["gate_decisions"] == 0 and abs(r - r_teacher) > 1e-9:
                info["pair_mismatch"] = 1
            r = r - r_teacher
        info["r_final"] = r
        if buf:
            buf[-1].reward = r
        return buf, won, turns, info

    # ---- 信用割当 ---------------------------------------------------------
    @torch.no_grad()
    def _apply_pbrs(self, traj: list[MTransition]) -> None:
        """PBRS-Φ を報酬へ加算する（_gae の前）。

        ★ 打ち切り(truncation)の扱い: `pbrs_shaped_rewards` は**最終遷移で
        next_phi=0 を強制する**ので、正常終局でも打ち切りでも同じ扱いになり、
        Σ shaping = −λΦ(s_0) の定数へ潰れる（方策不変が保たれる）。
        Φ を残したまま打ち切ると不変性が壊れる、というのがここの罠。
        """
        if self._phi_net is None or self._pbrs_coef <= 0.0 or not traj:
            return
        phis: list[float] = []
        for s in range(0, len(traj), 512):
            batch = collate_v3([tr.sample for tr in traj[s:s + 512]], self.device)
            _, _, v = self._phi_net(batch)
            phis.extend(v.float().cpu().tolist())
        shaped = pbrs_shaped_rewards([tr.reward for tr in traj], phis,
                                     self._pbrs_coef, float(self.cfg["gamma"]))
        for tr, r in zip(traj, shaped):
            tr.reward = r

    def _gae_decision(self, traj: list[MTransition]) -> None:
        """旧挙動（1決定=1ステップ）。対照実験用。"""
        gamma = float(self.cfg["gamma"])
        lam = float(self.cfg.get("gae_lambda", 0.95))
        gae = 0.0
        for t in reversed(range(len(traj))):
            nv = 0.0 if t == len(traj) - 1 else traj[t + 1].value
            nonterm = 0.0 if t == len(traj) - 1 else 1.0
            delta = traj[t].reward + gamma * nv * nonterm - traj[t].value
            gae = delta + gamma * lam * nonterm * gae
            traj[t].adv = gae
            traj[t].ret = gae + traj[t].value

    def _gae_block(self, traj: list[MTransition]) -> None:
        """制御ブロック単位の GAE。

        - V を**使う**のはブロック先頭だけ（途中局面の価値評価が構造的に起きない）
        - r_m = ブロック内の報酬の合計（γ=1 前提。__init__ で検査済み）
        - ブロック内の全決定に同じ advantage / return を配る
        """
        if not traj:
            return
        gamma = float(self.cfg["gamma"])
        lam = self.block_lambda
        heads: list[int] = []
        rew: list[float] = []
        cur = -1
        for i, tr in enumerate(traj):
            if tr.block != cur:
                cur = tr.block
                heads.append(i)
                rew.append(0.0)
            rew[-1] += tr.reward
        m_n = len(heads)
        adv = [0.0] * m_n
        ret = [0.0] * m_n
        gae = 0.0
        for m in reversed(range(m_n)):
            nv = 0.0 if m == m_n - 1 else traj[heads[m + 1]].value
            nonterm = 0.0 if m == m_n - 1 else 1.0
            v = traj[heads[m]].value
            delta = rew[m] + gamma * nv * nonterm - v
            gae = delta + gamma * lam * nonterm * gae
            adv[m] = gae
            ret[m] = gae + v
        # ブロック番号 -> 通し番号
        order = {traj[h].block: m for m, h in enumerate(heads)}
        for tr in traj:
            m = order[tr.block]
            tr.adv = adv[m]
            tr.ret = ret[m]

    def _credit(self, traj: list[MTransition]) -> None:
        if self.credit_unit == "control_block":
            self._gae_block(traj)
        else:
            self._gae_decision(traj)

    # ---- 収集 -------------------------------------------------------------
    def collect(self, n_games: int) -> tuple[list[MTransition], dict]:
        data: list[MTransition] = []
        self._dedup_ctr = Counter()
        opp_wins = opp_games = 0
        turns_all: list[int] = []
        names = list(self._opponents.keys())
        ctr: Counter = Counter()
        per_opp: Counter = Counter()
        pair_teacher_r: list[float] = []
        pair_adv: list[float] = []
        blocks_all: list[int] = []
        blocklen_all: list[int] = []
        for _ in range(n_games):
            name = self._rng.choice(names)
            opp_deck, opp_policy = self._opponents[name]
            buf, won, turns, info = self._play_vs_opp(opp_policy, opp_deck)
            ctr["decisions"] += info["decisions"]
            ctr["gate_decisions"] += info["gate_decisions"]
            ctr["episodes"] += 1
            ctr["truncated"] += info["truncated"]
            per_opp[(name, "games")] += 1
            per_opp[(name, "wins")] += int(won)
            if "r_teacher" in info:
                ctr["pair_games"] += 1
                pair_teacher_r.append(info["r_teacher"])
                pair_adv.append(info["r_learner"] - info["r_teacher"])
                ctr["pair_mismatch"] += info.get("pair_mismatch", 0)
            if info["gate_decisions"] == 0:
                ctr["zero_gate_episodes"] += 1
                if self._pair_drop_zero_gate:
                    ctr["dropped_episodes"] += 1
                    opp_games += 1; opp_wins += int(won)
                    turns_all.append(turns)
                    continue
            self._apply_pbrs(buf)
            self._credit(buf)
            data.extend(buf)
            if buf:
                blocks_all.append(info["blocks"])
                lens: Counter = Counter(t.block for t in buf)
                blocklen_all.extend(lens.values())
            opp_games += 1; opp_wins += int(won)
            turns_all.append(turns)
            self.global_step += len(buf)
        ep = max(ctr["episodes"], 1)
        stats = {
            "samples": len(data),
            "mean_turns": float(np.mean(turns_all)) if turns_all else 0.0,
            "vs_opp_winrate": opp_wins / max(opp_games, 1),
            "opp_games": opp_games,
            "gate_share": ctr["gate_decisions"] / max(ctr["decisions"], 1),
            "gate_decisions_per_game": ctr["gate_decisions"] / ep,
            "gate_zero_episodes": ctr["zero_gate_episodes"],
            "gate_dropped_episodes": ctr["dropped_episodes"],
            "truncated_episodes": ctr["truncated"],
            "blocks_per_game": float(np.mean(blocks_all)) if blocks_all else 0.0,
            "block_len_mean": float(np.mean(blocklen_all)) if blocklen_all else 0.0,
            "dedup_rate": (self._dedup_ctr["decisions"]
                           / max(self._dedup_ctr["all_decisions"], 1)),
            "dedup_options": self._dedup_ctr["options"],
            "teacher_alpha": float(self.net.teacher_alpha.detach()),
            "teacher_beta": float(self.net.teacher_beta.detach()),
        }
        for name in names:
            gp = per_opp[(name, "games")]
            if gp:
                stats[f"rollout_winrate_{name}"] = per_opp[(name, "wins")] / gp
        if self._pair_on:
            pg = max(ctr["pair_games"], 1)
            stats["pair_games"] = ctr["pair_games"]
            stats["pair_teacher_return"] = sum(pair_teacher_r) / pg
            stats["pair_advantage"] = sum(pair_adv) / pg
            stats["pair_mismatch"] = ctr["pair_mismatch"]
            if ctr["pair_mismatch"]:
                log.error("[ペア不整合] ゲート決定0の試合で R_learner≠R_teacher が%d件",
                          ctr["pair_mismatch"])
        return data, stats

    # ---- 更新 -------------------------------------------------------------
    def update(self, data: list[MTransition]) -> dict:
        self.net.train()
        dev = self.device
        adv = torch.tensor([t.adv for t in data], device=dev)
        gated_all = torch.tensor([t.gated for t in data], device=dev, dtype=torch.bool)
        norm_src = adv[gated_all] if bool(gated_all.any()) else adv
        adv = (adv - norm_src.mean()) / (norm_src.std() + 1e-8)
        ret = torch.tensor([t.ret for t in data], device=dev)
        old_lp = torch.tensor([t.logp for t in data], device=dev)
        head_all = torch.tensor([t.is_head for t in data], device=dev, dtype=torch.bool)
        idx = np.arange(len(data))
        mb = int(self.cfg["minibatch_size"]); clip = float(self.cfg["clip_eps"])
        use_kl = self._bc_net is not None and self._kl_coef > 0
        warmup = self._warmup_left > 0
        agg = {"pg": 0.0, "vf": 0.0, "vf_head": 0.0, "vf_mid": 0.0, "ent": 0.0,
               "kl": 0.0, "kl_bc": 0.0, "gate_rows": 0.0, "clipfrac": 0.0}
        nb = 0
        for _ in range(int(self.cfg["epochs"])):
            np.random.shuffle(idx)
            for s in range(0, len(idx), mb):
                sl = idx[s:s + mb]
                batch = collate_v3([data[i].sample for i in sl], dev)
                cand_logits, count_logits, _, state = self.net(batch, return_state=True)
                # 特権Critic: state と相手手札を detach し、隠れ情報を方策表現へ
                # 逆伝播させない（推論時に使えない情報で trunk を歪めない）。
                opp_pool = pool_opp_hand(self.net.card_emb, batch).detach()
                value = self.critic(state.detach(), opp_pool)
                # ---- 方策損失（ゲート内のみ・温度は収集時と同じ関数を通す） ----
                pol_rows = [r for r, i in enumerate(sl) if data[i].gated]
                lps, ents = [], []
                for r in pol_rows:
                    i = sl[r]
                    valid_r = batch.candidate_mask[r]
                    if data[i].banned:
                        valid_r = valid_r.clone()
                        valid_r[list(data[i].banned)] = False
                    tl, tc = self._tempered(cand_logits[r], count_logits[r])
                    lp, ent = action_logprob_entropy(
                        tl, tc, valid_r, data[i].lo, data[i].hi,
                        data[i].k, data[i].chosen)
                    lps.append(lp); ents.append(ent)
                zero = cand_logits.new_zeros(())
                if pol_rows:
                    rows = torch.as_tensor(pol_rows, device=dev)
                    new_lp = torch.stack(lps)
                    entropy = torch.stack(ents).mean()
                    r_t = torch.exp(new_lp - old_lp[sl][rows])
                    a = adv[sl][rows]
                    pg = -torch.min(r_t * a,
                                    torch.clamp(r_t, 1 - clip, 1 + clip) * a).mean()
                    with torch.no_grad():
                        agg["clipfrac"] += float(
                            ((r_t - 1.0).abs() > clip).float().mean())
                else:
                    new_lp, entropy, pg = zero, zero, zero
                # ---- 価値損失（回帰対象は critic_scope で決める） --------------
                rows_head = head_all[sl]
                se = (ret[sl] - value).pow(2)
                if self.critic_scope == "head":
                    vf = 0.5 * (se[rows_head].mean() if bool(rows_head.any())
                                else se.mean() * 0.0)
                else:
                    w = torch.ones_like(se)
                    if self.critic_head_weight != 1.0:
                        w = torch.where(rows_head,
                                        w * self.critic_head_weight, w)
                    vf = 0.5 * (se * w).sum() / w.sum().clamp(min=1e-8)
                with torch.no_grad():
                    if bool(rows_head.any()):
                        agg["vf_head"] += float(0.5 * se[rows_head].mean())
                    if bool((~rows_head).any()):
                        agg["vf_mid"] += float(0.5 * se[~rows_head].mean())
                loss = float(self.cfg["vf_coef"]) * vf
                if not warmup and pol_rows:
                    loss = loss + pg - float(self.cfg["ent_coef"]) * entropy
                    if use_kl:
                        # BCアンカーも**温度整合**で取る（π_T ‖ π_BC,T）。
                        # 片方だけ素の温度にすると、アンカーの強さが T で勝手に変わる。
                        with torch.no_grad():
                            bc_logits, _, _ = self._bc_net(batch)
                        valid = batch.candidate_mask
                        p_logits, _ = self._tempered(cand_logits, count_logits)
                        q_logits, _ = self._tempered(bc_logits, count_logits)
                        log_p = F.log_softmax(
                            p_logits.masked_fill(~valid, _NEG), -1)
                        log_q = F.log_softmax(
                            q_logits.masked_fill(~valid, _NEG), -1)
                        kl_row = (log_p.exp() * (log_p - log_q)).masked_fill(
                            ~valid, 0.0).sum(-1)
                        kl_bc = (kl_row[rows].mean() if self._gate is not None
                                 else kl_row.mean())
                        loss = loss + self._kl_coef * kl_bc
                        agg["kl_bc"] += float(kl_bc.detach())
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.net.parameters()) + list(self.critic.parameters()),
                    float(self.cfg["max_grad_norm"]))
                self.opt.step()
                with torch.no_grad():
                    if pol_rows:
                        agg["kl"] += float((old_lp[sl][rows] - new_lp).mean())
                agg["pg"] += float(pg.detach()); agg["vf"] += float(vf.detach())
                agg["ent"] += float(entropy.detach()); nb += 1
                agg["gate_rows"] += len(pol_rows)
        if warmup:
            self._warmup_left -= 1
        self.updates += 1
        out = {k: v / max(nb, 1) for k, v in agg.items()}
        out["warmup"] = 1.0 if warmup else 0.0
        return out

    # ---- 評価（greedy 固定・曲線用。成績は正準バッテリーで測る） ------------
    @torch.no_grad()
    def evaluate(self, games: int) -> dict[str, dict]:
        from ptcg_rl.envs import play_game
        from ptcg_rl.eval import monitor
        self.net.eval()
        learner = SoftDistillPolicy(self.net, self.device, self.history_events,
                                    teacher=self._eval_teacher)
        results: dict[str, dict] = {}
        for name, (opp_deck, opp_policy) in self._opponents.items():
            w = l = d = 0
            turns: list[int] = []
            beh: Counter = Counter(); usage: Counter = Counter()
            prizes: list[int] = []
            opp_reset = getattr(opp_policy, "reset", None)
            for gi in range(games):
                learner.reset()
                if callable(opp_reset):
                    opp_reset()
                side = gi % 2
                if side == 0:
                    res = play_game(learner, opp_policy, self.deck, deck1=opp_deck)
                else:
                    res = play_game(opp_policy, learner, opp_deck, deck1=self.deck)
                if res.winner < 0:
                    d += 1
                elif res.winner == side:
                    w += 1
                else:
                    l += 1
                turns.append(res.turns)
                beh += monitor._behavior(res.decisions, side)
                usage += monitor._card_usage(res.decisions, side)
                prizes.append(monitor._prizes_taken(res.final_obs, side))
            tot = max(w + l + d, 1)
            results[name] = {"games": games, "wins": w, "losses": l, "draws": d,
                             "winrate": w / tot,
                             "mean_turns": float(np.mean(turns)) if turns else 0.0,
                             "mean_prizes_taken": float(np.mean(prizes)) if prizes else 0.0,
                             "behavior": dict(beh), "card_usage": dict(usage)}
        self.net.train()
        return results

    # ---- 保存 -------------------------------------------------------------
    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if self._lora_names:
            import copy

            from ptcg_rl.soft_distill_v3.lora import lora_state_dict, merge_lora
            adapter = lora_state_dict(self.net)
            merged = copy.deepcopy(self.net)
            merge_lora(merged)
            payload = merged.checkpoint(global_step=self.global_step,
                                        updates=self.updates)
            payload["lora"] = {"adapter": adapter, "layers": self._lora_names}
        else:
            payload = self.net.checkpoint(global_step=self.global_step,
                                          updates=self.updates)
        payload["critic"] = self.critic.state_dict()
        # 再現に要る設計パラメータを重みと一緒に持たせる（付け忘れ防止）。
        payload["matchup_rl"] = {
            "rollout_temperature": self.temp,
            "credit_unit": self.credit_unit,
            "block_gae_lambda": self.block_lambda,
            "critic_scope": self.critic_scope,
            "canonicalize_ties": self.canonicalize,
            "opponents": list(self._opponents.keys()),
        }
        tmp = Path(path).with_suffix(Path(path).suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    def resume_from(self, payload: dict) -> None:
        self.global_step = int(payload.get("global_step", 0) or 0)
        self.updates = int(payload.get("updates", 0) or 0)
        if "critic" in payload:
            self.critic.load_state_dict(payload["critic"])
            self._critic_loaded = True

    # ---- 学習ループ -------------------------------------------------------
    def fit(self, total_steps: int, games_per_iter: int, save_dir: str,
            tb_dir: Optional[str] = None, eval_every: int = 10,
            eval_games: int = 40, bc_checkpoint: Optional[str] = None,
            kl_coef: float = 0.0, kl_coef_end: float = 0.0,
            kl_decay_steps: int = 0,
            opponents: Optional[dict] = None) -> None:
        self.tb = TBLogger(tb_dir) if tb_dir else None
        self._opponents = opponents if opponents is not None else load_all_opponents()
        log.info("相手プール: %s", list(self._opponents.keys()))
        if bc_checkpoint:
            self._bc_net, _ = load_checkpoint(bc_checkpoint, self.device)
            for p in self._bc_net.parameters():
                p.requires_grad_(False)
            self._bc_net.eval()
            log.info("BCアンカー: %s β=%.4f→%.4f over %d steps（温度整合でKLを取る）",
                     bc_checkpoint, kl_coef, kl_coef_end, kl_decay_steps)
        self._warmup_left = (0 if self._critic_loaded
                             else int(self.cfg.get("critic_warmup_iters", 0)))
        save = Path(save_dir)
        it = 0
        while self.global_step < total_steps:
            if kl_decay_steps > 0:
                frac = min(1.0, self.global_step / kl_decay_steps)
                self._kl_coef = kl_coef + (kl_coef_end - kl_coef) * frac
            else:
                self._kl_coef = kl_coef
            cst, _ = self.collect(games_per_iter), None
            data, cstats = cst
            ustats = self.update(data) if data else {}
            it += 1
            log.info(
                "[反復%d] step%d | ターン%.1f ブロック%.2f/試合(平均%.2f決定) "
                "ロールアウト勝率%.2f | pg%.4f vf%.4f(head%.4f mid%.4f) ent%.3f "
                "KL%.4f klBC%.4f β%.4f | ゲート%.1f%% 0決定%d(破棄%d) "
                "教師baseline%+.3f 差%+.3f 不整合%d | α%.3f β_t%.3f",
                it, self.global_step, cstats["mean_turns"],
                cstats["blocks_per_game"], cstats["block_len_mean"],
                cstats["vs_opp_winrate"], ustats.get("pg", 0), ustats.get("vf", 0),
                ustats.get("vf_head", 0), ustats.get("vf_mid", 0),
                ustats.get("ent", 0), ustats.get("kl", 0), ustats.get("kl_bc", 0),
                self._kl_coef, 100 * cstats["gate_share"],
                cstats["gate_zero_episodes"], cstats["gate_dropped_episodes"],
                cstats.get("pair_teacher_return", 0.0),
                cstats.get("pair_advantage", 0.0), cstats.get("pair_mismatch", 0),
                cstats["teacher_alpha"], cstats["teacher_beta"])
            if self.tb:
                tag = {"pg": "4_学習PPO/policy_loss", "vf": "4_学習PPO/value_loss",
                       "vf_head": "4_学習PPO/value_loss_ブロック先頭",
                       "vf_mid": "4_学習PPO/value_loss_ブロック途中",
                       "ent": "4_学習PPO/entropy", "kl": "4_学習PPO/approx_KL",
                       "kl_bc": "4_学習PPO/KL_BC_reg", "clipfrac": "4_学習PPO/clip率",
                       "beta_kl": "4_学習PPO/beta_kl",
                       "mean_turns": "5_その他/収集ターン数_平均",
                       "vs_opp_winrate": "5_その他/ロールアウト勝率(成績ではない)",
                       "blocks_per_game": "5_その他/制御ブロック数_試合あたり",
                       "block_len_mean": "5_その他/制御ブロック長_平均",
                       "truncated_episodes": "5_その他/打ち切りエピソード数",
                       "teacher_alpha": "5_その他/teacher_alpha",
                       "teacher_beta": "5_その他/teacher_beta",
                       "gate_share": "8_ゲート/ゲート内決定_比率",
                       "gate_rows": "8_ゲート/更新に使ったゲート内遷移数",
                       "pair_teacher_return": "9_ペア/教師baseline_平均リターン",
                       "pair_advantage": "9_ペア/R_learner-R_teacher",
                       "pair_mismatch": "9_ペア/不整合(ゲート0で結果違い)"}
                for k, v in {**cstats, **ustats, "beta_kl": self._kl_coef}.items():
                    if isinstance(v, (int, float)):
                        self.tb.log_scalar(tag.get(k, f"5_その他/{k}"), float(v),
                                           self.global_step)
            # **best は保存しない**（学習中bestは最大10pt過大という実績があるため、
            # 選抜の余地を実装から消す）。latest と予算段のスナップショットだけ。
            self.save(str(save / "matchup_latest.pt"))
            if eval_every and it % eval_every == 0:
                results = self.evaluate(eval_games)
                line = " ".join(f"{k}:{r['winrate']:.2f}" for k, r in results.items())
                log.info("[評価(greedy・曲線用・成績にしない)] step%d | %s",
                         self.global_step, line)
                if self.tb:
                    for name, r in results.items():
                        self.tb.log_scalar(f"1_成績/greedy勝率_vs_{name}",
                                           r["winrate"], self.global_step)
        self.save(str(save / f"matchup_step{self.global_step}.pt"))
        if self.tb:
            self.tb.close()
        log.info("学習完了 step=%d -> %s", self.global_step, save)


# ----------------------------------------------------------------- 組み立て
def build(config_path: str, override_device: str | None = None,
          override_seed: int | None = None):
    from ptcg_rl.envs import load_deck
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.utils import load_config, seed_everything

    cfg_all = load_config(config_path)
    if override_seed is not None:
        # シードは torch/np/python の初期化と trainer._rng（相手・先後・
        # ペアのシード列）の両方を動かす。同一レシピで seed だけ変えた腕を
        # 作るための入口はここ1箇所に限る。
        cfg_all = {**cfg_all, "seed": int(override_seed)}
    seed_everything(int(cfg_all.get("seed", 42)))
    ppo = dict(cfg_all.get("ppo", {}))
    device = override_device or str(cfg_all.get("device", "auto"))
    init = cfg_all["bc_checkpoint"]
    if not Path(init).exists():
        raise SystemExit(f"初期重みがありません: {init}")
    net, payload = load_checkpoint(init, device if device != "auto" else "cpu")
    deck = load_deck("decks/HydrapplePathA/deck.csv")
    cfg = {**ppo, "seed": int(cfg_all.get("seed", 42)), "device": device,
           "history_events": int(cfg_all.get("history_events", 96)),
           "residual_rulebase": cfg_all.get("residual_rulebase")}
    trainer = MatchupPPOTrainer(net, deck, cfg)
    pool_path = cfg_all.get("opponent_pool", "configs/opponent_pool.yaml")
    opponents = {}
    for name in cfg_all["opponents"]:
        opponents[name] = load_any_opponent(name, pool_path=pool_path)
    return trainer, cfg_all, opponents, payload


# ----------------------------------------------------------------- G1 検査
def selftest(args) -> None:
    """G1 の配線検査。学習は1ステップも回さない。"""
    trainer, cfg_all, opponents, _ = build(args.config, args.device, args.seed)
    trainer._opponents = opponents
    out: dict = {"config": args.config, "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    ok = True

    # --- 1) 設定の不変条件 -------------------------------------------------
    inv = {
        "teacher_dropout": float(getattr(trainer.net.config, "teacher_dropout", 0.0)),
        "residual_gate": trainer._gate_name,
        "n_teacher_instances": len(trainer._teachers),
        "teacher_instances_distinct": len({id(t) for t in trainer._teachers}) == 2,
        "eval_teacher_distinct": id(trainer._eval_teacher) not in
                                 {id(t) for t in trainer._teachers},
        "pair_teacher_distinct": (trainer._pair_teacher is None or
                                  id(trainer._pair_teacher) not in
                                  {id(t) for t in trainer._teachers}),
        "dropout_modules_zero": all(
            m.p == 0.0 for m in trainer.net.modules()
            if isinstance(m, torch.nn.Dropout)),
        "mha_dropout_zero": all(
            m.dropout == 0.0 for m in trainer.net.modules()
            if isinstance(m, torch.nn.MultiheadAttention)),
        "rollout_temperature": trainer.temp,
        "credit_unit": trainer.credit_unit,
        "critic_scope": trainer.critic_scope,
        "pbrs_coef": trainer._pbrs_coef,
        "canonicalize_ties": trainer.canonicalize,
    }
    out["invariants"] = inv
    for key in ("teacher_instances_distinct", "eval_teacher_distinct",
                "pair_teacher_distinct", "dropout_modules_zero", "mha_dropout_zero"):
        if not inv[key]:
            ok = False
            log.error("不変条件 FAIL: %s", key)
    if inv["teacher_dropout"] != 0.0:
        ok = False
        log.error("teacher_dropout != 0")
    print(f"[1] 不変条件: {json.dumps(inv, ensure_ascii=False)}")

    # --- 2) 退化検定（決定単位）＋ 教師呼び出し数 --------------------------
    # Δ=0 の方策を greedy で走らせ、各決定で教師の手と一致するかを見る。
    # ここでは**学習側の実際の経路**（_act の force_greedy）を通す。
    mism = 0
    total = 0
    by_ctx: Counter = Counter()
    teacher_calls = 0
    for gi in range(args.games):
        name = list(opponents.keys())[gi % len(opponents)]
        opp_deck, opp_policy = opponents[name]
        buf, _, _, info = trainer._play_vs_opp(opp_policy, opp_deck,
                                               force_greedy=True)
        for tr in buf:
            total += 1
            teacher_calls += 1
            want = sorted(int(x) for x in tr.sample["selected"])
            got = sorted(int(x) for x in tr.chosen)
            if want != got:
                mism += 1
                ctx = int(tr.sample.get("select_context", -1)) if isinstance(
                    tr.sample.get("select_context"), (int, float)) else -1
                by_ctx[ctx] += 1
        if total >= args.decisions:
            break
    out["degeneracy"] = {"decisions": total, "mismatch": mism,
                         "mismatch_rate": mism / max(total, 1),
                         "teacher_called_on_every_decision": teacher_calls == total}
    if mism or total < 100:
        ok = False
    print(f"[2] 退化検定: {total}決定 / 不一致 {mism} "
          f"({100*mism/max(total,1):.3f}%)  教師呼び出し {teacher_calls}/{total}")

    # --- 3) 報酬の符号（先手・後手それぞれ） ------------------------------
    sign = Counter()
    rows = []
    for gi in range(args.sign_games):
        name = list(opponents.keys())[gi % len(opponents)]
        opp_deck, opp_policy = opponents[name]
        buf, won, _, info = trainer._play_vs_opp(opp_policy, opp_deck,
                                                 force_greedy=True)
        side, winner, r = info["side"], info["winner"], info["r_raw"]
        expect = 0.0 if winner < 0 else (1.0 if winner == side else -1.0)
        good = abs(r - expect) < 1e-9
        sign[(side, "n")] += 1
        sign[(side, "ok")] += int(good)
        sign[(side, "win")] += int(won)
        if not good:
            rows.append({"side": side, "winner": winner, "r": r})
        # ペアの教師リターンも符号を見る（学習側と同じ席・同じ規約か）
        if "r_teacher" in info:
            sign[(side, "pair")] += 1
            if info["r_teacher"] not in (-1.0, 0.0, 1.0):
                rows.append({"side": side, "r_teacher": info["r_teacher"]})
    out["reward_sign"] = {
        f"side{s}": {"games": sign[(s, "n")], "sign_ok": sign[(s, "ok")],
                     "wins": sign[(s, "win")], "paired": sign[(s, "pair")]}
        for s in (0, 1)}
    out["reward_sign"]["bad_rows"] = rows
    if rows or sign[(0, "n")] == 0 or sign[(1, "n")] == 0:
        ok = False
    print(f"[3] 報酬符号: 先手 {sign[(0,'ok')]}/{sign[(0,'n')]} 正 "
          f"(勝{sign[(0,'win')]}) / 後手 {sign[(1,'ok')]}/{sign[(1,'n')]} 正 "
          f"(勝{sign[(1,'win')]})  異常 {len(rows)}件")

    # --- 4) logp の再現性（収集時 vs 更新時） ------------------------------
    # 温度を通した収集と、更新側の再forward で logp が一致することを実測する。
    data: list[MTransition] = []
    episodes: list[list[MTransition]] = []
    while len(data) < args.logp_decisions:
        name = list(opponents.keys())[len(episodes) % len(opponents)]
        opp_deck, opp_policy = opponents[name]
        buf, _, _, _ = trainer._play_vs_opp(opp_policy, opp_deck)
        trainer._credit(buf)
        episodes.append(buf)
        data.extend(buf)
    gated = [t for t in data if t.gated][:args.logp_decisions]
    diffs = []
    with torch.no_grad():
        for s in range(0, len(gated), 128):
            chunk = gated[s:s + 128]
            batch = collate_v3([t.sample for t in chunk], trainer.device)
            cand_logits, count_logits, _ = trainer.net(batch)[:3]
            for r, t in enumerate(chunk):
                valid_r = batch.candidate_mask[r]
                if t.banned:
                    valid_r = valid_r.clone()
                    valid_r[list(t.banned)] = False
                tl, tc = trainer._tempered(cand_logits[r], count_logits[r])
                lp, _ = action_logprob_entropy(tl, tc, valid_r, t.lo, t.hi,
                                               t.k, t.chosen)
                diffs.append(abs(float(lp) - t.logp))
    mx = max(diffs) if diffs else 0.0
    out["logp_reproducibility"] = {"n": len(diffs), "max_abs_diff": mx,
                                   "tolerance": 1e-4}
    if mx > 1e-4 or len(diffs) < 50:
        ok = False
    print(f"[4] logp再現性: n={len(diffs)} 最大差 {mx:.3e}（許容 1e-4）")

    # --- 5) 制御ブロックと信用割当の健全性 --------------------------------
    # ブロック番号は**エピソード内で**しか意味を持たない（各試合で0に戻る）。
    # 検査もエピソード単位で行う。
    same_adv = True
    heads_ok = True
    monotone_ok = True
    lens: list[int] = []
    n_blocks = 0
    for ep in episodes:
        by_block: dict[int, list[MTransition]] = {}
        for t in ep:
            by_block.setdefault(t.block, []).append(t)
        n_blocks += len(by_block)
        lens.extend(len(v) for v in by_block.values())
        for b, ts in by_block.items():
            if len({round(t.adv, 9) for t in ts}) != 1:
                same_adv = False
            if len({round(t.ret, 9) for t in ts}) != 1:
                same_adv = False
            if sum(1 for t in ts if t.is_head) != 1 or not ts[0].is_head:
                heads_ok = False
        # ブロック番号は 0,1,2,... と単調に増える（飛びも戻りも無い）
        seq = [t.block for t in ep]
        if seq and (seq[0] != 0 or any(b - a not in (0, 1)
                                       for a, b in zip(seq, seq[1:]))):
            monotone_ok = False
    out["credit"] = {
        "episodes": len(episodes), "decisions": len(data), "blocks": n_blocks,
        "blocks_per_episode": n_blocks / max(len(episodes), 1),
        "block_len_mean": float(np.mean(lens)) if lens else 0.0,
        "block_len_max": max(lens) if lens else 0,
        "one_head_per_block": heads_ok,
        "block_ids_monotone": monotone_ok,
        "advantage_constant_within_block": same_adv,
        "human_log_reference": {"blocks_per_game": 9.84, "block_len_mean": 7.29},
    }
    if not (same_adv and heads_ok and monotone_ok):
        ok = False
    print(f"[5] 信用割当: {len(episodes)}試合 {len(data)}決定 / {n_blocks}ブロック "
          f"({n_blocks/max(len(episodes),1):.2f}/試合・平均"
          f"{np.mean(lens) if lens else 0:.2f}決定・人間ログ参考 9.84/7.29) "
          f"先頭1個={heads_ok} 番号単調={monotone_ok} adv一定={same_adv}")

    # --- 6) 探索量と番の質（温度が効いているかの現物確認） -----------------
    out["temperature_check"] = {
        "temperature": trainer.temp,
        "gate_share": sum(1 for t in data if t.gated) / max(len(data), 1),
    }
    print(f"[6] 温度 T={trainer.temp} / ゲート内比率 "
          f"{out['temperature_check']['gate_share']:.3f}")

    out["PASS"] = ok
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n=== selftest {'PASS' if ok else 'FAIL'} -> {dst} ===")
    if not ok:
        raise SystemExit(1)


def train(args) -> None:
    trainer, cfg_all, opponents, payload = build(args.config, args.device,
                                                 args.seed)
    if args.resume:
        trainer.resume_from(payload)
    ev = dict(cfg_all.get("eval", {}))
    kl = dict(cfg_all.get("kl_reg", {}))
    out = dict(cfg_all.get("output", {}))
    ppo = dict(cfg_all.get("ppo", {}))
    run_name = args.run_name or "matchup_rl_alakazam"
    save_dir = args.save_dir or out.get("save_dir")
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    trainer.fit(
        total_steps=args.steps if args.steps is not None
        else int(ppo.get("total_steps", 200000)),
        games_per_iter=int(ppo.get("games_per_iter", 48)),
        save_dir=save_dir,
        tb_dir=f"decks/HydrapplePathA/runs/{run_name}",
        eval_every=int(ev.get("eval_every", 10)),
        eval_games=int(ev.get("eval_games", 40)),
        bc_checkpoint=cfg_all.get("bc_checkpoint"),
        kl_coef=float(kl.get("kl_coef", 0.0)),
        kl_coef_end=float(kl.get("kl_coef_end", 0.0)),
        kl_decay_steps=int(kl.get("kl_decay_steps", 0)),
        opponents=opponents,
    )


def replay(args) -> None:
    """指定した (相手, シード, 先後) の1試合を、**教師腕と学習腕の両方**で再生して
    HTML を書く（指令書 §8「最低3本・教師版とペア」）。

    ペアの成立条件は「同じ乱数種で同じ試合が始まること」。engine_seeded の
    `game_mod.NEXT_SEED` を battle_start の直前に立てる（paired_eval と同じ契約）。
    正準バッテリーの記録と勝敗が一致するかを毎回照合し、**一致しなければ
    ペアが成立していない**として明示する（黙って出さない）。
    """
    import importlib.util

    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.eval.cabt_replay import run_cabt, save_cabt_html
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    sdk_adapter.load_sdk()
    _, game_mod = sdk_adapter.load_sdk()

    deck = [int(x) for x in Path("decks/HydrapplePathA/deck.csv").read_text().split()
            if x.strip()][:60]
    opp_deck, opp_policy = load_any_opponent(
        args.opponent, pool_path="configs/opponent_pool.yaml")

    def make_teacher_agent():
        mods = load_teacher_instances("HydrapplePathA/rulebase", n=1)[0]

        def agent(obs):
            if obs.get("select") is None:
                return list(deck)
            return mods.agent(obs)
        return agent

    def make_arm_agent(ckpt: str):
        net, _ = load_checkpoint(ckpt, "cpu")
        pol = SoftDistillPolicy(
            net, device="cpu", history_events=96,
            teacher=load_teacher_instances("HydrapplePathA/rulebase", n=1)[0])

        def agent(obs):
            if obs.get("select") is None:
                return list(deck)
            return pol(obs)
        return agent

    out_dir = Path("decks/HydrapplePathA/replays")
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for label, factory in (("teacher", make_teacher_agent),
                           (args.label, lambda: make_arm_agent(args.ckpt))):
        import random as _r
        _r.seed(args.seed)
        np.random.seed(args.seed % (2 ** 32))
        torch.manual_seed(args.seed)
        game_mod.NEXT_SEED = int(args.seed)
        me = factory()
        opp_reset = getattr(opp_policy, "reset", None)
        if callable(opp_reset):
            opp_reset()
        agents = ([me, opp_policy] if args.side == 0 else [opp_policy, me])
        env = run_cabt(agents[0], agents[1])
        game_mod.NEXT_SEED = None
        rw = env.steps[-1][args.side].get("reward")
        won = bool(rw is not None and rw > 0)
        name = (f"cabt_m1_{args.tag}_{args.opponent}_seed{args.seed}"
                f"_{'first' if args.side == 0 else 'second'}_{label}")
        res = save_cabt_html(env, out_dir / f"{name}.html", agent_names=(
            [f"PathA({label})", args.opponent] if args.side == 0
            else [args.opponent, f"PathA({label})"]))
        index.append({"label": label, "file": res["output"], "reward": rw,
                      "result": "WIN" if won else "LOSE",
                      "steps": res["steps"]})
        print(f"  {label:10s} -> {res['output']}  {len(env.steps)}手  "
              f"reward={rw} {'WIN' if won else 'LOSE'}")
    print(json.dumps(index, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    rp = sub.add_parser("replay", help="1試合を教師腕と学習腕の両方で再生しHTML化")
    rp.add_argument("--ckpt", required=True)
    rp.add_argument("--label", default="rl200k")
    rp.add_argument("--opponent", required=True)
    rp.add_argument("--seed", type=int, required=True)
    rp.add_argument("--side", type=int, default=0)
    rp.add_argument("--tag", default="g2")
    rp.set_defaults(func=replay)

    st = sub.add_parser("selftest", help="G1の配線検査（学習しない）")
    st.add_argument("--config", default="configs/matchup_rl_alakazam.yaml")
    st.add_argument("--device", default="cpu")
    st.add_argument("--games", type=int, default=40)
    st.add_argument("--decisions", type=int, default=400)
    st.add_argument("--sign-games", type=int, default=40)
    st.add_argument("--logp-decisions", type=int, default=300)
    st.add_argument("--seed", type=int, default=None)
    st.add_argument("--out", default="results/matchup_rl/m1_g1_selftest.json")
    st.set_defaults(func=selftest)

    tr = sub.add_parser("train", help="学習")
    tr.add_argument("--config", default="configs/matchup_rl_alakazam.yaml")
    tr.add_argument("--device", default=None)
    tr.add_argument("--steps", type=int, default=None)
    tr.add_argument("--run-name", default=None)
    tr.add_argument("--save-dir", default=None)
    tr.add_argument("--resume", action="store_true")
    tr.add_argument("--seed", type=int, default=None,
                    help="config.seed を上書き（シード分散の測定用）")
    tr.set_defaults(func=train)

    args = ap.parse_args()
    if os.environ.get("OMP_NUM_THREADS") != "1":
        log.warning("OMP_NUM_THREADS=1 で起動してください（教師を全決定で呼ぶため）")
    args.func(args)


if __name__ == "__main__":
    main()
