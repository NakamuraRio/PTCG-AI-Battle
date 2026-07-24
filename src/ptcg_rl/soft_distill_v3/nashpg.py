"""NashPG/R-NaD 風の均衡探索型セルフプレイ・トレーナ（v3 PPO互換）。

背景（docs/H8_自律検証要件.md §3 H8-B）:
  通常の自己対戦PPOは「今の相手に勝つ」方向へ動き続けるため方策が循環しやすく、
  凍結エクスプロイターに突かれる穴（高い exploitability）が残る。
  R-NaD (Perolat et al. 2022, arXiv:2206.15378) / NashPG (arXiv:2510.18183) は
  「定期的に凍結する参照方策 π_ref への正則化を加えたゲーム」を繰り返し解く
  （regularized Nash iteration）ことで自己対戦を近似ナッシュ均衡へ引き込む。

設計判断 — なぜ joint logprob ベースか:
  本スタックの行動は「count選択 × 候補集合の非復元選択」の合成
  （ppo.py sample_action / action_logprob_entropy）で、行動全体を1つの
  Categorical として列挙できない。そのため NeuRD/R-NaD 原典の「全行動 logit
  への更新」は素直に定義できず、PPO の比率計算に既に使っている合成
  log π(a|s) = log P(k) + Σ_j log P(option_j) を正則化の測度に採る:
    (a) 報酬正則化（主・R-NaD流）:
        r'_t = r_t − η·(log π(a_t|s_t) − log π_ref(a_t|s_t))
        を _apply_pbrs と同位置（GAE前の軌跡後処理）で適用する。
        log π は収集時に Transition へ保存済みの挙動方策 logp
        （収集方策＝現方策なので一致）、log π_ref は保存済み特徴の
        再フォワードで計算。差は ±nashpg_logdiff_clip でクリップし数値安定化。
    (b) KL損失（副・NashPG/MMD流）:
        既存 KL-BC アンカー（ppo.py update() の候補分布KL）と同型の項を
        π_ref 参照で追加する。
  π_ref は ref_update_steps 環境step毎に現方策の deepcopy で更新する。
  BCアンカーは併用可能だが、忘却抑制の役割は π_ref 正則化が引き継ぐため
  configs/nashpg_v1.yaml では弱め＋早期減衰を既定とする。
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

from ..utils.logging import get_logger
from .model import collate_v3, pool_opp_hand
from .ppo import _NEG, SoftPPOTrainer, TransitionV3, action_logprob_entropy

log = get_logger("nashpg")

_MODES = ("reward", "kl", "both")


class NashPGTrainer(SoftPPOTrainer):
    """SoftPPOTrainer に π_ref 正則化（報酬変換・KL損失）を追加する。

    追加設定（cfg・configs/nashpg_v1.yaml の nashpg 節）:
      nashpg_eta          : 報酬正則化係数 η（既定 0.2）
      ref_update_steps    : π_ref を現方策で置換する環境step間隔（既定 20000）
      nashpg_mode         : 'reward'（既定）| 'kl' | 'both'
      nashpg_kl_coef      : KL(π‖π_ref) 損失係数（'kl'/'both' 時のみ・既定 0.05）
      nashpg_logdiff_clip : log π − log π_ref のクリップ幅（既定 10.0）
    """

    def __init__(self, net, deck: list[int], cfg: dict) -> None:
        super().__init__(net, deck, cfg)
        self._eta = float(cfg.get("nashpg_eta", 0.2))
        self._ref_update_steps = int(cfg.get("ref_update_steps", 20000))
        self._mode = str(cfg.get("nashpg_mode", "reward"))
        if self._mode not in _MODES:
            raise ValueError(f"nashpg_mode は {_MODES} のいずれか: {self._mode!r}")
        self._nash_kl_coef = float(cfg.get("nashpg_kl_coef", 0.05))
        self._logdiff_clip = float(cfg.get("nashpg_logdiff_clip", 10.0))
        # π_ref: 初期は現方策（=初期化重み）のコピー。dropout はsuper側で0化済み。
        self._ref_net = self._make_ref()
        self._ref_last_step = self.global_step
        self._ref_updates = 0
        # 報酬正則化の統計（collect毎にリセットし平均をログ/TBへ）
        self._reg_sum = 0.0
        self._logdiff_sum = 0.0
        self._reg_n = 0
        log.info(
            "NashPG設定: mode=%s η=%.3f ref_update_steps=%d kl_ref係数=%.3f clip=±%.1f",
            self._mode, self._eta, self._ref_update_steps,
            self._nash_kl_coef, self._logdiff_clip,
        )

    # ---------------- π_ref 管理 ----------------
    def _make_ref(self):
        """現方策の凍結コピーを作る（勾配遮断＋eval）。"""
        ref = copy.deepcopy(self.net)
        for p in ref.parameters():
            p.requires_grad_(False)
        return ref.eval()

    def _maybe_update_ref(self) -> None:
        if self.global_step - self._ref_last_step < self._ref_update_steps:
            return
        self._ref_net = self._make_ref()
        self._ref_last_step = self.global_step
        self._ref_updates += 1
        log.info("[NashPG] π_ref更新 #%d (step=%d)", self._ref_updates, self.global_step)

    def resume_from(self, payload: dict) -> None:
        super().resume_from(payload)
        # resume直後の global_step ジャンプで即時 π_ref 更新が誤発火しないよう同期
        # （__init__ 時点で self.net = 再開重み → π_ref は既に同一なので更新不要）。
        self._ref_last_step = self.global_step

    # ---------------- (a) 報酬正則化: GAE前の軌跡後処理 ----------------
    @torch.no_grad()
    def _ref_logps(self, traj: list[TransitionV3]) -> list[float]:
        """π_ref の合成 log π_ref(a|s) を保存済み特徴の再フォワードで計算する。"""
        out: list[float] = []
        for s in range(0, len(traj), 512):
            chunk = traj[s:s + 512]
            batch = collate_v3([tr.sample for tr in chunk], self.device)
            cand_logits, count_logits, _ = self._ref_net(batch)
            for r, tr in enumerate(chunk):
                lp, _ = action_logprob_entropy(
                    cand_logits[r], count_logits[r], batch.candidate_mask[r],
                    tr.lo, tr.hi, tr.k, tr.chosen,
                )
                out.append(float(lp))
        return out

    @torch.no_grad()
    def _apply_pbrs(self, traj: list[TransitionV3]) -> None:
        """基底のPBRSに続けて R-NaD 報酬変換 r' = r − η(logπ − logπ_ref) を適用。

        collect() が GAE 直前に呼ぶ軌跡後処理フックをそのまま延長する
        （挿入位置は ppo.py _apply_pbrs と同型、という H8-B 要件どおり）。
        log π には収集時保存の挙動方策 logp を使う（収集方策＝現方策）。
        """
        super()._apply_pbrs(traj)
        if self._mode not in ("reward", "both") or self._eta <= 0.0 or not traj:
            return
        ref_lps = self._ref_logps(traj)
        c = self._logdiff_clip
        for tr, ref_lp in zip(traj, ref_lps):
            diff = float(np.clip(tr.logp - ref_lp, -c, c))
            tr.reward -= self._eta * diff
            self._reg_sum += self._eta * diff
            self._logdiff_sum += diff
            self._reg_n += 1

    def collect(self, n_games: int) -> tuple[list[TransitionV3], dict]:
        self._reg_sum = self._logdiff_sum = 0.0
        self._reg_n = 0
        data, stats = super().collect(n_games)
        if self._reg_n > 0:
            # nash_reg_mean = 平均 η·Δlogp（各stepの報酬から引いた量）。基底 fit() が
            # 数値statsを一括でTBへ流すので 5_その他/nash_reg_mean 等に自動記録される。
            stats["nash_reg_mean"] = self._reg_sum / self._reg_n
            stats["nash_logdiff_mean"] = self._logdiff_sum / self._reg_n
            log.info(
                "[NashPG] 報酬正則化: mean(η·Δlogp)=%.5f mean(Δlogp)=%.4f n=%d | π_ref更新%d回",
                stats["nash_reg_mean"], stats["nash_logdiff_mean"],
                self._reg_n, self._ref_updates,
            )
        stats["ref_updates"] = float(self._ref_updates)
        self._maybe_update_ref()
        return data, stats

    # ---------------- (b) KL損失: π_ref 参照の候補分布KL ----------------
    def update(self, data: list[TransitionV3]) -> dict:
        """SoftPPOTrainer.update の複製に KL(π‖π_ref) 項を挿入した版。

        既存 KL-BC アンカー（ppo.py:416-427）と同型・同位置で、参照分布だけを
        π_ref に替えた候補分布KLを 'kl'/'both' モード時に加算する。基底実装を
        呼び出しで再利用できない（minibatchループ内への挿入が必要な）ため、
        本体を写して1ブロックだけ足している。ppo.py 側を変更したら要追随。
        """
        self.net.train()  # GRUのcudnn backwardに必須（evaluate後の復帰も兼ねる）
        dev = self.device
        adv = torch.tensor([t.adv for t in data], device=dev)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ret = torch.tensor([t.ret for t in data], device=dev)
        old_lp = torch.tensor([t.logp for t in data], device=dev)
        idx = np.arange(len(data))
        mb = int(self.cfg["minibatch_size"]); clip = float(self.cfg["clip_eps"])
        use_kl = self._bc_net is not None and self._kl_coef > 0
        use_kl_ref = self._mode in ("kl", "both") and self._nash_kl_coef > 0
        # ウォームアップ中は特権Criticのみ学習し、方策(pg/ent/kl)は据え置く。
        warmup = self._warmup_left > 0
        agg = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "kl_bc": 0.0,
               "kl_ref": 0.0}
        nb = 0
        for _ in range(int(self.cfg["epochs"])):
            np.random.shuffle(idx)
            for s in range(0, len(idx), mb):
                sl = idx[s:s + mb]
                batch = collate_v3([data[i].sample for i in sl], dev)
                cand_logits, count_logits, _, state = self.net(
                    batch, return_state=True)
                # 特権Critic: state と相手手札を detach し、隠れ情報を方策表現へ
                # 逆伝播させない（推論時にActorが使えない情報で trunk を歪めない）。
                opp_pool = pool_opp_hand(self.net.card_emb, batch).detach()
                value = self.critic(state.detach(), opp_pool)
                lps, ents = [], []
                for r, i in enumerate(sl):
                    lp, ent = action_logprob_entropy(
                        cand_logits[r], count_logits[r], batch.candidate_mask[r],
                        data[i].lo, data[i].hi, data[i].k, data[i].chosen,
                    )
                    lps.append(lp); ents.append(ent)
                new_lp = torch.stack(lps)
                entropy = torch.stack(ents).mean()
                r_t = torch.exp(new_lp - old_lp[sl])
                a = adv[sl]
                pg = -torch.min(
                    r_t * a, torch.clamp(r_t, 1 - clip, 1 + clip) * a
                ).mean()
                vf = 0.5 * (ret[sl] - value).pow(2).mean()
                loss = float(self.cfg["vf_coef"]) * vf
                if not warmup:
                    loss = loss + pg - float(self.cfg["ent_coef"]) * entropy
                    if use_kl or use_kl_ref:
                        valid = batch.candidate_mask
                        log_p = F.log_softmax(
                            cand_logits.masked_fill(~valid, _NEG), -1)
                    if use_kl:
                        with torch.no_grad():
                            bc_logits, _, _ = self._bc_net(batch)
                        log_q = F.log_softmax(
                            bc_logits.masked_fill(~valid, _NEG), -1)
                        kl_bc = (log_p.exp() * (log_p - log_q)).masked_fill(
                            ~valid, 0.0).sum(-1).mean()
                        loss = loss + self._kl_coef * kl_bc
                        agg["kl_bc"] += float(kl_bc.detach())
                    if use_kl_ref:
                        # ここが NashPG/MMD 流の追加項（KL-BC と同型・参照のみ π_ref）
                        with torch.no_grad():
                            ref_logits, _, _ = self._ref_net(batch)
                        log_r = F.log_softmax(
                            ref_logits.masked_fill(~valid, _NEG), -1)
                        kl_ref = (log_p.exp() * (log_p - log_r)).masked_fill(
                            ~valid, 0.0).sum(-1).mean()
                        loss = loss + self._nash_kl_coef * kl_ref
                        agg["kl_ref"] += float(kl_ref.detach())
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.net.parameters()) + list(self.critic.parameters()),
                    float(self.cfg["max_grad_norm"]))
                self.opt.step()
                with torch.no_grad():
                    agg["kl"] += float((old_lp[sl] - new_lp).mean())
                agg["pg"] += float(pg.detach()); agg["vf"] += float(vf.detach())
                agg["ent"] += float(entropy.detach()); nb += 1
        if warmup:
            self._warmup_left -= 1
        self.updates += 1
        out = {k: v / max(nb, 1) for k, v in agg.items()}
        out["warmup"] = 1.0 if warmup else 0.0
        return out
