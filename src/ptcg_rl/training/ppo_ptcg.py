"""PTCG実環境のPPO自己対戦トレーナ。

収集: 現方策で自己対戦（両プレイヤーとも同一ネット）。両者の決定を各自の
バッファに記録し、終端で reward_for(player) を全遷移に割当（ゼロ和）。
報酬はエピソード終端のみ（PBRS等の中間報酬は方針として避ける）。

更新: 選択肢上のポインタ方策に対するクリップ付きPPO。
  フェーズ4: β>0 かつ bc_checkpoint が設定されていると KL(π_θ||π_BC) を損失に加算。

対戦相手の多様化 (フェーズ3): PFSPLeague を fit() に渡すと
  自己対戦:PFSP対戦 = self_play_ratio:(1-self_play_ratio) の比率で
  ルールベース/スナップショット/ランダムとも対戦する。
"""
from __future__ import annotations
import random as _random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
import signal
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from .. import features as F
from ..agents.pointer_policy import (PointerActorCritic, collate, set_logprob_entropy,
                                      sample_action, env_action, NeuralPolicy,
                                      net_kwargs_of)
from ..envs import PTCGGame
from ..utils.logging import get_logger, TBLogger

log = get_logger("ppo_ptcg")

_NEG = -1e9   # 無効選択肢のマスク値


def _save_replay_vs_opponent(net, deck: list[int], path: str,
                              opp_name: Optional[str], device: str, keep: int) -> dict:
    """指定対戦相手（ルールベース or ミラー）との1戦リプレイを保存する。"""
    from ..eval import monitor
    if opp_name is None:
        return monitor.save_replay(net, deck, path, device=device, keep=keep)
    try:
        from ..eval.rule_based_opponents import load_opponent
        opp_deck, opp_policy = load_opponent(opp_name)
        return monitor.save_replay(net, deck, path, opponent_policy=opp_policy,
                                   opp_deck=opp_deck, device=device, keep=keep)
    except Exception:
        return monitor.save_replay(net, deck, path, device=device, keep=keep)


@dataclass
class Transition:
    fo: F.FeaturizedObs
    chosen: list[int]
    logp: float
    value: float
    reward: float = 0.0      # 終端で埋める（その手番側の勝敗）
    adv: float = 0.0
    ret: float = 0.0


def _device(d: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d


class PPOPTCGTrainer:
    def __init__(self, net: PointerActorCritic, deck: list[int], cfg: dict) -> None:
        self.cfg = cfg
        self.device = _device(cfg.get("device", "auto"))
        self.net = net.to(self.device)
        self.deck = deck
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(cfg["lr"]))
        self.tb: Optional[TBLogger] = None
        self.global_step = 0
        self.updates = 0
        # フェーズ3: PFSP リーグ（fit() から注入）
        self._pfsp = None
        # フェーズ4: BC 正則化
        self._bc_net: Optional[PointerActorCritic] = None
        self._kl_coef: float = 0.0
        # 非対称対戦の先後をランダム化するための RNG
        self._rng = _random.Random(cfg.get("seed", 42))

    # ---- 1ゲーム自己対戦して両プレイヤーの遷移を収集 ----
    @torch.no_grad()
    def _play_one(self) -> tuple[list[Transition], list[Transition], int, int]:
        """純粋自己対戦: 両プレイヤーに同じネットを使う。"""
        g = PTCGGame(self.deck)
        obs = g.reset()
        bufs: tuple[list[Transition], list[Transition]] = ([], [])
        steps = 0
        while not g.is_terminal() and steps < 20000:
            sel = obs.get("select")
            if sel is None:
                obs = g.step([]); steps += 1; continue
            p = g.acting_player
            fo = F.encode_observation(obs)
            b = collate([fo], self.device)
            logits, value = self.net(b)
            stop_index = F.stop_index_of(fo)
            chosen, lp = sample_action(logits[0], b.opt_mask[0],
                                       sel["minCount"], sel["maxCount"],
                                       stop_index=stop_index)
            bufs[p].append(Transition(fo=fo, chosen=chosen, logp=float(lp),
                                      value=float(value[0])))
            obs = g.step(env_action(chosen, stop_index)); steps += 1
        winner = g.winner()
        if winner not in (-1, 0, 1):  # タイムアウト等の想定外値 → 引き分け扱い
            winner = -1
        turns = int(g.current["turn"]) if g.current else 0
        g.finish()
        for p in (0, 1):
            r = 0.0 if winner < 0 else (1.0 if winner == p else -1.0)
            for t in bufs[p]:
                t.reward = 0.0
            if bufs[p]:
                bufs[p][-1].reward = r
        return bufs[0], bufs[1], winner, turns

    # ---- フェーズ3: 学習者 vs 外部方策の非対称対戦 ----
    @torch.no_grad()
    def _play_one_vs_opp(
        self,
        opp_policy: Callable[[dict], list[int]],
        opp_deck: list[int],
    ) -> tuple[list[Transition], bool, int]:
        """学習者(net)と外部方策が対戦。学習者のトランジションのみ返す。

        先後をランダムに割り当てることで、先攻/後攻バイアスを除去する。

        Returns:
            (learner_transitions, learner_won, turns)
        """
        learner_side = self._rng.randint(0, 1)
        deck0 = self.deck if learner_side == 0 else opp_deck
        deck1 = opp_deck if learner_side == 0 else self.deck
        g = PTCGGame(deck0, deck1)
        obs = g.reset()
        learner_buf: list[Transition] = []
        steps = 0
        while not g.is_terminal() and steps < 20000:
            sel = obs.get("select")
            if sel is None:
                obs = g.step([]); steps += 1; continue
            p = g.acting_player
            if p == learner_side:
                fo = F.encode_observation(obs)
                b = collate([fo], self.device)
                logits, value = self.net(b)
                stop_index = F.stop_index_of(fo)
                chosen, lp = sample_action(logits[0], b.opt_mask[0],
                                           sel["minCount"], sel["maxCount"],
                                           stop_index=stop_index)
                learner_buf.append(Transition(fo=fo, chosen=chosen, logp=float(lp),
                                              value=float(value[0])))
                chosen = env_action(chosen, stop_index)
            else:
                chosen = opp_policy(obs)
            obs = g.step(chosen)
            steps += 1
        winner = g.winner()
        if winner not in (-1, 0, 1):  # タイムアウト等の想定外値 → 引き分け扱い
            winner = -1
        turns = int(g.current["turn"]) if g.current else 0
        g.finish()
        learner_won = (winner == learner_side)
        r = 0.0 if winner < 0 else (1.0 if learner_won else -1.0)
        for t in learner_buf:
            t.reward = 0.0
        if learner_buf:
            learner_buf[-1].reward = r
        return learner_buf, learner_won, turns

    # ---- 1プレイヤーの軌跡にGAE適用（終端報酬・γ） ----
    def _gae(self, traj: list[Transition]) -> None:
        gamma = float(self.cfg["gamma"]); lam = float(self.cfg["gae_lambda"])
        gae = 0.0
        for t in reversed(range(len(traj))):
            nv = 0.0 if t == len(traj) - 1 else traj[t + 1].value
            nonterminal = 0.0 if t == len(traj) - 1 else 1.0
            delta = traj[t].reward + gamma * nv * nonterminal - traj[t].value
            gae = delta + gamma * lam * nonterminal * gae
            traj[t].adv = gae
            traj[t].ret = gae + traj[t].value

    def collect(self, n_games: int) -> tuple[list[Transition], dict]:
        """n_games 回のゲームを収集して遷移リストと統計を返す。

        PFSPLeague が注入されている場合は self_play_ratio に従って
        自己対戦と PFSP 対戦を混合する。
        """
        data: list[Transition] = []
        wins = {-1: 0, 0: 0, 1: 0}; turns_all = []; types: dict[int, int] = {}
        for _ in range(n_games):
            use_pfsp = (
                self._pfsp is not None
                and len(self._pfsp) > 0
                and not self._pfsp.should_self_play()
            )
            if use_pfsp:
                opp = self._pfsp.sample()
                if opp is not None:
                    try:
                        opp_policy, opp_deck = self._pfsp.resolve_policy(opp)
                    except Exception:
                        opp_policy = None
                    if opp_policy is not None:
                        learner_buf, learner_won, turns = self._play_one_vs_opp(
                            opp_policy, opp_deck or self.deck)
                        self._pfsp.update_result(opp.name, learner_won)
                        self._gae(learner_buf)
                        for t in learner_buf:
                            for c in t.chosen:
                                ot = int(t.fo.option_type_ids[c])
                                types[ot] = types.get(ot, 0) + 1
                        data.extend(learner_buf)
                        wins[0 if learner_won else 1] += 1
                        turns_all.append(turns)
                        self.global_step += len(learner_buf)
                        continue
            # 自己対戦（デフォルトまたはPFSP失敗時のフォールバック）
            b0, b1, winner, turns = self._play_one()
            self._gae(b0); self._gae(b1)
            for tr in (b0, b1):
                for t in tr:
                    for c in t.chosen:
                        ot = int(t.fo.option_type_ids[c])
                        types[ot] = types.get(ot, 0) + 1
                data.extend(tr)
            wins[winner] += 1; turns_all.append(turns)
            self.global_step += len(b0) + len(b1)
        stats = {"win_p0": wins[0], "win_p1": wins[1], "draw": wins[-1],
                 "mean_turns": float(np.mean(turns_all)) if turns_all else 0.0,
                 "samples": len(data), "type_hist": types}
        return data, stats

    def update(self, data: list[Transition]) -> dict:
        """PPO 更新（フェーズ4: _bc_net / _kl_coef が設定されていると KL 正則化も実施）。"""
        dev = self.device
        adv = torch.tensor([t.adv for t in data], device=dev)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ret = torch.tensor([t.ret for t in data], device=dev)
        old_lp = torch.tensor([t.logp for t in data], device=dev)
        idx = np.arange(len(data))
        mb = int(self.cfg["minibatch_size"]); clip = float(self.cfg["clip_eps"])
        use_kl_reg = (self._bc_net is not None and self._kl_coef > 0)
        agg: dict = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0}
        if use_kl_reg:
            agg["kl_bc"] = 0.0
        nb = 0
        for _ in range(int(self.cfg["epochs"])):
            np.random.shuffle(idx)
            for s in range(0, len(idx), mb):
                sl = idx[s:s + mb]
                b = collate([data[i].fo for i in sl], dev)
                logits, value = self.net(b)
                lps = []; ents = []
                for r, i in enumerate(sl):
                    lp, ent = set_logprob_entropy(logits[r], b.opt_mask[r], data[i].chosen)
                    lps.append(lp); ents.append(ent)
                new_lp = torch.stack(lps); entropy = torch.stack(ents).mean()
                ratio = torch.exp(new_lp - old_lp[sl])
                a = adv[sl]
                pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
                vf = 0.5 * (ret[sl] - value).pow(2).mean()
                loss = pg + float(self.cfg["vf_coef"]) * vf - float(self.cfg["ent_coef"]) * entropy
                # フェーズ4: KL(π_θ || π_BC) 正則化
                if use_kl_reg:
                    with torch.no_grad():
                        logits_bc, _ = self._bc_net(b)
                    valid = b.opt_mask
                    # π_θ のロジット（PointerActorCritic が既に無効選択肢を -inf にしている）
                    log_p = Fnn.log_softmax(logits, -1)
                    log_q = Fnn.log_softmax(logits_bc.masked_fill(~valid, _NEG), -1)
                    p_prob = log_p.exp()
                    # KL(π_θ || π_BC) = Σ π_θ * (log π_θ - log π_BC)、padding位置は0
                    kl_bc = (p_prob * (log_p - log_q)).masked_fill(~valid, 0.0).sum(-1).mean()
                    loss = loss + self._kl_coef * kl_bc
                    agg["kl_bc"] += float(kl_bc.detach())
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), float(self.cfg["max_grad_norm"]))
                self.opt.step()
                with torch.no_grad():
                    agg["kl"] += float((old_lp[sl] - new_lp).mean())
                agg["pg"] += float(pg.detach()); agg["vf"] += float(vf.detach())
                agg["ent"] += float(entropy.detach()); nb += 1
        self.updates += 1
        return {k: v / max(nb, 1) for k, v in agg.items()}

    def save(self, path: str) -> None:
        """推論/初期化(--init)/提出用に重みのみ保存。"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path)

    def save_full(self, path: str) -> None:
        """完全再開(--resume)用: 重み + optimizer + 進捗を保存。"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": self.net.state_dict(), "opt": self.opt.state_dict(),
                    "global_step": self.global_step, "updates": self.updates}, path)

    def load_full(self, path: str) -> None:
        """save_full のチェックポイントから完全復元（学習を途切れず継続）。"""
        ck = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ck["net"])
        self.opt.load_state_dict(ck["opt"])
        self.global_step = int(ck.get("global_step", 0))
        self.updates = int(ck.get("updates", 0))

    def fit(  # noqa: PLR0912, PLR0915
        self,
        total_steps: int,
        games_per_iter: int = 16,
        log_dir: str = "runs/exp",
        save_dir: str = "models/exp",
        replay_dir: Optional[str] = None,
        eval_every: int = 5,
        eval_games: int = 40,
        replay_keep: int = 8,
        # ---- フェーズ2 / フェーズ4: BC KL 正則化 ----
        bc_checkpoint: Optional[str] = None,
        kl_coef: float = 0.0,
        kl_coef_end: float = 0.0,
        kl_decay_steps: int = 0,
        # ---- フェーズ3: PFSP ----
        pfsp_league=None,
        pfsp_snapshot_every: int = 20000,
    ) -> None:
        """自己対戦PPOの本ループ。

        Args:
            bc_checkpoint:   フェーズ2/4 用 BC チェックポイントパス。
                             指定すると KL(π_t||π_BC) をログに記録し、
                             kl_coef > 0 の場合は損失項として加算する。
            kl_coef:         KL 正則化の初期強度 β。0 で無効。
            kl_coef_end:     linear_decay モード時の最終 β。
            kl_decay_steps:  β を kl_coef → kl_coef_end へ線形減衰させるステップ数。
                             0 で constant（減衰なし）。
            pfsp_league:     フェーズ3 用 PFSPLeague インスタンス。None で純粋自己対戦。
            pfsp_snapshot_every: pfsp_league にスナップショットを追加する間隔（ステップ数）。
        """
        from ..eval import monitor
        from ..eval.rating import RatingTracker

        self.tb = TBLogger(log_dir)
        rating = RatingTracker()
        replay_dir = replay_dir or str(Path(log_dir) / "replays")
        save_dir_p = Path(save_dir)
        t0 = time.time()
        _stop = False

        # ---- フェーズ3: PFSP セットアップ ----
        self._pfsp = pfsp_league
        last_snap = self.global_step

        # ---- フェーズ2/4: BC ネットのロード ----
        if bc_checkpoint:
            try:
                bc_state = torch.load(bc_checkpoint, map_location=self.device)
                if isinstance(bc_state, dict) and "net" in bc_state:
                    bc_state = bc_state["net"]
                # メイン net と同一アーキで構築しないと state_dict をロードできない
                bc_net = PointerActorCritic(**net_kwargs_of(self.net)).to(self.device)
                bc_net.load_state_dict(bc_state)
                bc_net.eval()
                self._bc_net = bc_net
                log.info("BC ネット読込完了: %s", bc_checkpoint)
            except Exception as e:
                log.warning("BC チェックポイント読込失敗 → KL ログ/正則化は無効: %s", e)

        def _current_kl_coef() -> float:
            if kl_decay_steps <= 0 or self._bc_net is None:
                return kl_coef
            t = min(self.global_step / kl_decay_steps, 1.0)
            return kl_coef * (1 - t) + kl_coef_end * t

        def _handle_stop(sig, frame):
            nonlocal _stop
            _stop = True
            log.info("停止シグナル受信（sig=%d）。現在のイテレーション完了後に保存して終了します...", sig)

        _prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop)
        _prev_sigint = signal.signal(signal.SIGINT, _handle_stop)
        log.info(
            "学習ログの凡例:\n"
            "  [反復] step=累計ステップ(=方策が下した決定数) / 更新=PPO更新の回数\n"
            "         ターン=収集試合の平均ターン数\n"
            "         方策損失(policy_loss)=方策をどれだけ改善したか(0付近で安定)\n"
            "         価値損失(value_loss)=勝敗予測V(s)の誤差(小さいほど予測が当たる)\n"
            "         エントロピー(entropy)=行動のばらつき(高=探索的, 学習が進むと低下)\n"
            "         KL(approx_KL)=更新前後の方策の変化量(大きすぎ=更新が荒い兆候)\n"
            "  [評価] 勝率=対ルールベース4種の平均勝率 / μ=TrueSkill推定スキル(初期600)\n"
            "         サイド取得=平均で取れたサイド枚数(6で勝ち) / 平均ターン=試合長\n"
            "  ※カード使用回数・行動タイプの内訳は TensorBoard(port6006) で確認\n"
            "  Ctrl-C / SIGTERM で現在イテレーション完了後にグレースフル停止します")
        try:
            while self.global_step < total_steps and not _stop:
                # β スケジュール更新（フェーズ4）
                self._kl_coef = _current_kl_coef()

                # PFSP スナップショット追加（フェーズ3）
                if (self._pfsp is not None
                        and self.global_step - last_snap >= pfsp_snapshot_every
                        and self.global_step > 0):
                    self._pfsp.add_snapshot(self.net.state_dict(), self.deck)
                    last_snap = self.global_step
                    log.info("PFSP スナップショット追加 (プール=%d)", len(self._pfsp))

                data, st = self.collect(games_per_iter)
                losses = self.update(data)
                gs = self.global_step

                # 4_学習PPO
                self.tb.log_scalar("4_学習PPO/policy_loss", losses["pg"], gs)
                self.tb.log_scalar("4_学習PPO/value_loss", losses["vf"], gs)
                self.tb.log_scalar("4_学習PPO/entropy", losses["ent"], gs)
                self.tb.log_scalar("4_学習PPO/approx_KL", losses["kl"], gs)
                if "kl_bc" in losses:
                    self.tb.log_scalar("4_学習PPO/KL_BC_reg", losses["kl_bc"], gs)
                if self._bc_net is not None:
                    self.tb.log_scalar("4_学習PPO/beta_kl", self._kl_coef, gs)

                # 5_その他
                self.tb.log_scalar("5_その他/自己対戦_先攻勝率",
                                   st["win_p0"] / max(games_per_iter, 1), gs)
                self.tb.log_scalar("5_その他/収集ターン数_平均", st["mean_turns"], gs)
                self.tb.log_scalar("5_その他/収集サンプル数", st["samples"], gs)
                self.tb.log_scalar("5_その他/steps_per_sec",
                                   gs / max(time.time() - t0, 1e-6), gs)

                log.info("[反復] step %d 更新%d | ターン%.1f "
                         "方策損失%.4f 価値損失%.4f エントロピー%.3f KL%.4f",
                         gs, self.updates, st["mean_turns"], losses["pg"], losses["vf"],
                         losses["ent"], losses["kl"])

                if self.updates % eval_every == 0:
                    # 全対戦相手（ルールベース4種）と対戦評価
                    opp_results = monitor.evaluate_all_opponents(
                        self.net, self.deck,
                        games_per_opp=max(eval_games // 4, 10),
                        device=self.device,
                    )
                    valid = {k: v for k, v in opp_results.items() if "error" not in v}
                    mean_wr = (sum(v["winrate"] for v in valid.values()) / len(valid)
                               if valid else 0.0)
                    rating.update("agent", "opponents",
                                  1 if mean_wr > 0.5 else (-1 if mean_wr < 0.5 else 0))
                    mu = rating.mu("agent")

                    # 1_成績: 個別対戦相手の勝率 + 平均（フェーズ2: 個別ログは既存）
                    self.tb.log_scalar("1_成績/勝率(平均_vs_ルールベース4種)", mean_wr, gs)
                    self.tb.log_scalar("1_成績/TrueSkill μ", mu, gs)
                    for opp_name, res in opp_results.items():
                        if "error" not in res:
                            self.tb.log_scalar(
                                f"1_成績/勝率_vs_{opp_name}", res["winrate"], gs)

                    if valid:
                        mean_prizes = sum(v["mean_prizes_taken"] for v in valid.values()) / len(valid)
                        mean_turns = sum(v["mean_turns"] for v in valid.values()) / len(valid)
                        self.tb.log_scalar("1_成績/サイド取得数_平均", mean_prizes, gs)
                        self.tb.log_scalar("1_成績/試合ターン数_平均", mean_turns, gs)

                    # フェーズ2: KL(π_t || π_BC) ログ（BC チェックポイントが存在する場合のみ）
                    if self._bc_net is not None and len(data) > 0:
                        sample_size = min(256, len(data))
                        sample_idx = self._rng.sample(range(len(data)), sample_size)
                        b_kl = collate([data[i].fo for i in sample_idx], self.device)
                        with torch.no_grad():
                            logits_curr, _ = self.net(b_kl)
                            logits_bc, _ = self._bc_net(b_kl)
                        valid_mask = b_kl.opt_mask
                        log_p_kl = Fnn.log_softmax(logits_curr, -1)
                        log_q_kl = Fnn.log_softmax(logits_bc.masked_fill(~valid_mask, _NEG), -1)
                        p_kl = log_p_kl.exp()
                        kl_bc_val = float(
                            (p_kl * (log_p_kl - log_q_kl))
                            .masked_fill(~valid_mask, 0.0).sum(-1).mean()
                        )
                        self.tb.log_scalar("4_学習PPO/KL_vs_BC", kl_bc_val, gs)

                    # フェーズ3: PFSP プール内の勝率 EMA をログ
                    if self._pfsp is not None:
                        for opp_name, wr_ema in self._pfsp.winrate_summary().items():
                            self.tb.log_scalar(f"5_その他/PFSP勝率EMA_{opp_name}",
                                               wr_ema, gs)

                    # 2_カード使用回数
                    merged_usage: dict = {}
                    total_games = 0
                    for res in valid.values():
                        for cid, cnt in res.get("card_usage", {}).items():
                            merged_usage[cid] = merged_usage.get(cid, 0) + cnt
                        total_games += res.get("games", 0)
                    rows = monitor.card_usage_report(merged_usage, self.deck, max(total_games, 1))
                    for r in rows:
                        self.tb.log_scalar(f"2_カード使用回数/{r['name']}", r["per_game"], gs)
                    unused = [r["name"] for r in rows if r["count"] == 0]
                    self.tb.log_scalar("1_成績/未使用カード数", len(unused), gs)

                    # 3_行動タイプ比率
                    merged_beh: dict = {}
                    for res in valid.values():
                        for bt, cnt in res.get("behavior", {}).items():
                            merged_beh[bt] = merged_beh.get(bt, 0) + cnt
                    for bname, frac in monitor.summarize_behavior(merged_beh).items():
                        self.tb.log_scalar(f"3_行動タイプ比率/{bname}", frac, gs)

                    # リプレイ保存
                    first_opp = next(iter(valid), None) if valid else None
                    rinfo = _save_replay_vs_opponent(
                        self.net, self.deck, f"{replay_dir}/step_{gs:08d}.json",
                        opp_name=first_opp, device=self.device, keep=replay_keep)
                    self.save(str(save_dir_p / "policy_latest.pt"))
                    self.save(str(save_dir_p / f"policy_step_{gs:08d}.pt"))
                    self.save_full(str(save_dir_p / "resume_latest.pt"))
                    opp_summary = " ".join(
                        f"{k[:4]}:{v['winrate']:.2f}" for k, v in opp_results.items()
                        if "error" not in v)
                    log.info("[評価] step %d | 平均勝率%.2f μ%.0f [%s] | リプレイ=%s",
                             gs, mean_wr, mu, opp_summary, rinfo["json"])
        finally:
            signal.signal(signal.SIGTERM, _prev_sigterm)
            signal.signal(signal.SIGINT, _prev_sigint)
            self.save(str(save_dir_p / "policy_latest.pt"))
            self.save_full(str(save_dir_p / "resume_latest.pt"))
            if self.tb:
                self.tb.close()
            log.info("学習完了。保存先 -> %s", save_dir_p / "policy_latest.pt")
