"""PTCG実環境のPPO自己対戦トレーナ。

収集: 現方策で自己対戦（両プレイヤーとも同一ネット）。両者の決定を各自の
バッファに記録し、終端で reward_for(player) を全遷移に割当（ゼロ和）。
報酬はエピソード終端のみ（必要に応じてサイド差のPBRS整形を将来追加可能）。

更新: 選択肢上のポインタ方策に対するクリップ付きPPO。エンティティ/選択肢の
符号化はミニバッチで一括(GPU)、集合log-probは各サンプルで厳密再計算。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
import signal
import time
import numpy as np
import torch
import torch.nn as nn

from .. import features as F
from ..agents.pointer_policy import (PointerActorCritic, collate, set_logprob_entropy,
                                      sample_action, NeuralPolicy)
from ..envs import PTCGGame
from ..utils.logging import get_logger, TBLogger

log = get_logger("ppo_ptcg")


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

    # ---- 1ゲーム自己対戦して両プレイヤーの遷移を収集 ----
    @torch.no_grad()
    def _play_one(self) -> tuple[list[Transition], list[Transition], int, int]:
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
            chosen, lp = sample_action(logits[0], b.opt_mask[0],
                                       sel["minCount"], sel["maxCount"])
            bufs[p].append(Transition(fo=fo, chosen=chosen, logp=float(lp),
                                      value=float(value[0])))
            obs = g.step(chosen); steps += 1
        winner = g.winner()
        turns = int(g.current["turn"]) if g.current else 0
        g.finish()
        for p in (0, 1):
            r = 0.0 if winner < 0 else (1.0 if winner == p else -1.0)
            for t in bufs[p]:
                t.reward = 0.0
            if bufs[p]:
                bufs[p][-1].reward = r   # 終端のみ報酬
        return bufs[0], bufs[1], winner, turns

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
        data: list[Transition] = []
        wins = {-1: 0, 0: 0, 1: 0}; turns_all = []; types: dict[int, int] = {}
        for _ in range(n_games):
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
        dev = self.device
        adv = torch.tensor([t.adv for t in data], device=dev)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ret = torch.tensor([t.ret for t in data], device=dev)
        old_lp = torch.tensor([t.logp for t in data], device=dev)
        idx = np.arange(len(data))
        mb = int(self.cfg["minibatch_size"]); clip = float(self.cfg["clip_eps"])
        agg = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0}; nb = 0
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
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), float(self.cfg["max_grad_norm"]))
                self.opt.step()
                with torch.no_grad():
                    agg["kl"] += float((old_lp[sl] - new_lp).mean())
                agg["pg"] += float(pg.detach()); agg["vf"] += float(vf.detach()); agg["ent"] += float(entropy.detach()); nb += 1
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

    def fit(self, total_steps: int, games_per_iter: int = 16,  # noqa: PLR0912
            log_dir: str = "runs/exp", save_dir: str = "models/exp",
            replay_dir: Optional[str] = None,
            eval_every: int = 5, eval_games: int = 40, replay_keep: int = 8) -> None:
        """自己対戦PPOの本ループ。一定間隔で評価・リプレイ保存・チェックポイント。

        log_dir には TensorBoard イベントのみを置き（`tensorboard --logdir` を
        綺麗に保つ）、リプレイは replay_dir（既定は log_dir/replays）へ分離する。
        """
        from ..eval import monitor
        from ..eval.rating import RatingTracker
        self.tb = TBLogger(log_dir)
        rating = RatingTracker()
        replay_dir = replay_dir or str(Path(log_dir) / "replays")
        save_dir_p = Path(save_dir)
        t0 = time.time()
        _stop = False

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
            "  [評価] 勝率=対ランダムの勝率 / μ=TrueSkill推定スキル(初期600)\n"
            "         サイド取得=平均で取れたサイド枚数(6で勝ち) / 平均ターン=試合長\n"
            "  ※カード使用回数・行動タイプの内訳は TensorBoard(port6006) で確認\n"
            "  Ctrl-C / SIGTERM で現在イテレーション完了後にグレースフル停止します")
        try:
            while self.global_step < total_steps and not _stop:
                data, st = self.collect(games_per_iter)
                losses = self.update(data)
                gs = self.global_step
                # 4_学習(PPO): 学習の健全性（ML標準用語は英語のまま）
                self.tb.log_scalar("4_学習PPO/policy_loss", losses["pg"], gs)
                self.tb.log_scalar("4_学習PPO/value_loss", losses["vf"], gs)
                self.tb.log_scalar("4_学習PPO/entropy", losses["ent"], gs)
                self.tb.log_scalar("4_学習PPO/approx_KL", losses["kl"], gs)
                # 5_その他: 補助情報（普段は見なくてよい）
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
                    # 平均勝率を TrueSkill 更新に使用
                    valid = {k: v for k, v in opp_results.items() if "error" not in v}
                    mean_wr = (sum(v["winrate"] for v in valid.values()) / len(valid)
                               if valid else 0.0)
                    rating.update("agent", "opponents",
                                  1 if mean_wr > 0.5 else (-1 if mean_wr < 0.5 else 0))
                    mu = rating.mu("agent")
                    # 1_成績: まず見るべき指標（各デッキ別勝率 + 平均）
                    self.tb.log_scalar("1_成績/勝率(平均_vs_ルールベース4種)", mean_wr, gs)
                    self.tb.log_scalar("1_成績/TrueSkill μ", mu, gs)
                    for opp_name, res in opp_results.items():
                        if "error" not in res:
                            self.tb.log_scalar(
                                f"1_成績/勝率_vs_{opp_name}", res["winrate"], gs)
                    # サイド・ターンは全対戦相手の平均
                    if valid:
                        mean_prizes = sum(v["mean_prizes_taken"] for v in valid.values()) / len(valid)
                        mean_turns = sum(v["mean_turns"] for v in valid.values()) / len(valid)
                        self.tb.log_scalar("1_成績/サイド取得数_平均", mean_prizes, gs)
                        self.tb.log_scalar("1_成績/試合ターン数_平均", mean_turns, gs)
                    # 2_カード使用回数(1ゲーム平均): 全対戦の合計から集計
                    from collections import Counter as _Counter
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
                    # 3_行動タイプ比率: 全対戦合算
                    merged_beh: dict = {}
                    for res in valid.values():
                        for bt, cnt in res.get("behavior", {}).items():
                            merged_beh[bt] = merged_beh.get(bt, 0) + cnt
                    for bname, frac in monitor.summarize_behavior(merged_beh).items():
                        self.tb.log_scalar(f"3_行動タイプ比率/{bname}", frac, gs)
                    # リプレイは最初の対戦相手（mega_lucario）との1戦を保存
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
