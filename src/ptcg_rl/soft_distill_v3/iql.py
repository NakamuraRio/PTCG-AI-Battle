"""H4 / P1: IQL（Implicit Q-Learning）による行動アドバンテージ推定器（審判φ）。

REQUIREMENTS §8.6。人間リプレイ・ログから Q(s,a) と V(s) をオフライン学習し、
A(s,a)=Q−V を後段の CRR/AWAC 重み付きBC（P2）へ渡す。

設計要点:
- 遷移 (s,a,r,s') は既存 shard から再収集なしで復元する。各サンプルが持つ
  game_id / side / decision_index / value(終端±1) を使い、(game_id,side) 内を
  decision_index 昇順に並べて隣接決定を (s_t → s_{t+1}) とする。中間 r=0、最終
  決定のみ r=value・done=True（=γ割引モンテカルロ収益と整合）。
- IQL: V は expectile 回帰で「データ行動のQの上位分位」を近似（データ外行動を
  一切評価しない＝オフライン外挿誤差を出さない）。Q は TD ブートストラップ。
- Q(s,a) は方策と同じ候補融合表現 [candidate, attended, state] を共有し、選択候補
  （equivalence group ではなく実選択 option 集合）の平均プールで行動を表現する。
  パス（selected=[]）は行動プール0ベクトル＋state で Q(s, pass) を表す。
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.logging import TBLogger
from .features import SCHEMA_VERSION
from .model import BatchV3, ModelConfig, SoftDistillV3, _mlp, collate_v3


@dataclass(frozen=True)
class IQLConfig:
    epochs: int = 6
    batch_size: int = 512
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    val_split: float = 0.1
    seed: int = 42
    gamma: float = 0.997
    tau_expectile: float = 0.8      # 0.5=対称(=V回帰), →1で上位分位(=maxQ寄り)
    target_ema: float = 0.005       # ターゲットネットのsoft-update係数
    critic_hidden: int = 256
    freeze_encoder: bool = False    # True=エンコーダ凍結（BC表現を保持しヘッドのみ学習）


@dataclass(frozen=True)
class Transition:
    cur: int          # samples index of s_t
    nxt: int          # samples index of s_{t+1}（doneのときは自己参照のダミー）
    reward: float
    done: bool


def build_transitions(samples: list[dict]) -> list[Transition]:
    """(game_id, side) ごとに decision_index 昇順で隣接決定を遷移化する。"""
    groups: dict[tuple, list[tuple[int, int]]] = {}
    for i, s in enumerate(samples):
        key = (s["game_id"], int(s["side"]))
        groups.setdefault(key, []).append((int(s["decision_index"]), i))

    transitions: list[Transition] = []
    for key, items in groups.items():
        items.sort(key=lambda t: t[0])
        idxs = [i for _, i in items]
        for pos, cur in enumerate(idxs):
            last = pos == len(idxs) - 1
            if last:
                reward = float(samples[cur]["value"])   # 終端±1
                transitions.append(Transition(cur, cur, reward, True))
            else:
                transitions.append(Transition(cur, idxs[pos + 1], 0.0, False))
    return transitions


@dataclass(frozen=True)
class TurnTransition:
    """ターン単位のsemi-MDP遷移（REQUIREMENTS §8.6.7 案B）。

    start:  ターン開始状態の samples index（同ターン最小 decision_index）
    plan:   そのターンの全決定の samples index（turn-plan＝打った手の列）
    nxt:    同サイドの次ターン開始 index（doneのときは self ダミー）
    reward: 途中は0、ゲーム終端ラウンドのみ value(±1)
    done:   終端ラウンドか
    """
    start: int
    plan: tuple[int, ...]
    nxt: int
    reward: float
    done: bool


def load_iql_critic(
    path: str, device: str | torch.device = "cpu"
) -> tuple["IQLCritic", dict]:
    """保存済み IQL 審判（decision/turn いずれも）を復元する。"""
    payload = torch.load(path, map_location=device, weights_only=False)
    net = SoftDistillV3(ModelConfig(**payload["model_config"]))
    hidden = int(payload.get("iql_config", {}).get("critic_hidden", 256))
    critic = IQLCritic(net, hidden=hidden)
    critic.load_state_dict(payload["critic"])
    critic.to(device).eval()
    return critic, payload


@torch.no_grad()
def annotate_turn_advantage(
    samples: list[dict],
    critic: "IQLCritic",
    device: str = "cpu",
    batch_size: int = 128,
) -> dict[str, float]:
    """各サンプルへ turn_adv (= その決定が属するターンの A_turn) を書き込む（in-place）。

    P2 の CRR 重み付け（§8.6.7）の前処理。turn 単位で A_turn=Q−V を計算し、
    そのターンの全決定へ同じ値を配る。統計（frac_pos 等）を返す。
    """
    turns = build_turn_transitions(samples)
    critic.eval()
    advs: list[float] = []
    for s in range(0, len(turns), batch_size):
        chunk = turns[s:s + batch_size]
        start, plan, _n, tid, _r, _d = _collate_turn_chunk(samples, chunk, device)
        q, v = critic.turn_q_v(start, plan, tid, len(chunk))
        adv = (q - v).cpu().numpy()
        for t, a in zip(chunk, adv):
            fa = float(a)
            advs.append(fa)
            for d in t.plan:
                samples[d]["turn_adv"] = fa
    arr = np.asarray(advs)
    return {
        "turns": float(len(arr)),
        "frac_pos": float((arr > 0).mean()) if len(arr) else float("nan"),
        "adv_mean": float(arr.mean()) if len(arr) else float("nan"),
        "adv_std": float(arr.std()) if len(arr) else float("nan"),
    }


def build_turn_transitions(samples: list[dict]) -> list[TurnTransition]:
    """(game_id, side, turn) ごとにターンを束ね、同サイドの次ターンへ接続する。

    データ実測（2026-07-09）: 各サイドのターン番号はグローバル手番（偶数飛び等）で、
    ターン内の decision_index は連続。次ターン開始 = 同サイドの次のターン番号の先頭。
    """
    by_traj: dict[tuple, dict[int, list[tuple[int, int]]]] = {}
    for i, s in enumerate(samples):
        key = (s["game_id"], int(s["side"]))
        turn = int(s["turn"])
        by_traj.setdefault(key, {}).setdefault(turn, []).append(
            (int(s["decision_index"]), i)
        )

    out: list[TurnTransition] = []
    for key, turns in by_traj.items():
        turn_nums = sorted(turns)
        for pos, tn in enumerate(turn_nums):
            block = sorted(turns[tn])                 # [(di, idx)]
            plan = tuple(idx for _, idx in block)
            start = plan[0]                            # 最小 decision_index
            last = pos == len(turn_nums) - 1
            if last:
                reward = float(samples[start]["value"])
                out.append(TurnTransition(start, plan, start, reward, True))
            else:
                nxt_start = sorted(turns[turn_nums[pos + 1]])[0][1]
                out.append(TurnTransition(start, plan, nxt_start, 0.0, False))
    return out


class IQLCritic(nn.Module):
    """共有エンコーダ（SoftDistillV3）＋ Q ヘッド。V は既存 value_head を土台。

    Q(s,a): 選択候補の融合表現の平均プール(3H) ⊕ state(H) → スカラ。
    V(s):   net.value_head(state) を流用（BCで終端±1に学習済み=warm start）し、
            IQL の expectile 回帰でデータ行動Qの上位分位へ微調整する。新規ヘッドを
            冷スタートさせると V が校正されず AUC<0.5 に沈むため（実測）流用する。
    """

    def __init__(self, net: SoftDistillV3, hidden: int = 256) -> None:
        super().__init__()
        self.net = net
        h = net.config.hidden_dim
        self.q_head = _mlp([h * 3 + h, hidden, hidden, 1])

    @staticmethod
    def _action_pool(
        fused: torch.Tensor, selected: list[list[int]]
    ) -> torch.Tensor:
        """[B,Ncand,3H] と選択option集合 → 行動プール [B,3H]。パスは0ベクトル。"""
        b, _, d = fused.shape
        pooled = fused.new_zeros(b, d)
        for i, sel in enumerate(selected):
            if sel:
                idx = torch.as_tensor(sel, device=fused.device, dtype=torch.long)
                pooled[i] = fused[i].index_select(0, idx).mean(dim=0)
        return pooled

    def q_v(self, b: BatchV3) -> tuple[torch.Tensor, torch.Tensor]:
        assert b.selected is not None, "IQLには selected が必要です"
        state, fused = self.net.encode_for_critic(b)
        pooled = self._action_pool(fused, b.selected)
        q = self.q_head(torch.cat([pooled, state], dim=-1)).squeeze(-1)
        v = self.net.value_head(state).squeeze(-1)
        return q, v

    def v_only(self, b: BatchV3) -> torch.Tensor:
        state = self.net.state_embed(b)
        return self.net.value_head(state).squeeze(-1)

    def turn_q_v(
        self,
        start: BatchV3,
        plan: BatchV3,
        turn_id: torch.Tensor,
        n_turns: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ターン単位 Q/V（案B）。

        Q_turn(s_start, plan) = q_head( turn_plan_pool(3H) ⊕ state(s_start)(H) )。
        turn_plan_pool = ターン内全決定の選択候補プールの平均（打った手順の要約）。
        **s_next は入力に入れない**（結果盤面＝運を含むため。§8.6.7の同義反復回避）。
        V_turn(s_start) = value_head(state) を expectile 回帰で微調整。
        """
        assert plan.selected is not None, "turn_q_v には plan.selected が必要"
        state_start = self.net.state_embed(start)               # [B,H]
        _, fused = self.net.encode_for_critic(plan)             # [M,Nc,3H]
        pooled_dec = self._action_pool(fused, plan.selected)    # [M,3H]
        dim = pooled_dec.shape[1]
        plan_pool = pooled_dec.new_zeros(n_turns, dim)
        plan_pool.index_add_(0, turn_id, pooled_dec)
        counts = pooled_dec.new_zeros(n_turns).index_add_(
            0, turn_id, torch.ones_like(turn_id, dtype=pooled_dec.dtype)
        )
        plan_pool = plan_pool / counts.clamp(min=1.0).unsqueeze(1)
        q = self.q_head(torch.cat([plan_pool, state_start], dim=-1)).squeeze(-1)
        v = self.net.value_head(state_start).squeeze(-1)
        return q, v


def expectile_loss(diff: torch.Tensor, tau: float) -> torch.Tensor:
    """非対称二乗損失 L2^tau(diff) = |tau - 1{diff<0}| * diff^2 の平均。"""
    weight = torch.where(diff < 0, torch.full_like(diff, 1.0 - tau),
                         torch.full_like(diff, tau))
    return (weight * diff.pow(2)).mean()


@torch.no_grad()
def _soft_update(target: nn.Module, online: nn.Module, ema: float) -> None:
    for tp, op in zip(target.parameters(), online.parameters()):
        tp.mul_(1.0 - ema).add_(op, alpha=ema)
    for tb, ob in zip(target.buffers(), online.buffers()):
        tb.copy_(ob)


def _collate_indices(
    samples: list[dict], indices: list[int], device: str
) -> BatchV3:
    return collate_v3([samples[i] for i in indices], device)


def iql_losses(
    critic: IQLCritic,
    target: IQLCritic,
    cur: BatchV3,
    nxt: BatchV3,
    reward: torch.Tensor,
    done: torch.Tensor,
    cfg: IQLConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    q, v = critic.q_v(cur)                       # online Q_θ, V_ψ
    with torch.no_grad():
        q_targ, _ = target.q_v(cur)              # target Q_θ̂
        v_next = critic.v_only(nxt)              # online V_ψ(s')（Qのターゲットに使用）
        q_target = reward + cfg.gamma * (1.0 - done) * v_next
    adv = q_targ - v                             # q_targ は定数、v に勾配
    v_loss = expectile_loss(adv, cfg.tau_expectile)
    q_loss = F.mse_loss(q, q_target)
    loss = v_loss + q_loss
    stats = {
        "loss": float(loss.detach()),
        "q_loss": float(q_loss.detach()),
        "v_loss": float(v_loss.detach()),
        "q_mean": float(q.mean().detach()),
        "v_mean": float(v.mean().detach()),
        "adv_mean": float((q_targ - v).mean().detach()),
    }
    return loss, stats


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC（順位ベース, sklearn非依存）。labels∈{0,1}。"""
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # 同点は平均順位に補正
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts)
    avg_rank = np.empty(len(counts))
    start = 0
    for k, c in enumerate(counts):
        avg_rank[k] = (start + 1 + start + c) / 2.0
        start += c
    ranks = avg_rank[inv]
    rank_pos = ranks[pos].sum()
    return float((rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def diagnose(
    critic: IQLCritic,
    samples: list[dict],
    indices: list[int],
    cfg: IQLConfig,
    device: str,
) -> dict[str, float]:
    """P1 gate 診断: A>0 と判定した行動の実測勝率 − A<0 の勝率、および V の AUC。

    弁別性が gate。A の符号が「その一手が平均より良かったか」を勝敗で当てられるか。
    """
    critic.eval()
    advs: list[float] = []
    vs: list[float] = []
    wons: list[float] = []
    for start in range(0, len(indices), cfg.batch_size):
        chosen = indices[start:start + cfg.batch_size]
        # パス(selected=[])はQ(s,pass)を持つが「行動の弁別」対象外なので除外
        labelled = [i for i in chosen if samples[i]["selected"]]
        if not labelled:
            continue
        batch = _collate_indices(samples, labelled, device)
        q, v = critic.q_v(batch)
        adv = (q - v).cpu().numpy()
        advs.extend(adv.tolist())
        vs.extend(v.cpu().numpy().tolist())
        wons.extend(float(samples[i]["value"] > 0) for i in labelled)
    critic.train()

    adv_arr = np.asarray(advs)
    won_arr = np.asarray(wons)
    v_arr = np.asarray(vs)
    pos = adv_arr > 0
    wr_pos = float(won_arr[pos].mean()) if pos.any() else float("nan")
    wr_neg = float(won_arr[~pos].mean()) if (~pos).any() else float("nan")
    return {
        "n": float(len(adv_arr)),
        "frac_adv_pos": float(pos.mean()) if len(pos) else float("nan"),
        "winrate_adv_pos": wr_pos,
        "winrate_adv_neg": wr_neg,
        "winrate_gap": wr_pos - wr_neg,      # ← P1 gate 指標（≥+0.10 目標）
        "value_auc": _auc(v_arr, won_arr),   # ← φv1(0.811) 比 非退行
        "adv_std": float(adv_arr.std()),
    }


def split_transitions_by_game(
    samples: list[dict],
    transitions: list[Transition],
    val_split: float,
    seed: int,
) -> tuple[list[Transition], list[Transition], list[int]]:
    """ゲーム単位で train/val に層化分割。val 側の held-out サンプル index も返す。"""
    games = sorted({samples[t.cur]["game_id"] for t in transitions},
                   key=lambda g: str(g))
    rng = random.Random(seed)
    rng.shuffle(games)
    n_val = max(1, int(len(games) * val_split)) if len(games) > 1 else 0
    val_games = set(games[:n_val])
    train_t = [t for t in transitions
               if samples[t.cur]["game_id"] not in val_games]
    val_t = [t for t in transitions
             if samples[t.cur]["game_id"] in val_games]
    val_sample_idx = [i for i, s in enumerate(samples)
                      if s["game_id"] in val_games]
    return train_t, val_t, val_sample_idx


def _collate_turn_chunk(
    samples: list[dict],
    chunk: list[TurnTransition],
    device: str,
) -> tuple[BatchV3, BatchV3, BatchV3, torch.Tensor, torch.Tensor, torch.Tensor]:
    """ターン遷移のミニバッチを (start, plan, next, turn_id, reward, done) へ。"""
    start_idx = [t.start for t in chunk]
    next_idx = [t.nxt for t in chunk]
    plan_idx: list[int] = []
    turn_id: list[int] = []
    for i, t in enumerate(chunk):
        for d in t.plan:
            plan_idx.append(d)
            turn_id.append(i)
    start_batch = _collate_indices(samples, start_idx, device)
    plan_batch = _collate_indices(samples, plan_idx, device)
    next_batch = _collate_indices(samples, next_idx, device)
    turn_id_t = torch.as_tensor(turn_id, dtype=torch.long, device=device)
    reward = torch.as_tensor(
        [t.reward for t in chunk], dtype=torch.float32, device=device
    )
    done = torch.as_tensor(
        [float(t.done) for t in chunk], dtype=torch.float32, device=device
    )
    return start_batch, plan_batch, next_batch, turn_id_t, reward, done


def turn_iql_losses(
    critic: IQLCritic,
    target: IQLCritic,
    start: BatchV3,
    plan: BatchV3,
    nxt: BatchV3,
    turn_id: torch.Tensor,
    n_turns: int,
    reward: torch.Tensor,
    done: torch.Tensor,
    cfg: IQLConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    q, v = critic.turn_q_v(start, plan, turn_id, n_turns)
    with torch.no_grad():
        q_targ, _ = target.turn_q_v(start, plan, turn_id, n_turns)
        v_next = critic.v_only(nxt)
        # 割引はラウンド(自分+相手=2手番)ぶん
        q_target = reward + (cfg.gamma ** 2) * (1.0 - done) * v_next
    adv = q_targ - v
    v_loss = expectile_loss(adv, cfg.tau_expectile)
    q_loss = F.mse_loss(q, q_target)
    loss = v_loss + q_loss
    stats = {
        "loss": float(loss.detach()),
        "q_loss": float(q_loss.detach()),
        "v_loss": float(v_loss.detach()),
        "adv_mean": float(adv.mean().detach()),
    }
    return loss, stats


def split_turns_by_game(
    samples: list[dict],
    turns: list[TurnTransition],
    val_split: float,
    seed: int,
) -> tuple[list[TurnTransition], list[TurnTransition]]:
    games = sorted({samples[t.start]["game_id"] for t in turns}, key=lambda g: str(g))
    rng = random.Random(seed)
    rng.shuffle(games)
    n_val = max(1, int(len(games) * val_split)) if len(games) > 1 else 0
    val_games = set(games[:n_val])
    train_t = [t for t in turns if samples[t.start]["game_id"] not in val_games]
    val_t = [t for t in turns if samples[t.start]["game_id"] in val_games]
    return train_t, val_t


@torch.no_grad()
def diagnose_turn(
    critic: IQLCritic,
    samples: list[dict],
    turns: list[TurnTransition],
    cfg: IQLConfig,
    device: str,
) -> dict[str, float]:
    """P1(turn) 診断: A_turn>0 と A_turn<0 のターンの実測勝率差、および AUC。

    decision版 diagnose と同一の read-out（勝率gap / V_AUC）＋ adv_auc を返し、
    「粒度でどれだけ信号が濃くなるか」を1点版 +0.047 と比較できるようにする。
    """
    critic.eval()
    advs: list[float] = []
    vs: list[float] = []
    wons: list[float] = []
    for s in range(0, len(turns), cfg.batch_size):
        chunk = turns[s:s + cfg.batch_size]
        start, plan, _nxt, tid, _r, _d = _collate_turn_chunk(samples, chunk, device)
        q, v = critic.turn_q_v(start, plan, tid, len(chunk))
        advs.extend((q - v).cpu().numpy().tolist())
        vs.extend(v.cpu().numpy().tolist())
        wons.extend(float(samples[t.start]["value"] > 0) for t in chunk)
    critic.train()

    adv = np.asarray(advs)
    won = np.asarray(wons)
    pos = adv > 0
    wr_pos = float(won[pos].mean()) if pos.any() else float("nan")
    wr_neg = float(won[~pos].mean()) if (~pos).any() else float("nan")
    return {
        "n_turns": float(len(adv)),
        "frac_adv_pos": float(pos.mean()) if len(pos) else float("nan"),
        "winrate_adv_pos": wr_pos,
        "winrate_adv_neg": wr_neg,
        "winrate_gap": wr_pos - wr_neg,       # ← 1点版 +0.047 と比較する主指標
        "value_auc": _auc(np.asarray(vs), won),
        "adv_auc": _auc(adv, won),
        "adv_std": float(adv.std()),
    }


def train_turn_iql(
    samples: list[dict],
    net: SoftDistillV3,
    cfg: IQLConfig,
    save_path: str,
    tb_dir: str | None = None,
    device: str = "auto",
) -> IQLCritic:
    if not samples:
        raise ValueError("IQL学習データが空です")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    turns = build_turn_transitions(samples)
    train_t, val_t = split_turns_by_game(samples, turns, cfg.val_split, cfg.seed)
    critic = IQLCritic(net.to(device), hidden=cfg.critic_hidden).to(device)
    critic.train()
    if cfg.freeze_encoder:
        for p in critic.net.parameters():
            p.requires_grad_(False)
    target = copy.deepcopy(critic).to(device)
    for p in target.parameters():
        p.requires_grad_(False)

    params = [p for p in critic.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_updates = max(1, math.ceil(len(train_t) / cfg.batch_size) * cfg.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_updates
    )
    tb = TBLogger(tb_dir) if tb_dir else None
    save = Path(save_path)
    save.parent.mkdir(parents=True, exist_ok=True)

    n_games = len({s["game_id"] for s in samples})
    dec_per_turn = len(samples) / max(len(turns), 1)
    print(
        f"[iql-turn] samples={len(samples)} turns={len(turns)} "
        f"(train={len(train_t)} val={len(val_t)}) games={n_games} "
        f"decisions/turn={dec_per_turn:.1f} device={device}"
    )

    best_gap = -float("inf")
    global_step = 0
    for epoch in range(cfg.epochs):
        random.shuffle(train_t)
        running: dict[str, float] = {}
        batches = 0
        for s in range(0, len(train_t), cfg.batch_size):
            chunk = train_t[s:s + cfg.batch_size]
            start, plan, nxt, tid, reward, done = _collate_turn_chunk(
                samples, chunk, device
            )
            loss, stats = turn_iql_losses(
                critic, target, start, plan, nxt, tid, len(chunk),
                reward, done, cfg,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            _soft_update(target, critic, cfg.target_ema)
            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v
                if tb:
                    tb.log_scalar(f"iql_turn/train_{k}", v, global_step)
            batches += 1
            global_step += 1

        diag = diagnose_turn(critic, samples, val_t, cfg, device)
        train_mean = {k: v / max(batches, 1) for k, v in running.items()}
        print(
            f"[iql-turn] epoch={epoch + 1}/{cfg.epochs} "
            f"q_loss={train_mean.get('q_loss', 0):.4f} "
            f"v_loss={train_mean.get('v_loss', 0):.4f} | "
            f"val: gap={diag['winrate_gap']:+.3f} "
            f"(A>0 {diag['winrate_adv_pos']:.3f}/A<0 {diag['winrate_adv_neg']:.3f}, "
            f"frac+={diag['frac_adv_pos']:.2f}) "
            f"adv_AUC={diag['adv_auc']:.3f} V_AUC={diag['value_auc']:.3f}"
        )
        if tb:
            for k, v in diag.items():
                tb.log_scalar(f"iql_turn/val_{k}", v, global_step)
        if diag["winrate_gap"] > best_gap:
            best_gap = diag["winrate_gap"]
            payload = {
                "schema": SCHEMA_VERSION,
                "critic_schema": "iql_turn_phi_v1",
                "model_config": {**net.config.__dict__},
                "iql_config": cfg.__dict__,
                "critic": critic.state_dict(),
                "diagnose": diag,
                "epoch": epoch + 1,
                "best_winrate_gap": best_gap,
            }
            temp = save.with_suffix(save.suffix + ".tmp")
            torch.save(payload, temp)
            temp.replace(save)
            print(f"[iql-turn] best checkpoint (gap={best_gap:+.3f}) -> {save}")
    if tb:
        tb.close()
    return critic


def train_iql(
    samples: list[dict],
    net: SoftDistillV3,
    cfg: IQLConfig,
    save_path: str,
    tb_dir: str | None = None,
    device: str = "auto",
) -> IQLCritic:
    if not samples:
        raise ValueError("IQL学習データが空です")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    transitions = build_transitions(samples)
    train_t, val_t, val_idx = split_transitions_by_game(
        samples, transitions, cfg.val_split, cfg.seed
    )
    critic = IQLCritic(net.to(device), hidden=cfg.critic_hidden).to(device)
    critic.train()
    if cfg.freeze_encoder:
        for p in critic.net.parameters():
            p.requires_grad_(False)
    target = copy.deepcopy(critic).to(device)
    for p in target.parameters():
        p.requires_grad_(False)

    params = [p for p in critic.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    total_updates = max(
        1, math.ceil(len(train_t) / cfg.batch_size) * cfg.epochs
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_updates
    )
    tb = TBLogger(tb_dir) if tb_dir else None
    save = Path(save_path)
    save.parent.mkdir(parents=True, exist_ok=True)

    n_games = len({s["game_id"] for s in samples})
    print(
        f"[iql] samples={len(samples)} transitions={len(transitions)} "
        f"(train={len(train_t)} val={len(val_t)}) games={n_games} device={device}"
    )

    best_gap = -float("inf")
    global_step = 0
    for epoch in range(cfg.epochs):
        random.shuffle(train_t)
        running: dict[str, float] = {}
        batches = 0
        for start in range(0, len(train_t), cfg.batch_size):
            chunk = train_t[start:start + cfg.batch_size]
            cur = _collate_indices(samples, [t.cur for t in chunk], device)
            nxt = _collate_indices(samples, [t.nxt for t in chunk], device)
            reward = torch.as_tensor(
                [t.reward for t in chunk], dtype=torch.float32, device=device
            )
            done = torch.as_tensor(
                [float(t.done) for t in chunk], dtype=torch.float32, device=device
            )
            loss, stats = iql_losses(critic, target, cur, nxt, reward, done, cfg)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            _soft_update(target, critic, cfg.target_ema)
            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v
                if tb:
                    tb.log_scalar(f"iql/train_{k}", v, global_step)
            batches += 1
            global_step += 1

        diag = diagnose(critic, samples, val_idx, cfg, device)
        train_mean = {k: v / max(batches, 1) for k, v in running.items()}
        print(
            f"[iql] epoch={epoch + 1}/{cfg.epochs} "
            f"q_loss={train_mean.get('q_loss', 0):.4f} "
            f"v_loss={train_mean.get('v_loss', 0):.4f} | "
            f"val: gap={diag['winrate_gap']:+.3f} "
            f"(A>0 {diag['winrate_adv_pos']:.3f} / A<0 {diag['winrate_adv_neg']:.3f}, "
            f"frac+={diag['frac_adv_pos']:.2f}) "
            f"V_AUC={diag['value_auc']:.3f} adv_std={diag['adv_std']:.3f}"
        )
        if tb:
            for k, v in diag.items():
                tb.log_scalar(f"iql/val_{k}", v, global_step)
        if diag["winrate_gap"] > best_gap:
            best_gap = diag["winrate_gap"]
            payload = {
                "schema": SCHEMA_VERSION,
                "critic_schema": "iql_phi_v1",
                "model_config": {**net.config.__dict__},
                "iql_config": cfg.__dict__,
                "critic": critic.state_dict(),
                "diagnose": diag,
                "epoch": epoch + 1,
                "best_winrate_gap": best_gap,
            }
            temp = save.with_suffix(save.suffix + ".tmp")
            torch.save(payload, temp)
            temp.replace(save)
            print(f"[iql] best checkpoint (gap={best_gap:+.3f}) -> {save}")
    if tb:
        tb.close()
    return critic
