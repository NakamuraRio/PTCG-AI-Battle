"""H6 step2: ハイブリッド葉モデル（win＋short 2ヘッド, ターンゲートblend）。

REQUIREMENTS §8.8.8-8.8.9。共有v3エンコーダの state_embed に2つのヘッドを載せる:
  win_head   = 既存 value_head → P(最終勝利)。終盤で正確(§8.8.7: 終AUC0.86)。
  short_head = 新規 → P(近未来Φ前進)。序盤で有効(§8.8.8: 序AUC0.61→0.73)。

葉値(root視点, [-1,1]) = 2·blend − 1,  blend = w(turn)·P_win + (1−w)·P_short,
  w(turn) = σ((turn − t0)/τ)  … 早期→short主役・終盤→win主役（交差t0≈7）。
H6木は自ターンのみ(§8.8.3)＝1探索内の葉は同一turn→実質そのターンで強い方のヘッド。

学習: 旧game(encoder既見)でmulti-task BCE、clean holdout(新規game)でphase別AUCを
両ヘッド測定。isotonic校正は各ヘッドを calib で当てる。short ラベルは
short_horizon.cache_targets の (game_id,side,turn)→target 表から引く。
"""
from __future__ import annotations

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
from .iql import _auc, _collate_indices
from .model import BatchV3, ModelConfig, SoftDistillV3, _mlp
from .veot import (
    IsotonicCalibrator,
    build_end_of_turn_indices,
    expected_calibration_error,
    split_indices_3way,
    split_indices_by_game,
    _predict_probs as _veot_predict,  # noqa: F401  (未使用だが対称性のため)
)


@dataclass(frozen=True)
class HybridConfig:
    epochs: int = 8
    batch_size: int = 512
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    val_split: float = 0.1
    seed: int = 42
    short_key: str = "short_prize"  # short_horizon の使用ターゲット（Φ版はノイズ増で棄却, §8.8.9）
    short_weight: float = 1.0      # multi-task 損失の short 比重
    gate_t0: float = 7.0           # ターンゲート中心
    gate_tau: float = 2.0          # ターンゲート傾き
    ece_bins: int = 15


class HybridLeaf(nn.Module):
    """state_embed に win_head(既存value_head) と short_head を載せる。"""

    def __init__(self, net: SoftDistillV3) -> None:
        super().__init__()
        self.net = net
        h = net.config.hidden_dim
        self.short_head = _mlp([h, h, 1])

    def logits(self, b: BatchV3) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.net.state_embed(b)
        win = self.net.value_head(state).squeeze(-1)
        short = self.short_head(state).squeeze(-1)
        return win, short

    def probs(self, b: BatchV3) -> tuple[torch.Tensor, torch.Tensor]:
        win, short = self.logits(b)
        return torch.sigmoid(win), torch.sigmoid(short)


def gate_weight(turn: float | np.ndarray, t0: float, tau: float):
    """w(turn)=σ((turn−t0)/τ)。turnが大きい(終盤)ほど1(win主役)。"""
    return 1.0 / (1.0 + np.exp(-(np.asarray(turn, dtype=np.float64) - t0) / max(tau, 1e-6)))


@torch.no_grad()
def _predict(model: HybridLeaf, samples, indices, batch_size, device):
    model.eval()
    win_out, short_out = [], []
    for s in range(0, len(indices), batch_size):
        b = _collate_indices(samples, indices[s:s + batch_size], device)
        pw, ps = model.probs(b)
        win_out.extend(pw.cpu().numpy().tolist())
        short_out.extend(ps.cpu().numpy().tolist())
    model.train()
    return np.asarray(win_out), np.asarray(short_out)


def _phase_auc(turns, probs, labels):
    out = {}
    for lo, hi, nm in ((0, 4, "early"), (4, 8, "mid"), (8, 10 ** 9, "late")):
        m = (turns >= lo) & (turns < hi)
        out[nm] = {"n": int(m.sum()),
                   "auc": _auc(probs[m], labels[m]) if m.sum() > 20 else float("nan")}
    return out


def train_hybrid(
    samples: list[dict],
    short_table: dict,
    net: SoftDistillV3,
    cfg: HybridConfig,
    save_path: str,
    tb_dir: str | None = None,
    device: str = "auto",
    test_game_ids: set | None = None,
) -> tuple[HybridLeaf, dict]:
    """win+short 2ヘッドを multi-task BCE 学習。test(clean holdout)の両ヘッドphase別AUCを返す。"""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)

    eot = build_end_of_turn_indices(samples)
    # short ラベルがある局面のみ対象
    def key(i):
        s = samples[i]; return (int(s["game_id"]), int(s["side"]), int(s["turn"]))
    def short_label(i):
        rec = short_table.get(key(i))
        return None if rec is None else float(rec[cfg.short_key])
    eot = [i for i in eot if short_label(i) is not None]

    if test_game_ids is not None:
        test_idx = [i for i in eot if samples[i]["game_id"] in test_game_ids]
        rest = [i for i in eot if samples[i]["game_id"] not in test_game_ids]
        train_idx, calib_idx = split_indices_by_game(samples, rest, cfg.val_split, cfg.seed)
    else:
        train_idx, calib_idx, test_idx = split_indices_3way(samples, eot, cfg.val_split, cfg.seed)
    if not test_idx:
        raise ValueError("test 局面が0件です")

    model = HybridLeaf(net.to(device)).to(device).train()
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = max(1, math.ceil(len(train_idx) / cfg.batch_size) * cfg.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    tb = TBLogger(tb_dir) if tb_dir else None
    save = Path(save_path); save.parent.mkdir(parents=True, exist_ok=True)

    won_of = lambda i: float(samples[i]["value"] > 0)
    print(f"[hybrid] eot(short有)={len(eot)} train={len(train_idx)} "
          f"calib={len(calib_idx)} test={len(test_idx)} short_key={cfg.short_key} device={device}")

    best = -float("inf"); best_diag = None; step = 0
    for ep in range(cfg.epochs):
        random.shuffle(train_idx)
        for s in range(0, len(train_idx), cfg.batch_size):
            ch = train_idx[s:s + cfg.batch_size]
            b = _collate_indices(samples, ch, device)
            win_l, short_l = model.logits(b)
            yw = torch.as_tensor([won_of(i) for i in ch], dtype=torch.float32, device=device)
            ys = torch.as_tensor([short_label(i) for i in ch], dtype=torch.float32, device=device)
            loss = F.binary_cross_entropy_with_logits(win_l, yw) \
                + cfg.short_weight * F.binary_cross_entropy_with_logits(short_l, ys)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip); opt.step(); sched.step()
            if tb: tb.log_scalar("hybrid/train_loss", float(loss.detach()), step)
            step += 1

        # calib で校正・選択、test(clean)で報告
        cw, cs = _predict(model, samples, calib_idx, cfg.batch_size, device)
        cyw = np.asarray([won_of(i) for i in calib_idx])
        cys = np.asarray([short_label(i) for i in calib_idx])
        cal_win = IsotonicCalibrator.fit(cw, cyw)
        cal_short = IsotonicCalibrator.fit(cs, cys)
        calib_auc = _auc(cw, cyw)  # 選択は win calib AUC

        tw, ts = _predict(model, samples, test_idx, cfg.batch_size, device)
        tyw = np.asarray([won_of(i) for i in test_idx])
        tys = np.asarray([short_label(i) for i in test_idx])
        turns = np.asarray([int(samples[i]["turn"]) for i in test_idx])
        diag = {
            "win": {"auc": _auc(tw, tyw), "phase": _phase_auc(turns, tw, tyw),
                    "ece": expected_calibration_error(cal_win.apply(tw), tyw, cfg.ece_bins)},
            "short": {"auc": _auc(ts, tys), "phase": _phase_auc(turns, ts, tys),
                      "ece": expected_calibration_error(cal_short.apply(ts), tys, cfg.ece_bins)},
        }
        pw = diag["win"]["phase"]; psh = diag["short"]["phase"]
        print(f"[hybrid] ep={ep+1}/{cfg.epochs} calib_winAUC={calib_auc:.3f} | "
              f"test win 序{pw['early']['auc']:.3f}/中{pw['mid']['auc']:.3f}/終{pw['late']['auc']:.3f} | "
              f"short 序{psh['early']['auc']:.3f}/中{psh['mid']['auc']:.3f}/終{psh['late']['auc']:.3f}")
        if tb:
            tb.log_scalar("hybrid/test_win_auc", diag["win"]["auc"], step)
            tb.log_scalar("hybrid/test_short_auc", diag["short"]["auc"], step)
        if calib_auc > best:
            best = calib_auc; best_diag = diag
            payload = {
                "schema": SCHEMA_VERSION, "critic_schema": "hybrid_leaf_v1",
                "model_config": {**net.config.__dict__}, "hybrid_config": cfg.__dict__,
                "net": net.state_dict(), "short_head": model.short_head.state_dict(),
                "cal_win": cal_win.to_dict(), "cal_short": cal_short.to_dict(),
                "diagnose": diag, "epoch": ep + 1,
            }
            tmp = save.with_suffix(save.suffix + ".tmp"); torch.save(payload, tmp); tmp.replace(save)
            print(f"[hybrid] best -> {save}")
    if tb: tb.close()
    assert best_diag is not None
    return model, best_diag


# ---------------------------------------------------------------------------
# 探索用 葉 ValueFn
# ---------------------------------------------------------------------------

def load_hybrid(path: str, device: str | torch.device = "cpu"):
    payload = torch.load(path, map_location=device, weights_only=False)
    net = SoftDistillV3(ModelConfig(**payload["model_config"]))
    net.load_state_dict(payload["net"])
    model = HybridLeaf(net)
    model.short_head.load_state_dict(payload["short_head"])
    model.to(device).eval()
    cal_win = IsotonicCalibrator.from_dict(payload["cal_win"])
    cal_short = IsotonicCalibrator.from_dict(payload["cal_short"])
    return model, cal_win, cal_short, payload


def make_hybrid_leaf_fn(path: str, device: str = "cpu"):
    """turn_puct 用の葉 ValueFn(obs, history)->float(root視点[-1,1]) を返す。

    value = 2·[w(turn)·P_win_cal + (1−w)·P_short_cal] − 1。turn は obs から読む。
    """
    from .features import encode_observation_v3
    from .model import collate_v3

    model, cal_win, cal_short, payload = load_hybrid(path, device)
    cfg = payload["hybrid_config"]
    t0 = float(cfg.get("gate_t0", 7.0)); tau = float(cfg.get("gate_tau", 2.0))

    @torch.no_grad()
    def leaf(obs: dict, history) -> float:
        enc = encode_observation_v3(obs, history)
        b = collate_v3([enc], device)
        pw, ps = model.probs(b)
        p_win = float(cal_win.apply(np.asarray([float(pw[0])]))[0])
        p_short = float(cal_short.apply(np.asarray([float(ps[0])]))[0])
        turn = int((obs.get("current") or {}).get("turn", 0))
        w = float(gate_weight(turn, t0, tau))
        blend = w * p_win + (1.0 - w) * p_short
        return 2.0 * blend - 1.0

    return leaf
