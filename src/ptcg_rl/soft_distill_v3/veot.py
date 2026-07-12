"""H6 ステップ1: End-of-Turn Value（V_eot）＝「自分のターンを終えた瞬間の勝率」。

REQUIREMENTS §8.8.4。H6 探索の葉評価器。木は自ターンのみを分岐し、相手ターンへ
遷移した瞬間（＝自ターン終了）を葉として V_eot(s) で評価する。相手の応手も自分の
次ドローも、この学習済み勝率が期待値として吸収する（相手ターンを木で明示展開しない
＝§8.8.2 不変原則1）。

設計:
- 学習対象局面 = 各 (game_id, side, turn) の**最大 decision_index の決定状態**。
  これは「そのターンで人間が最後に打った手の直前状態」＝ターン終了に最も近い観測。
  ※真の post-last-action 盤面は人間ログに保存されていない（サンプルは決定状態=行動前）
    ため、last-decision 状態を v1 の近似とする。相手ターン開始観測（post-my-turn）は
    相手視点で隠れ情報が異なるため使わない。
- 目標 = 終端勝敗 won∈{0,1}（既存 value>0）。BCE で p_win=sigmoid(value_head(state)) を学習。
- V は既存 value_head（BCで終端±1に warm-start 済み）を土台に微調整（§8.6.3 と同様、
  冷スタートは AUC<0.5 に沈むため流用）。
- 校正 = held-out で isotonic 回帰（PAV, sklearn非依存）を当て、ECE を最小化する。
  探索の葉としては順位（AUC）が効くが、勝率としての意味付け（ECE）を gate に含める。
- gate（§8.8.4）: end-of-turn 局面で V_AUC ≥ 0.75 かつ ECE ≤ 0.03。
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
from .model import BatchV3, ModelConfig, SoftDistillV3


@dataclass(frozen=True)
class VeotConfig:
    epochs: int = 8
    batch_size: int = 512
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    val_split: float = 0.1
    seed: int = 42
    freeze_encoder: bool = False   # True=エンコーダ凍結（value_headのみ微調整）
    ece_bins: int = 15


# ---------------------------------------------------------------------------
# 1. end-of-turn 局面の抽出
# ---------------------------------------------------------------------------

def build_end_of_turn_indices(samples: list[dict]) -> list[int]:
    """各 (game_id, side, turn) の最大 decision_index サンプルの index を返す。

    decision_index は (game_id, side) 内で単調増加するため、ターン内の最大が
    そのターンで最後に行った決定＝ターン終了に最も近い局面になる。
    """
    best: dict[tuple, tuple[int, int]] = {}
    for i, s in enumerate(samples):
        key = (s["game_id"], int(s["side"]), int(s["turn"]))
        di = int(s["decision_index"])
        cur = best.get(key)
        if cur is None or di > cur[0]:
            best[key] = (di, i)
    return [i for _, i in best.values()]


def won_labels(samples: list[dict], indices: list[int]) -> np.ndarray:
    """indices の終端勝敗ラベル（won=value>0）を float32 配列で返す。"""
    return np.asarray(
        [float(samples[i]["value"] > 0) for i in indices], dtype=np.float32
    )


# ---------------------------------------------------------------------------
# 2. モデル: value_head を勝率ロジットとして流用
# ---------------------------------------------------------------------------

class EndOfTurnValue(nn.Module):
    """SoftDistillV3 の state_embed→value_head を p_win のロジットとして使う薄い包み。"""

    def __init__(self, net: SoftDistillV3) -> None:
        super().__init__()
        self.net = net

    def logit(self, b: BatchV3) -> torch.Tensor:
        state = self.net.state_embed(b)
        return self.net.value_head(state).squeeze(-1)

    def p_win(self, b: BatchV3) -> torch.Tensor:
        return torch.sigmoid(self.logit(b))


# ---------------------------------------------------------------------------
# 3. 校正（isotonic / PAV, sklearn非依存）と ECE
# ---------------------------------------------------------------------------

def _pav(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators。x昇順に並んだ y を単調非減少へ射影した値列を返す。"""
    vals: list[float] = []
    wts: list[float] = []
    cnts: list[int] = []
    for yi, wi in zip(y.astype(np.float64), w.astype(np.float64)):
        vals.append(yi)
        wts.append(wi)
        cnts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnts.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnts.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2)
            cnts.append(c1 + c2)
    out = np.empty(len(y), dtype=np.float64)
    p = 0
    for v, c in zip(vals, cnts):
        out[p:p + c] = v
        p += c
    return out


@dataclass
class IsotonicCalibrator:
    """held-out 確率→校正確率の単調写像。np.interp で適用する区分線形近似。"""
    x: np.ndarray  # 昇順の生確率（重複は集約済み）
    y: np.ndarray  # 対応する校正確率（単調非減少）

    @classmethod
    def fit(cls, probs: np.ndarray, labels: np.ndarray) -> "IsotonicCalibrator":
        order = np.argsort(probs, kind="mergesort")
        xs = probs[order].astype(np.float64)
        ys = labels[order].astype(np.float64)
        fitted = _pav(ys, np.ones_like(ys))
        # 同一xは最後の（最大の）校正値へ集約し、interp用に単調xを作る
        ux, inv = np.unique(xs, return_inverse=True)
        agg = np.zeros(len(ux), dtype=np.float64)
        for k in range(len(xs)):
            agg[inv[k]] = fitted[k]
        agg = np.maximum.accumulate(agg)
        return cls(x=ux, y=agg)

    def apply(self, probs: np.ndarray) -> np.ndarray:
        if len(self.x) == 0:
            return probs
        return np.interp(probs, self.x, self.y, left=self.y[0], right=self.y[-1])

    def to_dict(self) -> dict:
        return {"x": self.x.tolist(), "y": self.y.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "IsotonicCalibrator":
        return cls(x=np.asarray(d["x"], dtype=np.float64),
                   y=np.asarray(d["y"], dtype=np.float64))


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """等幅ビンの ECE（|平均信頼度−実測正解率| の標本数加重平均）。"""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    n = len(probs)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (probs > lo) & (probs <= hi) if b > 0 else (probs >= lo) & (probs <= hi)
        m = int(mask.sum())
        if m == 0:
            continue
        conf = float(probs[mask].mean())
        acc = float(labels[mask].mean())
        ece += abs(conf - acc) * m / n
    return float(ece)


# ---------------------------------------------------------------------------
# 4. 学習
# ---------------------------------------------------------------------------

def split_indices_by_game(
    samples: list[dict], indices: list[int], val_split: float, seed: int
) -> tuple[list[int], list[int]]:
    """ゲーム単位で train/val に層化分割（同一ゲームが両側に跨がらない）。"""
    games = sorted({samples[i]["game_id"] for i in indices}, key=lambda g: str(g))
    rng = random.Random(seed)
    rng.shuffle(games)
    n_val = max(1, int(len(games) * val_split)) if len(games) > 1 else 0
    val_games = set(games[:n_val])
    train = [i for i in indices if samples[i]["game_id"] not in val_games]
    val = [i for i in indices if samples[i]["game_id"] in val_games]
    return train, val


def split_indices_3way(
    samples: list[dict], indices: list[int], frac: float, seed: int
) -> tuple[list[int], list[int], list[int]]:
    """ゲーム単位で train / calib / test に層化分割（frac ずつ calib・test へ）。

    校正器は calib で当て、最終 AUC/ECE は model も校正器も未見の test で測る
    （val に校正を当てて同じ val で ECE を読むと isotonic が in-sample で ECE→0 に
    自明化し gate が無意味になるため、評価を分離する）。
    """
    games = sorted({samples[i]["game_id"] for i in indices}, key=lambda g: str(g))
    rng = random.Random(seed)
    rng.shuffle(games)
    n_hold = max(1, int(len(games) * frac)) if len(games) > 2 else 0
    test_games = set(games[:n_hold])
    calib_games = set(games[n_hold:2 * n_hold])
    train, calib, test = [], [], []
    for i in indices:
        g = samples[i]["game_id"]
        if g in test_games:
            test.append(i)
        elif g in calib_games:
            calib.append(i)
        else:
            train.append(i)
    return train, calib, test


_PHASES = (("early", 0, 4), ("mid", 4, 8), ("late", 8, 10 ** 9))


def _phase_auc(
    samples: list[dict], indices: list[int], probs: np.ndarray, labels: np.ndarray
) -> dict:
    """turn 帯（序盤0-3/中盤4-7/終盤8+）ごとの AUC と件数。§8.7.9 と同じ層化。"""
    turns = np.asarray([int(samples[i]["turn"]) for i in indices])
    out: dict = {}
    for name, lo, hi in _PHASES:
        m = (turns >= lo) & (turns < hi)
        out[name] = {"n": int(m.sum()),
                     "auc": _auc(probs[m], labels[m]) if m.any() else float("nan")}
    return out


@torch.no_grad()
def _predict_probs(
    model: EndOfTurnValue, samples: list[dict], indices: list[int],
    batch_size: int, device: str,
) -> np.ndarray:
    model.eval()
    out: list[float] = []
    for s in range(0, len(indices), batch_size):
        chunk = indices[s:s + batch_size]
        batch = _collate_indices(samples, chunk, device)
        out.extend(model.p_win(batch).cpu().numpy().tolist())
    model.train()
    return np.asarray(out, dtype=np.float64)


def evaluate_veot(
    model: EndOfTurnValue,
    samples: list[dict],
    indices: list[int],
    cfg: VeotConfig,
    device: str,
    calibrator: IsotonicCalibrator | None = None,
    with_phases: bool = False,
) -> dict:
    """end-of-turn 局面の AUC・ECE（生／校正後）・Brier を返す。"""
    probs = _predict_probs(model, samples, indices, cfg.batch_size, device)
    labels = won_labels(samples, indices)
    auc = _auc(probs, labels)
    ece_raw = expected_calibration_error(probs, labels, cfg.ece_bins)
    brier = float(np.mean((probs - labels) ** 2)) if len(probs) else float("nan")
    result = {
        "n": float(len(probs)),
        "auc": auc,
        "ece_raw": ece_raw,
        "brier": brier,
        "base_rate": float(labels.mean()) if len(labels) else float("nan"),
    }
    if calibrator is not None:
        cal = calibrator.apply(probs)
        result["ece_cal"] = expected_calibration_error(cal, labels, cfg.ece_bins)
        result["brier_cal"] = float(np.mean((cal - labels) ** 2))
    if with_phases:
        result["phase_auc"] = _phase_auc(samples, indices, probs, labels)
    return result


def train_veot(
    samples: list[dict],
    net: SoftDistillV3,
    cfg: VeotConfig,
    save_path: str,
    tb_dir: str | None = None,
    device: str = "auto",
    test_game_ids: set | None = None,
) -> tuple[EndOfTurnValue, dict]:
    """V_eot を学習し、best（calib AUC 基準）checkpoint の test 診断を返す。

    test_game_ids を渡すと、その game のみを test（clean holdout）にし、残りを
    train/calib に分割する。用途: エンコーダが学習済みの旧試合で train し、
    エンコーダ未見の新規エピソードで gate 評価して記憶の交絡を除く（§8.8.4）。
    """
    if not samples:
        raise ValueError("V_eot学習データが空です")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    eot = build_end_of_turn_indices(samples)
    if test_game_ids is not None:
        test_idx = [i for i in eot if samples[i]["game_id"] in test_game_ids]
        rest = [i for i in eot if samples[i]["game_id"] not in test_game_ids]
        train_idx, calib_idx = split_indices_by_game(
            samples, rest, cfg.val_split, cfg.seed
        )
        if not test_idx:
            raise ValueError("test_game_ids に該当する end-of-turn 局面が0件です")
        print(f"[veot] clean holdout: test=新規{len(test_game_ids)}game / "
              f"train+calib=旧game")
    else:
        train_idx, calib_idx, test_idx = split_indices_3way(
            samples, eot, cfg.val_split, cfg.seed
        )
    model = EndOfTurnValue(net.to(device)).to(device)
    model.train()
    if cfg.freeze_encoder:
        for name, p in model.net.named_parameters():
            if not name.startswith("value_head"):
                p.requires_grad_(False)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_updates = max(1, math.ceil(len(train_idx) / cfg.batch_size) * cfg.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates)
    tb = TBLogger(tb_dir) if tb_dir else None
    save = Path(save_path)
    save.parent.mkdir(parents=True, exist_ok=True)

    n_games = len({samples[i]["game_id"] for i in eot})
    base = won_labels(samples, eot).mean()
    print(
        f"[veot] samples={len(samples)} end-of-turn局面={len(eot)} "
        f"(train={len(train_idx)} calib={len(calib_idx)} test={len(test_idx)}) "
        f"games={n_games} 勝率base={base:.3f} device={device}"
    )

    # モデル選択は calib AUC（test は最終報告のみ・選択に使わない）。
    best_auc = -float("inf")
    best_diag: dict | None = None
    global_step = 0
    for epoch in range(cfg.epochs):
        random.shuffle(train_idx)
        running = 0.0
        batches = 0
        for s in range(0, len(train_idx), cfg.batch_size):
            chunk = train_idx[s:s + cfg.batch_size]
            batch = _collate_indices(samples, chunk, device)
            target = torch.as_tensor(
                won_labels(samples, chunk), dtype=torch.float32, device=device
            )
            logit = model.logit(batch)
            loss = F.binary_cross_entropy_with_logits(logit, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            running += float(loss.detach())
            if tb:
                tb.log_scalar("veot/train_bce", float(loss.detach()), global_step)
            batches += 1
            global_step += 1

        # 校正器は calib で当て、AUC/ECE は未見の test で測る（gate 判定は test）。
        calib_probs = _predict_probs(model, samples, calib_idx, cfg.batch_size, device)
        calib_labels = won_labels(samples, calib_idx)
        calibrator = IsotonicCalibrator.fit(calib_probs, calib_labels)
        calib_auc = _auc(calib_probs, calib_labels)
        test_diag = evaluate_veot(
            model, samples, test_idx, cfg, device, calibrator, with_phases=True
        )
        ph = test_diag["phase_auc"]
        print(
            f"[veot] epoch={epoch + 1}/{cfg.epochs} bce={running / max(batches,1):.4f} | "
            f"calib_AUC={calib_auc:.4f} | test: AUC={test_diag['auc']:.4f} "
            f"ECE_raw={test_diag['ece_raw']:.4f} ECE_cal={test_diag['ece_cal']:.4f} "
            f"Brier={test_diag['brier']:.4f} | "
            f"phase AUC 序{ph['early']['auc']:.3f}/中{ph['mid']['auc']:.3f}/"
            f"終{ph['late']['auc']:.3f}"
        )
        if tb:
            tb.log_scalar("veot/calib_auc", calib_auc, global_step)
            for k, v in test_diag.items():
                if isinstance(v, (int, float)):
                    tb.log_scalar(f"veot/test_{k}", v, global_step)
        # calib AUC で選択（test へのリークを避ける）
        if calib_auc > best_auc:
            best_auc = calib_auc
            best_diag = test_diag
            payload = {
                "schema": SCHEMA_VERSION,
                "critic_schema": "veot_v1",
                "model_config": {**net.config.__dict__},
                "veot_config": cfg.__dict__,
                "model": model.net.state_dict(),
                "calibrator": calibrator.to_dict(),
                "diagnose": test_diag,
                "calib_auc": calib_auc,
                "epoch": epoch + 1,
            }
            temp = save.with_suffix(save.suffix + ".tmp")
            torch.save(payload, temp)
            temp.replace(save)
            print(f"[veot] best checkpoint (calib_AUC={best_auc:.4f}, "
                  f"test_AUC={test_diag['auc']:.4f}) -> {save}")
    if tb:
        tb.close()
    assert best_diag is not None
    return model, best_diag


def load_veot(
    path: str, device: str | torch.device = "cpu"
) -> tuple[EndOfTurnValue, IsotonicCalibrator, dict]:
    """保存済み V_eot（net + calibrator）を復元する。"""
    payload = torch.load(path, map_location=device, weights_only=False)
    net = SoftDistillV3(ModelConfig(**payload["model_config"]))
    net.load_state_dict(payload["model"])
    model = EndOfTurnValue(net).to(device).eval()
    calibrator = IsotonicCalibrator.from_dict(payload["calibrator"])
    return model, calibrator, payload
