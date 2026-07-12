"""§8.8.13 (3): ペア比較学習でランキング葉 leaf_rank_v1 を蒸留する。

入力 = ロールアウト・ラベル生成器（mcts_expert.label_gen）が保存した葉obs
（探索の _expand が評価する形式そのもの: yourIndex=相手）。
ターゲット = **yourIndex視点の勝率** y = 1 − w（wはroot視点ラベル）。
探索側は従来規約どおり符号反転して使う（turn_puct._expand の -judge_v 経路）。

損失 = ペア比較（主）＋ 校正BCE（従）:
  L_pair = Σ_{fork内ペア(i,j)} |y_i−y_j| · softplus(−sign(y_i−y_j)·(z_i−z_j))
  L_bce  = λ · BCE(σ(z), y)
ラベル差が小さいペアは重みで自然に消えるため、N=32のラベルノイズ床に頑健。
Gate-M: held-outで |Δw|≥10pt のペア順位正解率 ≥ 70%（§8.8.13）。
"""
from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import features as V3
from .model import BatchV3, ModelConfig, SoftDistillV3, collate_v3

SCHEMA = "leaf_rank_v1"


@dataclass
class PairwiseConfig:
    epochs: int = 12
    batch_forks: int = 24          # 1バッチのfork数（サンプル数は約4倍）
    lr: float = 3e-5
    weight_decay: float = 1e-4
    bce_weight: float = 0.3       # λ（校正項）
    val_split: float = 0.1        # game_id単位
    freeze_encoder: bool = False
    seed: int = 42
    min_rollouts: int = 8         # ラベル信頼性の下限（これ未満のサンプルは捨てる）


# ---------------------------------------------------------------------------
# 1. データ読込・エンコード
# ---------------------------------------------------------------------------

def load_label_shards(dir_path: str | Path) -> list[dict]:
    """label_gen の shard から学習可能サンプル（非terminal・葉obsあり）を読む。"""
    shards = sorted(Path(dir_path).glob("shard_*.pt"))
    if not shards:
        raise ValueError(f"{dir_path} に shard がありません")
    out: list[dict] = []
    for shard in shards:
        payload = torch.load(shard, map_location="cpu", weights_only=False)
        for s in payload["samples"]:
            if s.get("terminal") or s.get("leaf_obs") is None:
                continue
            out.append(s)
    return out


def encode_leaf(sample: dict) -> dict:
    """葉obs（yourIndex=相手）を v3 特徴量へ。make_veot_value_fn と同一経路。"""
    obs = sample["leaf_obs"]
    me = int(obs["current"]["yourIndex"])
    hist = V3.encode_history(list(sample["leaf_history"]), me)
    return V3.encode_observation_v3(obs, hist)


def prepare_dataset(
    samples: list[dict], cfg: PairwiseConfig, progress_every: int = 5000
) -> tuple[list[dict], np.ndarray, list[list[int]]]:
    """(encoded列, yourIndex視点ターゲットy, fork→index群) を返す。"""
    kept: list[dict] = []
    encoded: list[dict] = []
    for i, s in enumerate(samples):
        if int(s.get("n_rollouts", 0)) < cfg.min_rollouts:
            continue
        encoded.append(encode_leaf(s))
        kept.append(s)
        if progress_every and len(encoded) % progress_every == 0:
            print(f"  encode {len(encoded)}/{len(samples)}", flush=True)
    y = np.asarray([1.0 - float(s["w"]) for s in kept], dtype=np.float32)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(kept):
        groups[s["fork_id"]].append(i)
    forks = list(groups.values())
    return encoded, y, forks


def split_forks_by_game(
    kept_forks: list[list[int]], samples_of: list[dict],
    val_split: float, seed: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """game_id 単位の決定的 split（同一gameのforkは必ず同じ側）。"""
    def is_val(game_id: str) -> bool:
        h = hashlib.sha256(f"{seed}:{game_id}".encode()).digest()
        return (int.from_bytes(h[:4], "big") / 2 ** 32) < val_split

    train, val = [], []
    for fork in kept_forks:
        gid = samples_of[fork[0]]["game_id"]
        (val if is_val(gid) else train).append(fork)
    return train, val


# ---------------------------------------------------------------------------
# 2. モデル・損失
# ---------------------------------------------------------------------------

class LeafRankValue(torch.nn.Module):
    """SoftDistillV3 の state_embed→value_head を yourIndex視点勝率ロジットに流用。"""

    def __init__(self, net: SoftDistillV3) -> None:
        super().__init__()
        self.net = net

    def logit(self, b: BatchV3) -> torch.Tensor:
        return self.net.value_head(self.net.state_embed(b)).squeeze(-1)


def pairwise_loss(
    z: torch.Tensor, y: torch.Tensor, fork_slices: list[tuple[int, int]],
    bce_weight: float,
) -> tuple[torch.Tensor, dict]:
    """fork内全ペアのBradley-Terry（|Δy|重み）＋校正BCE。"""
    pair_terms: list[torch.Tensor] = []
    n_pairs = 0
    for lo, hi in fork_slices:
        k = hi - lo
        if k < 2:
            continue
        zi = z[lo:hi]
        yi = y[lo:hi]
        # 全ペア (a,b) を index gather で構成
        ia, ib = torch.triu_indices(k, k, offset=1)
        dz = zi[ia] - zi[ib]
        dy = yi[ia] - yi[ib]
        w = dy.abs()
        sign = torch.sign(dy)
        # softplus(−sign·dz): y_a>y_b なら z_a>z_b を要求
        pair_terms.append((w * F.softplus(-sign * dz)).sum())
        n_pairs += int((w > 0).sum().item())
    pair = (torch.stack(pair_terms).sum() / max(n_pairs, 1)) if pair_terms \
        else z.sum() * 0.0
    bce = F.binary_cross_entropy_with_logits(z, y)
    loss = pair + bce_weight * bce
    return loss, {"pair": float(pair.detach()), "bce": float(bce.detach()),
                  "n_pairs": n_pairs}


# ---------------------------------------------------------------------------
# 3. 評価（Gate-M）
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_pairwise(
    model: LeafRankValue, encoded: list[dict], y: np.ndarray,
    forks: list[list[int]], device: str, batch_size: int = 256,
    kinds: list[str] | None = None,
) -> dict:
    """ペア順位正解率（|Δw|閾値別）＋ headroom捕獲率を返す。

    捕獲率（kinds指定時のみ）: 各forkで「モデルが最良と評価したプラン」の実測勝率が
    BC(greedy)プラン比で何pt上か（=探索がrootで行うargmax選択のオフライン模擬）。
    - captured_pt: mean(w[モデルの選択] − w[greedy])。モデルはラベルを見ないため
      ラベルノイズに対して不偏（賞金を何pt掴んだかの直接推定）。
    - oracle_pt: mean(max w − w[greedy])。ラベルノイズでmaxが上振れするため
      上限の参考値（過大側バイアス）。
    """
    model.eval()
    z = np.empty(len(encoded), dtype=np.float64)
    order = list(range(len(encoded)))
    for lo in range(0, len(order), batch_size):
        idx = order[lo:lo + batch_size]
        b = collate_v3([encoded[i] for i in idx], device)
        z[idx] = model.logit(b).float().cpu().numpy()
    model.train()

    stats = {t: [0, 0] for t in (0.05, 0.10, 0.25)}  # 正解数, ペア数
    for fork in forks:
        for a in range(len(fork)):
            for b_ in range(a + 1, len(fork)):
                i, j = fork[a], fork[b_]
                dy = float(y[i] - y[j])
                if dy == 0.0:
                    continue
                correct = (z[i] - z[j]) * dy > 0
                for t in stats:
                    if abs(dy) >= t:
                        stats[t][1] += 1
                        stats[t][0] += int(correct)
    p = 1.0 / (1.0 + np.exp(-z))
    labels = (y > 0.5).astype(np.float64)
    auc = _auc(p, labels)
    out = {"auc": auc}
    for t, (c, n) in stats.items():
        out[f"pair_acc@{int(t * 100)}"] = (c / n) if n else float("nan")
        out[f"pairs@{int(t * 100)}"] = n

    if kinds is not None:
        captured: list[float] = []
        oracle: list[float] = []
        w = 1.0 - y  # root視点勝率（y=yourIndex視点）
        for fork in forks:
            base = next((i for i in fork if kinds[i] == "greedy"), None)
            if base is None or len(fork) < 2:
                continue
            # root視点の最良 = w最大 = y最小 = z最小（zはyourIndex視点ロジット）
            pick = min(fork, key=lambda i: z[i])
            captured.append(float(w[pick] - w[base]))
            oracle.append(float(w[fork[np.argmax([w[i] for i in fork])]] - w[base]))
        out["captured_pt"] = float(np.mean(captured) * 100) if captured else float("nan")
        out["oracle_pt"] = float(np.mean(oracle) * 100) if oracle else float("nan")
        out["capture_forks"] = len(captured)
    return out


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    pos = score[label > 0.5]
    neg = score[label <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([neg, pos]), kind="mergesort")
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


# ---------------------------------------------------------------------------
# 4. 学習ループ
# ---------------------------------------------------------------------------

def train_leaf_rank(
    samples: list[dict],
    net: SoftDistillV3,
    cfg: PairwiseConfig,
    save_path: str,
    device: str = "auto",
) -> tuple[LeafRankValue, dict]:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    print(f"[leaf_rank] encode開始 samples={len(samples)}", flush=True)
    encoded, y_np, forks = prepare_dataset(samples, cfg)
    kept = [s for s in samples if int(s.get("n_rollouts", 0)) >= cfg.min_rollouts]
    train_forks, val_forks = split_forks_by_game(
        forks, kept, cfg.val_split, cfg.seed)
    n_train = sum(len(f) for f in train_forks)
    n_val = sum(len(f) for f in val_forks)
    print(f"[leaf_rank] encoded={len(encoded)} forks={len(forks)} "
          f"(train {len(train_forks)}fork/{n_train} val {len(val_forks)}fork/{n_val}) "
          f"device={device}")

    model = LeafRankValue(net.to(device)).to(device)
    model.train()
    if cfg.freeze_encoder:
        for name, p in model.net.named_parameters():
            if not name.startswith("value_head"):
                p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_updates = max(
        1, math.ceil(len(train_forks) / cfg.batch_forks) * cfg.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_updates)

    y_t = torch.from_numpy(y_np)
    save = Path(save_path)
    save.parent.mkdir(parents=True, exist_ok=True)
    best_acc = -float("inf")
    best_metrics: dict = {}
    for epoch in range(cfg.epochs):
        random.shuffle(train_forks)
        running, batches = 0.0, 0
        for lo in range(0, len(train_forks), cfg.batch_forks):
            batch_forks = train_forks[lo:lo + cfg.batch_forks]
            flat: list[int] = []
            slices: list[tuple[int, int]] = []
            for fork in batch_forks:
                slices.append((len(flat), len(flat) + len(fork)))
                flat.extend(fork)
            if not flat:
                continue
            b = collate_v3([encoded[i] for i in flat], device)
            z = model.logit(b)
            loss, _ = pairwise_loss(
                z, y_t[flat].to(device), slices, cfg.bce_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            running += float(loss.detach())
            batches += 1

        kinds = [s["plan_kind"] for s in kept]
        metrics = evaluate_pairwise(
            model, encoded, y_np, val_forks, device, kinds=kinds)
        acc10 = metrics.get("pair_acc@10", float("nan"))
        print(f"[leaf_rank] epoch={epoch + 1}/{cfg.epochs} "
              f"loss={running / max(batches, 1):.4f} | val "
              f"acc@25={metrics.get('pair_acc@25', float('nan')):.3f} "
              f"acc@10={acc10:.3f}({metrics.get('pairs@10', 0)}) "
              f"acc@5={metrics.get('pair_acc@5', float('nan')):.3f} "
              f"auc={metrics['auc']:.3f} | "
              f"捕獲={metrics.get('captured_pt', float('nan')):+.1f}pt"
              f"/oracle{metrics.get('oracle_pt', float('nan')):+.1f}pt",
              flush=True)
        if not math.isnan(acc10) and acc10 > best_acc:
            best_acc = acc10
            best_metrics = {"epoch": epoch + 1, **metrics}
            tmp = save.with_suffix(save.suffix + ".tmp")
            torch.save({
                "schema": SCHEMA,
                "model": model.net.state_dict(),
                "model_config": {**model.net.config.__dict__},
                "pairwise_config": cfg.__dict__,
                "metrics": best_metrics,
            }, tmp)
            tmp.replace(save)
    print(f"[leaf_rank] best: {best_metrics} -> {save}")
    return model, best_metrics


def load_leaf_rank(
    path: str, device: str | torch.device = "cpu"
) -> tuple[LeafRankValue, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"schema不一致: {payload.get('schema')} (期待 {SCHEMA})")
    net = SoftDistillV3(ModelConfig(**payload["model_config"]))
    net.load_state_dict(payload["model"])
    model = LeafRankValue(net).to(device).eval()
    return model, payload
