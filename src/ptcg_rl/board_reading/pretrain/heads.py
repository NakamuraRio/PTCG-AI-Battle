"""補助タスクヘッド（学習後に捨てる。推論経路には一切影響しない）。

すべて state_fuse 出力 h [B, H] の上の小MLP。マスク規約:
  (b) known レコードのみ（欠測を負例にしない — corpus manifest の規律）
  (c) センチネル type=-1 は必ずマスク（manifest.label_specs）
  (d) ended も学習に含める（終盤の決定的スイングこそ盤面理解の教師信号。
      関門でこの選択を説明する）
損失は「有効サンプルの和 / 有効数」で計算するため、マスク対象の寄与は厳密に0。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...features import NUM_CARD_IDS

# (c) 行動的イベントの LogType → クラス index
NEXT_TYPE_CLASSES: dict[int, int] = {
    3: 0,   # TURN_END
    8: 1,   # SWITCH
    9: 2,   # CHANGE
    10: 3,  # PLAY
    11: 4,  # ATTACH
    12: 5,  # EVOLVE
    13: 6,  # DEVOLVE
    15: 7,  # ATTACK
}
N_NEXT_TYPES = len(NEXT_TYPE_CLASSES)
PRIZE_CLASSES = 13  # Δ ∈ [-6, +6] → 0..12


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.extend((nn.GELU(), nn.LayerNorm(sizes[i + 1])))
    return nn.Sequential(*layers)


class AuxHeads(nn.Module):
    """(a)〜(d) の全ヘッド。checkpoint には別キーで保存し、SoftDistillV3 の
    state_dict を汚さない（C1 の load_checkpoint 互換性の要）。"""

    def __init__(self, h_dim: int, n_arch: int) -> None:
        super().__init__()
        self.arch = _mlp([h_dim, 128, n_arch])
        self.hand = _mlp([h_dim, 256, NUM_CARD_IDS])
        self.next_type = _mlp([h_dim, 64, N_NEXT_TYPES])
        self.next_card = _mlp([h_dim, 128, NUM_CARD_IDS])
        self.prize2 = _mlp([h_dim, 64, PRIZE_CLASSES])
        self.prize4 = _mlp([h_dim, 64, PRIZE_CLASSES])
        self.result = _mlp([h_dim, 64, 1])


def _masked_ce(logits: torch.Tensor, target: torch.Tensor,
               mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    """mask=True の行だけの平均CE。有効0件なら (0, 0)。"""
    n = int(mask.sum())
    if n == 0:
        return logits.sum() * 0.0, 0
    return F.cross_entropy(logits[mask], target[mask]), n


def aux_losses(
    heads: AuxHeads,
    h: torch.Tensor,
    lab: "AuxLabels",
    hand_pos_weight: float = 32.0,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """タスク別損失と有効サンプル数。マスク行の寄与は厳密に0。

    hand_pos_weight: (b) は1268語彙中正例が5枚前後で負例が99.6%を占めるため、
    素のBCEだと全ゼロ予測が損失をほぼ最小化してしまう（スモークで実測:
    閾値精度0.996のまま張り付き）。pos_weight で正例側の勾配を持ち上げる。
    """
    losses: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}

    losses["arch"], counts["arch"] = _masked_ce(
        heads.arch(h), lab.arch, lab.arch_mask)

    # (b) 多ラベルBCE。known 行のみ・全カード語彙平均
    n_hand = int(lab.hand_mask.sum())
    counts["hand"] = n_hand
    if n_hand:
        logits = heads.hand(h[lab.hand_mask])
        losses["hand"] = F.binary_cross_entropy_with_logits(
            logits, lab.hand_multihot[lab.hand_mask],
            pos_weight=logits.new_full((), float(hand_pos_weight)))
    else:
        losses["hand"] = h.sum() * 0.0

    losses["next_type"], counts["next_type"] = _masked_ce(
        heads.next_type(h), lab.next_type, lab.next_type_mask)
    losses["next_card"], counts["next_card"] = _masked_ce(
        heads.next_card(h), lab.next_card, lab.next_card_mask)
    losses["prize2"], counts["prize2"] = _masked_ce(
        heads.prize2(h), lab.prize2, lab.prize_mask)
    losses["prize4"], counts["prize4"] = _masked_ce(
        heads.prize4(h), lab.prize4, lab.prize_mask)

    n_res = int(lab.result_mask.sum())
    counts["result"] = n_res
    if n_res:
        losses["result"] = F.binary_cross_entropy_with_logits(
            heads.result(h[lab.result_mask]).squeeze(-1),
            lab.result[lab.result_mask])
    else:
        losses["result"] = h.sum() * 0.0
    return losses, counts


@torch.no_grad()
def aux_metrics(
    heads: AuxHeads,
    h: torch.Tensor,
    lab: "AuxLabels",
) -> dict[str, float]:
    """精度系の参考メトリクス（有効行のみ）。"""
    out: dict[str, float] = {}
    if int(lab.arch_mask.sum()):
        pred = heads.arch(h[lab.arch_mask]).argmax(-1)
        out["arch_acc"] = float((pred == lab.arch[lab.arch_mask]).float().mean())
    if int(lab.hand_mask.sum()):
        logits = heads.hand(h[lab.hand_mask])
        target = lab.hand_multihot[lab.hand_mask]
        # recall@|hand|: 真の手札枚数 k を上位 k 予測がどれだけ当てたか。
        # 全ゼロ退化なら base rate 近傍に落ちる（閾値精度と違い退化を検出できる）
        k = target.sum(-1).clamp(min=1).long()
        recalls = []
        for j in range(logits.shape[0]):
            kj = int(k[j])
            top = logits[j].topk(kj).indices
            recalls.append(float(target[j, top].sum()) / kj)
        out["hand_recall_at_k"] = sum(recalls) / len(recalls)
    if int(lab.next_type_mask.sum()):
        pred = heads.next_type(h[lab.next_type_mask]).argmax(-1)
        out["next_type_acc"] = float(
            (pred == lab.next_type[lab.next_type_mask]).float().mean())
    if int(lab.prize_mask.sum()):
        pred = heads.prize2(h[lab.prize_mask]).argmax(-1)
        out["prize2_acc"] = float(
            (pred == lab.prize2[lab.prize_mask]).float().mean())
    return out
