"""SoftDistillV3 用 LoRA アダプタ。

**なぜ LoRA か（この競技での役割）**

1. *破壊的忘却の抑止*: ルールベース複製で得た「基礎」を凍結したまま、低ランクの
   差分だけを RL で動かす。全パラメータPPOは報酬が希薄な局面で基礎を壊すが、
   低ランク制約は動ける方向を構造的に絞る。ただし **LoRA は表現力の制約であって
   分布の制約ではない**ので、BCへのKLアンカーの代替にはならない（併用する）。
2. *対面別エグゼキュータの量産*: ベースは1つ、対面ごとにアダプタだけ差し替える。
   PFSPリーグのスナップショットが数十MBではなく数百KBで済む。
3. *提出時ゼロコスト*: [merge_lora] でベース重みへ畳み込めば、推論経路も
   checkpoint schema も無改造のまま（SoftDistillPolicy/提出コードを触らない）。

**適用先を限定している理由（重要）**

`entity_encoder`(TransformerEncoder) と `candidate_attention`(MultiheadAttention)
には **当てない**。PyTorch のこの2つは高速経路で `linear.weight` を直接読むため、
Linear をラップしても eval 時にアダプタが黙って無視される事故が起きる。
そこで盤面の「世界モデル」側は凍結し、候補スコアリングと各ヘッド
（candidate_proj / state_fuse / score / count_head / value_head など、通常の
Module呼び出しをする _mlp 群）にだけアダプタを挿す。RLで動かしたいのは元々
「同じ盤面理解のうえで、どの候補をどれだけ好むか」なので設計上も一致する。
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn

# 既定の適用先。いずれも nn.Sequential(_mlp) で、通常の forward を通る。
DEFAULT_TARGETS: tuple[str, ...] = (
    "candidate_proj",   # 候補トークン化
    "state_fuse",       # 盤面 + 履歴 + global の融合
    "score",            # 方策ヘッド（候補logit）
    "count_head",       # 選択枚数
    "value_head",       # critic
)
# 盤面/履歴の入口まで動かしたいとき用（既定では凍結側に置く）
WIDE_TARGETS: tuple[str, ...] = DEFAULT_TARGETS + (
    "entity_proj", "global_proj", "history_proj",
)


class LoRALinear(nn.Module):
    """nn.Linear を W + (alpha/r)·B·A で置き換えるラッパ。

    ベースの weight/bias は凍結し、A,B のみ学習する。A はガウス初期化、B はゼロ
    初期化なので、**挿入直後の出力はベースと厳密に一致する**（複製した忠実度を
    そのまま引き継いでRLを始められる）。
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16,
                 dropout: float = 0.0) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"rank は1以上: {r}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.lora_a = nn.Parameter(torch.zeros(self.r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, self.r))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.dropout(x) @ self.lora_a.t() @ self.lora_b.t()
        return out + delta * self.scaling

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """ΔW をベースへ畳み込んだ素の nn.Linear を返す。"""
        merged = nn.Linear(
            self.base.in_features, self.base.out_features,
            bias=self.base.bias is not None,
        )
        merged.weight.copy_(
            self.base.weight + (self.lora_b @ self.lora_a) * self.scaling
        )
        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def _iter_linear(module: nn.Module):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            yield module, name, child
        else:
            yield from _iter_linear(child)


def apply_lora(
    net: nn.Module,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    targets: Iterable[str] = DEFAULT_TARGETS,
) -> list[str]:
    """`targets` に挙げた属性配下の nn.Linear を LoRALinear へ置き換える。

    戻り値は置き換えたモジュール名の一覧（記録用）。挿入しても出力は不変。
    """
    replaced: list[str] = []
    for target in targets:
        holder = getattr(net, target, None)
        if holder is None:
            raise AttributeError(f"{type(net).__name__} に {target} がありません")
        if isinstance(holder, nn.Linear):
            setattr(net, target, LoRALinear(holder, r, alpha, dropout))
            replaced.append(target)
            continue
        for parent, name, linear in list(_iter_linear(holder)):
            setattr(parent, name, LoRALinear(linear, r, alpha, dropout))
            replaced.append(f"{target}.{name}")
    return replaced


def mark_only_lora_trainable(net: nn.Module) -> tuple[int, int]:
    """LoRA以外を凍結し、(学習対象パラメータ数, 全パラメータ数) を返す。"""
    for param in net.parameters():
        param.requires_grad_(False)
    trainable = 0
    for module in net.modules():
        if isinstance(module, LoRALinear):
            module.lora_a.requires_grad_(True)
            module.lora_b.requires_grad_(True)
            trainable += module.lora_a.numel() + module.lora_b.numel()
    total = sum(p.numel() for p in net.parameters())
    return trainable, total


def lora_state_dict(net: nn.Module) -> dict[str, torch.Tensor]:
    """アダプタだけを取り出す（対面別スナップショットの保存用）。"""
    return {k: v.detach().cpu().clone()
            for k, v in net.state_dict().items()
            if ".lora_a" in k or ".lora_b" in k}


def load_lora_state_dict(net: nn.Module, state: dict[str, torch.Tensor]) -> None:
    missing = [k for k in state if k not in net.state_dict()]
    if missing:
        raise KeyError(f"適用先にないアダプタ重み: {missing[:5]}")
    net.load_state_dict(state, strict=False)


@torch.no_grad()
def merge_lora(net: nn.Module) -> int:
    """LoRALinear を畳み込み済みの nn.Linear へ戻す。戻り値は畳み込んだ層数。

    提出・評価前にこれを通せば、推論経路もcheckpoint形状も複製時と同一になる。
    """
    merged = 0
    stack: list[nn.Module] = [net]
    while stack:
        module = stack.pop()
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merged_linear())
                merged += 1
            else:
                stack.append(child)
    return merged
