#!/usr/bin/env python
"""残差蒸留のRL土台チェックポイントを**学習せずに組み立てる**。

なぜ学習しないのか:
  残差モデルの価値は「Δ=0 ゆえに方策が教師と厳密一致する」ことにある。
  ところが Δ は教師あり枝と単独枝で共有されるため、BC学習を回すと Δ が0から
  動き、その厳密一致が失われる（soft損失は既に理論最小だが、equiv/count損失が
  Δ を押す）。よって方策側は**学習しない**のが正解。

  一方 value ヘッドと胴体（entity encoder / candidate attention / state fuse）は
  **logits に一切影響しない**。Δ の最終層がゼロなので、胴体をどう動かしても
  logits = alpha * normalize(teacher_score) のまま。したがって既に学習済みの
  複製NNから胴体と value ヘッドを移植すれば、

    方策 = 教師と厳密一致（Δ=0）
    Critic = 学習済み（PPOをゼロから立てない）

  の両方が同時に手に入る。移植 → 最終層ゼロ化、の順序が要点。

使い方:
  .venv/bin/python scripts/build_residual_base.py \
      --from decks/HydrapplePathA/models/bc_soft_distill_pathA.pt \
      --config configs/bc_soft_distill_pathA_residual.yaml \
      --out decks/HydrapplePathA/models/bc_residual_pathA.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True,
                    help="胴体とvalueヘッドの移植元（学習済み複製NN）")
    ap.add_argument("--config", required=True, help="残差モデルのmodel設定yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import torch.nn as nn

    from ptcg_rl.soft_distill_v3.model import ModelConfig, SoftDistillV3
    from ptcg_rl.utils import load_config

    cfg = load_config(args.config)
    model_cfg = ModelConfig(**dict(cfg.get("model", {})))
    if not model_cfg.residual_teacher:
        raise SystemExit("configの model.residual_teacher が true ではありません")
    net = SoftDistillV3(model_cfg)

    payload = torch.load(args.src, map_location="cpu", weights_only=False)
    missing, unexpected = net.load_state_dict(payload["model"], strict=False)
    # 残差専用パラメータ(teacher_alpha/beta)だけが missing であるべき。
    unexpected_real = [k for k in unexpected]
    missing_real = [k for k in missing if not k.startswith("teacher_")]
    if unexpected_real or missing_real:
        raise SystemExit(
            f"重みの構造が一致しません missing={missing_real} unexpected={unexpected_real}")

    # 移植の**後**にゼロ化する。順序を逆にすると移植で上書きされて Δ≠0 になる。
    for head in (net.score, net.count_head):
        last = [m for m in head if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.checkpoint(
        source_checkpoint=args.src,
        note="residual base: policy=teacher(Δ=0) / trunk+value=移植",
    ), out)
    n_zero = sum(int((p == 0).all()) for p in (
        [m for m in net.score if isinstance(m, nn.Linear)][-1].weight,
        [m for m in net.count_head if isinstance(m, nn.Linear)][-1].weight,
    ))
    print(f"[residual] -> {out}")
    print(f"  Δ最終層ゼロ化: {n_zero}/2 ・ alpha={float(net.teacher_alpha.detach()):.6f}"
          f" beta={float(net.teacher_beta.detach()):.2f}")
    print(f"  胴体/valueは {args.src} から移植（logitsには影響しない経路）")


if __name__ == "__main__":
    main()
