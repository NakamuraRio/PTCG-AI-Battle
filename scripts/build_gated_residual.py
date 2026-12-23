#!/usr/bin/env python
"""残差蒸留の土台に**決定クラス・ゲートの宣言だけ**を足した checkpoint を作る。

重みは1バイトも触らない。`model_config["residual_gate"]` を足すだけである。
ゲート名を重みと一緒に持たせるのは、学習・推論・提出の3経路が「同じ述語を使う」
ことを構造で保証するため（設定の付け忘れが起きない）。

Δの最終層はゼロのままなので、ゲートON/OFFにかかわらず方策は教師ルールベースと
厳密に一致する。この性質を実測で確認するのが不変条件テスト
（`scripts/paired_eval.py --arm-a res:<この出力>@HydrapplePathA/rulebase
   --arm-b rb:decks/HydrapplePathA/rulebase`）。

使い方:
  python scripts/build_gated_residual.py \
      --src decks/HydrapplePathA/models/bc_residual_pathA.pt \
      --out decks/HydrapplePathA/models/bc_residual_pathA_bossgate.pt \
      --gate boss_orders
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate", default="boss_orders")
    args = ap.parse_args()

    import torch

    from ptcg_rl.soft_distill_v3.decision_gate import get_gate
    get_gate(args.gate)          # 未知のゲート名なら先に落とす

    payload = torch.load(args.src, map_location="cpu", weights_only=False)
    cfg = dict(payload["model_config"])
    if not cfg.get("residual_teacher"):
        raise SystemExit(
            f"{args.src} は残差蒸留の重みではありません（residual_teacher=False）。"
            "ゲートは『教師スコアへ足す残差』を切る仕組みなので意味を持ちません")
    before = cfg.get("residual_gate", "")
    cfg["residual_gate"] = args.gate
    payload["model_config"] = cfg
    payload["gated_from"] = str(args.src)

    # 重みが同一であることを明示的に確認してから書く（取り違え防止）。
    src_sd = payload["model"]
    ref = torch.load(args.src, map_location="cpu", weights_only=False)["model"]
    assert set(src_sd) == set(ref)
    for k in src_sd:
        if not torch.equal(src_sd[k], ref[k]):
            raise SystemExit(f"重みが一致しません: {k}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    print(f"residual_gate: {before!r} -> {args.gate!r}")
    print(f"重み {len(src_sd)} テンソルは全て同一のまま")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
