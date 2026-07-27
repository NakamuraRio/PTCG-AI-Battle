"""開始状態プールのサンプラ（HSD-RC Phase 1 — 逆カリキュラムPPOの入口）。

data/start_pool/…/pool.jsonl（scripts/build_start_pool.py build の出力）を読み、
層重み付きでエントリを供給する。層0=終局に近い層（残り決定数の最小分位）。
逆カリキュラムの既定は層0に厚い固定重み。適応スケジューラ（層別勝率で
手前へシフト）はGate-P1a通過後の課題とし、まず固定重みで機構を検証する。
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Optional


class StartPool:
    def __init__(self, entries: list[dict], layer_weights: list[float]) -> None:
        if not entries:
            raise ValueError("開始状態プールが空です")
        self.layers: dict[int, list[dict]] = {}
        for e in entries:
            self.layers.setdefault(int(e.get("layer", 0)), []).append(e)
        n_layers = max(self.layers) + 1
        w = list(layer_weights)[:n_layers]
        w += [0.0] * (n_layers - len(w))
        # 空の層には重みを与えない
        self.weights = [w[k] if k in self.layers else 0.0 for k in range(n_layers)]
        if sum(self.weights) <= 0:
            raise ValueError(f"層重みが全て0です: {layer_weights}")

    @classmethod
    def load(cls, path: str | Path, layer_weights: list[float],
             allowed_opponents: Optional[set[str]] = None) -> "StartPool":
        entries = []
        skipped = Counter()
        for line in Path(path).open(encoding="utf-8"):
            e = json.loads(line)
            opp = e.get("opponent")
            if allowed_opponents is not None and opp not in allowed_opponents:
                skipped[opp] += 1
                continue
            entries.append(e)
        pool = cls(entries, layer_weights)
        pool.skipped_by_opponent = dict(skipped)
        return pool

    def __len__(self) -> int:
        return sum(len(v) for v in self.layers.values())

    def sample(self, rng: random.Random) -> dict:
        """層重みに従って1エントリを返す（entryに 'layer' を含む）。"""
        (k,) = rng.choices(sorted(self.layers.keys()),
                           weights=[self.weights[k]
                                    for k in sorted(self.layers.keys())], k=1)
        return rng.choice(self.layers[k])

    def summary(self) -> dict:
        return {
            "entries": len(self),
            "by_layer": {k: len(v) for k, v in sorted(self.layers.items())},
            "weights": self.weights,
        }
