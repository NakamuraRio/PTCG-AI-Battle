"""提供リプレイ → (obs, action, mask) 軌跡 への変換（IL用）。

高評価エピソードを行動クローン(BC)の教師データにする。
リプレイの具体フォーマットは配布後に parse_replay を合わせる。
"""
from __future__ import annotations
import glob
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import numpy as np


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    action_mask: np.ndarray


def parse_replay(path: str | Path) -> list[Transition]:
    """1リプレイファイル → Transitionのリスト。

    現状は汎用JSON想定の雛形。各stepに obs/action/legal を持つ前提。
    実フォーマット確定後にこの関数を調整するだけでIL全体が動く。
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: list[Transition] = []
    for step in data.get("steps", []):
        obs = np.asarray(step["obs"], dtype=np.float32)
        action = int(step["action"])
        mask = np.asarray(step.get("legal", np.ones_like(obs)), dtype=bool)
        out.append(Transition(obs=obs, action=action, action_mask=mask))
    return out


class ReplayDataset:
    """globパターンに一致する全リプレイをメモリ展開する単純データセット。"""

    def __init__(self, pattern: str) -> None:
        self.paths = sorted(glob.glob(pattern))
        self.transitions: list[Transition] = []
        for p in self.paths:
            self.transitions.extend(parse_replay(p))

    def __len__(self) -> int:
        return len(self.transitions)

    def __getitem__(self, i: int) -> Transition:
        return self.transitions[i]

    def batches(self, batch_size: int, shuffle: bool = True) -> Iterator[list[Transition]]:
        idx = np.arange(len(self.transitions))
        if shuffle:
            np.random.shuffle(idx)
        for s in range(0, len(idx), batch_size):
            yield [self.transitions[j] for j in idx[s:s + batch_size]]
