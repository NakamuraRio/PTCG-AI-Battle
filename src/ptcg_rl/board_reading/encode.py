"""T2/T3: 凍結チェックポイントから表現 h と価値予測を読み出す。

soft_distill_v3 は凍結（README §6）なので**一切書き換えず**、公開されている
`load_checkpoint` / `SoftDistillV3._encode` / `encode_observation_v3` /
`HistoryTracker` を読み出すだけのラッパをここに置く。

h の定義（README §8）: `state_fuse` の出力 = `net._encode(batch)[0]`。
`forward` はこの state をそのまま score/count/value 頭に配るので、
フックで途中を抜くのと厳密に同じ値になる。
"""
from __future__ import annotations

import numpy as np
import torch

from ..soft_distill_v3 import features as V3
from ..soft_distill_v3.model import (ModelConfig, SoftDistillV3, collate_v3,
                                     load_checkpoint, topk_stable)

_NEG = -1e9


class FrozenEncoder:
    """凍結モデルの読み出し口。encode 系はすべて no_grad / eval で走る。"""

    def __init__(self, ckpt_path: str | None, device: str = "cpu",
                 random_init_seed: int | None = None) -> None:
        if random_init_seed is not None:
            # T5 自己検定用: 乱数初期化の未学習モデル（アーキは同一）
            torch.manual_seed(random_init_seed)
            self.net = SoftDistillV3(ModelConfig()).to(device)
            self.payload = {"random_init_seed": random_init_seed}
        else:
            assert ckpt_path is not None
            self.net, self.payload = load_checkpoint(ckpt_path, device)
        self.net.eval()
        self.device = device

    # ------------------------------------------------------------ 特徴量化
    @staticmethod
    def build_samples(rec: dict, ablate_history: bool = False) -> list[dict]:
        """1試合の決定列を v3 サンプルへ。履歴は決定順に HistoryTracker を回して再現する。

        ablate_history=True は「履歴テンソルを空にする」アブレーション。
        history_lengths=0 の行は `_encode_history` が出力を 0 ベクトルへマスクするので、
        h から履歴寄与が厳密に消える（試合開始時点と同じ扱い＝分布内の入力）。
        トラッカー自体は回し続ける（obs["logs"] の増分消費を通常時と揃えるため）。
        """
        tracker = V3.HistoryTracker(max_events=96)
        samples = []
        for dec in rec["decisions"]:
            obs = dec["obs"]
            hist = tracker.observe(obs)
            if ablate_history:
                me = int(obs["current"]["yourIndex"])
                hist = V3.encode_history([], me)
            samples.append(V3.encode_observation_v3(obs, hist))
        return samples

    # ------------------------------------------------------------ h / value
    @torch.no_grad()
    def h_and_value(self, samples: list[dict],
                    batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
        """サンプル列 -> (h [N,H], value [N])。value は value_head(h) の生出力。"""
        hs, vs = [], []
        for i in range(0, len(samples), batch_size):
            b = collate_v3(samples[i:i + batch_size], self.device)
            state = self.net._encode(b)[0]
            raw = self.net.value_head(state).squeeze(-1)
            value = self.net._value_from_raw(raw)
            hs.append(state.cpu().numpy())
            vs.append(value.cpu().numpy())
        return np.concatenate(hs, 0), np.concatenate(vs, 0)

    # ------------------------------------------------------------ 方策決定（T4 一致率）
    @torch.no_grad()
    def decide(self, samples: list[dict]) -> list[list[int]]:
        """SoftDistillPolicy.__call__ と同じ規約で決定を出す（教師入力なしの複製NN用）。"""
        out: list[list[int]] = []
        for i in range(0, len(samples), 64):
            chunk = samples[i:i + 64]
            b = collate_v3(chunk, self.device)
            logits, count_logits, _ = self.net(b)
            for j, s in enumerate(chunk):
                n = len(s["candidate_type_ids"])
                lo = max(0, int(s["min_count"]))
                hi = min(int(s["max_count"]), n, V3.MAX_SELECT_COUNT)
                mask = torch.zeros_like(count_logits[j], dtype=torch.bool)
                mask[lo:hi + 1] = True
                k = int(count_logits[j].masked_fill(~mask, _NEG).argmax().item())
                out.append([] if k <= 0 else topk_stable(logits[j, :n], k))
        return out


def agreement(pred: list[list[int]], chosen: list[list[int]],
              samples: list[dict]) -> tuple[list[int], list[int]]:
    """決定ごとの一致 (strict, equiv) を返す。equiv は意味的同値グループで比較する。"""
    strict, equiv = [], []
    for p, c, s in zip(pred, chosen, samples):
        strict.append(int(sorted(p) == sorted(c)))
        eq = s.get("equiv_ids")
        if eq is None:
            equiv.append(strict[-1])
        else:
            pe = sorted(int(eq[i]) for i in p)
            ce = sorted(int(eq[i]) for i in c)
            equiv.append(int(pe == ce))
    return strict, equiv
