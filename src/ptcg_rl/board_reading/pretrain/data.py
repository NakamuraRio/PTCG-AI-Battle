"""コーパス（board_reading_pretrain_v1）のストリーミングとラベル collate。

38GB/130 shard は RAM に載らないので、shard 単位で読み → 内部シャッフル →
バッチを吐く。先読みはスレッド1本＋Queue（深さ2）で I/O を隠す。
蒸留データ（414,800 sample・約10GB）は呼び出し側で全量 RAM に載せる。
"""
from __future__ import annotations

import glob
import queue
import random
import threading
from dataclasses import dataclass
from typing import Iterator

import torch

from ...features import NUM_CARD_IDS
from .heads import NEXT_TYPE_CLASSES

SCHEMA_PRETRAIN = "board_reading_pretrain_v1"


def build_arch_vocab(manifest: dict) -> dict[str, int]:
    """アーキタイプ語彙。manifest の全量分布から決定的に構築（出現順=頻度順）。"""
    dist = manifest["opp_archetype_dist_by_game_side"]
    return {name: i for i, name in enumerate(dist)}


@dataclass
class AuxLabels:
    arch: torch.Tensor          # [B] long
    arch_mask: torch.Tensor     # [B] bool
    hand_multihot: torch.Tensor  # [B, NUM_CARD_IDS] float
    hand_mask: torch.Tensor     # [B] bool  (known のみ True)
    next_type: torch.Tensor     # [B] long (クラスindex)
    next_type_mask: torch.Tensor  # [B] bool (センチネル-1はFalse)
    next_card: torch.Tensor     # [B] long (cardId)
    next_card_mask: torch.Tensor  # [B] bool (card>0 かつ type有効)
    prize2: torch.Tensor        # [B] long 0..12
    prize4: torch.Tensor        # [B] long
    prize_mask: torch.Tensor    # [B] bool (常True。ended も学習に含める)
    result: torch.Tensor        # [B] float 0/0.5/1
    result_mask: torch.Tensor   # [B] bool

    def to(self, device) -> "AuxLabels":
        kw = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
              for k, v in self.__dict__.items()}
        return AuxLabels(**kw)


def collate_aux_labels(
    samples: list[dict], arch_vocab: dict[str, int]
) -> AuxLabels:
    b = len(samples)
    arch = torch.zeros(b, dtype=torch.long)
    arch_mask = torch.zeros(b, dtype=torch.bool)
    hand = torch.zeros(b, NUM_CARD_IDS, dtype=torch.float32)
    hand_mask = torch.zeros(b, dtype=torch.bool)
    ntype = torch.zeros(b, dtype=torch.long)
    ntype_mask = torch.zeros(b, dtype=torch.bool)
    ncard = torch.zeros(b, dtype=torch.long)
    ncard_mask = torch.zeros(b, dtype=torch.bool)
    p2 = torch.zeros(b, dtype=torch.long)
    p4 = torch.zeros(b, dtype=torch.long)
    p_mask = torch.ones(b, dtype=torch.bool)
    result = torch.zeros(b, dtype=torch.float32)
    result_mask = torch.ones(b, dtype=torch.bool)

    for i, s in enumerate(samples):
        a = arch_vocab.get(s.get("lab_opp_archetype"))
        if a is not None:
            arch[i] = a
            arch_mask[i] = True
        ids = s.get("lab_opp_hand_ids")
        if ids is not None:
            hand_mask[i] = True
            for cid in ids:
                if 0 < cid < NUM_CARD_IDS:
                    hand[i, cid] = 1.0
        t = int(s.get("lab_next_opp_type", -1))
        cls = NEXT_TYPE_CLASSES.get(t)
        if cls is not None:  # センチネル -1 / 未知typeはマスク
            ntype[i] = cls
            ntype_mask[i] = True
            card = int(s.get("lab_next_opp_card", 0))
            if 0 < card < NUM_CARD_IDS:
                ncard[i] = card
                ncard_mask[i] = True
        p2[i] = max(-6, min(6, int(s.get("lab_prize_delta_2", 0)))) + 6
        p4[i] = max(-6, min(6, int(s.get("lab_prize_delta_4", 0)))) + 6
        result[i] = float(s.get("lab_final_result", 0.5))
    return AuxLabels(
        arch=arch, arch_mask=arch_mask,
        hand_multihot=hand, hand_mask=hand_mask,
        next_type=ntype, next_type_mask=ntype_mask,
        next_card=ncard, next_card_mask=ncard_mask,
        prize2=p2, prize4=p4, prize_mask=p_mask,
        result=result, result_mask=result_mask,
    )


class ShardStream:
    """shard ディレクトリから (samples のリスト) バッチを無限に吐く。

    - 1パス = 全 shard を順序シャッフルして走査（枯れない: パス末尾で再シャッフル）
    - shard 内もシャッフル
    - 先読みスレッドが次 shard を Queue(depth=2) に積む
    """

    def __init__(self, shard_dir: str, batch_size: int, seed: int = 0,
                 max_shards: int | None = None) -> None:
        self.paths = sorted(glob.glob(f"{shard_dir}/shard_*.pt"))
        if max_shards:
            self.paths = self.paths[:max_shards]
        if not self.paths:
            raise FileNotFoundError(f"shard がありません: {shard_dir}")
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.epoch_passes = 0.0
        self._per_pass = None  # 1パスのレコード数（初回パスで確定）

    def _load(self, path: str) -> list[dict]:
        payload = torch.load(path, weights_only=False)
        if payload.get("schema") != SCHEMA_PRETRAIN:
            raise ValueError(f"schema不一致: {path}")
        return payload["samples"]

    def __iter__(self) -> Iterator[list[dict]]:
        q: queue.Queue = queue.Queue(maxsize=2)

        def producer() -> None:
            while True:
                order = list(self.paths)
                self.rng.shuffle(order)
                for p in order:
                    q.put(self._load(p))
                q.put(None)  # パス境界マーカ

        th = threading.Thread(target=producer, daemon=True)
        th.start()
        seen_this_pass = 0
        while True:
            payload = q.get()
            if payload is None:
                if self._per_pass is None:
                    self._per_pass = seen_this_pass
                seen_this_pass = 0
                continue
            idx = list(range(len(payload)))
            self.rng.shuffle(idx)
            for start in range(0, len(idx), self.batch_size):
                chosen = idx[start:start + self.batch_size]
                if len(chosen) < self.batch_size // 2:
                    continue  # 端数の小バッチは捨てる（統計を安定させる）
                seen_this_pass += len(chosen)
                if self._per_pass:
                    self.epoch_passes += len(chosen) / self._per_pass
                yield [payload[i] for i in chosen]


def load_all_samples(pattern: str, schema: str | None = None,
                     limit: int | None = None) -> list[dict]:
    """shard 群を全量 RAM に読む（蒸留データ用・約10GB）。"""
    out: list[dict] = []
    for path in sorted(glob.glob(pattern)):
        payload = torch.load(path, weights_only=False)
        if schema and payload.get("schema") != schema:
            raise ValueError(f"schema不一致: {path}: {payload.get('schema')}")
        out.extend(payload["samples"])
        if limit and len(out) >= limit:
            return out[:limit]
    return out
