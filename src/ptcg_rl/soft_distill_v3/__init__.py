"""Soft Rule-Score Distillation BC v3.

旧 Pointer BC/DAgger 系統とはデータ、モデル、チェックポイントを共有しない。
"""

from .features import SCHEMA_VERSION, HistoryTracker, encode_observation_v3
from .model import SoftDistillPolicy, SoftDistillV3

__all__ = [
    "SCHEMA_VERSION",
    "HistoryTracker",
    "encode_observation_v3",
    "SoftDistillPolicy",
    "SoftDistillV3",
]
