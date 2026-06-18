"""ロガー + TensorBoard の薄いラッパ。"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional

_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def get_logger(name: str = "ptcg_rl", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter(_FMT))
        logger.addHandler(h)
        logger.setLevel(level)
    return logger


class TBLogger:
    """SummaryWriterの遅延生成ラッパ。tensorboard未導入でも落ちない。"""

    def __init__(self, log_dir: str | Path) -> None:
        self.log_dir = Path(log_dir)
        self._writer = None

    @property
    def writer(self):
        if self._writer is None:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.log_dir.mkdir(parents=True, exist_ok=True)
                self._writer = SummaryWriter(str(self.log_dir))
            except Exception:  # noqa: BLE001
                self._writer = False  # 利用不可フラグ
        return self._writer

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        if self.writer:
            self.writer.add_scalar(tag, value, step)

    def close(self) -> None:
        if self.writer:
            self.writer.close()
