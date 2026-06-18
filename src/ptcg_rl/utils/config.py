"""YAML設定の読込。ネストしたdictへ属性アクセスできる薄いラッパ。"""
from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml


class Config(dict):
    """dict + 属性アクセス（cfg.ppo.lr のように辿れる）。"""

    def __getattr__(self, key: str) -> Any:
        try:
            val = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        return Config(val) if isinstance(val, dict) else val

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Config(data)
