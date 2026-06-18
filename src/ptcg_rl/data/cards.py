"""カードメタデータ（EN/JP Card Data CSV, 全1267種）のローダ。

カードID → 構造化特徴量 への変換を担う。観測符号化(sdk_adapter)で利用する。
CSVスキーマ詳細は README.md 参照。列名は配布CSVに合わせて _COLMAP を調整すること。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import pandas as pd

# 配布CSVの列名 → 内部キー（実CSV確認後に要調整）
_COLMAP = {
    "Card ID": "card_id",
    "Name": "name",
    "Category": "category",   # Pokemon / Trainer / Energy
    "Stage": "stage",
    "HP": "hp",
    "Type": "ptype",
    "Weakness": "weakness",
    "Resistance": "resistance",
    "Retreat": "retreat",
}


@dataclass
class CardDB:
    """カードID索引付きのカード表。"""
    df: pd.DataFrame
    _by_id: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if "card_id" in self.df.columns:
            self._by_id = {r["card_id"]: r for _, r in self.df.iterrows()}

    def __len__(self) -> int:
        return len(self.df)

    def get(self, card_id) -> Optional[pd.Series]:
        return self._by_id.get(card_id)

    @property
    def num_cards(self) -> int:
        return len(self.df)


def load_cards(csv_path: str | Path, lang: str = "en") -> CardDB:
    """Card Data CSV を読み込み CardDB を返す。"""
    df = pd.read_csv(csv_path)
    df = df.rename(columns={k: v for k, v in _COLMAP.items() if k in df.columns})
    return CardDB(df=df)
