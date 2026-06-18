"""提供シミュレータSDK → Gymnasium への橋渡し（薄いアダプタ）。

SDKは現時点で未取得・API詳細未確定。実装が判明したらこのファイルだけを直す
（policy/PPO 本体には触れない）よう、結合点をここに閉じ込める。

TODO(実SDK導入時):
  1. data/raw/sdk/ から SDK を import
  2. reset/step を SDK のゲームループに接続
  3. encode_observation(): ゲーム状態 → 固定長 or 可変長の特徴量
     （cards.py の特徴量を利用して場/手札/トラッシュ等を符号化）
  4. legal_action_mask(): SDKの合法手判定 → bool配列
  5. 報酬設計: 勝敗(+終端報酬) を基本に、必要なら shaping を追加
"""
from __future__ import annotations
from typing import Any
import numpy as np


class SDKNotAvailable(RuntimeError):
    pass


def load_sdk(sdk_path: str = "data/raw/sdk"):
    """SDKを動的import。未取得なら明示的に失敗させる。"""
    raise SDKNotAvailable(
        "シミュレータSDK未取得。data/README.md の手順で data/raw/sdk/ に配置し、"
        "本関数を実SDKのimportに置き換えてください。"
    )


def encode_observation(game_state: Any) -> np.ndarray:  # noqa: ARG001
    """ゲーム状態 → 観測ベクトル。実装は実SDK確定後。"""
    raise NotImplementedError


def legal_action_mask(game_state: Any) -> np.ndarray:  # noqa: ARG001
    """合法手 → bool マスク。実装は実SDK確定後。"""
    raise NotImplementedError
