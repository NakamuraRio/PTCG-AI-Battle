"""実シミュレータSDKをラップする本番環境（雛形）。

dummy_env と同じ契約（Gymnasium API + action_masks）を満たすことで、
学習・評価コードを一切変更せず dummy から差し替え可能にする。
中身は sdk_adapter が確定するまで未実装。
"""
from __future__ import annotations
from typing import Optional
import gymnasium as gym

from . import sdk_adapter


class PTCGEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sdk_path: str = "data/raw/sdk", **kwargs) -> None:
        super().__init__()
        # 実SDK導入時にここで load_sdk し observation/action space を確定する
        self._sdk = sdk_adapter.load_sdk(sdk_path)  # 現状 SDKNotAvailable を送出
        raise NotImplementedError(
            "PTCGEnv は実SDK導入後に実装。それまでは env=dummy を使用。"
        )

    def action_masks(self):
        return sdk_adapter.legal_action_mask(self._state)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError
