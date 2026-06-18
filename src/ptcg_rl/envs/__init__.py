"""環境パッケージ。make_env で名前から環境を生成。"""
from __future__ import annotations
from .dummy_env import DummyPTCGEnv


def make_env(name: str = "dummy", **kwargs):
    """名前で環境を生成。

    - "dummy": SDK/データ不要のスモーク用対戦環境
    - "ptcg" : 実シミュレータSDKを sdk_adapter 経由でラップ（要データ取得）
    """
    if name == "dummy":
        return DummyPTCGEnv(**kwargs)
    if name == "ptcg":
        from .ptcg_env import PTCGEnv
        return PTCGEnv(**kwargs)
    raise ValueError(f"unknown env: {name!r}")


__all__ = ["make_env", "DummyPTCGEnv"]
