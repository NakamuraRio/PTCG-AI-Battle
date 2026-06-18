"""環境パッケージ。

- dummy: SDK/データ不要のスモーク用（PPO配線テスト）
- ptcg : 実シミュレータSDK(cg)を包んだ自己対戦ドライバ
"""
from __future__ import annotations
from .dummy_env import DummyPTCGEnv


def make_env(name: str = "dummy", **kwargs):
    if name == "dummy":
        return DummyPTCGEnv(**kwargs)
    raise ValueError(f"unknown gym-style env: {name!r}（実環境は play_game を使用）")


# 実SDK自己対戦API（重い import を避けるため遅延公開）
def __getattr__(name):  # PEP 562
    if name in {"PTCGGame", "play_game", "random_policy", "load_deck",
                "Decision", "GameResult", "Policy"}:
        from . import ptcg_env
        return getattr(ptcg_env, name)
    raise AttributeError(name)


__all__ = ["make_env", "DummyPTCGEnv", "PTCGGame", "play_game",
           "random_policy", "load_deck", "Decision", "GameResult"]
