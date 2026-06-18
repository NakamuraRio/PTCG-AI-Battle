"""Kaggle提出用エージェント（軽量推論のみ）。

学習コードに依存せず torch + numpy だけで動く。提出環境の入出力規約は
コンペのSDK仕様に合わせて agent_fn を調整する（現状は契約の雛形）。
非常時は必ず合法手のフォールバックを返す。
"""
from __future__ import annotations
import numpy as np

try:
    import torch
    from ptcg_rl.agents.policy import MaskedActorCritic  # 提出時は重みのみで再構成も可
    _TORCH = True
except Exception:  # noqa: BLE001
    _TORCH = False

_CKPT = "models/policy_latest.pt"
_net = None


def _lazy_load(obs_dim: int, num_actions: int):
    global _net
    if _net is None and _TORCH:
        _net = MaskedActorCritic(obs_dim, num_actions)
        try:
            _net.load_state_dict(torch.load(_CKPT, map_location="cpu"))
        except Exception:  # noqa: BLE001
            _net = None  # 重み無し -> フォールバック
        else:
            _net.eval()
    return _net


def agent_fn(observation, action_mask):
    """観測と合法手マスク -> 行動index。"""
    obs = np.asarray(observation, dtype=np.float32)
    mask = np.asarray(action_mask, dtype=bool)
    net = _lazy_load(obs.shape[-1], mask.shape[-1])
    if net is not None:
        import torch
        o = torch.as_tensor(obs).unsqueeze(0)
        m = torch.as_tensor(mask).unsqueeze(0)
        action, _, _ = net.act(o, m, deterministic=True)
        return int(action.item())
    legal = np.flatnonzero(mask)            # フォールバック: 合法手ランダム
    return int(np.random.choice(legal)) if legal.size else 0
