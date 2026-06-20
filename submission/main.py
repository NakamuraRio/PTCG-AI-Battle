"""Kaggle提出エージェント（PointerActorCritic 推論のみ）。

Kaggle の agent() 規約:
  - obs.select is None のとき: デッキ (60枚のカードID list) を返す
  - それ以外: 選択肢のインデックス list を返す
    (長さは obs.select.minCount 以上 maxCount 以下、重複なし)
"""
from __future__ import annotations
import os
import sys

# SDK (cg/) と ptcg_rl/ を提出パッケージのルートから参照できるように設定
_AGENT_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("PTCG_SDK_DIR", _AGENT_DIR)
if _AGENT_DIR not in sys.path:
    sys.path.insert(0, _AGENT_DIR)

import random
import torch
from ptcg_rl.agents.pointer_policy import PointerActorCritic, collate, sample_action
import ptcg_rl.features as F

_MODEL_PATH = os.path.join(_AGENT_DIR, "models", "policy_latest.pt")
_DECK_PATH  = os.path.join(_AGENT_DIR, "deck.csv")
_net = None


def _load_net() -> PointerActorCritic:
    global _net
    if _net is not None:
        return _net
    _net = PointerActorCritic()
    _net.load_state_dict(torch.load(_MODEL_PATH, map_location="cpu"))
    _net.eval()
    return _net


def _read_deck() -> list[int]:
    with open(_DECK_PATH) as f:
        return [int(line.strip()) for line in f if line.strip()][:60]


def agent(obs_dict: dict) -> list[int]:
    """Kaggle コンペ規約に準拠したエージェント関数。"""
    # 初期デッキ選択フェーズ
    if obs_dict.get("select") is None:
        return _read_deck()

    sel = obs_dict["select"]
    n_opts  = len(sel.get("option", []))
    min_cnt = int(sel.get("minCount", 1))
    max_cnt = int(sel.get("maxCount", 1))

    try:
        net = _load_net()
        fo = F.encode_observation(obs_dict)
        batch = collate([fo], "cpu")
        with torch.no_grad():
            logits, _ = net(batch)
            chosen, _ = sample_action(logits[0], batch.opt_mask[0], min_cnt, max_cnt)
        return chosen
    except Exception:
        # 万が一の fallback: 合法手からランダム
        k = min(max_cnt, n_opts)
        return random.sample(range(n_opts), k) if n_opts >= k else list(range(n_opts))
