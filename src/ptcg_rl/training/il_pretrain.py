"""行動クローン(Behavioral Cloning) によるpolicy温め初期化。

提供高評価リプレイの (obs, action, mask) を教師に、マスク付きCEで方策を学習。
得られた重みを PPO の初期値に使うと、ゼロからの探索を大幅短縮できる。
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F

from ..agents.policy import MaskedActorCritic, _NEG_INF
from ..data.replays import ReplayDataset
from ..utils.logging import get_logger

log = get_logger("il")


def behavioral_cloning(net: MaskedActorCritic, dataset: ReplayDataset,
                       epochs: int = 10, batch_size: int = 512, lr: float = 1e-3,
                       device: str = "cpu", save_path: Optional[str] = None) -> MaskedActorCritic:
    if len(dataset) == 0:
        raise ValueError("リプレイが空。data/raw/replays/ を確認（data/README.md 参照）。")
    net = net.to(device).train()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for ep in range(epochs):
        total, nb = 0.0, 0
        for batch in dataset.batches(batch_size):
            obs = torch.as_tensor(np.stack([t.obs for t in batch]),
                                  dtype=torch.float32, device=device)
            act = torch.as_tensor([t.action for t in batch],
                                  dtype=torch.long, device=device)
            mask = torch.as_tensor(np.stack([t.action_mask for t in batch]),
                                   dtype=torch.bool, device=device)
            logits, _ = net(obs, mask)
            logits = torch.where(mask, logits, torch.full_like(logits, _NEG_INF))
            loss = F.cross_entropy(logits, act)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            nb += 1
        log.info("IL epoch %d/%d  loss=%.4f", ep + 1, epochs, total / max(nb, 1))
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), save_path)
        log.info("saved IL init -> %s", save_path)
    return net
