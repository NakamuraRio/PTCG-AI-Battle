"""Phi evaluation script smoke tests."""
from __future__ import annotations

import argparse
import json

import torch

from ptcg_rl.soft_distill_v3.model import ModelConfig, SoftDistillV3


def test_eval_phi_writes_json_and_markdown(tmp_path):
    from scripts.eval_phi import evaluate_phi, write_markdown
    from test_soft_distill_v3 import _sample

    samples = [_sample(i) for i in range(8)]
    for i, sample in enumerate(samples):
        sample["game_id"] = i // 2
        sample["side"] = i % 2
        sample["decision_index"] = i
        sample["turn"] = i % 6
        sample["value"] = 1.0 if i % 3 else -1.0
        sample["won"] = sample["value"] > 0
    shard = tmp_path / "shard_000.pt"
    torch.save({"schema": "test", "samples": samples}, shard)

    net = SoftDistillV3(ModelConfig(value_output="prob"))
    checkpoint = tmp_path / "phi.pt"
    torch.save(net.checkpoint(), checkpoint)

    args = argparse.Namespace(
        checkpoint=str(checkpoint),
        expert_glob=str(tmp_path / "shard_*.pt"),
        out=str(tmp_path / "metrics.json"),
        out_md=None,
        history_events=96,
        val_split=0.5,
        seed=0,
        gamma=0.997,
        batch_size=4,
        device="cpu",
    )
    metrics = evaluate_phi(args)
    out = tmp_path / "metrics.json"
    out.write_text(json.dumps(metrics), encoding="utf-8")
    md = tmp_path / "metrics.md"
    write_markdown(metrics, md)

    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["overall"]["n"] > 0
    assert "turn1_4" in loaded["turn_bins"]
    assert "ece" in loaded["overall"]
    assert "delta_phi" in loaded
    assert md.exists()
