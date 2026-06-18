"""dummy_env上でPPOが数百stepエラーなく回ることを確認（CPUで十分）。"""
from ptcg_rl.utils import load_config, Config
from ptcg_rl.training import PPOTrainer


def _cfg() -> Config:
    return Config({
        "seed": 0, "device": "cpu",
        "env": {"name": "dummy", "obs_dim": 16, "num_actions": 6},
        "policy": {"hidden_dim": 32, "num_layers": 2},
        "ppo": {"total_steps": 256, "rollout_len": 128, "epochs": 2,
                "minibatch_size": 64, "gamma": 0.99, "gae_lambda": 0.95,
                "clip_eps": 0.2, "ent_coef": 0.01, "vf_coef": 0.5,
                "max_grad_norm": 0.5, "lr": 3.0e-4},
        "league": {"snapshot_every": 128, "pool_size": 3,
                   "opponent_sampling": "uniform"},
        "log": {"dir": "runs/_test", "save_dir": "models/_test",
                "save_every": 1000},
    })


def test_ppo_runs(tmp_path):
    cfg = _cfg()
    cfg["log"]["dir"] = str(tmp_path / "runs")
    cfg["log"]["save_dir"] = str(tmp_path / "models")
    trainer = PPOTrainer(cfg, env_name="dummy")
    trainer.train(total_steps=256)
    assert (tmp_path / "models" / "policy_latest.pt").exists()
    assert len(trainer.league) >= 1
