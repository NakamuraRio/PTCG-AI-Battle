"""dummy_env のGymnasium API準拠 + マスク整合のスモーク。"""
import numpy as np
from ptcg_rl.envs import make_env


def test_reset_and_step_contract():
    env = make_env("dummy", obs_dim=32, num_actions=8)
    obs, info = env.reset(seed=0)
    assert obs.shape == (32,)
    mask = info["action_mask"]
    assert mask.shape == (8,) and mask.dtype == bool and mask.any()
    # 合法手のみ選んで1エピソード完走できる
    done = False
    steps = 0
    while not done and steps < 1000:
        legal = np.flatnonzero(mask)
        obs, r, term, trunc, info = env.step(int(legal[0]))
        mask = info["action_mask"]
        done = term or trunc
        steps += 1
    assert done


def test_illegal_action_penalized():
    env = make_env("dummy", obs_dim=8, num_actions=4)
    _, info = env.reset(seed=1)
    mask = info["action_mask"]
    illegal = np.flatnonzero(~mask)
    if illegal.size:
        _, r, _, _, info = env.step(int(illegal[0]))
        assert r < 0 and info.get("illegal")
