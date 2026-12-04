from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from dreamnav.config import EnvConfig
from dreamnav.dream import DreamVecEnv, StartWindows
from dreamnav.model import GRUWorldModel
from dreamnav.speed import env_throughput

FIXTURE = Path(__file__).parent / "fixtures" / "dream" / "challenge" / "train"


class Counting(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (4,), np.float32)
    steps = 0

    def reset(self, *, seed=None, options=None):
        return np.zeros(2, np.float32), {}

    def step(self, action):
        assert action.shape == (4,) and np.abs(action).max() <= 1
        Counting.steps += 1
        return np.zeros(2, np.float32), 0.0, False, False, {}


def test_counts_warmup_plus_timed_steps_and_calls_sync():
    Counting.steps = 0
    calls = []
    # fake clock = number of single-env steps so far: the timed window must cover exactly 2 * 30 steps
    result = env_throughput(DummyVecEnv([Counting, Counting]), steps=30, warmup=5, sync=lambda: calls.append(1),
                            clock=lambda: float(Counting.steps))
    assert Counting.steps == 2 * 35 and len(calls) == 2
    assert result["steps"] == 30 and result["num_envs"] == 2
    assert result["seconds"] == 60.0 and result["transitions_per_second"] == 1.0


def test_runs_on_the_dream():
    env = DreamVecEnv(GRUWorldModel().eval(), StartWindows([FIXTURE], subgoal=True), EnvConfig(scenario="challenge"),
                      n_envs=8, calibration=(0.0, -50.0))
    assert env_throughput(env, steps=10, warmup=2)["num_envs"] == 8
