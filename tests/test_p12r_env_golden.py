"""Regression guard for phase 12r: DreamNavEnv reward, obs and termination stay byte-identical.

Write the fixtures once (T0) with: python tests/test_p12r_env_golden.py
"""
from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"
CASES = {
    "random": {"file": "p12r_env_golden.npz", "seed": 700500, "config": {"scenario": "challenge"}},
    "route": {"file": "p12r_env_golden_route.npz", "seed": 900501, "config": {"scenario": "challenge", "max_steps": 400}},
}


def run_episode(name):
    from dreamnav.config import EnvConfig
    from dreamnav.data import PathPilot
    from dreamnav.env import DreamNavEnv

    case = CASES[name]
    env = DreamNavEnv(EnvConfig(**case["config"]))
    try:
        obs, _ = env.reset(seed=case["seed"])
        actions = np.random.default_rng(0).uniform(-1, 1, (200, 4)) if name == "random" else None
        pilot = PathPilot(env) if name == "route" else None
        rows = {"obs": [obs], "reward": [0.0], "terminated": [False], "truncated": [False]}
        info = {}
        for step in range(200 if name == "random" else case["config"]["max_steps"]):
            action = actions[step] if name == "random" else pilot.action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            for key, value in zip(rows, (obs, reward, terminated, truncated)):
                rows[key].append(value)
            if terminated or truncated:
                break
    finally:
        env.close()
    return {key: np.asarray(value) for key, value in rows.items()}, info


@pytest.mark.parametrize("name", sorted(CASES))
def test_env_golden_episode_is_byte_identical(name):
    golden = np.load(FIXTURES / CASES[name]["file"])
    got, _ = run_episode(name)
    for key in ("obs", "reward", "terminated", "truncated"):
        assert got[key].dtype == golden[key].dtype, key
        assert np.array_equal(got[key], golden[key]), key


if __name__ == "__main__":
    for name in sorted(CASES):
        arrays, info = run_episode(name)
        steps = len(arrays["reward"]) - 1
        print(name, "steps", steps, "terminated", bool(arrays["terminated"][-1]), "info", info)
        if name == "route":
            assert info["waypoints_reached"] >= 1, "route golden reaches no waypoint: stop and report"
        np.savez(FIXTURES / CASES[name]["file"], **arrays)
