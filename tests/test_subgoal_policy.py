"""Phase 12 T4: SubgoalObservation equals RouteSubgoalController; new controllers fly."""
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.data import PathPilot
from dreamnav.env import DreamNavEnv
from dreamnav.evaluate import Controller, evaluate
from dreamnav.model import GRUWorldModel
from dreamnav.policy import PolicyMLP, load_policy, normalize, save_policy
from dreamnav.route_subgoals import (
    RouteSubgoalController,
    SubgoalObservation,
    SubgoalPolicyController,
)

LAYOUT = 900_501  # T1 fixture pilot layout: PathPilot crosses at least one leg on it
SMALL = {"horizon": 2, "candidates": 4, "elites": 2, "iterations": 1}
MEAN, STD = torch.arange(44.0) * 0.01, torch.full((44,), 2.0)  # non-trivial, so normalisation is observable


def world_file(tmp_path):
    path = tmp_path / "world.pt"
    torch.save({"model": GRUWorldModel().state_dict(), "env_config": asdict(EnvConfig()), "train_transitions": 0}, path)
    return path


def test_subgoal_observation_equals_route_controller_step_by_step(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=400)
    controller = RouteSubgoalController("mpc+subgoal", config, world_file(tmp_path), MPCConfig(**SMALL), 0)
    controller.planner.act = lambda obs: np.zeros(4, dtype=np.float32)
    # the fly-time path: SubgoalPolicyController must feed the policy the same substituted obs, normalised
    flier = SubgoalPolicyController("policy+subgoal", config, policy_dir(tmp_path / "pol", config), MPCConfig(**SMALL), 0)
    seen, inner = [], flier.policy
    flier.policy = lambda x: (seen.append(x.detach().clone()), inner(x))[1]
    env, wrapped = DreamNavEnv(config), SubgoalObservation(DreamNavEnv(config))
    try:
        obs, info = env.reset(seed=LAYOUT)
        wobs, winfo = wrapped.reset(seed=LAYOUT)
        controller.reset()
        flier.reset()
        pilot = PathPilot(env)
        legs, differ = set(), 0
        for _ in range(400):
            np.testing.assert_array_equal(winfo["position"], info["position"])
            controller.set_context(env, info)
            controller.act(obs)
            np.testing.assert_array_equal(wobs, controller.substituted)
            flier.set_context(env, info)
            flier.act(obs)
            assert torch.equal(seen[-1], normalize(torch.as_tensor(wobs[None]), MEAN, STD, 10.0))
            differ += int(not np.allclose(controller.current_subgoal, env.goals[info["waypoints_reached"]]))
            legs.add(int(info["waypoints_reached"]))
            action = pilot.action(obs)
            obs, _, terminated, truncated, info = env.step(action)
            wobs, _, _, _, winfo = wrapped.step(action)
            if terminated or truncated:
                break
        assert len(legs) >= 2 and differ >= 20 and len(seen) >= 20
    finally:
        env.close()
        wrapped.close()
        controller.close()
        flier.close()


def test_subgoal_observation_refuses_non_challenge():
    env = DreamNavEnv(EnvConfig(scenario="sparse"))
    try:
        with pytest.raises(ValueError, match="challenge"):
            SubgoalObservation(env)
    finally:
        env.close()


def ppo_dir(tmp_path, config):
    tmp_path.mkdir(parents=True, exist_ok=True)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    venv = VecNormalize(DummyVecEnv([lambda: DreamNavEnv(config)]), training=False, norm_reward=False)
    PPO("MlpPolicy", venv, n_steps=8, batch_size=8, seed=0, device="cpu").save(tmp_path / "ppo")
    venv.save(tmp_path / "vecnormalize.pkl")
    venv.close()
    (tmp_path / "training.json").write_text(json.dumps({"env_config": asdict(config), "train_transitions": 0}))
    return tmp_path / "ppo.zip"


def policy_dir(tmp_path, config):
    tmp_path.mkdir(parents=True, exist_ok=True)
    save_policy(tmp_path / "policy.pt", PolicyMLP(), MEAN, STD)
    (tmp_path / "training.json").write_text(json.dumps({"env_config": asdict(config), "train_transitions": 7}))
    return tmp_path / "policy.pt"


def test_plain_controller_refuses_subgoal_policy_names(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=3)
    with pytest.raises(ValueError, match="SubgoalPolicyController"):
        Controller("ppo+subgoal", config, ppo_dir(tmp_path, config))


def test_policy_round_trip(tmp_path):
    policy = PolicyMLP()
    save_policy(tmp_path / "p.pt", policy, torch.arange(44.0), torch.full((44,), 2.0))
    loaded, mean, std, clip = load_policy(tmp_path / "p.pt")
    x = torch.randn(3, 44)
    assert torch.equal(loaded(x), policy(x)) and torch.equal(mean, torch.arange(44.0)) and clip == 10.0
    assert torch.equal(std, torch.full((44,), 2.0)) and not loaded.training
    assert loaded(x).abs().max() <= 1.0
    assert torch.equal(normalize(x * 100, mean, std), ((x * 100 - mean) / std).clamp(-10, 10))


def test_policy_controller_acts_on_the_normalised_obs(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=3)
    controller = Controller("policy", config, policy_dir(tmp_path, config))
    obs = np.linspace(-30, 30, 44).astype(np.float32)
    with torch.no_grad():
        expected = controller.policy(((torch.as_tensor(obs[None]) - MEAN) / STD).clamp(-10, 10))[0].numpy()
    action = controller.act(obs)
    assert action.dtype == np.float32 and action.shape == (4,)
    np.testing.assert_array_equal(action, expected)
    controller.close()


@pytest.mark.parametrize("name", ["ppo+subgoal", "policy", "policy+subgoal"])
def test_new_controllers_fly_one_episode(tmp_path, name):
    config = EnvConfig(scenario="challenge", max_steps=3)
    ppo = ppo_dir(tmp_path / "ppo", config) if name.startswith("ppo") else None
    policy = policy_dir(tmp_path / "pol", config) if name.startswith("policy") else None
    result = evaluate(config, tmp_path / "out", [name], ppo=ppo, policy=policy, episodes=1, split="train",
                      layout_offset=900_500)
    assert result["controllers"][name]["episodes"] == 1
    assert result["privileged"] == (["map A* path", "true position"] if name.endswith("+subgoal") else None)
    if name == "policy":
        assert result["controllers"][name]["training_transitions"] == 7
