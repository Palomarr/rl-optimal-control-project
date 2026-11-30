from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dreamnav import route_subgoals as R
from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.env import DreamNavEnv
from dreamnav.evaluate import evaluate
from dreamnav.model import GRUWorldModel

PATH = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
SMALL = dict(horizon=2, candidates=4, elites=2, iterations=1)


def test_arc_and_point_at():
    assert R.arc_lengths(PATH).tolist() == [0.0, 1.0, 2.0]
    assert R.point_at(PATH, 1.5) == pytest.approx([1.0, 0.5])
    assert R.point_at(PATH, 5.0) == pytest.approx([1.0, 1.0])
    assert R.point_at(PATH, -1.0) == pytest.approx([0.0, 0.0])
    duplicate = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    assert R.point_at(duplicate, 0.5) == pytest.approx([0.5, 0.0])


def test_project_forward_is_monotone():
    assert R.project_forward(PATH, np.array([0.5, 0.2]), 0.0) == pytest.approx(0.5)
    assert R.project_forward(PATH, np.array([0.5, 0.2]), 1.2) == pytest.approx(1.2)
    assert R.project_forward(PATH, np.array([1.3, 0.6]), 0.0) == pytest.approx(1.6)


def test_subgoal_lookahead_and_end():
    point, arc = R.subgoal(PATH, np.array([1.0, 1.0, 1.4]), np.array([0.0, 0.0, 1.0]), 0.0, 0.8)
    assert point == pytest.approx([0.8, 0.0, 1.4]) and arc == pytest.approx(0.0)
    point, arc = R.subgoal(PATH, np.array([1.0, 1.0, 1.4]), np.array([0.5, 0.0, 1.0]), 0.0, 0.8)
    assert point == pytest.approx([1.0, 0.3, 1.4]) and arc == pytest.approx(0.5)
    point, arc = R.subgoal(PATH, np.array([1.0, 1.0, 1.4]), np.array([1.0, 0.5, 1.0]), 0.0, 0.8)
    assert point == pytest.approx([1.0, 1.0, 1.4]) and arc == pytest.approx(1.5)


def checkpoint_file(tmp_path):
    torch.manual_seed(0)
    checkpoint = tmp_path / "world.pt"
    torch.save({"model": GRUWorldModel().state_dict(), "env_config": asdict(EnvConfig()), "train_transitions": 0}, checkpoint)
    return checkpoint


def test_arc_is_carried_position_is_copied_and_update_sees_the_substituted_obs(tmp_path):
    controller = R.RouteSubgoalController("mpc+subgoal", EnvConfig(scenario="challenge"), checkpoint_file(tmp_path),
                                          MPCConfig(**SMALL))
    acted, observed = [], []
    controller.planner.act = lambda obs: acted.append(obs.copy()) or np.zeros(4, dtype=np.float32)
    controller.planner.observe_transition = lambda obs, action, goal_changed=False: observed.append(obs.copy())
    env = SimpleNamespace(paths=[PATH], goals=np.array([[1.0, 1.0, 1.4]]))
    obs = np.zeros(44, dtype=np.float32)
    obs[:32] = 5.0
    controller.reset()
    info = {"position": np.array([0.0, 0.0, 1.0]), "waypoints_reached": 0, "goal_changed": False}
    controller.set_context(env, info)
    info["position"][:] = [1.0, 0.5, 1.0]               # a stored reference would see this; the copy must not
    action = controller.act(obs)
    assert acted[-1][41:44] == pytest.approx([0.8, 0.0, 0.4], abs=1e-6)
    controller.update(obs, action, info)
    assert observed[-1][41:44] == pytest.approx(acted[-1][41:44])
    controller.set_context(env, {"position": np.array([1.0, 0.5, 1.0]), "waypoints_reached": 0})
    controller.act(obs)
    assert controller.arc == pytest.approx(1.5)
    controller.set_context(env, {"position": np.array([0.0, 0.0, 1.0]), "waypoints_reached": 0})
    controller.act(obs)                                 # same leg: the stored arc 1.5 is the floor
    assert controller.arc == pytest.approx(1.5)
    assert acted[-1][41:44] == pytest.approx([1.0, 1.0, 0.4], abs=1e-6)


def test_controller_substitutes_goal_and_resets_arc_on_leg_change(tmp_path):
    config = EnvConfig(scenario="challenge")
    controller = R.RouteSubgoalController("mpc+subgoal", config, checkpoint_file(tmp_path), MPCConfig(**SMALL))
    seen = []
    controller.planner.act = lambda obs: seen.append(obs.copy()) or np.zeros(4, dtype=np.float32)
    env = DreamNavEnv(config)
    try:
        obs, info = env.reset(seed=900_500)
        controller.reset()
        controller.set_context(env, info)
        controller.act(obs)
        expected, _ = R.subgoal(env.paths[0], env.goals[0], info["position"], 0.0)
        assert seen[0][41:44] == pytest.approx(expected - info["position"], abs=1e-5)
        assert seen[0][:41].tolist() == obs[:41].tolist()
        assert controller.last_record["subgoal"] == pytest.approx(expected)
        controller.arc = 0.7
        controller.set_context(env, dict(info, waypoints_reached=1))
        assert controller.arc == 0.0
    finally:
        env.close()
    assert R.RouteSubgoalController.privileged == ("map A* path", "true position")


def test_summary_declares_the_privilege(tmp_path):
    result = evaluate(EnvConfig(scenario="challenge", max_steps=3), tmp_path / "out", ["mpc+subgoal"],
                      checkpoint_file(tmp_path), mpc_config=MPCConfig(**SMALL), episodes=1, split="train",
                      layout_offset=900_500)
    assert result["privileged"] == ["map A* path", "true position"] and result["arm"] == "mpc+subgoal"


def test_point_at_skips_a_zero_length_first_segment_at_arc_zero():
    duplicate = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    assert R.point_at(duplicate, 0.0) == pytest.approx([0.0, 0.0])


def test_name_is_checked_obs_is_not_written_and_reset_clears_the_arc(tmp_path):
    checkpoint = checkpoint_file(tmp_path)
    with pytest.raises(ValueError, match=r"mpc\+subgoal arm"):
        R.RouteSubgoalController("mpc", EnvConfig(scenario="challenge"), checkpoint, MPCConfig(**SMALL))
    controller = R.RouteSubgoalController("mpc+subgoal", EnvConfig(scenario="challenge"), checkpoint, MPCConfig(**SMALL))
    acted = []
    controller.planner.act = lambda obs: acted.append(obs.copy()) or np.zeros(4, dtype=np.float32)
    env = SimpleNamespace(paths=[PATH], goals=np.array([[1.0, 1.0, 1.4]]))
    obs = np.arange(44, dtype=np.float32) + 1.0
    before = obs.copy()
    controller.reset()
    controller.set_context(env, {"position": np.array([1.0, 0.5, 1.0]), "waypoints_reached": 0})
    controller.act(obs)
    assert obs.tolist() == before.tolist()              # the caller's array is not written
    assert acted[-1][:41].tolist() == before[:41].tolist()
    assert controller.arc == pytest.approx(1.5)
    controller.reset()                                  # next episode starts on the same leg index
    assert controller.arc == 0.0 and controller.leg is None and controller.current_subgoal is None
    controller.set_context(env, {"position": np.array([0.0, 0.0, 1.0]), "waypoints_reached": 0})
    controller.act(obs)
    assert controller.arc == pytest.approx(0.0)


def test_module_docstring_declares_the_map_and_position_privilege():
    assert "A* path" in R.__doc__ and "true position" in R.__doc__ and "privileged" in R.__doc__


def test_each_leg_uses_its_own_path_and_waypoint(tmp_path):
    controller = R.RouteSubgoalController("mpc+subgoal", EnvConfig(scenario="challenge"), checkpoint_file(tmp_path),
                                          MPCConfig(**SMALL))
    acted = []
    controller.planner.act = lambda obs: acted.append(obs.copy()) or np.zeros(4, dtype=np.float32)
    second = np.array([[1.0, 1.0], [1.0, 3.0], [3.0, 3.0]])
    env = SimpleNamespace(paths=[PATH, second], goals=np.array([[1.0, 1.0, 1.4], [3.0, 3.0, 0.9]]))
    obs = np.zeros(44, dtype=np.float32)
    obs[:32] = 5.0
    controller.reset()
    controller.set_context(env, {"position": np.array([1.0, 0.5, 1.0]), "waypoints_reached": 0})
    controller.act(obs)
    controller.set_context(env, {"position": np.array([1.0, 1.0, 1.0]), "waypoints_reached": 1})
    controller.act(obs)
    assert controller.arc == pytest.approx(0.0)
    assert controller.current_subgoal == pytest.approx([1.0, 1.8, 0.9])
    assert acted[-1][41:44] == pytest.approx([0.0, 0.8, -0.1], abs=1e-6)
