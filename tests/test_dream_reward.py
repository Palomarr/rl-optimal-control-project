"""Phase 12 T1: dream reward, plausibility and batched subgoal against a recorded real challenge flight."""
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig
from dreamnav.dream import batched_subgoal, dream_reward, pad_paths, plausible_step
from dreamnav.layouts import challenge_layout
from dreamnav.route_subgoals import arc_lengths, point_at, subgoal

FIXTURE = Path(__file__).parent / "fixtures" / "dream" / "challenge" / "train"
CONFIG = EnvConfig(scenario="challenge")


def load(name):
    with np.load(FIXTURE / name) as archive:
        return {key: archive[key] for key in archive.files}


def leg_of(ep):
    return np.concatenate([[0], np.cumsum(ep["goal_changed"])[:-1]]).astype(int)


def test_fixture_is_what_the_tests_need():
    ep0, ep1 = load("episode-000000.npz"), load("episode-000001.npz")
    assert ep0["goal_changed"].any() and not ep0["collisions"].any()
    assert ep1["collisions"][-1] and ep1["terminated"][-1] and not ep1["goal_changed"].any()
    for ep in (ep0, ep1):
        assert str(ep["scenario"]) == "challenge"
        assert len(ep["rewards"]) == len(ep["actions"]) == len(ep["distance_before"])
        assert len(ep["positions"]) == len(ep["actions"]) + 1


@pytest.mark.parametrize("name", ["episode-000000.npz", "episode-000001.npz"])
def test_reward_equals_env_reward_on_logged_transitions(name):
    ep = load(name)
    steps = len(ep["actions"])
    before = torch.as_tensor(ep["distance_before"], dtype=torch.float64)
    # per-row float32 norm, then widened: the exact call DreamNavEnv.step makes (env.py:199, a 1-D float32 vector)
    after = torch.as_tensor(np.array([np.linalg.norm(row) for row in ep["next_observations"][:, 41:44]], dtype=np.float64))
    min_range = torch.as_tensor(ep["next_observations"][:, :32].astype(np.float64).min(axis=1))
    actions = torch.as_tensor(ep["actions"], dtype=torch.float64)
    previous = torch.cat([torch.zeros(1, 4, dtype=torch.float64), actions[:-1]])
    collision = torch.as_tensor(ep["collisions"])
    reached = (after < CONFIG.goal_radius) & ~collision
    reward = dream_reward(before, after, min_range, actions, previous, collision, reached, CONFIG)
    assert reward.dtype == torch.float64 and reward.shape == (steps,)
    np.testing.assert_allclose(reward.numpy(), ep["rewards"], rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", ["episode-000000.npz", "episode-000001.npz"])
def test_logged_positions_give_distance_before(name):
    ep = load(name)
    goals = ep["goals"][leg_of(ep)]
    distance = np.linalg.norm(goals - ep["positions"][:-1], axis=1)
    np.testing.assert_allclose(distance[1:], ep["distance_before"][1:], rtol=0, atol=1e-6)


def test_reward_accepts_float_collision_and_reached():
    one = torch.ones(1, dtype=torch.float64)
    zero4 = torch.zeros(1, 4, dtype=torch.float64)
    hard = dream_reward(one, one * .5, one * 5, zero4, zero4, torch.tensor([True]), torch.tensor([False]), CONFIG)
    soft = dream_reward(one, one * .5, one * 5, zero4, zero4, one, one * 0, CONFIG)
    assert float(hard) == pytest.approx(5 * .5 - 20 - .01) and float(soft) == pytest.approx(float(hard))


def test_plausible_accepts_every_logged_transition_and_rejects_each_term():
    ep = load("episode-000000.npz")
    fed = torch.as_tensor(ep["observations"])
    prediction = torch.as_tensor(ep["next_observations"])
    assert plausible_step(prediction, fed, torch.zeros(len(fed)), CONFIG).all()
    bad = prediction[:6].clone()
    bad[0, 41] += 0.7
    bad[1, 32:35] = torch.tensor([4.0, 0.0, 0.0])
    bad[2, 0] = -0.3
    bad[3, 0] = CONFIG.lidar_range + 0.6
    bad[4, 5] = float("nan")
    risk = torch.zeros(6)
    risk[5] = float("nan")
    assert plausible_step(bad, fed[:6], risk, CONFIG).tolist() == [False] * 6


def cases():
    rng = np.random.default_rng(0)
    paths, waypoints, positions, arcs = [], [], [], []
    for layout_id in (900_500, 900_501, 900_502):
        layout = challenge_layout(layout_id)
        for leg, path in enumerate(layout["paths"]):
            path = np.asarray(path, dtype=np.float64)
            total = float(arc_lengths(path)[-1])
            for _ in range(20):
                paths.append(path)
                waypoints.append(np.asarray(layout["goals"][leg], dtype=np.float64))
                arcs.append(rng.uniform(0, total))
                xy = point_at(path, rng.uniform(0, total)) + rng.normal(0, .3, 2)
                positions.append(np.r_[xy, rng.uniform(.5, 2.0)])
    # hand-made edges: zero-length segments, start arc past the end, point behind the start
    edge = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    for arc, xy in [(0.0, (0.5, 0.2)), (5.0, (1.5, 0.0)), (0.3, (-1.0, 0.0)), (1.1, (1.9, -0.1))]:
        paths.append(edge)
        waypoints.append(np.array([2.0, 0.0, 1.0]))
        arcs.append(arc)
        positions.append(np.array([*xy, 1.0]))
    return paths, waypoints, positions, arcs


def test_pad_paths_repeats_the_last_point():
    padded, lengths = pad_paths([np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])])
    assert padded.shape == (2, 3, 2) and padded.dtype == np.float64 and lengths.tolist() == [2, 3]
    assert padded[0, 2].tolist() == [1.0, 0.0]


def test_batched_subgoal_equals_numpy_subgoal():
    paths, waypoints, positions, arcs = cases()
    padded, _ = pad_paths(paths)
    point, arc = batched_subgoal(torch.as_tensor(padded), torch.as_tensor(np.array(waypoints)),
                                 torch.as_tensor(np.array(positions)), torch.as_tensor(np.array(arcs)))
    assert point.dtype == torch.float64 and point.shape == (len(paths), 3) and arc.shape == (len(paths),)
    for i in range(len(paths)):
        expected_point, expected_arc = subgoal(paths[i], waypoints[i], positions[i], arcs[i])
        np.testing.assert_allclose(point[i].numpy(), expected_point, rtol=0, atol=1e-9)
        assert abs(float(arc[i]) - expected_arc) < 1e-9
