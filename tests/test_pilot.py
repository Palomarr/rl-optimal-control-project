import numpy as np

from dreamnav.config import EnvConfig
from dreamnav.data import PathPilot, guided_action, repel_and_command
from dreamnav.env import DreamNavEnv

STRAIGHT = np.column_stack([np.arange(35) * .06, np.zeros(35)])                 # (0, 0) .. (2.04, 0)
CORNER = np.array([[0, 0], [.06, 0], [.12, 0], [.18, 0]] + [[.18, .06 * k] for k in range(1, 30)])


class StubEnv:
    def __init__(self, paths, goals):
        self.paths, self.goals, self.goal_index, self.config = paths, np.array(goals, float), 0, EnvConfig()
        self.position = np.array([0, 0, 1.0])

    def _state(self):
        state = np.zeros(20)
        state[:3] = self.position
        return state


def clear_obs():
    obs = np.zeros(44, np.float32)
    obs[:32] = 5.0
    return obs


def test_follows_the_look_ahead_point_on_a_straight_path():
    pilot = PathPilot(StubEnv([STRAIGHT], [[2.04, 0, 1]]))
    assert np.allclose(pilot.action(clear_obs()), [.75, 0, 0, 0], atol=1e-3)


def test_look_ahead_is_measured_along_the_path():
    # 0.42 m of arc from the start is the point (.18, .24): neither the next point nor the last one.
    pilot = PathPilot(StubEnv([CORNER], [[.18, 1.74, 1]]))
    assert np.allclose(pilot.action(clear_obs()), [.45, .6, 0, 0], atol=1e-3)


def test_speed_tapers_near_the_goal():
    env = StubEnv([STRAIGHT], [[2.04, 0, 1]])
    pilot = PathPilot(env)
    for x in (0, 1.0, 1.74):
        env.position = np.array([x, 0, 1.0])
        action = pilot.action(clear_obs())
    assert np.allclose(action, [.24375, 0, 0, 0], atol=1e-3)                  # .65 * .3 m / .8


def test_index_never_decreases_and_resets_on_a_new_leg():
    env = StubEnv([STRAIGHT, STRAIGHT], [[2.04, 0, 1], [2.04, 0, 1]])
    pilot = PathPilot(env)
    seen = []
    for x in (0, .5, .3):
        env.position = np.array([x, 0, 1.0])
        pilot.action(clear_obs())
        seen.append(pilot.index)
    assert seen == [0, 8, 8]
    env.goal_index = 1
    env.position = np.array([0, 0, 1.0])
    pilot.action(clear_obs())
    assert pilot.leg == 1 and pilot.index == 0


def test_window_limits_how_far_the_index_can_jump():
    env = StubEnv([STRAIGHT], [[2.04, 0, 1]])
    pilot = PathPilot(env)
    env.position = np.array([1.74, 0, 1.0])
    pilot.action(clear_obs())
    assert pilot.index == 20


def test_repel_and_command_matches_guided_action():
    rng = np.random.default_rng(0)
    config = EnvConfig()
    for _ in range(20):
        obs = np.zeros(44, np.float32)
        obs[:32] = rng.uniform(.09, 1.5, 32)
        obs[35:38] = rng.uniform(-.5, .5, 3)
        obs[41:44] = rng.uniform(-3, 3, 3)
        velocity = .65 * obs[41:44].astype(float)
        norm = np.linalg.norm(velocity)
        if norm > .6:
            velocity *= .6 / norm
        before = velocity.copy()
        action = repel_and_command(velocity, obs, config)
        assert action.dtype == np.float32 and action.shape == (4,)
        assert np.allclose(action, guided_action(obs, config), atol=1e-6)
        assert np.array_equal(velocity, before)


def test_pilot_completes_real_layouts():
    env = DreamNavEnv(EnvConfig(scenario="challenge"))
    successes = 0
    try:
        for seed in range(1_000_000, 1_000_005):
            obs, info = env.reset(seed=seed)
            pilot = PathPilot(env)
            terminated = truncated = False
            while not (terminated or truncated):
                obs, _, terminated, truncated, info = env.step(pilot.action(obs))
            successes += bool(info["is_success"])
    finally:
        env.close()
    assert successes >= 3
