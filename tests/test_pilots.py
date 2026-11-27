import json
import subprocess
import sys

import numpy as np
import pytest

from dreamnav.config import EnvConfig, layout_seed
from dreamnav.data import PathPilot, collect, guided_action, read_episodes
from dreamnav.env import DreamNavEnv, heading_rotation, lidar_directions
from dreamnav.pilots import (BasePilot, RandomPilot, RiskyPilot, YawPilot, choose_pilot, default_pilots,
                             make_pilot, parse_pilots)


class StubBase:
    label = "guided"

    def __init__(self):
        self.calls = 0

    def action(self, obs, noise):
        self.calls += 1
        return np.array([.1, .2, .3, .4]) + .2 * noise


def clear_obs(yaw=0.0):
    obs = np.zeros(44, np.float32)
    obs[:32] = 5.0
    obs[37] = yaw
    return obs


def test_default_and_parsed_specs():
    assert default_pilots("sparse") == [("random", .35), ("guided", .65)]
    assert default_pilots("challenge") == [("random", .35), ("astar", .65)]
    assert parse_pilots(None, "sparse") == default_pilots("sparse")
    assert parse_pilots("random:0.35,route:0.65", "challenge") == default_pilots("challenge")
    assert parse_pilots("risky:0.6,guided:0.2,yaw:0.2", "challenge") == [("risky", .6), ("guided", .2), ("yaw", .2)]
    assert parse_pilots("yaw:3", "sparse") == [("yaw", 3.0)]


@pytest.mark.parametrize("text", ["", "guided", "guided:x", "guided:0", "guided:-1", "warp:1", "guided:1:2",
                                  "guided:1,guided:1", "astar:1", "route:1", "guided:1,", "guided:nan",
                                  "guided:inf"])
def test_bad_specs_are_refused(text):
    with pytest.raises(ValueError):
        parse_pilots(text, "sparse")


def test_alias_duplicates_are_refused_on_challenge():
    with pytest.raises(ValueError):
        parse_pilots("route:1,astar:1", "challenge")


def test_choice_uses_cumulative_weights_in_the_order_given():
    spec = [("risky", .6), ("guided", .2), ("yaw", .2)]
    assert [choose_pilot(spec, u) for u in (0, .59, .6, .79, .81, .999999)] == [
        "risky", "risky", "guided", "guided", "yaw", "yaw"]
    assert choose_pilot(default_pilots("sparse"), .35) == "guided"
    assert choose_pilot(default_pilots("sparse"), np.nextafter(.35, 0)) == "random"
    assert choose_pilot([("guided", 2.0), ("yaw", 6.0)], .24) == "guided"
    assert choose_pilot([("guided", 2.0), ("yaw", 6.0)], .25) == "yaw"
    assert choose_pilot([("guided", 1.0)], 1.5) == "guided"
    # sequential np.sum, not Python's compensated sum: the second threshold is exactly .5
    assert choose_pilot([("random", .1), ("guided", .2), ("yaw", .3)], .5) == "yaw"


def test_random_and_base_pilots():
    noise = np.array([.5, -.5, .25, 1.0])
    assert RandomPilot().action(clear_obs(), noise) is noise and RandomPilot.label == "random"
    obs = clear_obs()
    obs[41:44] = [1.0, .5, 0]
    config = EnvConfig()
    pilot = BasePilot(None, config, "guided")
    assert pilot.label == "guided" and pilot.path is None
    assert np.array_equal(pilot.action(obs, noise), guided_action(obs, config) + .2 * noise)


def test_make_pilot_wraps_the_scenario_base_and_seeds_a_separate_stream():
    sparse = EnvConfig()
    assert isinstance(make_pilot("random", None, sparse, 3, 5), RandomPilot)
    assert make_pilot("guided", None, sparse, 3, 5).label == "guided"
    for name, kind in [("risky", RiskyPilot), ("yaw", YawPilot)]:
        pilot = make_pilot(name, None, sparse, 3, 5)
        assert isinstance(pilot, kind) and pilot.label == name
        assert isinstance(pilot.base, BasePilot) and pilot.base.label == "guided"
        assert pilot.rng.random() == np.random.default_rng([3, 5]).random()
    env = DreamNavEnv(EnvConfig(scenario="challenge"))
    try:
        env.reset(seed=900_000)
        pilot = make_pilot("risky", env, env.config, 0, 0)
        assert pilot.base.label == "astar" and isinstance(pilot.base.path, PathPilot)
        assert isinstance(make_pilot("astar", env, env.config, 0, 0).path, PathPilot)
    finally:
        env.close()


def test_excursion_flies_horizontally_toward_the_shortest_mid_ring_ray():
    base = StubBase()
    pilot = RiskyPilot(base, EnvConfig(), np.random.default_rng(0))
    noise = np.array([.5, -.5, 1.0, -1.0])
    for index, expected in [(8, [1, 0]), (10, [0, 1]), (20, [-1, 0]), (22, [0, -1])]:
        obs = clear_obs(yaw=np.pi / 2)
        obs[index] = .5
        obs[0] = obs[31] = .1                              # the +-45 degree rings are ignored
        pilot.remaining, pilot.excursion, pilot.speed = 5, True, .5
        action = pilot.action(obs, np.zeros(4))
        assert np.allclose(action, [.5 * expected[0], .5 * expected[1], 0, 0], atol=1e-6)
        pilot.remaining = 5
        assert np.allclose(pilot.action(obs, noise), action + .2 * noise, atol=1e-6)
    assert base.calls == 8 and pilot.remaining == 4


def test_risky_segments_last_one_to_three_seconds_and_three_in_ten_are_excursions():
    base = StubBase()
    pilot = RiskyPilot(base, EnvConfig(), np.random.default_rng(1))
    excursion, speed = [], []
    for _ in range(20_000):
        action = pilot.action(clear_obs(), np.zeros(4))
        excursion.append(pilot.excursion)
        speed.append(pilot.speed)
        if not pilot.excursion:
            assert np.array_equal(action, [.1, .2, .3, .4])
        else:
            assert action[2] == 0 and action[3] == 0
            assert np.linalg.norm(action[:2]) == pytest.approx(pilot.speed, abs=1e-6)
    assert base.calls == 20_000
    starts = np.r_[0, np.flatnonzero(np.diff(speed) != 0) + 1]        # speed is redrawn at every segment start
    lengths = np.diff(starts)
    assert lengths.min() == 10 and lengths.max() == 30
    assert min(speed) >= .3 and max(speed) <= 1.0
    fraction = np.mean([excursion[i] for i in starts])
    assert .25 < fraction < .35


def test_yaw_pilot_overwrites_only_the_yaw_channel_in_held_segments():
    base = StubBase()
    pilot = YawPilot(base, EnvConfig(), np.random.default_rng(2))
    noise = np.array([1.0, 1.0, 1.0, 1.0])
    actions = np.array([pilot.action(clear_obs(), noise) for _ in range(6000)])
    assert np.allclose(actions[:, :3], [.3, .4, .5]) and base.calls == 6000
    rates = actions[:, 3]
    assert rates.min() >= -1 and rates.max() <= 1 and .7 < (np.abs(rates) > .2).mean() < .9
    lengths = np.diff(np.r_[0, np.flatnonzero(np.diff(rates) != 0) + 1])
    assert lengths.min() == 10 and lengths.max() == 20


def legacy_collect(config, split, seed, episodes):
    """The action rule of collect() before the registry, kept verbatim as the reference."""
    env = DreamNavEnv(config)
    rng = np.random.default_rng(seed)
    result = []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=layout_seed(split, seed + episode))
            noise = np.zeros(4)
            exploratory = rng.random() < .35
            pilot = PathPilot(env) if config.scenario == "challenge" else None
            actions = []
            for step in range(config.max_steps):
                if step % 8 == 0:
                    noise = rng.uniform(-1, 1, 4) * [1, 1, .65, .6]
                action = noise if exploratory else (pilot.action(obs) if pilot else guided_action(obs, config)) + .2 * noise
                action = np.clip(action, -1, 1).astype(np.float32)
                obs, _, terminated, truncated, _ = env.step(action)
                actions.append(action)
                if terminated or truncated:
                    break
            result.append((np.asarray(actions), "random" if exploratory else ("astar" if pilot else "guided")))
    finally:
        env.close()
    return result


@pytest.mark.parametrize("scenario", ["sparse", "challenge"])
@pytest.mark.parametrize("explicit", [False, True])
def test_default_mix_reproduces_the_legacy_rule(tmp_path, scenario, explicit):
    config = EnvConfig(scenario=scenario, max_steps=60)
    text = {"sparse": "random:0.35,guided:0.65", "challenge": "random:0.35,route:0.65"}[scenario] if explicit else None
    manifest = collect(tmp_path, config, "train", transitions=500, seed=900_010, pilots=text)
    episodes = read_episodes(tmp_path / "train")
    expected = legacy_collect(config, "train", 900_010, len(episodes))
    base = "astar" if scenario == "challenge" else "guided"
    assert {label for _, label in expected} == {"random", base}
    for ep, (actions, label) in zip(episodes, expected):
        assert str(ep["pilot"]) == label and np.array_equal(ep["actions"], actions)
    assert manifest["pilot"] == {"sparse": "guided-local", "challenge": "astar-privileged"}[scenario]


def test_new_pilots_are_deterministic_and_labelled(tmp_path):
    config = EnvConfig(max_steps=40)
    first = collect(tmp_path / "a", config, "train", transitions=200, seed=900_020, pilots="risky:0.5,yaw:0.5")
    collect(tmp_path / "b", config, "train", transitions=200, seed=900_020, pilots="risky:0.5,yaw:0.5")
    a, b = read_episodes(tmp_path / "a/train"), read_episodes(tmp_path / "b/train")
    assert len(a) == len(b) and all(np.array_equal(x["actions"], y["actions"]) for x, y in zip(a, b))
    assert {str(ep["pilot"]) for ep in a} == {"risky", "yaw"}
    assert first["pilot"] == "mix" and set(first["transitions_by_pilot"]) == {"risky", "yaw"}
    assert all(np.abs(ep["actions"]).max() <= 1 and ep["actions"].dtype == np.float32 for ep in a)


def test_a_bad_spec_creates_nothing(tmp_path):
    with pytest.raises(ValueError):
        collect(tmp_path / "x", EnvConfig(), "train", transitions=10, pilots="astar:1")
    assert not (tmp_path / "x").exists()


def test_real_excursion_closes_on_the_nearest_surface():
    config = EnvConfig()
    env = DreamNavEnv(config)
    try:
        obs, _ = env.reset(seed=900_001)
        for _ in range(20):                                # yaw away from zero so the frames matter
            obs, *_ = env.step(np.array([0, 0, 0, 1], np.float32))
        assert abs(obs[37]) > .8
        pilot = make_pilot("risky", env, config, 0, 0)
        before = float(obs[8:24].min())
        collided = False
        for _ in range(8):
            pilot.remaining, pilot.excursion, pilot.speed = 5, True, 1.0
            action = np.clip(pilot.action(obs, np.zeros(4)), -1, 1).astype(np.float32)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                collided = bool(info["collision"])
                break
    finally:
        env.close()
    assert collided or float(obs[8:24].min()) < before - .25


def test_cli_pilots_flag(tmp_path):
    base = [sys.executable, "-m", "dreamnav", "collect", "--max-steps", "30", "--transitions", "60",
            "--seed", "900030", "--data"]
    done = subprocess.run(base + [str(tmp_path / "ok"), "--pilots", "yaw:1"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    manifest = json.loads((tmp_path / "ok/train/manifest.json").read_text())
    assert manifest["pilot"] == "mix" and set(manifest["transitions_by_pilot"]) == {"yaw"}
    bad = subprocess.run(base + [str(tmp_path / "bad"), "--pilots", "warp:1"], capture_output=True, text=True)
    assert bad.returncode == 2


def test_excursion_uses_the_full_attitude_and_the_mid_rings():
    import pybullet as p
    pilot = RiskyPilot(StubBase(), EnvConfig(), np.random.default_rng(0))
    for index in (9, 13, 18, 23):
        obs = clear_obs(yaw=.7)
        obs[35:37] = [.3, -.2]                             # roll and pitch: the rings no longer share azimuths
        obs[index] = .4
        rotation = np.asarray(p.getMatrixFromQuaternion(p.getQuaternionFromEuler(obs[35:38]))).reshape(3, 3)

        def command(ray, frame):
            d = (lidar_directions() @ frame.T)[ray]
            d[2] = 0
            return (heading_rotation(obs[37]).T @ (d / np.linalg.norm(d)))[:2]

        pilot.remaining, pilot.excursion, pilot.speed = 5, True, .5
        action = pilot.action(obs, np.zeros(4))
        assert np.allclose(action, np.r_[.5 * command(index, rotation), 0, 0], atol=1e-6)
        assert not np.allclose(command(index, rotation), command(index - 8, rotation), atol=1e-3)
        assert not np.allclose(command(index, rotation), command(index, heading_rotation(obs[37])), atol=1e-3)


def test_segment_draw_order():
    rng = np.random.default_rng([0, 0])
    excursion, remaining, speed = rng.random() < .3, int(rng.integers(10, 31)), float(rng.uniform(.3, 1.0))
    risky = RiskyPilot(StubBase(), EnvConfig(), np.random.default_rng([0, 0]))
    risky.action(clear_obs(), np.zeros(4))
    assert (risky.excursion, risky.remaining, risky.speed) == (excursion, remaining - 1, speed)
    rng = np.random.default_rng([0, 0])
    rate, remaining = float(rng.uniform(-1, 1)), int(rng.integers(10, 21))
    yaw = YawPilot(StubBase(), EnvConfig(), np.random.default_rng([0, 0]))
    assert yaw.action(clear_obs(), np.zeros(4))[3] == rate and (yaw.rate, yaw.remaining) == (rate, remaining - 1)


def test_collect_gives_every_episode_its_own_wrapper_stream(tmp_path, monkeypatch):
    import dreamnav.pilots as pilots_module
    real, seen = pilots_module.make_pilot, []

    def spy(name, env, config, seed, episode):
        seen.append((seed, episode))
        return real(name, env, config, seed, episode)

    monkeypatch.setattr(pilots_module, "make_pilot", spy)
    manifest = collect(tmp_path, EnvConfig(max_steps=10), "train", transitions=25, seed=900_050, pilots="yaw:1")
    assert manifest["episodes"] >= 3 and seen == [(900_050, k) for k in range(manifest["episodes"])]
