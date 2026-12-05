"""Phase 12r T12: reference logger and strata (tests written by Claude; plan-part1.md T12).

The logger also records force_quat = getLinkState(drone, 4)[1] (T11 finding: PyBullet applies the propeller forces
with the previous physics substep's orientation), so GpuSim can resume exactly from any logged row.
"""
import math

import gymnasium as gym
import numpy as np
import pybullet as p
import pytest
import torch

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv, heading_rotation
from dreamnav.gpusim import constants as C
from dreamnav.gpusim import geometry
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.reference import (
    SIM_KEYS,
    env_snapshot,
    env_state_row,
    fly_and_log,
    load_log,
    logged_step,
    ppo_policy_fn,
    save_log,
)
from dreamnav.gpusim.sim import GpuSim
from dreamnav.gpusim.spans import FIXTURE_SPAN
from dreamnav.gpusim.strata import pid_strata, strata_states
from dreamnav.route_subgoals import SubgoalObservation

CFG = EnvConfig(scenario="challenge")
LAYOUT = 700510  # W = 2.7818
POLICY_SEED = 1  # random policy: 87 steps on LAYOUT, ends in a collision


def random_policy(seed):
    rng = np.random.default_rng(seed)
    return lambda obs: rng.uniform(-1, 1, 4)


@pytest.fixture(scope="module")
def log(tmp_path_factory):
    out = fly_and_log(random_policy(POLICY_SEED), [LAYOUT], CFG)
    path = tmp_path_factory.mktemp("ref") / "log.npz"
    save_log(path, out)
    back = load_log(path)
    assert back.keys() == out.keys()
    assert all(np.array_equal(back[k], out[k], equal_nan=out[k].dtype.kind == "f") for k in out)
    return back


@pytest.fixture(scope="module")
def pool():
    return build_pool(list(range(*FIXTURE_SPAN)), workers=2)


def fresh_env():
    env = SubgoalObservation(DreamNavEnv(CFG))
    env.reset(options={"layout_seed": LAYOUT})
    return env


def replay(actions):
    """Pre-step get_sim_state() per action of a fresh env, plus the final post-step state."""
    env = fresh_env()
    states = []
    for a in actions:
        states.append(env.unwrapped.get_sim_state())
        *_, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    states.append(env.unwrapped.get_sim_state())
    env.close()
    return states


def test_log_replays_from_reset(log):
    n = len(log["t"])
    assert n >= 8 and (log["episode"] == 0).all() and (log["t"] == np.arange(n)).all()
    assert log["terminated"][-1] or log["truncated"][-1]
    states = replay(log["action"])
    assert len(states) == n + 1
    for i in range(n):
        for k in SIM_KEYS:
            assert np.array_equal(states[i][k], log[k][i]), (i, k)
    for k in SIM_KEYS:
        assert np.array_equal(states[n][k], log["next_" + k][n - 1]), k
        assert np.array_equal(log["next_" + k][:-1], log[k][1:]), k
    # known-bad: the action at step 3 perturbed by 1e-3 changes every state from step 4 on
    bad = log["action"].copy()
    bad[3, 0] += np.float32(1e-3)
    other = replay(bad)
    for i in range(4):
        assert np.array_equal(other[i]["pos"], log["pos"][i])
    for i in range(4, min(len(other) - 1, n)):
        assert not np.array_equal(other[i]["pos"], log["pos"][i]), i


def test_log_force_quat_is_link_state(log):
    env = fresh_env()
    base = env.unwrapped
    n = len(log["t"])
    for i in range(n):
        cached = np.array(p.getLinkState(base.drone, 4, physicsClientId=base.client)[1], dtype=np.float64)
        assert np.array_equal(cached, log["force_quat"][i]), i
        env.step(log["action"][i])
    cached = np.array(p.getLinkState(base.drone, 4, physicsClientId=base.client)[1], dtype=np.float64)
    env.close()
    assert np.array_equal(cached, log["next_force_quat"][n - 1])
    assert np.array_equal(log["next_force_quat"][:-1], log["force_quat"][1:])
    # known-bad: the base quat is not the force frame after a physics step
    same = [np.array_equal(a, b) for a, b in zip(log["force_quat"][1:], log["quat"][1:])]
    assert sum(same) == 0


def test_logged_state_resumes_replica(log):
    sim = GpuSim(build_pool([LAYOUT], workers=1), 1, "cpu")
    sim.reset(torch.tensor([0]))
    worst = {"pos": 0.0, "vel": 0.0, "ang_vel": 0.0}
    worst_bad = 0.0
    rows = np.flatnonzero(~log["collision"])
    assert len(rows) >= 8
    for i in rows:
        a = torch.from_numpy(log["action"][i])[None]
        s, leg, arc = env_state_row(log, i)
        sim.from_env_state(0, s, leg, arc)
        out = sim.step(a)
        for k, w in list(worst.items()):
            worst[k] = max(w, float(np.abs(getattr(sim.rigid, k)[0].numpy() - log["next_" + k][i]).max()))
        if i == rows[0]:
            # the logged arrays alone build a GpuSim.set_state for the row; same step result
            got = (sim.rigid.pos.clone(), sim.rigid.vel.clone(), out[0].clone())
            d = {k: torch.from_numpy(np.ascontiguousarray(log[k][i:i + 1]))
                 for k in SIM_KEYS + ("force_quat", "tracker_leg", "tracker_arc")}
            d["layout_index"] = torch.tensor([0])
            d["generator"] = sim.get_state()["generator"]
            sim.set_state(d)
            again = sim.step(a)
            assert torch.equal(sim.rigid.pos, got[0]) and torch.equal(sim.rigid.vel, got[1])
            assert torch.equal(again[0], got[2])
        s["force_quat"] = s["quat"].copy()  # known-bad: resume with the base quat as force frame
        sim.from_env_state(0, s, leg, arc)
        sim.step(a)
        worst_bad = max(worst_bad, float(np.abs(sim.rigid.pos[0].numpy() - log["next_pos"][i]).max()))
    assert worst["pos"] < 1e-9 and worst["vel"] < 1e-8 and worst["ang_vel"] < 1e-6, worst
    assert worst_bad > 1e-5


def test_log_records_tracker_state(log):
    env = fresh_env()
    n = len(log["t"])
    for i in range(n):
        assert (log["tracker_leg"][i], log["tracker_arc"][i]) == (env.tracker.leg, env.tracker.arc), i
        env.step(log["action"][i])
        assert (log["next_tracker_leg"][i], log["next_tracker_arc"][i]) == (env.tracker.leg, env.tracker.arc), i
    env.close()
    assert len(np.unique(log["next_tracker_arc"])) >= 10  # the arc moves (forward only), so the check is not vacuous
    assert np.array_equal(log["next_policy_obs"][:, :41], log["next_obs"][:, :41])
    assert not np.array_equal(log["next_policy_obs"][:, 41:], log["next_obs"][:, 41:])
    assert np.array_equal(log["policy_obs"][1:], log["next_policy_obs"][:-1])
    plain = fly_and_log(random_policy(POLICY_SEED), [LAYOUT], CFG, subgoal=False)
    assert (plain["tracker_leg"] == -1).all() and (plain["next_tracker_arc"] == 0).all()
    assert np.array_equal(plain["next_policy_obs"], plain["next_obs"])


def test_log_records_pid_inputs(log):
    k = log["aviary_steps"]
    valid = ~np.isnan(log["ctrl_yaw_target"])
    assert np.array_equal(valid.sum(1), k)
    assert (valid == (np.arange(6)[None] < k[:, None])).all()
    assert (k[:-1] == 6).all() and 1 <= k[-1] <= 6
    for name in ("pos", "quat", "vel", "ang_vel", "last_rpy", "integral_rpy_e", "integral_pos_e"):
        assert np.array_equal(log["ctrl_" + name][:, 0], log[name]), name  # inputs taken before the PID call
    last = log["ctrl_yaw_target"][np.arange(len(k)), k - 1]
    assert np.array_equal(last, log["next_yaw_target"])
    assert np.isfinite(log["ctrl_rpm"][valid]).all() and (log["ctrl_rpm"][valid] > 0).any()
    assert np.isnan(log["ctrl_rpm"][~valid]).all()


def test_logged_step_restores_wrappers():
    env = fresh_env()
    base = env.unwrapped

    def restored():
        return (getattr(base.pid.computeControl, "__func__", None) is type(base.pid).computeControl
                and getattr(base.aviary.step, "__func__", None) is type(base.aviary).step)

    a = np.array([0.3, -0.2, 0.1, 0.2], dtype=np.float32)
    for _ in range(2):  # a second env step must still record one PID call per aviary step
        *_, ctrl, n = logged_step(env, a)
        assert restored() and n == 6 and len(ctrl) == 6
    base.done = True
    with pytest.raises(RuntimeError):
        logged_step(env, a)
    assert restored()
    env.close()


# gap = cylinder clearance to the +y wall's inner face (y = W - 0.06); 0.05 m crashes in the first env step,
# 0.30 m after >= 1 full env step
@pytest.mark.parametrize("gap", [0.05, 0.30])
def test_collision_iter_is_recorded(gap):
    env = DreamNavEnv(CFG)
    env.reset(options={"layout_seed": LAYOUT})
    W = float(env.room[1])
    s = env.get_sim_state()
    s.update(pos=np.array([1.0, W - 0.06 - C.CYL_RADIUS - gap, 1.5]),
             quat=np.array([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]),
             vel=np.array([0.0, 1.0, 0.0]), ang_vel=np.zeros(3), last_rpy=np.array([0.0, 0.0, math.pi / 2]),
             yaw_target=math.pi / 2)
    env.set_sim_state(s)
    sim = GpuSim(build_pool([LAYOUT], workers=1), 1, "cpu")
    sim.reset(torch.tensor([0]))
    a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    counts = []
    for _ in range(10):
        sim.from_env_state(0, env_snapshot(env), None, 0.0)
        _obs, _pobs, _r, term, _trunc, info, ctrl, n = logged_step(env, a)
        si = sim.step(torch.from_numpy(a)[None])[5]
        counts.append(n)
        assert len(ctrl) == n
        if info["collision"]:
            assert term and n < 6
            assert int(si["collision_iter"][0]) == n - 1
            break
        assert int(si["collision_iter"][0]) == -1
    else:
        raise AssertionError("no collision within 10 steps")
    env.close()
    assert all(c == 6 for c in counts[:-1])
    if gap > 0.1:
        assert len(counts) >= 2


def tilt_cos(quat):
    """cos of the angle between the body z axis and world z."""
    return 1.0 - 2.0 * (quat[:, 0] ** 2 + quat[:, 1] ** 2)


def clearance_of(pool, d):
    idx = torch.as_tensor(d["layout_index"])
    return geometry.clearance(torch.as_tensor(d["pos"]), torch.as_tensor(d["quat"]), pool.box_c[idx],
                              pool.box_h[idx], pool.box_mask[idx]).numpy()


def test_near_surface_gaps_are_in_range(pool):
    d = strata_states("near_surface", 300, 0, pool)
    assert len(d["pos"]) == 300
    assert np.array_equal(d["layout_id"], pool.ids.numpy()[d["layout_index"]])
    g = clearance_of(pool, d)
    assert (g >= -0.005).all() and (g <= 0.010).all(), (g.min(), g.max())
    assert g.min() < -0.003 and g.max() > 0.008  # spread over the window, not one value
    assert set(np.unique(d["feature"])) == {1, 2, 3}
    box = d["box"]
    assert (box < 4).any() and (box == 4).any() and (box >= 6).any()  # walls, ceiling, layout boxes
    assert (tilt_cos(d["quat"]) >= 0.5 - 1e-12).all() and (tilt_cos(d["quat"]) < math.cos(math.radians(40))).any()


def test_collision_steps_point_into_surface(pool):
    d = strata_states("collision_steps", 60, 0, pool)
    n = len(d["pos"])
    assert n == 60
    g = clearance_of(pool, d)
    assert (g >= 0.03).all() and (g <= 0.15).all()
    W = pool.W.numpy()[d["layout_index"]]
    pos = d["pos"]
    assert ((np.abs(pos[:, 0]) <= 3.96) & (np.abs(pos[:, 1]) <= W - 0.04) & (pos[:, 2] >= 0.08)
            & (pos[:, 2] <= 2.96)).all()
    assert ((d["vel"] * d["normal"]).sum(1) < 0).all()
    yaw = np.array([p.getEulerFromQuaternion(q)[2] for q in d["quat"]])
    target = np.stack([heading_rotation(y) @ (a[:3] * [0.8, 0.8, 0.4]) for y, a in zip(yaw, d["action"])])
    assert ((target * d["normal"]).sum(1) < 0).all()
    assert (np.abs(d["action"]) <= 1).all() and d["action"].dtype == np.float32
    # every row is a complete pre-step env state: load row 0 into the env and the replica and step both
    row = {k: d[k][0] for k in SIM_KEYS + ("force_quat", "layout_id")}
    row["done"] = False
    env = DreamNavEnv(CFG)
    env.reset(options={"layout_seed": int(row["layout_id"])})
    env.set_sim_state(row)
    assert np.abs(env_snapshot(env)["force_quat"] - row["force_quat"]).max() < 1e-12  # set_sim_state: cache = quat
    *_, n_steps = logged_step(env, d["action"][0])
    env.close()
    sim = GpuSim(pool, 1, "cpu")
    sim.reset(torch.tensor([0]))
    sim.from_env_state(0, row, None, 0.0)
    sim.step(torch.from_numpy(d["action"][:1]))
    assert 1 <= n_steps <= 6


def test_pid_kinds_delegate(pool):
    for kind in ("nominal", "clips", "yaw_cross", "tilt"):
        got = strata_states(kind, 7, 3, pool)
        ref = pid_strata(kind, 7, 3)
        assert len(got) == len(ref) and all(np.array_equal(a, b) for a, b in zip(got.values(), ref))
    with pytest.raises(ValueError):
        strata_states("nope", 3, 0, pool)


class _TinyEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (44,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (4,), np.float32)

    def reset(self, *, seed=None, options=None):
        return np.zeros(44, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(44, dtype=np.float32), 0.0, False, False, {}


def test_ppo_policy_fn_normalisation(tmp_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    rng = np.random.default_rng(0)
    venv = VecNormalize(DummyVecEnv([_TinyEnv]), training=False, norm_reward=False, clip_obs=5.0, epsilon=1e-6)
    mean = rng.normal(0, 2, 44)
    var = rng.uniform(0.5, 4, 44)
    var[:22] = 1e-6  # eps-dominated channels
    venv.obs_rms.mean, venv.obs_rms.var = mean, var
    venv.save(tmp_path / "vecnormalize.pkl")
    PPO("MlpPolicy", venv, n_steps=8, batch_size=8, seed=0, device="cpu").save(tmp_path / "ppo")
    model = PPO.load(tmp_path / "ppo.zip", device="cpu")
    policy = ppo_policy_fn(tmp_path)
    obs = (mean + rng.normal(0, 1, (6, 44)) * np.sqrt(var)).astype(np.float32)
    obs[:, 40:] = (mean[40:] + 40.0).astype(np.float32)  # clipped channels
    for o in obs:
        ref = model.predict(venv.normalize_obs(o), deterministic=True)[0]
        got = policy(o)
        assert got.shape == (4,) and np.array_equal(got, ref)
        no_eps = np.clip((o - mean) / np.sqrt(var), -5.0, 5.0).astype(np.float32)  # known-bad input
        assert not np.array_equal(model.predict(no_eps, deterministic=True)[0], ref)
