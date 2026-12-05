"""Phase 12r T14: SB3 VecEnv adapter over GpuSim (tests written by Claude; plan-part1.md T14).

A done is forced through sim state: z = 0.05 m is below the 0.08 m floor bound, so the first control iteration
flags a collision (terminated); steps = max_steps - 1 makes the next step truncate every row that does not
terminate. sim.step is wrapped to record its raw return, so the adapter is checked against the sim's own rows.
"""
import math

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.sb3_adapter import GpuSimVecEnv
from dreamnav.gpusim.sim import GpuSim

IDS = (700500, 700501, 700502)  # fixture span (spans.FIXTURE_SPAN)
HOVER = np.zeros(4, dtype=np.float32)


@pytest.fixture(scope="module")
def pool():
    return build_pool(list(IDS), workers=1)


def make(pool, n=4, use_policy_obs=True, seed=0):
    return GpuSimVecEnv(GpuSim(pool, n, "cpu", seed=seed), use_policy_obs=use_policy_obs)


def record(sim):
    """Wrap sim.step / sim.reset so their last raw returns are kept in the returned dict ("out", "reset")."""
    box, inner_step, inner_reset = {}, sim.step, sim.reset

    def step(action):
        box["out"] = inner_step(action)
        return box["out"]

    def reset(layout_index=None):
        box["reset"] = inner_reset(layout_index)
        return box["reset"]

    sim.step, sim.reset = step, reset
    return box


def force(venv, floor_rows=(), steps=None):
    s = venv.get_state()
    for i in floor_rows:
        s["pos"][i, 2] = 0.05
    if steps is not None:
        s["steps"][:] = steps
    venv.set_state(s)


def test_adapter_is_vecenv_with_dreamnav_spaces(pool):
    venv = make(pool)
    assert isinstance(venv, VecEnv) and venv.num_envs == 4
    env = DreamNavEnv(EnvConfig(scenario="challenge"))
    assert venv.observation_space == env.observation_space
    assert venv.action_space == env.action_space
    assert np.array_equal(venv.observation_space.low, env.observation_space.low)
    assert np.array_equal(venv.observation_space.high, env.observation_space.high)


def test_adapter_passes_sb3_env_checker_shape_rules(pool):
    venv = make(pool)
    obs = venv.reset()
    assert isinstance(obs, np.ndarray) and obs.shape == (4, 44) and obs.dtype == np.float32
    assert all(venv.observation_space.contains(row) for row in obs)
    rng = np.random.default_rng(0)
    for _ in range(3):
        actions = rng.uniform(-1, 1, size=(4, 4)).astype(np.float32)
        obs, rewards, dones, infos = venv.step(actions)
        assert isinstance(obs, np.ndarray) and obs.shape == (4, 44) and obs.dtype == np.float32
        assert all(venv.observation_space.contains(row) for row in obs)
        assert isinstance(rewards, np.ndarray) and rewards.shape == (4,) and rewards.dtype == np.float32
        assert np.isfinite(rewards).all()
        assert isinstance(dones, np.ndarray) and dones.shape == (4,) and dones.dtype == np.bool_
        assert isinstance(infos, list) and len(infos) == 4 and all(isinstance(d, dict) for d in infos)


@pytest.mark.parametrize("use_policy_obs", [True, False])
def test_adapter_terminal_observation(pool, use_policy_obs):
    venv = make(pool, use_policy_obs=use_policy_obs)
    box = record(venv.sim)
    first = venv.reset()
    assert np.array_equal(first, box["reset"][1 if use_policy_obs else 0].numpy())
    force(venv, floor_rows=(1,))
    obs, _rewards, dones, infos = venv.step(np.stack([HOVER] * 4))
    sim_obs, sim_pobs, _r, term, trunc, info = box["out"]
    assert dones.tolist() == [False, True, False, False]
    assert bool(term[1]) and not bool(trunc[1]) and bool(info["collision"][1])
    want_terminal = info["terminal_policy_obs"] if use_policy_obs else info["terminal_obs"]
    want_obs = sim_pobs if use_policy_obs else sim_obs
    assert np.array_equal(infos[1]["terminal_observation"], want_terminal[1].numpy())
    assert infos[1]["terminal_observation"].shape == (44,)
    assert infos[1]["terminal_observation"].dtype == np.float32
    assert np.array_equal(obs, want_obs.numpy())  # the returned obs is the post-reset obs on the done row
    assert not np.array_equal(obs[1], infos[1]["terminal_observation"])
    assert all("terminal_observation" not in infos[i] for i in (0, 2, 3))


def test_adapter_terminal_observation_is_not_the_raw_obs_under_subgoal(pool):
    venv = make(pool)
    venv.reset()
    force(venv, floor_rows=(0, 1, 2, 3))
    box = record(venv.sim)
    _obs, _rewards, dones, infos = venv.step(np.stack([HOVER] * 4))
    info = box["out"][5]
    assert dones.all()
    differs = [not torch.equal(info["terminal_policy_obs"][i], info["terminal_obs"][i]) for i in range(4)]
    assert any(differs)  # the fixture distinguishes the policy and raw terminal rows
    for i in range(4):
        assert np.array_equal(infos[i]["terminal_observation"], info["terminal_policy_obs"][i].numpy())


def test_adapter_time_limit_truncated_flags(pool):
    venv = make(pool)
    venv.reset()
    max_steps = venv.sim.config.max_steps
    box = record(venv.sim)
    _obs, _rewards, dones, infos = venv.step(np.stack([HOVER] * 4))
    assert not dones.any()
    assert [d["TimeLimit.truncated"] for d in infos] == [False] * 4
    force(venv, floor_rows=(2,), steps=max_steps - 1)
    _obs, _rewards, dones, infos = venv.step(np.stack([HOVER] * 4))
    _o, _p, _r, term, trunc, _info = box["out"]
    assert term.tolist() == [False, False, True, False]
    assert trunc.tolist() == [True, True, False, True]
    assert dones.tolist() == [True] * 4
    assert [d["TimeLimit.truncated"] for d in infos] == [True, True, False, True]
    assert all(type(d["TimeLimit.truncated"]) is bool for d in infos)
    assert all("terminal_observation" in d for d in infos)
    assert venv.sim.steps.tolist() == [0] * 4  # every row autoreset


def test_adapter_get_attr_render_mode_and_not_implemented(pool):
    venv = make(pool)
    assert venv.get_attr("render_mode") == [None] * 4
    assert venv.render_mode is None
    with pytest.raises(NotImplementedError):
        venv.get_attr("config")
    with pytest.raises(NotImplementedError):
        venv.set_attr("render_mode", None)
    with pytest.raises(NotImplementedError):
        venv.env_method("reset")


def test_adapter_seed_reseeds_sim_generator(pool):
    venv = make(pool, n=8, seed=0)
    venv.seed(7)
    assert torch.equal(venv.sim.generator.get_state(), torch.Generator().manual_seed(7).get_state())
    a = venv.reset()
    layout_a = venv.sim.layout_index.clone()
    venv.seed(7)
    b = venv.reset()
    assert torch.equal(venv.sim.layout_index, layout_a) and np.array_equal(a, b)
    venv.seed(8)
    assert not torch.equal(venv.sim.generator.get_state(), torch.Generator().manual_seed(7).get_state())


def test_adapter_get_set_state_round_trip(pool):
    venv = make(pool)
    venv.reset()
    rng = np.random.default_rng(1)
    for _ in range(2):
        venv.step(rng.uniform(-0.5, 0.5, size=(4, 4)).astype(np.float32))
    state = venv.get_state()
    assert torch.equal(state["pos"], venv.sim.rigid.pos) and int(state["steps"][0]) == 2
    action = rng.uniform(-0.5, 0.5, size=(4, 4)).astype(np.float32)
    first = venv.step(action)
    assert not torch.equal(venv.sim.rigid.pos, state["pos"])
    venv.set_state(state)
    assert torch.equal(venv.sim.rigid.pos, state["pos"]) and venv.sim.steps.tolist() == [2] * 4
    second = venv.step(action)
    for x, y in zip(first[:3], second[:3]):
        assert np.array_equal(x, y)


def test_ppo_learns_on_adapter_smoke(pool):
    venv = GpuSimVecEnv(GpuSim(pool, 8, "cpu"))
    model = PPO("MlpPolicy", venv, n_steps=16, batch_size=64, device="cpu", seed=0)
    model.learn(256)
    assert model.num_timesteps == 256
    values = model.logger.name_to_value
    for key in ("train/loss", "train/value_loss", "train/policy_gradient_loss", "train/entropy_loss"):
        assert key in values and math.isfinite(values[key])
    assert all(torch.isfinite(p).all() for p in model.policy.parameters())
