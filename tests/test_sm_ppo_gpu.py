import json
import pickle
import zipfile

import numpy as np
import torch
from sm_fixtures import tiny_pool, two_route_pool
from stable_baselines3 import PPO

from dreamnav.config import EnvConfig
from dreamnav.gpusim.reference import ppo_policy_fn
from dreamnav.gpusim.sb3_adapter import GpuSimVecEnv
from dreamnav.gpusim.sim import GpuSim
from dreamnav.supermimic import ppo_gpu
from dreamnav.supermimic.ppo_gpu import SamplerVecEnv, save_transitions, train_ppo_gpu
from dreamnav.supermimic.reset_sampler import ReturnSampler, route_bin

ENV = EnvConfig(scenario="challenge", max_steps=12)   # short episodes: every env is done within 12 steps
ROLLOUT = 24 * 8
FILES = {"ppo.zip", "vecnormalize.pkl", "training.json", "score.json", "resume_state.pt"}


def train(tmp_path, name, max_transitions, saves, resume=False, pool=None, seed=0, env_config=ENV):
    out = tmp_path / name
    train_ppo_gpu(seed, max_transitions, str(out), (), (), saves, n_envs=8, device="cpu", resume=resume,
                  pool=two_route_pool() if pool is None else pool, score_pool=tiny_pool(), env_config=env_config)
    return out


def policy_params(ckpt):
    with zipfile.ZipFile(ckpt / "ppo.zip") as z, z.open("policy.pth") as f:
        return torch.load(f, map_location="cpu", weights_only=True)


def test_ppo_save_schedule():
    assert save_transitions([4096, 4_096_000, 8_192_000 + 1], 24, 4096) == [98304, 4_128_768, 8_257_536]
    assert save_transitions([98304, 98305, 0], 24, 4096) == [98304, 196608, 0]
    assert save_transitions([1, 192, 193], 24, 8) == [192, 192, 384]


def test_ppo_gpu_smoke_cpu(tmp_path):
    out = train(tmp_path, "run", 2 * ROLLOUT, [100, 2 * ROLLOUT], pool=tiny_pool())
    assert sorted(d.name for d in out.iterdir()) == ["ckpt-000000000192", "ckpt-000000000384"]
    for k, d in enumerate(sorted(out.iterdir()), start=1):
        assert {p.name for p in d.iterdir()} == FILES
        training = json.loads((d / "training.json").read_text())
        assert training["transitions"] == k * ROLLOUT
        assert training["wall_s"] > 0
        score = json.loads((d / "score.json").read_text())
        assert set(score) == {"gp", "outcome", "gp_mean"} and len(score["gp"]) == 1
        assert score["outcome"][0] in ("success", "collision", "timeout")
    first = json.loads((out / "ckpt-000000000192" / "training.json").read_text())["wall_s"]
    assert json.loads((out / "ckpt-000000000384" / "training.json").read_text())["wall_s"] > first
    policy = ppo_policy_fn(out / "ckpt-000000000384")
    action = policy(np.zeros(44, dtype=np.float32))
    assert action.shape == (4,) and action.dtype == np.float32 and np.isfinite(action).all()


def test_ppo_gpu_saves_only_at_scheduled_boundaries(tmp_path):
    out = train(tmp_path, "run", 3 * ROLLOUT, [ROLLOUT + 1], pool=tiny_pool())
    assert [d.name for d in out.iterdir()] == ["ckpt-000000000384"]


def test_ppo_gpu_hyperparameters(tmp_path, monkeypatch):
    seen = {}
    real_init = PPO.__init__

    def init(self, policy, env, **kw):
        seen.update(kw, policy=policy, env=env)
        real_init(self, policy, env, **kw)

    monkeypatch.setattr(PPO, "__init__", init)
    train(tmp_path, "run", ROLLOUT, [], pool=tiny_pool(), seed=3)
    env = seen.pop("env")
    assert seen == {"policy": "MlpPolicy", "policy_kwargs": {"net_arch": {"pi": [256, 256], "vf": [256, 256]}},
                    "n_steps": 24, "batch_size": 512, "n_epochs": 10, "learning_rate": 3e-4, "seed": 3,
                    "device": "cpu", "verbose": 0}
    assert env.norm_obs is True and env.norm_reward is False and env.training is True
    assert isinstance(env.venv.venv, SamplerVecEnv) and env.venv.venv.use_policy_obs is True
    sim = env.venv.venv.sim
    assert sim.dtype == torch.float32 and sim.subgoal is True and sim.n == 8


def test_ppo_gpu_uses_sampler(tmp_path, monkeypatch):
    sims, steps, records = [], [], []

    class SpySim(GpuSim):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            sims.append(self)

        def step(self, action):
            bin = route_bin(self.reset_sampler.leg_len[self.layout_index], self.goal_index, self.tracker_arc)
            out = super().step(action)
            steps.append((bin.clone(), out[2].clone(), out[5]["collision"].clone(), out[5]["success"].clone(),
                          out[4].clone()))
            return out

    class SpySampler(ReturnSampler):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.init_kw = kw

        def record(self, bin, reward, collided, success, truncated):
            records.append((bin.clone(), reward.clone(), collided.clone(), success.clone(), truncated.clone()))
            super().record(bin, reward, collided, success, truncated)

    monkeypatch.setattr(ppo_gpu, "GpuSim", SpySim)
    monkeypatch.setattr(ppo_gpu, "ReturnSampler", SpySampler)
    train(tmp_path, "run", 2 * ROLLOUT, [], seed=5)
    (sim,) = sims
    assert isinstance(sim.reset_sampler, SpySampler)
    assert sim.reset_sampler.init_kw["seed"] == 7 and sim.reset_sampler.n == 8
    assert sim.reset_sampler.init_kw["goal_radius"] == ENV.goal_radius     # spec A15: the env's own radius
    assert len(steps) == len(records) == 48
    for step, record in zip(steps, records):
        for a, b in zip(step, record):
            assert torch.equal(a, b)
    assert any(bool(s[2].any()) or bool(s[3].any()) or bool(s[4].any()) for s in steps)   # some episode ended
    assert len({int(b) for s in steps for b in s[0]}) > 1                                 # more than one bin seen


def test_sampler_vecenv_matches_parent_outputs():
    pool = two_route_pool()

    def make(cls):
        sim = GpuSim(pool, n_envs=8, device="cpu", dtype=torch.float32, seed=0, config=ENV, subgoal=True)
        return sim, cls(sim, use_policy_obs=True)

    _, parent = make(GpuSimVecEnv)
    sim_b, child = make(SamplerVecEnv)
    sampler = ReturnSampler(pool, 8, seed=2)
    calls = []

    def record(*a):
        calls.append(a)

    sampler.draw = lambda mask, layout_index: None      # no start override: the reset is the parent's
    sampler.record = record
    sim_b.reset_sampler = sampler
    np.testing.assert_array_equal(parent.reset(), child.reset())
    rng = np.random.default_rng(0)
    n_done = 0
    for _ in range(50):
        actions = rng.uniform(-1, 1, size=(8, 4)).astype(np.float32)
        parent.step_async(actions)
        child.step_async(actions)
        a, b = parent.step_wait(), child.step_wait()
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[2], b[2])
        assert len(a[3]) == len(b[3]) == 8
        for ia, ib in zip(a[3], b[3]):
            assert set(ia) == set(ib)
            assert ia["TimeLimit.truncated"] == ib["TimeLimit.truncated"]
            if "terminal_observation" in ia:
                np.testing.assert_array_equal(ia["terminal_observation"], ib["terminal_observation"])
        n_done += int(a[2].sum())
        assert child._actions is None
    assert len(calls) == 50 and n_done >= 8
    child.use_policy_obs = parent.use_policy_obs = False
    parent.step_async(actions)
    child.step_async(actions)
    a, b = parent.step_wait(), child.step_wait()
    np.testing.assert_array_equal(a[0], b[0])
    for s in (parent.sim, sim_b):       # a step flagged both terminated and truncated is not a time-limit truncation

        def both(step_actions, real=s.step):
            obs, policy_obs, reward, terminated, truncated, info = real(step_actions)
            return obs, policy_obs, reward, torch.ones_like(terminated), torch.ones_like(truncated), info

        s.step = both
    parent.step_async(actions)
    child.step_async(actions)
    a, b = parent.step_wait(), child.step_wait()
    assert [i["TimeLimit.truncated"] for i in a[3]] == [False] * 8
    assert [i["TimeLimit.truncated"] for i in b[3]] == [False] * 8
    assert a[2].all() and b[2].all()


def test_ppo_gpu_resume_does_not_reset_env(tmp_path, monkeypatch):
    resets, first_obs = [], []
    real_reset, real_collect = SamplerVecEnv.reset, PPO.collect_rollouts

    def reset(self):
        resets.append(1)
        return real_reset(self)

    def collect(self, *a, **kw):
        first_obs.append(np.asarray(self._last_obs).copy())
        return real_collect(self, *a, **kw)

    monkeypatch.setattr(SamplerVecEnv, "reset", reset)
    monkeypatch.setattr(PPO, "collect_rollouts", collect)
    saves = [ROLLOUT, 2 * ROLLOUT, 3 * ROLLOUT]
    out = train(tmp_path, "run", 2 * ROLLOUT, saves)
    assert len(resets) == 1 and len(first_obs) == 2
    state = torch.load(out / "ckpt-000000000384" / "resume_state.pt", map_location="cpu", weights_only=True)
    train(tmp_path, "run", 3 * ROLLOUT, saves, resume=True)
    assert len(resets) == 1
    assert len(first_obs) == 3
    np.testing.assert_array_equal(first_obs[2], state["last_obs"].numpy())
    training = json.loads((out / "ckpt-000000000576" / "training.json").read_text())
    assert training["transitions"] == 3 * 24 * 8
    before = json.loads((out / "ckpt-000000000384" / "training.json").read_text())["wall_s"]
    assert training["wall_s"] > before


def test_ppo_gpu_resume_bit_identical(tmp_path):
    saves = [ROLLOUT, 2 * ROLLOUT, 3 * ROLLOUT]
    env = EnvConfig(scenario="challenge", max_steps=10)     # 10 does not divide 24: a rollout ends mid-episode
    a = train(tmp_path, "a", 3 * ROLLOUT, saves, env_config=env)
    b = train(tmp_path, "b", 2 * ROLLOUT, saves, env_config=env)
    mid = torch.load(b / "ckpt-000000000384" / "resume_state.pt", map_location="cpu", weights_only=True)
    assert not mid["last_episode_starts"].all()             # the resume must restore it, not assume all-new episodes
    train(tmp_path, "b", 3 * ROLLOUT, saves, resume=True, env_config=env)
    pa, pb = policy_params(a / "ckpt-000000000576"), policy_params(b / "ckpt-000000000576")
    assert set(pa) == set(pb)
    for k in pa:
        assert torch.equal(pa[k], pb[k]), k
    sa = torch.load(a / "ckpt-000000000576" / "resume_state.pt", map_location="cpu", weights_only=True)
    sb = torch.load(b / "ckpt-000000000576" / "resume_state.pt", map_location="cpu", weights_only=True)
    for k in sa["sim"]:
        assert torch.equal(sa["sim"][k], sb["sim"][k]), k
    for k in ("value", "count", "probs", "generator"):
        assert torch.equal(sa["sampler"][k], sb["sampler"][k]), k
    assert torch.equal(sa["last_obs"], sb["last_obs"])
    assert torch.equal(sa["last_episode_starts"], sb["last_episode_starts"])
    assert json.loads((a / "ckpt-000000000576" / "score.json").read_text()) == \
        json.loads((b / "ckpt-000000000576" / "score.json").read_text())
    first = policy_params(a / "ckpt-000000000384")
    assert any(not torch.equal(first[k], pa[k]) for k in pa)      # the third rollout trained


def test_ppo_gpu_resume_without_checkpoint_starts_fresh(tmp_path):
    out = train(tmp_path, "run", ROLLOUT, [ROLLOUT], resume=True, pool=tiny_pool())
    assert [d.name for d in out.iterdir()] == ["ckpt-000000000192"]


def test_ppo_gpu_score_matches_policy_fn(tmp_path):
    out = train(tmp_path, "run", 2 * ROLLOUT, [2 * ROLLOUT])
    ckpt = out / "ckpt-000000000384"
    with open(ckpt / "vecnormalize.pkl", "rb") as f:
        norm = pickle.load(f)
    actor = ppo_gpu.ppo_actor(PPO.load(ckpt / "ppo.zip", device="cpu"), norm)
    policy = ppo_policy_fn(ckpt)
    obs = np.random.default_rng(0).normal(size=(16, 44)).astype(np.float32) * 3.0
    obs[8:] *= 40.0                                              # rows past the observation clip
    x = torch.from_numpy(obs)
    with torch.inference_mode():
        got = actor(x, x[:, 41:44]).numpy()
    want = np.stack([policy(o) for o in obs])
    np.testing.assert_allclose(got, want, atol=1e-6)
    assert np.abs(want).max() <= 1.0
    raw = np.stack([policy(o) for o in obs[:8]])
    mean = np.asarray(norm.obs_rms.mean)
    assert np.abs(mean).max() > 1e-3 and np.abs(raw).max() > 0
