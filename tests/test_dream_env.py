"""Phase 12 T2: DreamVecEnv bookkeeping, zero-error reward replay, batching, termination and the SB3 contract."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import VecEnvWrapper

from dreamnav.config import EnvConfig
from dreamnav.data import read_episodes
from dreamnav.dream import DreamVecEnv, StartWindows, dream_replay
from dreamnav.env import DreamNavEnv
from dreamnav.model import GRUWorldModel

FIXTURE = Path(__file__).parent / "fixtures" / "dream" / "challenge" / "train"
CONFIG = EnvConfig(scenario="challenge")
QUIET = (0.0, -50.0)   # calibration a=0, b=-50: risk ~ 2e-22, never a collision


class ReplayModel(torch.nn.Module):
    """Zero-error world model: returns the logged next observation, re-expressed against the goal that was fed."""

    def __init__(self):
        super().__init__()
        episodes = read_episodes(FIXTURE)
        self.next_obs = torch.as_tensor(np.concatenate([ep["next_observations"] for ep in episodes]))
        self.move = torch.as_tensor(np.concatenate([np.diff(ep["positions"], axis=0) for ep in episodes]), dtype=torch.float32)
        self.hit = torch.as_tensor(np.concatenate([ep["collisions"] for ep in episodes]))
        self.rewards = np.concatenate([ep["rewards"] for ep in episodes])
        self.t = None

    def forward(self, observations, actions, hidden=None):
        n = observations.shape[0]
        return observations.clone(), torch.zeros(n, observations.shape[1]), torch.zeros(1, n, 128)

    def step(self, observation, action, hidden=None):
        # finished envs keep being stepped in the batch; clamp so their (ignored) index stays in range
        t = self.t.clamp(max=len(self.next_obs) - 1)
        prediction = self.next_obs[t].clone()
        prediction[:, 41:44] = observation[:, 41:44] - self.move[t]
        logits = torch.where(self.hit[t], torch.tensor(50.0), torch.tensor(-50.0))
        self.t = t + 1
        return prediction, logits, hidden


class JumpModel(ReplayModel):
    def step(self, observation, action, hidden=None):
        prediction, logits, hidden = super().step(observation, action, hidden)
        prediction[:, 41] += 1.0
        return prediction, logits, hidden


def first_start(windows, episode):
    return int(windows.starts[windows.episode[windows.starts] == episode][0])


@pytest.mark.parametrize("subgoal", [True, False])
@pytest.mark.parametrize("episode", [0, 1])
def test_zero_error_replay_reproduces_env_rewards_and_observations(subgoal, episode):
    windows = StartWindows([FIXTURE], subgoal=subgoal)
    model = ReplayModel()
    env = DreamVecEnv(model, windows, CONFIG, n_envs=1, subgoal=subgoal, max_steps=1000)
    s = first_start(windows, episode)
    model.t = torch.tensor([s])
    obs = env.reset_to([0], [s])
    np.testing.assert_array_equal(obs[0], windows.fed[s])
    t = s
    while True:
        obs, reward, done, info = env.step(windows.actions[t][None])
        assert abs(float(reward[0]) - model.rewards[t]) < 1e-4, t
        if done[0]:
            break
        np.testing.assert_allclose(obs[0], windows.fed[t + 1], rtol=0, atol=1e-4)
        t += 1
    assert t == windows.segment_end[s] - 1
    assert info[0]["dream_end"] == ("collision" if episode == 1 else "arrival")
    assert info[0]["terminal_observation"].shape == (44,) and "TimeLimit.truncated" not in info[0]


def test_windows_respect_segments_and_burn_in():
    windows = StartWindows([FIXTURE], subgoal=True)
    episodes = read_episodes(FIXTURE)
    assert len(windows.fed) == sum(len(ep["actions"]) for ep in episodes)
    for s in windows.starts:
        assert windows.episode[s - 5] == windows.episode[s] and s < windows.segment_end[s]
        assert windows.segment_end[s - 5] == windows.segment_end[s]
    ep1 = int(np.flatnonzero(windows.episode == 1)[0])
    assert not np.isin(np.arange(ep1, ep1 + 5), windows.starts).any()
    np.testing.assert_array_equal(windows.position[ep1], episodes[1]["positions"][0])
    assert (windows.arc[windows.path_id >= 0] >= 0).all() and len(windows.paths) == 3 + 3


def test_windows_reject_a_mismatched_layout(tmp_path):
    with np.load(FIXTURE / "episode-000000.npz") as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["layout_id"] = np.array(int(arrays["layout_id"]) + 1)
    np.savez_compressed(tmp_path / "episode-000000.npz", **arrays)
    with pytest.raises(ValueError, match="layout"):
        StartWindows([tmp_path], subgoal=True)


def test_windows_read_the_scenario_from_the_manifest_when_episodes_lack_it(tmp_path):
    # data/flights-challenge/train and data/flights-local/train episodes carry no "scenario" key
    for name in ("episode-000000.npz", "episode-000001.npz"):
        with np.load(FIXTURE / name) as archive:
            arrays = {key: archive[key] for key in archive.files if key != "scenario"}
        np.savez_compressed(tmp_path / name, **arrays)
    with pytest.raises(ValueError, match="scenario"):
        StartWindows([tmp_path], subgoal=True)
    (tmp_path / "manifest.json").write_text(json.dumps({"env_config": {"scenario": "challenge"}}))
    reference = StartWindows([FIXTURE], subgoal=True)
    windows = StartWindows([tmp_path], subgoal=True)
    np.testing.assert_array_equal(windows.fed, reference.fed)
    np.testing.assert_array_equal(windows.starts, reference.starts)
    (tmp_path / "manifest.json").write_text(json.dumps({"env_config": {"scenario": "sparse"}}))
    with pytest.raises(ValueError, match="challenge"):
        StartWindows([tmp_path], subgoal=True)


def test_spaces_equal_the_real_env_and_subgoal_needs_challenge():
    windows = StartWindows([FIXTURE], subgoal=True)
    env = DreamVecEnv(GRUWorldModel().eval(), windows, CONFIG, n_envs=2, calibration=QUIET)
    real = DreamNavEnv(CONFIG)
    try:
        assert env.observation_space == real.observation_space and env.action_space == real.action_space
        assert env.num_envs == 2 and len(env.reset_infos) == 2
    finally:
        real.close()
    with pytest.raises(ValueError, match="challenge"):
        DreamVecEnv(GRUWorldModel().eval(), windows, EnvConfig(scenario="sparse"), n_envs=1, subgoal=True)


def test_batched_step_equals_single_model_steps():
    torch.manual_seed(0)
    model = GRUWorldModel().eval()
    windows = StartWindows([FIXTURE], subgoal=False)
    env = DreamVecEnv(model, windows, CONFIG, n_envs=4, calibration=QUIET, subgoal=False)
    starts = windows.starts[[0, 3, len(windows.starts) // 2, -1]]
    env.reset_to([0, 1, 2, 3], starts)
    actions = np.random.default_rng(0).uniform(-1, 1, (4, 4)).astype(np.float32)
    env.step(actions)
    for i, s in enumerate(starts):
        burn = torch.as_tensor(windows.fed[s - 5:s])[None]
        acts = torch.as_tensor(windows.actions[s - 5:s])[None]
        with torch.no_grad():
            _, _, hidden = model(burn, acts)
            expected, _, _ = model.step(torch.as_tensor(windows.fed[s])[None], torch.as_tensor(actions[i])[None], hidden)
        np.testing.assert_allclose(env.last_prediction[i].cpu().numpy(), expected[0].numpy(), rtol=0, atol=1e-5)


def test_implausible_step_ends_with_minus_twenty():
    windows = StartWindows([FIXTURE], subgoal=True)
    model = JumpModel()
    env = DreamVecEnv(model, windows, CONFIG, n_envs=1, subgoal=True)
    s = first_start(windows, 0)
    model.t = torch.tensor([s])
    env.reset_to([0], [s])
    _, reward, done, info = env.step(windows.actions[s][None])
    assert done[0] and float(reward[0]) == -20.0
    assert info[0]["dream_end"] == "implausible" and "TimeLimit.truncated" not in info[0]
    assert np.isfinite(info[0]["terminal_observation"]).all()
    assert env.pop_counts() == {"steps": 1, "episodes": 1, "arrival": 0, "collision": 0, "implausible": 1, "truncated": 0}


CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))
STATE = ("fed", "p", "w", "arc", "path_id", "prev", "steps", "hidden", "start")


def state_of(env, i):
    return {name: (getattr(env, name)[:, i] if name == "hidden" else getattr(env, name)[i]).detach().cpu().clone()
            for name in STATE}


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_truncation_sets_the_flag_and_auto_resets(device):
    windows = StartWindows([FIXTURE], subgoal=True)
    far = [s for s in windows.starts if np.linalg.norm(windows.waypoint[s] - windows.position[s]) > 1.0]
    torch.manual_seed(0)
    model = GRUWorldModel().eval().to(device)
    env = DreamVecEnv(model, windows, CONFIG, n_envs=1, calibration=QUIET, subgoal=True, max_steps=3,
                      device=device)
    env.reset_to([0], [far[0]])
    zero = np.zeros((1, 4), dtype=np.float32)
    for _ in range(2):
        _, _, done, info = env.step(zero)
        assert not done[0] and info[0] == {}
    obs, _, done, info = env.step(zero)
    assert done[0] and info[0]["TimeLimit.truncated"] is True and info[0]["dream_end"] == "truncated"
    assert info[0]["terminal_observation"].shape == (44,)
    assert any(np.array_equal(obs[0], windows.fed[s]) for s in windows.starts)
    # the auto-reset state equals a fresh reset_to on the drawn start, field by field
    after = state_of(env, 0)
    fresh = DreamVecEnv(model, windows, CONFIG, n_envs=1, calibration=QUIET, subgoal=True, max_steps=3,
                        device=device)
    fresh.reset_to([0], [int(after["start"])])
    for name, value in state_of(fresh, 0).items():
        assert torch.equal(after[name], value), name
    np.testing.assert_array_equal(obs[0], windows.fed[int(after["start"])])
    # the restarted episode runs its own 3 steps: 2 not done, then truncated again
    for _ in range(2):
        _, _, done, info = env.step(zero)
        assert not done[0] and info[0] == {}
    _, _, done, info = env.step(zero)
    assert done[0] and info[0]["dream_end"] == "truncated"
    assert env.pop_counts() == {"steps": 6, "episodes": 2, "arrival": 0, "collision": 0, "implausible": 0, "truncated": 2}
    assert env.pop_counts()["steps"] == 0


def test_collision_draw_is_bernoulli_in_the_risk_and_seeded():
    windows = StartWindows([FIXTURE], subgoal=True)
    ends = []
    for _ in range(2):
        torch.manual_seed(0)
        env = DreamVecEnv(GRUWorldModel().eval(), windows, CONFIG, n_envs=4096, calibration=(0.0, 0.0),
                          subgoal=True, seed=3)
        env.reset()
        _, _, _, infos = env.step(np.zeros((4096, 4), dtype=np.float32))
        ends.append([info.get("dream_end") for info in infos])
    assert ends[0] == ends[1]
    drawn = [end for end in ends[0] if end != "implausible"]
    assert len(drawn) >= 2048
    assert abs(drawn.count("collision") / len(drawn) - 0.5) < 0.03


class Recorder(VecEnvWrapper):
    def __init__(self, venv):
        super().__init__(venv)
        self.rewards, self.infos = [], []

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.rewards.append(rewards.copy())
        self.infos.append([dict(item) for item in infos])
        return obs, rewards, dones, infos


@pytest.mark.parametrize("b, truncations", [(-50.0, True), (50.0, False)])
def test_ppo_bootstraps_truncation_but_not_collision(b, truncations):
    from stable_baselines3 import PPO
    windows = StartWindows([FIXTURE], subgoal=True)
    env = Recorder(DreamVecEnv(GRUWorldModel().eval(), windows, CONFIG, n_envs=2, calibration=(0.0, b),
                               subgoal=True, max_steps=3, seed=0))
    ppo = PPO("MlpPolicy", env, n_steps=4, batch_size=8, n_epochs=1, learning_rate=0.0, gamma=0.99, seed=0, device="cpu")
    ppo.learn(total_timesteps=8)
    buffer = ppo.rollout_buffer.rewards
    seen = 0
    for step in range(4):
        for i in range(2):
            expected = env.rewards[step][i]
            info = env.infos[step][i]
            if info.get("TimeLimit.truncated", False):
                seen += 1
                obs = ppo.policy.obs_to_tensor(info["terminal_observation"])[0]
                with torch.no_grad():
                    expected = expected + 0.99 * ppo.policy.predict_values(obs)[0].item()
            assert buffer[step, i] == pytest.approx(expected, abs=1e-5)
    assert (seen > 0) == truncations
    if not truncations:
        assert all(info["dream_end"] == "collision" for row in env.infos for info in row)


def test_dream_replay_with_a_zero_error_model_matches_the_log():
    windows = StartWindows([FIXTURE], subgoal=True)
    starts = np.array([first_start(windows, 0), first_start(windows, 1)])
    model = ReplayModel()
    model.t = torch.as_tensor(starts)
    result = dream_replay(model, windows, CONFIG, subgoal=True, starts=starts)
    assert result["windows"] == 2 and result["dream_steps"] == result["logged_steps"]
    assert result["dream_crashes"] == result["logged_crashes"] == 1
    assert result["arrivals"] == 1 and result["implausible"] == 0
    assert result["dream_crash_per_step"] == pytest.approx(result["logged_crash_per_step"])
