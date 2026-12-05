"""SB3 VecEnv over GpuSim (phase 12r T14). No pybullet import: spaces are built here, equal to DreamNavEnv's."""
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from dreamnav.gpusim.sim import GpuSim


def dreamnav_spaces(config):
    """(observation_space, action_space), built exactly as DreamNavEnv.__init__ builds them."""
    action_space = spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
    lo = np.full(44, -np.inf, dtype=np.float32)
    hi = np.full(44, np.inf, dtype=np.float32)
    lo[:32], hi[:32] = 0, config.lidar_range
    lo[35:38], hi[35:38] = -np.pi, np.pi
    observation_space = spaces.Box(lo, hi, dtype=np.float32)
    return observation_space, action_space


class GpuSimVecEnv(VecEnv):
    def __init__(self, sim: GpuSim, use_policy_obs: bool = True):
        self.sim = sim
        self.use_policy_obs = bool(use_policy_obs)
        self._actions = None
        observation_space, action_space = dreamnav_spaces(sim.config)
        super().__init__(sim.n, observation_space, action_space)

    def reset(self):
        obs, policy_obs = self.sim.reset()
        out = policy_obs if self.use_policy_obs else obs
        self.reset_infos = [{} for _ in range(self.num_envs)]
        return out.detach().cpu().numpy().astype(np.float32)

    def step_async(self, actions):
        self._actions = torch.as_tensor(np.asarray(actions), dtype=torch.float32)

    def step_wait(self):
        obs, policy_obs, reward, terminated, truncated, info = self.sim.step(self._actions)
        self._actions = None
        if self.use_policy_obs:
            out, terminal = policy_obs, info["terminal_policy_obs"]
        else:
            out, terminal = obs, info["terminal_obs"]
        out = out.detach().cpu().numpy().astype(np.float32)
        terminal = terminal.detach().cpu().numpy().astype(np.float32)
        rewards = reward.detach().cpu().numpy().astype(np.float32)
        terminated = terminated.detach().cpu().numpy().astype(bool)
        truncated = truncated.detach().cpu().numpy().astype(bool)
        dones = terminated | truncated
        infos = []
        for i in range(self.num_envs):
            row = {"TimeLimit.truncated": bool(truncated[i] and not terminated[i])}
            if dones[i]:
                row["terminal_observation"] = terminal[i].copy()
            infos.append(row)
        return out, rewards, dones, infos

    def close(self):
        return None

    def get_attr(self, attr_name, indices=None):
        if attr_name == "render_mode":
            return [None] * self.sim.n
        raise NotImplementedError(f"GpuSimVecEnv.get_attr({attr_name!r})")

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError(f"GpuSimVecEnv.set_attr({attr_name!r})")

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError(f"GpuSimVecEnv.env_method({method_name!r})")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        if seed is None:
            seed = int(np.random.randint(0, np.iinfo(np.uint32).max, dtype=np.uint32))
        self.sim.generator.manual_seed(int(seed))
        return [int(seed)] * self.num_envs

    def get_state(self):
        return self.sim.get_state()

    def set_state(self, state):
        self.sim.set_state(state)
