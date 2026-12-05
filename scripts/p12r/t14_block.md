# Task: phase 12r T14 - create `dreamnav/gpusim/sb3_adapter.py`

Create exactly ONE new file: `dreamnav/gpusim/sb3_adapter.py`. Do not create, edit or delete any other file.
Do not modify `tests/test_gpusim_sb3_adapter.py` (already in the tree; it is the red test). Do not edit
`tests/`, `docs/`, `data/`, `runs/`, `scripts/`, `.claude/`, `dreamnav/gpusim/__init__.py`,
`dreamnav/gpusim/sim.py`. Do not run pytest (pybullet is not installed in your sandbox); do not install
anything. Use LF line endings.

The red test file `tests/test_gpusim_sb3_adapter.py` must pass (10 tests). The reviewer runs it with:
`MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' tests/test_gpusim_sb3_adapter.py -q -p no:warnings"`

**HOW TO WORK.** Transcribe the code below exactly, character for character. Do not explore the repo, do not
"improve", rename, reorder or simplify anything, do not add imports. Keep your thinking before the first
write under ~1000 tokens.
1. Your FIRST tool call is the `write` that creates `dreamnav/gpusim/sb3_adapter.py` with the code block.
2. Then run `python3 -c "import ast; ast.parse(open('dreamnav/gpusim/sb3_adapter.py').read())"`,
   fix only a syntax error if one is reported, and stop.

## Rules the code already follows (do not break them)
- No `pybullet`, `gym_pybullet_drones` or `dreamnav.env` import: the spaces are built here, equal to
  `DreamNavEnv`'s (the guard test imports every gpusim module with pybullet blocked).
- `self.sim` is set BEFORE `super().__init__`, because SB3's `VecEnv.__init__` calls
  `self.get_attr("render_mode")`.
- Every info dict has `"TimeLimit.truncated"` (a Python `bool`, True only on truncated-and-not-terminated
  rows); `"terminal_observation"` is present only on done rows and holds the sim's PRE-reset row
  (`info["terminal_policy_obs"]` or `info["terminal_obs"]`), never the returned post-reset obs.
- Observations and rewards are float32 numpy; dones are numpy bool.
- `get_attr("render_mode")` returns `[None] * N`; any other `get_attr`, every `set_attr` and every
  `env_method` raise `NotImplementedError`.
- `seed(seed)` reseeds `sim.generator` (the generator `GpuSim.reset` and autoreset draw layouts from).

## Code (exactly this, the whole file `dreamnav/gpusim/sb3_adapter.py`)
```python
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
```
