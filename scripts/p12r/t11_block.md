# Task: phase 12r T11 — create `dreamnav/gpusim/sim.py` (GpuSim: the batched DreamNavEnv step)

Create exactly ONE new file: `dreamnav/gpusim/sim.py`. Do not create, edit or delete any other file.
Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`, `.claude/`, any other file under `dreamnav/`.
Do not run pytest (pybullet is not installed in your sandbox); do not install anything. Use LF line endings.

The red test file is `tests/test_gpusim_sim.py` (already in the tree; do not edit it). It must pass
(14 tests with the parametrisation: 14 passed with CUDA, 13 passed + 1 skipped without); the reviewer runs it.

**HOW TO WORK.** Transcribe the code below exactly, character for character. Do not explore the repo, do not
"improve", rename, reorder or simplify anything, do not add or remove imports. Keep your thinking before the
first write under ~1000 tokens.
1. Your FIRST tool call is the `write` that creates `dreamnav/gpusim/sim.py` with the code below.
2. Then run `python3 -c "import ast; ast.parse(open('dreamnav/gpusim/sim.py').read())"`, fix only a
   syntax error if one is reported, and stop.

## Rules the code already follows (do not break them)
- No Python loops over N (rows). The only Python loops are the 6-iteration control loop and the 4-iteration
  physics loop in `_step`, both over batched tensors.
- `physics_step(..., force_quat=fq)` is called with the pose at the START of the previous substep (`fq` is
  updated to `new.quat` before `new` is replaced, in one tuple assignment). Do not drop `force_quat`.
- Contact is checked on `pose3` (the pose after physics substep 3); the bounds rule uses the post-substep-4 `pos`.
- The action is cast to float32 and clipped to [-1, 1] in float32 (`a32`) BEFORE any use; the smoothness term
  and `previous_action` use `a32`; only the velocity target uses the float64 copy `a`.
- `reached` requires `~collided`. `yaw_target` is wrapped with `torch.remainder(yt + math.pi, 2 * math.pi) - math.pi`.
- Collided rows are frozen with `.where(active, ...)` / `torch.where(active, ...)` on rigid state, PID state,
  `yaw_target` and `force_quat`.
- `reset_rows` resets the tracker (`tracker_leg` = -1, `tracker_arc` = 0) of the reset rows.
- `get_state` includes `"generator"`; `set_state` restores it.
- The two `# noqa: B008` comments stay exactly where they are.

## Code (exactly this, the whole file `dreamnav/gpusim/sim.py`)
```python
"""Batched replica of DreamNavEnv.step on challenge layouts (phase 12r T11).

Every op is batched over N envs; the only Python loops are the 6 control iterations and the 4 physics
substeps. Internal state is in `dtype`; observations are float32, like the env's.
"""
import math

import numpy as np
import torch

from dreamnav.config import EnvConfig
from dreamnav.gpusim.dynamics import (
    Conventions,
    RigidState,
    gpusim_precision,
    physics_step,
)
from dreamnav.gpusim.geometry import contact, lidar_ranges
from dreamnav.gpusim.layout_pool import LayoutPool, build_pool
from dreamnav.gpusim.pid import PIDState, compute_control
from dreamnav.gpusim.rotations import bullet_euler_from_quat
from dreamnav.gpusim.subgoal import batched_subgoal

STATE_KEYS = ("pos", "quat", "vel", "ang_vel", "force_quat", "last_rpy", "integral_rpy_e", "integral_pos_e",
              "yaw_target", "goal_index", "steps", "previous_action", "layout_index", "tracker_leg", "tracker_arc")


def _pad_to(paths, length):
    """paths [P,3,L,2] -> [P,3,length,2], padded by repeating each path's last point."""
    if paths.shape[2] >= length:
        return paths
    tail = paths[:, :, -1:, :].expand(-1, -1, length - paths.shape[2], -1)
    return torch.cat([paths, tail], dim=2)


def merge_pools(a: LayoutPool, b: LayoutPool) -> LayoutPool:
    """Rows of a, then rows of b (on a's device); paths padded to the longer L."""
    b = b.to(a.ids.device)
    length = max(a.paths.shape[2], b.paths.shape[2])
    return LayoutPool(
        ids=torch.cat([a.ids, b.ids]), W=torch.cat([a.W, b.W]), start=torch.cat([a.start, b.start]),
        goals=torch.cat([a.goals, b.goals]), box_c=torch.cat([a.box_c, b.box_c]),
        box_h=torch.cat([a.box_h, b.box_h]), box_mask=torch.cat([a.box_mask, b.box_mask]),
        paths=torch.cat([_pad_to(a.paths, length), _pad_to(b.paths, length)]),
        path_len=torch.cat([a.path_len, b.path_len]))


class GpuSim:
    def __init__(self, pool: LayoutPool, n_envs: int, device, dtype=torch.float64, seed: int = 0,
                 config: EnvConfig = EnvConfig(scenario="challenge"),  # noqa: B008
                 conventions: Conventions = Conventions(), subgoal: bool = True):  # noqa: B008
        self.device = torch.device(device)
        self.dtype = dtype
        self.n = int(n_envs)
        self.config = config
        self.conventions = conventions
        self.subgoal = subgoal
        self.generator = torch.Generator(self.device)
        self.generator.manual_seed(int(seed))
        self._set_pool(pool)
        n, kw = self.n, {"dtype": dtype, "device": self.device}
        z3 = torch.zeros(n, 3, **kw)
        self.rigid = RigidState(z3.clone(), torch.zeros(n, 4, **kw), z3.clone(), z3.clone())
        # PyBullet's cached link orientation: the pose at the start of the previous physics substep (motor_wrench)
        self.force_quat = torch.zeros(n, 4, **kw)
        self.pid = PIDState.zeros(n, dtype=dtype, device=self.device)
        self.yaw_target = torch.zeros(n, **kw)
        self.goal_index = torch.zeros(n, dtype=torch.int64, device=self.device)
        self.steps = torch.zeros(n, dtype=torch.int64, device=self.device)
        self.previous_action = torch.zeros(n, 4, dtype=torch.float32, device=self.device)
        self.layout_index = torch.zeros(n, dtype=torch.int64, device=self.device)
        self.tracker_leg = torch.full((n,), -1, dtype=torch.int64, device=self.device)
        self.tracker_arc = torch.zeros(n, dtype=torch.float64, device=self.device)

    def _set_pool(self, pool: LayoutPool):
        self.pool = pool.to(self.device)
        self.W = self.pool.W.to(self.dtype)
        self.start = self.pool.start.to(self.dtype)
        self.goals = self.pool.goals.to(self.dtype)
        self.box_c = self.pool.box_c.to(self.dtype)
        self.box_h = self.pool.box_h.to(self.dtype)

    # ---------------------------------------------------------------- observations
    def _observation(self, rigid, goal, lidar):
        rpy = bullet_euler_from_quat(rigid.quat)
        return torch.cat([lidar, rigid.vel, rpy, rigid.ang_vel, goal - rigid.pos], dim=-1).to(torch.float32)

    def _lidar(self, rigid):
        li = self.layout_index
        return lidar_ranges(rigid.pos, rigid.quat, self.box_c[li], self.box_h[li], self.pool.box_mask[li])

    def _current_goal(self):
        return self.goals[self.layout_index, self.goal_index.clamp(max=2)]

    def _policy(self, obs, mask):
        """SubgoalObservation on the rows in mask (tracker state updated there only); other rows: raw obs."""
        if not self.subgoal:
            return obs.clone()
        leg = self.goal_index
        on = mask & (leg < 3)
        legc = leg.clamp(max=2)
        changed = leg != self.tracker_leg
        start_arc = torch.where(changed, torch.zeros_like(self.tracker_arc), self.tracker_arc)
        paths = self.pool.paths[self.layout_index, legc]
        waypoint = self.pool.goals[self.layout_index, legc].to(torch.float64)
        position = self.rigid.pos.to(torch.float64)
        point, arc = batched_subgoal(paths, waypoint, position, start_arc)
        self.tracker_leg = torch.where(on, leg, self.tracker_leg)
        self.tracker_arc = torch.where(on, arc, self.tracker_arc)
        out = obs.clone()
        out[:, 41:44] = torch.where(on[:, None], (point - position).to(torch.float32), obs[:, 41:44])
        return out

    # ---------------------------------------------------------------- reset
    def reset_rows(self, mask, layout_index, start_override=None):
        """Course-start reset of the rows in mask to layout_index (pool rows). start_override: Part 2 hook."""
        with gpusim_precision():
            m = mask.to(self.device)
            li = torch.where(m, layout_index.to(self.device), self.layout_index)
            self.layout_index = li
            n, kw = self.n, {"dtype": self.dtype, "device": self.device}
            quat = torch.zeros(n, 4, **kw)
            quat[:, 3] = 1.0
            z3 = torch.zeros(n, 3, **kw)
            fresh = RigidState(self.start[li].clone(), quat, z3.clone(), z3.clone())
            self.rigid = fresh.where(m, self.rigid)
            self.force_quat = torch.where(m[:, None], quat, self.force_quat)
            self.pid = PIDState.zeros(n, dtype=self.dtype, device=self.device).where(m, self.pid)
            self.yaw_target = torch.where(m, torch.zeros_like(self.yaw_target), self.yaw_target)
            self.goal_index = torch.where(m, torch.zeros_like(self.goal_index), self.goal_index)
            self.steps = torch.where(m, torch.zeros_like(self.steps), self.steps)
            self.previous_action = torch.where(m[:, None], torch.zeros_like(self.previous_action),
                                               self.previous_action)
            self.tracker_leg = torch.where(m, torch.full_like(self.tracker_leg, -1), self.tracker_leg)
            self.tracker_arc = torch.where(m, torch.zeros_like(self.tracker_arc), self.tracker_arc)

    def reset(self, layout_index=None):
        with gpusim_precision():
            if layout_index is None:
                layout_index = torch.randint(0, len(self.pool.ids), (self.n,), generator=self.generator,
                                             device=self.device)
            every = torch.ones(self.n, dtype=torch.bool, device=self.device)
            self.reset_rows(every, layout_index)
            obs = self._observation(self.rigid, self._current_goal(), self._lidar(self.rigid))
            return obs, self._policy(obs, every)

    # ---------------------------------------------------------------- step
    def step(self, action):
        with gpusim_precision():
            return self._step(action)

    def _step(self, action):
        cfg = self.config
        dt, kw = self.dtype, {"dtype": self.dtype, "device": self.device}
        a32 = action.to(device=self.device, dtype=torch.float32).clamp(-1.0, 1.0)
        a = a32.to(dt)
        scale = torch.tensor([cfg.max_speed_xy, cfg.max_speed_xy, cfg.max_speed_z], **kw)
        local = a[:, :3] * scale
        yaw_rate = (a32[:, 3] * cfg.max_yaw_rate).to(dt)
        li = self.layout_index
        box_c, box_h, box_mask = self.box_c[li], self.box_h[li], self.pool.box_mask[li]
        W = self.W[li]
        old_goal = self.goals[li, self.goal_index]
        old_pos = self.rigid.pos
        distance_before = (old_goal - old_pos).norm(dim=-1)

        rigid, pid, yaw_target, force_quat = self.rigid, self.pid, self.yaw_target, self.force_quat
        collided = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        collision_iter = torch.full((self.n,), -1, dtype=torch.int64, device=self.device)
        for k in range(cfg.control_hz // cfg.navigation_hz):
            active = ~collided
            yaw = bullet_euler_from_quat(rigid.quat)[:, 2]
            c, s = torch.cos(yaw), torch.sin(yaw)
            velocity = torch.stack([c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1],
                                    local[:, 2]], dim=-1)
            yt = yaw_target + a[:, 3] * cfg.max_yaw_rate / cfg.control_hz
            yt = torch.remainder(yt + math.pi, 2 * math.pi) - math.pi
            rpm, pid_new = compute_control(pid, rigid.pos, rigid.quat, rigid.vel, velocity, yt, yaw_rate)
            new, fq = rigid, force_quat
            for sub in range(cfg.physics_hz // cfg.control_hz):
                new, fq = physics_step(new, rpm, self.conventions, force_quat=fq), new.quat
                if sub == 2:
                    pose3 = new
            pos = new.pos
            touch = contact(pose3.pos, pose3.quat, box_c, box_h, box_mask)
            out = ((pos[:, 0].abs() > 3.96) | (pos[:, 1].abs() > W - 0.04) | (pos[:, 2] < 0.08)
                   | (pos[:, 2] > 2.96))
            hit = active & (touch | out)
            rigid = new.where(active, rigid)
            force_quat = torch.where(active[:, None], fq, force_quat)
            pid = pid_new.where(active, pid)
            yaw_target = torch.where(active, yt, yaw_target)
            collision_iter = torch.where(hit, torch.full_like(collision_iter, k), collision_iter)
            collided = collided | hit
        self.rigid, self.pid, self.yaw_target, self.force_quat = rigid, pid, yaw_target, force_quat
        self.steps = self.steps + 1

        lidar = self._lidar(rigid)
        model_next = self._observation(rigid, old_goal, lidar)
        d32 = model_next[:, 41:44]
        distance_after = torch.sqrt((d32 * d32).sum(-1)).to(torch.float64)
        progress = distance_before.to(torch.float64) - distance_after
        reached = (distance_after < cfg.goal_radius) & ~collided
        self.goal_index = self.goal_index + reached.long()
        success = self.goal_index == 3
        smooth = ((a32 - self.previous_action) ** 2).sum(-1).to(torch.float64)
        clear = torch.clamp(cfg.clearance_distance - model_next[:, :32].amin(-1).to(torch.float64), min=0.0)
        reward = (cfg.progress_weight * progress - cfg.collision_weight * collided.to(torch.float64)
                  - cfg.smoothness_weight * smooth - cfg.clearance_weight * clear
                  - cfg.time_cost + cfg.goal_bonus * reached.to(torch.float64))
        self.previous_action = a32.clone()
        terminated = collided | success
        truncated = (self.steps >= cfg.max_steps) & ~terminated
        done = terminated | truncated
        position = rigid.pos.clone()
        goal_index = self.goal_index.clone()

        obs = self._observation(rigid, self._current_goal(), lidar)
        every = torch.ones(self.n, dtype=torch.bool, device=self.device)
        policy_obs = self._policy(obs, every)
        terminal_obs, terminal_policy_obs = obs.clone(), policy_obs.clone()
        draw = torch.randint(0, len(self.pool.ids), (self.n,), generator=self.generator, device=self.device)
        if bool(done.any()):
            self.reset_rows(done, draw)
            fresh = self._observation(self.rigid, self._current_goal(), self._lidar(self.rigid))
            fresh_policy = self._policy(fresh, done)
            obs = torch.where(done[:, None], fresh, obs)
            policy_obs = torch.where(done[:, None], fresh_policy, policy_obs)
        info = {"collision": collided, "success": success, "reached": reached, "goal_index": goal_index,
                "position": position, "collision_iter": collision_iter, "terminal_obs": terminal_obs,
                "terminal_policy_obs": terminal_policy_obs, "model_next_obs": model_next}
        return obs, policy_obs, reward, terminated, truncated, info

    # ---------------------------------------------------------------- state
    def get_state(self) -> dict:
        d = {"pos": self.rigid.pos, "quat": self.rigid.quat, "vel": self.rigid.vel, "ang_vel": self.rigid.ang_vel,
             "force_quat": self.force_quat, "last_rpy": self.pid.last_rpy, "integral_rpy_e": self.pid.integral_rpy_e,
             "integral_pos_e": self.pid.integral_pos_e, "yaw_target": self.yaw_target,
             "goal_index": self.goal_index, "steps": self.steps, "previous_action": self.previous_action,
             "layout_index": self.layout_index, "tracker_leg": self.tracker_leg, "tracker_arc": self.tracker_arc}
        out = {k: v.clone() for k, v in d.items()}
        out["generator"] = self.generator.get_state()
        return out

    def set_state(self, d: dict):
        t = {k: d[k].to(self.device).clone() for k in STATE_KEYS}
        self.rigid = RigidState(t["pos"], t["quat"], t["vel"], t["ang_vel"])
        self.force_quat = t["force_quat"]
        self.pid = PIDState(t["last_rpy"], t["integral_rpy_e"], t["integral_pos_e"])
        self.yaw_target, self.goal_index, self.steps = t["yaw_target"], t["goal_index"], t["steps"]
        self.previous_action, self.layout_index = t["previous_action"], t["layout_index"]
        self.tracker_leg, self.tracker_arc = t["tracker_leg"], t["tracker_arc"]
        self.generator.set_state(d["generator"].clone())

    def from_env_state(self, row: int, s: dict, tracker_leg, tracker_arc: float):
        """Load one DreamNavEnv.get_sim_state() dict (and the SubgoalTracker leg/arc) into row `row`."""
        hit = (self.pool.ids == int(s["layout_id"])).nonzero()
        if len(hit) == 0:
            self._set_pool(merge_pools(self.pool, build_pool([int(s["layout_id"])], workers=1)))
            index = len(self.pool.ids) - 1
        else:
            index = int(hit[0, 0])

        def put(x, value):
            x = x.clone()
            x[row] = torch.as_tensor(np.asarray(value), dtype=x.dtype, device=self.device)
            return x

        self.rigid = RigidState(put(self.rigid.pos, s["pos"]), put(self.rigid.quat, s["quat"]),
                                put(self.rigid.vel, s["vel"]), put(self.rigid.ang_vel, s["ang_vel"]))
        # s["force_quat"] = the env's cached link orientation (getLinkState(drone, 4)[1]) when logged; without it,
        # quat, which is what set_sim_state leaves (resetBasePositionAndOrientation refreshes the link cache)
        self.force_quat = put(self.force_quat, s["force_quat"] if "force_quat" in s else s["quat"])
        self.pid = PIDState(put(self.pid.last_rpy, s["last_rpy"]), put(self.pid.integral_rpy_e, s["integral_rpy_e"]),
                            put(self.pid.integral_pos_e, s["integral_pos_e"]))
        self.yaw_target = put(self.yaw_target, float(s["yaw_target"]))
        self.goal_index = put(self.goal_index, int(s["goal_index"]))
        self.steps = put(self.steps, int(s["steps"]))
        self.previous_action = put(self.previous_action, np.asarray(s["previous_action"], dtype=np.float32))
        self.layout_index = put(self.layout_index, index)
        self.tracker_leg = put(self.tracker_leg, -1 if tracker_leg is None else int(tracker_leg))
        self.tracker_arc = put(self.tracker_arc, float(tracker_arc))
```
