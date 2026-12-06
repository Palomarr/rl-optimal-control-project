# Task: phase 12r Part 2 T7 — create `dreamnav/supermimic/imagine.py`

Create exactly ONE new file: `dreamnav/supermimic/imagine.py`.
Do not create, edit or delete any other file. Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`,
`.claude/`, or any existing file under `dreamnav/`. Do not run pytest; do not install anything. Use LF line endings.

The red test file is `tests/test_sm_imagine.py` (17 tests), already in the tree; do not edit it. It fails now
with `ImportError: cannot import name 'imagine'`. It must pass (17 tests); the reviewer runs it.

**HOW TO WORK.** Transcribe the code below exactly, character for character. Do not explore the repo, do not
"improve", rename, reorder or simplify anything, do not add imports. Keep your thinking before the first
write under ~1000 tokens.
1. Your FIRST tool call is the `write` that creates `dreamnav/supermimic/imagine.py` with the FILE below.
2. Then run `python3 -c "import ast; ast.parse(open('dreamnav/supermimic/imagine.py').read())"`,
   fix only a syntax error if one is reported, and stop.

## Rules the code already follows (do not break them)
- The lidar comes from `geometry.lidar_ranges_grad` (NOT `geometry.lidar_ranges`): same values, finite gradient.
- `reset` detaches everything it reads from `batch`; the GRU burn-in runs under `torch.no_grad()` over frames
  `0 .. H-2` only (the last frame is the start row), and a padded slot keeps the hidden state unchanged.
- `step` order is a contract: clip the action for the reward only -> dynamics with the RAW `action` ->
  termination terms at the NEW pose -> reward -> `last_action = a_c` (NOT detached) -> `goal_index` advance ->
  `_obs`. `d_before` uses the pre-step position; `d_after` uses the new position and the OLD goal.
- `reached` is hard: `d_after.detach() < goal_radius`, gated by `goal_index < 3`. No sigmoid on the bonus.
- `p_succ` is multiplied by `(goal_index >= 2).float()` with the pre-step `goal_index`.
- `batched_subgoal` is called by its module-level name with `pos.detach()` (a test patches
  `dreamnav.supermimic.imagine.batched_subgoal` and checks that argument).
- The critic observation is `cat[rep 15, body-frame subgoal 3, lidar 32, one-hot 3]` = 53 wide; the one-hot is of
  `goal_index.clamp(max=2)` as it is when `_obs` runs (after the advance inside `step`).
- Nothing is reset inside `step`; there is no hard termination.

## FILE: `dreamnav/supermimic/imagine.py` (exactly this, the whole file)
```python
"""Imagined environment for the SuperMimic reproduction (phase 12r Part 2 T7)."""

import torch
import torch.nn.functional as F

from dreamnav.config import EnvConfig
from dreamnav.gpusim import geometry
from dreamnav.gpusim.rotations import bullet_euler_from_quat, quat_to_matrix
from dreamnav.gpusim.subgoal import batched_subgoal
from dreamnav.supermimic.rep import extract_aux, represent, world_velocities

X_LIMIT, Y_MARGIN, Z_LOW, Z_HIGH = 3.96, 0.04, 0.08, 2.96
SUCCESS_SHARPNESS = 0.05


class ImaginedEnv:
    """Differentiable rollout of a learned dynamics model with the simulator's observation and reward.

    State (all [B, ...]): aux, rep, hidden, last_action, layout_index, goal_index, tracker_leg, tracker_arc.
    Nothing is reset inside imagination and there is no hard termination: step returns a termination
    probability instead.
    """

    def __init__(self, dynamics, pool, config: EnvConfig, soft_s: float = 0.01, lidar_grad: bool = True):
        self.dynamics = dynamics
        self.config = config
        self.soft_s = float(soft_s)
        self.lidar_grad = bool(lidar_grad)
        pool = pool.to(next(dynamics.parameters()).device)
        self.W = pool.W.float()
        self.goals = pool.goals.float()
        self.box_c = pool.box_c.float()
        self.box_h = pool.box_h.float()
        self.box_mask = pool.box_mask
        self.paths = pool.paths
        self.hidden = None
        self.last_terms = {}

    def reset(self, batch: dict, history: dict | None = None, pad=None) -> dict:
        full = batch["full"].detach().float()
        self.aux = extract_aux(full)
        self.rep = represent(full)
        self.last_action = batch["prev_action"].detach().float()
        self.layout_index = batch["layout_index"].detach().long()
        self.goal_index = batch["goal_index"].detach().long()
        self.tracker_leg = batch["tracker_leg"].detach().long()
        self.tracker_arc = batch["tracker_arc"].detach().double()
        self.hidden = None
        self.last_terms = {}
        if history is not None:
            hidden = None
            with torch.no_grad():
                for j in range(history["full"].shape[1] - 1):
                    frame = history["full"][:, j].float()
                    action = history["action"][:, j].float()
                    _, _, new = self.dynamics(represent(frame), action, extract_aux(frame), hidden)
                    old = torch.zeros_like(new) if hidden is None else hidden
                    hidden = torch.where(pad[:, j][None, :, None], old, new)
            self.hidden = hidden
        return self._obs(self._lidar())

    def _lidar(self):
        li = self.layout_index
        lidar = geometry.lidar_ranges_grad(self.aux[:, 0:3], self.aux[:, 3:7], self.box_c[li], self.box_h[li],
                                           self.box_mask[li])
        return lidar if self.lidar_grad else lidar.detach()

    def _obs(self, lidar):
        aux, rep, li = self.aux, self.rep, self.layout_index
        pos, q = aux[:, 0:3], aux[:, 3:7]
        vel_w, ang_w = world_velocities(aux, rep)
        e = bullet_euler_from_quat(q)
        on = self.goal_index < 3
        legc = self.goal_index.clamp(max=2)
        goal = self.goals[li, legc]
        start_arc = torch.where(self.goal_index != self.tracker_leg, torch.zeros_like(self.tracker_arc),
                                self.tracker_arc)
        point, arc = batched_subgoal(self.paths[li, legc], goal, pos.detach(), start_arc)
        self.tracker_leg = torch.where(on, self.goal_index, self.tracker_leg)
        self.tracker_arc = torch.where(on, arc, self.tracker_arc)
        sub = torch.where(on[:, None], point.float() - pos, goal - pos)
        policy = torch.cat([lidar, vel_w, e, ang_w, sub], dim=-1)
        sub_body = (quat_to_matrix(q).transpose(-1, -2) @ sub.unsqueeze(-1)).squeeze(-1)
        leg_onehot = F.one_hot(legc, 3).float()
        critic = torch.cat([rep, sub_body, lidar, leg_onehot], dim=-1)
        return {"policy": policy, "goal": sub, "critic": critic}

    def step(self, action):
        cfg, li, s = self.config, self.layout_index, self.soft_s
        # 1. clip for the reward only; the dynamics get the raw action
        a_c = action.clamp(-1.0, 1.0)
        old_goal = self.goals[li, self.goal_index.clamp(max=2)]
        d_before = (old_goal - self.aux[:, 0:3]).norm(dim=-1)
        self.aux, self.rep, self.hidden = self.dynamics(self.rep, action, self.aux, self.hidden)
        # 2. soft termination terms at the new pose
        pos, q = self.aux[:, 0:3], self.aux[:, 3:7]
        lidar = self._lidar()
        d_after = (old_goal - pos).norm(dim=-1)
        cl = geometry.soft_clearance(pos, q, self.box_c[li], self.box_h[li], self.box_mask[li],
                                     shrink=geometry.CONTACT_SHRINK)
        p_contact = torch.sigmoid((geometry.DELTA - cl) / s)
        m = torch.stack([pos[:, 0].abs() - X_LIMIT, pos[:, 1].abs() - (self.W[li] - Y_MARGIN),
                         Z_LOW - pos[:, 2], pos[:, 2] - Z_HIGH], dim=-1).amax(dim=-1)
        p_bounds = torch.sigmoid(m / s)
        p_coll = 1 - (1 - p_bounds) * (1 - p_contact)
        d_final = (self.goals[li, 2] - pos).norm(dim=-1)
        p_succ = (torch.sigmoid((1 - d_final / cfg.goal_radius) / SUCCESS_SHARPNESS)
                  * (self.goal_index >= 2).float())
        term_prob = 1 - (1 - p_coll) * (1 - p_succ)
        # 3. reward; the goal bonus is hard and carries no gradient
        reached = (d_after.detach() < cfg.goal_radius) & (self.goal_index < 3)
        smooth = ((a_c - self.last_action) ** 2).sum(-1)
        clear = torch.clamp(cfg.clearance_distance - lidar.amin(-1), min=0.0)
        reward = (cfg.progress_weight * (d_before - d_after) - cfg.collision_weight * p_coll
                  - cfg.smoothness_weight * smooth - cfg.clearance_weight * clear
                  - cfg.time_cost + cfg.goal_bonus * reached.float())
        self.last_terms = {"p_bounds": p_bounds, "p_contact": p_contact, "p_coll": p_coll, "p_succ": p_succ,
                           "reached": reached}
        # 4-6. carry the clipped action (not detached), advance the goal, observe
        self.last_action = a_c
        self.goal_index = self.goal_index + reached.long()
        return self._obs(lidar), reward, term_prob
```
