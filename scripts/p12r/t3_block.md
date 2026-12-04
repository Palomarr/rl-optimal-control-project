# Task: phase 12r T3 — `dreamnav/gpusim/dynamics.py` batched rigid-body step

Create exactly ONE new file: `dreamnav/gpusim/dynamics.py`. Touch nothing else. Do not create, edit or delete
any other file (no scratch files, no patch files). Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`,
`.claude/`, or any existing file under `dreamnav/`. Do not run pytest (torch is not installed in your sandbox);
do not install anything. Use LF line endings. Module docstring on line 1. No `print`. No numpy.

The red test file is `tests/test_gpusim_dynamics.py` (already in the tree; do not edit it). It must pass
(12 tests) after your change; the reviewer runs it.

**HOW TO WORK.** Every formula is written out below; this is transcription, not derivation. Do NOT re-derive
the physics, do not explore the repo. Keep your thinking before the first write under ~1000 tokens.
1. Your FIRST tool call is `write` of the complete `dreamnav/gpusim/dynamics.py`.
2. Then run `python3 -c "import ast; ast.parse(open('dreamnav/gpusim/dynamics.py').read())"`, fix if needed, stop.

## Imports (exactly these)
```python
from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim.rotations import quat_mul, quat_normalize, quat_to_matrix
```
Existing helpers you may call (already in the tree, do not edit; xyzw quaternions, batched over leading dims):
`quat_to_matrix(q[...,4]) -> R[...,3,3]` (body→world rotation), `quat_mul(a, b)` (Hamilton product a⊗b, xyzw),
`quat_normalize(q)`.

## Rules for every tensor op
- Batched over N (leading dim). **No Python loops over N.** Loops over the 4 propellers are also not needed:
  use tensors.
- dtype and device come from the inputs: build every constant with
  `torch.tensor(<const>, dtype=x.dtype, device=x.device)` where `x` is the input state's `pos`.
- Pure functions: never write in place into an input tensor. Return new tensors.
- Matrix–vector products: `(R @ v[..., None])[..., 0]`; transpose: `R.transpose(-1, -2)`.

## `RigidState`
```python
@dataclass
class RigidState:
    pos: torch.Tensor      # [N,3] world
    quat: torch.Tensor     # [N,4] xyzw, body->world
    vel: torch.Tensor      # [N,3] world
    ang_vel: torch.Tensor  # [N,3] world

    def clone(self) -> RigidState: return RigidState(self.pos.clone(), self.quat.clone(), self.vel.clone(), self.ang_vel.clone())

    def where(self, mask, other) -> RigidState:
        # rows from self where mask (Tensor[N] bool), else from other
        m = mask[:, None]
        return RigidState(torch.where(m, self.pos, other.pos), torch.where(m, self.quat, other.quat),
                          torch.where(m, self.vel, other.vel), torch.where(m, self.ang_vel, other.ang_vel))
```

## `Conventions`
```python
@dataclass(frozen=True)
class Conventions:
    damping_norm: str = "vector"           # "vector" | "component"
    damping_frame: str = "body"            # "body" | "world"
    gyro: bool = True
    quat_update: str = "bullet_expmap"     # "bullet_expmap" | "first_order"
    position_uses: str = "new_vel"         # "new_vel" | "old_vel"
```
Add the comment `# T4 replaces these defaults with the fitted ones.` above the class.

## `motor_wrench(quat, rpm) -> (force_world [N,3], torque_body [N,3])`
```
rpm = rpm.clamp(0, C.MAX_RPM)                       # [N,4]
f   = C.KF * rpm**2                                 # [N,4] thrust per prop, along body +z
force_body  = stack([0, 0, f.sum(-1)])              # [N,3]
force_world = R(quat) @ force_body                  # R = quat_to_matrix(quat)
P = tensor(C.PROP_POS)                              # [4,3]
# torque of each prop force (0,0,f_i) applied at P_i: P_i x (0,0,f_i) = (P_i.y*f_i, -P_i.x*f_i, 0)
tx = (P[:,1] * f).sum(-1);  ty = (-P[:,0] * f).sum(-1)
tz = (tensor(C.YAW_TORQUE_SIGN) * C.KM * rpm**2).sum(-1)
torque_body = stack([tx, ty, tz], -1)
```

## `_damping(u, k1, k2, conv, R)` helper (u is [N,3], in the WORLD frame; returns the damping term, world frame)
```
if conv.damping_frame == "body": x = R^T @ u     else: x = u
if conv.damping_norm == "vector": d = x * (k1 + k2 * x.norm(dim=-1, keepdim=True))
else ("component"):              d = x * (k1 + k2 * x.abs())
if conv.damping_frame == "body": d = R @ d       (back to world)
return d
```

## `physics_step(s: RigidState, rpm: Tensor[N,4], conv: Conventions = Conventions()) -> RigidState`
`dt = C.PHYS_DT`. `R = quat_to_matrix(s.quat)`. `J = tensor(C.J)` (diagonal inertia, [3]).
```
force_world, torque_body = motor_wrench(s.quat, rpm)
# linear (world frame)
a = force_world / C.M + tensor([0, 0, -C.GRAVITY_ACC]) - _damping(s.vel, C.DAMP_LIN_K1, C.DAMP_LIN_K2, conv, R)
v_new = s.vel + a * dt
# angular: compute in the BODY frame
w_b = R^T @ s.ang_vel                                    # [N,3]
gyro_term = torch.cross(w_b, J * w_b, dim=-1)            # w x (J w); J diagonal so J w = J * w
if not conv.gyro: gyro_term = zeros_like(gyro_term)
alpha_b = (torque_body - gyro_term) / J
alpha_w = R @ alpha_b - _damping(s.ang_vel, C.DAMP_ANG_K1, C.DAMP_ANG_K2, conv, R)
w_new = s.ang_vel + alpha_w * dt                         # world frame
# position
pos_new = s.pos + (v_new if conv.position_uses == "new_vel" else s.vel) * dt
# orientation, using the NEW angular velocity, expressed in the body frame of the OLD orientation
wb = R^T @ w_new                                          # [N,3]
if conv.quat_update == "bullet_expmap":
    ang = wb.norm(dim=-1, keepdim=True)                   # [N,1]
    taylor = wb * (0.5 * dt - (dt ** 3) * 0.020833333333 * ang * ang)
    safe = torch.where(ang < 0.001, torch.ones_like(ang), ang)      # avoid 0/0 in the unselected lane
    exact = wb * (torch.sin(0.5 * ang * dt) / safe)
    axis = torch.where(ang < 0.001, taylor, exact)        # [N,3]; condition is [N,1], broadcasts over 3
    dq = torch.cat([axis, torch.cos(0.5 * ang * dt)], dim=-1)       # [N,4] xyzw
    q_new = quat_normalize(quat_mul(s.quat, dq))
else ("first_order"):
    dq = torch.cat([wb, torch.zeros_like(ang_or_wb[..., :1])], dim=-1)   # pure quaternion (wb, 0)
    q_new = quat_normalize(s.quat + 0.5 * quat_mul(s.quat, dq) * dt)
return RigidState(pos_new, q_new, v_new, w_new)
```
(In `first_order`, `ang` is not defined: use `torch.zeros_like(wb[..., :1])`.)

## `gpusim_precision()` — a context manager
```python
@contextlib.contextmanager
def gpusim_precision():
    saved = (torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    try:
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision = saved
```
Never touch `torch.backends.cuda.matmul.allow_tf32` or `torch.backends.cudnn.allow_tf32`.

## Acceptance (the reviewer checks; you cannot run it)
- `tests/test_gpusim_dynamics.py`: 12 passed.
- Exactly one file added; nothing else changed.
