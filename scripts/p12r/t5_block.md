# Task: phase 12r T5 — `dreamnav/gpusim/pid.py` batched port of DSLPIDControl

Create exactly ONE new file: `dreamnav/gpusim/pid.py`. Touch nothing else. Do not create, edit or delete any
other file (no scratch files, no patch files). Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`,
`.claude/`, or any existing file under `dreamnav/`. Do not run pytest (torch is not installed in your sandbox);
do not install anything. Use LF line endings. Module docstring on line 1. No `print`. **No numpy, no pybullet,
no scipy imports.**

The red test file is `tests/test_gpusim_pid.py` (already in the tree; do not edit it). It must pass (6 tests);
the reviewer runs it.

**HOW TO WORK.** This is a line-by-line transcription of the reference below into batched torch. Do NOT
"improve" or "fix" anything in the reference; do not explore the repo. Keep your thinking before the first
write under ~1000 tokens.
1. Your FIRST tool call is `write` of the complete `dreamnav/gpusim/pid.py`.
2. Then run `python3 -c "import ast; ast.parse(open('dreamnav/gpusim/pid.py').read())"`, fix if needed, stop.

## Imports (exactly these)
```python
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim.rotations import (bullet_euler_from_quat, quat_normalize, quat_to_matrix,
                                       scipy_euler_xyz_from_matrix, scipy_quat_from_euler_xyz)
```
Existing helpers (already in the tree; batched over leading dims; quaternions xyzw):
- `quat_to_matrix(q[...,4]) -> R[...,3,3]` = PyBullet `getMatrixFromQuaternion` reshaped (3,3) (it divides by |q|², so it also normalizes).
- `bullet_euler_from_quat(q) -> [...,3]` = PyBullet `getEulerFromQuaternion`.
- `scipy_euler_xyz_from_matrix(R) -> [...,3]` = `Rotation.from_matrix(R).as_euler('XYZ')`.
- `scipy_quat_from_euler_xyz(e) -> [...,4]` = `Rotation.from_euler('XYZ', e).as_quat()`.
- `quat_normalize(q)` = `q / q.norm(dim=-1, keepdim=True)`.

## Rules
- Batched over N; **no Python loops over N**. Pure: never write in place into an input tensor.
- dtype/device from the inputs: build constants with `torch.tensor(<const>, dtype=pos.dtype, device=pos.device)`.
- Matrix–vector: `(M @ v[..., None])[..., 0]`. Column k of a batched matrix R: `R[..., :, k]`.
- Per-element clip: `torch.clamp(x, lo, hi)`. Clipping only some components: build the result with `torch.cat`
  of clamped slices (no in-place slice assignment).

## `PIDState`
```python
@dataclass
class PIDState:
    last_rpy: torch.Tensor        # [N,3]
    integral_rpy_e: torch.Tensor  # [N,3]
    integral_pos_e: torch.Tensor  # [N,3]

    @classmethod
    def zeros(cls, n, dtype=torch.float32, device="cpu") -> PIDState:
        z = lambda: torch.zeros(n, 3, dtype=dtype, device=device)  # noqa: E731
        return cls(z(), z(), z())

    def clone(self) -> PIDState: (clone each field)

    def where(self, mask, other) -> PIDState:   # rows from self where mask (Tensor[N] bool), else from other
        m = mask[:, None]; return PIDState(torch.where(m, self.last_rpy, other.last_rpy), ... same for the other two)
```

## `compute_control(pid, pos, quat, vel, target_vel, target_yaw, target_yaw_rate) -> (rpm [N,4], new_pid)`
Shapes: pos, vel, target_vel `[N,3]`; quat `[N,4]`; target_yaw, target_yaw_rate `[N]`.
`dt = C.CTRL_DT`. `target_pos = pos` (so `pos_e` is exactly zero, but compute it as written).
`target_rpy = (0, 0, target_yaw)`; `target_rpy_rates = (0, 0, target_yaw_rate)` → as `[N,3]` via `torch.stack`.

### Reference (installed DSLPIDControl.py; transcribe each line, batched)
```
# ---- _dslPIDPositionControl ----
L194 cur_rotation = quat_to_matrix(quat)                                    # [N,3,3]
L195 pos_e = target_pos - pos
L196 vel_e = target_vel - vel
L197 integral_pos_e = pid.integral_pos_e + pos_e*dt
L198 integral_pos_e = clip(integral_pos_e, -2., 2.)
L199 integral_pos_e[2] = clip(integral_pos_e[2], -0.15, .15)                # only component 2 (use cat of slices)
L201 target_thrust = P_COEFF_FOR*pos_e + I_COEFF_FOR*integral_pos_e + D_COEFF_FOR*vel_e + (0, 0, GRAVITY)
L204 scalar_thrust = max(0., dot(target_thrust, cur_rotation[:,2]))         # column 2 = cur_rotation[..., :, 2]; clamp(min=0)
L205 thrust = (sqrt(scalar_thrust / (4*KF)) - PWM2RPM_CONST) / PWM2RPM_SCALE   # [N]
L206 target_z_ax = target_thrust / norm(target_thrust)
L207 target_x_c = (cos(target_rpy[2]), sin(target_rpy[2]), 0)              # target_rpy[2] = target_yaw
L208 target_y_ax = cross(target_z_ax, target_x_c) / norm(cross(target_z_ax, target_x_c))
L209 target_x_ax = cross(target_y_ax, target_z_ax)
L210 target_rotation = vstack([target_x_ax, target_y_ax, target_z_ax]).transpose()
     # i.e. the three axes are the COLUMNS: torch.stack([target_x_ax, target_y_ax, target_z_ax], dim=-1)
L212 target_euler = scipy_euler_xyz_from_matrix(target_rotation)            # [N,3]
     (L213-214 only print a warning: omit)
# ---- _dslPIDAttitudeControl(thrust, quat, target_euler, target_rpy_rates) ----
L249 cur_rotation = quat_to_matrix(quat)
L250 cur_rpy = bullet_euler_from_quat(quat)
L251 target_quat = scipy_quat_from_euler_xyz(target_euler)
L252 w,x,y,z = target_quat                     # KEEP: w, x, y, z = target_quat.unbind(-1)
L253 target_rotation = Rotation.from_quat([w, x, y, z]).as_matrix()
     # KEEP the order exactly: quat_to_matrix(quat_normalize(torch.stack([w, x, y, z], dim=-1)))
     # (the names are mislabelled in the original; restacking in the same order is a no-op. Do NOT reorder.)
L254 rot_matrix_e = target_rotation^T @ cur_rotation - cur_rotation^T @ target_rotation
L255 rot_e = (rot_matrix_e[2,1], rot_matrix_e[0,2], rot_matrix_e[1,0])       # batched: [..., 2, 1] etc., stack dim=-1
L258 rpy_rates_e = target_rpy_rates - (cur_rpy - pid.last_rpy)/dt          # NOT wrapped to [-pi, pi]: keep as is
L259 last_rpy = cur_rpy
L260 integral_rpy_e = pid.integral_rpy_e - rot_e*dt
L261 integral_rpy_e = clip(integral_rpy_e, -1500., 1500.)
L262 integral_rpy_e[0:2] = clip(integral_rpy_e[0:2], -1., 1.)             # only components 0 and 1 (cat of slices)
L264 target_torques = - P_COEFF_TOR*rot_e + D_COEFF_TOR*rpy_rates_e + I_COEFF_TOR*integral_rpy_e
L267 target_torques = clip(target_torques, -3200, 3200)
L268 pwm = thrust + MIXER_MATRIX @ target_torques                          # thrust[:, None] + (MIX @ tt[...,None])[...,0] → [N,4]
L269 pwm = clip(pwm, MIN_PWM, MAX_PWM)
L270 rpm = PWM2RPM_SCALE * pwm + PWM2RPM_CONST
```
All coefficient names are `C.<NAME>` from `dreamnav.gpusim.constants` (`C.P_COEFF_FOR`, `C.KF`, `C.GRAVITY`,
`C.MIXER_MATRIX` [4,3], `C.MIN_PWM`, …).

**CRITICAL (a previous attempt failed exactly here):** the six coefficient vectors and the mixer are Python
TUPLES. `C.P_COEFF_FOR * pos_e` is a TypeError (tuple repetition). NEVER multiply a `C.*_COEFF_*` name or
`C.MIXER_MATRIX` directly. At the top of `compute_control`, right after `dt = C.CTRL_DT`, write exactly:
```python
    t = lambda v: torch.tensor(v, dtype=pos.dtype, device=pos.device)  # noqa: E731
    P_FOR, I_FOR, D_FOR = t(C.P_COEFF_FOR), t(C.I_COEFF_FOR), t(C.D_COEFF_FOR)
    P_TOR, I_TOR, D_TOR = t(C.P_COEFF_TOR), t(C.I_COEFF_TOR), t(C.D_COEFF_TOR)
    MIX = t(C.MIXER_MATRIX)                                   # [4,3]
```
and use `P_FOR`, `I_FOR`, `D_FOR`, `P_TOR`, `I_TOR`, `D_TOR`, `MIX` in L201, L264, L268. Scalars
(`C.KF`, `C.GRAVITY`, `C.MIN_PWM`, `C.MAX_PWM`, `C.PWM2RPM_SCALE`, `C.PWM2RPM_CONST`, `C.CTRL_DT`) are floats
and may be used directly.
`sqrt` → `torch.sqrt`; `cos/sin` → `torch.cos/torch.sin`; `norm` → `.norm(dim=-1, keepdim=True)`;
`cross` → `torch.cross(a, b, dim=-1)`.

Return `(rpm, PIDState(last_rpy, integral_rpy_e, integral_pos_e))`.

## Acceptance (the reviewer checks; you cannot run it)
- `tests/test_gpusim_pid.py`: 6 passed.
- `pid.py` imports exactly the list above; exactly one file added; nothing else changed.
