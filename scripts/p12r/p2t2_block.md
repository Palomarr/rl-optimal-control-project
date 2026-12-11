# Task: phase 12r Part 2 T2 — create `dreamnav/supermimic/rep.py` (representation and one-step integrator)

Create exactly ONE new file: `dreamnav/supermimic/rep.py`.
Do not create, edit or delete any other file. Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`,
`.claude/`, or any existing file under `dreamnav/`. Do not run pytest; do not install anything. Use LF line endings.

The red test file is `tests/test_sm_rep.py` (already in the tree, with `tests/sm_fixtures.py`; do not edit
either). It must pass (14 tests); the reviewer runs it.

**HOW TO WORK.** Transcribe the code below exactly, character for character. Do not explore the repo, do not
"improve", rename, reorder or simplify anything, do not add imports. Keep your thinking before the first
write under ~1000 tokens.
1. Your FIRST tool call is the `write` that creates `dreamnav/supermimic/rep.py` with the code below.
2. Then run `python3 -c "import ast; ast.parse(open('dreamnav/supermimic/rep.py').read())"`, fix only a
   syntax error if one is reported, and stop.

## Rules the code already follows (do not break them)
- Quaternions are xyzw. `Rm = quat_to_matrix(q)` maps body to world: world = `Rm @ v`, body = `Rm^T @ v`.
- `represent`: `v_b`, `w_b`, `g_b` use `Rm^T`. `yaw_err` is wrapped; `drpy = e - last_rpy` is NOT wrapped.
- `quat_integrate`: world-frame rate, LEFT multiply: `quat_mul(dq, q)`, never `quat_mul(q, dq)`.
- `apply_prediction`: the velocities get the FULL delta (`v_b + dv_b`); only the pose update uses
  `C_SUB` (`v_b + C_SUB * dv_b`, `w_b + C_SUB * dw_b`). The yaw target is stepped exactly 6 times. The next
  body velocities use the NEW attitude `Rn`. `int_yaw` and `drpy` get their deltas added without `C_SUB`.
  It returns `(next_aux, next_rep)` in that order.
- `loss_blocks`: `root_ori` is the flattened rotation matrix times `sqrt(0.5)`.
- `full_from_sim`: column order pos, quat, vel, ang_vel, last_rpy, integral_rpy_e, yaw_target; float32, detached.

## File: `dreamnav/supermimic/rep.py` (exactly this, the whole file)
```python
"""State representation and one-step integrator for the SuperMimic reproduction (phase 12r Part 2 T2)."""

import math

import torch

from dreamnav.gpusim.rotations import bullet_euler_from_quat, quat_mul, quat_normalize, quat_to_matrix

FULL, AUX, REP, PRED = 20, 8, 15, 10
DT_NAV, C_SUB, YAW_STEP = 0.1, 25 / 48, 0.6 / 60
LOSS_GROUPS = (("root_pos", 3, 0.01), ("root_ori", 9, 0.02), ("int_yaw", 1, 1.0), ("drpy", 3, 0.01))


def wrap(x):
    return torch.remainder(x + math.pi, 2 * math.pi) - math.pi


def _to_body(Rm, v):
    return (Rm.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)


def _to_world(Rm, v):
    return (Rm @ v.unsqueeze(-1)).squeeze(-1)


def _gravity_body(Rm):
    return -Rm[..., 2, :]


def full_from_sim(sim):
    """[n, 20] float32, detached: pos, quat (xyzw), vel, ang_vel (world), last_rpy, integral_rpy_e, yaw_target."""
    parts = [sim.rigid.pos, sim.rigid.quat, sim.rigid.vel, sim.rigid.ang_vel, sim.pid.last_rpy,
             sim.pid.integral_rpy_e, sim.yaw_target.unsqueeze(-1)]
    return torch.cat([p.detach().to(torch.float32) for p in parts], dim=-1)


def represent(full):
    """[..., 20] -> [..., 15]: z, g_b, v_b, w_b, yaw_err, int_yaw, drpy."""
    q = full[..., 3:7]
    Rm = quat_to_matrix(q)
    e = bullet_euler_from_quat(q)
    return torch.cat([
        full[..., 2:3],
        _gravity_body(Rm),
        _to_body(Rm, full[..., 7:10]),
        _to_body(Rm, full[..., 10:13]),
        wrap(full[..., 19:20] - e[..., 2:3]),
        full[..., 18:19],
        e - full[..., 13:16],
    ], dim=-1)


def extract_aux(full):
    """[..., 20] -> [..., 8]: pos, quat, yaw_target."""
    return torch.cat([full[..., 0:7], full[..., 19:20]], dim=-1)


def quat_integrate(q, w_world, dt):
    om = w_world * dt
    n = torch.sqrt((om ** 2).sum(-1, keepdim=True) + 1e-8)
    dq = torch.cat([torch.sin(n / 2) * om / n, torch.cos(n / 2)], dim=-1)
    return quat_normalize(quat_mul(dq, q))


def apply_prediction(aux, rep, pred, clipped_a3):
    """aux [..., 8], rep [..., 15], pred [..., 10], clipped_a3 [...] -> (next_aux, next_rep)."""
    pos, q, yt = aux[..., 0:3], aux[..., 3:7], aux[..., 7]
    v_b, w_b = rep[..., 4:7], rep[..., 7:10]
    dv_b, dw_b = pred[..., 0:3], pred[..., 3:6]
    Rm = quat_to_matrix(q)
    v_w = _to_world(Rm, v_b + dv_b)
    w_w = _to_world(Rm, w_b + dw_b)
    pos_n = pos + _to_world(Rm, v_b + C_SUB * dv_b) * DT_NAV
    q_n = quat_integrate(q, _to_world(Rm, w_b + C_SUB * dw_b), DT_NAV)
    for _ in range(6):
        yt = wrap(yt + clipped_a3 * YAW_STEP)
    Rn = quat_to_matrix(q_n)
    yaw_n = bullet_euler_from_quat(q_n)[..., 2]
    next_aux = torch.cat([pos_n, q_n, yt.unsqueeze(-1)], dim=-1)
    next_rep = torch.cat([
        pos_n[..., 2:3],
        _gravity_body(Rn),
        _to_body(Rn, v_w),
        _to_body(Rn, w_w),
        wrap(yt - yaw_n).unsqueeze(-1),
        rep[..., 11:12] + pred[..., 6:7],
        rep[..., 12:15] + pred[..., 7:10],
    ], dim=-1)
    return next_aux, next_rep


def loss_blocks(rep, aux):
    return {
        "root_pos": aux[..., 0:3],
        "root_ori": quat_to_matrix(aux[..., 3:7]).flatten(-2) * math.sqrt(0.5),
        "int_yaw": rep[..., 11:12],
        "drpy": rep[..., 12:15],
    }


def world_velocities(aux, rep):
    Rm = quat_to_matrix(aux[..., 3:7])
    return _to_world(Rm, rep[..., 4:7]), _to_world(Rm, rep[..., 7:10])
```
