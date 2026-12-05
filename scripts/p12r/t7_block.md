# Task: phase 12r T7 — create `dreamnav/gpusim/geometry.py` (batched lidar and cylinder-box clearance)

Create exactly ONE new file: `dreamnav/gpusim/geometry.py`. Do not create, edit or delete any other file.
Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`, `.claude/`, `dreamnav/gpusim/__init__.py`.
Do not run pytest (pybullet is not installed in your sandbox); do not install anything. Use LF line endings.

The red test file is `tests/test_gpusim_geometry.py` (already in the tree; do not edit it). It must pass
(8 tests with the parametrisation); the reviewer runs it.

**HOW TO WORK.** Transcribe the code below exactly, character for character. Do not explore the repo, do not
"improve", rename, reorder or simplify anything, do not add imports. Keep your thinking before the first
write under ~1000 tokens.
1. Your FIRST tool call is the `write` that creates `dreamnav/gpusim/geometry.py` with the code below.
2. Then run `python3 -c "import ast; ast.parse(open('dreamnav/gpusim/geometry.py').read())"`, fix only a
   syntax error if one is reported, and stop.

## Rules the code already follows (do not break them)
- No `import pybullet`, no `gym_pybullet_drones`, no `numpy` in this module: torch, math and the two local
  modules only.
- Every tensor is created with `dtype=pos.dtype, device=pos.device` (or `*_like`). Never call
  `torch.get_default_dtype()`, never use autocast, never touch `allow_tf32`.
- `lidar_ranges` and `contact` read the module globals `INSIDE_ORIGIN`, `CLEARANCE_ITERS` and `DELTA` at call
  time (the tests monkeypatch `INSIDE_ORIGIN`). Do not turn them into default arguments.
- Divisions by direction components are plain IEEE divisions (a zero component gives ±inf); no epsilon.
- No Python loops over N (rows), rays or boxes. The only Python loops are the fixed `CLEARANCE_ITERS` loop.

## Code (exactly this, the whole file)
```python
"""Batched lidar and cylinder-box clearance for the gpusim CF2X replica (phase 12r T7).

Boxes are axis-aligned (centre, half extents). The ground is plane.urdf's collision box: centre
(0, 0, -5), half extents (100, 100, 5), i.e. top face at z = 0.
"""

from __future__ import annotations

import math

import torch

from . import constants as C
from .rotations import quat_to_matrix

# How a ray treats a box that contains its origin (slab t_enter < 0 <= t_exit):
# "ignore" (no hit from that box), "exit_hit" (hit at t_exit), "zero" (range = LIDAR_START). T8 decides.
INSIDE_ORIGIN: str = "ignore"
CLEARANCE_ITERS: int = 64
DELTA: float = 0.002
PLANE_CENTER = (0.0, 0.0, -5.0)
PLANE_HALF = (100.0, 100.0, 5.0)

# dreamnav.env.lidar_directions(), pasted at full precision (body frame, 32 x 3)
LIDAR_DIRECTIONS = (
    (0.7071067811865476, 0.0, -0.7071067811865475),
    (0.5000000000000001, 0.5, -0.7071067811865475),
    (4.329780281177467e-17, 0.7071067811865476, -0.7071067811865475),
    (-0.5, 0.5000000000000001, -0.7071067811865475),
    (-0.7071067811865476, 8.659560562354934e-17, -0.7071067811865475),
    (-0.5000000000000001, -0.5, -0.7071067811865475),
    (-1.29893408435324e-16, -0.7071067811865476, -0.7071067811865475),
    (0.4999999999999999, -0.5000000000000001, -0.7071067811865475),
    (0.9659258262890683, 0.0, -0.25881904510252074),
    (0.6830127018922194, 0.6830127018922193, -0.25881904510252074),
    (5.914589856893349e-17, 0.9659258262890683, -0.25881904510252074),
    (-0.6830127018922193, 0.6830127018922194, -0.25881904510252074),
    (-0.9659258262890683, 1.1829179713786698e-16, -0.25881904510252074),
    (-0.6830127018922195, -0.6830127018922193, -0.25881904510252074),
    (-1.7743769570680046e-16, -0.9659258262890683, -0.25881904510252074),
    (0.6830127018922192, -0.6830127018922195, -0.25881904510252074),
    (0.9659258262890683, 0.0, 0.25881904510252074),
    (0.6830127018922194, 0.6830127018922193, 0.25881904510252074),
    (5.914589856893349e-17, 0.9659258262890683, 0.25881904510252074),
    (-0.6830127018922193, 0.6830127018922194, 0.25881904510252074),
    (-0.9659258262890683, 1.1829179713786698e-16, 0.25881904510252074),
    (-0.6830127018922195, -0.6830127018922193, 0.25881904510252074),
    (-1.7743769570680046e-16, -0.9659258262890683, 0.25881904510252074),
    (0.6830127018922192, -0.6830127018922195, 0.25881904510252074),
    (0.7071067811865476, 0.0, 0.7071067811865475),
    (0.5000000000000001, 0.5, 0.7071067811865475),
    (4.329780281177467e-17, 0.7071067811865476, 0.7071067811865475),
    (-0.5, 0.5000000000000001, 0.7071067811865475),
    (-0.7071067811865476, 8.659560562354934e-17, 0.7071067811865475),
    (-0.5000000000000001, -0.5, 0.7071067811865475),
    (-1.29893408435324e-16, -0.7071067811865476, 0.7071067811865475),
    (0.4999999999999999, -0.5000000000000001, 0.7071067811865475),
)


def room_boxes(W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The 5 room boxes plus the floor box of DreamNavEnv.reset, in that order: [N,6,3] centres, half extents."""
    z = torch.zeros_like(W)
    o = torch.ones_like(W)

    def v(a, b, c):
        return torch.stack([a, b, c], dim=-1)

    center = torch.stack([v(z, -W, 1.5 * o), v(z, W, 1.5 * o), v(-4.0 * o, z, 1.5 * o),
                          v(4.0 * o, z, 1.5 * o), v(z, z, 3.0 * o), v(z, z, -0.035 * o)], dim=1)
    half = torch.stack([v(4.0 * o, 0.06 * o, 1.5 * o), v(4.0 * o, 0.06 * o, 1.5 * o), v(0.06 * o, W, 1.5 * o),
                        v(0.06 * o, W, 1.5 * o), v(4.0 * o, W, 0.06 * o), v(4.0 * o, W, 0.03 * o)], dim=1)
    return center, half


def _with_plane(box_c, box_h, box_mask):
    n = box_c.shape[0]
    kw = {"dtype": box_c.dtype, "device": box_c.device}
    pc = torch.tensor(PLANE_CENTER, **kw).expand(n, 1, 3)
    ph = torch.tensor(PLANE_HALF, **kw).expand(n, 1, 3)
    pm = torch.ones(n, 1, dtype=torch.bool, device=box_c.device)
    return torch.cat([box_c, pc], dim=1), torch.cat([box_h, ph], dim=1), torch.cat([box_mask, pm], dim=1)


def lidar_ranges(pos, quat, box_c, box_h, box_mask):
    """pos[N,3], quat[N,4] xyzw, box_c/box_h[N,B,3], box_mask[N,B] -> ranges[N,32] in pos.dtype."""
    R = quat_to_matrix(quat)  # [N,3,3], world = R @ body
    dirs = torch.tensor(LIDAR_DIRECTIONS, dtype=pos.dtype, device=pos.device)  # [32,3]
    d = torch.einsum("nij,kj->nki", R, dirs)  # [N,32,3]
    o = pos[:, None, :] + d * C.LIDAR_START  # [N,32,3]
    c, h, m = _with_plane(box_c, box_h, box_mask)  # [N,B+1,3], [N,B+1,3], [N,B+1]
    oo = o[:, :, None, :]  # [N,32,1,3]
    dd = d[:, :, None, :]
    cc = c[:, None, :, :]  # [N,1,B+1,3]
    hh = h[:, None, :, :]
    t1 = (cc - hh - oo) / dd
    t2 = (cc + hh - oo) / dd
    t_enter = torch.minimum(t1, t2).amax(dim=-1)  # [N,32,B+1]
    t_exit = torch.maximum(t1, t2).amin(dim=-1)
    seg = C.LIDAR_RANGE - C.LIDAR_START
    valid = m[:, None, :] & (t_enter <= t_exit) & (t_exit >= 0)
    inside = t_enter < 0
    if INSIDE_ORIGIN == "ignore":
        t = t_enter
        valid = valid & ~inside
    elif INSIDE_ORIGIN == "exit_hit":
        t = torch.where(inside, t_exit, t_enter)
    elif INSIDE_ORIGIN == "zero":
        t = torch.where(inside, torch.zeros_like(t_enter), t_enter)
    else:
        raise ValueError(f"unknown INSIDE_ORIGIN {INSIDE_ORIGIN!r}")
    valid = valid & (t <= seg)
    t = torch.where(valid, t, torch.full_like(t, math.inf))
    tmin = t.amin(dim=-1)  # [N,32]
    return torch.where(torch.isfinite(tmin), C.LIDAR_START + tmin, torch.full_like(tmin, C.LIDAR_RANGE))


def _proj_cylinder(y, p, a):
    """Project points y[N,B,3] onto the solid cylinder (centre p[N,1,3], unit axis a[N,1,3])."""
    dv = y - p
    s = (dv * a).sum(dim=-1, keepdim=True)
    w = dv - s * a
    rho = torch.linalg.vector_norm(w, dim=-1, keepdim=True)
    scale = torch.clamp(C.CYL_RADIUS / torch.clamp(rho, min=1e-30), max=1.0)
    return p + torch.clamp(s, -C.CYL_HALF_LEN, C.CYL_HALF_LEN) * a + w * scale


def _cylinder_points(pos, R):
    """The 2 cap centres and 16 equally spaced points on each rim circle: [N,34,3]."""
    a = R[:, :, 2]
    e1 = R[:, :, 0]
    e2 = R[:, :, 1]
    ang = torch.arange(16, dtype=pos.dtype, device=pos.device) * (2.0 * math.pi / 16.0)
    ring = C.CYL_RADIUS * (torch.cos(ang)[None, :, None] * e1[:, None, :]
                           + torch.sin(ang)[None, :, None] * e2[:, None, :])  # [N,16,3]
    top = pos + C.CYL_HALF_LEN * a
    bot = pos - C.CYL_HALF_LEN * a
    return torch.cat([top[:, None, :], bot[:, None, :], top[:, None, :] + ring, bot[:, None, :] + ring], dim=1)


def clearance(pos, quat, box_c, box_h, box_mask):
    """Signed distance between the drone's collision cylinder and the nearest masked box or the plane z = 0."""
    R = quat_to_matrix(quat)
    a = R[:, :, 2]  # body z axis, [N,3]
    az = a[:, 2]
    plane = pos[:, 2] - (C.CYL_HALF_LEN * az.abs()
                         + C.CYL_RADIUS * torch.sqrt(torch.clamp(1.0 - az * az, min=0.0)))
    lo = box_c - box_h  # [N,B,3]
    hi = box_c + box_h
    p = pos[:, None, :]
    aa = a[:, None, :]
    y = torch.minimum(torch.maximum(p.expand_as(box_c), lo), hi)
    x = y
    for _ in range(CLEARANCE_ITERS):
        x = _proj_cylinder(y, p, aa)
        y = torch.minimum(torch.maximum(x, lo), hi)
    dist = torch.linalg.vector_norm(x - y, dim=-1)  # [N,B]
    q = _cylinder_points(pos, R)  # [N,34,3]
    inner = (box_h[:, None, :, :] - (q[:, :, None, :] - box_c[:, None, :, :]).abs()).amin(dim=-1)  # [N,34,B]
    depth = torch.clamp(inner, min=0.0).amax(dim=1)  # [N,B]
    per_box = torch.where(dist <= 1e-9, -depth, dist)
    per_box = torch.where(box_mask, per_box, torch.full_like(per_box, math.inf))
    return torch.minimum(per_box.amin(dim=-1), plane)


def contact(pos, quat, box_c, box_h, box_mask, delta: float | None = None):
    """clearance < delta (module DELTA when delta is None). T8 calibrates DELTA."""
    return clearance(pos, quat, box_c, box_h, box_mask) < (DELTA if delta is None else delta)
```
