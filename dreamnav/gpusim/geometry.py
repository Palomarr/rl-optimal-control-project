"""Batched lidar and cylinder-box clearance for the gpusim CF2X replica (phase 12r T7).

Boxes are axis-aligned (centre, half extents). The ground is plane.urdf's collision box: centre
(0, 0, -5), half extents (100, 100, 5), i.e. top face at z = 0.
"""

from __future__ import annotations

import math
import os

import torch

from . import constants as C
from .rotations import quat_to_matrix

# How a ray treats a box that contains its origin (slab t_enter < 0 <= t_exit):
# "ignore" (no hit from that box), "exit_hit" (hit at t_exit), "zero" (range = LIDAR_START). T8 decides.
INSIDE_ORIGIN: str = "ignore"
# Alternating projections converge linearly and slowly on near-tangent edge/rim poses (T7 measurement:
# 64 iterations leave up to 0.26 mm, 1024 converge every test pose to 4e-13). The loop stops early once
# no box point moves more than 16 eps over an iteration, checked every CLEARANCE_CHECK iterations.
CLEARANCE_ITERS: int = 1024
CLEARANCE_CHECK: int = 32
# A13 (2026-12-05): a box is skipped when a lower bound on its gap (centre-to-box distance minus the cylinder's
# bounding radius) exceeds an upper bound on the result (min centre-to-box distance, plane term) by CULL_MARGIN.
# Recomputed at every call from the pose being judged; a skipped box reports its lower bound, so it can never be
# the minimum. CULL_MARGIN = inf disables skipping. Pairs also stop iterating individually once converged.
CULL_MARGIN: float = 0.05
CULL_RADIUS: float = math.hypot(C.CYL_RADIUS, C.CYL_HALF_LEN)
# A14: fuse each CLEARANCE_CHECK window with torch.compile on CUDA (eager elsewhere and when False).
COMPILE_WINDOW: bool = True
# T8 (2026-12-04, scripts/p12r/delta_cal.py): Bullet rounds box edges and corners by its collision margin, so its
# distance is ~0.94 mm short of the true gap on faces, ~0.44 mm on edges and ~0.1 mm on corners. Contact is therefore
# judged on the clearance to boxes shrunk by CONTACT_SHRINK (plane lowered by it) against one DELTA: 99.50-99.58 %
# agreement with BulletOracle.contact on 23k face/edge/corner poses, every disagreement within 0.35 mm of DELTA.
CONTACT_SHRINK: float = 0.0012
DELTA: float = 0.0039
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


def _window(y, p, a, lo, hi):
    """CLEARANCE_CHECK alternating-projection iterations on compacted pairs y,p,a,lo,hi [K,3]: (x, y) after them."""
    x = y
    for _ in range(CLEARANCE_CHECK):
        x = _proj_cylinder(y, p, a)
        y = torch.minimum(torch.maximum(x, lo), hi)
    return x, y


_WINDOW_COMPILED = None


def _window_compiled():
    global _WINDOW_COMPILED
    if _WINDOW_COMPILED is None:
        # Pin Triton's FP fusion (FMA) to the setting the A14 golden checks ran with; Triton 3.10 flips the default.
        os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
        _WINDOW_COMPILED = torch.compile(_window, dynamic=True)
    return _WINDOW_COMPILED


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


def clearance(pos, quat, box_c, box_h, box_mask, shrink: float = 0.0):
    """Signed distance between the drone's collision cylinder and the nearest masked box or the plane z = 0.

    shrink > 0 measures against every box shrunk by `shrink` per side and the plane lowered by `shrink`
    (used by contact(): Bullet rounds box edges and corners by its collision margin, see CONTACT_SHRINK).
    """
    box_h = box_h - shrink
    R = quat_to_matrix(quat)
    a = R[:, :, 2]  # body z axis, [N,3]
    az = a[:, 2]
    plane = pos[:, 2] - (C.CYL_HALF_LEN * az.abs()
                         + C.CYL_RADIUS * torch.sqrt(torch.clamp(1.0 - az * az, min=0.0)))
    lo = box_c - box_h  # [N,B,3]
    hi = box_c + box_h
    p = pos[:, None, :]
    y0 = torch.minimum(torch.maximum(p.expand_as(box_c), lo), hi)
    ub = torch.linalg.vector_norm(p - y0, dim=-1)  # [N,B] centre-to-box distance >= this pair's value
    U = torch.minimum(torch.where(box_mask, ub, torch.full_like(ub, math.inf)).amin(dim=-1), plane + shrink)
    lb = ub - CULL_RADIUS  # <= this pair's value (triangle inequality)
    keep = box_mask & ~(lb > U[:, None] + CULL_MARGIN)
    x = y0.clone()
    y = y0.clone()
    ni, bi = keep.nonzero(as_tuple=True)
    if ni.numel() > 0:
        pk, ak = pos[ni], R[ni, :, 2]
        lok, hik = lo[ni, bi], hi[ni, bi]
        yk = y0[ni, bi]
        # A pair stops at a check once its box point moved <= tol over the whole CLEARANCE_CHECK window (A14: point
        # rule only; a distance-plateau rule stopped slow pairs early, up to 4.2e-5 off in fp32). The window itself
        # runs fused (torch.compile on CUDA): the cost was one kernel launch per iteration, not arithmetic.
        tol = 16.0 * torch.finfo(pos.dtype).eps
        act = torch.arange(ni.numel(), device=pos.device)
        win = _window_compiled() if pos.is_cuda and COMPILE_WINDOW else _window
        for _ in range(CLEARANCE_ITERS // CLEARANCE_CHECK):
            xn, yn = win(yk, pk, ak, lok, hik)
            moving = ((yn - yk).abs() > tol).any(dim=-1)
            x[ni[act], bi[act]] = xn
            y[ni[act], bi[act]] = yn
            if not bool(moving.any()):
                break
            act, pk, ak, lok, hik, yk = act[moving], pk[moving], ak[moving], lok[moving], hik[moving], yn[moving]
    dist = torch.linalg.vector_norm(x - y, dim=-1)  # [N,B]
    q = _cylinder_points(pos, R)  # [N,34,3]
    inner = (box_h[:, None, :, :] - (q[:, :, None, :] - box_c[:, None, :, :]).abs()).amin(dim=-1)  # [N,34,B]
    depth = torch.clamp(inner, min=0.0).amax(dim=1)  # [N,B]
    # A14: a sample point strictly inside the box proves penetration. fp32 projections of a penetrating pair end a
    # few 1e-7 apart, so `dist <= 1e-9` alone reported ~0 instead of -depth (up to 4 cm off fp64).
    per_box = torch.where((dist <= 1e-9) | (depth > 0), -depth, dist)
    per_box = torch.where(keep, per_box, lb)
    per_box = torch.where(box_mask, per_box, torch.full_like(per_box, math.inf))
    return torch.minimum(per_box.amin(dim=-1), plane + shrink)


def contact(pos, quat, box_c, box_h, box_mask, delta: float | None = None):
    """clearance(shrink=CONTACT_SHRINK) < delta (module DELTA when delta is None); calibrated in T8."""
    return clearance(pos, quat, box_c, box_h, box_mask, shrink=CONTACT_SHRINK) < (DELTA if delta is None else delta)


def _safe_norm(v):
    """Euclidean norm over the last axis whose gradient is 0 (not NaN) where the vector is exactly 0."""
    n2 = (v * v).sum(dim=-1)
    ok = n2 > 0
    return torch.where(ok, torch.sqrt(torch.where(ok, n2, torch.ones_like(n2))), torch.zeros_like(n2))


def _closest_pairs(pos, R, lo, hi, y0, keep):
    """clearance()'s alternating-projection search for the kept pairs: (x on the cylinder, y on the box), [N,B,3]."""
    x = y0.clone()
    y = y0.clone()
    ni, bi = keep.nonzero(as_tuple=True)
    if ni.numel() > 0:
        pk, ak = pos[ni], R[ni, :, 2]
        lok, hik = lo[ni, bi], hi[ni, bi]
        yk = y0[ni, bi]
        tol = 16.0 * torch.finfo(pos.dtype).eps
        act = torch.arange(ni.numel(), device=pos.device)
        win = _window_compiled() if pos.is_cuda and COMPILE_WINDOW else _window
        for _ in range(CLEARANCE_ITERS // CLEARANCE_CHECK):
            xn, yn = win(yk, pk, ak, lok, hik)
            moving = ((yn - yk).abs() > tol).any(dim=-1)
            x[ni[act], bi[act]] = xn
            y[ni[act], bi[act]] = yn
            if not bool(moving.any()):
                break
            act, pk, ak, lok, hik, yk = act[moving], pk[moving], ak[moving], lok[moving], hik[moving], yn[moving]
    return x, y


def soft_clearance(pos, quat, box_c, box_h, box_mask, shrink: float = 0.0):
    """clearance() with a usable gradient in pos and quat (phase 12r Part 2 T6): same value, envelope gradient.

    The closest-point search runs without gradient. For each box the converged pair is then held fixed (the
    cylinder point in the body frame, the box point in the world) and their distance is recomputed from pos and
    quat, so d/d(pos) is the unit vector from the box point to the cylinder point. Penetrating pairs use the
    sample-point depth of clearance(), which autograd handles as it is. Skipped boxes carry no gradient: they are
    never the minimum. The plane term takes its value from clearance()'s formula and its gradient from
    |(a_x, a_y)|: in float32 1 - a_z^2 rounds to 0 within about 3e-4 rad of level and the gradient of
    sqrt(1 - a_z^2) then loses the radius term, while |(a_x, a_y)| keeps it.
    """
    box_h = box_h - shrink
    R = quat_to_matrix(quat)
    a = R[:, :, 2]
    az = a[:, 2]
    plane_ref = pos[:, 2] - (C.CYL_HALF_LEN * az.abs()
                             + C.CYL_RADIUS * torch.sqrt(torch.clamp(1.0 - az * az, min=0.0)))
    plane_soft = pos[:, 2] - (C.CYL_HALF_LEN * az.abs() + C.CYL_RADIUS * _safe_norm(a[:, 0:2]))
    plane = plane_ref.detach() + (plane_soft - plane_soft.detach())
    lo = box_c - box_h
    hi = box_c + box_h
    p = pos[:, None, :]
    with torch.no_grad():
        y0 = torch.minimum(torch.maximum(p.expand_as(box_c), lo), hi)
        ub = torch.linalg.vector_norm(p - y0, dim=-1)
        U = torch.minimum(torch.where(box_mask, ub, torch.full_like(ub, math.inf)).amin(dim=-1), plane + shrink)
        lb = ub - CULL_RADIUS
        keep = box_mask & ~(lb > U[:, None] + CULL_MARGIN)
        x, y = _closest_pairs(pos, R, lo, hi, y0, keep)
        dist0 = torch.linalg.vector_norm(x - y, dim=-1)
        body = torch.einsum("nji,nbj->nbi", R, x - p)  # the cylinder point in the body frame
    p_cyl = p + torch.einsum("nij,nbj->nbi", R, body)
    dist = dist0 + (_safe_norm(p_cyl - y) - _safe_norm(p_cyl - y).detach())
    q = _cylinder_points(pos, R)
    inner = (box_h[:, None, :, :] - (q[:, :, None, :] - box_c[:, None, :, :]).abs()).amin(dim=-1)
    depth = torch.clamp(inner, min=0.0).amax(dim=1)
    per_box = torch.where((dist0 <= 1e-9) | (depth > 0), -depth, dist)
    per_box = torch.where(keep, per_box, lb)
    per_box = torch.where(box_mask, per_box, torch.full_like(per_box, math.inf))
    return torch.minimum(per_box.amin(dim=-1), plane + shrink)


def lidar_ranges_grad(pos, quat, box_c, box_h, box_mask):
    """lidar_ranges() with a finite gradient in pos and quat at every attitude (phase 12r Part 2 T6): same values.

    lidar_ranges divides by the ray direction components. At the level attitude some of them are exactly 0, the
    quotient is +-inf, and autograd returns NaN for it. Here the divisor is replaced by 1 where it is 0 and the
    quotient by the +-inf constant the slab test needs (-inf / +inf when the origin is between the two faces on
    that axis, otherwise the same sign for both), so those entries carry no gradient.
    """
    R = quat_to_matrix(quat)  # [N,3,3], world = R @ body
    dirs = torch.tensor(LIDAR_DIRECTIONS, dtype=pos.dtype, device=pos.device)  # [32,3]
    d = torch.einsum("nij,kj->nki", R, dirs)  # [N,32,3]
    o = pos[:, None, :] + d * C.LIDAR_START  # [N,32,3]
    c, h, m = _with_plane(box_c, box_h, box_mask)  # [N,B+1,3], [N,B+1,3], [N,B+1]
    oo = o[:, :, None, :]  # [N,32,1,3]
    dd = d[:, :, None, :]
    cc = c[:, None, :, :]  # [N,1,B+1,3]
    hh = h[:, None, :, :]
    n1 = cc - hh - oo
    n2 = cc + hh - oo
    zero = dd == 0
    safe = torch.where(zero, torch.ones_like(dd), dd)
    inf = torch.full_like(n1, math.inf)
    t1 = torch.where(zero, torch.where(n1 > 0, inf, -inf), n1 / safe)
    t2 = torch.where(zero, torch.where(n2 < 0, -inf, inf), n2 / safe)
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
