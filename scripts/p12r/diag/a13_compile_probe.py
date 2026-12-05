"""A13 probe: does fusing a 32-iteration projection window (torch.compile) remove the launch cost? Old stop rule."""
import sys
import time

import torch

from dreamnav.gpusim import geometry
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.sim import GpuSim

dt = getattr(torch, sys.argv[1]) if len(sys.argv) > 1 else torch.float32
dev = "cuda"
calls = []
_clear = geometry.clearance
pool = build_pool(range(600000, 600256))
sim = GpuSim(pool, n_envs=4096, device=dev, dtype=dt, seed=0)
sim.reset()
gen = torch.Generator(dev).manual_seed(0)
acts = torch.rand((8, 4096, 4), generator=gen, device=dev) * 2 - 1
for i in range(5):
    sim.step(acts[i])
geometry.clearance = lambda *a, **k: (calls.append((a, k)), _clear(*a, **k))[1]
sim.step(acts[5])
geometry.clearance = _clear


def window(y, p, a, lo, hi):
    for _ in range(32):
        x = geometry._proj_cylinder(y, p, a)
        y = torch.minimum(torch.maximum(x, lo), hi)
    return x, y


cwin = torch.compile(window, dynamic=True)


def solve(win, args):
    (pos, quat, bc, bh, bm), kw = args
    bh = bh - kw["shrink"]
    R = geometry.quat_to_matrix(quat)
    a = R[:, :, 2]
    lo, hi = bc - bh, bc + bh
    p = pos[:, None, :]
    y0 = torch.minimum(torch.maximum(p.expand_as(bc), lo), hi)
    ni, bi = bm.nonzero(as_tuple=True)  # no culling: old algorithm, old global stop rule
    y, pk, ak, lok, hik = y0[ni, bi], pos[ni], a[ni], lo[ni, bi], hi[ni, bi]
    tol = 16 * torch.finfo(dt).eps
    for w in range(geometry.CLEARANCE_ITERS // 32):
        x, y_new = win(y, pk, ak, lok, hik)
        # old rule compares the last single iteration; approximate with one extra step for the probe
        x2 = geometry._proj_cylinder(y_new, pk, ak)
        y2 = torch.minimum(torch.maximum(x2, lok), hik)
        conv = bool(((y2 - y_new).abs() <= tol).all())
        y = y_new
        if conv:
            break
    return torch.linalg.vector_norm(x - y, dim=-1), w + 1


for name, win in (("eager", window), ("compiled", cwin)):
    for _ in range(2):
        solve(win, calls[0])
    torch.cuda.synchronize()
    t = time.perf_counter()
    for c in calls:
        d, nw = solve(win, c)
    torch.cuda.synchronize()
    print(f"{name:9s} {dt}: {1000 * (time.perf_counter() - t) / len(calls):.1f} ms/call, windows {nw}")
    if name == "eager":
        d_e = d
    else:
        print(f"  compiled vs eager pair-distance max |diff| {(d - d_e).abs().max():.3e}")


def solve2(win, args):
    """Culling + per-pair window point rule (no distance rule), windows fused by `win`."""
    (pos, quat, bc, bh, bm), kw = args
    bh = bh - kw["shrink"]
    R = geometry.quat_to_matrix(quat)
    a = R[:, :, 2]
    lo, hi = bc - bh, bc + bh
    p = pos[:, None, :]
    y0 = torch.minimum(torch.maximum(p.expand_as(bc), lo), hi)
    ub = torch.linalg.vector_norm(p - y0, dim=-1)
    az = a[:, 2]
    plane = pos[:, 2] - (0.0125 * az.abs() + 0.06 * torch.sqrt(torch.clamp(1 - az * az, min=0)))
    U = torch.minimum(torch.where(bm, ub, torch.full_like(ub, float("inf"))).amin(-1), plane + kw["shrink"])
    keep = bm & ~((ub - geometry.CULL_RADIUS) > U[:, None] + geometry.CULL_MARGIN)
    ni, bi = keep.nonzero(as_tuple=True)
    y, pk, ak, lok, hik = y0[ni, bi], pos[ni], a[ni], lo[ni, bi], hi[ni, bi]
    D = torch.zeros(ni.numel(), dtype=dt, device=dev)
    act = torch.arange(ni.numel(), device=dev)
    tol = 16 * torch.finfo(dt).eps
    for w in range(geometry.CLEARANCE_ITERS // 32):
        x, yn = win(y, pk, ak, lok, hik)
        mv = ((yn - y).abs() > tol).any(-1)
        D[act] = torch.linalg.vector_norm(x - yn, dim=-1)
        act, y, pk, ak, lok, hik = act[mv], yn[mv], pk[mv], ak[mv], lok[mv], hik[mv]
        if act.numel() == 0:
            break
    return D, w + 1


cwin2 = torch.compile(window, dynamic=True)
for name, win in (("eager+cull", window), ("compiled+cull", cwin2)):
    for _ in range(3):
        for c in calls:
            solve2(win, c)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for c in calls:
        d, nw = solve2(win, c)
    torch.cuda.synchronize()
    print(f"{name:14s} {dt}: {1000 * (time.perf_counter() - t) / len(calls):.1f} ms/call, windows {nw}")
