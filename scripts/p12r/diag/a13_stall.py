"""A13 diagnosis: which kept pairs are still iterating at the cap (fp32, 4096 envs, steps 5-7)."""
import math

import torch

from dreamnav.gpusim import geometry
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.sim import GpuSim

dev, dt = "cuda", torch.float32
calls = []
_clear = geometry.clearance


def grab(*a, **k):
    calls.append((a, k))
    return _clear(*a, **k)


pool = build_pool(range(600000, 600256))
sim = GpuSim(pool, n_envs=4096, device=dev, dtype=dt, seed=0)
sim.reset()
gen = torch.Generator(dev).manual_seed(0)
acts = torch.rand((8, 4096, 4), generator=gen, device=dev) * 2 - 1
for i in range(5):
    sim.step(acts[i])
geometry.clearance = grab
sim.step(acts[5])
geometry.clearance = _clear
(pos, quat, bc, bh, bm), kw = calls[0]
bh = bh - kw["shrink"]
R = geometry.quat_to_matrix(quat)
a = R[:, :, 2]
lo, hi = bc - bh, bc + bh
p = pos[:, None, :]
y0 = torch.minimum(torch.maximum(p.expand_as(bc), lo), hi)
ub = torch.linalg.vector_norm(p - y0, dim=-1)
az = a[:, 2]
plane = pos[:, 2] - (0.0125 * az.abs() + 0.06 * torch.sqrt(torch.clamp(1 - az * az, min=0)))
U = torch.minimum(torch.where(bm, ub, torch.full_like(ub, math.inf)).amin(-1), plane + kw["shrink"])
keep = bm & ~((ub - geometry.CULL_RADIUS) > U[:, None] + geometry.CULL_MARGIN)
ni, bi = keep.nonzero(as_tuple=True)
yk, pk, ak = y0[ni, bi], pos[ni], a[ni]
lok, hik = lo[ni, bi], hi[ni, bi]
tol = 16 * torch.finfo(dt).eps
ref = yk
moved_last = None
dhist = []
for k in range(1024):
    xk = geometry._proj_cylinder(yk, pk, ak)
    yk = torch.minimum(torch.maximum(xk, lok), hik)
    if (k + 1) % 32 == 0:
        moved_last = (yk - ref).abs().amax(-1)
        ref = yk
        dhist.append(torch.linalg.vector_norm(xk - yk, dim=-1))
stall = moved_last > tol
d = torch.linalg.vector_norm(xk - yk, dim=-1)
print(f"pairs masked {int(bm.sum())} kept {int(keep.sum())} still moving at cap {int(stall.sum())}")
s = stall.nonzero()[:, 0]
print("dist of stalled pairs:", [f"{v:.2e}" for v in d[s][:15].tolist()])
print("window move of stalled:", [f"{v:.1e}" for v in moved_last[s][:15].tolist()])
print("ub of stalled:", [f"{v:.3f}" for v in ub[ni[s], bi[s]][:15].tolist()])
print("collided envs among stalled:", int(sim.rigid.pos.new_zeros(1).numel()), "env ids", ni[s][:15].tolist())
pen = d < 1e-5
print(f"kept pairs with dist<1e-5 (touching/penetrating) {int(pen.sum())}, of them stalled {int((pen & stall).sum())}")
dh = torch.stack(dhist)  # [32 windows, K]
for j in s[:3].tolist():
    print("stalled pair", j, "axis", [f"{v:.4f}" for v in ak[j].tolist()], "dist per window (last 8):",
          [f"{v:.9f}" for v in dh[-8:, j].tolist()])
# how many pairs would stop by window 2/4/8 under a distance-change rule (|d_w - d_{w-1}| <= tol)
dd = (dh[1:] - dh[:-1]).abs()
first = torch.where((dd <= tol).any(0), (dd <= tol).float().argmax(0) + 1, torch.full_like(dd[0], 99))
print("windows to distance-stop: max", int(first.max()), "count >1:", int((first > 1).sum()))
