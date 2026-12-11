"""Which (env, box) pairs keep geometry.clearance's alternating projection running? Per-pair iterations to converge
vs the pair's final distance, at one 4096-env state (fp32). Prints a compact table only."""
import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim import geometry
from dreamnav.gpusim.geometry import _proj_cylinder, quat_to_matrix
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.sim import GpuSim

dev, dt, n = "cuda", torch.float32, 4096
pool = build_pool(range(600000, 600256))
sim = GpuSim(pool, n_envs=n, device=dev, dtype=dt, seed=0)
sim.reset()
gen = torch.Generator(dev).manual_seed(0)
for _ in range(15):
    sim.step(torch.rand((n, 4), generator=gen, device=dev) * 2 - 1)
li = sim.layout_index
pos, quat = sim.rigid.pos, sim.rigid.quat
box_c, box_h, mask = sim.box_c[li], sim.box_h[li] - geometry.CONTACT_SHRINK, sim.pool.box_mask[li]
a = quat_to_matrix(quat)[:, :, 2][:, None, :]
p = pos[:, None, :]
lo, hi = box_c - box_h, box_c + box_h
y = torch.minimum(torch.maximum(p.expand_as(box_c), lo), hi)
tol = 16.0 * torch.finfo(dt).eps
conv = torch.full(y.shape[:2], -1, dtype=torch.int64, device=dev)
for k in range(geometry.CLEARANCE_ITERS):
    x = _proj_cylinder(y, p, a)
    yn = torch.minimum(torch.maximum(x, lo), hi)
    done = ((yn - y).abs() <= tol).all(-1) & (conv < 0)
    conv[done] = k + 1
    y = yn
dist = torch.linalg.vector_norm(x - y, dim=-1)
centre = torch.linalg.vector_norm(torch.minimum(torch.maximum(p.expand_as(box_c), lo), hi) - p, dim=-1)
bound = (C.CYL_RADIUS ** 2 + C.CYL_HALF_LEN ** 2) ** 0.5
m = mask
print(f"pairs {int(m.sum())}  never converged {int(((conv < 0) & m).sum())}  conv>32 {int(((conv > 32) | (conv < 0))[m].sum())}")
for lo_d, hi_d in [(0, 1e-9), (1e-9, 0.01), (0.01, 0.1), (0.1, 1.0), (1.0, 1e9)]:
    sel = m & (dist >= lo_d) & (dist < hi_d)
    c = conv[sel]
    nc = int((c < 0).sum())
    cc = c[c > 0].double()
    med = f"{cc.median():.0f}" if len(cc) else "-"
    print(f"  dist [{lo_d:g},{hi_d:g}) pairs {int(sel.sum()):7d}  never {nc:6d}  median iters {med}")
far = m & (centre > bound + 0.01)
print(f"pairs whose point-to-box distance exceeds cylinder radius {bound:.4f} + 1 cm: {int(far.sum())} "
      f"({100 * far.sum() / m.sum():.1f}%); never-converged among them {int(((conv < 0) & far).sum())}")
print(f"min dist among far pairs {dist[far].min():.4f} (must be > DELTA {geometry.DELTA})")
