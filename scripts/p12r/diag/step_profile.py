"""Profile one GpuSim step at Part 2 batch size: per-section CUDA time and clearance iteration counts.

Usage: step_profile.py [n_envs] [dtype]   (defaults 4096 float32). Prints a compact table only.
"""
import sys
import time

import torch

from dreamnav.gpusim import geometry
from dreamnav.gpusim import sim as sim_mod
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.sim import GpuSim

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
dt = getattr(torch, sys.argv[2]) if len(sys.argv) > 2 else torch.float32
dev = "cuda"
totals: dict[str, float] = {}
calls: dict[str, int] = {}
iters: list[int] = []


def timed(name, fn):
    def wrap(*a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        totals[name] = totals.get(name, 0.0) + time.perf_counter() - t
        calls[name] = calls.get(name, 0) + 1
        return out
    return wrap


# count clearance iterations by wrapping the projection helper
_proj = geometry._proj_cylinder
_count = [0]


def proj_counting(*a, **k):
    _count[0] += 1
    return _proj(*a, **k)


if geometry.COMPILE_WINDOW:
    # A14: the window is compiled; a counter inside it would force a recompile per call (dynamo guards on it), so
    # count CLEARANCE_CHECK iterations per window call outside the compiled function instead.
    _wc = geometry._window_compiled

    def window_counting_factory():
        fn = _wc()

        def run(*a):
            _count[0] += geometry.CLEARANCE_CHECK
            return fn(*a)
        return run

    geometry._window_compiled = window_counting_factory
else:
    geometry._proj_cylinder = proj_counting
_clear = geometry.clearance


def clearance_counting(*a, **k):
    _count[0] = 0
    out = _clear(*a, **k)
    iters.append(_count[0])
    return out


geometry.clearance = timed("clearance", clearance_counting)
sim_mod.lidar_ranges = timed("lidar", sim_mod.lidar_ranges)
sim_mod.compute_control = timed("pid", sim_mod.compute_control)
sim_mod.physics_step = timed("physics(x4)", sim_mod.physics_step)
sim_mod.batched_subgoal = timed("subgoal", sim_mod.batched_subgoal)

pool = build_pool(range(600000, 600256))
sim = GpuSim(pool, n_envs=n, device=dev, dtype=dt, seed=0)
sim.reset()
gen = torch.Generator(dev).manual_seed(0)
acts = torch.rand((25, n, 4), generator=gen, device=dev) * 2 - 1
torch.cuda.synchronize()
t_first = time.perf_counter()
sim.step(acts[0])  # includes the one-off torch.compile of the clearance window (A14)
torch.cuda.synchronize()
t_first = time.perf_counter() - t_first
for i in range(1, 5):  # warm-up
    sim.step(acts[i])
totals.clear(); calls.clear(); iters.clear()
torch.cuda.synchronize()
t0 = time.perf_counter()
steps = 20
for i in range(5, 5 + steps):
    sim.step(acts[i])
torch.cuda.synchronize()
wall = (time.perf_counter() - t0) / steps
print(f"n_envs {n} dtype {dt} step {wall*1000:.1f} ms  -> {n/wall:.0f} transitions/s  ({torch.cuda.get_device_name()})")
print(f"  first step (incl. one-off compile, compile={geometry.COMPILE_WINDOW}) {t_first:.1f} s")
for k, v in sorted(totals.items(), key=lambda kv: -kv[1]):
    print(f"  {k:12s} {v/steps*1000:8.1f} ms/step  {100*v/steps/wall:5.1f}%  calls/step {calls[k]/steps:.0f}")
it = torch.tensor(iters, dtype=torch.float64)
print(f"  clearance iterations per call: median {it.median():.0f} mean {it.mean():.0f} max {it.max():.0f} "
      f"(cap {geometry.CLEARANCE_ITERS}); share at cap {(it >= geometry.CLEARANCE_ITERS).double().mean():.2f}")
