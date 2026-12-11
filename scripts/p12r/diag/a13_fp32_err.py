"""A13 diagnosis: fp32 clearance error vs the fp64 golden (same poses), old fp32 golden vs current code."""
import math
import sys

import torch

sys.argv = ["x", "compare", "float32", "runs/phase12r/a13"]
src = open("scripts/p12r/diag/clearance_golden.py").read().split("DISCRETE = (")[0]
src = src.replace("N_POSES, N_ENVS, N_STEPS = 20000, 4096, 50", "N_POSES, N_ENVS, N_STEPS = 20000, 8, 1")
exec(compile(src, "golden", "exec"))
for m in sys.argv[1:] or ["0.05"]:
    pass
g64 = torch.load("runs/phase12r/a13/golden-float64.pt", weights_only=True)
g32 = torch.load("runs/phase12r/a13/golden-float32.pt", weights_only=True)
for label, margin, iters in (("new", 0.05, 1024), ("no-cull", math.inf, 1024)):
    geometry.CULL_MARGIN = margin
    res = run()
    for k in ("cl0", "clS"):
        t = g64[k]
        for part, sel in (("truth>=0", torch.isfinite(t) & (t >= 0)), ("truth<0", t < 0)):
            e_old = (g32[k].double() - t).abs()[sel]
            e_new = (res[k].double() - t).abs()[sel]
            d_on = (res[k].double() - g32[k].double()).abs()[sel]
            def q(e):
                return f"max {e.max():.2e} n>1e-5 {int((e > 1e-5).sum())}"
            print(f"{label:7s} {k} {part:8s} n {int(sel.sum()):5d}: old32-vs-64 {q(e_old)} | cur32-vs-64 {q(e_new)}"
                  f" | cur-vs-old {q(d_on)}")
