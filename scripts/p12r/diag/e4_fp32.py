"""T15 diag: E4 clearance fp32 vs fp64 on the calibration half (distribution, and where the large gaps sit)."""
import numpy as np
import torch

from dreamnav.gpusim import gate, geometry
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.reference import load_log
from dreamnav.gpusim.strata import PID_KINDS, strata_states

log = load_log("runs/phase12r/gate-ref/log.npz")
pool = build_pool(sorted({int(x) for x in log["layout_id"]}))
s = strata_states("near_surface", 10000, len(PID_KINDS), pool)
gate.SPLIT = "calib"
c = {}
for dt in (torch.float64, torch.float32):
    gate.TAP = {}
    r = gate.e4({"near_surface": s}, dtype=dt, device="cuda")
    c[dt] = gate.TAP["e4.clear"]
    print(dt, {k: r["metrics"][k] for k in r["metrics"]})
d = np.abs(c[torch.float32] - c[torch.float64])
print("quantiles .5 .99 .999 max", np.quantile(d, [.5, .99, .999]), d.max())
print("n > 1e-5, 1e-4, 1e-3:", (d > 1e-5).sum(), (d > 1e-4).sum(), (d > 1e-3).sum())
flip = (c[torch.float32] < geometry.DELTA) != (c[torch.float64] < geometry.DELTA)
print("contact-flag flips fp32 vs fp64:", int(flip.sum()), "of", len(d))
for i in np.argsort(d)[-5:]:
    print(i, "clear64", c[torch.float64][i], "clear32", c[torch.float32][i])
