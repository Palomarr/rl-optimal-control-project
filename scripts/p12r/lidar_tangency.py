"""Phase 12r E3 pilot: tangency of every gross miss (runs/phase12r/e3-pilot/pilot.json).

Disputed box: the box Bullet hit but the replica ray misses (Bullet shorter), or the box the replica hits but
Bullet's ray passed (Bullet longer). For the first, the exact ray's minimum distance to the box (miss distance);
for the second, the ray's maximum depth inside the box (graze depth). Both near zero = a tangent ray.
"""
import json
from pathlib import Path

import numpy as np

from dreamnav.gpusim.geometry import PLANE_CENTER, PLANE_HALF
from dreamnav.gpusim.layout_pool import _one

g = json.loads(Path("runs/phase12r/e3-pilot/pilot.json").read_text())["gross"]
lay, vals = {}, []
ts = np.linspace(0.0, 4.91, 491001)  # 10 um steps along the segment
for x in g:
    L = lay.setdefault(x["layout"], _one(x["layout"]))
    bc, bh = np.vstack([L[4], PLANE_CENTER]), np.vstack([L[5], PLANE_HALF])
    o, d = np.asarray(x["origin"]), np.asarray(x["dir"])
    P = o[None] + ts[:, None] * d[None]
    if x["bullet"] < x["replica"]:
        m = bh - np.abs(np.asarray(x["bullet_point"]) - bc)
        b = int(np.argmax(m.min(1)))  # box Bullet's hit point lies on
        q = np.maximum(np.abs(P - bc[b]) - bh[b], 0.0)
        vals.append(("short", float(np.sqrt((q ** 2).sum(1)).min()), x["row"], x["ray"]))
    else:
        rp = o + d * (x["replica"] - 0.09)
        b = int(np.argmax((bh - np.abs(rp - bc)).min(1)))
        depth = (bh[b] - np.abs(P - bc[b])).min(1).max()
        vals.append(("long", float(depth), x["row"], x["ray"]))
for kind in ("short", "long"):
    v = np.array([a for k, a, *_ in vals if k == kind])
    print(kind, len(v), "quantiles 50/90/max (mm):", np.round(np.quantile(v, [.5, .9, 1]) * 1e3, 3) if len(v) else "-")
print("worst:", sorted(vals, key=lambda t: -t[1])[:5])
