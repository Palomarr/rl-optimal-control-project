"""Diagnostic: replica per-control-iteration clearance (pose after substep 3) for one collision_steps row."""
import sys

import numpy as np
import torch

from dreamnav.config import EnvConfig
from dreamnav.gpusim import gate, geometry
from dreamnav.gpusim import sim as simmod
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.reference import load_log
from dreamnav.gpusim.strata import PID_KINDS, strata_states

row = int(sys.argv[1])
log = load_log("runs/phase12r/gate-ref/log.npz")
pool = build_pool(sorted({int(x) for x in log["layout_id"]}))
cs = strata_states("collision_steps", 500, len(PID_KINDS) + 1, pool)
print("stratum gap", cs["gap"][row], "box", cs["box"][row], "normal", cs["normal"][row])
rec = []
orig = simmod.contact


def spy(pos, quat, box_c, box_h, box_mask, delta=None):
    c = geometry.clearance(pos, quat, box_c, box_h, box_mask, shrink=geometry.CONTACT_SHRINK)
    rec.append((pos[0].tolist(), float(c[0])))
    return orig(pos, quat, box_c, box_h, box_mask, delta)


simmod.contact = spy
one = {k: v[row:row + 1] for k, v in cs.items()}
r = gate.replica_rows([(gate.strata_env_state(one, 0), None, 0.0)], one["action"], one["layout_id"],
                      EnvConfig(scenario="challenge"), torch.float64, "cpu")
for k, (p, c) in enumerate(rec):
    print(f"iter {k} pose3 {np.round(p, 5)} clearance {c:.6f}  (DELTA {geometry.DELTA}, c-DELTA {c - geometry.DELTA:+.6f})")
print("replica collision", r["collision"], "iter", r["collision_iter"])
