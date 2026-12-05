"""Phase 12r T15: E6 Bullet-vs-Bullet baseline (user 2026-12-04, after the E6 trace).

Flies the policy on course set C in DreamNavEnv (gate.fly_bullet, one course per call) with the first action of each
course nudged by one float32 ulp on one component (variant k: component k % 4, sign + for k < 4 else -). Compares
each nudged run with the unperturbed Bullet run saved by e6_courses.py: outcome agreement and |delta mean gp|, the
same metrics E6 applies to GpuSim vs Bullet. Also re-flies variant "none" to confirm Bullet is deterministic.

    python scripts/p12r/diag/e6_baseline.py --variants 0 1 2 3 --out runs/phase12r/gate/e6-baseline.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dreamnav.config import EnvConfig
from dreamnav.gpusim import gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="final", choices=tuple(gate.E6_CKPTS))
    ap.add_argument("--ref", default="runs/phase12r/gate/e6-final-courses.json")
    ap.add_argument("--variants", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from dreamnav.gpusim.reference import ppo_policy_fn

    policy = ppo_policy_fn(gate.E6_CKPTS[a.policy])
    config = EnvConfig(scenario="challenge")
    ref = {r["layout"]: r for r in json.loads(Path(a.ref).read_text())["courses"]}
    ids = list(range(*gate.E6_SPAN))
    gp0 = np.array([ref[i]["gp_bullet"] for i in ids])
    out0 = [ref[i]["bullet"] for i in ids]
    results = {}
    for v in ["none"] + a.variants:
        rows = []
        for lid in ids:
            first = [True]

            def nudged(o, first=first, v=v):
                act = np.asarray(policy(o), dtype=np.float32).copy()
                if first[0] and v != "none":
                    j = v % 4
                    act[j] = np.nextafter(act[j], np.float32(np.inf if v < 4 else -np.inf))
                first[0] = False
                return act

            rows += gate.fly_bullet(nudged, [lid], config)
        gp = np.array([r["gp"] for r in rows])
        agree = sum(r["outcome"] == o for r, o in zip(rows, out0))
        flips = [(lid, o, r["outcome"]) for lid, r, o in zip(ids, rows, out0) if r["outcome"] != o]
        dgp = float(abs(gp.mean() - gp0.mean()))
        results[str(v)] = {"agree": agree, "dgp": dgp, "flips": flips,
                           "counts": gate.counts([r["outcome"] for r in rows])}
        print(f"variant {v}: agree {agree}/50 dgp {dgp:.6f} counts {results[str(v)]['counts']} flips {flips}",
              flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
