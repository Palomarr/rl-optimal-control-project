"""Phase 12r T15: E6 per-course re-fly of one policy (user 2026-12-04, after the E6 final-policy gp FAIL).

Flies the policy on course set C (E6_SPAN) with gate.fly_bullet (one course per call, steps counted) and
gate.fly_gpusim (GpuSim.step wrapped to keep info["contact_clearance"]), then prints per course: outcomes, end
step, gp, and GpuSim's minimum contact clearance (minus DELTA) over the flight and within +-3 steps of Bullet's
end step. A collision mismatch with GpuSim's margin <= 5e-4 is a contact-band near miss (same band as E4).

    python scripts/p12r/diag/e6_courses.py --policy final --out runs/phase12r/gate/e6-final-courses.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dreamnav.config import EnvConfig
from dreamnav.gpusim import gate, geometry
from dreamnav.gpusim.sim import GpuSim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="final", choices=tuple(gate.E6_CKPTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from dreamnav.gpusim.reference import ppo_policy_fn

    policy = ppo_policy_fn(gate.E6_CKPTS[a.policy])
    config = EnvConfig(scenario="challenge")  # as gate.e6
    ids = list(range(*gate.E6_SPAN))

    bullet, b_steps = [], []
    for lid in ids:
        calls = [0]

        def counted(o, calls=calls):
            calls[0] += 1
            return policy(o)

        bullet += gate.fly_bullet(counted, [lid], config)
        b_steps.append(calls[0])

    clear = []  # per GpuSim step: [n] min over the 6 control iterations of contact clearance - DELTA
    orig = GpuSim.step

    def step(self, act):
        r = orig(self, act)
        clear.append((r[-1]["contact_clearance"].amin(dim=1) - geometry.DELTA).double().cpu().numpy())
        return r

    GpuSim.step = step
    try:
        gpu = gate.fly_gpusim(policy, ids, config, torch.float64, a.device)
    finally:
        GpuSim.step = orig
    C = np.stack(clear)  # [T, n]

    rows = []
    for i, lid in enumerate(ids):
        b, g, tb = bullet[i], gpu[i], b_steps[i]
        lo, hi = max(tb - 4, 0), min(tb + 3, C.shape[0])
        rows.append({"layout": lid, "bullet": b["outcome"], "gpusim": g["outcome"], "bullet_steps": tb,
                     "gp_bullet": b["gp"], "gp_gpusim": g["gp"], "pos10_err": float(np.linalg.norm(b["pos10"] - g["pos10"])),
                     "gpu_min_margin": float(C[:, i].min()), "gpu_min_margin_step": int(C[:, i].argmin()) + 1,
                     "gpu_margin_near_bullet_end": float(C[lo:hi, i].min())})
    dgp = abs(np.mean([r["gp_bullet"] for r in rows]) - np.mean([r["gp_gpusim"] for r in rows]))
    print(f"E6.{a.policy} agree={sum(r['bullet'] == r['gpusim'] for r in rows)} dgp={dgp:.6f}", flush=True)
    for r in rows:
        if r["bullet"] != r["gpusim"] or abs(r["gp_bullet"] - r["gp_gpusim"]) > 0.05:
            print(f"course {r['layout']}: bullet {r['bullet']}@{r['bullet_steps']} gp {r['gp_bullet']:.3f} | "
                  f"gpusim {r['gpusim']} gp {r['gp_gpusim']:.3f} | gpu min margin {r['gpu_min_margin']:.3g} "
                  f"@{r['gpu_min_margin_step']}, near bullet end {r['gpu_margin_near_bullet_end']:.3g}", flush=True)
    rest = [r for r in rows if r["bullet"] == r["gpusim"]]
    print(f"agreeing courses: |dgp| sum {sum(abs(r['gp_bullet'] - r['gp_gpusim']) for r in rest):.4f} "
          f"(contribution to mean {sum(r['gp_bullet'] - r['gp_gpusim'] for r in rest) / len(rows):+.5f})", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"policy": a.policy, "dgp": float(dgp), "courses": rows}, indent=1))


if __name__ == "__main__":
    main()
