"""Phase 12r T15 fp32 tolerances, step 1 (Claude): replica fp32 vs replica fp64 on the CALIBRATION half.

Runs gates e1, e2, e3, e4, e5, e5h with gate.SPLIT = "calib" in float64 and in float32, collects the replica outputs
through gate.TAP, and writes their differences (no Bullet numbers are reported: the gate verdicts of this run are
discarded, the tolerances are judged only on the disjoint test half by gate.sh float32 --half test).
Usage: source header.inc && $PY scripts/p12r/fp32_cal.py [--out runs/phase12r/gate/fp32_cal.json]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dreamnav.gpusim import gate
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.reference import load_log
from dreamnav.gpusim.strata import PID_KINDS, strata_states

GATES = ("e1", "e2", "e3", "e4", "e5", "e5h")


def lidar_stats(d):
    d = np.abs(d).ravel()
    return {"n_rays": int(d.size), "max": float(d.max()), "q0.99": float(np.quantile(d, 0.99)),
            "q0.999": float(np.quantile(d, 0.999)), "q0.9995": float(np.quantile(d, 1 - 5e-4)),
            "gt1e-4": int((d >= 1e-4).sum()), "gt0.05": int((d >= 0.05).sum()), "gt0.1": int((d > 0.1).sum())}


def amax(a):
    return float(np.abs(a).max()) if np.size(a) else 0.0


def diffs(t64, t32):
    out = {"e1.rpm": amax(t32["e1.rpm"] - t64["e1.rpm"])}
    for k in ("pos", "vel", "ang_vel"):
        out["e2." + k] = amax(t32["e2." + k] - t64["e2." + k])
    out["e2.quat_angle"] = amax(gate.quat_angle(t32["e2.quat"], t64["e2.quat"]))
    out["e3.lidar"] = lidar_stats(t32["e3.lidar"] - t64["e3.lidar"])
    out["e4.clear"] = amax(t32["e4.clear"] - t64["e4.clear"])
    o64, o32 = t64["e5.free.obs"], t32["e5.free.obs"]
    out["e5.free.pos"] = amax(t32["e5.free.pos"] - t64["e5.free.pos"])
    out["e5.free.obs_state"] = amax(o32[:, 32:44] - o64[:, 32:44])
    out["e5.free.lidar"] = lidar_stats(o32[:, :32] - o64[:, :32])
    out["e5.free.reward_residual"] = amax(gate.reward_residual(t64["e5.free.reward"], t32["e5.free.reward"],
                                                               o64[:, :32], o32[:, :32]))
    for ch in gate.E5H_CHANNELS:
        f = gate._wrap if ch == "rpy" else (lambda a: a)
        out[f"e5h.{ch}"] = [0.0] + [amax(f(t32[f"e5h.{ch}.h{h}"] - t64[f"e5h.{ch}.h{h}"])) for h in range(1, 9)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="runs/phase12r/gate-ref/log.npz")
    ap.add_argument("--out", default="runs/phase12r/gate/fp32_cal.json")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    log = load_log(a.log)
    pool = build_pool(sorted({int(x) for x in log["layout_id"]}))
    strata = {kind: strata_states(kind, 10000 if kind == "near_surface" else 500, i, pool)  # gate.main defaults
              for i, kind in enumerate(PID_KINDS + ("near_surface", "collision_steps"))}
    gate.SPLIT = "calib"
    taps, ns = {}, {}
    for dt in (torch.float64, torch.float32):
        gate.TAP = taps[str(dt)] = {}
        run = {"e1": lambda dt=dt: gate.e1(log, strata, dt, a.device), "e2": lambda dt=dt: gate.e2(log, strata, dtype=dt, device=a.device),
               "e3": lambda dt=dt: gate.e3(log, dtype=dt, device=a.device), "e4": lambda dt=dt: gate.e4(strata, dtype=dt, device=a.device),
               "e5": lambda dt=dt: gate.e5(log, strata, dt, a.device), "e5h": lambda dt=dt: gate.e5h(log, dtype=dt, device=a.device)}
        for g in GATES:
            t0 = time.time()
            m = run[g]()["metrics"]
            ns[f"{g}.{dt}"] = {k: v for k, v in m.items() if k == "n" or k.endswith(".n") or k == "n_rays"}
            print(f"{g} {dt} done {time.time() - t0:.0f}s n={ns[f'{g}.{dt}']}", flush=True)
    gate.TAP = None
    res = {"split": "calib", "split_seed": gate.SPLIT_SEED, "n": ns,
           "diff_fp32_vs_fp64": diffs(taps["torch.float64"], taps["torch.float32"])}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["diff_fp32_vs_fp64"], indent=1))


if __name__ == "__main__":
    main()
