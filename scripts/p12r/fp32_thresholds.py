"""T15 / spec A11: fp32 tolerances = fp64 tolerance + 10x calib-half fp32-vs-fp64 max diff, per metric,
rounded up to 3 significant figures. Outcome metrics (E4, E6, E5 flags) and E3 tier2/gross/fractions/tangent unchanged.
Reads runs/phase12r/gate/fp32_cal.json, writes runs/phase12r/gate/fp32_thresholds.json."""
import json
import math
import sys
from pathlib import Path

from dreamnav.gpusim.gate import THRESHOLDS


def up3(x: float) -> float:
    if x <= 0:
        return 0.0
    e = math.floor(math.log10(x)) - 2
    return float(f"{math.ceil(x / 10.0 ** e - 1e-9) * 10.0 ** e:.3g}")


def tol(t64: float, diff: float) -> float:
    return up3(t64 + 10.0 * diff) if diff > 0 else t64


def main(cal_path="runs/phase12r/gate/fp32_cal.json", out_path="runs/phase12r/gate/fp32_thresholds.json"):
    cal = json.loads(Path(cal_path).read_text())
    assert cal["split"] == "calib", cal["split"]
    d = cal["diff_fp32_vs_fp64"]
    T = THRESHOLDS
    e2 = {b: {ch: tol(T["E2"][b][ch], d[f"e2.{ch}"]) for ch in ("pos", "vel", "ang_vel", "quat_angle")}
          for b in ("strict", "fallback")}
    lidar_diff = max(d["e3.lidar"]["max"], d["e5.free.lidar"]["max"])
    b1, f1 = T["E3"]["tier1"]
    tier1 = [tol(b1, lidar_diff), f1]
    out = {
        "E1": {"rpm_abs": tol(T["E1"]["rpm_abs"], d["e1.rpm"])},
        "E2": e2,
        "E3": {"tier1": tier1},
        "E5": {"pos": tol(T["E5"]["pos"], d["e5.free.pos"]),
               "obs_state": tol(T["E5"]["obs_state"], d["e5.free.obs_state"]),
               "reward_residual": tol(T["E5"]["reward_residual"], d["e5.free.reward_residual"]),
               "lidar": {"tier1": tier1}},
        "E5H": {ch: [tol(b, x) for b, x in zip(T["E5H"][ch], d[f"e5h.{ch}"], strict=True)]
                for ch in ("pos", "vel", "ang_vel", "rpy")},
    }
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
