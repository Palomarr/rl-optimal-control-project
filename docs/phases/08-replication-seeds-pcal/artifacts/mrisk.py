"""T10 step 5 (M-risk): per seed 0-2, lower median (torch.median) of sigmoid(a z + b) over finite label-0 planner-regime
imagined steps under the teacher (world-cal.pt) and pcal (world-pcal.pt) a, b, and (1 - median)^10.
Known-good (a = 1, b = 0 equals sigmoid(median z) to 1e-6) and known-bad (label-1 mask changes the medians) are
checked inline on the same logits. Usage: mrisk.py [output] (default $R8/stage-m/mrisk.json). Refuses (exit 6)
unless PRED is an ancestor of HEAD."""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from dreamnav.calibrate import _read_validation_data
from dreamnav.config import EnvConfig
from dreamnav.model import load_world_model
from dreamnav.planner_regime import imagined_logits

PRED = os.environ.get("PRED", "a0cece08a881a9646650433d6e5866a6e56b1b2c")
if subprocess.run(["git", "merge-base", "--is-ancestor", PRED, "HEAD"], capture_output=True).returncode != 0:
    print("predictions not committed; refusing")
    sys.exit(6)
VALC_LIST = ["data/val-challenge-v2", "data/val-mpc-challenge"]
TF6, R7 = Path("runs/phase06/world"), Path("runs/phase07/world")
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/phase08/stage-m/mrisk.json")


def ab(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    return float(checkpoint["collision_a"]), float(checkpoint["collision_b"])


def lower_median_risk(z, a, b):
    return torch.median(torch.sigmoid(a * z + b)).item()


result = {"pred": PRED, "median": "lower (torch.median)", "seeds": {}}
fail = False
for s in range(3):
    model, checkpoint = load_world_model(TF6 / f"tf-small/seed{s}/world.pt")
    _, episodes = _read_validation_data(checkpoint, VALC_LIST)
    logits, labels = imagined_logits(model, episodes, "subgoal", EnvConfig(**checkpoint["env_config"]))
    z = torch.as_tensor(logits, dtype=torch.float64).flatten()
    y = torch.as_tensor(labels).flatten()
    finite = torch.isfinite(z)
    z0, z1 = z[finite & (y == 0)], z[finite & (y == 1)]
    seed = {"steps": int(z.numel()), "finite": int(finite.sum()), "label0_finite": int(z0.numel()),
            "label1_finite": int(z1.numel())}
    for name, path in (("teacher", TF6 / f"tf-small/seed{s}/world-cal.pt"),
                       ("pcal", R7 / f"tf-small-pcal/seed{s}/world-pcal.pt")):
        a, b = ab(path)
        m = lower_median_risk(z0, a, b)
        seed[name] = {"a": a, "b": b, "median_risk": m, "survival_10": (1 - m) ** 10,
                      "label1_median_risk": lower_median_risk(z1, a, b)}
        if seed[name]["label1_median_risk"] == m:
            print(f"FAIL seed {s} {name}: label-1 mask gives the same median")
            fail = True
    identity_err = abs(lower_median_risk(z0, 1.0, 0.0) - torch.sigmoid(torch.median(z0)).item())
    seed["identity_check_abs_err"] = identity_err
    if identity_err > 1e-6:
        print(f"FAIL seed {s}: identity check error {identity_err}")
        fail = True
    result["seeds"][str(s)] = seed
    print(f"seed {s}: label0={seed['label0_finite']} teacher median={seed['teacher']['median_risk']:.4g} "
          f"surv10={seed['teacher']['survival_10']:.3f} pcal median={seed['pcal']['median_risk']:.4g} "
          f"surv10={seed['pcal']['survival_10']:.3f} identity_err={identity_err:.1e}")
if fail:
    sys.exit(1)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2) + "\n")
print("wrote", out)
