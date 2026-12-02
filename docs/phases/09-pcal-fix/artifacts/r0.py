"""T6: gate R0 and arm R descriptives, per seed, on the planner-regime fit data (the data pcal and arm R were fitted on).

Checks per seed (any failure exits 4 before anything is written): (i) fit_platt(z, y, weight=1/multiplicity)
reproduces the R checkpoint's (a, b) to 1e-9; (ii) the unweighted fit reproduces pcal's (a, b) to 1e-9; (iii) the
R calibration record has dedupe True and regime planner. Then: slope medians R / pcal, R0, oversampling ratio,
b_R - b_pcal vs -log(ratio), regular-anchors-only unweighted fit, per-step table.
Usage: r0.py [--seeds 0,1,2,3,4,5] [--r TEMPLATE_WITH_{s}] [--out PATH]. Refuses (exit 6) unless PRED is an
ancestor of HEAD (P09_FAKE_PRED replaces PRED only when P09_KGB=1)."""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from dreamnav.calibrate import _read_validation_data, fit_platt
from dreamnav.config import EnvConfig
from dreamnav.model import load_world_model
from dreamnav.planner_regime import imagined_logits

PRED = "2b6c184a63873fa3ab196c0571667adf8d7766e9"
if os.environ.get("P09_KGB") == "1" and os.environ.get("P09_FAKE_PRED"):
    PRED = os.environ["P09_FAKE_PRED"]
if subprocess.run(["git", "merge-base", "--is-ancestor", PRED, "HEAD"], capture_output=True).returncode != 0:
    print("predictions not committed; refusing")
    sys.exit(6)

_spec = importlib.util.spec_from_file_location("phase09_rules", Path("scripts/phase09_rules.py"))
rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rules)

VALC_LIST = ["data/val-challenge-v2", "data/val-mpc-challenge"]


def uncalibrated(s):
    return f"runs/phase06/world/tf-small/seed{s}/world.pt" if s <= 2 else f"runs/phase08/world/tf-small/seed{s}/world.pt"


def pcal(s):
    return f"runs/phase07/world/tf-small-pcal/seed{s}/world-pcal.pt" if s <= 2 else f"runs/phase08/world/tf-small-pcal/seed{s}/world-pcal.pt"


def fail(msg):
    print(f"CHECK FAILED: {msg}")
    sys.exit(4)


parser = argparse.ArgumentParser()
parser.add_argument("--seeds", default="0,1,2,3,4,5")
parser.add_argument("--r", default="runs/phase09/world/tf-small-pcalr/seed{s}/world-pcalr.pt")
parser.add_argument("--out", default="runs/phase09/r0.json")
args = parser.parse_args()

result = {"pred": PRED, "seeds": {}}
for s in [int(x) for x in args.seeds.split(",")]:
    r_ck = torch.load(args.r.format(s=s), weights_only=True, map_location="cpu")
    p_ck = torch.load(pcal(s), weights_only=True, map_location="cpu")
    rec = r_ck.get("calibration", {})
    if rec.get("dedupe") is not True or rec.get("regime") != "planner":            # (iii)
        fail(f"seed {s}: R record dedupe={rec.get('dedupe')!r} regime={rec.get('regime')!r}")
    model, checkpoint = load_world_model(uncalibrated(s))
    _, episodes = _read_validation_data(checkpoint, VALC_LIST)
    logits, labels, keys = imagined_logits(model, episodes, "subgoal", EnvConfig(**checkpoint["env_config"]), keys=True)
    finite = torch.isfinite(logits)
    keep = finite.numpy()
    logits = logits[finite]
    labels = np.asarray(labels)[keep]
    keys = keys[keep]
    weight = 1.0 / rules.multiplicity(keys)
    a_r, b_r = float(r_ck["collision_a"]), float(r_ck["collision_b"])
    a_p, b_p = float(p_ck["collision_a"]), float(p_ck["collision_b"])
    a_w, b_w = fit_platt(logits, labels, weight=weight)
    if abs(a_w - a_r) > 1e-9 or abs(b_w - b_r) > 1e-9:                              # (i)
        fail(f"seed {s}: weighted refit ({a_w}, {b_w}) != R ({a_r}, {b_r})")
    a_u, b_u = fit_platt(logits, labels)
    if abs(a_u - a_p) > 1e-9 or abs(b_u - b_p) > 1e-9:                              # (ii)
        fail(f"seed {s}: unweighted refit ({a_u}, {b_u}) != pcal ({a_p}, {b_p})")
    z = logits.double().numpy()
    slope_r = rules.slope_median(z, labels, a_r, b_r)
    slope_p = rules.slope_median(z, labels, a_p, b_p)
    ratio = rules.oversampling_ratio(keys, labels)
    regular = keys[:, 3] == 1
    a_reg, b_reg = fit_platt(logits[torch.as_tensor(regular)], labels[regular])
    result["seeds"][str(s)] = {
        "rows": int(len(labels)), "nan_masked": int((~finite).sum()),
        "a_r": a_r, "b_r": b_r, "a_pcal": a_p, "b_pcal": b_p,
        "slope_r": slope_r, "slope_pcal": slope_p, "r0": rules.r0_gate(slope_r, slope_p),
        "oversampling_ratio": ratio, "b_r_minus_b_pcal": b_r - b_p, "minus_log_ratio": -math.log(ratio),
        "regular_only": {"a": a_reg, "b": b_reg, "rows": int(regular.sum())},
        "per_step": rules.per_step_table(z, labels, keys),
    }
    print(f"seed {s}: slope R {slope_r:.6g} pcal {slope_p:.6g} R0 {result['seeds'][str(s)]['r0']} "
          f"ratio {ratio:.4g} bR-bP {b_r - b_p:.4f} -log(ratio) {-math.log(ratio):.4f}", flush=True)

result["r0_all"] = all(v["r0"] for v in result["seeds"].values())
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2) + "\n")
print("R0 all seeds:", result["r0_all"], "->", out)
