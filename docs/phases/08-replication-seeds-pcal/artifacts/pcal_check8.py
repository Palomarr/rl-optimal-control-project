"""T7 step 7: a seed's world-pcal.pt passes planner_calibration_problems and its world.pt gives >= 99 % finite
planner-regime logits on the challenge validation data. Usage: pcal_check8.py <world-pcal.pt> <world.pt>"""
import sys

import numpy as np
import torch

sys.path.insert(0, "scripts")
from calibration_variant import planner_calibration_problems  # noqa: E402
from dreamnav.calibrate import _read_validation_data  # noqa: E402
from dreamnav.config import EnvConfig  # noqa: E402
from dreamnav.model import load_world_model  # noqa: E402
from dreamnav.planner_regime import imagined_logits  # noqa: E402

VALC_LIST = ["data/val-challenge-v2", "data/val-mpc-challenge"]
pcal, world = sys.argv[1:3]
problems = planner_calibration_problems(torch.load(pcal, weights_only=True, map_location="cpu"))
if problems:
    print("FAIL planner_calibration_problems:", problems)
    sys.exit(1)
model, checkpoint = load_world_model(world)
_, episodes = _read_validation_data(checkpoint, VALC_LIST)
logits, labels = imagined_logits(model, episodes, "subgoal", EnvConfig(**checkpoint["env_config"]))
logits = np.asarray(torch.as_tensor(logits).detach().cpu())
finite = float(np.isfinite(logits).mean()) if logits.size else 0.0
print(f"logits={logits.size} finite={finite:.4%}")
if finite < 0.99:
    print("FAIL finite logits below 99 %")
    sys.exit(1)
print("pcal OK")
