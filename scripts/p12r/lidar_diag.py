"""Phase 12r E3 pilot diagnosis: what does Bullet hit on each gross-miss ray?

For each gross miss in runs/phase12r/e3-pilot/pilot.json, rebuild the env on that layout, restore the logged
post-step state, and re-cast the ray with rayTestBatch (default threads and numThreads=1) and with rayTest.
Reports hit body ids/names, so open-air hits can be attributed.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pybullet as p

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv
from dreamnav.gpusim import constants as C
from dreamnav.gpusim.reference import load_log

log = load_log("runs/phase12r/e3-pilot/log.npz")
res = json.loads(Path("runs/phase12r/e3-pilot/pilot.json").read_text())
cfg = EnvConfig(scenario="challenge")
summary = Counter()
seg = C.LIDAR_RANGE - C.LIDAR_START
for g in res["gross"]:
    i, k = g["row"], g["ray"]
    env = DreamNavEnv(cfg)
    env.reset(options={"layout_seed": g["layout"]})
    cl = env.client
    p.resetBasePositionAndOrientation(env.drone, log["next_pos"][i].tolist(), log["next_quat"][i].tolist(),
                                      physicsClientId=cl)
    o = np.asarray(g["origin"])
    d = np.asarray(g["dir"])
    end = (o - d * C.LIDAR_START + d * C.LIDAR_RANGE).tolist()
    obs = env._observation()[k]
    b0 = p.rayTestBatch([o.tolist()], [end], physicsClientId=cl)[0]
    b1 = p.rayTestBatch([o.tolist()], [end], numThreads=1, physicsClientId=cl)[0]
    s = p.rayTest(o.tolist(), end, physicsClientId=cl)[0]
    rng = lambda h: C.LIDAR_RANGE if h[0] < 0 else C.LIDAR_START + h[2] * seg
    body = b0[0]
    name = p.getBodyInfo(body, physicsClientId=cl)[1].decode() if body >= 0 else "none"
    nb = p.getNumBodies(physicsClientId=cl)
    key = (name, body == env.drone)
    summary[str(key)] += 1
    print(f"row {i} ray {k} layout {g['layout']} logged {g['bullet']:.3f} replica {g['replica']:.3f} | env_obs {obs:.3f} "
          f"batch {rng(b0):.3f} batch1 {rng(b1):.3f} single {rng(s):.3f} | body {body} '{name}' link {b0[1]} of {nb}")
    env.close()
print(summary)
