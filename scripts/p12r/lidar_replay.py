"""Phase 12r E3 pilot: replay a logged episode with its logged actions and inspect gross-miss rays at their step.

    python scripts/p12r/lidar_replay.py <row> [<row> ...]
At the logged step it re-casts the env's 32 rays, prints the hit body/link/fraction of each gross ray, Bullet's
drone base pose vs the aviary's cached pose, and the AABBs of the hit bodies.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pybullet as p

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv
from dreamnav.gpusim import constants as C
from dreamnav.gpusim.reference import load_log
from dreamnav.route_subgoals import SubgoalObservation

log = load_log("runs/phase12r/e3-pilot/log.npz")
gross = json.loads(Path("runs/phase12r/e3-pilot/pilot.json").read_text())["gross"]
for row in map(int, sys.argv[1:]):
    rays = [g for g in gross if g["row"] == row]
    ep = log["episode"][row]
    rows = np.flatnonzero(log["episode"] == ep)
    env = SubgoalObservation(DreamNavEnv(EnvConfig(scenario="challenge")))
    env.reset(options={"layout_seed": int(log["layout_id"][row])})
    base = env.unwrapped
    for r in rows:
        obs, *_ = env.step(log["action"][r])
        if r == row:
            break
    cl = base.client
    s = base._state()
    bpos, bquat = p.getBasePositionAndOrientation(base.drone, physicsClientId=cl)
    print(f"row {row}: replay obs == logged obs: {np.abs(np.asarray(base._observation()) - log['next_obs'][row]).max():.2e}"
          f" | aviary pos {s[:3]} bullet pos {np.array(bpos)} dq {np.abs(np.array(bquat) - s[3:7]).max():.1e}")
    R = np.asarray(p.getMatrixFromQuaternion(s[3:7])).reshape(3, 3)
    d = base.rays @ R.T
    hits = p.rayTestBatch((s[:3] + d * .09).tolist(), (s[:3] + d * C.LIDAR_RANGE).tolist(), physicsClientId=cl)
    for g in rays:
        h = hits[g["ray"]]
        rng = C.LIDAR_RANGE if h[0] < 0 else .09 + h[2] * (C.LIDAR_RANGE - .09)
        aabb = p.getAABB(h[0], h[1], physicsClientId=cl) if h[0] >= 0 else None
        print(f"  ray {g['ray']}: logged {g['bullet']:.3f} replica {g['replica']:.3f} recast {rng:.3f} body {h[0]} "
              f"(drone={h[0] == base.drone}) link {h[1]} hit {np.round(h[3], 3)} aabb {np.round(aabb, 3).tolist() if aabb else None}")
    env.close()
