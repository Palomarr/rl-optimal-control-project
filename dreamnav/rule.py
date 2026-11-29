"""The range rule as a live hover trigger: a verbatim copy of `predicted_clearance` in scripts/lead_time.py."""

import numpy as np
import pybullet as p

from .env import lidar_directions


def predicted_clearance(observation, validity, lead):
    observation = np.asarray(observation, dtype=np.float64)
    ranges = observation[:32]
    velocity = observation[32:35]
    rotation = np.asarray(p.getMatrixFromQuaternion(p.getQuaternionFromEuler(observation[35:38].tolist()))).reshape(3, 3)
    rays = lidar_directions() @ rotation.T                 # [32, 3] world-frame unit vectors
    closing = rays @ velocity                              # m/s along each ray; positive = flying toward where the ray points
    clearance = ranges - closing * lead / 10               # 10 Hz steps; signed: a ray being flown away from grows
    return float(clearance[validity].min())
