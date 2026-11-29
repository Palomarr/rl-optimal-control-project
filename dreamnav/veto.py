"""Velocity veto: keep the commanded velocity out of the cone of rays that are inside the keep-out."""

import json
from pathlib import Path

import numpy as np
import pybullet as p
from scipy.optimize import nnls

from .env import heading_rotation, lidar_directions

CONTACT = 0.062
STEP_SECONDS = 0.1
MARGIN = 0.057
DIRECTIONS = ("forward", "sideways", "diagonal")


def load_stop_table(path):
    """Load a per-direction [speed, distance] stop table from JSON and validate it."""
    path = Path(path)
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: stop table must be a JSON object")
    table = {}
    for direction in DIRECTIONS:
        if direction not in data:
            raise ValueError(f"{path}: missing {direction}")
        try:
            rows = np.asarray(data[direction], dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError(f"{path}: {direction} is not a list of [speed, distance] pairs") from None
        if not (rows.ndim == 2
                and rows.shape[0] >= 1
                and rows.shape[1] == 2
                and np.isfinite(rows).all()
                and (rows[:, 0] > 0).all()
                and (np.diff(rows[:, 0]) > 0).all()
                and (rows[:, 1] >= 0).all()):
            raise ValueError(f"{path}: {direction} is not a list of [speed, distance] pairs")
        table[direction] = rows
    return table


def stopping_distance(c, table):
    """Interpolate the stopping distance at speed c, flat above the top point, taking the max over directions."""
    c = np.asarray(c, dtype=np.float64)
    return np.max([np.interp(c, np.concatenate([[0.0], table[d][:, 0]]), np.concatenate([[0.0], table[d][:, 1]]))
                   for d in DIRECTIONS], axis=0)


def keep_out(c, table, margin=MARGIN):
    """The keep-out distance: contact, stopping distance, one step of travel and the margin."""
    c = np.asarray(c, dtype=np.float64)
    return CONTACT + stopping_distance(c, table) + STEP_SECONDS * c + margin


def world_rays(obs):
    """The lidar ray directions in the world frame, using roll, pitch and yaw from the observation."""
    euler = np.asarray(obs[35:38], dtype=np.float64).tolist()
    rotation = np.asarray(p.getMatrixFromQuaternion(p.getQuaternionFromEuler(euler)), dtype=np.float64).reshape(3, 3)
    return lidar_directions().astype(np.float64) @ rotation.T


def project_cone(u, rays):
    """Project u onto the cone of rays with a single joint NNLS solve, returning the residual-free part."""
    u = np.asarray(u, dtype=np.float64)
    rays = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
    if len(rays) == 0:
        return u.copy()
    return u - rays.T @ nnls(rays.T, u)[0]


def veto(action, obs, table, config, margin=MARGIN):
    """Zero out the part of the commanded velocity that points inside a firing keep-out cone."""
    action = np.asarray(action, dtype=np.float32)
    obs = np.asarray(obs)
    if not (np.isfinite(obs).all() and np.isfinite(action).all()):
        return action.copy(), {"firing": 0, "changed": False}
    scale = np.array([config.max_speed_xy, config.max_speed_xy, config.max_speed_z], dtype=np.float64)
    H = heading_rotation(float(obs[37]))
    u = H @ (np.clip(action[:3].astype(np.float64), -1.0, 1.0) * scale)
    v = np.asarray(obs[32:35], dtype=np.float64)
    d = world_rays(obs)
    c = np.maximum(0.0, np.maximum(d @ v, d @ u))
    firing = (np.asarray(obs[:32], dtype=np.float64) < keep_out(c, table, margin)) & (c > 0)
    a3 = (H.T @ project_cone(u, d[firing])) / scale
    peak = np.abs(a3).max()
    if peak > 1:
        a3 = a3 / peak
    new = action.copy()
    new[:3] = a3
    return new, {"firing": int(firing.sum()), "changed": bool(np.abs(new.astype(np.float64) - action).max() > 1e-6)}
