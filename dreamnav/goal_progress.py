"""Phase 12 goal-progress metric gp: straight-line progress toward the course goals, in [0, 1]."""
import csv
import json
from pathlib import Path

import numpy as np

from .config import EnvConfig, save_json

RADIUS = 0.3


def goal_progress(start, goals, trajectory, radius=RADIUS):
    start = np.asarray(start, dtype=np.float64)
    goals = np.asarray(goals, dtype=np.float64)
    trajectory = np.asarray(trajectory, dtype=np.float64)
    n = len(goals)
    pts = trajectory[np.isfinite(trajectory).all(axis=1)]
    gi, starts = 0, [0]
    for k, p in enumerate(pts):
        if gi < n and np.linalg.norm(goals[gi] - p) < radius:
            gi += 1
            starts.append(k)
    done = min(gi, n)
    legstart = [start] + [goals[k] for k in range(n - 1)]
    init = [float(np.linalg.norm(goals[k] - legstart[k])) for k in range(n)]
    rd = float(sum(init[:done]))
    if done < n:
        seg = pts[starts[done]:]
        d0 = float(np.linalg.norm(goals[done] - seg[0]))
        closest = float(np.linalg.norm(goals[done] - seg, axis=1).min())
        rd += max(0.0, d0 - closest) * (init[done] / max(d0, 1e-9))
    return rd / sum(init)


def course(env, layout_id):
    env.reset(seed=int(layout_id))
    return np.asarray(env.start, dtype=np.float64).copy(), np.asarray(env.goals, dtype=np.float64).copy()


def flight_gp(directory):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    config = EnvConfig(**summary["env_config"])
    with (directory / "episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    trajectories = np.load(directory / "trajectories.npz")
    from .env import DreamNavEnv
    env = DreamNavEnv(config)
    counts = {}
    courses = {}
    result = {}
    try:
        for row in rows:
            controller = row["controller"]
            i = counts.get(controller, 0)
            counts[controller] = i + 1
            key = f"{controller}_{i}"
            layout_id = int(row["layout_id"])
            if layout_id not in courses:
                courses[layout_id] = course(env, layout_id)
            start, goals = courses[layout_id]
            gp = float(goal_progress(start, goals, trajectories[key]))
            entry = result.setdefault(controller, {"mean_gp": None, "episodes": 0, "gp": [], "layout_ids": []})
            entry["gp"].append(gp)
            entry["layout_ids"].append(layout_id)
    finally:
        env.close()
    for entry in result.values():
        entry["mean_gp"] = float(np.mean(entry["gp"]))
        entry["episodes"] = len(entry["gp"])
    save_json(directory / "goal_progress.json", result)
    return result
