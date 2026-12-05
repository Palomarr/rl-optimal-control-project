"""Phase 12r T9: gpusim batched subgoal, a pybullet/SB3-free copy of dream.py's (tests by Claude; plan-part1.md T9)."""
import inspect
import subprocess
import sys

import numpy as np
import torch

from dreamnav import dream
from dreamnav.layouts import challenge_layout
from dreamnav.route_subgoals import point_at, subgoal


def cases(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    layouts = [challenge_layout(700500 + i) for i in range(11)]
    paths, waypoints, positions, arcs = [], [], [], []
    for _ in range(n):
        layout = layouts[rng.integers(len(layouts))]
        leg = int(rng.integers(len(layout["paths"])))
        path = np.asarray(layout["paths"][leg], dtype=np.float64)
        total = float(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum())
        on = point_at(path, rng.uniform(0, total))
        positions.append(np.array([on[0] + rng.normal(0, .2), on[1] + rng.normal(0, .2), rng.uniform(.3, 2.5)]))
        paths.append(path)
        waypoints.append(np.asarray(layout["goals"][leg], dtype=np.float64))
        arcs.append(rng.uniform(0, total))
    return paths, waypoints, positions, arcs


def test_batched_subgoal_matches_scalar():
    from dreamnav.gpusim.subgoal import batched_subgoal, pad_paths
    paths, waypoints, positions, arcs = cases()
    padded, _ = pad_paths(paths)
    point, arc = batched_subgoal(torch.as_tensor(padded), torch.as_tensor(np.array(waypoints)),
                                 torch.as_tensor(np.array(positions)), torch.as_tensor(np.array(arcs)))
    assert point.dtype == torch.float64 and point.shape == (len(paths), 3)
    far = 0
    for i in range(len(paths)):
        expected_point, expected_arc = subgoal(paths[i], waypoints[i], positions[i], arcs[i])
        np.testing.assert_allclose(point[i].numpy(), expected_point, rtol=0, atol=1e-12)
        assert abs(float(arc[i]) - expected_arc) <= 1e-12
        far += int(not np.allclose(expected_point, waypoints[i]))
    assert far >= 500  # most cases land mid-path, not on the waypoint branch


def test_gpusim_subgoal_is_a_verbatim_copy():
    from dreamnav.gpusim import subgoal as g
    for name in ("pad_paths", "batched_subgoal"):
        assert inspect.getsource(getattr(g, name)) == inspect.getsource(getattr(dream, name))


def test_gpusim_subgoal_imports_only_numpy_and_torch():
    code = ("import sys; import dreamnav.gpusim.subgoal; "
            "bad = [m for m in ('stable_baselines3', 'pybullet', 'gymnasium', 'dreamnav.dream', 'dreamnav.env') "
            "if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)")
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
