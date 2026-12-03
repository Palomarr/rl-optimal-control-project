"""Pure dream-side functions: the dream reward, the CEM plausibility predicate and a batched subgoal."""

from __future__ import annotations

import numpy as np
import torch


def dream_reward(distance_before, distance_after, min_range, action, previous_action, collision, reached, config):
    """Tensors with batch dim N; returns reward [N] in distance_before.dtype. collision/reached: bool or float [N]."""
    f = distance_before.dtype
    distance_after = distance_after.to(f)
    min_range = min_range.to(f)
    action = action.to(f)
    previous_action = previous_action.to(f)
    collision = collision.to(f)
    reached = reached.to(f)
    return (config.progress_weight * (distance_before - distance_after)
            - config.collision_weight * collision
            - config.smoothness_weight * (action - previous_action).square().sum(-1)
            - config.clearance_weight * (
                config.clearance_distance - min_range).clamp_min(0)
            - config.time_cost
            + config.goal_bonus * reached)


def plausible_step(prediction, fed, risk, config):
    """bool [N]: all-finite prediction and risk, and the four CEMPlanner._member_rollout predicates."""
    finite = torch.isfinite(prediction).all(-1) & torch.isfinite(risk)
    p = torch.nan_to_num(prediction)
    ok = (p[:, 41:44] - fed[:, 41:44]).norm(dim=-1) < .6
    ok = ok & (p[:, 32:35].norm(dim=-1) < 4)
    ok = ok & (p[:, :32].min(-1).values > -.25)
    ok = ok & (p[:, :32].max(-1).values < config.lidar_range + .5)
    return finite & ok


def pad_paths(paths):
    """list of (L_i, 2+) arrays -> (float64 array [P, Lmax, 2] padded by repeating each path's last point, int64 lengths [P])."""
    arrays = [np.asarray(p, dtype=np.float64)[:, :2] for p in paths]
    lmax = max(a.shape[0] for a in arrays)
    padded = np.empty((len(arrays), lmax, 2), dtype=np.float64)
    for i, a in enumerate(arrays):
        padded[i, :a.shape[0]] = a
        padded[i, a.shape[0]:] = a[-1]
    lengths = np.array([a.shape[0] for a in arrays], dtype=np.int64)
    return padded, lengths


def batched_subgoal(paths, waypoint, position, start_arc, lookahead=0.8):
    """paths [N, L, 2] float64 torch (padded); waypoint, position [N, 3]; start_arc [N].

    Returns (point [N, 3], arc [N]) equal to route_subgoals.subgoal row by row.
    """
    paths = paths.to(torch.float64)
    waypoint = waypoint.to(torch.float64)
    position = position.to(torch.float64)
    start_arc = start_arc.to(torch.float64)
    n = paths.shape[0]
    path = paths[..., :2]
    seg = path[:, 1:] - path[:, :-1]
    length = seg.norm(dim=-1)
    arcs = torch.cat([torch.zeros(n, 1, dtype=torch.float64, device=paths.device),
                      length.cumsum(1)], 1)
    total = arcs[:, -1]

    # project_forward
    s = torch.minimum(torch.clamp_min(start_arc, 0.0), total)
    valid = (length > 0) & (arcs[:, 1:] >= s[:, None])
    safe = torch.where(length > 0, length, torch.ones_like(length))
    xy = position[:, :2][:, None]
    fraction = ((xy - path[:, :-1]) * seg).sum(-1) / safe ** 2
    fraction = torch.minimum(
        torch.tensor(1.0, dtype=torch.float64, device=paths.device),
        torch.maximum(fraction, torch.maximum((s[:, None] - arcs[:, :-1]) / safe,
                                              torch.zeros_like(fraction))))
    distance = (path[:, :-1] + fraction[..., None] * seg - xy).norm(dim=-1)
    distance = torch.where(valid, distance, torch.full_like(distance, float("inf")))
    j = distance.argmin(1)
    gather = j[:, None]
    arc = torch.where(
        torch.isinf(distance.min(1).values),
        s,
        arcs[:, :-1].gather(1, gather).squeeze(1)
        + fraction.gather(1, gather).squeeze(1) * length.gather(1, gather).squeeze(1))

    # point_at
    t = torch.minimum(torch.clamp_min(arc + lookahead, 0.0), total)
    hit = (length > 0) & (t[:, None] <= arcs[:, 1:])
    k = hit.int().argmax(1)
    none = ~hit.any(1)
    kg = k[:, None, None].expand(n, 1, 2)
    lam = ((t - arcs[:, :-1].gather(1, k[:, None]).squeeze(1))
           / safe.gather(1, k[:, None]).squeeze(1))
    xy_point = (path.gather(1, kg) + lam[:, None, None] * seg.gather(1, kg)).squeeze(1)
    xy_point = torch.where(none[:, None], path[:, -1], xy_point)

    # subgoal
    point = torch.where((arc + lookahead >= total)[:, None], waypoint,
                        torch.cat([xy_point, waypoint[:, 2:3]], 1))
    return point, arc
