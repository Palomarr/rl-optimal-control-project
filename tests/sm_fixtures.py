"""Shared fixtures for the SuperMimic tests (phase 12r Part 2). Written by Claude; delegates never edit this file."""

import torch

from dreamnav.gpusim.geometry import room_boxes
from dreamnav.gpusim.layout_pool import MAX_BOXES, LayoutPool

_W = 2.0
_BOX_C = (0.0, 1.5, 1.0)
_BOX_H = (0.2, 0.2, 1.0)
_ROUTES = (
    ((-3.0, 0.0, 1.0), ((-1.0, 0.0, 1.0), (1.0, 0.0, 1.0), (3.0, 0.0, 1.0))),    # 6 m = 8 bins of 0.8 m
    ((-1.5, 0.0, 1.0), ((-0.5, 0.0, 1.0), (0.5, 0.0, 1.0), (1.5, 0.0, 1.0))),    # 3 m = 4 bins of 0.8 m
)


def _pool(n_layouts):
    """A LayoutPool literal: room boxes + one box, straight 2-point path per leg (start->g0, g0->g1, g1->g2)."""
    P = n_layouts
    rc, rh = room_boxes(torch.full((P,), _W, dtype=torch.float64))
    box_c = torch.zeros(P, MAX_BOXES, 3, dtype=torch.float64)
    box_h = torch.zeros(P, MAX_BOXES, 3, dtype=torch.float64)
    box_mask = torch.zeros(P, MAX_BOXES, dtype=torch.bool)
    box_c[:, :6], box_h[:, :6] = rc, rh
    box_c[:, 6] = torch.tensor(_BOX_C, dtype=torch.float64)
    box_h[:, 6] = torch.tensor(_BOX_H, dtype=torch.float64)
    box_mask[:, :7] = True
    start = torch.tensor([_ROUTES[i][0] for i in range(P)], dtype=torch.float64)
    goals = torch.tensor([_ROUTES[i][1] for i in range(P)], dtype=torch.float64)
    points = torch.cat([start[:, None], goals], dim=1)                      # [P, 4, 3]
    paths = torch.stack([points[:, :3, :2], points[:, 1:, :2]], dim=2)     # [P, 3 legs, 2 points, xy]
    return LayoutPool(ids=torch.arange(P, dtype=torch.int64), W=torch.full((P,), _W, dtype=torch.float64),
                      start=start, goals=goals, box_c=box_c, box_h=box_h, box_mask=box_mask,
                      paths=paths.contiguous(), path_len=torch.full((P, 3), 2, dtype=torch.int64))


def tiny_pool():
    return _pool(1)


def two_route_pool():
    return _pool(2)


def row_from_sim(sim, action=None, terminated=None, truncated=None):
    """A replay row (T4 FIELDS, cpu) from a GpuSim; action defaults to zeros, the done flags to False."""
    from dreamnav.supermimic.rep import full_from_sim

    n = sim.n
    false = torch.zeros(n, dtype=torch.bool)
    return {
        "full": full_from_sim(sim).cpu(),
        "action": torch.zeros(n, 4, dtype=torch.float32) if action is None else action.detach().cpu().float(),
        "prev_action": sim.previous_action.detach().cpu().float().clone(),
        "layout_index": sim.layout_index.detach().cpu().clone(),
        "goal_index": sim.goal_index.detach().cpu().clone(),
        "tracker_leg": sim.tracker_leg.detach().cpu().clone(),
        "tracker_arc": sim.tracker_arc.detach().cpu().double().clone(),
        "terminated": false.clone() if terminated is None else terminated.detach().cpu().bool(),
        "truncated": false.clone() if truncated is None else truncated.detach().cpu().bool(),
    }
