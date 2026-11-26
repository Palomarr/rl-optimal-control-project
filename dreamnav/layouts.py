"""Challenge layout generator for dreamnav.

Pure NumPy + heapq + math. No pybullet, no imports from dreamnav.
"""

import heapq
import math

import numpy as np

ROOM_X = 4.0      # x half-extent
CEILING = 3.0
CELL = 0.05
INFLATE = 0.25
GOAL_X = (-1.1, 1.05, 3.2)

_SQRT2 = math.sqrt(2.0)


def box_distance_xy(point_xy, center, half) -> float:
    """Distance from a 2-D point to the box's xy rectangle surface; 0.0 if inside."""
    dx = max(abs(point_xy[0] - center[0]) - half[0], 0.0)
    dy = max(abs(point_xy[1] - center[1]) - half[1], 0.0)
    return math.hypot(dx, dy)


def occupancy(room, boxes) -> np.ndarray:
    """Boolean occupancy grid, shape (160, ceil(2*W/CELL)), x-major (i, j)."""
    W = room[1]
    nx = int(round(2.0 * ROOM_X / CELL))
    ny = int(np.ceil(2.0 * W / CELL))
    xi = -ROOM_X + (np.arange(nx) + 0.5) * CELL
    yj = -W + (np.arange(ny) + 0.5) * CELL
    X, Y = np.meshgrid(xi, yj, indexing="ij")
    occ = (np.abs(X) > ROOM_X - INFLATE) | (np.abs(Y) > W - INFLATE)
    for center, half in boxes:
        d = np.maximum(np.maximum(np.abs(X - center[0]) - half[0],
                                  np.abs(Y - center[1]) - half[1]), 0.0)
        occ |= d < INFLATE
    return occ


def cell_of(room, xy) -> tuple[int, int]:
    """Grid cell (i, j) of an (x, y) point, clipped into the grid."""
    W = room[1]
    nx = int(round(2.0 * ROOM_X / CELL))
    ny = int(np.ceil(2.0 * W / CELL))
    i = int(math.floor((xy[0] + ROOM_X) / CELL))
    j = int(math.floor((xy[1] + W) / CELL))
    i = max(0, min(nx - 1, i))
    j = max(0, min(ny - 1, j))
    return (i, j)


def _cell_center(room, ij):
    W = room[1]
    return (-ROOM_X + (ij[0] + 0.5) * CELL, -W + (ij[1] + 0.5) * CELL)


def astar(grid, start, goal) -> list[tuple[int, int]] | None:
    """8-connected A* over an occupied (bool) grid. None if blocked or unreachable."""
    hgt, wid = grid.shape
    if not (0 <= start[0] < hgt and 0 <= start[1] < wid):
        return None
    if not (0 <= goal[0] < hgt and 0 <= goal[1] < wid):
        return None
    if grid[start] or grid[goal]:
        return None

    gi, gj = goal

    def heuristic(i, j):
        di, dj = abs(i - gi), abs(j - gj)
        return max(di, dj) + (_SQRT2 - 1.0) * min(di, dj)

    counter = 0
    open_heap = [(heuristic(*start), counter, start)]
    gscore = {start: 0.0}
    came = {}
    closed = set()

    while open_heap:
        _, _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            path.reverse()
            return path
        closed.add(cur)
        ci, cj = cur
        cg = gscore[cur]
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ni, nj = ci + di, cj + dj
                if not (0 <= ni < hgt and 0 <= nj < wid):
                    continue
                if grid[ni, nj]:
                    continue
                if di != 0 and dj != 0:
                    # diagonal: no corner cutting
                    if grid[ci + di, cj] or grid[ci, cj + dj]:
                        continue
                step = _SQRT2 if (di != 0 and dj != 0) else 1.0
                ng = cg + step
                if ng < gscore.get((ni, nj), math.inf):
                    gscore[(ni, nj)] = ng
                    came[(ni, nj)] = cur
                    counter += 1
                    heapq.heappush(open_heap, (ng + heuristic(ni, nj), counter, (ni, nj)))
    return None


def challenge_layout(layout_id: int) -> dict:
    rng = np.random.default_rng(layout_id)
    for _ in range(50):
        W = rng.uniform(2.0, 3.0)
        start = np.array([rng.uniform(-3.5, -3.0),
                          rng.uniform(-(W - 0.6), W - 0.6),
                          rng.uniform(0.9, 1.5)], dtype=np.float64)
        goals = np.array([[x,
                           rng.uniform(-(W - 0.6), W - 0.6),
                           rng.uniform(0.9, 1.6)] for x in GOAL_X], dtype=np.float64)
        route = np.vstack([start, goals])

        boxes = []
        gates = []
        leg_kinds = []
        ok = True
        for a, b in zip(route[:-1], route[1:]):
            u = rng.random()
            if u < 0.5:
                gx = rng.uniform(a[0] + 0.5, b[0] - 0.5)
                g = rng.uniform(0.7, 1.0)
                yc = a[1] + (b[1] - a[1]) * (gx - a[0]) / (b[0] - a[0])
                c = None
                for _ in range(100):
                    cand = rng.uniform(-(W - g / 2 - 0.2), W - g / 2 - 0.2)
                    if abs(cand - yc) >= g / 2 + 0.3:
                        c = cand
                        break
                if c is None:
                    ok = False
                    break
                # two wall pieces, low-y piece first
                y1_lo, y1_hi = -W, c - g / 2
                y2_lo, y2_hi = c + g / 2, W
                boxes.append((np.array([gx, (y1_lo + y1_hi) / 2.0, 1.5]),
                              np.array([0.06, (y1_hi - y1_lo) / 2.0, 1.5])))
                boxes.append((np.array([gx, (y2_lo + y2_hi) / 2.0, 1.5]),
                              np.array([0.06, (y2_hi - y2_lo) / 2.0, 1.5])))
                gates.append([gx, c, g])
                leg_kinds.append("gate")
            else:
                v = rng.random()
                if v < 0.6:
                    boxes.append((np.array([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, 1.5]),
                                  np.array([rng.uniform(0.15, 0.4),
                                            rng.uniform(0.2, 0.5),
                                            1.5])))
                    leg_kinds.append("blocker")
                else:
                    leg_kinds.append("open")
        if not ok:
            continue

        placed = 0
        attempts = 0
        while placed < 4:
            attempts += 1
            if attempts > 200:
                ok = False
                break
            half = rng.uniform([0.15, 0.2, 0.35], [0.4, 0.5, 1.1])
            center = np.array([rng.uniform(-2.7, 2.7),
                               rng.uniform(-(W - 0.7), W - 0.7),
                               half[2]], dtype=np.float64)
            if any(box_distance_xy(p[:2], center, half) < 0.45
                   for p in np.vstack([start, goals])):
                continue
            boxes.append((center, half))
            placed += 1
        if not ok:
            continue

        room = np.array([ROOM_X, W, CEILING], dtype=np.float64)
        grid = occupancy(room, boxes)
        paths = []
        for a, b in zip(route[:-1], route[1:]):
            p = astar(grid, cell_of(room, a[:2]), cell_of(room, b[:2]))
            if p is None:
                ok = False
                break
            pts = [a[:2]] + [np.array(_cell_center(room, ij)) for ij in p] + [b[:2]]
            paths.append(np.asarray(pts, dtype=np.float64))
        if not ok:
            continue

        return {
            "room": room,
            "start": start,
            "goals": goals,
            "boxes": boxes,
            "gates": np.asarray(gates, dtype=np.float64).reshape(-1, 3),
            "leg_kinds": leg_kinds,
            "paths": paths,
        }
    raise RuntimeError(f"challenge_layout({layout_id}) failed after 50 attempts")
