import numpy as np
from dreamnav.layouts import (astar, box_distance_xy, cell_of, challenge_layout, occupancy,
                              CELL, INFLATE, ROOM_X)

IDS = list(range(1_000_000, 1_000_060))

def test_same_id_gives_identical_layout():
    a, b = challenge_layout(7), challenge_layout(7)
    assert np.array_equal(a["start"], b["start"]) and np.array_equal(a["goals"], b["goals"])
    assert np.array_equal(a["gates"], b["gates"]) and len(a["boxes"]) == len(b["boxes"])
    assert all(np.array_equal(p, q) for p, q in zip(a["paths"], b["paths"]))
    assert not np.array_equal(a["start"], challenge_layout(8)["start"])

def test_ranges_and_shapes():
    for i in IDS:
        L = challenge_layout(i); W = L["room"][1]
        assert L["room"][0] == ROOM_X and 2.0 <= W <= 3.0 and L["room"][2] == 3.0
        assert -3.5 <= L["start"][0] <= -3.0 and abs(L["start"][1]) <= W - .6 and .9 <= L["start"][2] <= 1.5
        assert L["goals"].shape == (3, 3) and np.allclose(L["goals"][:, 0], [-1.1, 1.05, 3.2])
        assert (np.abs(L["goals"][:, 1]) <= W - .6).all() and (L["goals"][:, 2] >= .9).all() and (L["goals"][:, 2] <= 1.6).all()
        assert L["gates"].shape == (L["leg_kinds"].count("gate"), 3) and len(L["paths"]) == 3

def test_gate_geometry():
    seen = 0
    for i in IDS:
        L = challenge_layout(i); W = L["room"][1]; route = np.vstack([L["start"], L["goals"]])
        gates = iter(L["gates"])
        for kind, a, b in zip(L["leg_kinds"], route[:-1], route[1:]):
            if kind != "gate":
                continue
            gx, c, g = next(gates); seen += 1
            assert a[0] + .5 <= gx <= b[0] - .5 and .7 <= g <= 1.0
            yc = a[1] + (b[1] - a[1]) * (gx - a[0]) / (b[0] - a[0])
            assert abs(c - yc) >= g / 2 + .3 - 1e-9 and abs(c) <= W - g / 2 - .2 + 1e-9
            grid = occupancy(L["room"], L["boxes"])
            column = grid[cell_of(L["room"], (gx, 0))[0]]
            free = np.flatnonzero(~column) * CELL - W + CELL / 2
            assert len(free) and (np.abs(free - c) <= g / 2).all()      # the only free cells are in the gap
    assert seen >= 40

def test_paths_are_free_connected_and_anchor_the_legs():
    for i in IDS:
        L = challenge_layout(i); grid = occupancy(L["room"], L["boxes"])
        route = np.vstack([L["start"], L["goals"]])
        for path, a, b in zip(L["paths"], route[:-1], route[1:]):
            assert np.allclose(path[0], a[:2]) and np.allclose(path[-1], b[:2])
            cells = [cell_of(L["room"], xy) for xy in path[1:-1]]
            assert not any(grid[c] for c in cells)
            steps = np.abs(np.diff(np.array(cells), axis=0))
            assert steps.max() <= 1 and (steps.sum(axis=1) >= 1).all()

def test_start_and_goals_clear_of_boxes():
    for i in IDS:
        L = challenge_layout(i)
        for point in np.vstack([L["start"], L["goals"]]):
            assert min(box_distance_xy(point[:2], c, h) for c, h in L["boxes"]) >= .44 - 1e-9

def test_box_inventory():
    for i in IDS:
        L = challenge_layout(i); W = L["room"][1]; route = np.vstack([L["start"], L["goals"]])
        boxes = list(L["boxes"]); gates = iter(L["gates"])
        assert len(boxes) == 2 * len(L["gates"]) + L["leg_kinds"].count("blocker") + 4
        for kind, a, b in zip(L["leg_kinds"], route[:-1], route[1:]):
            if kind == "gate":
                gx, c, g = next(gates); (c1, h1), (c2, h2) = boxes.pop(0), boxes.pop(0)
                assert np.allclose([c1[0], c2[0]], gx) and np.allclose([h1[0], h2[0]], .06)
                assert np.allclose([c1[2], h1[2], c2[2], h2[2]], 1.5)
                assert np.isclose(c1[1] - h1[1], -W) and np.isclose(c1[1] + h1[1], c - g / 2)
                assert np.isclose(c2[1] - h2[1], c + g / 2) and np.isclose(c2[1] + h2[1], W)
            elif kind == "blocker":
                center, half = boxes.pop(0)
                assert np.allclose(center, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 1.5])
                assert .15 <= half[0] <= .4 and .2 <= half[1] <= .5 and half[2] == 1.5
        assert len(boxes) == 4
        for center, half in boxes:
            assert center[2] == half[2] and .35 <= half[2] <= 1.1
            assert abs(center[0]) <= 2.7 and abs(center[1]) <= W - .7
            assert min(box_distance_xy(q[:2], center, half) for q in route) >= .45

def test_astar_refuses_corner_cutting_and_blocked_goals():
    grid = np.zeros((4, 4), bool); grid[1, 0] = grid[0, 1] = True
    assert astar(grid, (0, 0), (3, 3)) is None            # diagonal squeeze is not allowed
    grid = np.zeros((4, 4), bool); grid[1, 0] = True
    path = astar(grid, (0, 0), (2, 0))
    assert path[0] == (0, 0) and path[-1] == (2, 0) and (1, 1) not in path[:2] and (1, 0) not in path
    grid = np.zeros((3, 3), bool); grid[2, 2] = True
    assert astar(grid, (0, 0), (2, 2)) is None

def test_occupancy_inflates_by_euclidean_distance():
    room = np.array([ROOM_X, 3.0, 3.0])
    grid = occupancy(room, [(np.array([0.0, 0.0, 1.5]), np.array([.5, .5, 1.5]))])
    assert grid[cell_of(room, (.63, .63))]            # cell centre 0.18 m from the corner
    assert not grid[cell_of(room, (.71, .71))]        # 0.225 m on each axis, 0.32 m from the corner
    assert grid[cell_of(room, (.79, 0))] and not grid[cell_of(room, (.84, 0))]   # 0.275 m and 0.325 m from the face

def test_leg_kind_mix():
    kinds = [k for i in range(300) for k in challenge_layout(i)["leg_kinds"]]
    assert kinds.count("gate") > 300 and kinds.count("blocker") > 150 and kinds.count("open") > 60
