# Phase 01 — Simulation data generation (plan, rev 2)

Implements `spec.md` rev 2. Branch `phase/data-generation`. Rev 2 folds in the adversarial plan
review, which prototyped T1–T4 in a scratch copy: no stated test was unpassable, but several wrong
diffs passed everything; the tests below are tightened accordingly (see "Review fold-in" at the end).

All commands run in WSL:

```bash
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
PY=~/venvs/dreamnav/bin/python ; DN=~/venvs/dreamnav/bin/dreamnav
$PY -m pytest -q -p no:cacheprovider
```

## Status (update after every task; never re-derive from `git log`)

| Task | Owner | State | Commit |
|---|---|---|---|
| T0 goldens + compare script | Claude | done (3 proofs pass; sparse golden reproduces) | "Add spec, plan and golden compare script" |
| T1 `layouts.py` | Qwen | done (9 tests; 13 ms/layout; 0 RuntimeError in 1000 ids). First diff used Chebyshev inflation in `occupancy` and passed all 8 planned tests; added `test_occupancy_inflates_by_euclidean_distance`, re-delegated once, fixed | 614856c, 8d88d64, "Use Euclidean inflation in occupancy" |
| T2 env integration | Qwen | done (33 tests; hover smoke exit 0; G1 identical ×3; G1 fails on a planted `rng.random()` for sparse and dense — the empty golden draws no layout randomness and cannot detect it). Qwen's diff accepted first time. The plan's `test_out_of_bounds_follows_room_width` was unpassable (the wall body stops the drone 2 cm before the bounds line); rewritten by Claude to disable drone collisions and place the drone, proven to fail on the literal `2.96`. Smoke must pass `--output /tmp/...`: the default overwrites tracked `runs/demo/*` | "Add challenge scenario to the environment" |
| T3 `PathPilot` | Qwen | done (40 tests; add-only diff, `guided_action` untouched; accepted first time). Tests written by Claude as literal code (`tests/test_pilot.py`), with 0.06 m path spacing so the look-ahead never lands on a path point | 4f68265, "Add PathPilot" |
| T4 collector metadata | Qwen | done (49 tests; diff confined to `collect`, no rng call added or moved; accepted first time; G1 identical ×3). Tests written by Claude in `tests/test_collect_metadata.py` (9), not `test_learning.py` | 46a65ee, "Add collector metadata" |
| T5 `check-data` | Qwen | done (75 tests; G2 = `tests/test_check.py`, 26 tests written by Claude; diff = new `check.py` + 3 additions in `cli.py`, accepted first time; 18 mutants of `check.py`/`cli.py` run on a scratch copy, 0 survive). Decided in the tests: `check_split` takes the split's own directory; a missing split gets no `splits` entry; episodes without `pilot` count as `"unknown"` and as piloted | 373c753, "Add check-data" |
| T6 measure, tune once, collect | Claude | done (P2 failed at A* 88/100; one tuning pass: `INFLATE` 0.25 → 0.30, then 97/100; P1–P7 pass; both datasets collected at 9a8354d, `check-data` 0 failures; G1 identical ×3 on final code; smoke 6–8 run). See `results.md` | 9a8354d, "Add phase 01 datasets and results" |
| T7 docs | Claude | done (README Train section, RESULTS.md paragraph; merged to local `main`, not pushed) | "Document phase 01 data generation" |

Executor rules for T1–T5: touch only the files a task lists; do not edit an existing test or an
assertion given here; do not change `guided_action`; do not reorder or add any `rng.` call in the
non-challenge path of `DreamNavEnv.reset` or in `collect`. Qwen writes code and tests; Claude runs
every test and guard in WSL and reviews every diff. Nothing mutable lives in the mount before T6
(goldens are in `~/dreamnav-golden`, datasets do not exist yet), so there is nothing to park.

Drop order if time runs out (last first): T7 README section → smoke item 7 (demo video) → smoke
item 6 (figure). Nothing else is droppable.

---

## T0 — Goldens and compare script (Claude)

1. At `dcd1e03` code (before any change), collect into `~/dreamnav-golden/`:
   `dense-val-3000` (`--scenario dense --split val --transitions 3000`) and `empty-val-3000`.
   `sparse-val-20000` already exists.
2. Write `scripts/compare_episodes.py A B`: for each `episode-*.npz` name in A, require the file in B
   and `np.array_equal` on every key **present in A**; require equal file counts; exit 1 with the
   first difference.
3. Prove it: A vs A passes; A vs a copy with one float changed fails; A vs a copy missing one file fails.

Accept: the three proofs behave as stated. Commit `Add spec, plan and golden compare script`.

## T1 — Challenge layout generator (riskiest: everything else rides on it)

New file `dreamnav/layouts.py`, pure NumPy + `heapq`, **no pybullet import**. New `tests/test_layouts.py`.

### Interfaces

```python
ROOM_X = 4.0      # x half-extent
CEILING = 3.0
CELL = 0.05
INFLATE = 0.25
GOAL_X = (-1.1, 1.05, 3.2)

def box_distance_xy(point_xy, center, half) -> float
    # distance from a 2-D point to the box's xy rectangle surface; 0.0 if inside.

def occupancy(room, boxes) -> np.ndarray        # bool, shape (160, ceil(2*W/CELL))
    # cell (i, j) centre = (-ROOM_X + (i+.5)*CELL, -W + (j+.5)*CELL), W = room[1].
    # True if the centre is within INFLATE of any box rectangle, or
    # abs(x) > ROOM_X - INFLATE, or abs(y) > W - INFLATE.

def cell_of(room, xy) -> tuple[int, int]        # floor((x+ROOM_X)/CELL), floor((y+W)/CELL), clipped into the grid

def astar(grid, start, goal) -> list[tuple[int, int]] | None
    # 8-connected; a diagonal move (di, dj) is allowed only if (i+di, j) and (i, j+dj) are both free.
    # Step cost 1 or sqrt(2); octile heuristic. Returns cells from start to goal inclusive, or None.
    # Returns None if start or goal is occupied.

def challenge_layout(layout_id: int) -> dict
```

`challenge_layout` returns exactly these keys:

| key | value |
|---|---|
| `room` | `np.array([ROOM_X, W, CEILING])`, float64 |
| `start` | shape (3,) |
| `goals` | shape (3, 3) |
| `boxes` | list of `(center (3,), half (3,))` float64 arrays, in generation order: for each leg in order its two gate pieces (low-y piece first) or its one blocker or nothing; then the 4 clutter boxes |
| `gates` | float64 array shape (k, 3): `[x, gap_centre_y, gap_width]`, k in 0..3 |
| `leg_kinds` | list of 3 strings, each `"gate"`, `"blocker"` or `"open"` |
| `paths` | list of 3 float64 arrays shape (m, 2): leg start xy, then the A* cell centres, then leg goal xy |

Generation, all from `rng = np.random.default_rng(layout_id)`, inside `for _ in range(50)`; any
"redraw" below means `continue`; after 50 failures `raise RuntimeError`:

1. `W = rng.uniform(2.0, 3.0)`.
2. `start = [U(-3.5, -3.0), U(-(W-.6), W-.6), U(.9, 1.5)]`.
3. For each `x` in `GOAL_X`: goal `[x, U(-(W-.6), W-.6), U(.9, 1.6)]`.
4. Route points `P0=start, P1..P3=goals`. For each leg `(a, b)` in order:
   - `u = rng.random()`. If `u < 0.5` → gate:
     `gx = U(a.x + .5, b.x - .5)`; `g = U(.7, 1.0)`; `yc` = y of the straight leg at `gx`;
     up to 100 tries of `c = U(-(W - g/2 - .2), W - g/2 - .2)` until `abs(c - yc) >= g/2 + .3`
     (none found → redraw). Two wall pieces, each `half = [.06, len/2, 1.5]`, centre z 1.5:
     one spanning y from `-W` to `c - g/2`, one from `c + g/2` to `W`. Append `[gx, c, g]` to gates.
   - else `v = rng.random()`; if `v < 0.6` → blocker: centre `[(a.x+b.x)/2, (a.y+b.y)/2, 1.5]`,
     `half = [U(.15, .4), U(.2, .5), 1.5]`.
   - else open.
5. Clutter: until 4 placed, at most 200 attempts (else redraw):
   `half = rng.uniform([.15, .2, .35], [.4, .5, 1.1])`, `centre = [U(-2.7, 2.7), U(-(W-.7), W-.7), half[2]]`;
   reject if `box_distance_xy` to the start or any goal is `< .45`.
6. `grid = occupancy(room, boxes)`; for each leg `astar(grid, cell_of(a), cell_of(b))`; any `None` → redraw.

### Tests (`tests/test_layouts.py`) — write these first, see them fail

```python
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

def test_leg_kind_mix():
    kinds = [k for i in range(300) for k in challenge_layout(i)["leg_kinds"]]
    assert kinds.count("gate") > 300 and kinds.count("blocker") > 150 and kinds.count("open") > 60
```

`occupancy` must be vectorised with NumPy broadcasting (no Python loop over cells).

Accept: these 8 tests pass; the existing 16 still pass; `layouts.py` does not import pybullet; mean
`challenge_layout` time over `IDS` is under 60 ms (Claude measures; the prototype took 32 ms).

## T2 — Environment integration

Files: `dreamnav/config.py`, `dreamnav/cli.py`, `dreamnav/env.py`, new `tests/test_challenge_env.py`.

1. `config.py::EnvConfig.__post_init__`: scenario set becomes `{"empty", "sparse", "dense", "challenge"}`;
   add `if self.scenario == "challenge" and self.waypoints != 3: raise ValueError("challenge needs 3 waypoints.")`.
2. `cli.py::environment_args`: `choices=["empty", "sparse", "dense", "challenge"]`.
3. `env.py::DreamNavEnv.reset`:
   - Keep the existing lines that set `self.start`, `self.goals` (including the jitter draw) for
     non-challenge, unchanged and in the same order, and set
     `self.room = np.array([4.0, 3.0, 3.0])`, `self.gates = np.zeros((0, 3))`, `self.paths = None`.
   - For `"challenge"`: `layout = challenge_layout(self.layout_id)`; take `room, start, goals, gates,
     paths` from it (copies); do not create `rng` draws for goals.
   - In the `else:` branch that calls `self.aviary.reset(seed=seed)`, insert **before** that call:
     `self.aviary.INIT_XYZS = self.start[None].copy()`.
   - Walls/ceiling/floor use `W = float(self.room[1])` wherever the literal `3` is a y half-extent or
     y position: `([0, -W, 1.5], [4, .06, 1.5]), ([0, W, 1.5], [4, .06, 1.5]), ([-4, 0, 1.5], [.06, W, 1.5]),
     ([4, 0, 1.5], [.06, W, 1.5]), ([0, 0, 3], [4, W, .06])`, floor `[4, W, .03]`. Body creation order
     stays: walls, ceiling, floor, obstacles, goal markers.
   - Obstacles: the count dict `{"empty": 0, "sparse": 6, "dense": 12}` has no `"challenge"` entry and
     would raise `KeyError`; use `count = 0` for challenge so the sampling loop does not run, then
     create each layout box in order with `self._box(center, half, [.24, .34, .44, 1])`, appending
     `(center.copy(), half.copy())` to `self.obstacles`. For other scenarios the loop is untouched.
4. `env.py::DreamNavEnv.step`: `abs(pos[1]) > 2.96` becomes `abs(pos[1]) > self.room[1] - .04`.
5. `env.py::DreamNavEnv.render`: the boundary polyline uses `±self.room[1]` for y.

Tests (`tests/test_challenge_env.py`):

```python
import numpy as np, pybullet as p, pytest
from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv
from dreamnav.layouts import box_distance_xy, challenge_layout

CFG = EnvConfig(scenario="challenge")

def test_challenge_needs_three_waypoints():
    with pytest.raises(ValueError):
        EnvConfig(scenario="challenge", waypoints=2)

def test_reused_env_spawns_at_each_layout_start():          # G3
    env = DreamNavEnv(CFG)
    try:
        for seed in (1_000_003, 1_000_004, 1_000_005):
            _, info = env.reset(seed=seed)
            assert np.allclose(info["position"], challenge_layout(seed)["start"], atol=1e-6)
            assert np.allclose(env.start, challenge_layout(seed)["start"])
    finally:
        env.close()

def test_reused_env_matches_fresh_env():                    # G3
    a, b = DreamNavEnv(CFG), DreamNavEnv(CFG)
    try:
        a.reset(seed=1_000_001)
        obs_a, _ = a.reset(seed=1_000_002); obs_b, _ = b.reset(seed=1_000_002)
        assert np.array_equal(obs_a, obs_b)
        for _ in range(5):
            step_a = a.step(np.array([.5, 0, 0, 0], np.float32)); step_b = b.step(np.array([.5, 0, 0, 0], np.float32))
            assert np.array_equal(step_a[0], step_b[0])
    finally:
        a.close(); b.close()

def test_hover_at_start_is_collision_free():
    env = DreamNavEnv(CFG)
    try:
        for seed in range(1_000_000, 1_000_010):
            env.reset(seed=seed)
            assert env.gates.shape[1] == 3 and len(env.paths) == 3
            for _ in range(10):
                _, _, terminated, _, info = env.step(np.zeros(4, np.float32))
                assert not terminated and not info["collision"]
    finally:
        env.close()

def test_layout_boxes_exist_in_the_simulator():
    env = DreamNavEnv(CFG)
    try:
        seed = next(s for s in range(1_000_000, 1_000_200) if len(challenge_layout(s)["gates"]))
        L = challenge_layout(seed); env.reset(seed=seed)
        assert len(env.obstacles) == len(L["boxes"])
        assert all(np.array_equal(c, lc) and np.array_equal(h, lh) for (c, h), (lc, lh) in zip(env.obstacles, L["boxes"]))
        gx, c, g = L["gates"][0]; y = c + g / 2 + .1
        hit = p.rayTest([gx - .5, y, 2.9], [gx + .5, y, 2.9], physicsClientId=env.client)[0]
        assert hit[0] >= 0 and abs(hit[3][0] - (gx - .06)) < 1e-3        # the wall piece is a real body
    finally:
        env.close()

def narrow_seed():
    # A narrow room whose start has a clear lateral run to the nearer side wall.
    for s in range(1_000_000, 1_000_400):
        L = challenge_layout(s); W = L["room"][1]; x, y = L["start"][:2]; sign = 1 if y >= 0 else -1
        ys = np.arange(y, sign * W, sign * .05)
        if W < 2.3 and all(box_distance_xy((x, yy), c, h) > .35 for yy in ys for c, h in L["boxes"]):
            return s, sign
    raise AssertionError("no narrow seed")

def test_side_wall_body_follows_room_width():
    env = DreamNavEnv(CFG)
    try:
        seed, _ = narrow_seed(); env.reset(seed=seed); W = env.room[1]
        hit = p.rayTest([-3.8, 0, 2.9], [-3.8, 4, 2.9], physicsClientId=env.client)[0]
        assert abs(hit[3][1] - (W - .06)) < 1e-3
    finally:
        env.close()

def test_out_of_bounds_follows_room_width(monkeypatch):
    env = DreamNavEnv(CFG)
    try:
        seed, sign = narrow_seed(); env.reset(seed=seed); W = env.room[1]
        monkeypatch.setattr(p, "getContactPoints", lambda **kwargs: ())    # isolate the bounds test
        for _ in range(100):
            _, _, terminated, _, info = env.step(np.array([0, sign, 0, 0], np.float32))
            if terminated:
                break
        assert info["collision"] and W - .04 < abs(info["position"][1]) < W - .04 + .1
    finally:
        env.close()

def test_sparse_room_attributes_unchanged():
    env = DreamNavEnv(EnvConfig())
    try:
        env.reset(seed=3)
        assert np.array_equal(env.room, [4.0, 3.0, 3.0]) and env.gates.shape == (0, 3) and env.paths is None
        assert np.allclose(env.start, [-3.35, 0, 1.2]) and len(env.obstacles) == 6
    finally:
        env.close()
```

In-task live smoke (its own acceptance criterion, run by Claude): `$DN demo --scenario challenge
--controller hover --video /tmp/t2.mp4 --max-steps 30` exits 0 and writes a non-empty file.

Accept: tests above pass; all earlier tests pass; live smoke passes; **G1** (Claude):
`compare_episodes.py` passes for sparse-val-20000, dense-val-3000, empty-val-3000 re-collected with this
commit. Claude then proves G1 can fail by adding one `rng.random()` to the sparse path in a scratch
copy of the working tree (never the shared tree) and seeing the compare fail.

## T3 — `PathPilot`

Files: `dreamnav/data.py` (add only; `guided_action` untouched), new `tests/test_pilot.py`.

```python
LOOKAHEAD = 0.4
WINDOW = 20

def repel_and_command(velocity, obs, config) -> np.ndarray
    # velocity: world-frame (3,). First `velocity = np.array(velocity, dtype=float)` (never mutate the
    # argument), then repeat every statement of guided_action that comes after its `if norm > .6:`
    # block (rotation from obs[35:38], rays, weight, velocity -= .35 * ..., command, the final
    # clip/normalise return). Returns the (4,) float32 action with yaw 0.

class PathPilot:
    def __init__(self, env): self.env = env; self.leg = -1; self.index = 0
    def action(self, obs) -> np.ndarray
```

`PathPilot.action`:
1. `leg = env.goal_index`; if `leg != self.leg`: `self.leg = leg; self.index = 0`.
2. `path = env.paths[leg]`; `pos = env._state()[:3]`; `goal = env.goals[leg]`.
3. Among indices `self.index .. min(self.index + WINDOW, len(path) - 1)`, set `self.index` to the one
   nearest to `pos[:2]`. The index never decreases.
4. Target = first path point at or after `self.index` whose arc length along the path from
   `path[self.index]` is `>= LOOKAHEAD`; if none, the last point.
5. `d = target - pos[:2]`; `speed = min(.6, .65 * np.linalg.norm(goal - pos))`;
   `velocity = np.r_[d / max(np.linalg.norm(d), 1e-6) * speed, np.clip(.65 * (goal[2] - pos[2]), -.4, .4)]`.
6. `return repel_and_command(velocity, obs, env.config)`.

Tests. Stub env for (a): attributes `paths`, `goals`, `goal_index`, `config=EnvConfig()` and
`_state()` returning a 20-vector whose first three entries are a settable position; the stub's z is
always 1.0 and every goal z is 1.0, so the z command is 0. `obs` has all 32 ranges 5.0 and zero
Euler angles. All comparisons use `np.allclose(atol=1e-3)`.

- (a1) Straight path `[[0,0],[.05,0],…,[2,0]]`, goal `[2,0,1]`, position `(0,0,1)`: action `[.75, 0, 0, 0]`.
- (a2) L-shaped path: `[[0,0],[.05,0],…,[.2,0]]` then `[.2,.05],…,[.2,2]`, goal `[.2,2,1]`, position
  `(0,0,1)`: the target is `(.2,.2)`, so action `[.5303, .5303, 0, 0]` (this fails if the look-ahead
  is the next point or the last point).
- (a3) Taper: straight path as (a1), position `(1.7,0,1)`: speed `.65·.3 = .195`, action `[.24375, 0, 0, 0]`.
- (a4) On the straight path, set positions x = 0, 0.5, 0.3 in turn: `pilot.index` after the third
  call is ≥ its value after the second. Then set `goal_index = 1` (stub has two paths): index is 0.
- (b) For 20 observations from `np.random.default_rng(0)` with ranges `U(.09, 1.5)`, Euler `U(-.5, .5)`
  and goal offset `U(-3, 3)`: `np.allclose(repel_and_command(v, obs, cfg), guided_action(obs, cfg), atol=1e-6)`
  where `v = .65 * obs[41:44]` rescaled to norm 0.6 if longer; and `v` is unchanged after the call.
- (c) Real env, seeds `1_000_000..1_000_004`, noise-free pilot, default `max_steps`: at least 3 of
  the 5 episodes end with `info["is_success"]`.

Accept: tests pass; `git diff` shows no change inside `guided_action`.

## T4 — Collector metadata (schema 2)

File: `dreamnav/data.py::collect`; extend `tests/test_learning.py` only by adding tests.

- After `exploratory = rng.random() < .35` (unchanged position): `pilot = PathPilot(env) if
  config.scenario == "challenge" else None`; the action line becomes
  `noise if exploratory else (pilot.action(obs) if pilot else guided_action(obs, config)) + .2 * noise`.
- `np.savez_compressed` gains: `pilot=np.array("random" if exploratory else ("astar" if pilot else "guided"))`,
  `room=env.room`, `start=env.start`, `obstacle_centers` and `obstacle_halves` (float64, shape (k, 3),
  `np.zeros((0, 3))` when empty), `gates=env.gates`.
- Manifest: `schema_version` 2; add `pilot` (`"astar-privileged"` for challenge, else `"guided-local"`),
  `success_episodes`, `timeout_episodes` (keep `collision_episodes`), `transitions_by_pilot` (dict).
  An episode is a success if its last `info["is_success"]`, a timeout if last `truncated`.

Tests: collect 1500 transitions sparse (`EnvConfig()`) and 1500 challenge
(`EnvConfig(scenario="challenge")`) into `tmp_path`, split `"train"`, seed 0, default `max_steps` (short
`max_steps` fixtures contain only timeouts and let hard-coded counts pass). Assert:
every new key exists with the stated shape; the set of `pilot` values equals `{"random","guided"}` for
sparse and `{"random","astar"}` for challenge; each manifest count equals a recount from the arrays
(collision: `collisions[-1]`; timeout: `truncated[-1]`; success: neither) and `success_episodes > 0`
for sparse; `transitions_by_pilot` equals a recount by each episode's `pilot`; `room`, `start`, `gates`
of each challenge episode equal `challenge_layout(int(layout_id))`; `read_episodes` loads both;
`EpisodeWindows(read_episodes(...))[0]` works.

Accept: tests pass; G1 re-run by Claude passes (pre-existing keys identical).

## T5 — `check-data`

New `dreamnav/check.py`, CLI subcommand in `cli.py`, new `tests/test_check.py`.

```python
def check_split(directory, split) -> tuple[list[str], dict]     # (failures, stats)
def check_data(data_dir) -> dict   # {"ok": bool, "failures": [...], "splits": {split: stats}}; writes <data_dir>/check.json
```

CLI wiring in `cli.py::_main` (its final `else:` runs the smoke, so an `elif` is mandatory): add the
subparser `check-data` with `--data` (default `data/flights`); add
`elif args.command == "check-data": from .check import check_data; result = check_data(args.data)`
before the final `else:`; `check_data` itself prints nothing; after the shared
`print(json.dumps(result, ...))` add `if args.command == "check-data" and not result["ok"]: return 1`.

Splits checked: `train`, `val`, `test`; a missing split directory is a failure. Works for schema 1
and 2: outcome counts are always recounted from arrays (collision `collisions[-1]`, timeout
`truncated[-1]`, success otherwise); `pilot`/`gates` are optional keys.

Checks per episode (failure string names file and check): the per-step keys `observations, actions,
next_observations, collisions, terminated, truncated, goal_changed, goal_progress, sensor_validity`
exist with equal length T ≥ 1; `observations`, `next_observations` are (T, 44), `actions` (T, 4);
`observations, next_observations, actions, goal_progress` all finite (do not test string keys);
`.09 - 1e-6 <= ranges <= lidar_range + 1e-6` in both observation arrays; `actions` in [-1, 1];
`observations[1:, :41] == next_observations[:-1, :41]` exactly; `observations[1:, 41:] ==
next_observations[:-1, 41:]` exactly on rows where `goal_changed[:-1]` is False; `collisions[:-1]`
all False; `terminated[-1] or truncated[-1]`, and neither True earlier; `layout_id` inside
`[SPLIT_OFFSET[split], SPLIT_OFFSET[split] + 1_000_000)` (`SPLIT_OFFSET` from `dreamnav.config`) and
unique within the split (failure string contains `"unique"`). Per split:
manifest `transitions` and `episodes` equal the files. Across splits: layout IDs disjoint.

Stats per split: episodes, transitions, success/collision/timeout counts, `transitions_by_pilot`,
`p10_min_range_piloted` (10th percentile of `observations[:, :32].min(1)` over episodes whose `pilot`
is not `"random"`; over all episodes when the key is absent; `None`, never NaN, when there are no
such transitions), `gate_episodes_piloted` and
`gate_crossing_piloted` (piloted episodes with ≥ 1 gate; of those, the number where some gate has
`positions[:, 0].min() < gx < positions[:, 0].max()`).

Tests: build a good 3-split dataset with `collect` (200 transitions each, `max_steps=60`), assert
`ok`. Then for each planted defect — NaN in an observation; a range of 5.5; `collisions[0] = True`
in a multi-step episode; `next_observations[0, 33] += 1`; a train episode copied into val; val
episode 0 copied to a new filename in val with the manifest's `episodes`/`transitions` bumped to match
(only the uniqueness check may fire: assert a failure contains `"unique"`); manifest
`transitions += 1` — rewrite one file, assert `ok is False` and that a failure string mentions the
right check. Each defect starts from a fresh copy of the good dataset. Also run `check_data` on a
schema-1 style copy (new per-episode keys and new manifest fields removed) and assert `ok`.

Accept: tests pass (G2); `$DN check-data --data /tmp/...` exits 0 on a good set and 1 on a bad one.

## T6 — Measure, tune once, collect (Claude; no delegation)

1. Full `pytest`; G1 on the final code.
2. `scripts/pilot_eval.py` (Claude writes): 100 challenge val layouts, noise-free, `guided_action`
   vs `PathPilot`; completion overall and by leg kind; mean `reset()` time. Record **P2, P7**.
3. If P2 fails, adjust §3.2–3.3 constants **once**, record old/new values and both measurements in
   `results.md`, re-run T1–T3 tests, commit. If it still fails, stop and report to the user.
4. Collect D-base → `data/flights-local`, D-challenge → `data/flights-challenge` (3 splits each);
   `check-data` on both. Record **P1, P3–P6** from `check.json` and the manifests.
5. Smoke items 6–8 of the spec (4-panel layout figure, demo video, 1-epoch `train-world` per dataset).
6. Write `docs/phases/01-data-generation/results.md`: every prediction with its measured value and
   pass/fail, stated as measured. Commit manifests and `check.json` (raw episodes stay ignored).

## T7 — Docs and merge (Claude)

README "Train" section: the two collection commands, `check-data`, the WSL note, and that the
challenge pilot is map-privileged. RESULTS.md: one "Data generation" paragraph linking `results.md`.
Merge `phase/data-generation` into local `main` (no push). Update the phase memory.

---

## Review fold-in (rev 1 → rev 2)

The reviewer built T1 literally and patched a scratch copy for T2–T4. Measured there, as a preview
only (T6 re-measures on the real code): 0 `RuntimeError` in 3,100 layout ids, mean 0.52 redraws;
32 ms per layout, 45 ms per challenge reset; fresh and reused envs bit-identical; `3.0 - .04 == 2.96`;
the T5 invariants hold on real sparse and challenge collections; noise-free on 40 val layouts the
A* pilot completed 36 and `guided_action` 8. Two things to expect in T6: the A* pilot sits exactly
on P2's 90% line, so the one tuning pass will probably be spent; and A* redraws shift the accepted
leg mix to about 42% gate / 34% blocker / 24% open, which `results.md` must state.

Folded: T2 obstacle-existence test (a diff creating no boxes passed rev 1); side-wall test split into
wall-body and bounds checks; T1 box-inventory test and 0.44 m clearance; T3 look-ahead, taper and
tolerance cases, success-based (c); T4/T5 fixtures with default `max_steps` and recounts; T5 key
list, `None` percentile, schema-1 path, same-split duplicate; CLI `elif` and exit code; challenge
obstacle count; `boxes` order; T1 timing bound.
