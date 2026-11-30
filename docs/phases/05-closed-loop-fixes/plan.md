# Phase 05 — closed-loop collision fixes: task plan (rev 2)

Implements `spec.md` rev 2 (approved 2026-11-29, HEAD `ea59923`). Branch `yikai-closed-loop-fixes`; push
every commit to the fork remote `yikai` (never `origin`). Nothing in this file has been implemented or flown.

**Rev 2 changes** (adversarial plan review folded, 18 findings): applied vs shadow veto separated
(`applied` column, `step_row` helper; D1/C5 read applied); `nav_compare` gains a timeout block and a
shuffled-pairing test; veto tests pin the world-frame rays against `rule.py`, a yawed velocity-only case
and the uniform rescale; route-subgoal tests cover `observe_transition`, mid-path lookahead, a stored
arc and the position copy; the lead alarm is checked against a real rollout and the risk fallback; lead
calibration checks the logits, `collision_b` and the CLI; T6c names its data; C4/C5 quantities are
computed in T3d (`firing_fraction`, `episode_median_firing_fraction`, `cross_run_gate_vetoes`); new
turn-order, start-position, NaN-alarm, stale-hover-record and privileged-summary tests; guard 2 also
catches `.paths` and `.get("position")`; D identities (τ = +∞ → A, τ = 0 → C) on a real planner; B/C
smoke step logs are frozen and re-diffed after T6b; arm A gets a smoke; the T8 figure follows spec §5;
`performCollisionDetection` before contact checks. All fixtures are now pinned from the code.

| Task | What | Executor | Status |
|------|------|----------|--------|
| P | predictions.md part 5 committed (all of spec §4, D0 label pinned) | Claude | done `a63eeda` |
| T0 | `scripts/stopping_table.py` + `scripts/blind_zone.py`, then run both | Qwen code / Claude runs | done `519e852`; runs in results.md (blind at 0.075, user: proceed) |
| T1 | tests for `scripts/veto_gate_check.py` (existing script) | Claude | done (see results.md) |
| T2 | `dreamnav/veto.py` (stop table, keep-out, NNLS cone projection) | Qwen | done (see results.md) |
| T3a | ranges: planned rows for 1350000–1350074, `seed-ranges.md` | Qwen | done (see results.md) |
| T3b | controller wiring, shadow veto, per-step log, summary fields, CLI | Qwen | done (see results.md) |
| T3c | `scripts/nav_compare.py` (Wilson, exact McNemar, Newcombe 10, six pairs) | Qwen | done (see results.md) |
| T3d | `scripts/step_log_analysis.py` (true clearance, nuisance, gates, A2 crash speeds) | Qwen | done (see results.md) |
| T4a | `dreamnav/route_subgoals.py` (arm B) + `set_context` + guard 2 | Qwen | done (see results.md) |
| T4b | fly A and B (75 val courses each), prescan first | Claude | done (see results.md) |
| T5 | fly C (`mpc+veto`) | Claude | done (see results.md) |
| T6a | `calibrate_lead` → `world-cal-lead.pt` | Qwen | not run — D dropped by the user 2026-11-29 (results.md T8) |
| T6b | planner lead path + `mpc+lead-veto` controller, latency p95 ≤ 100 ms | Qwen | not run — D dropped by the user 2026-11-29 (results.md T8) |
| T6c | `scripts/lead_threshold.py`, then compute D0 threshold | Qwen code / Claude runs | not run — D dropped by the user 2026-11-29 (results.md T8) |
| T7 | fly D (`mpc+lead-veto`) | Claude | not run — D dropped by the user 2026-11-29 (results.md T8) |
| T8 | analysis, `results.md`, one figure, README, gates, merge, handoff | Claude | done (see results.md) |

## Order and drop rule

P → T0 → T1 → T2 → T3a–d → T4a → T4b → T5 → T6a–c → T7 → T8. P is committed before T0 runs (S0 is a
prediction about T0's output) and therefore before any arm flies. The D0 threshold (T6c) is computed only
after its rule (below and in P) is committed.

**Pre-committed drop order** if time runs out: drop D first (T6a–T7), then C (T5). A and B are never
dropped. A dropped arm is written up in `results.md` as "not flown (dropped by the pre-committed order)",
its predictions marked untested, not removed.

## Conventions (every task)

- WSL Ubuntu from the repo root. Every command block below goes into a script file under
  `C:\Users\Palomar\Desktop\RL&OC\Project\_scripts\p05\` and runs as
  `wsl -d Ubuntu -- bash "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p05/<name>.sh"` (the `&` in
  the path breaks inline commands). Each script starts with:
  ```bash
  set -euo pipefail
  cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
  PY=~/venvs/dreamnav/bin/python; export PYTHONPATH=.
  G=~/dreamnav-golden/p04; W=runs/world-matrix/mixed/seed0/world.pt
  L5=runs/world-v2-matrix/mixed+mpc-lead5/seed0; ST=runs/phase05/stopping-table.json
  ```
- Baseline is **393 passed** (`$PY -m pytest -q | tail -1`, measured 2026-11-29 at `ea59923`).
- Tests are Claude's: committed red first (`Add failing <x> tests`), then Qwen's code (`Add <x>`).
  One-line commit messages, no trailers. Qwen edits only the files its task lists. A wrong diff is
  re-delegated once with a tighter block; a second failure is taken over by Claude and recorded in
  `results.md`.
- Test files that load `scripts/*.py` copy this helper (from `tests/test_dataset_scripts.py:12-16`):
  ```python
  def load(name):
      spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
      module = importlib.util.module_from_spec(spec)
      spec.loader.exec_module(module)
      return module
  ```
- Scripts take `main(argv=None)` and end with `if __name__ == "__main__": sys.exit(main())`.
- After each accepted diff: an adversarial-review agent, then Claude's mutation battery (the task's
  "Known-bads") in a scratch copy `/tmp/p05-<task>` run with `PYTHONPATH=/tmp/p05-<task>`. Survivors get a
  test before the task closes; counts (run / killed) go to `results.md`. Batteries never share a tree.
- **Park before every delegation** (move only the git-ignored files, paths preserved: every park target holds tracked manifests/training.json, and moving whole directories stages 672 deletions; move to `C:\Users\Palomar\Desktop\RL&OC\Project\_parked\`): every
  directory under `data/` (`data/flights` manifests and `data/planned-ranges.json` stay), `runs/world-matrix`,
  `runs/world-v2-matrix`, `runs/phase05`. Goldens (`~/dreamnav-golden`) are outside the mount. Restore after
  the diff is back; `git status --porcelain -- data runs` must then be empty (apart from files the task
  intends). Tests never read parked paths: fixtures are built under `tmp_path`.
- Indices 900000+ (train) are for tests and smokes. Test courses (2450000–2450099) are never flown; no
  `--split test` anywhere in this phase.
- **Live smoke** (every task touching the episode loop, controller state or turn ordering: T3b, T4a, T6b):
  one train episode, `--scenario challenge --split train --layout-offset 900500 --episodes 1`, output
  under `/tmp`, what was seen recorded in `results.md`. A fix found by a smoke is TDD'd and committed at
  once, then the smoke is rerun.

## P — predictions part 5 (Claude)

Append "Part 5 — phase 05 closed-loop fixes" to `docs/phases/04-data-and-world-model/predictions.md` (LF):
spec §4 verbatim (S0, B1, B2, C1–C5, D0–D3), each with an empty `Result:` line, with two pins:

1. D0 label = `dreamnav.data.lead_labels(collisions, 14)` (rollout step j of window t consumes action t+j;
   its lead-5 target covers crashes in t+j … t+j+4; max over j ≤ 9 reaches t … t+13, i.e. 14 steps — the
   spec's "t … t+14" is one step too far).
2. D0 rule (as implemented by T6c): window t rolls n = min(10, T − t) logged actions from the hidden state
   warmed from the last goal change; windows with `goal_changed[t:t+n-1].any()` are excluded; episodes
   whose collision flags are not only at the last step are skipped and counted; alarm = max over the n
   steps of `sigmoid(lead_a · logit + lead_b)`; τ = the k-th largest alarm with k = number of positive
   windows; refused if k < 50.

Check: `git diff --stat` touches only that file; `file` reports no CRLF in the committed blob
(`git show HEAD:docs/phases/04-data-and-world-model/predictions.md | grep -c $'\r'` prints 0).

Commit: `Add phase 05 predictions`.

## T0 — stopping table and blind-zone check

Files (Qwen): `scripts/stopping_table.py`, `scripts/blind_zone.py` (new). Tests (Claude):
`tests/test_stopping_table.py` (new). Runs and their judgement: Claude.

### Interfaces

```python
# scripts/stopping_table.py
SPEEDS = (0.2, 0.4, 0.6, 0.8)
def commanded_speeds(direction, max_speed_xy=0.8)   # forward/sideways: SPEEDS; diagonal: each × sqrt(2)
def build_table(measure)                           # -> {"forward": [[steady, dist], ...], "sideways": ..., "diagonal": ...,
                                                   #     "commanded": {direction: [speeds]}, "source": "scripts/braking.py:measure"}
def main(argv=None)                                # --output FILE (required; refuses an existing file)

# scripts/blind_zone.py
WALL_FACE = 3.94
FACING = (0, 8, 16, 24)                            # az 0 rays, elevations -45, -15, 15, 45
def facing_ranges(distance)                        # -> {"distance", "ranges": [4 floats], "collision": bool}
def main(argv=None)                                # --distances D [D ...] (default 0.12 0.075); prints JSON
```

1. `build_table(measure)` calls `measure(direction, speed)` for direction in `("forward", "sideways",
   "diagonal")` and speed in `commanded_speeds(direction)` in increasing order, and stores
   `[result["steady_speed"], result["stopping_distance_m"]]`. A `RuntimeError` propagates (no retry).
   `main` uses `load("braking").measure` via `importlib` from the same `scripts/` directory, writes with
   `json.dumps(table, indent=2)` and creates the parent directory.
2. `facing_ranges(d)`: `env = DreamNavEnv(EnvConfig(scenario="empty"))`, `env.reset(seed=900_601)`, then
   `p.resetBasePositionAndOrientation(env.drone, [WALL_FACE - d, 0.0, 1.2], [0, 0, 0, 1],
   physicsClientId=env.client)`, `env.aviary._updateAndStoreKinematicInformation()`, `obs = env._observation()`;
   `p.performCollisionDetection(physicsClientId=env.client)`, then
   `collision = bool(p.getContactPoints(bodyA=env.drone, physicsClientId=env.client))` (without the
   collision pass, contact points are stale from before the teleport); ranges are
   `obs[list(FACING)]` as floats. Closed in `finally`.

### Tests (literal; Claude commits these red)

`tests/test_stopping_table.py`:

```python
import importlib.util
import json
import math
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_measure(direction, speed):
    return {"steady_speed": round(speed * 0.99, 6), "stopping_distance_m": round(speed * 0.2, 6)}


def test_commanded_speeds():
    module = load("stopping_table")
    assert module.commanded_speeds("forward") == [0.2, 0.4, 0.6, 0.8]
    assert module.commanded_speeds("sideways") == [0.2, 0.4, 0.6, 0.8]
    assert module.commanded_speeds("diagonal") == pytest.approx([s * math.sqrt(2) for s in (0.2, 0.4, 0.6, 0.8)])


def test_build_table_pairs_steady_speed_with_distance():
    table = load("stopping_table").build_table(fake_measure)
    assert table["forward"] == [[0.198, 0.04], [0.396, 0.08], [0.594, 0.12], [0.792, 0.16]]
    assert table["diagonal"][-1] == pytest.approx([0.8 * math.sqrt(2) * 0.99, 0.8 * math.sqrt(2) * 0.2], abs=1e-6)
    assert table["source"] == "scripts/braking.py:measure"
    assert set(table["commanded"]) == {"forward", "sideways", "diagonal"}


def test_build_table_propagates_unsteady_flight():
    def failing(direction, speed):
        raise RuntimeError("no steady speed")
    with pytest.raises(RuntimeError, match="steady"):
        load("stopping_table").build_table(failing)


def test_main_refuses_existing_output(tmp_path):
    output = tmp_path / "table.json"
    output.write_text("{}")
    with pytest.raises(ValueError, match="exists"):
        load("stopping_table").main(["--output", str(output)])


def test_blind_zone_control_distance_reads_the_wall():
    result = load("blind_zone").facing_ranges(0.12)
    assert not result["collision"]
    assert result["ranges"][1] == pytest.approx(0.12 / math.cos(math.radians(15)), abs=0.01)
    assert result["ranges"][2] == pytest.approx(0.12 / math.cos(math.radians(15)), abs=0.01)
```

### Acceptance

1. The five tests pass; full suite 393 + 5.
2. Known-bads: diagonal speeds without `sqrt(2)`; commanded speed stored instead of `steady_speed`;
   speeds in decreasing order; `RuntimeError` swallowed; existing output overwritten; teleport without
   `_updateAndStoreKinematicInformation` (stale ranges read 5 m); `FACING` with azimuth 4 rays;
   `performCollisionDetection` missing (checked in the run, not a test: at d = 0.05 m, inside contact
   distance 0.062, `collision` must be True; recorded).
3. Runs (Claude): `$PY scripts/stopping_table.py --output $ST` and `$PY scripts/blind_zone.py`. A
   `RuntimeError` at 0.2 m/s (no steady speed) → stop and ask the user (the table cannot be built as
   specified). Blind zone: at d = 0.075 the el ±15° facing rays must read ≤ 0.15 m (wall reported); if they
   read 5.0 m the veto is blind inside 0.09 m → stop and ask the user before T2. Both outputs and S0's
   result go to `results.md`.

Commits: `Add failing stopping table tests`, `Add stopping table and blind-zone scripts`; the table itself
stays under `runs/phase05` (git-ignored by `runs/*`; its sha256 is recorded in `results.md`).

## T1 — tests for `scripts/veto_gate_check.py` (Claude)

Tests only (`tests/test_veto_gate_check.py`, new); the script is unchanged unless a test exposes a bug,
which is then a separate `Fix <x>` commit reported to the user.

```python
import importlib.util
from pathlib import Path

import numpy as np
import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_keep_out_adds_contact_stop_step_and_margin():
    module = load("veto_gate_check")
    assert module.keep_out(0.794, module.stop_linear, 0.057) == pytest.approx(0.062 + 0.150 + 0.0794 + 0.057)
    assert module.keep_out(0.397, module.stop_squared, 0.0) == pytest.approx(0.062 + 0.0375 + 0.0397)
    assert module.keep_out(0.0, module.stop_linear, 0.0) == pytest.approx(0.062)


def test_check_path_refuses_test_data():
    module = load("veto_gate_check")
    with pytest.raises(ValueError, match="test"):
        module.check_path("data/mpc-challenge", "test")
    with pytest.raises(ValueError, match="test"):
        module.check_path("data/test-challenge", "val")
    module.check_path("data/mpc-challenge", "val")


def test_box_distances_outside_inside_and_direction():
    module = load("veto_gate_check")
    centers, halves = np.array([[0.0, 0.0, 0.0]]), np.array([[1.0, 1.0, 1.0]])
    distance, direction = module.box_distances(np.array([[3.0, 0.0, 0.0], [0.5, 0.0, 0.0], [2.0, 2.0, 1.0]]), centers, halves)
    assert distance[:, 0] == pytest.approx([2.0, 0.0, np.sqrt(2.0)])
    assert direction[0, 0] == pytest.approx([-1.0, 0.0, 0.0])


def test_gate_crossings_inside_the_opening_only():
    module = load("veto_gate_check")
    positions = np.array([[-0.2, 0.1, 1.0], [0.2, 0.1, 1.0], [-0.2, 1.0, 1.0], [0.2, 1.0, 1.0]])
    episode = {"positions": positions, "gates": np.array([[0.0, 0.0, 0.6]])}
    assert module.gate_crossings(episode) == [0]


def test_ray_firing_uses_keep_out_of_closing_speed():
    module = load("veto_gate_check")
    table = {"validity": np.ones((2, 32), dtype=bool), "ranges": np.full((2, 32), 5.0),
             "closing": np.zeros((2, 32))}
    table["ranges"][0, 0] = 0.30
    table["closing"][0, 0] = 0.794       # keep-out 0.3484 > 0.30: fires
    table["ranges"][1, 0] = 0.30         # closing 0: keep-out 0.119 < 0.30: silent
    assert module.ray_firing(table, module.stop_linear, 0.057).tolist() == [True, False]
    table["validity"][0, 0] = False
    assert module.ray_firing(table, module.stop_linear, 0.057).tolist() == [False, False]


def test_gap_statistics_counts_only_near_steps():
    module = load("veto_gate_check")
    table = {"true": np.array([0.2, 0.4, 2.0]), "lidar": np.array([0.25, 0.35, 5.0]),
             "vertical_nearest": np.array([False, True, False])}
    stats = module.gap_statistics([table], 0.5)
    assert stats["n"] == 2
    assert stats["under_read_fraction"] == pytest.approx(0.5)
    assert stats["floor_ceiling_nearest"] == 1
    assert module.gap_statistics([table], 0.1) == {"n": 0}
```

Acceptance: all pass against the unchanged script (a failure is investigated, not edited away). Known-bads
(each must turn a test red): `keep_out` without `STEP_SECONDS · v`; `stop_squared` linear; `check_path`
without the `test-` prefix rule; `box_distances` without clipping; `gate_crossings` using `<` width
instead of `width / 2`; `ray_firing` ignoring validity; `gap_statistics` with `<=` limit and a case at the
limit added if it survives.

Commit: `Add veto gate check tests`.

## T2 — `dreamnav/veto.py`

Files (Qwen): `dreamnav/veto.py` (new). Tests (Claude): `tests/test_veto.py` (new).

### Interfaces

```python
CONTACT = 0.062
STEP_SECONDS = 0.1
MARGIN = 0.057
DIRECTIONS = ("forward", "sideways", "diagonal")
def load_stop_table(path)                 # -> dict direction -> np.ndarray [k, 2]; ValueError on bad tables
def stopping_distance(c, table)           # np.ndarray c -> np.ndarray, max over directions of interp
def keep_out(c, table, margin=MARGIN)     # CONTACT + stopping_distance + STEP_SECONDS * c + margin
def world_rays(obs)                       # [32, 3] = lidar_directions() @ R.T, R from euler obs[35:38]
def project_cone(u, rays)                 # u [3], rays [m, 3] -> u - rays.T @ nnls(rays.T, u)[0]; m == 0 -> u
def veto(action, obs, table, config, margin=MARGIN)   # -> (np.float32 [4], {"firing": int, "changed": bool})
```

1. `load_stop_table`: JSON object with all three `DIRECTIONS` keys (extra keys ignored); each a non-empty
   list of `[speed, distance]` pairs, speeds strictly increasing and > 0, distances ≥ 0; otherwise
   `ValueError` naming the file.
2. `stopping_distance`: for each direction `np.interp(c, [0] + speeds, [0] + distances)`, plus above the
   top point the last segment's slope (never negative) times the excess speed (spec amendment A1); the max
   over the three.
3. `world_rays`: the same formula as `dreamnav/rule.py:predicted_clearance` (float64).
4. `veto`: if `obs` or `action` is not all finite → `(action as float32, {"firing": 0, "changed": False})`.
   Otherwise `scale = [max_speed_xy, max_speed_xy, max_speed_z]`, `H = heading_rotation(obs[37])`,
   `u = H @ (clip(action[:3], -1, 1) · scale)`, `v = obs[32:35]`, `d = world_rays(obs)`,
   `c = max(0, d @ v, d @ u)`, firing rays `F = (obs[:32] < keep_out(c, table, margin)) & (c > 0)`,
   `u' = project_cone(u, d[F])`, `a3 = (H.T @ u') / scale`; if `max|a3| > 1`, `a3 /= max|a3|`; yaw rate
   `action[3]` kept. `changed = max|new − action| > 1e-6`; `firing = int(F.sum())`.

### Tests (literal; Claude commits these red)

`tests/test_veto.py`:

```python
import json
import math

import numpy as np
import pytest
from scipy.optimize import nnls

from dreamnav.config import EnvConfig
from dreamnav.env import lidar_directions
from dreamnav import veto as V

TABLE = {"forward": np.array([[0.4, 0.05], [0.8, 0.15]]), "sideways": np.array([[0.4, 0.06], [0.8, 0.14]]),
         "diagonal": np.array([[1.0, 0.16]])}
FACING = [0, 8, 16, 24]


def obs(yaw=0.0, velocity=(0.0, 0.0, 0.0), near=(), value=0.2):
    o = np.zeros(44, dtype=np.float32)
    o[:32] = 5.0
    o[list(near)] = value
    o[32:35] = velocity
    o[37] = yaw
    return o


def test_load_stop_table_validates(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({k: v.tolist() for k, v in TABLE.items()} | {"source": "x"}))
    assert V.load_stop_table(good)["forward"].tolist() == [[0.4, 0.05], [0.8, 0.15]]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"forward": [[0.8, 0.1], [0.4, 0.05]], "sideways": [[0.4, 0.1]], "diagonal": [[1, 0.1]]}))
    with pytest.raises(ValueError, match="bad.json"):
        V.load_stop_table(bad)
    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({"forward": [[0.4, 0.1]], "sideways": [[0.4, 0.1]]}))
    with pytest.raises(ValueError, match="missing.json"):
        V.load_stop_table(missing)


def test_stopping_distance_is_max_over_directions_and_flat_above():  # superseded by amendment A1, see tests/test_veto.py
    assert V.stopping_distance(np.array([0.0, 0.4, 2.0]), TABLE) == pytest.approx([0.0, 0.064, 0.16])
    assert V.keep_out(np.array([0.4]), TABLE, 0.057) == pytest.approx([0.062 + 0.064 + 0.04 + 0.057])


def test_project_cone_is_the_exact_projection():
    rng = np.random.default_rng(0)
    directions = lidar_directions()
    for _ in range(200):
        rays = directions[rng.choice(32, size=rng.integers(1, 6), replace=False)]
        u = rng.normal(size=3)
        projected = V.project_cone(u, rays)
        assert (rays @ projected <= 1e-9).all()
        assert (u - projected) @ projected == pytest.approx(0.0, abs=1e-9)
        assert nnls(rays.T, u - projected)[1] == pytest.approx(0.0, abs=1e-7)
    assert V.project_cone(np.array([1.0, 2.0, 3.0]), np.zeros((0, 3))).tolist() == [1.0, 2.0, 3.0]


def test_two_constraint_case_differs_from_a_sequential_pass():
    rays = lidar_directions()[[16, 17]]
    u = np.array([0.8, 0.2, 0.0])
    projected = V.project_cone(u, rays)
    assert (rays @ projected <= 1e-9).all()
    sequential = u.copy()
    for ray in rays:
        sequential = sequential - max(0.0, ray @ sequential) * ray
    assert not np.allclose(projected, sequential, atol=1e-6)


def test_wall_ahead_stops_forward_command_and_keeps_lateral_and_yaw():
    config = EnvConfig(scenario="challenge")
    action, record = V.veto(np.array([1.0, 0.0, 0.0, 0.5], dtype=np.float32), obs(near=FACING), TABLE, config)
    assert action == pytest.approx([0.0, 0.0, 0.0, 0.5], abs=1e-6)
    assert record == {"firing": 4, "changed": True}
    action, _ = V.veto(np.array([1.0, 0.3, 0.0, 0.0], dtype=np.float32), obs(near=FACING), TABLE, config)
    assert action == pytest.approx([0.0, 0.3, 0.0, 0.0], abs=1e-6)


def test_heading_rotation_both_ways():
    config = EnvConfig(scenario="challenge")
    yawed = obs(yaw=math.pi / 2, near=FACING)
    action, record = V.veto(np.array([1.0, 0.3, 0.0, 0.0], dtype=np.float32), yawed, TABLE, config)
    assert action == pytest.approx([0.0, 0.3, 0.0, 0.0], abs=1e-5)
    assert record["changed"]


def test_world_rays_match_rule_py_at_roll_and_pitch():
    import pybullet as p
    o = obs()
    o[35:38] = [0.2, -0.1, 0.7]
    rotation = np.asarray(p.getMatrixFromQuaternion(p.getQuaternionFromEuler([0.2, -0.1, 0.7]))).reshape(3, 3)
    assert V.world_rays(o) == pytest.approx(lidar_directions() @ rotation.T, abs=1e-6)


def test_yawed_measured_velocity_fires_in_the_world_frame():
    config = EnvConfig(scenario="challenge")
    moving = obs(yaw=math.pi / 2, velocity=(0.0, 0.8, 0.0), near=FACING)
    moving[35:38] = [0.0, 0.0, math.pi / 2]
    action, record = V.veto(np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32), moving, TABLE, config)
    assert record["firing"] == 4 and not record["changed"]


def test_uniform_rescale_after_projection():
    config = EnvConfig(scenario="challenge")
    near = obs(near=[0], value=0.1)
    action, record = V.veto(np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32), near, TABLE, config)
    assert record["firing"] == 1
    assert action == pytest.approx([0.5, 0.0, 1.0, 0.0], abs=1e-5)
    world = np.array([action[0] * 0.8, action[1] * 0.8, action[2] * 0.4])
    assert lidar_directions()[0] @ world <= 1e-6    # float32 action: 1e-9 is below its precision


def test_zero_closing_does_not_fire_and_velocity_alone_fires_without_change():
    config = EnvConfig(scenario="challenge")
    behind = obs(near=[4, 12, 20, 28], value=0.1)
    action, record = V.veto(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), behind, TABLE, config)
    assert record == {"firing": 0, "changed": False}
    moving = obs(velocity=(0.8, 0.0, 0.0), near=FACING)
    action, record = V.veto(np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32), moving, TABLE, config)
    assert record["firing"] == 4 and not record["changed"]
    assert action == pytest.approx([-1.0, 0.0, 0.0, 0.0])


def test_far_wall_and_non_finite_pass_through():
    config = EnvConfig(scenario="challenge")
    action, record = V.veto(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), obs(near=FACING, value=1.0), TABLE, config)
    assert record == {"firing": 0, "changed": False}
    bad = obs(near=FACING)
    bad[40] = np.nan
    action, record = V.veto(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), bad, TABLE, config)
    assert record == {"firing": 0, "changed": False} and action[0] == 1.0
    assert action.dtype == np.float32
```

### Acceptance

1. Twelve tests pass; full suite passes.
2. Known-bads: body-frame rays and command (no rotation anywhere); rays from yaw only (roll and
   pitch ignored); sequential half-space pass; `c = d @ v` only (velocity, not command); `c = d @ u` only;
   `c > 0` dropped (zero-closing fires); min over directions; flat above the top point (flipped by spec amendment A1); missing
   heading rotation forward or back; yaw rate zeroed; per-axis clip instead of uniform rescale; margin
   ignored; `STEP_SECONDS · c` missing; validity of a non-finite obs not checked.

Commits: `Add failing veto tests`, `Add the cone-projection veto`.

## T3a — ranges

Files (Qwen): `data/planned-ranges.json`, `docs/phases/04-data-and-world-model/seed-ranges.md`. Tests
(Claude): `tests/test_phase05_ranges.py` (new).

1. In `data/planned-ranges.json`, rename the 1350000–1350049 row to
   `"phase 05 fix-arm courses (repurposed E1 selection courses)"` (range and scenarios unchanged) and append
   `{"name": "phase 05 fix-arm courses", "first": 1350050, "last": 1350074, "scenarios": ["challenge"]}`.
2. `seed-ranges.md`: the planned table gets the same two rows; the probe-ranges paragraph notes that
   1350000–1350074 (val) are the phase 05 courses, flown by all four arms, never logged to `data/`.

```python
import importlib.util
from pathlib import Path


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phase05_courses_are_planned():
    rows = load("check_ranges").collect_planned(Path(__file__).parents[1] / "data")
    by_range = {(row["first"], row["last"]): row for row in rows}
    assert by_range[(1350050, 1350074)] == {"name": "phase 05 fix-arm courses", "first": 1350050,
                                            "last": 1350074, "scenarios": ["challenge"]}
    assert by_range[(1350000, 1350049)]["name"].startswith("phase 05 fix-arm courses")
    assert (2450000, 2450099) in by_range
```

Acceptance: the test passes; G5 (`$PY scripts/check_ranges.py data --retired data/flights`, run by Claude
after restoring `data/`) is clean. Commits: `Add failing phase 05 range test`, `Plan phase 05 course range`.

## T3b — controller wiring, shadow veto, per-step log

Files (Qwen): `dreamnav/evaluate.py`, `dreamnav/cli.py`. Tests (Claude): `tests/test_fix_controllers.py`
(new). Live smoke: yes.

### Interfaces

```python
# dreamnav/evaluate.py
MPC_CONTROLLERS = {"mpc", "mpc+rule", "mpc+subgoal", "mpc+veto", "mpc+lead-veto"}
STEP_COLUMNS = ["controller", "episode", "layout_id", "step", "raw_a0", "raw_a1", "raw_a2", "raw_a3",
                "a0", "a1", "a2", "a3", "firing", "changed", "applied", "lead_alarm", "subgoal_x", "subgoal_y",
                "subgoal_z", "min_range", "x", "y", "z"]
class Controller:
    uses_route = False
    privileged = ()
    def __init__(self, name, config, checkpoint=None, mpc_config=None, seed=0, uncalibrated=False,
                 ensemble_config=None, disagreement_weight=0.0, rule_lead=None, rule_clearance=None,
                 stop_table=None, lead_threshold=None)
    # new attributes: stop_table (dict or None), stop_table_path, lead_threshold, vetoed_steps, last_record
def step_row(controller, episode, layout_id, step, obs, position)   # -> dict keyed by STEP_COLUMNS
def run_episode(env, controller, seed, video=None, realtime=False, steps=None, step_rows=None, episode=0)
def evaluate(..., stop_table=None, lead_threshold=None, step_log=False)
```

1. `Controller.__init__`: `if name in MPC_CONTROLLERS:` replaces `{"mpc", "mpc+rule"}`. `mpc+subgoal` with
   `not self.uses_route` → `ValueError("mpc+subgoal is built by dreamnav.route_subgoals.RouteSubgoalController")`.
   `stop_table` is a path; when given, `self.stop_table = load_stop_table(path)` and
   `self.stop_table_path = str(path)`. `mpc+veto` and `mpc+lead-veto` without it →
   `ValueError("... requires --stop-table")`. `mpc+lead-veto`: needs `lead_threshold` (ValueError naming
   `--lead-threshold`), exactly one checkpoint, and `lead_a`, `lead_b` in its metadata (ValueError naming
   `calibrate --lead`); it builds the planner with `lead_calibration=(lead_a, lead_b)` (T6b adds that
   keyword; until T6b, `mpc+lead-veto` raises `NotImplementedError("T6b")` after these checks).
2. `reset()` also zeroes `vetoed_steps` and sets `last_record = None`.
3. `act(obs)`: the rule branch keeps its behaviour, but before returning its hover it sets
   `last_record = {"raw_action": zeros(4), "action": zeros(4), "firing": -1, "changed": False,
   "applied": False, "lead_alarm": nan, "subgoal": getattr(self, "current_subgoal", None)}` (a stale record
   from the previous step must never be logged). `raw = planner.act(obs)` for MPC
   names (existing branches for the others). Then, for MPC names only:
   `alarm = getattr(self.planner, "last_lead_alarm", float("nan"))`; if `self.stop_table` is set,
   `vetoed, record = veto(raw, obs, self.stop_table, self.config)`, else `vetoed, record = raw,
   {"firing": -1, "changed": False}`; `apply = name == "mpc+veto" or (name == "mpc+lead-veto" and
   np.isfinite(alarm) and alarm >= self.lead_threshold)`; `final = vetoed if apply else raw`;
   `applied = bool(np.max(np.abs(final - raw)) > 1e-6)`; `vetoed_steps += int(applied)`;
   `last_record = {"raw_action": raw copy, "action": final copy, "firing": record["firing"],
   "changed": record["changed"]` (the shadow would-change), `"applied": applied, "lead_alarm": alarm,
   "subgoal": getattr(self, "current_subgoal", None)}`; return `final`. The controller does not reset the
   planner warm start on a veto (the planner's mean stays its own plan; spec §2.2 task 3).
4. `run_episode`: the label dict gains `"mpc+subgoal": "Learned GRU + MPC + route subgoals"`,
   `"mpc+veto": "Learned GRU + MPC + veto"`, `"mpc+lead-veto": "Learned GRU + MPC + lead-gated veto"`.
   Right after `tick = time.perf_counter()`: `if hasattr(controller, "set_context"):
   controller.set_context(env, info)` (inside the latency window). After `env.step`, when `step_rows` is
   not None and `controller.last_record` is not None, append
   `step_row(controller, episode, seed, step, obs, position)` where `position` is a copy of
   `info["position"]` taken before `env.step` and `step` is the 0-based loop index. `step_row` fills
   `raw_a*`/`a*` from the record, `firing`, `changed`, `applied`, `lead_alarm`, `min_range =
   float(obs[:32].min())`, `x, y, z` from `position`, subgoal columns NaN when `subgoal` is None. Row gains
   `"vetoed_steps": getattr(controller, "vetoed_steps", 0)` (after `rule_hovers`).
5. `evaluate`: `if name in MPC_CONTROLLERS:` builds `RouteSubgoalController` (local import from
   `.route_subgoals`, T4a) for `mpc+subgoal`, else `Controller(...)`, passing `stop_table`,
   `lead_threshold`. `step_log=True` needs `stop_table` (`ValueError("step_log needs stop_table")`) and
   writes `output / "steps.csv"` (header `STEP_COLUMNS`), passing `episode=episode`. `summary.json` gains
   `"arm"` (`controllers[0]` if one controller else None), `"privileged"` (list of the last MPC
   controller's `privileged`), `"checkpoint_sha256"` (`{path: sha256 hex}` of every `--world` path),
   `"veto"` (`{"stop_table": path, "stop_table_sha256": hex, "margin": MARGIN}` or None), `"lead"`
   (`{"threshold", "lead_a", "lead_b"}` for `mpc+lead-veto`, else None).
6. `cli.py`: `--controllers` choices gain the three names; new `--stop-table FILE`, `--lead-threshold
   FLOAT`, `--step-log` (store_true), passed through as keywords.

### Tests (literal; Claude commits these red)

`tests/test_fix_controllers.py`:

```python
import csv
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.env import DreamNavEnv
from dreamnav.evaluate import STEP_COLUMNS, Controller, evaluate, run_episode, step_row
from dreamnav.layouts import challenge_layout
from dreamnav.model import GRUWorldModel

SMALL = dict(horizon=2, candidates=4, elites=2, iterations=1)
FORWARD = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
TABLE = {"forward": [[0.4, 0.05], [0.8, 0.15]], "sideways": [[0.4, 0.06], [0.8, 0.14]], "diagonal": [[1.0, 0.16]]}


def world(tmp_path, lead_steps=None, **extra):
    torch.manual_seed(0)
    checkpoint = tmp_path / "world.pt"
    torch.save({"model": GRUWorldModel(lead_steps=lead_steps).state_dict(), "env_config": asdict(EnvConfig()),
                "train_transitions": 0, "lead_steps": lead_steps, **extra}, checkpoint)
    return checkpoint


def table(tmp_path):
    path = tmp_path / "stop.json"
    path.write_text(json.dumps(TABLE))
    return path


def wall_obs():
    obs = np.zeros(44, dtype=np.float32)
    obs[:32] = 5.0
    obs[[0, 8, 16, 24]] = 0.2
    return obs


def spied(controller, action=FORWARD, alarm=None):
    def act(obs):
        if alarm is not None:
            controller.planner.last_lead_alarm = alarm
        return action.copy()
    controller.planner.act = act
    return controller


def test_veto_arms_need_a_stop_table(tmp_path):
    with pytest.raises(ValueError, match="--stop-table"):
        Controller("mpc+veto", EnvConfig(), world(tmp_path), MPCConfig(**SMALL))
    with pytest.raises(ValueError, match="RouteSubgoalController"):
        Controller("mpc+subgoal", EnvConfig(), world(tmp_path), MPCConfig(**SMALL))
    with pytest.raises(ValueError, match="Unknown controller"):
        Controller("mpc+bogus", EnvConfig(), world(tmp_path), MPCConfig(**SMALL))


def test_veto_arm_applies_and_counts(tmp_path):
    controller = spied(Controller("mpc+veto", EnvConfig(), world(tmp_path), MPCConfig(**SMALL), stop_table=table(tmp_path)))
    controller.reset()
    action = controller.act(wall_obs())
    assert action == pytest.approx([0, 0, 0, 0], abs=1e-6)
    assert controller.last_record["raw_action"].tolist() == FORWARD.tolist()
    assert controller.last_record["changed"] and controller.vetoed_steps == 1
    controller.reset()
    assert controller.vetoed_steps == 0 and controller.last_record is None


def test_plain_mpc_records_shadow_veto_without_applying(tmp_path):
    controller = spied(Controller("mpc", EnvConfig(), world(tmp_path), MPCConfig(**SMALL), stop_table=table(tmp_path)))
    controller.reset()
    assert controller.act(wall_obs()).tolist() == FORWARD.tolist()
    assert controller.last_record["changed"] and controller.last_record["firing"] == 4
    assert controller.vetoed_steps == 0
    bare = spied(Controller("mpc", EnvConfig(), world(tmp_path), MPCConfig(**SMALL)))
    bare.reset()
    assert bare.act(wall_obs()).tolist() == FORWARD.tolist()
    assert bare.last_record["firing"] == -1 and not bare.last_record["changed"]


def test_lead_veto_arm_needs_threshold_and_lead_keys(tmp_path):
    with pytest.raises(ValueError, match="--lead-threshold"):
        Controller("mpc+lead-veto", EnvConfig(), world(tmp_path, 5, lead_a=1.0, lead_b=0.0), MPCConfig(**SMALL),
                   stop_table=table(tmp_path))
    with pytest.raises(ValueError, match="calibrate --lead"):
        Controller("mpc+lead-veto", EnvConfig(), world(tmp_path, 5), MPCConfig(**SMALL),
                   stop_table=table(tmp_path), lead_threshold=0.5)


def test_step_row_separates_applied_from_shadow(tmp_path):
    shadow = spied(Controller("mpc", EnvConfig(), world(tmp_path), MPCConfig(**SMALL), stop_table=table(tmp_path)))
    shadow.reset()
    shadow.act(wall_obs())
    row = step_row(shadow, 0, 900_500, 0, wall_obs(), np.array([1.0, 2.0, 3.0]))
    assert row["changed"] and not row["applied"]
    assert [row["raw_a0"], row["a0"]] == [1.0, 1.0] and [row["x"], row["y"], row["z"]] == [1.0, 2.0, 3.0]
    assert row["min_range"] == pytest.approx(0.2) and list(row) == STEP_COLUMNS
    applied = spied(Controller("mpc+veto", EnvConfig(), world(tmp_path), MPCConfig(**SMALL), stop_table=table(tmp_path)))
    applied.reset()
    applied.act(wall_obs())
    row = step_row(applied, 0, 900_500, 0, wall_obs(), np.zeros(3))
    assert row["changed"] and row["applied"] and row["a0"] == pytest.approx(0.0, abs=1e-6)


def test_rule_hover_replaces_the_record(tmp_path):
    controller = spied(Controller("mpc+rule", EnvConfig(), world(tmp_path), MPCConfig(**SMALL),
                                  rule_lead=3, rule_clearance=0.3, stop_table=table(tmp_path)))
    controller.reset()
    far = wall_obs()
    far[:32] = 5.0
    controller.act(far)
    assert controller.last_record["action"].tolist() == FORWARD.tolist()
    near = wall_obs()
    near[0] = 0.1
    assert controller.act(near).tolist() == [0.0, 0.0, 0.0, 0.0]
    assert controller.last_record["action"].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert controller.last_record["raw_action"].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert not controller.last_record["applied"]


class OrderStub:
    name, planner, training_transitions, last_record = "guided", None, None, None

    def __init__(self):
        self.calls = []

    def reset(self):
        pass

    def set_context(self, env, info):
        self.calls.append(("set_context", info["waypoints_reached"], env.goal_index))

    def act(self, obs):
        self.calls.append(("act",))
        return np.zeros(4, dtype=np.float32)

    def update(self, obs, action, info):
        pass


def test_set_context_runs_before_act_every_step():
    env = DreamNavEnv(EnvConfig(scenario="challenge", max_steps=3))
    stub = OrderStub()
    try:
        run_episode(env, stub, 900_500)
    finally:
        env.close()
    assert [call[0] for call in stub.calls] == ["set_context", "act"] * 3
    assert all(call[1] == call[2] for call in stub.calls if call[0] == "set_context")


def test_step_log_rows_and_new_columns(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=3)
    controller = Controller("mpc", config, world(tmp_path), MPCConfig(**SMALL), stop_table=table(tmp_path))
    env = DreamNavEnv(config)
    rows = []
    try:
        row, _ = run_episode(env, controller, 900_500, step_rows=rows, episode=7)
        assert env.controller_label == "Learned GRU + MPC"
    finally:
        env.close()
    assert row["vetoed_steps"] == 0
    assert len(rows) == 3 and list(rows[0]) == STEP_COLUMNS
    assert [r["step"] for r in rows] == [0, 1, 2] and {r["episode"] for r in rows} == {7}
    assert np.isnan(rows[0]["subgoal_x"]) and rows[0]["layout_id"] == 900_500
    start = challenge_layout(900_500)["start"]
    assert [rows[0]["x"], rows[0]["y"], rows[0]["z"]] == pytest.approx(start.tolist(), abs=1e-3)


def test_evaluate_summary_and_steps_csv(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=3)
    checkpoint = world(tmp_path)
    with pytest.raises(ValueError, match="step_log needs stop_table"):
        evaluate(config, tmp_path / "x", ["mpc"], checkpoint, mpc_config=MPCConfig(**SMALL), episodes=1,
                 split="train", layout_offset=900_500, step_log=True)
    result = evaluate(config, tmp_path / "out", ["mpc+veto"], checkpoint, mpc_config=MPCConfig(**SMALL),
                      episodes=1, split="train", layout_offset=900_500, stop_table=table(tmp_path), step_log=True)
    assert result["arm"] == "mpc+veto" and result["privileged"] == [] and result["lead"] is None
    assert set(result["checkpoint_sha256"]) == {str(checkpoint)}
    assert result["veto"]["margin"] == 0.057 and len(result["veto"]["stop_table_sha256"]) == 64
    with (tmp_path / "out" / "steps.csv").open() as stream:
        assert next(csv.reader(stream)) == STEP_COLUMNS
```

### Acceptance

1. Nine tests pass; full suite passes; `tests/test_no_privileged_access.py` still passes.
2. G2 on both scenarios equals the goldens (the off path is bit-identical):
   `for s in sparse challenge; do $PY -m dreamnav evaluate --scenario $s --controllers guided mpc --world $W
   --episodes 3 --output /tmp/p05-g2-$s; $PY scripts/compare_nav_episodes.py $G/nav-$s-a/episodes.csv
   /tmp/p05-g2-$s/episodes.csv; done` (the new `vetoed_steps` column is ignored by the comparer).
3. Known-bads: veto applied for plain `mpc`; shadow skipped when not applied; `applied` copied from
   `changed`; `vetoed_steps` counting firing or shadow changes; hover leaving the previous record; `set_context` after `controller.act` (B would steer by a stale leg);
   `set_context` outside the latency window; step position taken after the step; `step_log` without
   `stop_table` accepted; `privileged` hard-coded; `lead_threshold` compared with `>`; NaN alarm applying
   the veto.
4. Live smoke (Claude, after T2):
   `$PY -m dreamnav evaluate --scenario challenge --controllers mpc+veto --world $L5/world-cal.pt
   --stop-table $ST --step-log --split train --layout-offset 900500 --episodes 1 --output /tmp/p05-smoke-veto`;
   record outcome, `vetoed_steps`, latency p95, `steps.csv` row count = steps flown. Freeze the log:
   `mkdir -p ~/dreamnav-golden/p05 && cp /tmp/p05-smoke-veto/steps.csv ~/dreamnav-golden/p05/smoke-C-steps.csv`
   (re-diffed after T6b).

Commits: `Add failing fix-arm controller tests`, `Wire veto arms, shadow veto and step log into evaluate`.

## T3c — `scripts/nav_compare.py`

Files (Qwen): `scripts/nav_compare.py` (new). Tests (Claude): `tests/test_nav_compare.py` (new).

### Interfaces

```python
Z = 1.959963984540054
def wilson(k, n, z=Z)                 # -> (low, high); centre (k + z²/2)/(n + z²), half z·sqrt(k(n−k)/n + z²/4)/(n + z²)
def mcnemar_exact(b, c)               # -> p = min(1, 2 · Σ_{i ≤ min(b, c)} C(b + c, i) / 2^(b + c)); 1.0 when b + c == 0
def newcombe(a, b, c, d)              # -> (D, L, U), method 10, no continuity correction (below)
def compare(first_rows, second_rows, first, second)  # -> dict for one ordered pair
def main(argv=None)                   # --runs NAME=DIR [NAME=DIR ...] --output FILE
```

`newcombe`: a = both succeed, b = first only, c = second only, d = neither; n = a+b+c+d; p1 = (a+c)/n
(second arm), p2 = (a+b)/n (first arm), D = p1 − p2; (l1, u1) = wilson(a+c, n), (l2, u2) = wilson(a+b, n);
φ = (ad − bc)/sqrt((a+b)(c+d)(a+c)(b+d)), 0 when the denominator is 0;
L = D − sqrt((p1−l1)² − 2φ(p1−l1)(u2−p2) + (u2−p2)²); U = D + sqrt((u1−p1)² − 2φ(u1−p1)(p2−l2) + (p2−l2)²).

`compare` pairs rows by `layout_id` (ValueError containing `layout` if the id sets differ or repeat) and
returns `{"first", "second", "n", "success": {"cells": [a, b, c, d], "first_rate", "second_rate",
"first_wilson", "second_wilson", "difference", "newcombe": [L, U], "mcnemar_p"}, "collision": {same keys,
with collision in place of success}, "timeout": {same keys, with timeout}, "lost": sorted ids first-success & second-fail, "prevented": sorted ids
first-collision & second-no-collision}`. `main` reads `DIR/episodes.csv` (each must hold one controller),
compares every pair in `itertools.combinations` order of `--runs`, writes `{"runs": {name: dir},
"pairs": [...]}`.

### Tests (literal; Claude commits these red)

```python
import csv
import importlib.util
import json
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(successes, collisions, name, timeouts=None):
    timeouts = timeouts or [False] * len(successes)
    return [{"controller": name, "layout_id": str(1350000 + i), "success": str(s), "collision": str(c),
             "timeout": str(t)} for i, (s, c, t) in enumerate(zip(successes, collisions, timeouts))]


def test_wilson_reference():
    assert load("nav_compare").wilson(8, 10) == pytest.approx((0.4901624715366418, 0.9433178485456248))


def test_mcnemar_exact():
    module = load("nav_compare")
    assert module.mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)
    assert module.mcnemar_exact(5, 5) == 1.0
    assert module.mcnemar_exact(0, 0) == 1.0


def test_newcombe_reference():
    module = load("nav_compare")
    assert module.newcombe(50, 3, 12, 10) == pytest.approx((0.12, 0.021637932042192554, 0.2188227409021189))
    assert module.newcombe(30, 0, 0, 45) == pytest.approx((0.0, -0.009744768496561196, 0.009744768496561196))


def test_compare_cells_lost_and_prevented():
    module = load("nav_compare")
    first = rows([True, True, False, False], [False, False, True, True], "mpc")
    second = rows([True, False, True, False], [False, True, False, False], "mpc+veto",
                  [False, False, False, True])[::-1]          # reversed: pairing by row order fails
    result = module.compare(first, second, "A", "C")
    assert result["success"]["cells"] == [1, 1, 1, 1]
    assert result["lost"] == [1350001] and result["prevented"] == [1350002, 1350003]
    assert result["collision"]["cells"] == [0, 2, 1, 1]
    assert result["timeout"]["cells"] == [0, 0, 1, 3]
    assert result["timeout"]["first_rate"] == 0.0 and result["timeout"]["second_rate"] == 0.25
    with pytest.raises(ValueError, match="layout"):
        module.compare(first, second[:3], "A", "C")


def test_main_writes_all_pairs(tmp_path):
    for name, values in {"A": [True, False], "B": [True, True], "C": [False, False]}.items():
        (tmp_path / name).mkdir()
        with (tmp_path / name / "episodes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["controller", "layout_id", "success", "collision", "timeout"])
            writer.writeheader()
            writer.writerows(rows(values, [not v for v in values], name))
    output = tmp_path / "compare.json"
    load("nav_compare").main(["--runs"] + [f"{n}={tmp_path / n}" for n in "ABC"] + ["--output", str(output)])
    pairs = json.loads(output.read_text())["pairs"]
    assert [(p["first"], p["second"]) for p in pairs] == [("A", "B"), ("A", "C"), ("B", "C")]
```

Acceptance: five tests pass. Known-bads: Wald interval; McNemar with `<` instead of `≤ min(b, c)`; p not
doubled; φ sign flipped; L and U formulas swapped; D = p2 − p1; pairing by row order; booleans parsed with
`bool("False")`; timeout block copied from collision. Commits: `Add failing nav compare tests`, `Add the paired nav comparison script`.

## T3d — `scripts/step_log_analysis.py`

Files (Qwen): `scripts/step_log_analysis.py` (new). Tests (Claude): `tests/test_step_log_analysis.py`.

### Interfaces

```python
NUISANCE = 0.5                               # true clearance (m) at or above which an applied change is a nuisance veto
GATE_WINDOW = 10                             # C5: steps either side of A's gate pass
def layout_episode(layout_id)                # -> {"room", "obstacle_centers", "obstacle_halves", "gates"} from challenge_layout
def true_clearance(points, layout_id)        # min over veto_gate_check.boxes(...) of box_distances, minus CONTACT
def episodes(steps)                          # group rows by (layout_id, episode) in step order -> list of lists
def summarise(steps)                         # rows of one run's steps.csv (strings) -> dict below
def cross_run_gate_vetoes(a_steps, c_steps, window=GATE_WINDOW)   # -> {layout_id: {"a_crossings", "c_applied_near"}}
OVERSPEED = 1.116                            # A2: the stopping table's top measured speed (m/s)
PRE_IMPACT = 5                               # A2: logged moves before the impact step
def step_speeds(rows)                        # one episode's rows -> 3D speed of each logged move (len(rows) - 1 values)
def crash_speeds(steps, crashed)             # crashed = set of int layout ids -> dict below
def crashed_layouts(episode_rows)            # episodes.csv rows -> {int layout_id} with collision == "True"
def main(argv=None)   # --run NAME=DIR [NAME=DIR ...] [--gate-pair A C] --output FILE; reads DIR/steps.csv, DIR/episodes.csv
```

**Added 2026-11-29 (Resolutions 10 and 11).** `steps.csv` x, y, z are the position before the step: the
move made by step t is `position[t+1] − position[t]`, speed = its 3D norm / 0.1 s, and the last row (the
impact step, in a crashed episode) has no logged move. `crash_speeds` returns `"crashes"` (crashed episodes
found in the log), `"peaks"` (`{layout_id: max of the last PRE_IMPACT speeds}`, 0.0 when the episode has
one row), `"overspeed"` (peaks strictly above OVERSPEED) and `"overspeed_share"` (None when no crashes).
`main` also writes `"crash_speeds": {name: crash_speeds(...)}` for every run (spec §8 A2: A and C side by
side). The applied rows' true clearance is taken at the row's own position (where the veto decided).

Booleans are parsed as `value == "True"`; `firing`, `step`, `episode`, `layout_id` as int; floats as float.

`summarise` returns:
- `"steps"`; `"firing_fraction"` (C4: pooled fraction of steps with `firing > 0`);
  `"episode_median_firing_fraction"` (median over episodes of each episode's `firing > 0` fraction);
- `"shadow_changed"`, `"shadow_changed_fraction"` (rows with `changed`);
- `"applied"`, `"applied_fraction"` (rows with `applied`; D1 compares D's and C's `applied_fraction`);
- `"applied_clearance": {"median", "p10", "p90"}` (true clearance of applied rows; None when none);
- `"nuisance_fraction"`: applied rows with true clearance ≥ NUISANCE divided by applied rows (None when
  none);
- `"gate_crossings"`: total of `veto_gate_check.gate_crossings({"positions": xyz of the episode, "gates":
  layout_episode(id)["gates"]})` over episodes.

`cross_run_gate_vetoes`: for every layout present in both runs (one episode each), `a_crossings` =
`gate_crossings` of A's positions (step indices k, where the pass is between steps k and k + 1);
`c_applied_near` = sorted C step indices s with `applied` and `|s − k| <= window` for some k in
`a_crossings`. C5 (T8) holds if some course A succeeds on and C loses (`nav_compare` `lost`) has a
non-empty `c_applied_near`. `main` writes `{"runs": {name: summarise(...)}, "gate_vetoes": {...}}`, the
second only with `--gate-pair`. The module imports `veto_gate_check` with the `load` helper pattern.

### Tests (literal; Claude commits these red)

```python
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from dreamnav.layouts import challenge_layout


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(episode, step, firing=0, changed=False, applied=False, x=0.0, y=0.0, layout=900500):
    return {"episode": str(episode), "layout_id": str(layout), "step": str(step), "firing": str(firing),
            "changed": str(changed), "applied": str(applied), "x": str(x), "y": str(y), "z": "1.0"}


def test_true_clearance_against_the_side_wall():
    module = load("step_log_analysis")
    width = float(challenge_layout(900_500)["room"][1])
    clearance = module.true_clearance(np.array([[0.0, width - 0.06 - 0.5, 1.5]]), 900_500)
    assert clearance[0] <= 0.5 - 0.062 + 1e-9


def test_summarise_separates_firing_shadow_and_applied(monkeypatch):
    module = load("step_log_analysis")
    monkeypatch.setattr(module, "true_clearance", lambda points, layout_id: np.array([0.1, 0.9, 2.0, 3.0][:len(points)]))
    monkeypatch.setattr(module, "layout_episode", lambda layout_id: {"gates": np.zeros((0, 3))})
    steps = [row(0, 0, 2, True, True), row(0, 1, 1, True, True), row(0, 2, 0, True, False), row(0, 3)]
    result = module.summarise(steps)
    assert result["steps"] == 4
    assert result["firing_fraction"] == 0.5 and result["episode_median_firing_fraction"] == 0.5
    assert result["shadow_changed"] == 3 and result["applied"] == 2 and result["applied_fraction"] == 0.5
    assert result["nuisance_fraction"] == 0.5          # all steps / all steps would give 0.75
    assert result["gate_crossings"] == 0


def test_episode_median_differs_from_pooled(monkeypatch):
    module = load("step_log_analysis")
    monkeypatch.setattr(module, "true_clearance", lambda points, layout_id: np.full(len(points), 1.0))
    monkeypatch.setattr(module, "layout_episode", lambda layout_id: {"gates": np.zeros((0, 3))})
    steps = [row(0, 0, 1)] + [row(1, s, int(s == 0)) for s in range(4)] + [row(2, s) for s in range(4)]
    result = module.summarise(steps)
    assert result["firing_fraction"] == pytest.approx(2 / 9)
    assert result["episode_median_firing_fraction"] == pytest.approx(0.25)


def test_cross_run_gate_vetoes(monkeypatch):
    module = load("step_log_analysis")
    monkeypatch.setattr(module, "layout_episode", lambda layout_id: {"gates": np.array([[0.0, 0.0, 0.6]])})
    xs = np.linspace(-1.0, 1.0, 21)                    # crosses x = 0 between steps 9 and 10 (x[10] = 0 exactly)
    xs[10] = 0.05
    a_steps = [row(0, s, x=float(x)) for s, x in enumerate(xs)]
    c_steps = [row(0, s, applied=s in (19, 20, 25)) for s in range(26)]   # 19: |19 - 9| = 10; 20: 11
    result = module.cross_run_gate_vetoes(a_steps, c_steps, window=10)
    assert result[900500]["a_crossings"] == [9]
    assert result[900500]["c_applied_near"] == [19]
```

The committed test file extends the block above with seven more tests (clearance at the applied row's own
position, no applied rows, `step_speeds`, two for `crash_speeds`, `crashed_layouts`, `main`); the file is
authoritative.

### Acceptance

All eleven pass. Known-bads added with A2: last move dropped (after-step reading); window of 4 or 6;
non-crashed episodes counted; horizontal-only speed; collision via `bool(str)`; clearance at the next
row's position. Known-bads: clearance without `CONTACT`; nuisance over all steps (fixture gives 0.75);
`applied` read from `changed`; booleans via `bool(str)`; median over steps instead of episodes; pooled
firing over episodes' fractions; window `<` instead of `<=` (step 19 is |19 − 9| = 10); crossings taken
from C's positions instead of A's. Commits: `Add failing step log analysis tests`,
`Add the step log analysis script`.

## T4a — arm B: route subgoals

Files (Qwen): `dreamnav/route_subgoals.py` (new). Tests (Claude): `tests/test_route_subgoals.py` (new) and
an added guard in `tests/test_no_privileged_access.py`. Live smoke: yes. Needs T3b's `set_context` call.

### Interfaces

```python
PRIVILEGED = ("map A* path", "true position")
LOOKAHEAD = 0.8
def arc_lengths(path)                                   # [N] cumulative xy length, arc[0] = 0
def point_at(path, arc)                                 # xy at arc, clamped to [0, total]; zero-length segments skipped
def project_forward(path, point, start_arc)             # arc of the closest polyline point with arc ≥ start_arc
def subgoal(path, waypoint, position, start_arc, lookahead=LOOKAHEAD)  # -> (xyz, arc)
class RouteSubgoalController(Controller):
    uses_route = True
    privileged = PRIVILEGED
    def __init__(self, *args, **kwargs)                 # name must be "mpc+subgoal"
    def reset(self)                                     # super().reset(); leg = None; arc = 0.0; current_subgoal = None
    def set_context(self, env, info)                    # leg change (info["waypoints_reached"] != leg) → arc = 0
    def act(self, obs)                                  # obs' = obs copy with obs'[41:44] = subgoal − position
    def update(self, obs, action, info)                 # super().update(self.substituted, action, info)
```

`subgoal`: `arc = project_forward(path, position[:2], start_arc)`; if `arc + lookahead >= total` return
`(waypoint copy, arc)`; else `(np.array([*point_at(path, arc + lookahead), waypoint[2]]), arc)`.
`set_context` stores `env.paths[leg]`, `env.goals[leg]` and `info["position"]` (a copy). `act` computes
`current_subgoal, self.arc = subgoal(...)`, sets `self.substituted` and returns `super().act(substituted)`.
`RouteSubgoalController` is constructed only by `evaluate` (T3b) and is not scanned by the privilege guard
by design: its privilege is declared in `summary.json["privileged"]`.

### Tests (literal; Claude commits these red)

`tests/test_route_subgoals.py`:

```python
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dreamnav import route_subgoals as R
from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.env import DreamNavEnv
from dreamnav.evaluate import evaluate
from dreamnav.model import GRUWorldModel

PATH = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
SMALL = dict(horizon=2, candidates=4, elites=2, iterations=1)


def test_arc_and_point_at():
    assert R.arc_lengths(PATH).tolist() == [0.0, 1.0, 2.0]
    assert R.point_at(PATH, 1.5) == pytest.approx([1.0, 0.5])
    assert R.point_at(PATH, 5.0) == pytest.approx([1.0, 1.0])
    assert R.point_at(PATH, -1.0) == pytest.approx([0.0, 0.0])
    duplicate = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    assert R.point_at(duplicate, 0.5) == pytest.approx([0.5, 0.0])


def test_project_forward_is_monotone():
    assert R.project_forward(PATH, np.array([0.5, 0.2]), 0.0) == pytest.approx(0.5)
    assert R.project_forward(PATH, np.array([0.5, 0.2]), 1.2) == pytest.approx(1.2)
    assert R.project_forward(PATH, np.array([1.3, 0.6]), 0.0) == pytest.approx(1.6)


def test_subgoal_lookahead_and_end():
    point, arc = R.subgoal(PATH, np.array([1.0, 1.0, 1.4]), np.array([0.0, 0.0, 1.0]), 0.0, 0.8)
    assert point == pytest.approx([0.8, 0.0, 1.4]) and arc == pytest.approx(0.0)
    point, arc = R.subgoal(PATH, np.array([1.0, 1.0, 1.4]), np.array([0.5, 0.0, 1.0]), 0.0, 0.8)
    assert point == pytest.approx([1.0, 0.3, 1.4]) and arc == pytest.approx(0.5)
    point, arc = R.subgoal(PATH, np.array([1.0, 1.0, 1.4]), np.array([1.0, 0.5, 1.0]), 0.0, 0.8)
    assert point == pytest.approx([1.0, 1.0, 1.4]) and arc == pytest.approx(1.5)


def checkpoint_file(tmp_path):
    torch.manual_seed(0)
    checkpoint = tmp_path / "world.pt"
    torch.save({"model": GRUWorldModel().state_dict(), "env_config": asdict(EnvConfig()), "train_transitions": 0}, checkpoint)
    return checkpoint


def test_arc_is_carried_position_is_copied_and_update_sees_the_substituted_obs(tmp_path):
    controller = R.RouteSubgoalController("mpc+subgoal", EnvConfig(scenario="challenge"), checkpoint_file(tmp_path),
                                          MPCConfig(**SMALL))
    acted, observed = [], []
    controller.planner.act = lambda obs: acted.append(obs.copy()) or np.zeros(4, dtype=np.float32)
    controller.planner.observe_transition = lambda obs, action, goal_changed=False: observed.append(obs.copy())
    env = SimpleNamespace(paths=[PATH], goals=np.array([[1.0, 1.0, 1.4]]))
    obs = np.zeros(44, dtype=np.float32)
    obs[:32] = 5.0
    controller.reset()
    info = {"position": np.array([0.0, 0.0, 1.0]), "waypoints_reached": 0, "goal_changed": False}
    controller.set_context(env, info)
    info["position"][:] = [1.0, 0.5, 1.0]               # a stored reference would see this; the copy must not
    action = controller.act(obs)
    assert acted[-1][41:44] == pytest.approx([0.8, 0.0, 0.4], abs=1e-6)
    controller.update(obs, action, info)
    assert observed[-1][41:44] == pytest.approx(acted[-1][41:44])
    controller.set_context(env, {"position": np.array([1.0, 0.5, 1.0]), "waypoints_reached": 0})
    controller.act(obs)
    assert controller.arc == pytest.approx(1.5)
    controller.set_context(env, {"position": np.array([0.0, 0.0, 1.0]), "waypoints_reached": 0})
    controller.act(obs)                                 # same leg: the stored arc 1.5 is the floor
    assert controller.arc == pytest.approx(1.5)
    assert acted[-1][41:44] == pytest.approx([1.0, 1.0, 0.4], abs=1e-6)


def test_controller_substitutes_goal_and_resets_arc_on_leg_change(tmp_path):
    config = EnvConfig(scenario="challenge")
    controller = R.RouteSubgoalController("mpc+subgoal", config, checkpoint_file(tmp_path), MPCConfig(**SMALL))
    seen = []
    controller.planner.act = lambda obs: seen.append(obs.copy()) or np.zeros(4, dtype=np.float32)
    env = DreamNavEnv(config)
    try:
        obs, info = env.reset(seed=900_500)
        controller.reset()
        controller.set_context(env, info)
        controller.act(obs)
        expected, _ = R.subgoal(env.paths[0], env.goals[0], info["position"], 0.0)
        assert seen[0][41:44] == pytest.approx(expected - info["position"], abs=1e-5)
        assert seen[0][:41].tolist() == obs[:41].tolist()
        assert controller.last_record["subgoal"] == pytest.approx(expected)
        controller.arc = 0.7
        controller.set_context(env, dict(info, waypoints_reached=1))
        assert controller.arc == 0.0
    finally:
        env.close()
    assert R.RouteSubgoalController.privileged == ("map A* path", "true position")


def test_summary_declares_the_privilege(tmp_path):
    result = evaluate(EnvConfig(scenario="challenge", max_steps=3), tmp_path / "out", ["mpc+subgoal"],
                      checkpoint_file(tmp_path), mpc_config=MPCConfig(**SMALL), episodes=1, split="train",
                      layout_offset=900_500)
    assert result["privileged"] == ["map A* path", "true position"] and result["arm"] == "mpc+subgoal"
```

Added to `tests/test_no_privileged_access.py` (guard 2, validated on both fixtures):

```python
def position_subscripts(source, class_name):
    tree = ast.parse(source)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for inner in ast.walk(node):
                if (isinstance(inner, ast.Subscript) and isinstance(inner.slice, ast.Constant)
                        and inner.slice.value == "position"):
                    found.append(inner.lineno)
                elif isinstance(inner, ast.Attribute) and inner.attr == "paths":
                    found.append(inner.lineno)
                elif (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
                      and inner.func.attr == "get" and inner.args and isinstance(inner.args[0], ast.Constant)
                      and inner.args[0].value == "position"):
                    found.append(inner.lineno)
    return found


def test_position_guard_known_good_and_known_bad():
    good = "class Controller:\n    def act(self, obs, info):\n        return obs\n"
    bads = ["class Controller:\n    def act(self, obs, info):\n        return info['position']\n",
            "class Controller:\n    def act(self, obs, info):\n        return info.get('position')\n",
            "class Controller:\n    def act(self, obs, env):\n        return env.paths\n"]
    assert position_subscripts(good, "Controller") == []
    for bad in bads:
        assert position_subscripts(bad, "Controller") == [3]
    assert position_subscripts(bads[0], "Other") == []


def test_controllers_do_not_read_true_position():
    root = Path(__file__).parents[1] / "dreamnav"
    assert position_subscripts((root / "evaluate.py").read_text(), "Controller") == []
    assert position_subscripts((root / "planner.py").read_text(), "CEMPlanner") == []
```

(`ast` and `Path` are already imported there: `tests/test_no_privileged_access.py:1-2`.)
The guard is class-scoped on purpose: `run_episode`'s existing visualization read of `info["position"]`
(outside the classes) is allowed.

### Acceptance

1. All new tests pass; full suite passes.
2. Known-bads, each killed by a named test: arc not monotone (projection over the whole path,
   `test_project_forward_is_monotone`); lookahead measured from the path start (mid-path case
   (0.5, 0, 1) → (1.0, 0.3, z)); arc not carried across steps (third `act` of
   `test_arc_is_carried_…`); subgoal z from the drone; leg change not resetting the arc; `update` passing
   the raw obs (`observed` spy); `set_context` storing a reference to `info["position"]` (in-place
   mutation in `test_arc_is_carried_…`); the substitution also overwriting `obs[:41]`; `privileged` not
   written to the summary; `Controller.act` reading `info['position']`, `info.get('position')` or
   `env.paths` (guard 2 must go red; run these for real in the scratch tree).
3. Live smoke: `--controllers mpc+subgoal --world $L5/world-cal.pt --stop-table $ST --step-log` on the
   standard smoke course; record outcome, waypoints, latency p95, and that `subgoal_*` columns are finite
   and `summary.json["privileged"] == ["map A* path", "true position"]`. Output `/tmp/p05-smoke-subgoal`;
   freeze the log: `cp /tmp/p05-smoke-subgoal/steps.csv ~/dreamnav-golden/p05/smoke-B-steps.csv`
   (re-diffed after T6b).

Commits: `Add failing route subgoal tests`, `Add the route-subgoal arm`.

## T4b — fly A and B (Claude)

1. Prescan: `$PY scripts/prescan_layouts.py --split val --start 350000 --count 75 --search 0` must print
   `"span_start": 350000` and no failures; otherwise stop for the user.
2. Confirm spec §2's checkpoint for A/B/C is `$L5/world-cal.pt` and record its sha256.
3. Smoke arm A first: `$PY -m dreamnav evaluate --scenario challenge --controllers mpc --world $L5/world-cal.pt
   --stop-table $ST --step-log --split train --layout-offset 900500 --episodes 1 --output /tmp/p05-smoke-A`;
   check `summary.json["checkpoint_sha256"]` equals step 2's sha256, `summary.json["veto"]["stop_table_sha256"]`
   equals `sha256sum $ST`, and `steps.csv` has exactly as many rows as `duration_s × 10` (steps flown);
   `vetoed_steps` is 0. Record in `results.md`.
4. A: `$PY -m dreamnav evaluate --scenario challenge --controllers mpc --world $L5/world-cal.pt
   --stop-table $ST --step-log --split val --layout-offset 350000 --episodes 75 --seed 0 --output runs/phase05/A`.
   B: the same with `--controllers mpc+subgoal --output runs/phase05/B`.
5. Check: each `episodes.csv` has 75 rows, `layout_id` 1350000–1350074; `summary.json["arm"]` matches.
   `$PY scripts/nav_compare.py --runs A=runs/phase05/A B=runs/phase05/B --output runs/phase05/compare-AB.json`.
   B1/B2 results are written to predictions part 5 only in T8 (no tuning between arms).

## T5 — fly C (Claude; dropped second)

No parameter changes after A or B have been seen (margin 0.057, stop table from T0).

1. Smoke (one train episode, not the flight): `$PY -m dreamnav evaluate --scenario challenge --controllers
   mpc+veto --world $L5/world-cal.pt --stop-table $ST --step-log --split train --layout-offset 900500
   --episodes 1 --output /tmp/p05-smoke-C`. Apply T4b step 3's checks, except that `vetoed_steps` may be > 0.
2. Flight (the 75 validation courses): `$PY -m dreamnav evaluate --scenario challenge --controllers mpc+veto
   --world $L5/world-cal.pt --stop-table $ST --step-log --split val --layout-offset 350000 --episodes 75
   --seed 0 --output runs/phase05/C`.
3. Apply T4b step 5's checks to `runs/phase05/C`: 75 rows, `layout_id` 1350000–1350074, and `arm` matches.
   Then run `$PY scripts/nav_compare.py --runs A=runs/phase05/A C=runs/phase05/C --output
   runs/phase05/compare-AC.json`. A flight with `--split train` or `--episodes 1` under `runs/phase05/C` is a
   failed task, not a result.

## T6a — lead calibration

Files (Qwen): `dreamnav/calibrate.py`, `dreamnav/cli.py`. Tests (Claude): `tests/test_calibrate_lead.py`.

### Interfaces

```python
def one_step_lead_logits(model, episodes)   # -> (logits [N], labels [N]) teacher-forced over segments(ep), chunks of 128,
                                            #    labels = lead_labels(ep["collisions"], model.lead_steps)[begin:end]
def calibrate_lead(world, data, output)     # -> metadata dict written to output
```

`calibrate_lead`: refuses an existing `output` (FileExistsError), a checkpoint without `collision_a`
(ValueError containing `calibrate`), `lead_steps` None (ValueError containing `lead`), `lead_a` already
present (ValueError containing `lead_a`); reads data with `_read_validation_data`; `a, b =
fit_platt(logits, labels)`; `a <= 0` → ValueError containing `slope`; writes the checkpoint dict unchanged
plus `lead_a`, `lead_b`, `lead_calibration = {"data": [str], "windows": N, "positives": int,
"lead_steps": int}`. CLI: `dreamnav calibrate --lead --world X --data DIR [DIR ...] --output Y` (`--lead`
with `--ensemble` → argparse error).

`cli.py`: the calibrate subparser gains `--lead` (store_true). Dispatch: `if args.lead:` — `args.ensemble`
set → `parser.error("--lead needs --world")`; else `result = calibrate_lead(args.world, args.data,
args.output)` imported inside the branch as `from .calibrate import calibrate_lead`.

### Tests (literal; Claude commits these red)

`tests/test_calibrate_lead.py` (fixtures pinned from `tests/test_calibrate.py:21-59`: `write_val(root,
world=None, slope=3.0, lengths=(80,) * 6, first_id=1_000_100, manifest=None, **override)` writes
`root/val` and returns `root`; `save_world` is adapted below to build a lead head):

```python
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

import dreamnav.calibrate as calibrate_module
import dreamnav.cli
from dreamnav.calibrate import calibrate_lead, one_step_logits
from dreamnav.config import EnvConfig
from dreamnav.data import lead_labels, read_episodes, segments
from dreamnav.model import GRUWorldModel, load_world_model


def save_world(path, seed=0, lead_steps=5, **extra):
    torch.manual_seed(seed)
    model = GRUWorldModel(lead_steps=lead_steps)
    with torch.no_grad():
        model.collision.weight.mul_(8)
        if lead_steps is not None:
            model.lead.weight.mul_(8)
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_layout_ids": [0, 1],
                "val_layout_ids": [1_000_000], "train_transitions": 100, "seed": seed, "lead_steps": lead_steps}
               | extra, path)
    return path


def write_val(root, world=None, slope=3.0, lengths=(80,) * 6, first_id=1_000_100, manifest=None, **override):
    directory = root / "val"
    directory.mkdir(parents=True)
    rng = np.random.default_rng(first_id)
    episodes = []
    for length in lengths:
        obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
        ended = np.zeros(length, dtype=bool)
        ended[-1] = True
        changed = np.zeros(length, dtype=bool)
        changed[length // 2] = True
        episodes.append({"observations": obs[:-1], "next_observations": obs[1:],
                         "actions": rng.uniform(-1, 1, (length, 4)).astype(np.float32),
                         "collisions": np.zeros(length, dtype=bool), "goal_changed": changed,
                         "terminated": ended, "truncated": np.zeros(length, dtype=bool),
                         "sensor_validity": np.ones((length, 32), dtype=bool)})
    if world is not None:
        z = one_step_logits(load_world_model(world)[0], episodes)[0].double().numpy()
        flags = rng.random(len(z)) < 1 / (1 + np.exp(-slope * (z - np.median(z))))
        offset = 0
        for ep in episodes:
            ep["collisions"] = flags[offset:offset + len(ep["actions"])]
            offset += len(ep["actions"])
    for index, ep in enumerate(episodes):
        np.savez(directory / f"episode-{index:06d}.npz", layout_id=np.array(first_id + index), **ep)
    config = asdict(EnvConfig()) | override
    (directory / "manifest.json").write_text(json.dumps({"env_config": config, "split": "val"} | (manifest or {})))
    return root


def calibrated(tmp_path, lead_steps=5):
    path = tmp_path / "world-cal.pt"
    save_world(path, 0, lead_steps=lead_steps, collision_a=1.0, collision_b=0.0, risk_threshold=0.5)
    return path


def test_refusals(tmp_path):
    data = write_val(tmp_path / "val", calibrated(tmp_path), 1.0, [30, 30])
    save_world(tmp_path / "raw.pt", 0, lead_steps=5)
    with pytest.raises(ValueError, match="calibrate"):
        calibrate_lead(tmp_path / "raw.pt", [data], tmp_path / "o1.pt")
    (tmp_path / "n").mkdir()
    no_head = calibrated(tmp_path / "n", lead_steps=None)
    with pytest.raises(ValueError, match="lead"):
        calibrate_lead(no_head, [data], tmp_path / "o2.pt")
    existing = tmp_path / "exists.pt"
    existing.write_text("x")
    with pytest.raises(FileExistsError):
        calibrate_lead(calibrated(tmp_path), [data], existing)


def test_writes_lead_keys_and_keeps_collision_keys(tmp_path, monkeypatch):
    world = calibrated(tmp_path)
    data = write_val(tmp_path / "val", world, 1.0, [30, 30])
    captured = {}

    def fake_fit(logits, labels):
        captured["logits"] = torch.as_tensor(logits).flatten()
        captured["labels"] = np.asarray(labels)
        return 2.0, -1.0
    monkeypatch.setattr(calibrate_module, "fit_platt", fake_fit)
    calibrate_lead(world, [data], tmp_path / "out.pt")
    saved = torch.load(tmp_path / "out.pt", weights_only=False)
    original = torch.load(world, weights_only=False)
    assert (saved["lead_a"], saved["lead_b"]) == (2.0, -1.0)
    assert saved["collision_a"] == original["collision_a"] and saved["risk_threshold"] == original["risk_threshold"]
    assert saved["collision_b"] == original["collision_b"]
    assert all(torch.equal(saved["model"][k], original["model"][k]) for k in original["model"])
    episodes = read_episodes(Path(data) / "val")
    expected = sum(int(lead_labels(ep["collisions"], 5)[b:e].sum()) for ep in episodes for b, e in segments(ep))
    assert int(captured["labels"].sum()) == expected == saved["lead_calibration"]["positives"]
    model = load_world_model(world)[0]
    with torch.inference_mode():
        reference = torch.cat([model(torch.tensor(ep["observations"][None, b:e]), torch.tensor(ep["actions"][None, b:e]),
                                     return_lead=True)[3].flatten() for ep in episodes for b, e in segments(ep)])
    torch.testing.assert_close(captured["logits"].float(), reference.float())
    with pytest.raises(ValueError, match="lead_a"):
        calibrate_lead(tmp_path / "out.pt", [data], tmp_path / "again.pt")


def test_negative_slope_refused(tmp_path, monkeypatch):
    world = calibrated(tmp_path)
    data = write_val(tmp_path / "val", world, 1.0, [30, 30])
    monkeypatch.setattr(calibrate_module, "fit_platt", lambda logits, labels: (-1.0, 0.0))
    with pytest.raises(ValueError, match="slope"):
        calibrate_lead(world, [data], tmp_path / "out.pt")


def test_cli_lead_dispatch_and_ensemble_refusal(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(calibrate_module, "calibrate_lead", lambda world, data, output: calls.append((world, data, output)) or {})
    monkeypatch.setattr(sys, "argv", ["dreamnav", "calibrate", "--lead", "--world", "w.pt", "--data", "d1", "d2",
                                      "--output", "o.pt"])
    dreamnav.cli.main()
    assert calls == [("w.pt", ["d1", "d2"], "o.pt")]
    monkeypatch.setattr(sys, "argv", ["dreamnav", "calibrate", "--lead", "--ensemble", "a.pt", "b.pt", "--data", "d",
                                      "--output", "o.pt"])
    with pytest.raises(SystemExit) as stop:
        dreamnav.cli.main()
    assert stop.value.code == 2 and len(calls) == 1
```

Acceptance: tests pass. Known-bads: collision logits instead of lead logits; labels from
`lead_labels(c, 1)`; labels not sliced per segment; collision keys (`collision_a`, `collision_b`,
`risk_threshold`) overwritten; existing output overwritten; missing `a <= 0` check; `--lead` ignored by
the CLI (plain `calibrate` runs); `--lead --ensemble` running `ensemble_threshold`. Run (Claude), with
spec §2.2 task 6(a)'s VAL4:
`$PY -m dreamnav calibrate --lead --world $L5/world-cal.pt --data data/val-sparse-v2 data/val-challenge-v2 data/val-mpc-sparse data/val-mpc-challenge --output $L5/world-cal-lead.pt`.
Commits: `Add failing lead calibration tests`, `Add lead-head calibration`.

## T6b — planner lead path and the D controller

Files (Qwen): `dreamnav/planner.py`, `dreamnav/evaluate.py`. Tests (Claude): `tests/test_planner_lead.py`
(new). Live smoke and latency: yes.

### Interfaces

```python
class CEMPlanner:
    def __init__(self, model, env_config, config=None, seed=0, calibration=None, risk_threshold=None,
                 disagreement_weight=0.0, lead_calibration=None)
    # lead_calibration=(a, b) needs exactly one member with lead_steps set (ValueError containing "lead");
    # attributes rollout_leads (None or tensor [n, horizon]) and last_lead_alarm (float, NaN when unknown)
    def _member_rollout(self, model, hidden, a, b, observation, actions, n, horizon, return_lead=False)
    # return_lead=True: 5th value, leads [n, horizon] = sigmoid(lead_a · lead_logit + lead_b)
```

1. `_rollout` still returns its 3-tuple; with `lead_calibration` set it calls member 0 with
   `return_lead=True` (using `model.step(..., return_lead=True)`) and stores `self.rollout_leads`.
2. `act`: where `best_risk` is taken, also `best_lead = float(self.rollout_leads[winner].max())` when lead
   is on. On success `self.last_lead_alarm = best_lead` (NaN when lead is off); every fallback sets NaN.
   `reset()` sets `last_lead_alarm = nan`, `rollout_leads = None`.
3. With `lead_calibration=None` nothing else changes: same random draws, same actions.
4. `evaluate.py`: remove T3b's `NotImplementedError("T6b")`; `mpc+lead-veto` passes
   `lead_calibration=(lead_a, lead_b)`; `summary.json["lead"]` filled.

### Tests (literal; Claude commits these red)

```python
from dataclasses import asdict
import math

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.model import GRUWorldModel
from dreamnav.planner import CEMPlanner

SMALL = MPCConfig(horizon=3, candidates=8, elites=2, iterations=2)


def model(lead_steps=5):
    torch.manual_seed(0)
    return GRUWorldModel(lead_steps=lead_steps).eval()


def observation():
    obs = np.zeros(44, dtype=np.float32)
    obs[:32] = 5.0
    obs[41:44] = [1.0, 0.0, 0.0]
    return obs


def test_lead_path_does_not_change_actions():
    plain = CEMPlanner([model()], EnvConfig(), SMALL, seed=3)
    leaded = CEMPlanner([model()], EnvConfig(), SMALL, seed=3, lead_calibration=(1.0, 0.0))
    for planner in (plain, leaded):
        planner.reset()
    for _ in range(4):
        a, b = plain.act(observation()), leaded.act(observation())
        assert a.tolist() == b.tolist()
        plain.observe_transition(observation(), a)
        leaded.observe_transition(observation(), b)
    assert math.isnan(plain.last_lead_alarm) and plain.rollout_leads is None


def test_alarm_applies_the_calibration():
    planner = CEMPlanner([model()], EnvConfig(), SMALL, seed=3, lead_calibration=(0.0, 0.0))
    planner.reset()
    planner.act(observation())
    assert planner.last_lead_alarm == pytest.approx(0.5)
    planner = CEMPlanner([model()], EnvConfig(), SMALL, seed=3, lead_calibration=(0.0, 3.0))
    planner.reset()
    planner.act(observation())
    assert planner.last_lead_alarm == pytest.approx(1 / (1 + math.exp(-3.0)))
    planner.act(np.full(44, np.nan, dtype=np.float32))
    assert math.isnan(planner.last_lead_alarm)


@torch.inference_mode()
def test_alarm_equals_the_winning_sequence_rollout():
    member = model()
    planner = CEMPlanner([member], EnvConfig(), SMALL, seed=3, lead_calibration=(1.0, 0.0))
    planner.reset()
    for _ in range(2):                                  # a non-empty hidden state
        planner.observe_transition(observation(), planner.act(observation()))
    hidden = planner.hiddens[0]
    action = planner.act(observation())
    assert np.isfinite(planner.last_lead_alarm)
    sequence = torch.cat([torch.as_tensor(action)[None], planner.mean[:-1]], 0)
    x, alarm = torch.as_tensor(observation())[None], -1.0
    for k in range(SMALL.horizon):
        prediction, _, hidden, lead = member.step(x, sequence[k][None], hidden, return_lead=True)
        alarm = max(alarm, float(torch.sigmoid(lead).max()))
        x = torch.nan_to_num(prediction)
    assert planner.last_lead_alarm == pytest.approx(alarm, abs=1e-6)


def test_risk_fallback_clears_the_alarm():
    planner = CEMPlanner([model()], EnvConfig(), SMALL, seed=3, lead_calibration=(1.0, 0.0))
    planner.reset()
    planner.act(observation())
    assert np.isfinite(planner.last_lead_alarm)
    planner.risk_threshold = -1.0                       # every risk is above it
    assert planner.act(observation()).tolist() == [0.0, 0.0, 0.0, 0.0]
    assert planner.fallback_reasons["risk_above_threshold"] == 1
    assert math.isnan(planner.last_lead_alarm)


def test_lead_needs_one_member_with_a_head():
    with pytest.raises(ValueError, match="lead"):
        CEMPlanner([model(None)], EnvConfig(), SMALL, lead_calibration=(1.0, 0.0))
    with pytest.raises(ValueError, match="lead"):
        CEMPlanner([model(), model()], EnvConfig(), SMALL, lead_calibration=(1.0, 0.0))
```

Plus, appended to `tests/test_fix_controllers.py`:

```python
def test_lead_veto_gates_on_the_threshold(tmp_path):
    checkpoint = world(tmp_path, 5, lead_a=1.0, lead_b=0.0)
    controller = Controller("mpc+lead-veto", EnvConfig(), checkpoint, MPCConfig(**SMALL),
                            stop_table=table(tmp_path), lead_threshold=0.5)
    controller.reset()
    spied(controller, alarm=0.9)
    assert controller.act(wall_obs()) == pytest.approx([0, 0, 0, 0], abs=1e-6)
    spied(controller, alarm=0.1)
    assert controller.act(wall_obs()).tolist() == FORWARD.tolist()
    assert controller.last_record["changed"] and controller.last_record["lead_alarm"] == 0.1
    spied(controller, alarm=0.5)
    assert controller.act(wall_obs()) == pytest.approx([0, 0, 0, 0], abs=1e-6)
    spied(controller, alarm=float("nan"))
    assert controller.act(wall_obs()).tolist() == FORWARD.tolist()
    assert controller.vetoed_steps == 2


def test_lead_veto_identities_on_a_real_planner(tmp_path):
    checkpoint = world(tmp_path, 5, lead_a=1.0, lead_b=0.0)

    def actions(name, threshold=None):
        controller = Controller(name, EnvConfig(), checkpoint, MPCConfig(**SMALL), stop_table=table(tmp_path),
                                lead_threshold=threshold)
        controller.reset()
        inner = controller.planner.act                  # the real planner runs (draws, lead alarm); the bias
        controller.planner.act = lambda o: np.clip(inner(o) + FORWARD, -1, 1)   # makes the wall steps vetoable
        far = wall_obs()
        far[:32] = 5.0
        out = []
        for obs in (far, wall_obs(), wall_obs()):
            action = controller.act(obs)
            out.append(np.asarray(action).tolist())
            controller.update(obs, action, {"goal_changed": False})
        return out
    a, c = actions("mpc"), actions("mpc+veto")
    assert a != c                                       # the veto acts on the wall steps
    assert actions("mpc+lead-veto", float("inf")) == a
    assert actions("mpc+lead-veto", 0.0) == c
```

### Acceptance

1. Tests pass; full suite passes; G2 both scenarios equals the goldens (lead off is bit-identical).
2. Known-bads: lead read from the mean candidate or from the last iteration's elite instead of the
   best-scoring winner (`test_alarm_equals_the_winning_sequence_rollout`); last horizon step instead of
   max; uncalibrated sigmoid; alarm kept from the previous step on the risk or no-valid fallback; an extra
   RNG draw on the lead path (actions differ); `_rollout` returning 4 values (`tests/test_ensemble.py` must
   stay green); NaN alarm applying the veto; `>` instead of `>=` against τ (τ = 0 identity and the 0.5 case).
3. Live smoke + latency: `--controllers mpc+lead-veto --world $L5/world-cal-lead.pt --stop-table $ST
   --lead-threshold 0.5 --step-log` on the standard smoke course (0.5 is a smoke value only, not τ);
   `latency_p95_ms ≤ 100` (spec); `lead_alarm` finite on non-fallback steps. A p95 above 100 ms → stop
   for the user.
4. B and C unchanged by T6b: rerun the T3b smoke (C, output `/tmp/p05-smoke-veto-2`) and the T4a smoke
   (B, output `/tmp/p05-smoke-subgoal-2`) with the same commands, then
   `diff ~/dreamnav-golden/p05/smoke-C-steps.csv /tmp/p05-smoke-veto-2/steps.csv` and
   `diff ~/dreamnav-golden/p05/smoke-B-steps.csv /tmp/p05-smoke-subgoal-2/steps.csv` both print nothing
   (`lead_alarm` is NaN in both before and after; any difference is a T6b regression, fixed before T6c).

Commits: `Add failing planner lead tests`, `Read the lead head in the planner and wire the lead-gated veto`.

## T6c — D0 threshold

Files (Qwen): `scripts/lead_threshold.py` (new). Tests (Claude): `tests/test_lead_threshold.py` (new).
Run: Claude.

### Interfaces

```python
HORIZON = 10
def label_steps(lead_steps, horizon=HORIZON)        # -> horizon + lead_steps - 1 (14 for lead 5)
def alarm_windows(model, episode, a, b, horizon=HORIZON)
    # -> (alarms [m], labels [m] bool, starts [m] int) for one episode, incremental hidden state
def threshold_rule(alarms, labels, minimum_positives=50)  # -> {"threshold", "positives", "windows", "flag_rate"}
def main(argv=None)   # --world FILE (calibrated with lead keys) --data DIR [DIR ...] --split val --output FILE
```

1. `alarm_windows` reads `observations`, `actions`, `collisions`, `goal_changed`. The hidden state starts
   at None and, after window t, steps once on the real `(obs[t], action[t])`; it resets to None when
   `goal_changed[t]` (so window t + 1 starts fresh after a goal change). Window t: `n = min(horizon, T − t)`;
   skipped if `goal_changed[t:t + n - 1].any()`; open-loop rollout from `obs[t]` with the logged actions
   `t … t + n − 1`, each step `model.step(x, action, hidden, return_lead=True)`, feeding the prediction
   back as `x`; alarm = max `sigmoid(a · lead + b)`. Label = `lead_labels(collisions, label_steps(...))[t]`.
2. `main`: `--split test` → `SystemExit` via argparse choices (`["val"]` only); episodes whose collision
   flags are not only at the last step are skipped and counted (`"skipped_label_violations"`); writes
   `threshold_rule(...)` plus `{"world", "world_sha256", "data", "skipped_label_violations", "label_steps"}`.
3. `threshold_rule`: k = `labels.sum()`; k < `minimum_positives` → ValueError containing `positives`;
   threshold = `np.sort(alarms)[::-1][k - 1]`; `flag_rate` = mean(alarms ≥ threshold).

### Tests (literal; Claude commits these red)

```python
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.model import GRUWorldModel


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def episode(length=25, goal_change=8, crash=True):
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(length, 44)).astype(np.float32)
    obs[:, :32] = np.abs(obs[:, :32]) + 0.5
    collisions = np.zeros(length, dtype=bool)
    collisions[-1] = crash
    goal_changed = np.zeros(length, dtype=bool)
    goal_changed[goal_change] = True
    return {"observations": obs, "actions": rng.uniform(-1, 1, size=(length, 4)).astype(np.float32),
            "collisions": collisions, "goal_changed": goal_changed}


@torch.inference_mode()
def brute_alarm(model, ep, t, a, b, horizon=10):
    begin = max([0] + [s + 1 for s in np.flatnonzero(ep["goal_changed"][:t])])
    hidden = None
    for s in range(begin, t):
        _, _, hidden = model.step(torch.as_tensor(ep["observations"][s])[None], torch.as_tensor(ep["actions"][s])[None], hidden)[:3]
    x, best = torch.as_tensor(ep["observations"][t])[None], -1.0
    for k in range(min(horizon, len(ep["actions"]) - t)):
        x, _, hidden, lead = model.step(x, torch.as_tensor(ep["actions"][t + k])[None], hidden, return_lead=True)
        best = max(best, float(torch.sigmoid(a * lead + b).max()))
    return best


def test_label_steps_pin():
    assert load("lead_threshold").label_steps(5) == 14


def test_incremental_hidden_matches_brute_force():
    torch.manual_seed(0)
    model = GRUWorldModel(lead_steps=5).eval()
    ep = episode()
    alarms, labels, starts = load("lead_threshold").alarm_windows(model, ep, 1.5, -0.2)
    assert starts.tolist() == list(range(9, 25))
    for alarm, t in zip(alarms, starts):
        assert alarm == pytest.approx(brute_alarm(model, ep, int(t), 1.5, -0.2), abs=1e-5)
    assert labels.tolist() == [t >= 25 - 14 for t in starts.tolist()]


def test_threshold_rule():
    module = load("lead_threshold")
    result = module.threshold_rule(np.array([0.9, 0.8, 0.7, 0.1]), np.array([1, 0, 1, 0], dtype=bool), minimum_positives=2)
    assert result["threshold"] == 0.8 and result["positives"] == 2 and result["flag_rate"] == 0.5
    with pytest.raises(ValueError, match="positives"):
        module.threshold_rule(np.array([0.9, 0.1]), np.array([1, 0], dtype=bool), minimum_positives=2)


def test_main_refuses_test_split(tmp_path):
    with pytest.raises(SystemExit):
        load("lead_threshold").main(["--world", "w.pt", "--data", "d", "--split", "test", "--output", str(tmp_path / "o.json")])
```

Window membership: the goal change is at step 8, so window t is skipped iff `t <= 8 <= t + n - 2`; for
t ≤ 8, n = 10 and every such window is skipped, so the kept starts are 9…24. The crash is at step 24, so
labels are true for t ≥ 24 − 13 = 11.

### Acceptance

1. Tests pass. Known-bads: label `lead_labels(c, 15)` or `(c, 5)`; hidden not reset after a goal change;
   hidden warmed with predictions instead of real steps; alarm from the last step instead of the max;
   uncalibrated sigmoid; `goal_changed[t:t + n]` (one step too many); k-th smallest; `>` in `flag_rate`;
   label-violation episodes kept.
2. Run (Claude, only after P is committed): `$PY scripts/lead_threshold.py --world $L5/world-cal-lead.pt
   --data data/val-mpc-sparse data/val-mpc-challenge --split val --output runs/phase05/lead-threshold.json`
   (spec §2.2 task 6(b)). Manifests: `val-mpc-sparse` has 0 collision episodes of 109 and
   `val-mpc-challenge` 169 of 180, so every positive window comes from challenge; the sparse windows only
   add negatives (recorded with τ). Fewer than
   50 positives → stop for the user (D cannot be flown as specified). τ, k, windows, skipped count and the
   json sha256 go to `results.md` before T7.

Commits: `Add failing lead threshold tests`, `Add the D0 threshold script`.

## T7 — fly D (Claude; dropped first)

τ is copied from the json and never retyped by hand: `TAU=$(jq -r .threshold runs/phase05/lead-threshold.json)`.
The T6b smoke already covered one D episode on train 900500.

1. Flight (the 75 validation courses): `$PY -m dreamnav evaluate --scenario challenge --controllers
   mpc+lead-veto --world $L5/world-cal-lead.pt --stop-table $ST --lead-threshold $TAU --step-log --split val
   --layout-offset 350000 --episodes 75 --seed 0 --output runs/phase05/D`.
2. Apply T4b step 5's checks to `runs/phase05/D`: 75 rows, `layout_id` 1350000–1350074, `arm` matches, and
   `summary.json["checkpoint_sha256"]` equals `sha256sum $L5/world-cal-lead.pt`. A run with `--split train`
   or `--episodes 1` under `runs/phase05/D` is a failed task, not a result.

## T8 — results, figure, docs, gates, merge (Claude)

1. `$PY scripts/nav_compare.py --runs A=runs/phase05/A B=runs/phase05/B C=runs/phase05/C D=runs/phase05/D
   --output runs/phase05/compare.json` (six pairs; fewer runs if dropped) and
   `$PY scripts/step_log_analysis.py --run A=runs/phase05/A B=runs/phase05/B C=runs/phase05/C D=runs/phase05/D
   --gate-pair A C --output runs/phase05/steps-summary.json`. C4 = C's `firing_fraction` (band 0.10–0.30;
   `applied_fraction` and `episode_median_firing_fraction` reported beside it); C5 = some id in the A-vs-C
   `lost` list with non-empty `gate_vetoes[id]["c_applied_near"]`; D1 = D's `applied_fraction` ≤ 0.5 × C's
   (applied, not shadow, changes); C2 = the A-vs-C `timeout` block (McNemar p < 0.05, C more).
2. Fill every part 5 `Result:` line (S0, B1, B2, C1–C5, D0–D3) from those files; a prediction not
   testable because its arm was dropped says so.
3. `results.md`: a "Phase 05" section (LF) — stopping table, blind zone, per-arm success/collision with
   Wilson intervals, pair table (Newcombe, McNemar, lost/prevented ids), veto activity and nuisance
   fraction, D0 threshold record, mutation battery counts, re-delegations and take-overs, smoke records,
   checkpoint and table sha256s. One figure, as spec §5: paired outcomes by arm against A — for each
   of B, C, D a stacked bar of success, collision and timeout counts beside A's (75 courses), annotated
   with the courses lost (A success, arm not) and gained (arm success, A not) from `compare.json`. This
   is figure 4 of 4 for the project — ask before any more.
4. README: `--controllers mpc+subgoal|mpc+veto|mpc+lead-veto`, `--stop-table`, `--lead-threshold`,
   `--step-log`, `calibrate --lead`, the five new scripts; arm B's privilege stated.
5. Gates after the last code change: full pytest; `dreamnav smoke --output /tmp/p05-smoke`; G2 both
   scenarios; G3 (`compare_training`, `compare_forecast` against `$G`); G5; G6 (`git check-ignore` on
   `runs/phase05/A/episodes.csv` and one `.npz`; `git status --porcelain -- data runs` shows only intended
   files).
6. Pre-merge check. Stage W is already in local `main`: `dbdf14b` is an ancestor of the merge `55e7a21`,
   which is the branch's base. Verify this before merging:
   - `git merge-base --is-ancestor dbdf14b main` exits 0;
   - `git merge-base main yikai-closed-loop-fixes` equals `git rev-parse main`;
   - every commit in `git log --oneline main..yikai-closed-loop-fixes` is a phase 05 commit (ea59923's parent
     ef6f957 onward).

   If any check fails, stop for the user.
   Then merge `yikai-closed-loop-fixes` into local `main` (no push of main without the user), push the branch
   to `yikai`. Update the phase memory and the continuation note; delete `.claude/continuation.md`,
   `gate-check-notes.md`, `stage-w-design.md` once this ships.

## Resolutions recorded against the spec

1. Blind zone: ranges are `≥ 0.09` by construction (`env.py:_observation`), so "range < 0.09 m" can never
   be observed. T0 instead teleports to 0.075 m from the wall face and asks whether the facing rays still
   report the wall; 5.0 m there means blind → user decision.
2. D0 label = `lead_labels(c, 14)`, not 15 (P, T6c).
3. `--lead-checkpoint` is dropped: D passes `--world world-cal-lead.pt` (same weights as A–C's
   `world-cal.pt`) and reads `lead_a`/`lead_b` from it.
4. The shadow veto needs `--stop-table`; A and B pass it with `--step-log`. The per-step log is
   `runs/<arm>/steps.csv`, outside `data/`.
5. The true-position guard is class-scoped (`run_episode` already reads `info["position"]` for drawing).
6. `_rollout` keeps its 3-tuple (`tests/test_ensemble.py` unpacks three); the lead goes through
   `self.rollout_leads`.
7. Literal-executor check (rev 2), task by task: every listed known-bad is now killed by a named test
   except those marked "checked in the run" (T0 `performCollisionDetection`) or covered by a gate (G2
   bit-identity for the off path in T3b/T6b, the B/C smoke re-diff in T6b). In T6c, failing to step the
   hidden state through skipped windows cannot be caught by a test, and needs none: a skipped window
   always has a goal change ahead of it, which resets the hidden state before the next kept window. The
   T6b identity test adds a fixed forward bias to the real planner's output, because an untrained model
   hovers and would otherwise make the veto identities vacuous.
8. T3c deviation from the literal Newcombe formula (user-approved 2026-11-29): both radicands are clamped at
   0 before the square root, because with b = c = 0 and a = d the radicand is exactly zero and rounds below
   it (`8e5b54a`, tests `f71ebe9`). Only inputs that used to raise are affected. `compare` also raises
   `ValueError` on no rows.
9. Spec amendment A1 (user instruction 2026-11-29): the stopping table extends its last segment's slope
   above the top point instead of staying flat; the T2 known-bad is flipped to "flat above the top point"
   (test `e44747c`, code `03ad186`, Claude's change, not delegated). Amendment A2 adds a report-only line on
   overspeed crashes in A and C to predictions part 5.
10. `steps.csv` positions are the position before the step. T3d's `step_log_analysis.py` must read them
    that way: the move made by step t is `position[t+1] − position[t]`, and the last step's move is not in
    the log.
11. Plan gap (found 2026-11-29 before T3d): spec §8 A2 had no task computing it, and `steps.csv` has no
    crash flag. T3d gains `step_speeds`, `crash_speeds` and `crashed_layouts`; `main` reads each run's
    `episodes.csv` for the `collision` column and writes `crash_speeds` per run. Seven tests added to the
    plan's four.
