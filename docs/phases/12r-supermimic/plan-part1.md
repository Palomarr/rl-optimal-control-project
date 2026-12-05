# Phase 12r Part 1 — GPU simulator and equivalence gate: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking. Per CLAUDE.md, the mechanical implementation of each task marked **Delegate** goes to local Qwen through `scripts/p12r/qwen_run.sh`. Claude reviews every diff; the delegate's self-report is not authoritative. Tasks marked **Claude** are never delegated.

**Goal:** build `dreamnav/gpusim/`, a batched torch replica of the PyBullet DreamNav env (G1–G9 in spec §P1.2), plus the E1–E6 equivalence gate, the throughput probe, a PyBullet state extract/restore, and an SB3 `VecEnv` adapter. Merge only when E1–E6 pass.

**Architecture:** the replica uses pure-torch modules, device- and dtype-agnostic, built bottom-up:
1. rotations, constants and the rigid-body step;
2. the PID port;
3. geometry (lidar, clearance);
4. the env step.

Every module is compared against PyBullet *live*: tests run in the WSL venv, where pybullet and gym-pybullet-drones are importable, so PyBullet itself is the oracle and there are no stored golden numbers to go stale. The gate harness samples states from logged P-sim flights and synthetic strata, then runs both simulators on them.

**Tech stack:** Python 3.12, torch 2.15 (+cu132), pybullet 3.2.7, gym-pybullet-drones 2.2.0, scipy 1.18.1, stable-baselines3 2.9.2, pytest. Everything runs in WSL `~/venvs/dreamnav`.

**Revision:** rev 2. It folds in the adversarial plan review (C1–C3, M4–M11 and minor items 12–19). The E5 thresholds and G5 contact timing follow spec rev 5 (user-approved 2026-12-04).

**Spec:** `docs/phases/12r-supermimic/spec.md` (rev 4, 8b11049), sections §P1, §7 (Part 1 scope), §9 (Part 1 smokes) and §10.

## Global Constraints

- Branch `yikai-supermimic`. Never push to `origin`; the fork remote is `yikai`. Commit messages are one line with no trailer (CLAUDE.md).
- Run all tests in WSL: `MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' <args>"`. Below this is written `P12R_PYTEST <args>`.
- The pytest baseline is 743 passed, 0 failed (pre-merge). After the merge of main 331370e (0f21d8e) the baseline is **882 passed, 0 failed** (2026-12-04, 4m15s). Green means 0 failed and passed = 882 + the tests added from T7 on. GPU tests are skipped without CUDA, and the skip count is reported.
- `DreamNavEnv` reward, observation and termination stay byte-identical on the T0 golden episode. The env gains only `get_sim_state` / `set_sim_state`.
- `dreamnav/gpusim/` must not import pybullet or gym_pybullet_drones at module level, so that training on the HPC never needs the oracle. Oracle code lives in `dreamnav/gpusim/oracle.py` and `reference.py`, which only tests, the gate and Claude-run scripts import. T2 adds the guard test `test_gpusim_imports_without_pybullet`.
- Simulator precision is pinned: every gpusim function computes in the `dtype` it is given; nothing reads `torch.get_default_dtype()`. Inside `gpusim_precision()` (T3) matmuls run with `torch.backends.cuda.matmul.fp32_precision = "ieee"` and `torch.backends.cudnn.conv.fp32_precision = "ieee"`, and nothing runs under autocast. The legacy `allow_tf32` flags are never read or written anywhere in gpusim: torch 2.15 raises when they are mixed with the new API (review probe4).
- Quaternions are xyzw, as in PyBullet. Positions, velocities and angular velocities are in the world frame, as `_getDroneStateVector` returns them: indices 0:3 pos, 3:7 quat, 7:10 rpy, 10:13 vel, 13:16 ang_vel.
- Physics: dt = 1/240, gravity −9.8, 4 physics steps per 60 Hz control step, 6 control steps per 10 Hz env step, `max_steps` 600.
- CF2X values come only from `dreamnav/gpusim/constants.py`. T2's test pins them to the live aviary.
- Gate thresholds are spec §P1.3 values copied into `dreamnav/gpusim/gate.py` `THRESHOLDS`. Changing them requires a spec amendment, with one exception: T8 may adjust the E3 thresholds for a diagnosed benign reason (user decision 2026-12-04). T8 writes the final E3 values into this plan (§"Frozen E3 thresholds" under T8) and commits them **before T15 starts**. Once any gate data exists they never change, and the change and its reason are disclosed with the Part 1 results.
- **E5 thresholds (spec rev 5, user-approved 2026-12-04):** the 1e-5 per-channel bound applies to obs[32:44] only; the lidar channels obs[0:32] are judged by the E3 tiers; reward is checked as `|Δr − 0.1·Δc| ≤ REWARD_TOL = 1e-5`, where `c = max(0, 0.3 − min(obs[0:32]))` is the clearance penalty computed from each simulator's own lidar, and `Δ` means Bullet minus replica. The residual holds only the dynamics terms: progress is 5·Δd with |Δd| ≤ 2·1e-6, and smoothness, collision and success are identical given identical flags. Since |Δc| ≤ max-ray |Δrange|, the total |Δr| ≤ 1e-5 + 0.1·(E3 middle-tier bound, 5 cm) = 5.01e-3 on rays inside E3's tier. Tests in T11 and the gate in T13 use these values, marked `# spec rev 5`.
- **Contact timing (G5, spec rev 5):** the replica flags contact on the pose after physics substep 3 of each control iteration. That is the pose Bullet's `getContactPoints` reflects after `aviary.step` (review probe6: 1.211 mm penetration with 0 contacts after step 5). The bounds rule stays on the post-step pose. T8 re-probes this before T11 is delegated.
- Registered id spans (train split, user-approved 2026-12-04), all literal in `dreamnav/gpusim/spans.py`:
  - **layout pool** 600000–619999;
  - **gate reference span** 700000–700199;
  - **E3 pilot span** 700200–700299 (its own data, never the gate's);
  - **fixture ids** 700500–700510 plus 900501 (the T0 route golden, inherited from `9b43f25`).

  T0 adds them to `data/planned-ranges.json` as rows, and also re-adds the row `{"name": "phase 12 dream-speed courses", "first": 1420000, "last": 1420149, "scenarios": ["challenge"]}` from `9b43f25:data/planned-ranges.json` L12, which is missing on this branch. T10's test checks disjointness against a literal list in the test file, because `data/` is parked during delegation.
- **Disclosure:** P-sim trained on uniform draws from all 1M train ids, so the gate and pilot spans are not disjoint from P-sim's training layouts. They are disjoint from the replica's layout pool. `part1-results.md` states this.
- Mutable state is parked before every delegation (`qwen_run.sh` parks `data/` and `runs/` whole). Delegated tests must not need `runs/`; anything that reads checkpoints is a Claude-run script, not a unit test.
- Ruff must be clean on new files.

## Review Focus

1. **Envs that collide mid-step.** In a batched step where one env breaks out early at control iteration k, its state, PID state and yaw_target must freeze for iterations k+1..5 while the others keep integrating. Pinned by `test_sim_masked_break_freezes_collided_env` (T11).
2. **Yaw crossing ±π.** The PID's unwrapped D-term and the wrapped `yaw_target` must both match PyBullet when yaw crosses ±π. Pinned by the yaw stratum in E1 (T5 test) and `test_sim_yaw_wrap_matches_env` (T11).
3. **A ray origin inside a box.** The lidar origin starts 0.09 m out, so it can sit inside a wall when the drone is near or in contact. Bullet returns no hit for the containing box (review probe1: hit object −1, fraction 1.0, so `INSIDE_ORIGIN = "ignore"`). T8 re-probes whether a box *behind* the containing one is still hit. Pinned by `test_lidar_inside_origin_convention` (T7).
6. **Contact seen one substep late.** A drone penetrating a wall during substep 4 is not flagged until the next control iteration. Pinned by `test_sim_wall_entry_matches_env` (T11, 0.5 and 1.5 m/s).
4. **Autoreset on the same step.** After a done, the returned obs is the post-reset obs, `terminal_observation` holds the pre-reset obs, and the PID and subgoal tracker are reset. Pinned by `test_sim_autoreset_row` (T11) and `test_adapter_terminal_observation` (T14).
5. **Success on the last waypoint.** When `goal_index` reaches 3, the subgoal substitution must return the raw obs (`leg >= len(paths)`), and the reward must include the bonus exactly once. Pinned by `test_sim_success_step_matches_env` (T11).

---

## File structure

| Path | Responsibility | Task |
|---|---|---|
| `scripts/p12r/header.inc`, `pytest.sh`, `qwen_run.sh`, `unpark.sh` | WSL header, pytest wrapper, delegation wrapper (copies of p12 with `p12r` paths and park dir `C:/Users/Palomar/p12r-parked`) | T0 |
| `tests/fixtures/p12r_env_golden.npz`, `tests/fixtures/p12r_env_golden_route.npz` | Regression-guard goldens: a random-action episode, plus a `PathPilot` episode that reaches ≥ 1 waypoint | T0 |
| `dreamnav/gpusim/strata.py` | Pure numpy samplers for the E1 strata (`nominal`, `clips`, `yaw_cross`, `tilt`); T12 adds `near_surface` and `collision_steps` | T5, T12 |
| `dreamnav/gpusim/__init__.py` | Empty package marker | T1 |
| `dreamnav/gpusim/rotations.py` | Batched torch ports of Bullet and scipy rotation conventions | T1 |
| `dreamnav/gpusim/constants.py` | CF2X, PID and env constants (literal values) | T2 |
| `dreamnav/gpusim/oracle.py` | PyBullet oracle: single physics steps, PID calls, ray casts, contact queries on set states | T2 |
| `dreamnav/gpusim/dynamics.py` | `RigidState`, motor forces, Newton–Euler physics step, `gpusim_precision()` | T3, T4 |
| `dreamnav/gpusim/pid.py` | Batched `DSLPIDControl` port | T5 |
| `dreamnav/env.py` | Add `get_sim_state()` / `set_sim_state()` | T6 |
| `dreamnav/gpusim/geometry.py` | Box tensors, lidar slab raycast, cylinder–AABB clearance, contact flag | T7, T8 |
| `dreamnav/route_subgoals.py`, `dreamnav/goal_progress.py`, `dreamnav/gpusim/subgoal.py` | Subgoal code copied from `9b43f25` (`SubgoalTracker`, `SubgoalObservation`, `goal_progress`, `pad_paths`, `batched_subgoal`) | T9 |
| `dreamnav/gpusim/spans.py`, `dreamnav/gpusim/layout_pool.py` | Registered id spans; parallel layout-pool builder and loader | T10 |
| `dreamnav/gpusim/sim.py` | `GpuSim`: batched env step, obs, reward, termination, subgoal obs, autoreset, `state_dict` | T11 |
| `dreamnav/gpusim/reference.py` | Logger for PyBullet reference flights and strata generators | T12 |
| `dreamnav/gpusim/gate.py` | E1–E6 metric functions, `THRESHOLDS`, throughput probe | T13 |
| `dreamnav/gpusim/sb3_adapter.py` | `GpuSimVecEnv(VecEnv)` | T14 |
| `tests/test_gpusim_*.py` | One test file per module | each task |

## Task overview (riskiest first)

| ID | Title | Who | Why it is at this position |
|---|---|---|---|
| T0 | Scripts, baseline and env golden | Claude | It is setup, and the golden must be captured before T6 touches `env.py` |
| T1 | Rotation ports | Delegate | Foundation for E1/E2; the Bullet Euler and scipy XYZ conventions are a classic silent-mismatch source |
| T2 | Constants and PyBullet oracle | Delegate | The oracle is the reference for everything after it |
| T3 | Rigid-body step with convention variants | Delegate | E2 is the riskiest item: Bullet's integration order and damping form are unknown |
| T4 | E2 convention fit and freeze | Claude | Judgement: choose the variant from measured residuals; the stop rule applies here |
| T5 | PID port (E1) | Delegate | Second riskiest: clip branches, the unwrapped D-term, scipy round-trips |
| T6 | PyBullet state extract/restore | Delegate | E5 and the collision strata need it; it also covers smoke 4 |
| T7 | Geometry: lidar and clearance | Delegate | E3/E4 kernels |
| T8 | Contact-timing probe, inside-origin probe, per-feature δ calibration; E3 pilot (span 700200–700299, after T12) | Claude | Judgement: contact timing is fixed before T11 is delegated; E3 is frozen in this plan before T15 |
| T9 | Copy the subgoal and gp code from 9b43f25 | Delegate | Needed by G8 and E6 |
| T10 | Spans and layout pool | Delegate | Needed by `GpuSim` reset |
| T11 | `GpuSim` env step | Delegate | Assembles G1–G9 |
| T12 | Reference logger and strata | Delegate | Gate inputs |
| T13 | Gate harness and throughput probe | Delegate | E1–E6 metrics |
| T14 | SB3 VecEnv adapter | Delegate | Needed by Part 2 P-gpu; smoke 3 |
| T15 | Gate run, fp32 tolerances, mutation battery, live smokes 1–5 | Claude | Gate and smokes are never delegated |
| T16 | Full gates, merge, handoff | Claude | Phase protocol. **Done 2026-12-05:** 990 passed (882 + 108 from T7 on), 0 failed, 0 skipped (GPU present), ~4.5 min; golden byte-identical PASS; ruff 314 = main baseline; merged to local main |

For every Delegate task the Claude-side protocol is the same:
1. Write the red tests from this plan.
2. Run them and confirm they fail for the stated reason.
3. Record their sha256 in `scripts/p12r/t<N>.sha`.
4. Write `t<N>_block.md`, made of this task's section plus its Interfaces block, verbatim.
5. Run `qwen_run.sh`.
6. Review the diff line by line against this plan and the PyBullet or gym-pybullet-drones source it ports.
7. Run the task's tests and the full suite.
8. Run the task's mutants (listed per task). Every mutant must turn at least one test red.
9. Commit.

A wrong diff is re-delegated once with a tighter block. A second failure is taken over by Claude and recorded in `scripts/p12r/takeovers.md`.

---

### T0: Scripts, baseline and env golden (Claude)

**Files:** create `scripts/p12r/{header.inc,pytest.sh,qwen_run.sh,unpark.sh}` (versioned in the repo, so they sit inside the Qwen mount), `tests/fixtures/p12r_env_golden.npz`, `tests/fixtures/p12r_env_golden_route.npz`, `tests/test_p12r_env_golden.py`, `tests/test_p12r_ranges.py`; modify `data/planned-ranges.json`

- [ ] Copy `_scripts/p12/{header.inc,pytest.sh,qwen_run.sh,unpark.sh}` to `scripts/p12r/`. In the copies, replace `p12` with `p12r`, `R12=runs/phase12` with `R12R=runs/phase12r`, and the park dir with `C:/Users/Palomar/p12r-parked`. Keep the sentinel checkpoint and every guard as they are. `qwen_run.sh` must not park `scripts/` or `tests/fixtures/`.
- [ ] Run `P12R_PYTEST`. Expected: `743 passed`.
- [ ] **Range rows.** Append to `data/planned-ranges.json`:
  - the `9b43f25` L12 row `phase 12 dream-speed courses` 1420000–1420149;
  - `phase 12r layout pool` 600000–619999;
  - `phase 12r gate reference` 700000–700199;
  - `phase 12r E3 pilot` 700200–700299;
  - `phase 12r fixtures` 700500–700510;
  - `phase 12r route golden` 900501–900501.

  All rows use `"scenarios": ["challenge"]`. `tests/test_p12r_ranges.py` asserts these six rows are present via `scripts/check_ranges.py` `collect_planned`, and that they are pairwise disjoint and disjoint from every other row. Known-bad: a temporary overlapping row makes it red. Revert it.
- [ ] **Golden 1 (random actions).** In WSL, run `DreamNavEnv(EnvConfig(scenario="challenge"))`, reset with `layout_seed=700500`, and step up to 200 times. Actions come from `np.random.default_rng(0).uniform(-1, 1, (200, 4))`; stop at done (it collides at step 38). Save `obs`, `reward`, `terminated` and `truncated` arrays, with the reset obs as row 0.
- [ ] **Golden 2 (route).** Same config with `max_steps=400`, `reset(seed=900501)`, actions from `dreamnav.data.PathPilot(env).action(obs)` until done. Assert while writing that `info["waypoints_reached"] >= 1` at the end; if not, stop and report. Save the same arrays.
- [ ] Test `test_env_golden_episode_is_byte_identical` is parametrised over both goldens. It replays each and asserts `np.array_equal` on all four arrays.
  - Known-bad check: temporarily set `smoothness_weight=0.031` in the test's config and confirm both cases go red, then revert.
- [ ] Commit: `Phase 12r T0: scripts, range rows and env goldens`.

### T1: Rotation ports (Delegate)

**Files:** create `dreamnav/gpusim/__init__.py`, `dreamnav/gpusim/rotations.py`, `tests/test_gpusim_rotations.py`

**Interfaces (produces).** All functions are batched over the leading dims, are pure, and return the input dtype.
- `quat_to_matrix(q: Tensor[...,4]) -> Tensor[...,3,3]`: Bullet `getMatrixFromQuaternion`, xyzw, row-major.
- `bullet_euler_from_quat(q) -> Tensor[...,3]`: PyBullet's `getEulerFromQuaternion`. This is an explicit formula in `pybullet.c`, not `btMatrix3x3::getEulerYPR`, and it has **no asin clamp**. With q = (x, y, z, w) and `sarg = -2(x·z − w·y)`:
  - `sarg <= -0.99999` → `(0, -π/2, 2·atan2(x, -y))`;
  - `sarg >= 0.99999` → `(0, π/2, 2·atan2(-x, y))`;
  - otherwise `(atan2(2(y·z + w·x), w²−x²−y²+z²), asin(sarg), atan2(2(x·y + w·z), w²+x²−y²−z²))`.

  The test is authoritative. If the tests show a difference, Claude checks this text against `pybullet.c` (review probe1 matched it with max error 0.0).
- `scipy_euler_xyz_from_matrix(R) -> Tensor[...,3]`: equals `Rotation.from_matrix(R).as_euler('XYZ')` for scipy 1.18.1, including the gimbal branch. In scipy 1.18.1, `_compute_euler_from_matrix` does not exist. Numpy input dispatches through `scipy/spatial/transform/_rotation.py` L24 to the Cython backend. The array-API path in `_rotation_xp.py` (`from_matrix` L51 → `_get_angles` L1061, gimbal eps 1e-7) is the readable reference with the same math. Port `_get_angles` branch for branch, and let the test against the numpy (Cython) path decide.
- `scipy_quat_from_euler_xyz(e) -> Tensor[...,4]`: equals `Rotation.from_euler('XYZ', e).as_quat()` (xyzw, scalar-last, **with scipy's canonical sign**, w ≥ 0, if 1.18.1 applies it; the test decides).
- `quat_mul(a, b)`, `quat_normalize(q)`, `rotate(q, v)` (world = R(q)·v).

- [ ] **Step 1: Write the failing tests.**

```python
import contextlib
import warnings

import numpy as np
import pybullet as p
import pytest
import torch
from scipy.spatial.transform import Rotation

from dreamnav.gpusim import rotations as r


def random_quats(n, seed):
    q = np.random.default_rng(seed).normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q


def near_gimbal_quats(n, seed):
    rng = np.random.default_rng(seed)
    pitch = np.pi / 2 + rng.uniform(-1e-6, 1e-6, n) * rng.choice([-1, 1], n)
    e = np.column_stack([rng.uniform(-np.pi, np.pi, n), pitch, rng.uniform(-np.pi, np.pi, n)])
    return Rotation.from_euler("xyz", e).as_quat()


def near_threshold_quats(n, seed):
    # pitch offsets 1e-3..4e-3 rad from +-pi/2 straddle Bullet's 0.99999 branch (offset 4.47e-3) and a 0.999999 mutant (1.41e-3)
    rng = np.random.default_rng(seed)
    pitch = rng.choice([-1, 1], n) * (np.pi / 2 - rng.uniform(1e-3, 4e-3, n))
    e = np.column_stack([rng.uniform(-np.pi, np.pi, n), pitch, rng.uniform(-np.pi, np.pi, n)])
    return Rotation.from_euler("xyz", e).as_quat()


@pytest.mark.parametrize("make", [random_quats, near_gimbal_quats, near_threshold_quats])
def test_quat_to_matrix_matches_bullet(make):
    q = make(2000, 1)
    want = np.array([np.reshape(p.getMatrixFromQuaternion(x), (3, 3)) for x in q])
    got = r.quat_to_matrix(torch.tensor(q, dtype=torch.float64)).numpy()
    assert np.abs(got - want).max() <= 1e-12


@pytest.mark.parametrize("make", [random_quats, near_gimbal_quats, near_threshold_quats])
def test_bullet_euler_matches_bullet(make):
    q = make(2000, 2)
    want = np.array([p.getEulerFromQuaternion(x) for x in q])
    got = r.bullet_euler_from_quat(torch.tensor(q, dtype=torch.float64)).numpy()
    assert np.abs(got - want).max() <= 1e-9


@pytest.mark.parametrize("make", [random_quats, near_gimbal_quats, near_threshold_quats])
def test_scipy_euler_xyz_matches_scipy(make):
    R = Rotation.from_quat(make(2000, 3)).as_matrix()
    with _nowarn():
        want = Rotation.from_matrix(R).as_euler("XYZ")
    got = r.scipy_euler_xyz_from_matrix(torch.tensor(R, dtype=torch.float64)).numpy()
    assert np.abs(got - want).max() <= 1e-9


def test_scipy_quat_from_euler_matches_scipy():
    e = np.random.default_rng(4).uniform(-np.pi, np.pi, (5000, 3))
    want = Rotation.from_euler("XYZ", e).as_quat()
    got = r.scipy_quat_from_euler_xyz(torch.tensor(e, dtype=torch.float64)).numpy()
    assert np.abs(got - want).max() <= 1e-12


def test_rotate_and_mul_agree_with_matrix():
    q = torch.tensor(random_quats(500, 5))
    v = torch.randn(500, 3, dtype=torch.float64)
    assert torch.allclose(r.rotate(q, v), (r.quat_to_matrix(q) @ v[..., None])[..., 0], atol=1e-13)
    a, b = torch.tensor(random_quats(500, 6)), torch.tensor(random_quats(500, 7))
    assert torch.allclose(r.quat_to_matrix(r.quat_mul(a, b)), r.quat_to_matrix(a) @ r.quat_to_matrix(b), atol=1e-13)


def test_dtype_is_preserved():
    q = torch.tensor(random_quats(4, 8), dtype=torch.float32)
    assert r.quat_to_matrix(q).dtype == torch.float32
    assert r.bullet_euler_from_quat(q).dtype == torch.float32


@contextlib.contextmanager
def _nowarn():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
```

- [ ] **Step 2:** `P12R_PYTEST tests/test_gpusim_rotations.py`. Expected: FAIL (`ModuleNotFoundError: dreamnav.gpusim`).
- [ ] **Step 3:** implement `rotations.py`. `quat_to_matrix` ports `btMatrix3x3::setRotation`. `bullet_euler_from_quat` uses the explicit formula in the Interfaces block. `scipy_euler_xyz_from_matrix` ports `_rotation_xp._get_angles` for the intrinsic 'XYZ' sequence. Use only torch ops; no numpy.
- [x] **Step 4:** run the tests. Expected: 12 passed. **Done 2026-12-04: 15 passed (the T1 mutant battery added the `exact_gimbal_quats` stratum; see `scripts/p12r/takeovers.md`).**
- [ ] **Mutants (Claude):** each of these must go red: (a) swap the yaw and roll outputs; (b) Bullet gimbal threshold 0.99999 → 0.999999 (caught by `near_threshold_quats`); (c) return w-first; (d) remove the scipy gimbal branch.
- [ ] **Step 5:** commit `Phase 12r T1: gpusim rotation ports`.

### T2: Constants and PyBullet oracle (Delegate)

**Files:** create `dreamnav/gpusim/constants.py`, `dreamnav/gpusim/oracle.py`, `tests/test_gpusim_oracle.py`

**Interfaces (produces).**
- `constants.py` holds literal module constants:
  - `M=0.027`, `J=(1.4e-5, 1.4e-5, 2.17e-5)`, `KF=3.16e-10`, `KM=7.94e-12`, `GRAVITY_ACC=9.8`, `PHYS_DT=1/240`, `PHYS_PER_CTRL=4`, `CTRL_PER_NAV=6`, `CTRL_DT=1/60`;
  - `MAX_RPM` (literal, computed the way `BaseAviary.__init__` computes it, then pasted with ≥ 15 significant digits);
  - `PROP_POS = ((0.028, -0.028, 0.0), (-0.028, -0.028, 0.0), (-0.028, 0.028, 0.0), (0.028, 0.028, 0.0))` (links 0..3; the source is `getDynamicsInfo(drone, link)[3]`, the local inertial position. `getJointInfo[14]` is zero for links 0–4 per review probe1);
  - `YAW_TORQUE_SIGN=(-1, 1, -1, 1)`;
  - `DAMP_LIN_K1=DAMP_LIN_K2=DAMP_ANG_K1=DAMP_ANG_K2=0.04`;
  - `CYL_RADIUS=0.06`, `CYL_HALF_LEN=0.0125`, `LIDAR_START=0.09`, `LIDAR_RANGE=5.0`;
  - PID: `P_COEFF_FOR`, `I_COEFF_FOR`, `D_COEFF_FOR`, `P_COEFF_TOR`, `I_COEFF_TOR`, `D_COEFF_TOR`, `PWM2RPM_SCALE`, `PWM2RPM_CONST`, `MIN_PWM`, `MAX_PWM`, `MIXER_MATRIX`, `GRAVITY` (= M·g as the PID uses it). Copy each value from the installed `DSLPIDControl.__init__`.
- `class BulletOracle` in `oracle.py` (imports pybullet; never imported by `gpusim` modules):
  - `__init__(self)`: builds a `CtrlAviary(DroneModel.CF2X, num_drones=1, pyb_freq=240, ctrl_freq=60, gui=False)` with stdout suppressed, plus `DSLPIDControl(DroneModel.CF2X)`, exposed as `self.aviary` and `self.pid`. The scene (plane included) is left as built; callers keep E2 states ≥ 0.5 m from the plane.
  - `set_body(pos, quat, vel, ang_vel)`: `resetBasePositionAndOrientation` + `resetBaseVelocity`, then `aviary._updateAndStoreKinematicInformation()`.
  - `physics_step(rpm) -> dict(pos, quat, vel, ang_vel)`: `aviary._physics(np.clip(rpm, 0, MAX_RPM), 0)`, then `p.stepSimulation(physicsClientId=...)`, then reads `getBasePositionAndOrientation` / `getBaseVelocity`. All arrays are float64.
  - `pid(pos, quat, vel, ang_vel, last_rpy, integral_rpy_e, integral_pos_e, target_vel, target_yaw, target_yaw_rate) -> (rpm, last_rpy_new, integral_rpy_e_new, integral_pos_e_new)`: sets the three PID members, calls `computeControl(1/60, pos, quat, vel, ang_vel, target_pos=pos, target_vel=target_vel, target_rpy=[0,0,target_yaw], target_rpy_rates=[0,0,target_yaw_rate])`, and returns the members after the call. This is exactly the call shape of `DreamNavEnv.step` L184–187.
  - `add_boxes(boxes: list[(center, half)])` / `clear_boxes()`: static boxes with `p.GEOM_BOX`.
  - `rays(origins, ends) -> (hit_fraction[N], hit_object[N])` via `rayTestBatch`.
  - `contact(pos, quat) -> bool`: places the drone there with `set_body`, calls `p.performCollisionDetection`, and returns `bool(getContactPoints(bodyA=drone))`.
  - `closest_distance(pos, quat, max_dist=0.02) -> float`: places the drone, then returns the minimum `contactDistance` (index 8) over `getClosestPoints(bodyA=drone, bodyB=b, distance=max_dist)` for every static body b, or `max_dist` if there are none. T8 uses it for the per-feature δ calibration (Bullet reports gap − ~1.0 mm).
  - `close()`.

- [ ] **Step 1: write the failing tests.**

```python
import numpy as np
import pytest
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel
import pybullet as p

from dreamnav.gpusim import constants as C
from dreamnav.gpusim.oracle import BulletOracle


@pytest.fixture(scope="module")
def oracle():
    o = BulletOracle()
    yield o
    o.close()


def test_constants_match_live_aviary_and_pid(oracle):
    av, pid = oracle.aviary, oracle.pid
    assert C.M == av.M and tuple(np.diag(av.J)) == C.J and C.KF == av.KF and C.KM == av.KM
    assert C.MAX_RPM == pytest.approx(av.MAX_RPM, rel=1e-15) and C.GRAVITY_ACC == av.G
    for name in ["P_COEFF_FOR", "I_COEFF_FOR", "D_COEFF_FOR", "P_COEFF_TOR", "I_COEFF_TOR", "D_COEFF_TOR",
                 "MIXER_MATRIX"]:
        assert np.array_equal(np.asarray(getattr(C, name)), getattr(pid, name)), name
    for name in ["PWM2RPM_SCALE", "PWM2RPM_CONST", "MIN_PWM", "MAX_PWM", "GRAVITY"]:
        assert getattr(C, name) == getattr(pid, name), name


def test_prop_positions_match_urdf(oracle):
    assert C.PROP_POS == ((0.028, -0.028, 0.0), (-0.028, -0.028, 0.0), (-0.028, 0.028, 0.0), (0.028, 0.028, 0.0))
    drone = int(oracle.aviary.getDroneIds()[0])
    for link in range(4):
        info = p.getDynamicsInfo(drone, link, physicsClientId=oracle.client)
        assert np.allclose(info[3], C.PROP_POS[link], atol=1e-12)  # local inertial pos; getJointInfo[14] is all zeros


def test_gpusim_imports_without_pybullet():
    import subprocess
    import sys
    code = ("import sys; sys.modules['pybullet'] = None; sys.modules['gym_pybullet_drones'] = None\n"
            "import importlib, pkgutil, dreamnav.gpusim as g\n"
            "for m in pkgutil.iter_modules(g.__path__):\n"
            "    if m.name not in {'oracle', 'reference'}: importlib.import_module('dreamnav.gpusim.' + m.name)\n")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0
    bad = code + "import dreamnav.gpusim.oracle\n"  # known-bad: the oracle needs pybullet, so this must fail
    assert subprocess.run([sys.executable, "-c", bad], capture_output=True).returncode != 0


def test_physics_step_equals_aviary_step_from_hover():
    a = BulletOracle()
    a.set_body([0, 0, 1.5], [0, 0, 0, 1], [0.3, -0.2, 0.1], [0.5, 0.0, 2.0])
    rpm = np.array([14500.0, 14600.0, 14400.0, 14550.0])
    got = a.physics_step(rpm)
    b = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=1, pyb_freq=240, ctrl_freq=240, gui=False,
                   initial_xyzs=np.array([[0, 0, 1.5]]))
    drone = int(b.getDroneIds()[0])
    p.resetBaseVelocity(drone, [0.3, -0.2, 0.1], [0.5, 0.0, 2.0], physicsClientId=b.getPyBulletClient())
    b.step(rpm[None])
    s = b._getDroneStateVector(0)
    assert np.array_equal(got["pos"], s[0:3]) and np.array_equal(got["quat"], s[3:7])
    assert np.array_equal(got["vel"], s[10:13]) and np.array_equal(got["ang_vel"], s[13:16])
    a.close(); b.close()


def test_pid_matches_fresh_dslpid_call(oracle):
    pid = DSLPIDControl(drone_model=DroneModel.CF2X)
    pid.reset()
    pid.last_rpy = np.array([0.01, -0.02, 3.1]); pid.integral_rpy_e = np.array([0.1, -0.2, 30.0])
    args = dict(pos=np.array([0.1, 0.2, 1.0]), quat=np.array(p.getQuaternionFromEuler([0.02, -0.01, 3.13])),
                vel=np.array([0.2, 0.1, 0.0]), ang_vel=np.zeros(3))
    want = pid.computeControl(1 / 60, args["pos"], args["quat"], args["vel"], args["ang_vel"],
                              target_pos=args["pos"], target_vel=np.array([0.5, 0.0, 0.1]),
                              target_rpy=np.array([0, 0, -3.1]), target_rpy_rates=np.array([0, 0, 0.3]))[0]
    rpm, last, irpy, ipos = oracle.pid(**args, last_rpy=np.array([0.01, -0.02, 3.1]),
                                      integral_rpy_e=np.array([0.1, -0.2, 30.0]), integral_pos_e=np.zeros(3),
                                      target_vel=np.array([0.5, 0.0, 0.1]), target_yaw=-3.1, target_yaw_rate=0.3)
    assert np.array_equal(rpm, want) and np.array_equal(irpy, pid.integral_rpy_e) and np.array_equal(last, pid.last_rpy)


def test_contact_and_rays_see_added_box(oracle):
    oracle.clear_boxes(); oracle.add_boxes([(np.array([1.0, 0, 1.5]), np.array([0.06, 1.0, 1.5]))])
    assert oracle.contact([1.0 - 0.06 - 0.06 + 0.001, 0, 1.5], [0, 0, 0, 1])
    assert not oracle.contact([0.0, 0, 1.5], [0, 0, 0, 1])
    oracle.set_body([-2.0, 0, 0.5], [0, 0, 0, 1], [0, 0, 0], [0, 0, 0])  # drone out of the ray's path
    frac, obj = oracle.rays(np.array([[0.0, 0, 1.5]]), np.array([[5.0, 0, 1.5]]))
    assert obj[0] >= 0 and frac[0] == pytest.approx((1.0 - 0.06) / 5.0, abs=1e-6)
    oracle.clear_boxes()
```

- [ ] **Step 2:** run. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3:** implement `constants.py` and `oracle.py` per the Interfaces block. `client` is a property returning `aviary.getPyBulletClient()`.
- [ ] **Step 4:** run. Expected: 6 passed.
- [ ] **Mutants (Claude):** each must go red: (a) `KF=3.16e-10*(1+1e-12)`; (b) swap `PROP_POS[0]` and `[1]`; (c) `pid` returns the members from *before* the call. (The oracle's rpm clip is not mutated here: no T2 input reaches MAX_RPM; T3's `test_rpm_is_clipped_to_max` pins the replica's clip.)
- [ ] **Step 5:** commit `Phase 12r T2: constants and PyBullet oracle`.

### T3: Rigid-body step with convention variants (Delegate)

**Files:** create `dreamnav/gpusim/dynamics.py`, `tests/test_gpusim_dynamics.py`

**Interfaces (produces).**
- `@dataclass class RigidState: pos: Tensor[N,3]; quat: Tensor[N,4]; vel: Tensor[N,3]; ang_vel: Tensor[N,3]`. World frame, xyzw. Methods: `clone()`, `where(mask: Tensor[N] bool, other) -> RigidState` (rows from `self` where mask, else `other`).
- `@dataclass(frozen=True) class Conventions:` with fields:
  - `damping_norm: str = "vector"` (`"vector"` | `"component"`);
  - `damping_frame: str = "body"` (`"body"` | `"world"`);
  - `gyro: bool = True`;
  - `quat_update: str = "bullet_expmap"` (`"bullet_expmap"` | `"first_order"`);
  - `position_uses: str = "new_vel"` (`"new_vel"` | `"old_vel"`).

  T4 replaces these defaults with the fitted ones.
- `motor_wrench(quat, rpm) -> (force_world[N,3], torque_body[N,3])`: clips rpm to [0, MAX_RPM]. Force is Σ KF·rpm² along body z, rotated to world. Torque is Σ PROP_POS × (0,0,KF·rpm²) plus (0,0,Σ YAW_TORQUE_SIGN·KM·rpm²).
- `physics_step(s: RigidState, rpm: Tensor[N,4], conv: Conventions = Conventions()) -> RigidState`:
  - Linear: a = force/M + (0,0,−9.8) − damping_lin.
  - Angular, in the body frame: α = J⁻¹(τ − ω×Jω·[gyro]) − damping_ang.
  - Damping per `conv`. "vector": k1+k2·‖u‖ times u. "component": k1+k2·|uᵢ| per component.
  - v += a·dt; ω += α·dt.
  - pos += (new or old v)·dt.
  - Quaternion per `conv.quat_update`. `"bullet_expmap"` is Bullet's `pQuatUpdateFun` for the base: with ω_body = R(q)ᵀ ω_world, angle = ‖ω‖, and the Taylor branch when angle < 0.001, q ← q ⊗ (axis·sin(angle·dt/2)/angle, cos(angle·dt/2)), then normalize. Note Bullet stores the inverse quaternion; the test, not this text, decides the sign. `"first_order"` is q += ½ q⊗(ω_body, 0)·dt, then normalize.
- `gpusim_precision()`: a context manager that saves `torch.backends.cuda.matmul.fp32_precision` and `torch.backends.cudnn.conv.fp32_precision`, sets both to `"ieee"` (never touch the legacy `allow_tf32` flags), disables autocast (`torch.autocast("cuda", enabled=False)` and the same for cpu), and restores everything on exit.

- [ ] **Step 1: write the failing tests.** These are physical facts measured in spec §P1.1. They must hold for the default `Conventions()`. The variant tests only check that the switches change something.

```python
import math

import numpy as np
import pytest
import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim.dynamics import Conventions, RigidState, gpusim_precision, motor_wrench, physics_step

f64 = torch.float64


def state(pos, quat, vel, ang):
    t = lambda x: torch.tensor([x], dtype=f64)  # noqa: E731
    return RigidState(t(pos), t(quat), t(vel), t(ang))


def test_free_fall_with_zero_rpm():
    s = physics_step(state([0, 0, 2], [0, 0, 0, 1], [0, 0, 0], [0, 0, 0]), torch.zeros(1, 4, dtype=f64))
    assert s.vel[0, 2].item() == pytest.approx(-9.8 / 240, rel=1e-12)


def test_hover_rpm_balances_gravity_without_damping_drift():
    hover = math.sqrt(C.M * 9.8 / (4 * C.KF))
    s = physics_step(state([0, 0, 2], [0, 0, 0, 1], [0, 0, 0], [0, 0, 0]), torch.full((1, 4), hover, dtype=f64))
    assert abs(s.vel[0, 2].item()) < 1e-12


def test_quadratic_damping_law_matches_measurement():
    s = state([0, 0, 2], [0, 0, 0, 1], [1.5, 0, 0], [0, 0, 0])
    hover = torch.full((1, 4), math.sqrt(C.M * 9.8 / (4 * C.KF)), dtype=f64)
    n = physics_step(s, hover)
    assert (n.vel[0, 0].item() - 1.5) * 240 == pytest.approx(-1.5 * (0.04 + 0.04 * 1.5), rel=1e-9)


def test_gyroscopic_coupling_matches_bullet_measurement():
    s = state([0, 0, 2], [0, 0, 0, 1], [0, 0, 0], [0.5, 0.0, 5.0])
    hover = torch.full((1, 4), math.sqrt(C.M * 9.8 / (4 * C.KF)), dtype=f64)
    for _ in range(24):  # 0.1 s
        s = physics_step(s, hover)
    assert np.allclose(s.ang_vel[0].numpy(), [0.4416, 0.1210, 4.8850], atol=5e-4)


def test_wrench_matches_hand_computation():
    rpm = torch.tensor([[10000.0, 12000.0, 14000.0, 16000.0]], dtype=f64)
    force, torque = motor_wrench(torch.tensor([[0, 0, 0, 1.0]], dtype=f64), rpm)
    f = C.KF * rpm[0] ** 2
    assert force[0, 2].item() == pytest.approx(f.sum().item(), rel=1e-14)
    tz = sum(sg * C.KM * w ** 2 for sg, w in zip(C.YAW_TORQUE_SIGN, rpm[0].tolist()))
    tx = sum(C.PROP_POS[i][1] * f[i].item() for i in range(4))
    assert torque[0, 2].item() == pytest.approx(tz, rel=1e-12) and torque[0, 0].item() == pytest.approx(tx, rel=1e-12)


def test_rpm_is_clipped_to_max():
    s = state([0, 0, 2], [0, 0, 0, 1], [0, 0, 0], [0, 0, 0])
    a = physics_step(s, torch.full((1, 4), C.MAX_RPM, dtype=f64))
    b = physics_step(s, torch.full((1, 4), C.MAX_RPM * 1.5, dtype=f64))
    assert torch.equal(a.vel, b.vel)


# damping_frame only matters with component-wise damping: vector-norm damping is rotation-equivariant
@pytest.mark.parametrize("base_kw,other_kw", [
    ({}, {"damping_norm": "component"}),
    ({"damping_norm": "component"}, {"damping_norm": "component", "damping_frame": "world"}),
    ({}, {"gyro": False}),
    ({}, {"quat_update": "first_order"}),
    ({}, {"position_uses": "old_vel"}),
])
def test_each_variant_switch_changes_the_result(base_kw, other_kw):
    s = state([0.1, 0.2, 2], [0.1, 0.2, 0.3, 0.927], [1.0, -0.7, 0.3], [2.0, -1.0, 5.0])
    s.quat = s.quat / s.quat.norm()
    rpm = torch.tensor([[12000.0, 15000.0, 13000.0, 16000.0]], dtype=f64)
    base = physics_step(s, rpm, Conventions(**base_kw))
    other = physics_step(s, rpm, Conventions(**other_kw))
    assert not (torch.equal(base.vel, other.vel) and torch.equal(base.ang_vel, other.ang_vel)
                and torch.equal(base.pos, other.pos) and torch.equal(base.quat, other.quat))


def test_precision_context_restores_flags():
    before = (torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision)
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    torch.backends.cudnn.conv.fp32_precision = "tf32"
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with gpusim_precision():
                assert torch.backends.cuda.matmul.fp32_precision == "ieee"
                assert torch.backends.cudnn.conv.fp32_precision == "ieee"
                assert not torch.is_autocast_enabled("cpu")
            assert torch.is_autocast_enabled("cpu")
        assert torch.backends.cuda.matmul.fp32_precision == "tf32"
        assert torch.backends.cudnn.conv.fp32_precision == "tf32"
    finally:
        torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision = before
```

- [ ] **Step 2:** run. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3:** implement per the Interfaces block. Batched; dtype from the inputs; no Python loops over N.
- [ ] **Step 4:** run. Expected: 12 passed. If the gyroscopic test fails only under the default conventions, report that and do not tune constants; T4 decides. (If T4 freezes a damping form other than "vector", T4 also updates `test_quadratic_damping_law_matches_measurement` to that form, as a Claude edit.)
- [ ] **Mutants (Claude):** each must go red: (a) damping k2 = 0; (b) drop the ω×Jω term; (c) sign-flip `YAW_TORQUE_SIGN`; (d) remove the rpm clip.
- [ ] **Step 5:** commit `Phase 12r T3: rigid-body step with convention variants`.

### T4: E2 convention fit and freeze (Claude)

**Files:** create `scripts/p12r/e2_fit.py`; modify the `Conventions` defaults in `dreamnav/gpusim/dynamics.py`; create `tests/test_gpusim_e2.py`

- [ ] Write `e2_fit.py` to compare `physics_step` against `BulletOracle.physics_step` over the **24 distinct** `Conventions`, on 2,000 states. The full grid has 2⁵ = 32 combinations, but `damping_frame` is a no-op under `damping_norm="vector"`, so the 8 vector/world duplicates are dropped. It prints max |Δpos|, |Δv|, |Δω| and the quaternion angle per variant.
  - **States:** uniform pos in a 1 m cube at z = 1.5 m (away from the plane); random attitude with tilt up to 60°; |v| ≤ 2 m/s; |ω| ≤ 10 rad/s.
  - **RPMs:** 90 % from [9440, 21666], 10 % from the rest of [0, MAX_RPM].
- [ ] Run it. If no variant reaches the E2 strict bound, read Bullet's `btMultiBody::stepVelocitiesMultiDof` / `integrateTransforms` (Bullet 3.2.7 source, read-only, via `gh api`) and add the missing convention as a new `Conventions` field. That change is a Claude edit with its own test, and the fit is re-run. **Stop rule:** if even the pre-registered fallback bound (1e-7 m, 1e-6 m/s, 1e-5 rad/s, 1e-7 rad) is out of reach after this, the phase stops for a re-spec (spec §P1.3).
- [ ] Freeze the winning variant as the `Conventions()` defaults. Record the per-variant table in `docs/phases/12r-supermimic/part1-results.md` §E2-fit.
- [ ] Test `test_e2_single_step_against_bullet` (WSL, 500 states from the fit distribution, seed 11) asserts the strict E2 bounds, or the fallback bounds if the fit recorded that only those are reachable. It is a pre-registered choice written into the test with a comment citing the results file.
  - Known-bad: with `Conventions(gyro=False)` the same test must fail. Assert this inside the test as a second case.
- [ ] Commit: `Phase 12r T4: E2 convention fit frozen`.

### T5: PID port, E1 (Delegate)

**Files:** create `dreamnav/gpusim/pid.py`, `tests/test_gpusim_pid.py`

**Interfaces.**
- Consumes: `rotations.*` (T1) and `constants.*` (T2).
- Produces:
  - `@dataclass class PIDState: last_rpy: Tensor[N,3]; integral_rpy_e: Tensor[N,3]; integral_pos_e: Tensor[N,3]`, with `zeros(n, dtype, device)` (classmethod), `clone()` and `where(mask, other)`.
  - `compute_control(pid: PIDState, pos, quat, vel, target_vel: Tensor[N,3], target_yaw: Tensor[N], target_yaw_rate: Tensor[N]) -> (rpm: Tensor[N,4], new_pid: PIDState)`.
  - `target_pos = pos` and `control_timestep = CTRL_DT`, as in `DreamNavEnv.step`. It ports `DSLPIDControl.computeControl` → `_dslPIDPositionControl` → `_dslPIDAttitudeControl` line by line:
    - integral clips L197–199 and L260–262;
    - `cur_rpy` via `bullet_euler_from_quat`;
    - target rotation via the scipy ports;
    - the `w,x,y,z = target_quat` repack at L252–253, which must be **kept** (it is a harmless no-op that must not be "fixed");
    - **unwrapped** `rpy_rates_e = target_rpy_rates − (cur_rpy − last_rpy)/dt`;
    - the torque clip ±3200, the mixer, the PWM clip [MIN_PWM, MAX_PWM], and `PWM2RPM_SCALE·pwm + PWM2RPM_CONST`.
  - `pid.py` does not import numpy or pybullet.
  - There is no `ang_vel` argument: `DreamNavEnv` passes `state[13:16]`, but DSLPID's attitude loop uses only `(cur_rpy − last_rpy)/dt`. The E1 test passes `np.zeros(3)` to the oracle; Claude's review confirms against `DSLPIDControl.py` that `cur_ang_vel` is unused.

- [ ] **Step 0 (Claude, before delegation):** create `dreamnav/gpusim/strata.py`, owned by T5, holding the sampler below verbatim as `pid_strata(stratum, n, seed)`. Imports: numpy and `scipy.spatial.transform.Rotation` only. The quaternion line uses `Rotation.from_euler("xyz", e).as_quat()`, which is the same extrinsic convention as `p.getQuaternionFromEuler`; both simulators receive the same quaternion, so bit-equality with pybullet is not needed. T12 adds more samplers to this module.
- [ ] **Step 1: write the failing tests.** `tests/test_gpusim_pid.py` compares against `BulletOracle.pid` on sampled inputs. Each stratum has ≥ 500 samples, seed fixed per stratum.

```python
import numpy as np
import pytest
import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim.oracle import BulletOracle
from dreamnav.gpusim.pid import PIDState, compute_control
from dreamnav.gpusim.strata import pid_strata as sample

TOL = 1e-6 * C.MAX_RPM


# --- the body below lives in dreamnav/gpusim/strata.py as pid_strata (Step 0), shown here for review ---
def sample(stratum, n, seed):
    rng = np.random.default_rng(seed)
    e = np.column_stack([rng.uniform(-.3, .3, n), rng.uniform(-.3, .3, n), rng.uniform(-np.pi, np.pi, n)])
    last = e + rng.normal(0, .01, (n, 3))
    irpy = np.column_stack([rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.uniform(-50, 50, n)])
    tv = rng.uniform(-1, 1, (n, 3)) * [.8, .8, .4]
    yaw_t, rate = rng.uniform(-np.pi, np.pi, n), rng.uniform(-.6, .6, n)
    vel = rng.uniform(-1.2, 1.2, (n, 3))
    if stratum == "clips":       # torque and PWM clips and integral clips active
        last = e + rng.choice([-1, 1], (n, 3)) * rng.uniform(.2, .5, (n, 3))
        irpy = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-3, 3, n), rng.uniform(-3000, 3000, n)])
        tv = rng.uniform(-6, 6, (n, 3))
    elif stratum == "yaw_cross":  # yaw crossing +-pi between last_rpy and cur
        e[:, 2] = np.pi - rng.uniform(0, .02, n); last[:, 2] = -np.pi + rng.uniform(0, .02, n)
        flip = rng.random(n) < .5; e[flip, 2] *= -1; last[flip, 2] *= -1
    elif stratum == "tilt":
        e[:, :2] = rng.choice([-1, 1], (n, 2)) * rng.uniform(np.deg2rad(30), np.deg2rad(80), (n, 2))
    quat = Rotation.from_euler("xyz", e).as_quat()
    pos = rng.uniform(-3, 3, (n, 3)); pos[:, 2] = rng.uniform(.3, 2.7, n)
    return pos, quat, vel, last, irpy, tv, yaw_t, rate
# --- end of strata.py body; the test file itself does not redefine `sample` ---


@pytest.mark.parametrize("stratum", ["nominal", "clips", "yaw_cross", "tilt"])
def test_e1_pid_matches_dslpid(stratum):
    o = BulletOracle()
    pos, quat, vel, last, irpy, tv, yaw_t, rate = sample(stratum, 500, {"nominal": 1, "clips": 2, "yaw_cross": 3, "tilt": 4}[stratum])
    want = np.array([o.pid(pos[i], quat[i], vel[i], np.zeros(3), last[i], irpy[i], np.zeros(3), tv[i], yaw_t[i], rate[i])[0]
                     for i in range(len(pos))])
    t = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    rpm, new = compute_control(PIDState(t(last), t(irpy), torch.zeros(len(pos), 3, dtype=torch.float64)),
                               t(pos), t(quat), t(vel), t(tv), t(yaw_t), t(rate))
    assert np.abs(rpm.numpy() - want).max() <= TOL
    o.close()


def test_pid_state_update_matches_dslpid():
    o = BulletOracle()
    pos, quat, vel, last, irpy, tv, yaw_t, rate = sample("clips", 200, 5)
    t = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    _, new = compute_control(PIDState(t(last), t(irpy), torch.zeros(200, 3, dtype=torch.float64)),
                             t(pos), t(quat), t(vel), t(tv), t(yaw_t), t(rate))
    for i in range(200):
        _, l2, ir2, ip2 = o.pid(pos[i], quat[i], vel[i], np.zeros(3), last[i], irpy[i], np.zeros(3), tv[i], yaw_t[i], rate[i])
        assert np.allclose(new.last_rpy[i].numpy(), l2, atol=1e-12)
        assert np.allclose(new.integral_rpy_e[i].numpy(), ir2, atol=1e-9)
        assert np.allclose(new.integral_pos_e[i].numpy(), ip2, atol=1e-12)
    o.close()


def test_clip_stratum_actually_hits_clips():
    pos, quat, vel, last, irpy, tv, yaw_t, rate = sample("clips", 500, 2)
    o = BulletOracle()
    rpms = np.array([o.pid(pos[i], quat[i], vel[i], np.zeros(3), last[i], irpy[i], np.zeros(3), tv[i], yaw_t[i], rate[i])[0]
                     for i in range(500)])
    lo, hi = C.PWM2RPM_SCALE * C.MIN_PWM + C.PWM2RPM_CONST, C.PWM2RPM_SCALE * C.MAX_PWM + C.PWM2RPM_CONST
    assert (np.isclose(rpms, lo)).any() and (np.isclose(rpms, hi)).any()
    o.close()
```

- [ ] **Step 2:** run. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3:** implement per the Interfaces block.
- [ ] **Step 4:** run. Expected: 6 passed.
- [ ] **Mutants (Claude):** each must go red: (a) wrap the rpy difference to [−π, π]; (b) "fix" the repack to `[x,y,z,w]`; (c) drop the [0:2] integral clip; (d) torque clip ±3000; (e) use `as_euler('xyz')` (extrinsic).
- [ ] **Step 5:** commit `Phase 12r T5: batched DSLPID port (E1)`.

### T6: PyBullet state extract and restore (Delegate)

**Files:** modify `dreamnav/env.py` (add two methods after `_state`); create `tests/test_env_sim_state.py`

**Interfaces (produces).**
- `DreamNavEnv.get_sim_state(self) -> dict`. Keys, each a numpy copy: `pos`, `quat`, `vel`, `ang_vel` (from `_state()`); `last_rpy`, `integral_rpy_e`, `integral_pos_e` (from `self.pid`); `yaw_target` (float); `goal_index`, `steps` (int); `previous_action` (float32[4]); `layout_id` (int); `done` (bool).
- `DreamNavEnv.set_sim_state(self, s: dict, keep=None)`. Requires a prior `reset(options={"layout_seed": s["layout_id"]})` (raise `ValueError` if `self.layout_id != s["layout_id"]`). Then:
  - `p.resetBasePositionAndOrientation(self.drone, pos, quat)`;
  - `p.resetBaseVelocity(self.drone, vel, ang_vel)`;
  - `self.aviary._updateAndStoreKinematicInformation()`;
  - sets the PID members and the env fields.

  `keep` is a test hook: an iterable of key names to **skip**, so the known-bad case can drop `last_rpy`. Nothing else in `env.py` changes.

- [ ] **Step 1: write the failing tests.**

```python
import numpy as np

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv

LAYOUT = 700501
ACTIONS = np.random.default_rng(3).uniform(-1, 1, (60, 4)).astype(np.float32)


def fly(env, actions):
    out = []
    for a in actions:
        obs, r, term, trunc, _ = env.step(a)
        out.append(np.concatenate([env._state()[:16], obs, [r]]))
        if term or trunc:
            break
    return np.array(out)


def test_round_trip_replays_bit_identically():
    a = DreamNavEnv(EnvConfig(scenario="challenge")); a.reset(options={"layout_seed": LAYOUT})
    fly(a, ACTIONS[:20]); s = a.get_sim_state(); want = fly(a, ACTIONS[20:])
    b = DreamNavEnv(EnvConfig(scenario="challenge")); b.reset(options={"layout_seed": LAYOUT})
    b.set_sim_state(s); got = fly(b, ACTIONS[20:])
    assert got.shape == want.shape and np.abs(got - want).max() <= 1e-9
    a.close(); b.close()


def test_dropping_last_rpy_diverges():
    a = DreamNavEnv(EnvConfig(scenario="challenge")); a.reset(options={"layout_seed": LAYOUT})
    fly(a, ACTIONS[:20]); s = a.get_sim_state(); want = fly(a, ACTIONS[20:])
    b = DreamNavEnv(EnvConfig(scenario="challenge")); b.reset(options={"layout_seed": LAYOUT})
    b.set_sim_state(s, keep={"last_rpy"}); got = fly(b, ACTIONS[20:])
    assert np.abs(got[: min(len(got), len(want))] - want[: min(len(got), len(want))]).max() > 1e-6
    a.close(); b.close()


def test_layout_mismatch_raises():
    a = DreamNavEnv(EnvConfig(scenario="challenge")); a.reset(options={"layout_seed": LAYOUT})
    s = a.get_sim_state(); a.reset(options={"layout_seed": LAYOUT + 1})
    try:
        a.set_sim_state(s)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    a.close()
```

- [ ] **Step 2:** run. Expected: FAIL (`AttributeError: get_sim_state`).
- [ ] **Step 3:** implement per the Interfaces block.
- [ ] **Step 4:** run `tests/test_env_sim_state.py` and `tests/test_p12r_env_golden.py`. Expected: 4 passed.
- [ ] **Mutants (Claude):** each must go red: (a) skip `_updateAndStoreKinematicInformation`; (b) do not restore `integral_rpy_e`; (c) do not restore `yaw_target`.
- [ ] **Step 5:** commit `Phase 12r T6: env sim-state extract/restore`.

### T7: Geometry: lidar and clearance (Delegate)

**Files:** create `dreamnav/gpusim/geometry.py`, `tests/test_gpusim_geometry.py`

**Interfaces (produces).**
- `room_boxes(W: Tensor[N]) -> (center[N,6,3], half[N,6,3])`: the 5 room boxes plus the floor box, exactly as `DreamNavEnv.reset` L120–124, in that order.
- `INSIDE_ORIGIN: str = "ignore"`. A box that contains the ray origin (slab `t_enter < 0 <= t_exit`) yields no hit; other boxes on the ray are still tested. This matches review probe1 (Bullet: hit object −1, fraction 1.0, from 3 depths × 3 directions inside one box). The alternatives `"exit_hit"` (hit at `t_exit`) and `"zero"` (range = LIDAR_START) stay implemented so T8 can switch if its multi-box probe disagrees.
- `lidar_ranges(pos[N,3], quat[N,4], box_c[N,B,3], box_h[N,B,3], box_mask[N,B]) -> Tensor[N,32]`:
  - ray directions = `lidar_directions()` from `env.py`, as a literal 32×3 table, rotated by `quat_to_matrix(quat)`;
  - each ray runs from `pos + d·LIDAR_START` to `pos + d·LIDAR_RANGE`;
  - slab test against masked boxes and the plane z = 0;
  - range = `LIDAR_START + t` for the nearest hit with t ∈ [0, LIDAR_RANGE − LIDAR_START], else `LIDAR_RANGE`.
- `clearance(pos, quat, box_c, box_h, box_mask) -> Tensor[N]`: the signed distance between the drone's collision cylinder (radius `CYL_RADIUS`, half-length `CYL_HALF_LEN`, axis = body z) and the nearest masked box or the plane. Negative means penetration. The algorithm is specified by Claude and implemented exactly as written:
  - **Plane:** `pos_z − (L·|a_z| + r·sqrt(max(0, 1 − a_z²)))`. This is the exact support function of the cylinder along −z, with a = body z axis, r = `CYL_RADIUS`, L = `CYL_HALF_LEN`.
  - **Each box, separated case:** alternating projections between the cylinder solid and the box, `CLEARANCE_ITERS = 64` fixed iterations. Start from `y = clamp(pos, c−h, c+h)` and repeat `x = proj_C(y); y = clamp(x, c−h, c+h)`.
    - `proj_C(y)`: with `d = y − pos`, `s = d·a`, `w = d − s·a`, `ρ = ‖w‖`, the result is `pos + clamp(s, −L, L)·a + w·min(1, r/max(ρ, 1e-30))`.
    - The distance is `‖x − y‖`.
  - **Overlap (distance ≤ 1e-9):** clearance = `−max_q max(0, min_i(h_i − |q_i − c_i|))` over 34 cylinder points q: the 2 cap centres and 16 equally spaced points on each rim circle. Negative magnitudes are approximate (documented); only their sign and magnitudes near 0 are used.
  - The result is the min over masked boxes and the plane.

  Alternating projections between two disjoint convex sets converge to a closest pair, so the separated case is exact in the limit. If the reference test fails only from slow convergence, Claude (not the delegate) raises `CLEARANCE_ITERS`.
- `contact(pos, quat, box_c, box_h, box_mask, delta: float) -> Tensor[N] bool`: `clearance < delta`. The default `DELTA = 0.002` is replaced by T8.

- [ ] **Step 1: write the failing tests.**
  - `test_lidar_directions_table_matches_env`: equality with `dreamnav.env.lidar_directions()`, atol 0.
  - `test_lidar_matches_exact_numpy_slab`: 2,000 random states and layouts from `challenge_layout(700500+i)` for i in 0..10 (fixture ids), with boxes plus room boxes. A numpy float64 reference slab test is written in the test file and applies the same inside-origin rule (`t_enter < 0 <= t_exit` → that box is skipped); `atol 1e-12`. This tests our math, not Bullet.
  - `test_lidar_hits_plane`: a drone at z = 1, level; the downward rays (elevation −45°) have range `1/sin(45°)` ± 1e-12.
  - `test_clearance_matches_refined_optimiser`: 300 random poses within 2 cm of a box face, edge or corner, tilt ≤ 60°.
    - **Reference:** `scipy.optimize.minimize(method="SLSQP", tol=1e-14)` of ‖x − y‖² over x in the cylinder (constraints |s| ≤ L, ρ² ≤ r²) and y in the box (bounds), started from the best of 2,000 sampled cylinder points.
    - **Separated poses (reference > 1e-6):** |Δ| ≤ 1e-5.
    - **Penetrating poses:** the sign agrees.
  - `test_clearance_level_drone_face_contact`: a level drone whose cylinder side is 1 mm from a wall face gives clearance 0.001 ± 1e-9; the cap 1 mm above the floor box top gives 0.001 ± 1e-12.
  - `test_lidar_inside_origin_convention`: parametrised over the three `INSIDE_ORIGIN` values. It sets the module constant and checks the documented behaviour on a ray starting inside box A with box B further along the ray. `"ignore"` hits B, `"exit_hit"` hits A's exit face, `"zero"` gives LIDAR_START.
- [ ] **Step 2:** run. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3:** implement per the Interfaces block. Fully batched: the [N, 32, B] slab intersection uses `torch.where`, no loops over N or B.
- [ ] **Step 4:** run. Expected: 8 passed (with the parametrisation).
- [ ] **Mutants (Claude):** each must go red: (a) range without `+LIDAR_START`; (b) ignore `box_mask`; (c) cylinder treated as a sphere of radius 0.06; (d) plane omitted; (e) `CLEARANCE_ITERS = 2`.
- [ ] **Step 5:** commit `Phase 12r T7: gpusim lidar and clearance`.

### T8: Lidar pilot, inside-origin convention, δ calibration (Claude)

**Files:** create `scripts/p12r/lidar_pilot.py` and `scripts/p12r/delta_cal.py`; modify `INSIDE_ORIGIN` and `DELTA` in `geometry.py`; record in `part1-results.md`.

- [ ] **Inside-origin probe:** cast `BulletOracle.rays` from inside a box (5 depths × 6 directions) and set `INSIDE_ORIGIN` to the observed behaviour. If Bullet's behaviour fits none of the three values, add a fourth with a test.
- [ ] **Multi-box inside-origin probe:** a ray starting inside box A, with box B further along it. Record whether Bullet hits B. If it does not, switch `INSIDE_ORIGIN` or add a fourth value with a test.
- [ ] **Contact-timing probe (C1, before T11 is delegated):** `scripts/p12r/contact_timing.py`, extending review probe6.
  - Fly a level drone into a wall at 0.5 m/s and 1.5 m/s, plus one 45°-tilted approach. Record, per physics substep, the gap and `len(getContactPoints)` after each `aviary.step`.
  - Confirm that the contacts reported after a control iteration's 4th substep reflect the pose after substep 3. If they do not, rewrite the T11 contact rule to whatever the data shows before T11 is delegated, and record the change.
- [x] **Lidar pilot (E3 pilot, spec §P1.3):** done 2026-12-05, see part1-results §E3-pilot.
  - **Input:** 500 states from reference flights on the **E3 pilot span 700200–700299** (`fly_and_log` from T12 with the P-sim s0 final policy; never `GATE_SPAN`). The pilot therefore runs after T12; T8's other items do not wait.
  - **Compare:** 32 rays each, replica vs `rayTestBatch`, giving the Δrange distribution.
  - **Diagnose:** every gross miss (> 0.1 m); inspect the 4.28 m hit/miss case from §P1.1, using the reviewer's `ray_err.py` as a starting point.
  - **Freeze:** write the final E3 thresholds into `gate.THRESHOLDS["E3"]`, into `part1-results.md` §E3-pilot, and into the "Frozen E3 thresholds" block below. Commit all three before T15 starts.
    - The spec values stand unless the pilot shows they are unreachable for a diagnosed, benign reason (user authority, 2026-12-04).
    - Any change is disclosed with the Part 1 results.
    - After any gate data exists, the values never change.

  **Frozen E3 thresholds** (filled in by T8; empty means T15 must not start):
  - tier 1: |Δrange| < 1e-4 m on ≥ 99 % of rays
  - tier 2: < 0.05 m on ≥ 99.9 % of rays
  - gross misses (> 0.1 m): ≤ 5e-4 of rays, each inspected by an automated tangency check: a gross ray passes only if the disputed box is tangent to the exact ray, i.e. (Bullet shorter) the exact ray misses the box Bullet hit by ≤ 1.0 mm, or (Bullet longer) the exact ray enters the box the replica hits by ≤ 0.2 mm (`scripts/p12r/lidar_tangency.py` method; segment sampled at 10 µm). Any non-tangent gross ray fails E3.
  - changed from spec? yes, tier 3 only: rate 1e-4 → 5e-4, plus the tangency check (reason: pilot 2026-12-05 measured 2.3e-4 of 467,968 rays and 3.1e-4 of the 500-state sample, all 106 diagnosed as tangent rays inside Bullet's ~1 mm collision margin, max miss 0.70 mm / max graze 0.14 mm; not a replica defect. Tiers 1–2 met as specified: 99.67 % and 99.98 %. Disclosed with the Part 1 results.)
- [ ] **δ calibration, per feature:** bisect δ to 0.1 mm so that `geometry.contact` agrees with `BulletOracle.contact` on the gap sweep [−5 mm, +10 mm]. Do this **separately for faces, edges and corners**, with ≥ 700 poses each over walls, ceiling, floor box and layout boxes, and tilts that include > 30°. Also log `BulletOracle.closest_distance` minus the replica gap (the review measured ≈ −1.0 mm).
  - If the three δ agree within 0.2 mm, set the single `DELTA` to their mean.
  - Otherwise Claude adds per-feature δ (`clearance` also returns the feature class) as a Claude edit with its own test, and records it.
- [x] Test `test_delta_is_calibrated` (WSL, 300 poses, seed 21) asserts ≥ 99.0 % agreement (E4 amended from 99.5 %, user 2026-12-04) and the ±0.5 mm band. Known-bad: δ + 2 mm drops below the threshold (asserted in the test).
- **T8 outcome (2026-12-04, Claude):** inside-origin = `ignore` confirmed (5 depths × 6 dirs; box B behind A is hit at B's face). Contact timing (C1) confirmed: G5 unchanged. Per-feature δ differed by 0.8 mm (face 2.7, edge 2.2, corner 1.9 mm) because Bullet rounds box edges/corners by its margin; replaced by a single shrink model (`CONTACT_SHRINK` = 1.2 mm on boxes, `DELTA` = 3.9 mm), 99.50–99.58 % agreement on 23k poses. Recorded as a takeover in `scripts/p12r/takeovers.md`. Lidar pilot + E3 freeze still owed: run after T12, before T15.
- [ ] Commit: `Phase 12r T8: lidar convention, E3 thresholds frozen, contact delta calibrated`.

### T9: Copy the subgoal and gp code from 9b43f25 (Delegate)

**Files:**
- Modify `dreamnav/route_subgoals.py`: append `SubgoalTracker` and `SubgoalObservation` verbatim from `git show 9b43f25:dreamnav/route_subgoals.py`, plus its `import gymnasium as gym`. **Not** `SubgoalPolicyController`: it needs `dreamnav.policy`, which is absent on this branch.
- Create `dreamnav/goal_progress.py`, verbatim from `9b43f25`.
- Create `dreamnav/gpusim/subgoal.py`: `pad_paths` and `batched_subgoal` verbatim from `9b43f25:dreamnav/dream.py` L54–121. Imports: `numpy`, `torch` only.
- Create `tests/test_goal_progress.py`, verbatim from `9b43f25`.
- Create `tests/test_gpusim_subgoal.py`.

**Interfaces (produces):** `batched_subgoal(paths[N,L,2], waypoint[N,3], position[N,3], start_arc[N], lookahead=0.8) -> (point[N,3], arc[N])`; `pad_paths(list) -> (np.ndarray[P,L,2], lengths[P])`; `goal_progress(start, goals, trajectory, radius=...)`.

- [ ] **Step 1 (Claude writes these, the delegate does not):**
  - Copy `tests/test_goal_progress.py`.
  - Into `tests/test_subgoal_tracker.py`, copy exactly two tests from `9b43f25:tests/test_subgoal_policy.py` L32–77: `test_subgoal_observation_equals_route_controller_step_by_step` and `test_subgoal_observation_refuses_non_challenge`, trimmed as follows:
    - remove every `flier` line, the `seen`/`inner` lines, the `normalize(...)` assertion and `len(seen) >= 20`;
    - the remaining imports are `asdict`, `numpy`, `pytest`, `torch`, `EnvConfig`, `MPCConfig`, `PathPilot`, `DreamNavEnv`, `GRUWorldModel`, `RouteSubgoalController` and `SubgoalObservation`;
    - keep `LAYOUT = 900_501`, `SMALL` and `world_file`.
  - Write `test_batched_subgoal_matches_scalar`: 1,000 random positions on paths from `challenge_layout(700500+i)` (i in 0..10), start arcs random in [0, total]. `batched_subgoal` must equal `route_subgoals.subgoal` row by row, atol 1e-12.
- [ ] **Step 2:** run. Expected: FAIL (`ImportError`).
- [ ] **Step 3:** copy the code verbatim. **Do not edit the copied code.** Run `git diff 9b43f25 -- <file>` on the copied ranges to prove it.
- [ ] **Step 4:** run. Expected: all pass.
- [ ] **Mutants (Claude):** lookahead 0.7 must go red.
- [x] **Step 5:** commit `Phase 12r T9: subgoal and gp code copied from 9b43f25`.
- **T9 outcome (2026-12-04, Claude, no delegation):** the task's premise was stale. `9b43f25` is an ancestor of this branch, so `SubgoalTracker`, `SubgoalObservation` (and `SubgoalPolicyController`; `dreamnav/policy.py` exists), `goal_progress.py`, `tests/test_goal_progress.py` and the two tracker tests (`tests/test_subgoal_policy.py`) were already present, byte-identical to `9b43f25`; `tests/test_subgoal_tracker.py` was not created. The only new code is `dreamnav/gpusim/subgoal.py`, a `git show | sed` extract of `9b43f25:dreamnav/dream.py` L54–117 (L118–121 are `NAMES`, not code), plus `tests/test_gpusim_subgoal.py`: scalar match at atol 1e-12 on 1,000 cases from 700500–700510, a verbatim-source guard against `dream.py`, and an import-isolation guard. Mutants: lookahead 0.7 and an added `import gymnasium` both red.

### T10: Spans and layout pool (Delegate)

**Files:** create `dreamnav/gpusim/spans.py`, `dreamnav/gpusim/layout_pool.py`, `tests/test_gpusim_layout_pool.py`

**Interfaces (produces).**
- `spans.py`: `POOL_SPAN = (600000, 620000)`, `GATE_SPAN = (700000, 700200)`, `PILOT_SPAN = (700200, 700300)`, `FIXTURE_SPAN = (700500, 700511)`, `GATE3_SPAN = (700300, 700500)` (`# rev 3`: the Gate 3 PathPilot course set, 200 courses, never used elsewhere), `ROUTE_GOLDEN_ID = 900501`. Spans are half-open train ids.
- `@dataclass class LayoutPool`, all tensors on CPU float64 unless stated:
  - `ids: Tensor[P] int64`, `W: Tensor[P]`, `start: Tensor[P,3]`, `goals: Tensor[P,3,3]`;
  - `box_c: Tensor[P,B,3]`, `box_h: Tensor[P,B,3]`, `box_mask: Tensor[P,B] bool` (B = 16: the room boxes first, from `room_boxes`, then the layout boxes; unused slots masked);
  - `paths: Tensor[P,3,L,2]` (per leg, padded with `pad_paths` semantics, L = the max over the pool);
  - `path_len: Tensor[P,3] int64`.
  - Methods: `to(device)` and `save(path)`/`load(path)` (`torch.save` of a dict).
- `build_pool(ids: Sequence[int], workers: int = 8) -> LayoutPool`: runs `challenge_layout` in a `multiprocessing.Pool(workers)` with `chunksize=64`.

- [ ] **Step 1: write the failing tests.**
  - `test_spans_are_disjoint_and_unreserved`: the spans (and `ROUTE_GOLDEN_ID`) are pairwise disjoint, all lie below 1,000,000 (the train split), and none intersects `RESERVED_LAYOUT_IDS` or the literal list `PLANNED = [(1300000, 1300049), ..., (1420000, 1420149)]`. Claude pastes the evaluation rows of `data/planned-ranges.json` into that list in Step 1, because `data/` is parked during delegation. Known-bad: the test also asserts that a span `(1410100, 1410101)` *is* flagged by the same overlap function.
  - `test_pool_rows_equal_challenge_layout`: `build_pool(range(700500, 700511), workers=2)`. For each row, compare start, goals, W, the masked boxes (order: the 6 room boxes, then `layout["boxes"]` in order), and the unpadded paths with `challenge_layout(id)`, using `array_equal`.
  - `test_pool_round_trips_through_save`: `tmp_path`, equal tensors.
  - `test_box_capacity_is_enough`: for 500 ids from `POOL_SPAN`, `len(layout["boxes"]) + 6 <= 16`.
- [ ] **Step 2:** run. Expected: FAIL.
- [ ] **Step 3:** implement. Raise `ValueError` if a layout needs more than 16 boxes.
- [ ] **Step 4:** run. Expected: 4 passed.
- [ ] **Mutants (Claude):** each must go red: (a) the room boxes appended after the layout boxes; (b) paths padded with zeros.
- [ ] **Step 5:** commit `Phase 12r T10: id spans and layout pool`.
- [ ] **Claude, after merge of T10:** build the full pool once in WSL: `build_pool(range(*POOL_SPAN), workers=16).save("runs/phase12r/layout-pool.pt")`. Record its sha256 and build time in `part1-results.md`.

### T11: `GpuSim` env step (Delegate)

**Files:** create `dreamnav/gpusim/sim.py`, `tests/test_gpusim_sim.py`

**Interfaces.**
- Consumes: T1–T10 as declared above.
- Produces `class GpuSim`:
  - `__init__(self, pool: LayoutPool, n_envs: int, device, dtype=torch.float64, seed: int = 0, config: EnvConfig = EnvConfig(scenario="challenge"), conventions: Conventions = Conventions(), subgoal: bool = True)`. It keeps a `torch.Generator(device)` seeded with `seed`.
  - `reset(self, layout_index: Tensor[N] | None = None) -> (obs[N,44], policy_obs[N,44])`. With no `layout_index`, it draws uniformly from the pool with the generator; this is the course-start reset (G9). A Part 2 hook `reset_rows(mask, layout_index, start_override=None)` exists with `start_override` unused in Part 1.
  - `step(self, action: Tensor[N,4]) -> (obs, policy_obs, reward[N], terminated[N], truncated[N], info: dict[str, Tensor])`, where `info` holds:
    - `collision`, `success`, `reached`, `goal_index`, `position`;
    - `collision_iter` (int64): the 0-based control iteration in which collision was first flagged, or −1 if none. In terms of the reference log, `collision_iter == aviary_steps − 1` on a collision step, where `aviary_steps` ∈ 1..6 is the number of `aviary.step` calls in that env step; on a non-collision step `aviary_steps == 6` and `collision_iter == −1`;
    - `terminal_obs[N,44]` and `terminal_policy_obs` (valid where done);
    - `model_next_obs`.

    The step semantics are `DreamNavEnv.step` L170–216, batched:
    - cast the action to float32, then clip it to [−1, 1] in float32, exactly as the env does. The float32 action is also what `previous_action` stores and what the smoothness term ‖Δa‖² sums, in float32. Only then is it upcast to `dtype` for the velocity target;
    - per control iteration, for not-yet-collided rows only:
      - velocity target = `heading_rotation(rpy_yaw)` · (a[:3]·[.8, .8, .4]), where `rpy_yaw` comes from `bullet_euler_from_quat(quat)[...,2]`, as `state[9]`;
      - yaw_target += a3·0.6/60, then wrapped with `(x+π) % (2π) − π`;
      - `compute_control`;
      - 4 × `physics_step`, keeping the pose after substep 3 (`pose3`);
      - collision = `contact(pose3, DELTA)` **or** the bounds rule on the post-substep-4 pose: `|x| > 3.96 or |y| > W − .04 or z < .08 or z > 2.96`. The contact check uses the substep-3 pose because Bullet's `getContactPoints` after `aviary.step` reports the contacts computed before the last integration (review probe6; T8 re-confirms; spec rev 5 G5);
      - newly collided rows are frozen for the remaining iterations (the `where` masks on `RigidState` and `PIDState`, plus yaw_target);
    - after the loop: `model_next` obs with the old goal, progress, reached = d < 0.3 and not collision, goal_index += reached, success = goal_index == 3, the reward formula of L205–208 with `EnvConfig` weights, terminated, truncated at 600;
    - `policy_obs` = obs with [41:44] replaced via `batched_subgoal` when `subgoal`, using the tracker semantics of `SubgoalTracker` (the arc resets when the leg changes; leg ≥ 3 returns the raw obs);
    - **same-step autoreset** of done rows (G9), with `terminal_*` holding the pre-reset values.
  - The obs channels are `ranges, vel, rpy (bullet_euler_from_quat), ang_vel, goal − pos`, float32 output; internal state stays in `dtype`.
  - `get_state(self) -> dict[str, Tensor]` / `set_state(self, d)`: the full sim state, including the generator state, `layout_index`, tracker leg/arc, previous_action, steps, goal_index and yaw_target. Needed for Part 2 resume and for the gate.
  - `from_env_state(self, row: int, s: dict, tracker_leg: int | None, tracker_arc: float)`: loads a `DreamNavEnv.get_sim_state()` dict plus the logged `SubgoalTracker` state (`leg`, with `None` stored as −1, and `arc`) into one row. The layout is found by id in the pool, or built one-off with `layout_pool.build_pool([id])` and merged in. Used by E5.
  - All work happens inside `gpusim_precision()`.

- [ ] **Step 1: write the failing tests** (CPU, float64, small N; GPU variants marked `@pytest.mark.skipif(not torch.cuda.is_available())`).
  - Shared helper `assert_e5_step(env_obs, sim_obs, env_r, sim_r)` in the test file (`# spec rev 5`):
    - `abs(Δobs[32:44]).max() < 1e-5`;
    - lidar `abs(Δobs[0:32]).max() < E3_TIER2` (0.05, or the T8-frozen value);
    - `abs(Δr − 0.1·Δc) <= 1e-5` with `c = max(0, 0.3 − obs[0:32].min())` per simulator.
  - `test_sim_matches_env_one_episode`: pool = `build_pool([700510])`. `DreamNavEnv` and `GpuSim(n_envs=1)` from the same start, with the same 40 random actions (seed 5). Per step: |Δpos| < 1e-6, `assert_e5_step`, identical terminated and truncated. This is the E5 bound on a single episode, used here as a smoke; the gate is T15.
  - `test_sim_wall_entry_matches_env`: parametrised over speed 0.5 and 1.5 m/s. Use `DreamNavEnv.set_sim_state` and `GpuSim.from_env_state` to place a level drone 0.15 m from a room wall with velocity toward it, then step with action (1, 0, 0, 0) in the wall's heading until done. The collision env step and `collision_iter` (env side: from counting `aviary.step` calls with a wrapper) must be identical. `# rev 3`: this is a restored state (`set_sim_state` is not exact, T6), so per-step |Δpos| is judged against the T6 restore-drift bound (10× the measured drift: 4.9e-3 m for ≤ 4 steps), never against 1e-6; if the flags differ, Claude checks whether the gap at the flagged iteration lies within that bound of δ before calling it a defect.
  - `test_sim_bit_equal_under_training_precision` (CUDA only): run 20 steps of `GpuSim(float32, N=64)` twice from the same `set_state`. The first run uses default global flags; the second runs with `torch.backends.cuda.matmul.fp32_precision = "tf32"` and `cudnn.conv.fp32_precision = "tf32"` set globally and inside `torch.autocast("cuda", dtype=torch.bfloat16)`, the training process's state. obs, reward and `geometry.lidar_ranges` outputs are `torch.equal`. Known-bad half: `geometry.lidar_ranges` called directly under that autocast **without** `gpusim_precision()` differs from the pinned result, which proves the test can see the difference. (This covers spec §P1.2 "a test runs E3 and E5 under the exact global flags and autocast state of the training process".)
  - `test_sim_masked_break_freezes_collided_env`: 2 rows. Row 0 is placed 1 mm from a wall, flying into it; row 1 is in free space. After one step, row 0's position equals its position at `collision_iter`, re-simulated separately with only `collision_iter + 1` control iterations; row 1 equals a solo run of row 1.
  - `test_sim_yaw_wrap_matches_env`: an episode with a3 = +1 constant for 60 steps (yaw crosses π), vs `DreamNavEnv`, with |Δpos| < 1e-6 and `assert_e5_step`.
  - `test_sim_success_step_matches_env`: set the state 0.05 m from the last goal, moving toward it. Reward, success and `policy_obs == obs` match the env with `SubgoalObservation`. `# rev 3`: restored state, so obs[32:44] is judged against the T6 drift bound (pos 4.9e-3, vel 7.4e-2) and not 1e-5; success and terminated must be identical.
  - `test_sim_autoreset_row`: force a collision. `terminated` is True, `terminal_obs` equals the collided obs, the returned obs equals a fresh reset obs for the new layout index, the PID state is zero, tracker leg 0, arc 0.
  - `test_sim_state_dict_resumes_identically`: step 10, `get_state`, step 10 more (A). Then a fresh sim with `set_state`, stepped 10 (B). A == B exactly, autoreset draws included.
  - `test_sim_policy_obs_matches_subgoal_wrapper`: 40 steps vs `SubgoalObservation(DreamNavEnv)`; `policy_obs[32:44]` within 1e-5, lidar by `assert_e5_step`'s lidar rule.
  - `test_sim_float32_runs`: dtype float32, N = 64, 20 steps; finite outputs.
- [ ] **Step 2:** run. Expected: FAIL.
- [ ] **Step 3:** implement per the Interfaces block. No per-env Python loops in `step`. The control loop is a 6-iteration Python loop and the physics loop a 4-iteration one, both over batched tensors.
- [ ] **Step 4:** run. Expected: 11 passed (the CUDA-only test is skipped without CUDA).
- [ ] **Mutants (Claude):** each must go red: (a) no freezing of collided rows; (a2) contact checked on the post-substep-4 pose (caught by the 1.5 m/s wall entry); (a3) smoothness computed in float64 from the uncast action; (b) yaw_target not wrapped; (c) `reached` without `not collision`; (d) the smoothness term on the raw action; (e) autoreset without the tracker reset; (f) the generator state left out of `get_state`.
- [ ] **Step 5:** commit `Phase 12r T11: GpuSim batched env step`.

### T11b: A1 throughput pre-check on the 4090 (Claude; spec §11 A1, A6, A7)

**Amended by spec A8 (2026-12-04, user):** the decision run is on one Cloud Bursting A100 (c12m85-a100-1), not the 4090; settings unchanged; the 4090 is measured with the same script as report-only (never decides).

Runs right after T11 is committed and before T12. A measurement and a go/no-go decision, so Claude runs it; it is not delegated.

**Files:** create `scripts/p12r/a1_precheck.py`; results go to `part1-results.md` §T11b.

- [ ] **Script.** `a1_precheck.py --hidden 2048|256` on `cuda`:
  - (a) `GpuSim(build_pool(range(600000, 600256)), n_envs=4096, device="cuda", dtype=torch.float32, seed=0)`, `reset()`, then steps with actions pre-drawn uniform in [−1, 1] from `torch.Generator("cuda").manual_seed(0)`, shape [220, 4096, 4]; autoreset on.
  - (b) an untrained W1 network: `nn.Sequential` of 3 blocks Linear → LayerNorm → GELU of width `--hidden`, then Linear to 11; input `torch.randn(4096, 20)`; fp32 weights, forward under `torch.autocast("cuda", dtype=torch.bfloat16)` and `torch.no_grad()`.
  - Both: no `torch.compile`; 20 warm-up iterations, then 3 repeats of 200 timed iterations bracketed by `torch.cuda.synchronize()`; rate = 4096·200 / median repeat seconds.
  - Prints one JSON line: `{"hidden", "sim_tps", "model_tps", "ratio", "repeats_s": {"sim": [...], "model": [...]}, "gpu", "torch"}`.
- [ ] **Self-check before trusting it:** the model side at `--hidden 2048` must be slower than at `--hidden 256` (known-good/known-bad ordering), and `sim_tps` with n_envs 4096 must exceed n_envs 64 (scaling sanity). Record both.
- [ ] **Decision (rule fixed in spec A1/A7, no grey zone):** run `--hidden 2048`. ratio ≥ 10 → continue to T12. ratio < 10 → run `--hidden 256` (A6); ≥ 10 → continue to T12 with S-mlp's W1 = 256³ (disclosed deviation); < 10 → stop Part 1 here, record 12r as a design study, and report to the user before any further task.
- [ ] Record rates, ratio, the exact settings and the decision in `part1-results.md` §T11b; commit `Phase 12r T11b: A1 throughput pre-check`.

### T12: Reference logger and strata (Delegate)

**Files:** create `dreamnav/gpusim/reference.py`, `tests/test_gpusim_reference.py`

**Interfaces (produces).**
- `fly_and_log(policy_fn, layout_ids, config, subgoal=True) -> dict[str, np.ndarray]`. It runs `SubgoalObservation(DreamNavEnv)` per layout and, per env step, records `env.get_sim_state()` (flattened into arrays), the wrapper's `tracker.leg` (None → −1) and `tracker.arc`, the action, and per control iteration `(pos, quat, vel, ang_vel, last_rpy, integral_rpy_e, yaw_target)` before each PID call. It wraps `env.pid.computeControl` with a recording closure and restores it in a `finally`. It also records `aviary_steps`, the number of `aviary.step` calls in that env step (1..6), counted with a wrapper that is restored in the same `finally`. The mapping to the replica is `collision_iter = aviary_steps − 1` on collision steps.
- `save_log(path, log)` / `load_log(path)`: npz.
- In `dreamnav/gpusim/strata.py` (T5's module; pybullet-free), add `strata_states(kind: str, n: int, seed: int, pool: LayoutPool) -> dict`. For `"nominal"`, `"clips"`, `"yaw_cross"` and `"tilt"` it delegates to `pid_strata`. It also covers `"near_surface"` and `"collision_steps"`:
  - `"near_surface"`: gaps uniform in [−5 mm, +10 mm] to a sampled face, edge or corner of a wall, the ceiling, the floor box or a layout box, with tilt up to 60°;
  - `"collision_steps"`: pre-step env states 0.03–0.15 m from a surface, with actions pointing into it, for E5.
- `ppo_policy_fn(checkpoint_dir) -> Callable[[np.ndarray], np.ndarray]`: loads `ppo.zip` and `vecnormalize.pkl` and normalises obs as `clip((obs−mean)/sqrt(var+eps), ±clip_obs)` with the stored `obs_rms`, `epsilon` and `clip_obs`. Deterministic `predict`.

- [ ] **Step 1: tests.**
  - `test_log_replays_from_reset` (`# rev 3`, replaces the restore-based replay, which T6 showed cannot be exact): log 1 layout with a fixed random policy; a fresh env reset on the same layout and stepped with the logged actions reproduces every logged `get_sim_state()` array bit-identically (`np.array_equal`). Known-bad: replaying with the action at step 3 perturbed by 1e-3 differs from step 4 on.
  - `test_collision_iter_is_recorded`: a **forced crash**, meaning a level drone placed 0.05 m from a room wall at 1.0 m/s toward it, then flown with action (1, 0, 0, 0) along the wall's heading. On the done step, `info["collision"]` is True and `aviary_steps` < 6. On the previous steps `aviary_steps == 6`.
  - `test_log_records_tracker_state`: the logged `leg`/`arc` equal the wrapper's `tracker.leg`/`tracker.arc` after each step.
  - `test_near_surface_gaps_are_in_range`: the gap computed with `geometry.clearance` lies in [−5 mm, 10 mm] for all samples.
  - `test_ppo_policy_fn_normalisation`: a VecNormalize with known `obs_rms` pickled in `tmp_path` via SB3, and a tiny PPO saved in `tmp_path`; `ppo_policy_fn` output equals `model.predict(VecNormalize.normalize_obs(obs), deterministic=True)`.
- [ ] **Steps 2–5:** red, implement, green, commit `Phase 12r T12: reference logger and strata`.
- [ ] **Mutants (Claude):** each must go red: (a) the normalisation without eps; (b) the PID wrapper not restored (a second env step must still work).

### T13: Gate harness and throughput probe (Delegate)

**Files:** create `dreamnav/gpusim/gate.py`, `scripts/p12r/gate.sh`, `tests/test_gpusim_gate.py`

**Interfaces (produces).**
- `THRESHOLDS`: a dict literal with spec §P1.3 values:
  - E1: `rpm_abs = 1e-6·MAX_RPM`;
  - E2: strict, and the fallback dict;
  - E3: three tiers, copied from T8's "Frozen E3 thresholds" block (`tier1 = (1e-4, 0.99)`, `tier2 = (0.05, 0.999)`, `gross = (0.1, 5e-4)`, `tangent_miss = 1.0e-3`, `tangent_graze = 2.0e-4`); `e3` also needs each row's layout boxes and fails if any gross ray is non-tangent (method of `scripts/p12r/lidar_tangency.py`);
  - E4: `agree = 0.99`, `band = 5e-4` (amended from 0.995, user 2026-12-04);
  - E5 (`# spec rev 5`): `pos = 1e-6`, `obs_state = 1e-5` (obs[32:44] only), `lidar` = the E3 tiers applied to obs[0:32] of the E5 samples, `reward_residual = 1e-5` (|Δr − 0.1·Δc|), `n_free = 1000`, `n_coll = 100`. Collision steps compare `collision`, `terminated`, `success` and `collision_iter` (the replica's) against `aviary_steps − 1` (the log's), exactly;
  - E6: `outcome_agree = 48`, `gp = 0.02`, `pos10 = 0.01`, `frac10 = 0.95`.
- `e1(log, strata) -> dict`, `e2(log, strata, conv) -> dict`, `e3(log) -> dict`, `e4(strata) -> dict`, `e5(log, strata) -> dict`, `e6(policies: dict[str, Callable], layout_ids) -> dict`. Each returns `{"metrics": {...}, "thresholds": {...}, "pass": bool}`. Each takes `dtype` and `device` arguments, so T15 can run fp64 and fp32.
- `# rev 3` **Gate 1** is `e5`: one replica step from a logged state (`from_env_state` loads the dict exactly) against the next logged state of the uninterrupted PyBullet flight; the PyBullet side never restores. Its tolerances are the physical-unit values in `THRESHOLDS["E5"]`, committed before T15 measures anything.
- `# rev 3` **Gate 2:** `e5h(log, horizon=8, dtype, device) -> dict`: from each logged state k (k such that the episode does not end before k+horizon), step the replica with the logged actions k..k+h−1 and compare pos, vel, ang_vel and rpy at every h = 1..horizon with log k+h. Metric per h: the max |Δ| per channel. Pass iff every channel at every h ≤ `THRESHOLDS["E5H"][channel][h]`. `THRESHOLDS["E5H"]` is `None` in this task and is filled in T15 from the PyBullet restore-drift curve **before** Gate 2 runs; `e5h` raises `ValueError` while it is `None`.
- `# rev 3` **Gate 3:** `gate3(layout_ids, dtype, device) -> dict`: `dreamnav.data.PathPilot` flies every course in `layout_ids` (Part 1: `range(*GATE3_SPAN)`, 200 courses) once in `DreamNavEnv` and once in `GpuSim(n_envs=1)` through a shim exposing `paths`, `goals`, `goal_index`, `config` and `_state()` from the GpuSim row (paths from the pool row, unpadded). Per simulator it counts success / collision / timeout; per outcome it computes the Newcombe hybrid-score 95 % CI (method 10, the unpaired form, applied conservatively to the same-course pairs) for the difference of the two rates. Pass iff all three CIs contain 0. It also reports the number of courses whose outcome differs. CI method and course count are fixed here, before any run.
- `throughput(n_envs=4096, steps=1000, dtype, device) -> dict(transitions_per_s, peak_mem_gb, gpu_util_samples)`. `main` runs it for both float32 and float64 when `--throughput` is passed. It samples `nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits` once a second in a thread.
- `main(argv)`: `python -m dreamnav.gpusim.gate --log runs/phase12r/gate-ref/log.npz --out runs/phase12r/gate/<dtype>.json --dtype float64|float32`. It prints one line per metric, `name value threshold PASS/FAIL`.

- [ ] **Step 1: tests (synthetic, no checkpoints).**
  - `test_e1_e2_pass_on_tiny_inputs`: 20 strata states each; asserts that `pass` is True.
  - `test_e2_flags_a_planted_defect`: the replica run with `Conventions(gyro=False)` → `e2(...)["pass"] is False`. This is the known-bad half of the guard.
  - `test_e6_outcome_counting`: fake policies on 3 layouts with known outcomes; the counts are correct.
  - `test_e5_collision_iter_mapping`: a synthetic log row with `aviary_steps = 4` and a replica `collision_iter = 3` counts as a match. With `collision_iter = 4` it does not, and a non-collision row (`aviary_steps = 6`, `collision_iter = −1`) matches.
  - `test_throughput_runs_both_dtypes`: `throughput(n_envs=8, steps=3, dtype=d, device="cpu")` for d in float32 and float64 returns positive `transitions_per_s`. GPU utilisation is an empty list when `nvidia-smi` is absent.
  - `test_main_prints_threshold_lines`: `capsys`; every metric line contains its threshold.
  - `test_e5h_refuses_without_bound` (`# rev 3`): `e5h` raises `ValueError` while `THRESHOLDS["E5H"]` is `None`.
  - `test_e5h_flags_a_planted_drift` (`# rev 3`): with a bound monkeypatched in, a synthetic log whose state k+2 is shifted by 10× the h=2 pos bound fails, and the unshifted log passes.
  - `test_newcombe_ci_known_values` (`# rev 3`): the CI for 56/70 vs 48/80 equals Newcombe (1998) Table II's (0.0524, 0.3339) to 4 decimals; 10/100 vs 10/100 contains 0.
  - `test_gate3_counts_outcomes` (`# rev 3`): with both simulators faked by a stub returning known outcomes on 3 courses, the counts and the differing-course count are correct.
- [x] **Steps 2–5:** red, implement, green, commit `Phase 12r T13: gate harness and throughput probe`.
  - **Implementation choices (disclose with Part 1 results):** (1) E2 passes on the strict bound (T4 reached it); the fallback checks are reported only. (2) E4 uses the `near_surface` stratum, which already covers box faces, edges and corners, walls, the ceiling and the plane, with tilt up to 60°; the clip and yaw strata do not bear on the contact flag. **T15 must confirm at least 500 samples per surface kind.** (3) E5 collision steps compare the collision, terminated and success flags and collision_iter, not reward. (4) E6 and Gate 3 fly all courses as independent rows of one `GpuSim` and use each row's first episode, instead of one `GpuSim(n_envs=1)` per course. (5) E6 thresholds are absolute; a course that ends before step 10 uses its final position. (6) `main` runs E1–E5; T15 calls E6 and Gate 3 directly. Takeover recorded in `scripts/p12r/takeovers.md`.
- [x] **Mutants (Claude):** each must go red: (a) E4 agreement computed over only the non-contact samples; (b) E6 compares gp means with `>` in place of `<=`. Run with `scripts/p12r/t13_mutants.sh`: all 13 (a–l, c2) red.

### T14: SB3 VecEnv adapter (Delegate)

**Files:** create `dreamnav/gpusim/sb3_adapter.py`, `tests/test_gpusim_sb3_adapter.py`

**Interfaces (produces).** `class GpuSimVecEnv(stable_baselines3.common.vec_env.VecEnv)`:
- `__init__(self, sim: GpuSim, use_policy_obs: bool = True)`;
- spaces equal to `DreamNavEnv`'s;
- `reset() -> np.ndarray[N,44]` float32;
- `step_async(actions)` / `step_wait() -> (obs, rewards, dones, infos)`, where each info has `"terminal_observation"` on done rows and `"TimeLimit.truncated"`, as SB3 expects;
- `env_method`, `get_attr`, `set_attr` raise `NotImplementedError` except `get_attr("render_mode")` → `[None]*N`;
- `seed(seed)` reseeds the sim generator;
- `close()`;
- `get_state`/`set_state` pass through to the sim.

- [ ] **Step 1: tests.**
  - `test_adapter_passes_sb3_env_checker_shape_rules`: `stable_baselines3.common.env_checker`-style checks of shapes and dtypes for N = 4.
  - `test_adapter_terminal_observation`: force a done; `infos[i]["terminal_observation"]` equals the sim's `terminal_policy_obs` row.
  - `test_ppo_learns_on_adapter_smoke`: `PPO("MlpPolicy", GpuSimVecEnv(GpuSim(pool, 8, "cpu")), n_steps=16, batch_size=64)` runs `learn(256)` with finite losses.
- [x] **Steps 2–5:** red, implement, green, commit `Phase 12r T14: SB3 adapter over GpuSim`.
  - Delegated (Qwen, 5.8 KB block, one run, verbatim). Choices: spaces built in the adapter by `dreamnav_spaces(config)` (no pybullet import), pinned equal to `DreamNavEnv`'s by a test; `TimeLimit.truncated` = truncated and not terminated on every info; `seed()` reseeds the one shared generator and returns `[seed]*N`; `env_is_wrapped` → `[False]*N`.
- [x] **Mutants (Claude):** each must go red: (a) `terminal_observation` set to the post-reset obs; (b) truncated rows not flagged. `scripts/p12r/t14_mutants.sh`: all 13 (a–m) red.

### T15: Gate run, fp32 tolerances, mutation battery, live smokes (Claude)

> **Amendment rev 3 (user, 2026-12-04; applies to T11, T12, T13, T15; status: written into the T10, T11, T12, T13 and T15 bodies on 2026-12-04, marked `# rev 3`).**
> - **Replay rule.** Any GPU-sim vs PyBullet comparison on states from real flights replays from reset (exact). Restored states (`set_sim_state`/`from_env_state`) are used only where a synthetic state is unavoidable (T11 wall-entry, near-surface strata) and are judged against the measured PyBullet restore-drift bound (T6), never against zero.
> - **Why no long-horizon trajectory gate.** The closed loop amplifies a 5e-3 error to about 0.1 m in 16 steps (physics, not a bug), so multi-step trajectory agreement is reported, never gated.
> - **Gate 1, one step from exactly replayed states.** Tight, per channel, with tolerances in physical units (Bryson-style) written down and committed **before** measuring. Catches wrong physics.
> - **Gate 2, short horizon (~8 env steps).** Bound = the measured growth of PyBullet's own restore drift over the same horizon (from T6 data), not zero. Catches errors that show up only over a few steps.
> - **Gate 3, outcomes rather than trajectories.** A fixed controller, the scripted A* pilot (`dreamnav/data.py` `PathPilot`), flies the same fixed course set in both simulators. Success, collision and timeout rates must agree within their confidence intervals (CI method and course count fixed before running). This joins E6 (the PPO policies).
> - **Recorded consequence.** If the GPU sim becomes the simulator for the 12r arms (as in SuperMimic), then all arms train **and** are evaluated in it, and PyBullet is a reference only. Gate 3 is then what justifies comparing results across the two simulators, and the Part 1 results must say so.

- [ ] **Reference flights:** `fly_and_log(ppo_policy_fn("runs/phase12/train/psim-s0/ckpt-final"), range(*GATE_SPAN), ...)`, saved to `runs/phase12r/gate-ref/log.npz`, plus all the strata (≥ 500 per stratum; ≥ 10k near-surface; ≥ 100 collision steps).
- [ ] Confirm T8's "Frozen E3 thresholds" block is filled and committed. If it is empty, run the T8 pilot (span 700200–700299) now and commit the freeze **before** the next step.
- [ ] **Gate 2 bound (`# rev 3`, before Gate 2 runs):** run `scripts/p12r/t6_drift.py` on 20 states drawn (seed 0) from the reference log, h = 1..8; per channel and h, the bound = the max of this run and the T6 values. Write it into `THRESHOLDS["E5H"]` and `part1-results.md`, and commit before running `e5h`.
- [ ] **fp64 gate:** `gate.sh --dtype float64`. Gate 1 = E5 (plus E1–E4), Gate 2 = `e5h`, Gate 3 = `gate3` on `GATE3_SPAN` (`# rev 3`). Trajectory agreement beyond 8 steps is reported, never gated (closed-loop amplification). All of E1–E5 must pass. Otherwise apply convention fixes; a fix is a Claude edit with its own test. If anything still fails, the stop rule applies (spec §P1.3).
- [ ] **E6:** P-sim s0 final and `ckpt-n0200000` on C (1350000–1350049) in both simulators. If it fails, report to the user and let them decide.
- [ ] **fp32 tolerances:** measure fp32-replica vs fp64-replica on a **calibration set** (the first half of each E-sample set, split by a fixed seed); the fp32 tolerance = 10× that difference. Record it in `part1-results.md`. Then run `gate.sh --dtype float32` on the **disjoint second half** only, so the tolerances are not judged on the data that set them. The outcome metrics (E4, E6, the E5 flags) are unchanged. That decides whether Part 2 uses fp32 or fp64 (disclosed).
- [ ] **Recorded consequence (`# rev 3`):** `part1-results.md` states that if the GPU sim becomes the 12r arms' simulator, all arms train and are evaluated in it, PyBullet is a reference only, and Gate 3 (+ E6) is what justifies comparing results across the two simulators.
- [ ] **Mutation battery:** all per-task mutants re-run against the full suite. Each must turn ≥ 1 test red. Record them in `part1-results.md`.
- [ ] **Live smokes (spec §9 Part 1):**
  1. **Equivalence run:** `gate.sh` end to end, printing every metric beside its threshold.
  2. **Scale:** `throughput(4096, 1000)` on the 4090 in **fp32 and fp64**, with autoresets, no NaN, and the autoreset rows checked. Record transitions/s, peak memory and GPU-utilisation samples.
  3. **SB3 adapter:** PPO for 1M transitions on `GpuSimVecEnv(4096)` with finite losses. The saved policy flies one course in PyBullet through `ppo_policy_fn` with an online-VecNormalize save (the P-gpu path).
  4. **State round-trip:** T6's test, plus a 200-step replay on a gate-span course, and the known-bad case diverging.
  5. **Lidar pilot:** the T8 results, recorded.

  Commit each smoke fix immediately after applying it (CLAUDE.md).

### T16: Full gates, merge, handoff (Claude)

- [x] `P12R_PYTEST`: 0 failed; passed = 882 + the tests added from T7 on; GPU skips reported.
- [x] Ruff on the new files; touched files stay at or below their baselines.
- [x] The regression guard `test_env_golden_episode_is_byte_identical` passes.
- [x] `part1-results.md` is complete: E1–E6 tables, the E2 fit, the E3 pilot, δ, fp32 tolerances, throughput, the mutation battery and the smokes.
- [x] Merge `yikai-supermimic` Part 1 to local `main` (no push), update the handoff docs and the memory, and stop before the Part 2 plan.
