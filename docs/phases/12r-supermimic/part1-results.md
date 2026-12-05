# Phase 12r Part 1 results

## E2-fit

2026-12-04, `scripts/p12r/e2_fit.py --n 2000 --seed 0` (WSL, float64, PyBullet via `BulletOracle`). 2,000 states: pos in a 1 m cube at z = 1.5 m, tilt <= 60 deg, |v| <= 2 m/s, |w| <= 10 rad/s; RPM 90 % from [9440, 21666], 10 % from the rest of [0, MAX_RPM]. 24 distinct `Conventions` (vector/world dropped: same as vector/body). Strict E2 bound: 1e-9 m, 1e-8 m/s, 1e-7 rad/s, 1e-8 rad. Fallback: 1e-7 m, 1e-6 m/s, 1e-5 rad/s, 1e-7 rad.

| norm | frame | gyro | quat_update | position_uses | max dpos m | max dv m/s | max dw rad/s | max dq rad | bound |
|---|---|---|---|---|---|---|---|---|---|
| vector | body | True | bullet_expmap | new_vel | 9.13e-14 | 2.19e-11 | 4.06e-10 | 1.71e-12 | strict |
| vector | body | True | bullet_expmap | old_vel | 2.62e-04 | 2.19e-11 | 4.06e-10 | 1.71e-12 | - |
| vector | body | True | first_order | new_vel | 9.13e-14 | 2.19e-11 | 4.06e-10 | 8.53e-06 | - |
| vector | body | True | first_order | old_vel | 2.62e-04 | 2.19e-11 | 4.06e-10 | 8.53e-06 | - |
| component | world | True | first_order | new_vel | 6.91e-07 | 1.66e-04 | 4.16e-03 | 2.34e-05 | - |
| component | world | True | first_order | old_vel | 2.62e-04 | 1.66e-04 | 4.16e-03 | 2.34e-05 | - |
| component | body | True | first_order | new_vel | 1.13e-06 | 2.71e-04 | 6.47e-03 | 2.40e-05 | - |
| component | body | True | first_order | old_vel | 2.62e-04 | 2.71e-04 | 6.47e-03 | 2.40e-05 | - |
| component | world | True | bullet_expmap | new_vel | 6.91e-07 | 1.66e-04 | 4.16e-03 | 2.90e-05 | - |
| component | world | True | bullet_expmap | old_vel | 2.62e-04 | 1.66e-04 | 4.16e-03 | 2.90e-05 | - |
| component | body | True | bullet_expmap | new_vel | 1.13e-06 | 2.71e-04 | 6.47e-03 | 2.92e-05 | - |
| component | body | True | bullet_expmap | old_vel | 2.62e-04 | 2.71e-04 | 6.47e-03 | 2.92e-05 | - |
| vector | body | False | bullet_expmap | new_vel | 9.13e-14 | 2.19e-11 | 1.12e-01 | 4.75e-04 | - |
| vector | body | False | bullet_expmap | old_vel | 2.62e-04 | 2.19e-11 | 1.12e-01 | 4.75e-04 | - |
| vector | body | False | first_order | new_vel | 9.13e-14 | 2.19e-11 | 1.12e-01 | 4.75e-04 | - |
| vector | body | False | first_order | old_vel | 2.62e-04 | 2.19e-11 | 1.12e-01 | 4.75e-04 | - |
| component | body | False | first_order | new_vel | 1.13e-06 | 2.71e-04 | 1.14e-01 | 4.77e-04 | - |
| component | body | False | first_order | old_vel | 2.62e-04 | 2.71e-04 | 1.14e-01 | 4.77e-04 | - |
| component | body | False | bullet_expmap | new_vel | 1.13e-06 | 2.71e-04 | 1.14e-01 | 4.77e-04 | - |
| component | body | False | bullet_expmap | old_vel | 2.62e-04 | 2.71e-04 | 1.14e-01 | 4.77e-04 | - |
| component | world | False | first_order | new_vel | 6.91e-07 | 1.66e-04 | 1.13e-01 | 4.81e-04 | - |
| component | world | False | first_order | old_vel | 2.62e-04 | 1.66e-04 | 1.13e-01 | 4.81e-04 | - |
| component | world | False | bullet_expmap | new_vel | 6.91e-07 | 1.66e-04 | 1.13e-01 | 4.81e-04 | - |
| component | world | False | bullet_expmap | old_vel | 2.62e-04 | 1.66e-04 | 1.13e-01 | 4.81e-04 | - |

**Frozen (T4):** `Conventions()` = vector-norm damping, body frame, gyro on, Bullet exp-map quaternion update, position from the new velocity. It is the only variant inside the strict bound (worst |dv| 2.2e-11 m/s, |dw| 4.1e-10 rad/s: 450x and 250x under). The T3 defaults were already this variant, so only the comment changed. No missing convention; the Bullet source read and the stop rule were not needed.

## T8 lidar convention + contact δ (2026-12-04)

- **Inside-origin:** `ignore` confirmed. Rays cast from inside a box (5 depths × 6 directions) report no hit on that box; with box B behind box A along the ray, Bullet hits B at exactly B's face (`scripts/p12r/t8_probes.py`).
- **Contact timing (C1):** confirmed, G5 unchanged. Contact is reported after substep k iff the gap before k is < ~2.6 mm (level 0.5 and 1.5 m/s, 45° tilt). Bullet's contact response stops the drone ~1 mm off the wall; not modelled (only the collided step's terminal pose differs; E5 compares flags).
- **Per-feature δ:** differ by 0.8 mm (face 2.7, edge 2.2, corner 1.9 mm), exceeding the 0.2 mm single-δ rule. Cause: Bullet rounds box edges/corners by its collision margin (replica-vs-Bullet closest-distance offset: face −0.94, edge −0.44, corner ~−0.1 mm); no rounding on the cylinder (offset independent of rim angle).
- **Model adopted:** shrink each box by `CONTACT_SHRINK` = 1.2 mm (plane raised by the same) and use one `DELTA` = 3.9 mm (`scripts/p12r/delta_cal.py`). Agreement 99.50–99.58 % on 23k poses; every disagreement lies within 0.15–0.35 mm of δ.
- **Noise floor:** Bullet's own closest distance predicts its own contact flag on only 99.8–99.9 % of poses (fuzzy threshold; disagreements at closest distance 1.66–1.77 mm).
- **USER DECISION (2026-12-04, before any gate data):** E4 agreement threshold 99.5 % → 99.0 %, ±0.5 mm band rule kept (spec E4 bullet amended).
- Tests: `tests/test_gpusim_contact.py` (calibration ≥ 99.0 % + band, known-bad δ+2 mm; shrink moves the face gap by exactly the shrink). Mutant `CONTACT_SHRINK=0` goes red.
- **Owed:** lidar pilot + E3 threshold freeze (needs T12 `fly_and_log`; run after T12, before T15).

## T11 GpuSim batched env step (2026-12-04)

- `dreamnav/gpusim/sim.py` delegated (Qwen run 3, 20261204T193739-5cf2); byte-identical to the block code. `tests/test_gpusim_sim.py` 14 passed on the 4090 (incl. CUDA test). Mutants a, a2, a3, b–h all red (`scripts/p12r/t11_mutants.sh`); ruff clean on new files.
- **Finding (1e732fd, Claude edit to `dynamics.py`):** PyBullet applies the propeller forces with the PREVIOUS physics substep's orientation (`getLinkState(drone, 4)[1]`). Modelled as `force_quat`; replica now agrees to 1e-10 over 40 substeps. The T6 restore drift was this effect.
- **Judgement calls in the red tests:** the one-episode equivalence test re-syncs from PyBullet every step (free-running 1e-6 is impossible: trajectories diverge 5–8×/step, chaos); wall-entry params (0.5 m/s, 0.15 m) and (1.5 m/s, 0.16 m); reward rule compares |(r+0.1c)_env − (r+0.1c)_sim| (sign fixed); extra tests `collision_blocks_reached`, `action_cast_and_clip`, `force_frame`.
- **Owed:** T12 reference logger must log `force_quat`; the Gate-2 bound taken from the T6 drift is re-measured in T15.
