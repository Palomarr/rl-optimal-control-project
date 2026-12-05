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

## T11b A1 throughput pre-check (2026-12-05 UTC)

- **Decision run (spec A8): one Cloud Bursting A100** (NVIDIA A100-SXM4-40GB, driver 610.43.02, partition c12m85-a100-1, job 57613, commit 3ce0945, torch 2.15.0+cu132). Settings as registered in A1/A8: `GpuSim` fp32, n_envs 4096, layouts 600000–600255, autoreset, uniform actions seed 0; W1 bf16 autocast, no_grad, batch 4096, no compile; 20 warm-up + 3×200 timed, median repeat.
- **Result: W1 2048³ ratio = 1099 ≥ 10 → PASS. Continue to T12 with W1 = 2048³** (the A6 256³ fallback was not needed and was not run as a decision measurement).

| device | run | sim tps | model tps | ratio | sim repeats (s) | model repeats (s) |
|---|---|---|---|---|---|---|
| **A100 (decides)** | h2048, 4096 envs | 3597 | 3.95e6 | **1099** | 229.9 / 227.8 / 225.5 | 0.213 / 0.207 / 0.207 |
| A100 | self-check model h256 | — | 7.61e6 | — | — | 0.109 / 0.108 / 0.107 |
| A100 | self-check sim, 64 envs (h256) | 256 | 1.21e5 | 473 | 50.8 / 49.9 / 49.3 | 0.106 / 0.106 / 0.104 |
| 4090 (report-only) | h2048, 4096 envs | 4198 | 3.33e6 | 793 | 199.0 / 195.2 / 193.3 | 0.246 / 0.244 / 0.249 |
| 4090 (report-only) | h256, 4096 envs | 4295 | 1.66e7 | 3856 | 200.3 / 190.8 / 172.4 | 0.048 / 0.049 / 0.057 |
| 4090 (report-only) | h256, 64 envs | 362 | 2.55e5 | 704 | 37.9 / 35.3 / 33.3 | 0.052 / 0.046 / 0.050 |

- **Self-checks (A100) pass:** model h256 (7.61e6 tps) is faster than h2048 (3.95e6); sim at 64 envs (256 tps) is below 4096 envs (3597 tps). The 4090 shows the same orderings.
- **GPU sensitivity:** the conclusion holds on both devices by a wide margin (A100 1099, 4090 793; the threshold is 10). The sim is slower on the A100 than on the 4090 (3597 vs 4198 tps) while the model is faster, which points to a CPU/launch-bound sim step rather than a GPU-compute-bound one.
- **Profiling note (not a gate):** one `GpuSim` step at 4096 envs takes ~1.1 s on the A100 (~1.0 s on the 4090), and 64 envs take ~0.25 s on the A100 (~0.18 s on the 4090). Per-step cost barely grows with batch size, so it is dominated by fixed per-step overhead (kernel launches / host syncs). This matters for Part 2 wall-clock and is worth profiling before T15 timing claims; it does not affect A1.
- **Cluster environment (Part 2 reuses it):** image `/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif`; overlay from `/share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz` → `/scratch/$USER/p12r/overlay.ext3`, built by `scripts/p12r/hpc/setup_env.sbatch` (job 57612, n2c48m24): torch 2.15.0+cu132, CUDA 13.2, numpy 2.5.5, pybullet built from source.
- **Script fixes found on the way (all on `yikai-supermimic`):** 7e52066 `a1_a100.sbatch` passed the run tag through to `a1_precheck.py` argparse (would have yielded ratio = nan); 1bbc13f torch 2.15.0 comes from the cu132 index (the cu130 index stops at 2.14.1); 3ce0945 gym-pybullet-drones installed from the pinned commit tarball plus its pyproject deps under the `/ext3/pins.txt` constraints.
- GPU cost: setup job CPU-only; A1 job ~16 min on one A100 (≈0.27 A100-h of the 300).

## T12 reference logger and strata (2026-12-05)

- `dreamnav/gpusim/reference.py` (new) and `strata_states` in `strata.py` delegated (Qwen run 20261204T213531-edde); both byte-identical to the block code (`scripts/p12r/t12_block.md`). Tests and block written by a Claude subagent, which verified its own implementation green and the mutants red before removing it.
- `tests/test_gpusim_reference.py` 12 passed (with `test_gpusim_pid.py`: 18 passed, 12.7 s, WSL). Mutants a–m all red (`scripts/p12r/t12_mutants.sh`, run in WSL): plan mutants (a) no eps and (b) PID wrapper not restored, plus aviary wrapper not restored, force_quat logged as quat, arc missing, aviary_steps fixed at 6, no clip, no subgoal substitution, wrong next-state, corrupted PID inputs, near-surface filter removed, action rotated, collision-steps filter removed. ruff clean.
- **force_quat (owed from T11) is logged:** `getLinkState(drone, 4)[1]` before and after every step. A logged row plus one replica step matches PyBullet to pos 3e-11 / vel 5e-10 / ang_vel 8e-9; using `quat` as the force frame instead gives a pos error of 2e-4. One row builds a `GpuSim.set_state` from the log alone (plus `layout_index` and the sim's generator).
- **Judgement calls:** pre-step state under plain names, post-step under `next_*`, PID iterations under `ctrl_*` (6 slots, NaN-padded; also logs `integral_pos_e`, `target_vel`, `yaw_rate`, `rpm` for E1). Extra helpers `logged_step`, `env_snapshot`, `env_state_row`. Collision test also runs a 0.30 m start: at 0.05 m the crash lands in the first step, so there are no earlier steps to check. `near_surface` keeps a sample only if its measured clearance is within 0.2 mm of the target, so corners are under-represented (~11 % vs faces ~59 %) and sampling is slow (~25 s per 2000 on CPU).
- **Notes for T13:** `aviary_steps == 6` does not imply no collision (a crash can occur on the 6th control iteration): read the collision flag. The tracker's leg is never None after reset, so −1 appears only with `subgoal=False`. E5 should start both sides from `env_snapshot` after `set_sim_state`.
- **Owed next:** E3 lidar pilot + threshold freeze (now unblocked by `fly_and_log`), before T15.

## E3-pilot lidar pilot + threshold freeze (2026-12-05)

- **Input:** `scripts/p12r/lidar_pilot.py --fly`: P-sim s0 final (`runs/phase12/train/psim-s0/ckpt-final`) flown with `fly_and_log` on PILOT_SPAN 700200–700299 (100 episodes, 14,624 rows; `runs/phase12r/e3-pilot/log.npz`). Replica `lidar_ranges` (fp64) on each logged post-step pose vs the env's logged `next_obs[0:32]`.
- **500-state sample (seed 0, 16,000 rays):** |Δ| < 1e-4 m on 99.66 %, < 5 cm on 99.97 %, 5 gross (> 0.1 m) = 3.1e-4, p99 1.9e-7 m, p99.9 1.1e-3 m.
- **All rows (467,968 rays):** < 1e-4 m on 99.67 %, < 5 cm on 99.98 %, 106 gross = 2.3e-4, max 4.67 m.
- **Diagnosis (every gross miss):** replaying an episode with the logged actions reproduces the logged obs exactly (`lidar_replay.py`, diff 0), and Bullet's hits lie on real layout boxes at their AABB edges. Re-casting the same ray with a direction rounded differently flips hit/miss (`lidar_diag.py`), the signature of a tangent ray. `lidar_tangency.py`: in 90 rays Bullet hits a box that the exact ray misses by ≤ 0.70 mm (median 0.35); in 16 rays Bullet misses a box that the exact ray grazes by ≤ 0.14 mm. That matches Bullet's ~1 mm collision margin (T8: face offset −0.94 mm). The §P1.1 4.28 m hit/miss is the same effect. Benign; not a replica defect.
- **Frozen E3 thresholds (T8, under the user's 2026-12-04 authority for a diagnosed benign reason):** tier 1 < 1e-4 m on ≥ 99 %; tier 2 < 0.05 m on ≥ 99.9 %; gross (> 0.1 m) ≤ 5e-4 of rays, and every gross ray must pass the tangency check (miss ≤ 1.0 mm or graze ≤ 0.2 mm). **Changed from the spec:** tier 3 rate 1e-4 → 5e-4 plus the tangency check. To be disclosed with the Part 1 results. Recorded before any gate data; they never change after it.
- **For T13:** `gate.THRESHOLDS["E3"]` copies these values; `e3` needs the layout boxes to run the tangency check.

## T15 fp64 gate (in progress, 2026-12-04)
- `runs/phase12r/gate/float64.log`: E1 PASS (7.6e-11); E2 strict PASS; E3 PASS (tier1 .9968, tier2 .99977, gross 2.1e-4, nontangent 0); E4 PASS (agree .9936, n 10 000; 40 000 re-run below); E5H PASS (all h1-h8 under the restore-drift bound); GATE3 PASS (success/collision/timeout CIs contain 0); E6 **FAIL** under rev 5, **PASS** under A10 (below).
- First E5 run FAILED (reward residual 1.06e-3; 1 collision-group row = 2 flags + 1 collision_iter). Diagnosed (`scripts/p12r/diag/`): spec sign erratum in the residual, and one ceiling near-miss (stratum row 29, clearance 0.003967 vs δ 0.0039). Both handled by spec **A9** (user 2026-12-04, made after the result was seen): d084a7e, c8bdc1b, 912a465.
- E5 re-run with A9 (`float64-e5-amended.log`): **PASS**. Reward residual 2.37e-6; pos 1.5e-11; obs_state 1.2e-7; done 0; lidar tiers pass; coll unexcused 0, excused 1 (limit 5.09), excused band 6.7e-5 (limit 5e-4), n 509.
- E6 (same run; GpuSim stepping code unchanged since, the later sim.py diff only exposes contact clearance in info): final policy outcome agree 48/50 PASS (limit 48), **|Δ mean gp| 0.02136 FAIL (limit 0.02)**, frac10 1.0 PASS; Bullet 44 success / 3 collision / 3 timeout vs GpuSim 46 / 1 / 3. ckpt-n0200000: agree 50/50, Δgp 0.0031, frac10 1.0, all PASS. Per spec §P1.3 the E6 failure is reported to the user, who decides.
- E6 per-course re-fly (user 2026-12-04; `scripts/p12r/diag/e6_courses.py`, `runs/phase12r/gate/e6-final-courses.log`): reproduces 48/50, Δgp 0.021355. The 2 mismatches are Bullet collision / GpuSim success: course 1350019 (Bullet collision at step 67, gp .605 vs 1.0) and 1350033 (step 34, gp .343 vs 1.0). **Not contact-band near misses**: GpuSim's closest contact margin is 9.6 cm and 3.3 cm. The 48 agreeing courses contribute only -0.0003 to Δgp; the 2 mismatches carry the whole failure.
- E6 trace (`scripts/p12r/diag/e6_trace.py`, `runs/phase12r/gate/e6-trace.log`; 1-row GpuSim): the flights split over time. Position gap ~1e-13 m at step 1, ~3e-6 m at step 10 (the E6 frac10 check), >1 cm by step 18 (1350019) / 23 (1350033), 10-16 cm at Bullet's collision. Bullet hits layout obstacle boxes (bodies 12, 13), not walls, ceiling or bounds. Replica clearance at Bullet's own final pose: 1350019 +7.0e-5 m above δ (inside the 5e-4 E4 band), 1350033 -1.5e-3 m (the replica also sees contact there). Flown as a 1-row GpuSim, 1350033 ends in a collision at step 32; in the 50-row E6 batch it succeeded: GpuSim's outcome on this course changes with batch size alone. Reading: closed-loop chaos amplifying roundoff-level differences, not a geometry gap in the replica.
- E6 Bullet-vs-Bullet baseline (`scripts/p12r/diag/e6_baseline.py`, `runs/phase12r/gate/e6-baseline.log`): final policy on C, first action of each course nudged by one float32 ulp, vs the unperturbed Bullet run. Unnudged re-fly: 50/50, Δgp 0 (Bullet deterministic). Nudge on component 0 (+): no effect (50/50, 0). Other 5 nudges: agree 48, 44, 48, 47, 47; Δgp 0.02125, 0.01731, 0.00950, 0.00825, 0.00879. Bullet against itself fails E6's gp limit in 1 of 5 (0.02125) and the outcome limit in 1 of 5 (44 < 48). Nudge 1 flips exactly GpuSim's two courses (1350019, 1350033). Course 1350019 flips in all 5. GpuSim vs Bullet (48, 0.02136) lies at the top of this self-noise spread (max 0.02125).
- **Spec A10 (user 2026-12-04, after the E6 result; b22139b):** E6 gates on the 10-step position check only; outcome/gp reported as INFO beside the baseline. Under A10, **E6 PASS** (final frac10 1.0, n0200000 frac10 1.0). With A9 and A10, the fp64 gate E1-E6 passes.
- E4 re-run n 40 000 (`scripts/p12r/diag/e4_surface.py`, `float64-e4-40k.log`; script reproduces gate E4 at n 10 000 exactly): **PASS**, agree 0.99495, band 2.16e-4. Per nearest surface: wall 11/3375 (0.33 %), ceiling 5/658 (0.76 %, band 9.9e-5), obstacle 186/35967 (0.52 %, band 2.16e-4), none outside 5e-4; both directions present. **A9 C-trigger does not fire** (at n 10 000 the ceiling showed 2/155 = 1.29 %, small-sample). No ceiling recalibration, no further E5 re-run.
- Known weak spot: the ceiling contact cutoff (155 E4 samples). C-trigger in A9 applies to the E4 40k re-run.

## T15 fp32 tolerances (2026-12-05)
- Calibration (`scripts/p12r/fp32_cal.py`, `runs/phase12r/gate/fp32_cal.json/.log`): fp32 vs fp64 replica on the calib half (SPLIT seed 0) of every sample set. Max diffs: E1 rpm 0.0527; E2 pos 2.37e-7, vel 1.16e-7, ang_vel 1.13e-6, quat 2.26e-7; lidar E3 2.26e-5 / E5 2.67e-5 (q.99 6e-7); E5 pos 8.8e-7, obs_state 1.54e-4, reward residual 3.6e-6; E5H grows with h (pos h1 1.3e-6 .. h8 7.4e-3, vel h8 0.112, ang_vel h8 1.41), about Bullet's own restore drift (chaotic growth).
- E4: max clearance diff 3.76e-3 only on penetrated samples (fp64 −3.7 mm, fp32 ~0); 0 contact-flag flips; agree/band identical (`fp32-e4-diag.log`). Reported; E4 is an outcome metric and keeps its fp64 limits.
- **Spec A11 (user 2026-12-05, before any fp32-vs-Bullet number):** tol32 = tol64 + 10× calib diff, rounded up to 3 s.f. (first chosen as the max of the two, then replaced by the sum; the gate run started under the max rule was stopped and its log set aside unread) (`scripts/p12r/fp32_thresholds.py` → `runs/phase12r/gate/fp32_thresholds.json`; values listed in A11). Gate run on the **test half** only; Gate 3 and E6 course sets not split (outcome-only, disclosed). Post-hoc in the sense that the calibration diffs were seen first; disclosed with E3 tier 3, A9 and A10.
- **fp32 gate, first run** (`runs/phase12r/gate/float32.log`, test half, A11 thresholds): every check PASS except two. (1) E5 free.n 500 < 1000: the minimum sample counts were not scaled to the half judged (gate bug; fixed 8bcd83e, `gate._half_n`). (2) E5H pos h8 6.64 m: `gate.e5h` read the state after `GpuSim`'s autoreset, so a replica-only episode end compared a fresh spawn with Bullet's flying drone (gate bug). E6 (A10): pos10 frac .98 PASS; outcome agree 46/48 INFO(FAIL), gp .0063 INFO(PASS); ckpt-n0200000 50/50, gp .0062. Gate 3 PASS.
- E5H diag (`scripts/p12r/diag/e5h_done.py`, `runs/phase12r/gate/e5h-done-fp32.log`): of 12 772 test-half starts exactly one (row 14403, episode 102, layout 700102) ends in the replica only: a success at h8, goal distance 0.299969 m (3.1e-5 m inside the 0.3 m radius), pre-reset position error 1.33e-3 m. Pre-reset pos h8 max over all rows 0.0163 m.
- **Spec A12 (user 2026-12-05, after the fp32 E5H result was seen):** correction = pos from the pre-reset `info["position"]`, the ending row dropped from vel/ang_vel/rpy at that step and from all later horizons; rule = a replica-only end is excused only within E4's band (5e-4 m) of its boundary (goal radius for a success, δ for a collision; never a truncation), excused ≤ 1 % of starts, unexcused = 0 (same numbers as A9). Code + tests 037a4c6.
- **fp32 E5 + E5H re-run** (`runs/phase12r/gate/float32-e5-e5h-a12.log/.json`, test half): all PASS. E5 free.n 500 (≥ 500), coll.n 255 (≥ 50). E5H n 12 772; replica_done excused 1 (≤ 127), unexcused 0, band 3.1e-5 m; pos h8 0.0163 m (≤ 0.0886). *(Pre-mirror run, old `replica_done.*` names, regular sample set only: superseded by the A12-mirror E5H re-run below.)*
- T15 mutant battery (`scripts/p12r/t15_mutants.sh`, Claude only): first 12/12, now 19/19 (a-s, m-s are the A12-mirror mutants; see the pause section) mutants turn `tests/test_gpusim_gate.py` red: split halves (a same half, b overlap, c one permutation for all sets, d e1 unsplit), overrides (e unknown keys accepted), tap (f ignores switch), g counts not scaled to the half, A12 (h truncation excused, i ended row kept at later horizons, j band ignored, k 1 % limit ignored, l post-reset pos).

## T15 status at pause (2026-12-05 ~02:00, user paused)

- A12 mirror case committed d250eca: Bullet-only ends judged in a second sample set `e5h_end`; metrics renamed `replica_done.*` -> `ends.{replica_only,bullet_only,excused,unexcused,band}` plus `n_end`. The fp32 E5H line above (old names, regular set only) is **superseded and must be re-run** before the fp32 gate is claimed to pass.
- Post-hoc spec amendment (Mirror bullet): a Bullet collision row at h_b is not compared on any channel (no contact response, §P1.2; 3.76e-3 m pos gap on the fixture crash).
- T15 mutant battery now 19/19 (a-s) red, incl. A12-mirror mutants m-s.
- Live smoke `scale` (partial, killed during fp64 throughput; `runs/phase12r/smokes/scale-partial-killed.log`): fp32 throughput 4546 transitions/s, peak 0.18 GB (4090); fp32 checked 4096x1000 run PASS (33 306 done rows; 0 non-finite, 0 bad reset, 0 bad advance; first reset obs and policy obs equal to a fresh reset).
- Owed: E5H re-runs (fp32 test half, fp64), scale fp64, roundtrip, sb3 smokes; then T16.

## T15 resumed (2026-12-05)

- **E5H A12-mirror re-runs** (code d250eca; both sample sets, `ends.*` names):
  - fp32, test half, A11 thresholds (`runs/phase12r/gate/float32-e5h-a12sym.log/.json`): 36/36 PASS. n 12 772, n_end 800. ends: replica_only 1, bullet_only 0, excused 1 (<= 135), unexcused 0, band 3.1e-5 m (the known row 14403 success, 3.1e-5 m inside the goal radius). pos h8 0.0163 m (<= 0.0886), vel h8 0.104, ang_vel h8 1.44, rpy h8 0.124.
  - fp64, full set (`runs/phase12r/gate/float64-e5h-a12sym.log/.json`): 36/36 PASS. n 25 544, n_end 1 600. ends: 0 one-sided (replica_only 0, bullet_only 0). pos h8 1.70e-5 m (<= 0.0148), vel h8 5.1e-4, ang_vel h8 0.0278.
  - No one-sided collision end in either dtype, so the two open threads (leaving the room counted as collision but end judging reads box clearance only; replica-only collision freezing the replica while Bullet flies on) did not arise in these samples. Recorded as known limits, not fixed.
  - With E1-E4, Gate 3 and E6 from the first fp32 run and E5 from the A12 run, **the fp32 gate passes; Part 2 may train in fp32.** The fp64 gate E1-E6 passes (E5H re-confirmed under the mirror rule).
- **Live smoke roundtrip** (`runs/phase12r/smokes/roundtrip.log/.json`): PASS. Longest gate-span reference episode (ep 56, layout 700056, 599 steps): replay from reset pos error 0.0; restore at step 299, first 4 steps pos 6.3e-5 m / vel 8.7e-4 / ang_vel 0.078 (bounds 4.9e-3 / 0.074 / 1.9); later steps reported only (pos error reaches 0.058 m by step 599, chaotic growth); known-bad case (last_rpy dropped) max diff 1.14, diverges as expected.
- **Live smoke scale, fp64** (`scripts/p12r/smokes.py scale float64`, `runs/phase12r/smokes/scale-float64.log/.json`): PASS. throughput(4096, 1000) 4 399 transitions/s, peak 0.30 GB, GPU utilisation median 45 % (853 samples, 4-55 %; launch-bound, as at T11b). Checked 4096 x 1000 run: 33 282 done rows, 0 non-finite, 0 bad reset, 0 bad advance, first reset obs and policy obs equal to a fresh reset. fp32 (from the partial run before the pause, `scale-partial-killed.log`): 4 546/s, peak 0.18 GB, checked run PASS (no utilisation summary kept). fp32 is only 3 % faster than fp64 at this size.
- **Live smoke sb3** (`runs/phase12r/smokes/sb3.log/.json`): PASS. PPO 1 048 576 transitions on GpuSimVecEnv(4096, fp32) under online VecNormalize in 188 s; all logged losses finite (last: value 21.7, approx_kl 0.0083, explained_variance 0.39). The saved policy flew course 700000 in PyBullet through `reference.ppo_policy_fn` for 600 steps with finite actions (timeout: no success, no collision; it is a 1M-step policy, so only the path is judged).
- Smoke 1 (equivalence run) = the gate runs above (`gate.sh`, every metric printed beside its threshold); smoke 5 (lidar pilot) = the E3-pilot and T8 sections. **All Part 1 live smokes are done.**

## T16 close-out (2026-12-05)

- Full suite (`scripts/p12r/pytest.sh`, `runs/phase12r/t16/pytest.log`): 990 passed (882 at the T7 base + 108 added from T7 on), 0 failed, 0 skipped (RTX 4090 present), wall time ~4.5 min. Regression guard `test_env_golden_episode_is_byte_identical` PASS.
- Ruff 0.17.2: repo 314 = main baseline; the Part 1 new files are clean (f7db917).
- **Part 1 complete: the fp64 and fp32 gates pass and all five live smokes pass. Part 2 (training) needs its own plan and approval; no OOD jobs run yet.**

## A13/A14 clearance speed-up (2026-12-05)

- Spec A13 (option A dropped) and A14 (option B adopted, A8 made symmetric, fp32 penetration bug fixed); full record in spec A14.
- `geometry.clearance`: A13 culling + per-pair stop over CLEARANCE_CHECK windows, each 32-iteration window one `torch.compile(dynamic=True)` call on CUDA. Penetration rule: −depth when `dist <= 1e-9` **or** a cylinder sample lies strictly inside the box. Regression test `tests/test_gpusim_clearance_cull.py` (PENETRATING golden poses, fails on the old rule).
- Golden equivalence (`scripts/p12r/diag/clearance_golden.py`): fp64 within 1e-9 except the fix signature (8 / 14 / 14 entries); fp32 within 2e-6 at or above δ, within CROSS_TOL 1e-5 of fp64 below δ (max 2.2e-6). Rollout flags, obs, reward and state bit-identical to the golden in both dtypes.
- Step time (4090, 4096 envs, `step_profile.py`): **fp32 149.5 ms (27 396 transitions/s), fp64 162.2 ms (25 256/s)**, vs 739 ms fp32 at A13's baseline and 4 546/s at the T15 scale smoke (6.0x); one-off compile 3.8 s.
- Gates re-run (`runs/phase12r/gate/{float64,float32}.{json,log}`; T15 copies in `gate/pre-a14/`): **both pass**; 98/100 metrics bit-identical to T15 per dtype, only E4 moved (fp64 agree 0.9942, fp32 0.9950; both up). Suite 998 passed; ruff 319 = HEAD.
- Execution: Claude, not Qwen (takeovers.md).
- **A1 re-measure, 4090 (report-only, A8/A14; `a1_precheck.py --hidden 2048 --compile`, `runs/phase12r/a1/a14-4090-h2048-compile.json`, commit c097dd3):** sim 29 060 transitions/s (repeats 29.1 / 27.6 / 28.2 s; T11b 4 198/s, 6.9x), model 7.46e6/s (0.108 / 0.110 / 0.110 s), **ratio 257 >= 10**. First call (compile, not in the rate): sim 2.6 s, model 1.6 s.

- **A1 decision re-measure, A100 (A8/A14; `hpc/a1_a100.sbatch`, default `A1_FLAGS=--compile`; Cloud Bursting job 58948, partition c12m85-a100-1, NVIDIA A100-SXM4-40GB, driver 610.43.02, torch 2.15.0+cu132, commit e5210da; raw lines copied to `runs/phase12r/a1/a14-a100-58948.out`):** **W1 2048³ ratio = 379 ≥ 10 → PASS, continue with W1 = 2048³** (decision unchanged from T11b; the 256³ fallback was not run).

| device | run | sim tps | model tps | ratio | sim repeats (s) | model repeats (s) | first call sim / model (s) |
|---|---|---|---|---|---|---|---|
| **A100 (decides)** | h2048, 4096 envs, compiled | 15 153 | 5.74e6 | **379** | 54.4 / 54.1 / 53.8 | 0.158 / 0.143 / 0.125 | 56.0 / 3.2 |
| A100 | self-check model h256 | — | 9.64e6 | — | — | 0.085 / 0.086 / 0.083 | — / 8.1 |
| A100 | self-check sim, 64 envs (h256) | 385 | 1.59e5 | 414 | 33.3 / 33.6 / 33.1 | 0.083 / 0.080 / 0.080 | 13.5 / 1.3 |

- Self-checks pass: model h256 (9.64e6) faster than h2048 (5.74e6); sim at 64 envs (385 tps) below 4096 envs (15 153 tps).
- Versus T11b on the same A100 type (uncompiled, old clearance): sim 3 597 → 15 153 tps (4.2x), model 3.95e6 → 5.74e6 (compiled), ratio 1099 → 379. The ratio fell because the sim got faster; it stays far above 10. The A100 sim is about half the 4090's (15 153 vs 29 060 tps), the same direction as T11b.
- Run notes: the job was requeued twice before it ran (`Restarts=2`; 18 nodes of the partition were down at the time), then completed in 7 min 14 s (≈0.12 A100-h of the 300). Submitted from an OOD Jupyter terminal because the OOD shell disconnects.
