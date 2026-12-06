# Phase 12r Part 2 — results

## T3: `c` check, yaw-target closed form, `force_quat` restore error

Run 2026-12-05 with `scripts/p12r/c_check.py` (local 4090, fp32). Pool = `build_pool(range(600000, 600064))`,
4096 envs × 200 steps = 819,200 transitions per policy. Raw numbers: `runs/phase12r/t3/c_check.json`.
The P-sim transitions are saved for T6 probe C in `runs/phase12r/t3/transitions-psim.pt`.

For each transition the oracle prediction (the true `dv_b`, `dw_b`, `d_int_yaw`, `d_drpy` read from the stored
next state) is integrated by `rep.apply_prediction` with each `c`. The next state of a finished row is read
just before the simulator resets it. "No collision" leaves out the steps that ended in a collision, where the
simulator stops the drone part-way through the step.

| Policy | Collisions / successes | `c` | Position RMS (m), all | Position RMS (m), no collision | Orientation RMS (rad), all | Orientation RMS (rad), no collision |
|---|---|---|---|---|---|---|
| uniform random | 5,369 / 0 | 25/48 | 0.00576 | 0.00436 | 0.0693 | 0.0684 |
| | | 1/2 | 0.00616 | 0.00488 | 0.0708 | 0.0699 |
| | | 1 | 0.02016 | 0.01984 | 0.1578 | 0.1576 |
| psim-s0 final | 565 / 3,697 | 25/48 | 0.00299 | 0.00270 | 0.0526 | 0.0525 |
| | | 1/2 | 0.00329 | 0.00302 | 0.0538 | 0.0537 |
| | | 1 | 0.01070 | 0.01063 | 0.0936 | 0.0936 |

- **Criterion (position): met.** `c = 25/48` has the lowest position RMS of the three for both policies, and it
  is below the 0.01 m nominal (0.0058 m at worst).
- **Orientation (report-only): above the nominal.** Even with the true deltas, the one-step orientation error is
  0.053 rad (P-sim) and 0.068 rad (random), against the 0.02 nominal. `c = 25/48` is still the best of the three.
  A single `c` on the body rate does not reproduce the attitude change over six control steps, so the
  world-model orientation loss has a floor that a perfect delta predictor cannot remove.
- **Yaw-target closed form: fails the 1e-6 bound as written, passes 5e-6.** Max abs error on non-colliding steps
  is 2.86e-6 (random) and 1.43e-6 (P-sim). These are 12 and 6 fp32 rounding units at |yaw| near π
  (one unit = 2.4e-7), from six fp32 additions; a wrong step count would give an error near 1e-2. This is the
  same fp32 erratum as the T2 unit test (tolerance 5e-6 there).
- **Restore error (report-only): negligible.** Stepping once from the true state with `force_quat := quat`
  differs from the true step by 5.6e-5 m / 3.0e-4 rad RMS (random) and 2.7e-5 m / 1.7e-4 rad RMS (P-sim),
  against the 0.01 m / 0.02 rad nominals. `force_quat` differed from `quat` on 99% of the pre-step states, so
  the comparison did exercise the substitution. Rows that collided in either step are left out
  (813,831 and 818,635 rows compared).
