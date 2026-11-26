# Phase 02 — World-model training (results)

Fifteen world models (five data configurations × seeds 0–2, 60 epochs, default hyperparameters) and
the shipped `runs/world/world.pt` were scored once on both test sets (2026-11-26). Every number below
is from `matrix.json` in this directory, written by `scripts/world_matrix.py` from the
`training.json` and `forecast.json` files under `runs/world-matrix/`.

**Summary.** Five of the six pre-registered predictions held; Q5 (one-step collision) was falsified.

- A model trained on one course type has almost no LiDAR skill on the other: 10-step skill is 0.03
  for base-trained models on challenge courses and 0.01 for challenge-trained models on base courses,
  against 0.20 and 0.25 in-domain.
- The mixed model is useful on both test sets (0.15 and 0.23) but pays for it on base courses, where
  it sits 0.047 below the full base specialist. Q4a and Q4b pass there by 0.005 and 0.003.
- The collision head is less reliable on base courses than predicted: 8 of the 18 in-domain rows have
  a Brier score no better than always predicting the base rate, and one misses the 0.70 recall floor.

## Extension decision (spec §5)

Decided from validation losses only, before any `eval-world` on a new checkpoint.

Best validation epoch of the five seed-0 runs:

| config | 30-epoch runs: best epoch (val loss) | 60-epoch runs: best epoch (val loss) |
|---|---|---|
| base | 29 (0.2123) | 58 (0.2027) |
| challenge | 28 (0.2996) | 31 (0.2987) |
| base-half | 30 (0.2352) | 53 (0.2324) |
| challenge-half | 28 (0.3239) | 51 (0.3152) |
| mixed | 26 (0.2579) | 59 (0.2515) |

`base-half/seed0` had its best epoch at 30, so the rule fired: all fifteen runs were repeated at 60
epochs. The 30-epoch `training.json` and `loss.png` files are kept under
`runs/world-matrix/_epochs30/`; their checkpoints were deleted, so nothing there can be evaluated.
Every evaluation in this document uses the 60-epoch checkpoints in `runs/world-matrix/<config>/seed<k>/`.

No seed-0 run has its best epoch at 60. Among the other seeds, `mixed/seed2` does (val loss 0.2564);
the rule allows one extension only, so this is recorded and not extended further. The base, base-half
and mixed runs were still improving late in training (best epochs 48–60); the challenge runs
plateaued early (best epochs 31–40).

Determinism: `base/seed0` rerun alone to `/tmp/p02/base-seed0` is identical to the matrix run
(`scripts/compare_training.py` exit 0) at both 30 and 60 epochs, so running five trainings in parallel
did not change the result.

## Training

Data used per directory (identical across seeds; validation is never capped):

| config | directory | cap | train episodes = layouts | train transitions | val episodes | val transitions |
|---|---|---|---|---|---|---|
| base | `data/flights-local` | none | 1,529 | 200,068 | 156 | 20,007 |
| challenge | `data/flights-challenge` | none | 1,326 | 200,196 | 133 | 20,128 |
| base-half | `data/flights-local` | 100,000 | 740 | 100,074 | 156 | 20,007 |
| challenge-half | `data/flights-challenge` | 100,000 | 670 | 100,088 | 133 | 20,128 |
| mixed | `data/flights-local` | 100,000 | 740 | 100,074 | 156 | 20,007 |
| mixed | `data/flights-challenge` | 100,000 | 670 | 100,088 | 133 | 20,128 |

Best epoch (validation loss) per run. Validation losses are not comparable between configs: each
config has its own normalisation statistics and validation set.

| config | seed 0 | seed 1 | seed 2 | time per run |
|---|---|---|---|---|
| base | 58 (0.2027) | 49 (0.2053) | 57 (0.1988) | about 380 s |
| challenge | 31 (0.2987) | 36 (0.2950) | 40 (0.2927) | about 375 s |
| base-half | 53 (0.2324) | 57 (0.2313) | 48 (0.2302) | about 200 s |
| challenge-half | 51 (0.3152) | 52 (0.3143) | 53 (0.3121) | about 200 s |
| mixed | 59 (0.2515) | 55 (0.2528) | 60 (0.2564) | about 410 s |

Mixed runs, validation loss per directory at the best epoch:

| seed | best epoch | `data/flights-local` | `data/flights-challenge` |
|---|---|---|---|
| 0 | 59 | 0.2018 | 0.2967 |
| 1 | 55 | 0.2055 | 0.2955 |
| 2 | 60 | 0.2103 | 0.2982 |

![validation loss](val_loss.png)

## LiDAR skill

`S_h = 1 − RMSE_model / RMSE_persistence` at horizon `h`, seed mean with the seed range in brackets.
0 is persistence. Compare within a test set only (spec §5). The shipped model is a single checkpoint.

D-base test (871 windows):

| config | 1 step | 5 steps | 10 steps | 20 steps |
|---|---|---|---|---|
| base | 0.168 [0.165, 0.170] | 0.146 [0.144, 0.148] | 0.197 [0.188, 0.203] | 0.229 [0.168, 0.262] |
| base-half | 0.150 [0.145, 0.155] | 0.129 [0.126, 0.132] | 0.175 [0.170, 0.183] | 0.207 [0.195, 0.222] |
| mixed | 0.123 [0.123, 0.123] | 0.105 [0.105, 0.105] | 0.150 [0.145, 0.155] | 0.170 [0.148, 0.191] |
| challenge | 0.062 [0.059, 0.065] | 0.002 [−0.007, 0.011] | 0.006 [−0.011, 0.021] | −0.048 [−0.081, 0.007] |
| challenge-half | 0.055 [0.054, 0.057] | −0.004 [−0.013, 0.003] | −0.007 [−0.022, 0.009] | −0.064 [−0.083, −0.040] |
| shipped | 0.148 | 0.132 | 0.185 | 0.225 |

D-challenge test (860 windows):

| config | 1 step | 5 steps | 10 steps | 20 steps |
|---|---|---|---|---|
| challenge | 0.054 [0.054, 0.054] | 0.180 [0.177, 0.181] | 0.253 [0.252, 0.255] | 0.261 [0.255, 0.268] |
| challenge-half | 0.048 [0.047, 0.049] | 0.165 [0.161, 0.169] | 0.237 [0.232, 0.244] | 0.245 [0.241, 0.251] |
| mixed | 0.050 [0.049, 0.050] | 0.158 [0.155, 0.160] | 0.232 [0.226, 0.239] | 0.252 [0.246, 0.261] |
| base | 0.011 [0.010, 0.011] | 0.001 [−0.011, 0.009] | 0.031 [0.013, 0.040] | 0.032 [−0.009, 0.056] |
| base-half | 0.008 [0.007, 0.008] | −0.004 [−0.009, 0.003] | 0.022 [0.010, 0.034] | 0.031 [0.014, 0.044] |
| shipped | 0.010 | −0.003 | 0.026 | 0.039 |

![skill on D-base test](skill_base.png)

![skill on D-challenge test](skill_challenge.png)

### Half-data decomposition (10-step skill)

| test set | full specialist | half specialist | mixed | halving in-domain data | adding other-domain data | total |
|---|---|---|---|---|---|---|
| D-base | 0.197 | 0.175 | 0.150 | −0.022 | −0.025 | −0.047 |
| D-challenge | 0.253 | 0.237 | 0.232 | −0.016 | −0.005 | −0.021 |

On base courses the mixed model loses about as much from the challenge data it shares capacity with
as from having half the base data. On challenge courses nearly all of the loss is the halved data.

### Other state errors, 10-step horizon, in-domain (seed mean)

| config / test | goal offset (m) | velocity (m/s) | attitude (rad) |
|---|---|---|---|
| base / D-base | 0.055 | 0.061 | 0.036 |
| base-half / D-base | 0.062 | 0.081 | 0.040 |
| mixed / D-base | 0.054 | 0.068 | 0.038 |
| shipped / D-base | 0.068 | 0.087 | 0.039 |
| challenge / D-challenge | 0.048 | 0.050 | 0.027 |
| challenge-half / D-challenge | 0.045 | 0.059 | 0.029 |
| mixed / D-challenge | 0.038 | 0.041 | 0.026 |
| shipped / D-challenge | 0.054 | 0.071 | 0.037 |

Unlike LiDAR, the non-LiDAR state does not suffer in the mixed model: its goal-offset and velocity
errors on challenge courses are the lowest of any config. All horizons and the persistence baselines
are in the `forecast.json` files.

### `state_normalized_rmse` (within a config only, spec §3.3)

Seed mean at 1 / 5 / 10 / 20 steps. Each config normalises with its own statistics, so read along a
row and never between rows.

| config | D-base test | D-challenge test |
|---|---|---|
| base | 0.324 / 0.423 / 0.405 / 0.472 | 0.363 / 0.425 / 0.396 / 0.539 |
| base-half | 0.374 / 0.461 / 0.430 / 0.471 | 0.390 / 0.453 / 0.421 / 0.547 |
| challenge | 0.443 / 0.571 / 0.500 / 0.670 | 0.345 / 0.415 / 0.384 / 0.562 |
| challenge-half | 0.463 / 0.605 / 0.525 / 0.599 | 0.362 / 0.424 / 0.391 / 0.532 |
| mixed | 0.346 / 0.447 / 0.417 / 0.513 | 0.323 / 0.382 / 0.367 / 0.511 |
| shipped | 0.392 / 0.487 / 0.440 / 0.477 | 0.370 / 0.438 / 0.419 / 0.545 |

## One-step collision, all transitions

Threshold 0.5. D-base test has 45 positives in 20,128 transitions (base-rate Brier 0.0022);
D-challenge test has 39 in 20,013 (base-rate Brier 0.0019). One event moves recall by about 2.5 points.
Cells are recall / precision / Brier; **bold** marks an in-domain row that fails Q5.

| config | seed | D-base test | D-challenge test |
|---|---|---|---|
| base | 0 | **0.778 / 0.357 / 0.0029** | 0.846 / 0.355 / 0.0027 |
| base | 1 | **0.822 / 0.298 / 0.0036** | 0.923 / 0.257 / 0.0046 |
| base | 2 | 0.778 / 0.455 / 0.0021 | 0.821 / 0.364 / 0.0027 |
| base-half | 0 | **0.667 / 0.300 / 0.0033** | 0.744 / 0.403 / 0.0021 |
| base-half | 1 | **0.756 / 0.340 / 0.0031** | 0.821 / 0.230 / 0.0046 |
| base-half | 2 | **0.756 / 0.354 / 0.0028** | 0.872 / 0.306 / 0.0033 |
| challenge | 0 | 0.733 / 0.203 / 0.0055 | 0.897 / 0.493 / 0.0015 |
| challenge | 1 | 0.756 / 0.291 / 0.0039 | 0.872 / 0.415 / 0.0018 |
| challenge | 2 | 0.778 / 0.269 / 0.0040 | 0.923 / 0.507 / 0.0015 |
| challenge-half | 0 | 0.711 / 0.262 / 0.0044 | 0.821 / 0.457 / 0.0016 |
| challenge-half | 1 | 0.756 / 0.291 / 0.0036 | 0.897 / 0.486 / 0.0016 |
| challenge-half | 2 | 0.667 / 0.244 / 0.0042 | 0.821 / 0.478 / 0.0016 |
| mixed | 0 | **0.800 / 0.295 / 0.0038** | 0.872 / 0.548 / 0.0012 |
| mixed | 1 | **0.733 / 0.292 / 0.0037** | 0.897 / 0.530 / 0.0013 |
| mixed | 2 | **0.756 / 0.304 / 0.0034** | 0.769 / 0.577 / 0.0012 |
| shipped | – | 0.889 / 0.294 / 0.0039 | 0.872 / 0.281 / 0.0037 |

## Pre-registered predictions (spec §6)

Pass/fail exactly as `matrix.json` reports it.

| ID | Result | Measured |
|---|---|---|
| Q1 | pass | All 24 in-domain seed-mean skills are positive; the smallest is 0.048 (challenge-half, 1 step). |
| Q2 | pass | Base seed 0 S₁₀ on D-base test 0.203, shipped 0.185, difference 0.018 (band ±0.05). |
| Q3 | pass | On D-challenge test S₁₀(challenge) 0.253 − S₁₀(base) 0.031 = 0.222 (needed ≥ 0.05). |
| Q4a | pass | D-base: mixed 0.150 against base-half 0.175 − 0.03 = 0.145. D-challenge: 0.232 against 0.237 − 0.03 = 0.207. |
| Q4b | pass | D-base: mixed 0.150 against base 0.197 − 0.05 = 0.147. D-challenge: 0.232 against 0.253 − 0.05 = 0.203. |
| Q5 | **fail** | 8 of 18 in-domain rows fail. All 8 are on D-base test and have a Brier score at or above the base-rate 0.0022 (base seeds 0 and 1, all base-half, all mixed); base-half seed 0 also has recall 0.667 < 0.70. Precision is at least 0.292 everywhere in-domain, and all 9 rows on D-challenge test pass. |
| Q6 | pass | Largest seed range of S₁₀ is 0.033 (challenge on D-base test); limit 0.04. |

Hand checks against the raw `forecast.json` files:

- Q2: `base/seed0/forecast-base` gives 1 − 0.5473 / 0.6866 = 0.203 and `shipped/forecast-base` gives
  1 − 0.5599 / 0.6866 = 0.185.
- Q5: the `one_step_collision_all_transitions` blocks of `base-half/seed0`, `base/seed1`,
  `base/seed2` and `mixed/seed0` on D-base and `challenge/seed1` on D-challenge match the table
  (for example base-half seed 0: recall 0.66667, precision 0.3, Brier 0.00327 against 0.00223).

Acceptance checks: 32 `forecast.json` (16 with 871 windows, 16 with 860); the two shipped files are
identical to the T0 goldens (`scripts/compare_forecast.py` exit 0 for both); `matrix.json` has 128
cells and 32 collision rows.

## Final gates and consumption smokes (spec §7, §8)

Run on 2026-11-26 at `baa1d8a`, after the last code change, all outputs under `/tmp/p02/final`.

| Check | Result |
|---|---|
| `pytest -q` | 104 passed |
| `dreamnav smoke` | exit 0 |
| G1 (2-epoch D-base training against the `7a0a373` golden) | identical, exit 0 |
| G2 (shipped model on both test sets against the goldens) | identical, exit 0 for both |
| G4 (`git status --porcelain -- runs data`) | empty. Known-bad: in a scratch clone, `demo` without `--output` modifies three files under `runs/demo` |
| §8.5 `demo --controller mpc --world runs/world-matrix/mixed/seed0/world.pt --scenario challenge` | exit 0, video decodes (19 frames). The single episode collided after 1.8 s with no waypoint reached |
| §8.6 `evaluate --controllers mpc --world runs/world-matrix/base/seed0/world.pt --episodes 5 --split val` | exit 0. 5 of 5 sparse courses completed, no collisions, mean latency 17 ms |

The last two rows show that the planner loads and runs the new checkpoints. They are not navigation
results: one challenge episode and five checkpoint-selection layouts say nothing about success rates.
The crash in the single challenge episode is a reason to run the navigation evaluation, not a finding.

## What the numbers do not show

- **Nothing about flying.** These are open-loop forecast errors. Whether a planner using the mixed or
  challenge model navigates challenge courses better is the next phase's question.
- **The Q4 passes on D-base are thin.** The margins (0.005 and 0.003) are smaller than the mixed
  model's own seed range there (0.1446–0.1550), and its lowest seed is below both thresholds (0.1452
  and 0.1469). Read it as "the mixed
  model costs about 0.05 of 10-step skill on base courses", not as "no cost".
- **Q5's Brier failure is about calibration, not detection.** Recall and precision are measured at a
  0.5 threshold that was not tuned, and with about 0.2% positives a few confident false alarms are
  enough to lose to the base rate. The shipped model fails the same test on both sets (0.0039 and 0.0037).
- **Collision counts are small.** 39–45 positives per test set, so a recall difference of 0.05
  between two rows is two events.
- **Seeds vary initialisation and batch order only.** The data are fixed, so the ranges understate
  the spread a new dataset would give. At 20 steps the base model's seed range on D-base is already
  wide (0.168–0.262); Q6 only tested 10 steps.
- **Short crashes are under-represented in horizon metrics**, which use segments of at least 20 steps.
- **LiDAR RMSE includes saturated rays and edge jumps**, in different proportions on the two test
  sets, so skill values are not comparable between the two tables.
- **Training was not run to convergence for every config.** Base, base-half and mixed were still
  improving near epoch 60 (`mixed/seed2` had its best epoch at 60), so their skills may be slightly
  understated relative to the challenge configs, which plateaued by epoch 40.
- **The shipped model's row is a reference, not a like-for-like baseline**: it cannot be
  re-scored on its original test set (spec §5).
