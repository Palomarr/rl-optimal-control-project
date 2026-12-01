# Phase 06 — transformer world model: results

Run 2026-11-30 to 2026-12-01 on branch `yikai-transformer-world-model`. All trainings, the latency gate
and all flights used the code of `dc16b24` (later commits change documents only). Spec: `spec.md` rev 2
with amendments A1–A6; predictions: `predictions.md` part 15, committed (`1db869e`) before any training.

## 1. Short answer

Swapping the GRU world model for a transformer of this design, trained with the GRU's data and recipe
and no tuning, did **not** improve closed-loop flight, and the small transformer flew clearly worse
with the route subgoal (arm B).

| Model | Arm A successes of 75 (seeds 0, 1, 2) | mean | Arm B successes of 75 (seeds 0, 1, 2) | mean |
|---|---|---|---|---|
| GRU (`mixed+mpc-lead5`) | 8, 2, 4 | 4.7 | 58, 65, 68 | 63.7 |
| `tf-small` (90,542 parameters) | 7, 5, 12 | 8.0 | 36, 25, 55 | 38.7 |
| `tf-large` (430,574 parameters) | 8, 1, 4 | 4.3 | 19, 57, 64 | 46.7 |

Verdicts by the pre-registered decision rules:

| Size | Arm A | Arm B |
|---|---|---|
| `tf-small` | no difference shown | **worse** |
| `tf-large` | no difference shown | no difference shown |

`tf-large` arm B is "no difference shown" only because the rule needs two significant seeds: its mean
is 17 successes below the GRU's, but that comes almost entirely from seed 0 (19 against 58); seeds 1 and
2 are 8 and 4 below, neither significant. Open-loop validation loss is within 4 % of the GRU's for every
transformer, so the validation loss did not predict the flight result.

## 2. Set-up and disclosed narrowings

- Courses: challenge validation span 1360000–1360074 (75 courses), never used before, registered before
  training. Arm A is `mpc`, arm B is `mpc+subgoal`; one flight per model, seed and arm (18 flights),
  flown one at a time. Every flight holds exactly these 75 ids (checked).
- GRU: the existing three `mixed+mpc-lead5` checkpoints, not retrained, reflown on the new courses.
- Transformers: `tf-small` (`d_model` 64, 2 layers, 4 heads, feed-forward 128) and `tf-large`
  (`d_model` 128, 3 layers, 4 heads, feed-forward 256), context 32 steps, three seeds each, the GRU's
  data (400,242 train / 60,322 validation transitions, equal source by source — checked), loss,
  patience 8 and calibration. **No tuning of any kind**; one architecture design, two sizes.
- No reserved test course was used.

## 3. Training

| Model | Seed | Best epoch | Epochs run | Seconds | `best_val_loss` | `best_val_base_loss` |
|---|---|---|---|---|---|---|
| GRU | 0 | 34 | 42 | 1529 | 0.3662 | 0.3168 |
| GRU | 1 | — | — | — | 0.3787 | 0.3258 |
| GRU | 2 | — | — | — | 0.3657 | 0.3176 |
| `tf-small` | 0 | 22 | 30 | 590 | 0.3759 | 0.3287 |
| `tf-small` | 1 | 21 | 29 | 571 | 0.3797 | 0.3283 |
| `tf-small` | 2 | 30 | 38 | 729 | 0.3725 | 0.3222 |
| `tf-large` | 0 | 15 | 23 | 1206 | 0.3713 | 0.3199 |
| `tf-large` | 1 | 21 | 29 | 1472 | 0.3739 | 0.3161 |
| `tf-large` | 2 | 14 | 22 | 1161 | 0.3650 | 0.3131 |

GRU rows are from the phase 04 training records (seed 1 and 2 epochs were not re-read here). The six
transformer runs trained in parallel, one thread each; none was rerun, none hit the 100-epoch cap, no
non-finite loss. Ratio of transformer to GRU `best_val_loss` at the same seed: `tf-small` 1.026, 1.003,
1.018; `tf-large` 1.014, 0.987, 0.998 (base loss: 1.037, 1.008, 1.014; 1.010, 0.970, 0.986).

## 4. Latency gate (trained, calibrated seed 0 checkpoints, 300 control steps, one thread)

| Model | Mean ms | p95 ms | Max ms | Steps over 100 ms | Planner fallbacks |
|---|---|---|---|---|---|
| GRU | 18.9 | 21.2 | 23.6 | 0 | 0 |
| `tf-small` | 29.6 | 32.8 | 35.9 | 0 | 0 |
| `tf-large` | 71.6 | 77.4 | 82.7 | 0 | 0 |

Both sizes passed (p95 below 100 ms) and both flew. `tf-large` passes only after the one allowed
optimisation of T5 (before it: 160 ms mean on an untrained model); see `plan.md`, Deviations.

## 5. Flights

Successes / collisions / timeouts of 75; latency is the mean over episodes of the episode mean, and the
largest episode p95; "miss" is the largest per-episode fraction of steps over 100 ms.

| Flight | Success | Collision | Timeout | Mean ms | Max p95 ms | Max miss | Fallbacks |
|---|---|---|---|---|---|---|---|
| `gru-seed0-A` | 8 | 67 | 0 | 19.5 | 23.8 | 0 | 65 |
| `gru-seed0-B` | 58 | 16 | 1 | 19.4 | 24.1 | 0 | 472 |
| `gru-seed1-A` | 2 | 49 | 24 | 18.9 | 23.0 | 0 | 31 |
| `gru-seed1-B` | 65 | 10 | 0 | 19.2 | 23.5 | 0 | 33 |
| `gru-seed2-A` | 4 | 60 | 11 | 19.2 | 23.5 | 0 | 82 |
| `gru-seed2-B` | 68 | 7 | 0 | 19.4 | 23.3 | 0 | 38 |
| `tf-small-seed0-A` | 7 | 67 | 1 | 29.2 | 36.4 | 0 | 93 |
| `tf-small-seed0-B` | 36 | 39 | 0 | 29.6 | 37.8 | 0 | 35 |
| `tf-small-seed1-A` | 5 | 70 | 0 | 29.3 | 37.3 | 0 | 79 |
| `tf-small-seed1-B` | 25 | 50 | 0 | 30.1 | 37.6 | 0 | 73 |
| `tf-small-seed2-A` | 12 | 34 | 29 | 29.8 | 37.4 | 0 | 2131 |
| `tf-small-seed2-B` | 55 | 15 | 5 | 30.9 | 38.6 | 0 | 1700 |
| `tf-large-seed0-A` | 8 | 65 | 2 | 73.5 | 101.5 | 0.094 | 149 |
| `tf-large-seed0-B` | 19 | 54 | 2 | 69.9 | 88.2 | 0.025 | 316 |
| `tf-large-seed1-A` | 1 | 74 | 0 | 70.2 | 82.8 | 0 | 54 |
| `tf-large-seed1-B` | 57 | 18 | 0 | 68.2 | 79.1 | 0 | 38 |
| `tf-large-seed2-A` | 4 | 69 | 2 | 67.4 | 79.0 | 0 | 60 |
| `tf-large-seed2-B` | 64 | 11 | 0 | 78.8 | 154.2 | 0.694 | 84 |

Latency notes. The simulator is not real-time: a deadline miss is logged and never changes an outcome
(spec 2.6). `tf-large` missed the deadline in three flights (6, 4 and 33 episodes with at least one
miss). In `tf-large-seed2-B` episodes 15–63 ran at 76–112 ms mean before falling back to about 70 ms;
the same model flies at 67–70 ms otherwise, so this is the machine slowing down during the flight
(cause not identified), not the model. It does show that `tf-large` has only about 25 ms of headroom on
this machine: on a real vehicle it would not be safe at this deadline without more optimisation.

Other things seen, not predicted and not tested: `tf-small` seed 2 has about 2,000 planner fallbacks
per flight and many timeouts in arm A (29), unlike its other seeds; transformer failures in arm B are
almost all collisions.

## 6. Paired tests (same seed, same courses; exact two-sided McNemar)

Cells are "courses only the GRU completed / courses only the transformer completed".

| Size, arm | Seed 0 | Seed 1 | Seed 2 | Significant for transformer | for GRU |
|---|---|---|---|---|---|
| `tf-small` A | 6 / 5, p = 1.0 | 1 / 4, p = 0.38 | 1 / 9, p = 0.021 | 1 | 0 |
| `tf-small` B | 32 / 10, p = 0.00094 | 44 / 4, p = 1.5e-9 | 18 / 5, p = 0.011 | 0 | 3 |
| `tf-large` A | 8 / 8, p = 1.0 | 2 / 1, p = 1.0 | 2 / 2, p = 1.0 | 0 | 0 |
| `tf-large` B | 45 / 6, p = 1.8e-8 | 13 / 5, p = 0.096 | 11 / 7, p = 0.48 | 0 | 1 |

## 7. Predictions R1–R7 (4 of 7 failed)

| | Prediction | Outcome |
|---|---|---|
| R1 | GRU arm A: each seed 3–15 successes | **failed** — 8, 2, 4 (seed 1 below 3) |
| R2 | GRU arm B: each seed 3–17 failures | held — 17, 10, 7 (seed 0 on the edge) |
| R3 | Transformers arm A: each seed 2–16 successes, no improvement | **failed** — `tf-large` seed 1 has 1; no improvement, as predicted |
| R4 | Transformers arm B: mean failures at most 30, no improvement | **failed** — `tf-small` mean 36.3 failures (`tf-large` 28.3); no improvement |
| R5 | Arm B at least 35 successes above arm A for every transformer seed | **failed** — gaps `tf-small` 29, 20, 43; `tf-large` 11, 56, 60 |
| R6 | `tf-small` passes the gate; `tf-large` slower than `tf-small` | held |
| R7 | No transformer `best_val_loss` more than 10 % below the GRU's | held — ratios 0.987 to 1.026 (base loss 0.970 to 1.037) |

The failed predictions all err in the same direction: the transformers, and GRU seed 1 in arm A, flew
worse than expected. R3 and R4 failed on their ranges, not on the "no improvement" clause.

## 8. What this does and does not show

- It shows: with this data, recipe, 32-step window and no tuning, a transformer world model of either
  size is not better than the GRU in the planner, `tf-small` is worse in arm B at every seed, and a
  nearly equal validation loss goes with very different flight results (GRU 58 against `tf-large` 19 at
  seed 0, validation loss 0.366 against 0.371).
- Training-seed spread is large for the transformers in arm B (`tf-large` 19 / 57 / 64, `tf-small`
  25–55) and small for the GRU (58–68). Three seeds are too few to say more than that.
- It does not show that transformers are unsuitable. Untested and plausible causes of the gap, none
  examined here: no tuning; the rollout loss trains only short windows (5-token prefix plus rollout
  steps) while the planner reads a trimmed 22-token window (plan, T2 review note 4); position embeddings
  for imagined inputs; calibration fitted on a different window regime than the planner's.
- The arm A floor is low for every model (1–12 of 75), so arm A cannot separate the models.
- The open-loop `eval-world` numbers for `tf-small` seed 0 (`runs/phase06/evalworld-tf-small-seed0.json`)
  are context only: the evaluation's window regime differs from the planner's (T3 review note 1).

## 9. Process record

- Tests: 471 before the phase, 513 after (42 new). GRU behaviour pinned by a golden flight and a
  bit-identical training golden, re-checked after the planner change, after the training change and at
  the branch head.
- Known-bad mutants (Claude, scratch copies): T2 15 killed and 1 output-equivalent survivor; T3 12 killed
  and 1 CPU-equivalent survivor; T4 17 of 18 killed and the survivor got a test; T5 benchmark 21 of 31
  killed, three real gaps got tests, the rest are input details; T5 optimisation 15 of 17 killed, the
  two survivors cost only speed.
- Delegation: T2a, T2b, T2c, T3, T4, T5 code written by local Qwen, first candidate accepted each time;
  two small hand clean-ups (T2b, T5) and one recorded takeover (the T5 latency optimisation, `9c95d31`).
- Deviations and review notes: `plan.md`, "Deviations / takeovers".
- Artifacts (tracked): `artifacts/training-*.json`, `bench.json`, `bench-untrained-*.json`,
  `summary-*.json` (18), `compare-*.json` (12), `score.json`. Checkpoints and flight folders stay in the
  git-ignored `runs/phase06/`.
