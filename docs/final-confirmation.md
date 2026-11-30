# Final confirmation on the reserved test courses

A separate step after phase 05 closed, authorized by the user on 2026-11-29 and flown on 2026-11-30. The
phase 05 spec forbade test-split flights; nothing here is part of phase 05. Predictions T1–T6 were committed
before any test course was flown (`docs/phases/04-data-and-world-model/predictions.md` part 8, `55e894c`).

**Every comparison from validation held on the untouched courses. One interval check missed by one course:
A completed 9 of 100, against a predicted 10 to 25.**

## What was flown

- 100 challenge test courses, layout ids 2450000–2450099, never flown before, flown once. All six arms on
  the same courses, one flight each, controller seed 0. No arm was reflown, added or dropped.
- A `mpc`, B `mpc+subgoal`, C `mpc+veto`: checkpoint `world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt`
  (sha256 `47598535…e2d1`), the same stop table and flags as the validation flights.
- PPO: the three policies trained for 2,002,944 transitions on challenge courses (seeds 0, 1, 2; `ppo.zip`
  sha256 `be48a5b3d836bea0…`, `85541aa1a42850fb…`, `b27602c0525216e2…`). Only the end-of-training policy.
- No code or parameter change since validation: `git diff 7aa925e HEAD -- dreamnav scripts tests` was empty
  at flight time (`7aa925e` is the commit the phase 05 gates ran on).
- B is privileged: it reads the map's A* path and the drone's true position. A, C and PPO read only the
  observation. A against PPO is the like-for-like comparison.

## Outcomes

| arm | validation success (75) | test success (Wilson 95%) | test collision (Wilson 95%) | test timeout | mean waypoints (of 3) |
|---|---|---|---|---|---|
| A `mpc` | 12/75 = 0.160 | 9/100 = 0.090 (0.048–0.162) | 91/100 (0.838–0.952) | 0 | 0.76 |
| B `mpc+subgoal` (privileged) | 67/75 = 0.893 | 84/100 = 0.840 (0.756–0.899) | 16/100 (0.101–0.244) | 0 | 2.76 |
| C `mpc+veto` | 20/75 = 0.267 | 23/100 = 0.230 (0.158–0.322) | 69/100 (0.594–0.772) | 8 | 1.25 |
| PPO seed 0 | 0/75 | 0/100 (0.000–0.037) | 62/100 (0.522–0.709) | 38 | 0.16 |
| PPO seed 1 | 0/75 | 0/100 (0.000–0.037) | 65/100 (0.553–0.736) | 35 | 0.11 |
| PPO seed 2 | 0/75 | 0/100 (0.000–0.037) | 56/100 (0.462–0.653) | 44 | 0.05 |

Paired by course on success (difference = second − first, Newcombe 95% interval, exact two-sided McNemar),
from `runs/final-confirmation/compare.json`:

| pair | only first / only second | difference | interval | p |
|---|---|---|---|---|
| A vs B | 1 / 76 | +0.750 | 0.641 to 0.821 | < 1e-15 |
| A vs C | 3 / 17 | +0.140 | 0.057 to 0.227 | 0.0026 |
| A vs PPO (each seed) | 9 / 0 | −0.090 | −0.162 to −0.034 | 0.0039 |

## Predictions (part 8)

| | prediction | result |
|---|---|---|
| T1 | A completes 10 to 25 | fails by one course: 9 |
| T2 | B completes 81 to 94 | holds: 84 |
| T3 | C completes 18 to 37 | holds: 23 |
| T4 | each PPO seed completes 0 to 4 | holds: 0, 0, 0 |
| T5 | B more than A, significant | holds |
| T6 | A more than each PPO seed, significant | holds for all three |

## Reading it

- A's miss is small: its test interval (0.048–0.162) overlaps its validation interval (0.094–0.259). The
  check compared a new sample with an interval that allows only for the validation sample's noise.
- C against A carried no prediction. The veto gained 17 courses and lost 3 (p = 0.0026) and cut collisions
  from 91 to 69, the same direction as on validation (9 gained, 1 lost).
- PPO completed no course on either set, at either budget, on any seed. This is PPO at this budget
  (2,000,000 transitions, default hyperparameters, no tuning); it does not show that PPO cannot fly these
  courses.
- The test courses are now spent. Any further tuning judged on them would no longer be a clean test.
