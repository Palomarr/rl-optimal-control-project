# Phase 02 — World-model training (spec, rev 2)

Branch `phase/world-model-training` off `main` @ `7a0a373` (created on approval). Date 2026-11-26.
Rev 2 folds in the adversarial review (4 blockers, 7 should-fix, 4 nits); see §10.

## 1. Goal

Train the GRU world model on the two phase 01 datasets and measure, on held-out test data, what each
training set buys: D-base, D-challenge and a mixed model, three training seeds each. Navigation with
these models is a later phase.

## 2. Evidence (opened or measured this session)

| # | Fact | Source |
|---|---|---|
| E1 | `train_world` takes one data directory, reads `<data>/train` and `<data>/val`, requires equal manifest `env_config`, and saves the best-val-loss checkpoint with `schema_version` 1 and no record of the data directory. `smoke_run` calls it with a single `Path`. | `train.py::train_world`, `cli.py::smoke_run` |
| E2 | Defaults: 30 epochs, batch 64, window 32, 5-step rollout loss, Adam 3e-4, grad clip 1.0, collision `pos_weight` capped at 20 (the cap is hit in the shipped run). | `train.py`, `cli.py`, `runs/world/training.json` |
| E3 | The loss and `evaluate_world`'s `state_normalized_rmse` divide by the model's own `std` buffer, computed from that model's training set, so they are not comparable between models trained on different data. LiDAR RMSE is in metres. `sensor_validity` is always all-true and no-hit rays are stored as 5.0, so LiDAR RMSE includes saturated rays. | `train.py::batch_loss`, `evaluate.py::evaluate_world`, `data.py::training_statistics`, `env.py::_info` |
| E4 | Observation layout: `[0:32]` ranges, `[32:35]` velocity, `[35:38]` Euler angles, `[38:41]` angular velocity, `[41:44]` goal offset. The planner scores progress from `[41:44]`, clearance from the minimum range, risk from the collision logit, and gates plausibility on `[32:35]`. | `env.py::_observation`, `planner.py::_rollout` |
| E5 | `validate_config` ignores `scenario`, `waypoints`, `max_steps`; all six new manifests share the other `env_config` values with the shipped checkpoint. Both datasets were collected with seed 0, so their layout IDs coincide (train 0…1528 and 0…1325) while naming different layouts: an ID identifies a layout only together with its scenario. The overlap checks in `evaluate_world` still hold because IDs are offset by split. | `evaluate.py`, `config.py::layout_seed`, manifests |
| E6 | `evaluate_world` samples 20-step windows from segments of at least 20 steps; `--max-windows 100000` takes all of them. All windows: D-base test 871 (493 guided / 378 random), D-challenge test 860 (742 astar / 118 random). Collision positives: 45 and 39. A collision ends its segment, so per-horizon collision recall is `None` at 1, 5 and 10 steps by construction; only `one_step_collision_all_transitions` is usable. | measured (`scratchpad/probe.sh`), `evaluate.py` |
| E7 | `train-world --data data/flights-local --epochs 2` twice on this machine: identical history and byte-identical `world.pt`; 26 s wall each including startup. | measured |
| E8 | `collect` draws sequentially and stops at the first episode reaching the budget, and `read_episodes` sorts by file name, so the first episodes of a split up to N transitions are what `collect --transitions N` would have written. | `data.py` |
| E9 | `runs/*` is git-ignored except a whitelist; `runs/world/world.pt` is 394 kB and tracked. `demo --output` defaults to the tracked `runs/demo`, `eval-world --output` to the tracked `runs/forecasts`. | `.gitignore`, `cli.py` |
| E10 | Shipped model: best epoch 24 of 30 (validation loss flat from 24), 10-step LiDAR RMSE 0.509 m vs persistence 0.631 m on 256 windows of its original test set, so its whole margin over persistence is about 19%. One-step collision recall 88.4%, precision 40.9%. The original raw episodes (`data/flights`) do not exist on this machine. | `RESULTS.md`, `runs/forecasts/forecast.json`, `ls` |
| E11 | The preliminary report's planned-work table ("Long missions and fairness" row) commits to three training seeds. | `report/preliminary_report.tex` |

## 3. Scope

### 3.1 Code changes

1. `train-world --data D1 [D2 ...]`; `train_world` still accepts a single str/Path. Manifests must agree
   on every `env_config` key except `scenario`. Normalisation statistics, `pos_weight` and windows come
   from the combined training episodes; validation is the union of the `val` splits, and with more than
   one directory each history row also carries the validation loss per directory.
2. `train-world --train-transitions N`: per-directory cap on training data, whole episodes in file
   order until the count reaches N (E8). Validation is never capped.
3. Checkpoint (`schema_version` 2) and `training.json` gain `data_sources`: per directory its path,
   scenario, layout IDs, episode and transition counts, and the cap. `env_config` is the first
   directory's; `train_layout_ids` / `val_layout_ids` are unions; `train_transitions` is the total used.
   Loading is unchanged.
4. `evaluate_world` adds, per horizon, RMSE and persistence RMSE for goal offset (m), velocity (m/s)
   and wrapped attitude (rad), and adds the constant-base-rate Brier score to the one-step collision
   block. Existing keys keep their values.
5. `scripts/world_matrix.py`: reads every run's `training.json` and `forecast.json` (tolerating `None`),
   writes `docs/phases/02-world-model-training/matrix.json` and the figures.
6. `.gitignore` whitelists `runs/world-matrix/`.

### 3.2 Training matrix

| Config | `--data` | Cap per directory | Train transitions |
|---|---|---|---|
| base | `data/flights-local` | none | 200,068 |
| challenge | `data/flights-challenge` | none | 200,196 |
| base-half | `data/flights-local` | 100,000 | about 100,000 |
| challenge-half | `data/flights-challenge` | 100,000 | about 100,000 |
| mixed | both | 100,000 | about 200,000 |

Seeds 0, 1, 2; every other hyperparameter at the defaults in E2. Output
`runs/world-matrix/<config>/seed<k>/`. Fifteen runs, a few minutes each on CPU. The half configs are
there so the mixed model can be compared at equal in-domain data (does other-domain data hurt?) as
well as at equal total data. Episode and layout counts under the cap are recorded per directory.

### 3.3 Evaluation matrix

Every final checkpoint, plus the shipped `runs/world/world.pt` as a reference row, is evaluated with
`eval-world --split test --max-windows 100000 --output runs/world-matrix/<config>/seed<k>/forecast-<base|challenge>`
on both test sets (32 evaluations; the shipped model's go to `runs/world-matrix/shipped/`).

Metrics. **Skill** `S_h = 1 − RMSE_model / RMSE_persistence` for LiDAR at horizon `h`, both on the same
windows; 0 is persistence, the shipped model's S₁₀ is about 0.19 (E10). Horizon metrics are open-loop
from a hidden state warmed on up to 32 real steps. Models are compared only within one test set.
Also reported per cell: goal-offset, velocity and attitude RMSE in physical units, and one-step
collision recall, precision and Brier score over all transitions. `state_normalized_rmse` is reported
only within a config (E3).

Figures (3): validation loss, one panel per config with the seed range and a note that panels are not
comparable (E3); LiDAR skill against horizon on the D-base test set; the same on D-challenge.

## 4. Set-aside ledger

| Item | Why not now |
|---|---|
| Flying MPC or PPO on challenge courses, retraining PPO | Evaluation phase; only consumption smokes here (§8). |
| Hyperparameter search, architecture changes, Transformer | Defaults only, so differences are attributable to data. |
| Mixed model on all 400k transitions | Confounds data content with total amount; can be added as a sixth config if wanted. |
| Collision-probability calibration, planner risk threshold | Reported, not tuned. |
| On-policy data from MPC flights | Later phase. |
| Replacing `runs/world/world.pt` or the README commands | The shipped model stays the documented default until a navigation evaluation says otherwise. |
| Pushing to GitHub | Teammate's remote; local only unless asked. |

## 5. Disclosed narrowings

- Seeds vary initialisation and batch order only; the data are fixed.
- Horizon metrics exclude segments shorter than 20 steps, so short random-pilot crashes are
  under-represented (E6); the one-step collision metric covers every transition.
- LiDAR RMSE includes rays saturated at 5.0 m and jumps at obstacle edges; the saturated share differs
  between the datasets, which is why nothing is compared across test sets.
- 39–45 collision positives per test set: recall moves about 2.5 points per event.
- The shipped model cannot be re-scored on its original test set (E10); the reference row is its score
  on the new test sets, computed once at `7a0a373` as the G2 golden before any new model exists.
- **One extension.** After the fifteen 30-epoch runs and before any `eval-world` on a new checkpoint:
  if the best validation epoch is 30 for any of the five seed-0 runs, all fifteen are repeated at 60
  epochs and those become the final set. The 30-epoch checkpoints are then never scored on test; their
  `training.json` files are kept. A best epoch of 60 is recorded and not extended further.
- Test splits are read only by the G2 golden and the final evaluation runs.

## 6. Pre-registered predictions

S₁₀ is the seed-mean 10-step LiDAR skill unless a seed is named. "In-domain" pairs are base and
base-half on D-base test, challenge and challenge-half on D-challenge test, mixed on both. Every cell
of config × seed × test set × horizon is tabulated whatever the outcome.

| ID | Prediction | Falsified if |
|---|---|---|
| Q1 | In-domain seed-mean S_h > 0 at 1, 5, 10 and 20 steps. | Any in-domain pairing and horizon has seed-mean S_h ≤ 0. |
| Q2 | Base seed 0's S₁₀ on D-base test is within ±0.05 of the shipped model's on the same windows. | Outside the band. |
| Q3 | On D-challenge test, S₁₀(challenge) − S₁₀(base) ≥ 0.05. | Smaller. |
| Q4a | Other-domain data does not hurt: S₁₀(mixed) ≥ S₁₀(half specialist) − 0.03 on each test set. | Lower on either. |
| Q4b | At equal total data the mixed model stays close: S₁₀(mixed) ≥ S₁₀(full specialist) − 0.05 on each test set. | Lower on either. |
| Q5 | In-domain one-step collision over all transitions, every seed: recall ≥ 0.70, precision ≥ 0.25, and Brier score below the constant-base-rate Brier score. | Any of the three fails for any seed. |
| Q6 | Across seeds, the range of S₁₀ is at most 0.04 for every config and test set. | Larger anywhere. |

## 7. Guards

- **G1**: with one `--data` directory and no cap, `train-world --epochs 2` on D-base gives the
  `epoch` / `train_loss` / `val_loss` history and the model `state_dict` of a golden recorded at
  `7a0a373` (E7). Known-bad: a changed shuffle order must fail it.
- **G2**: `eval-world --world runs/world/world.pt --data data/flights-local --max-windows 100000`
  (and the same on `data/flights-challenge`), output under `/tmp`, captured at `7a0a373`; after change
  4 every pre-existing key is equal. Known-bad: one perturbed pre-existing key must fail the compare.
- **G3**: unit tests for the cap (whole episodes, file order, stops at the first episode reaching N),
  for the `env_config` agreement rule, and for single-path calls, each proven against a fixture that
  must fail (an off-by-one cap, a differing non-scenario key).
- **G4**: at the end, `git status --porcelain -- runs data` lists nothing outside `runs/world-matrix/`.
  Known-bad: `demo` without `--output` must make it fail (run on a scratch copy).

## 8. Draft live-smoke checklist

1. `pytest -q` green in WSL (75 passed at phase 01's close, plus the new tests); `dreamnav smoke --output /tmp/...` completes.
2. G1, G2 and G4 pass after the last code change.
3. All fifteen runs finish; best epoch and validation loss recorded; the §5 extension decided and recorded before any test evaluation.
4. All 32 evaluations finish; Q1–Q6 recorded as measured.
5. `dreamnav demo --controller mpc --world runs/world-matrix/mixed/seed0/world.pt --scenario challenge --video /tmp/... --output /tmp/...`
   exits 0 and the video decodes. Recorded as a consumption check, not a navigation result.
6. `dreamnav evaluate --controllers mpc --world runs/world-matrix/base/seed0/world.pt --episodes 5 --split val --output /tmp/...`
   on the default sparse scenario runs; recorded the same way (these are checkpoint-selection layouts).

## 9. Process notes

Everything runs in WSL against the repo on the Windows drive. One-line commits, no trailers. All
fifteen checkpoints are committed (about 6 MB with plots and forecast files).

## 10. Review fold-in (rev 1 → rev 2)

Blockers: `demo` and `eval-world` default outputs are tracked directories and the old G4 could not see
them (§3.3, §8.5, G4); Q2/Q4/Q6 bands were wider than the shipped model's whole margin over
persistence, so predictions are now stated in skill (§3.3, §6); Q5 passed for an always-positive
classifier and named a metric that is `None` by construction (E6, Q5); G2 referred to data that does
not exist here and had no known-bad (E10, §5, G2). Should-fix: extension rule ordered before any test
read and the scored set defined (§5); validation-loss figure split per config, per-directory
validation loss logged (§3.1, §3.3); half-data configs added so the mixed comparison is interpretable
(§3.2, Q4a/Q4b); mixed-checkpoint metadata and colliding layout IDs specified (E5, §3.1.3); velocity
and attitude errors in physical units (§3.1.4); always-true `sensor_validity` and saturated rays
disclosed, cross-test-set comparison ruled out (E3, §5); Q1 tabulated per cell and judged on seed means.
Nits: cap counts recorded, G1 compares `state_dict`, G3 fixtures named, §8.6 layouts labelled, E11 citation.
