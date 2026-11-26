# Phase 04 — Data and world model (spec, rev 1)

Source task list: `../../../../DREAMNAV_DATA_WM_TASKS.md` (outside the repo, user-maintained; "TL" below).
Branch `data/phase-04` off `main` @ `7b323e3`. Phase 03 (navigation evaluation) is halted on
`phase/navigation-evaluation` @ `fd875e9` with nothing built; this phase must not depend on it.

## 1. Goal

Add collision-rich and planner-flown data, calibrate the collision output, add an ensemble planner, retrain
size-matched models, and fly the selected model against the phase 02 `mixed/seed0` baseline on fresh courses.
The phase ends with a closed-loop table, whatever it shows.

## 2. Evidence (files opened this session, `main` @ `7b323e3`)

| # | Fact | Source |
|---|---|---|
| E1 | `SPLIT_OFFSET` = train 0, val 1 000 000, test 2 000 000; `layout_seed(split, index)` requires `0 <= index < 1_000_000`. | `dreamnav/config.py:5-11` |
| E2 | `MPCConfig`: `horizon=10, candidates=128, elites=16, iterations=4, discount=0.99, min_std=0.08, risk_threshold=0.85`. `risk_threshold` has no CLI flag. `navigation_hz=10`, `max_steps=600`, `waypoints=3`. | `config.py:14-33, :48-56`, `cli.py::planner_args` |
| E3 | `env.obstacles` is a list of `(center, half)` and excludes room walls. `env.gates`, `env.paths` exist only on challenge (`paths` is `None` elsewhere). | `dreamnav/env.py:117-140` |
| E4 | Step `info` has `collision, is_success, waypoints_reached, layout_id, position, model_next_observation, goal_changed, goal_progress` (and more). An episode ends at its first collision, so collision events = collided episodes. Gate passage is not in `info`; `check.py:119-123` derives it from saved `positions` and `gates`. | `env.py:161-165, :190-215`, `dreamnav/check.py` |
| E5 | `collect(root, config, split="train", transitions=200_000, seed=0)`; episode `k` flies `layout_seed(split, seed + k)`. One generator `default_rng(seed)`. Per episode: `exploratory = rng.random() < .35`; every 8th step `noise = rng.uniform(-1, 1, 4) * [1, 1, .65, .6]`; action = `noise` if exploratory, else `(pilot.action(obs) if pilot else guided_action(obs, config)) + .2 * noise`, clipped. | `dreamnav/data.py:83-108` |
| E6 | Pilot choice is hard-wired: `PathPilot(env) if config.scenario == "challenge" else None`. Saved per-episode labels are `random`, `guided`, `astar`. `guided_action` always commands yaw rate 0. `PathPilot` follows the layout's precomputed `env.paths`; it cannot replan and cannot run outside challenge. | `data.py:25-80, :103` |
| E7 | Episode npz keys: `observations, actions, next_observations, collisions, terminated, truncated, goal_changed, goal_progress, sensor_validity, layout_id, timestep, positions, goals, pilot, room, start, obstacle_centers, obstacle_halves, gates`. `pilot` is saved; `scenario` is not. | `data.py::collect` |
| E8 | Manifest already has `schema_version: 2`, with `split, env_config, seed, pilot, transitions, requested_transitions, episodes, collision_episodes, success_episodes, timeout_episodes, transitions_by_pilot, seconds, note`. No `mix`, no `eval_only`. | `data.py:136-141` |
| E9 | `read_episodes` loads every key; `cap_episodes` keeps leading whole episodes; `segments` cuts at `goal_changed | terminated | truncated`; `EpisodeWindows` windows within segments. Boundary test: `tests/test_learning.py::test_windows_never_cross_goal_or_episode_boundaries`. | `data.py:146-209` |
| E10 | `train_world(data_dir, output, epochs=30, batch_size=64, length=32, seed=0, device="cpu", rollout_steps=5, train_transitions=None)`. `--data` is already `nargs="+"`; `--train-transitions` is one cap applied to every directory. Every directory must hold both `train/` and `val/`. `env_config` must match across directories ignoring `scenario`. | `dreamnav/train.py:57-86`, `cli.py:43-44` |
| E11 | Overlap check is union of train ids vs union of val ids. No test-split, `eval_only` or reserved-id guard exists. | `train.py:87-90` |
| E12 | `pos_weight = min(20, max(1, negatives / positives))`; every phase 02 run sits at the clamp, 20.0. Collision loss weight `.2`. No early stopping: fixed epochs, save on best `val_loss`. | `train.py:98-134`, `runs/world-matrix/*/seed0/training.json` |
| E13 | Checkpoint keys: `model, epoch, val_loss, env_config, train_transitions, train_layout_ids, val_layout_ids, seed, architecture, schema_version, data_sources`. `load_world_model` uses `weights_only=True` and a strict `load_state_dict(checkpoint["model"])`: extra top-level float keys are safe, new buffers or parameters are not. | `train.py`, `dreamnav/model.py:39-44` |
| E14 | The model returns collision logits; sigmoid is applied by callers at exactly three sites. | `dreamnav/planner.py:48`, `dreamnav/evaluate.py:266, :293` |
| E15 | In the planner the risk enters as reward `- collision_weight * risk`, as `survival *= (1 - risk)`, and as the hover fallback `best_risk > risk_threshold`, where `best_risk` is the first-step risk of the winning sequence. Each model is fed its own prediction during rollout. Hidden state is one `[1,1,128]` tensor. Generator seeded once per planner. | `planner.py:14-22, :48-105` |
| E16 | `evaluate(config, output, controllers, world=None, ppo=None, mpc_config=None, episodes=30, seed=0, split="test")`; episode `k` flies `layout_seed(split, seed + k)` and the same `seed` seeds the planner. `--split` offers `val, test` only. `--world` is one path. `run_episode` discards per-step `info`. | `evaluate.py:122-178`, `cli.py:64-73, :114` |
| E17 | No controller reads obstacles, but `evaluate()` itself reads `env.obstacles` for `first_course.json` and plots. | `evaluate.py:103, :151-152` |
| E18 | `eval-world` scores horizons 1/5/10/20 on at most 256 windows, already including per-horizon collision Brier and recall on the model's own rollout, plus one-step Brier, base-rate Brier, recall and precision over all transitions. No ECE, no reliability diagram, one `--data`, no `train` split. LiDAR skill is `1 - model_rmse / persistence_rmse`. | `evaluate.py::evaluate_world`, `scripts/world_matrix.py:32` |
| E19 | Existing data, all from index 0: `flights-local` (sparse) 200 068 / 20 007 / 20 128 transitions, 503 / 50 / 45 collided episodes; `flights-challenge` 200 196 / 20 128 / 20 013, 479 / 45 / 39. Used ids: train 0–1528, val 1000000–1000155, test 2000000–2000157. `data/flights` has manifests only. | nine `data/*/manifest.json` |
| E20 | Phase 02 `mixed` = both directories with `--train-transitions 100000`, 60 epochs, rollout 5. A 60-epoch 200k run took about 400 s with five in parallel. Scripted collection ran at about 450 transitions/s. | `scripts/run_world_matrix.sh`, `training.json`, manifests |
| E21 | `.gitignore` ignores `data/**` except manifests and `runs/*` except listed directories. | `.gitignore` |
| E22 | 86 test functions in 9 files; none covers `evaluate()`, `run_episode` or `Controller`. No lint or typecheck configured. Goldens available: `scripts/compare_episodes.py`, `compare_training.py`, `compare_forecast.py`. | `tests/`, `scripts/`, `pyproject.toml` |
| E23 | No `--layout-offset`, navigation statistics, or `episodes.csv` comparator exists on any branch. MPC seconds per episode has never been measured. | `git branch -a`, `scripts/` |

## 3. Mapping from the task list to the code (TL names that differ)

| TL says | This phase does | Why |
|---|---|---|
| "schema v2" adds `pilot`, `scenario` | New files are **schema 3**: add per-episode `scenario`, manifest `mix` and `eval_only`. Readers accept 1, 2, 3. | 2 is taken and already has `pilot` (E7, E8). |
| `--max-transitions`, seeded and stratified | Extend `--train-transitions` to take one value or one per `--data` directory (`0` = no cap); leading whole episodes as today. No stratification. | Matches how `mixed-200k` was built (E20). Every dataset here is single-scenario per directory, so stratification has nothing to do. |
| train-only and val-only sets | `--data` directories may hold only `train/` when `--val-data DIR...` is given; validation is then exactly the `val/` of the `--val-data` directories. Without `--val-data`, behaviour is unchanged. | E10. |
| default pilots `random:0.35,guided:0.65` | Default is per scenario: `random:0.35,guided:0.65` (sparse) and `random:0.35,astar:0.65` (challenge). `route` is an alias of `astar`; the saved label stays `astar`. | E6; saved fields may not change meaning. |
| `risky` "guided flight" | `risky` and `yaw` wrap the scenario's default scripted pilot: `guided` on sparse, `astar` on challenge. | Guided completes 15% of challenge courses (phase 01), so guided-based risky data there would be mostly timeouts at the first wall. |
| `risky` ≥ 5× collision events per 10k | See §6 V3; the criterion is restated because an episode holds at most one event (E4). | |
| "phase 03 evaluation harness" | Built here, minimally: `--layout-offset`, `--split train`, `scripts/nav_compare.py` (Wilson, exact McNemar). | E23. |
| hover threshold "fires on the same fraction on `val-mpc`" | `threshold' = sigmoid(a · logit(0.85) + b)`, requiring `a > 0`. | Platt scaling with `a > 0` is monotone, so this fires on exactly the same decisions, which satisfies the TL rule without a quantile estimate. |
| baseline model | `runs/world-matrix/mixed/seed0/world.pt`, default planner settings. | Phase 03 has no results. |

## 4. Scope

Three stages, each on its own branch and merged to `main` when its gates and smokes pass:
`data/phase-04` (D1–D7), `wm/phase-04` (W1–W5), `eval/phase-04` (E1–E2). Each stage gets its own task plan and
plan approval, because the W and E plans depend on what the stage before measured.

### 4.1 Stage D — data

**D1 `dreamnav data-stats --data DIR --split SPLIT [--output FILE]`** (`dreamnav/datastats.py`): the TL list of
statistics, per pilot and per scenario. Scenario comes from the episode field, else the manifest `env_config`.
Gate passages are counted from `positions` and `gates` as `check.py` does. Collision events = episodes with
any `collisions`. Run on the six existing split directories; tables go to `results.md`. **Review gate 1.**

**D2 schema 3, training inputs, guards.**
- `collect` writes per-episode `scenario`; manifest gets `schema_version: 3`, `mix`, `eval_only`.
- `--val-data` and per-directory `--train-transitions` as in §3.
- `train_world` refuses any train or validation input whose manifest split is `test`, whose manifest has
  `eval_only: true`, or that contains a `layout_id >= 2_000_000`. `collect` refuses to fly any id in
  `[2_500_000, 3_000_000)` (the phase 03 reservation, taken whole because its smoke range has no stated end).
- `scripts/merge_episodes.py SRC... --output DST`: renumbers episode files, refuses duplicate `layout_id`,
  mixed splits or differing `env_config`, writes a merged manifest.

**D3 pilot registry.** `--pilots name:weight,...` on `collect`. Names: `random, guided, astar` (alias `route`),
`risky`, `yaw`. The default spec must reproduce today's episodes bit for bit: the per-episode choice consumes
the single `rng.random()` draw against cumulative weights in the order given, and the noise draws keep their
order (E5). New pilots draw from a separate generator seeded from `(seed, episode)` so they never shift the
main stream.
- `risky`: base pilot; at each segment start, with probability 0.3, a 1–3 s segment that flies along the
  shortest LiDAR ray at a speed fraction uniform in [0.3, 1.0]; otherwise a 1–3 s base segment.
- `yaw`: base pilot with the yaw-rate channel replaced by a value uniform in [-1, 1], held for 1–2 s segments.

**D4 route.** `astar`/`route` is D3's wrapper around the unchanged `PathPilot`. Add a test that `Controller`
and `CEMPlanner` never touch `env.obstacles`, `env.paths` or `env.gates` (scoped to those classes, E17).
`route-perturbed` and `train-recovery` are **conditional**: built only if gate 1 shows the challenge data's
off-route or near-miss coverage is low, and then with real replanning through `layouts.astar`, since
`PathPilot` cannot replan (E6). Otherwise recorded as skipped with the D1 numbers.

**D5 `--log-episodes DIR`** on `evaluate` and `demo`, plus on `evaluate`: `--layout-offset N` (layouts
`layout_seed(split, layout_offset + seed + k)`; the controller still receives `seed`) and `train` added to
`--split`. Logged episodes carry every key in E7 plus `scenario`, `pilot` = controller name,
`next_observations` = `info["model_next_observation"]`. The manifest records split, offset and range, and
`eval_only: true` when split is `test`. Without the flag, `episodes.csv` is unchanged.

**D6, D7 collections.** Ranges in §5. Planner-flown sets use the baseline model. D7's `train-collision` is
`risky:0.6,<base>:0.2,yaw:0.2` per scenario, 50k each. `mpc-train` is 50k per scenario, at most 5 000 episodes
each. A 5-episode timing run per scenario precedes every planner-flown collection.

### 4.2 Stage W — world model

**W1 Platt calibration.** Checkpoint gains float keys `collision_a`, `collision_b`, `risk_threshold`; absent
keys mean `1, 0` and the `MPCConfig` value. One helper replaces the three sigmoid sites (E14).
`dreamnav calibrate --world CKPT --data DIR... --output NEW` fits `(a, b)` by NLL on one-step predictions over
the `val/` of the given directories, refuses `a <= 0`, refuses to overwrite. `eval-world` gains ECE (10 bins),
a reliability diagram, multiple `--data`, and `--max-windows 0` for all windows.

**Early stopping.** `train-world --patience N` (default off, behaviour unchanged) with `--epochs` as the cap.

**W2 (optional)** rollout 5 vs 10 on the existing mixed data, 3 seeds each, patience 8, cap 100.
**W3 (optional)** per-horizon precision and calibrated probabilities in `eval-world` (the rest exists, E18).

**W4 ensemble.** `--world` takes several checkpoints. Each model keeps its own hidden state and rolls out on
its own predictions. A candidate is valid only if valid under every model. Score = single-model score computed
on the mean predicted observation and the mean calibrated risk. `--disagreement-weight w` (default 0) subtracts
`w ×` the across-model standard deviation of predicted LiDAR ranges, averaged over rays and horizon. Hover
threshold for an ensemble = mean of the members' `risk_threshold`. One checkpoint, identity calibration,
`w = 0` must equal today's planner exactly. Latency for 1 and 3 models is measured against the 100 ms step;
if the 3-model p95 exceeds it, that is reported at gate 2 before any ensemble flight.

**W5 retraining.** Configs as in TL (each about 400k; `mixed-200k` = phase 02 checkpoints, reference only),
3 seeds, patience 8, cap 100, validation = `--val-data` on the planner-like set. Shortlist rule as in TL,
written to `predictions.md` before training. **Review gate 2.** Test sets are read once, after the shortlist.

### 4.3 Stage E — closed loop

**E1** as in TL: step 1 on 50 val courses per scenario (runs A–D, at most 600 episodes), step 2 on 100 fresh
test courses per scenario (600 episodes), logged `eval_only`. The winner of A/B is the (config, single or
ensemble) pair with the highest success rate pooled over both scenarios. Run C's outcome fixes calibrated vs
uncalibrated for both final models; run D's fixes the ensemble's disagreement weight. `scripts/nav_compare.py`
reports Wilson intervals and exact McNemar tests on success, paired by course.
**E2** hand-off: `runs/world-v2/` (un-ignored in `.gitignore`), README commands, `results.md` section.

## 5. Layout ranges (to be copied into `seed-ranges.md` with exact ends after each collection)

Reserved, never flown or trained on here: test **2500000–2599999** (phase 03 matrix at 2500000–2500099) and
**2600000–2999999** (phase 03 pilots and smokes). Already used: train 0–1528, val 1000000–1000155,
test 2000000–2000157. PPO trained on random train ids, which does not concern world-model data.

| Set | Split | Index start (sparse / challenge) |
|---|---|---|
| `train-collision` | train | 100000 / 110000 |
| `mpc-train` | train | 120000 / 130000 |
| `train-recovery` (conditional) | train | — / 140000 |
| `val-sparse-v2`, `val-challenge-v2` | val | 100000 / 110000 |
| `val-mpc` | val | 120000 / 130000 |
| E1 selection courses (50) | val | 150000–150049, both scenarios |
| `test-sparse-v2`, `test-challenge-v2` | test | 100000 / 110000 |
| `test-mpc` | test | 120000 / 130000 |
| `test-collision` | test | 140000 / 145000 |
| E1 final courses (100) | test | 200000–200099, both scenarios |
| pilots, smokes, timing runs | val | 900000 onward |

## 6. Verification criteria and pre-registered predictions

Criteria (a task is not done until they hold, or the failure is reported at a gate):
- **V1** Default `collect` on sparse and on challenge is identical before and after D2–D3 under
  `scripts/compare_episodes.py`, ignoring only the added `scenario` key.
- **V2** `evaluate` without new flags gives the same outcome columns in `episodes.csv` before and after D5, W1
  and W4; `train-world` and `eval-world` without new flags pass `compare_training.py` / `compare_forecast.py`.
- **V3** `risky` (20k sample per scenario): collided-episode fraction at least 0.8, or collision events per 10k
  transitions at least 5× its base pilot's, whichever is met; and the `< 0.3 m` near-miss fraction at least 2×
  the base pilot's. `yaw`: commanded `|yaw_rate| > 0.2` on at least 30% of steps.
- **V4** Each leakage guard rejects a known-bad fixture and accepts a known-good one.
- **V5** Planner-like validation holds at least 100 collision events.

Predictions (written to `predictions.md` before the run; failure is a result, not a blocker):
- **P1** After Platt scaling, the baseline model's one-step Brier is below the base-rate Brier on the
  planner-like validation set for both scenarios. Fails if either is at or above.
- **P2** Fitted `b` is negative for all three phase 02 mixed seeds (the weight of 20 inflates the logits).
- **P3** `mixed-400k` is within 0.02 of `mixed-200k` or better on 10-step LiDAR skill on both v2 validation sets.
- **P4** `mixed+mpc` has a lower calibrated Brier on `val-mpc` than `mixed-400k`, by more than the seed range.
- **P5** No new-data config loses more than 0.03 of 10-step LiDAR skill against `mixed-400k` on either v2 set.
- Closed-loop predictions are written at gate 2, before any E1 flight.

## 7. Set-aside ledger

| Item | Why set aside |
|---|---|
| Phase 03 matrix, its plan and its open droppables question | Halted by the user. Its plan must be revised before it resumes, because this phase builds `--layout-offset` first. |
| Seeded or stratified caps | Not needed (§3). |
| Vectorised (`vmap`) ensemble rollout | Only if the 3-model loop misses the 100 ms step. |
| Retuning `collision_weight`, horizon or other cost terms | Out of scope in TL. |
| Reseeding the planner per episode | Changes default behaviour; disclosed in §8. |
| Retraining `mixed-200k` with early stopping | TL makes it a reference only. |

## 8. Disclosed narrowings

- `val-mpc`, `mpc-train` and `test-mpc` are all flown by one model (`mixed/seed0`). Ranking by Brier on
  `val-mpc` therefore favours `mixed+mpc` on that model's own state distribution; E1 is the check on that.
- `mixed-200k` was trained for a fixed 60 epochs and selected on the old validation sets; the other configs use
  early stopping on the new one. It is not a like-for-like row.
- The planner's random stream runs across episodes (E15), so pairing in E1 is on courses, not on noise.
- Step 1 of E1 uses 50 courses per scenario; differences of a few courses between runs are within noise and
  the selection is made anyway, as TL prescribes.
- `test-collision` is risky-pilot data and is reported as a stress test only.

## 9. Guards

G1 `compare_episodes.py` golden for V1, captured to WSL `~/dreamnav-golden/p04/` before any code edit.
G2 `episodes.csv` outcome-column comparator (`scripts/compare_nav_episodes.py`) with a known-bad pair, golden
captured before any code edit. G3 `compare_training.py` and `compare_forecast.py` goldens. G4 leakage-guard
fixtures (V4). G5 a range check script that reads every manifest under `data/` and fails on any overlap between
sets or with the reserved ranges, proven on a synthetic overlapping pair. G6 `git check-ignore` confirms raw
episodes stay ignored and `runs/world-v2/**/world.pt` is tracked.

## 10. Draft live-smoke checklist (real WSL runs, outputs under `/tmp` unless stated)

Stage D: (1) `collect` 2k transitions with each of `risky`, `yaw`, default, both scenarios, then `data-stats`
and `check-data` on each; (2) `evaluate --controllers mpc --split train --layout-offset 900000 --episodes 2
--log-episodes` on both scenarios, then `data-stats` and a 1-epoch `train-world` on the logged directory;
(3) `train-world` 1 epoch on existing data plus a train-only directory with `--val-data`; (4) `train-world`
on a test-split log must refuse.
Stage W: (5) `calibrate` the baseline on real validation data and `eval-world` before/after; (6) one MPC
episode per scenario with the calibrated checkpoint, and one with a 3-checkpoint ensemble, latency recorded.
Stage E: the E1 flights are the smoke; (7) one command from the E2 hand-off section run verbatim.

## 11. Process notes

- Plans are written for local Qwen as executor; `data/flights-*` and any new raw data are parked outside the
  mount before each delegation. Collections, training, calibration and flights run on Claude in WSL.
- One-line commits, no trailers. Nothing is pushed.
- Report figures: at most four (dataset statistics, reliability before/after, W5 skill and Brier, E1 outcomes).
