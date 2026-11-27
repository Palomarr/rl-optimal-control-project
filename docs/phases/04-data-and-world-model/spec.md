# Phase 04 — Data and world model (spec, rev 3)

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
| E3 | `env.obstacles` is a list of `(center, half)` and excludes room walls. `env.gates` is an empty `(0,3)` array and `env.paths` is `None` outside challenge. LiDAR has rings at ±45° elevation as well as horizontal, and floor contact counts as a collision. | `dreamnav/env.py:27-30, :89, :117-140, :191` |
| E3b | `challenge_layout` raises `RuntimeError` after 50 failed attempts. `collect` writes its manifest only after its loop and `evaluate` writes nothing until every episode has flown, so one failing id loses the run. The CLI catches only `ValueError` and `FileNotFoundError`. | `dreamnav/layouts.py:213`, `data.py:136-142`, `evaluate.py:145-162`, `cli.py:149` |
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
| E16 | `evaluate(config, output, controllers, world=None, ppo=None, mpc_config=None, episodes=30, seed=0, split="test")`; episode `k` flies `layout_seed(split, seed + k)` and the same `seed` seeds the planner. `--split` offers `val, test` only. `--world` is one path. `run_episode` keeps only the last `info`, but every key in E7 is obtainable inside it. `--controllers mpc ppo` flies the same layouts once per controller. `check-data` requires all three splits and rejects duplicate `layout_id`. | `evaluate.py:84-178`, `cli.py:64-73, :114`, `check.py:105-106, :154-158` |
| E16b | With `--val-data` absent, checkpoints record `val_layout_ids`, `data_sources` and a per-source validation loss that zips sources with validation loaders; tests pin `data_sources`. `eval-world` refuses data overlapping the checkpoint's train or val ids. No code reads the manifest `schema_version`; `tests/test_collect_metadata.py:47` asserts it is 2. `compare_episodes.py` iterates only its first argument's keys. `cap_episodes` raises below 1. | `train.py:125-134`, `tests/test_train_sources.py:69-113`, `evaluate.py:223`, `scripts/compare_episodes.py:19`, `data.py:161` |
| E17 | No controller reads obstacles, but `evaluate()` itself reads `env.obstacles` for `first_course.json` and plots. | `evaluate.py:103, :151-152` |
| E18 | `eval-world` scores horizons 1/5/10/20 on at most 256 windows, already including per-horizon collision Brier and recall on the model's own rollout, plus one-step Brier, base-rate Brier, recall and precision over all transitions. No ECE, no reliability diagram, one `--data`, no `train` split. LiDAR skill is `1 - model_rmse / persistence_rmse`. | `evaluate.py::evaluate_world`, `scripts/world_matrix.py:32` |
| E19 | Existing data, all from index 0: `flights-local` (sparse) 200 068 / 20 007 / 20 128 transitions, 503 / 50 / 45 collided episodes; `flights-challenge` 200 196 / 20 128 / 20 013, 479 / 45 / 39. Used ids (including the deleted `data/flights`): train 0–1533, val 1000000–1000155, test 2000000–2000157. `data/flights` has manifests only. The two existing directories share ids across scenarios. | nine `data/*/manifest.json` |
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
| hover threshold "fires on the same fraction on `val-mpc`" | Single model: `threshold' = sigmoid(a · logit(0.85) + b)`, requiring `a > 0`. Ensemble: the TL quantile rule on the ensemble's mean calibrated probability (§4.2 W4). | For one model, Platt scaling with `a > 0` is monotone, so the mapped threshold fires on exactly the same decisions. Members have different maps, so the ensemble needs the quantile. |
| W4 "score with the mean prediction" | Each member is scored on its own rollout and the scores are averaged. | Scoring a mean observation is optimistic: arrival uses the norm of a mean offset and clearance the minimum of a mean scan (`planner.py:58-65`). Averaged scores are still exact for one model. |
| W3 optional | Per-horizon calibrated collision metrics are **core**; only the extra precision column stays optional. | Platt is fitted on one-step logits but the planner uses steps 2–10 as well (§8). |
| new sets start at index 100000 in every split | Starts are staggered per split (§5). | `collect` seeds its noise from the start index (E5), so equal starts would give train, val and test the same random-pilot action sequences. |
| baseline model | `runs/world-matrix/mixed/seed0/world.pt`, default planner settings. | Phase 03 has no results. |

## 4. Scope

Three stages, each on its own branch and merged to `main` when its gates and smokes pass:
`data/phase-04` (D1–D7), `wm/phase-04` (W1–W5), `eval/phase-04` (E1–E2). Each stage gets its own task plan and
plan approval, because the W and E plans depend on what the stage before measured.

### 4.1 Stage D — data

**D1 `dreamnav data-stats --data DIR --split SPLIT [--output FILE]`** (`dreamnav/datastats.py`): the TL list of
statistics, per pilot and per scenario. Scenario comes from the episode field, else the manifest `env_config`.
Missing `pilot` or `scenario` fields count as `"legacy"`. Gate passages are counted from `positions` and
`gates` as `check.py` does. Collision events = episodes with any `collisions`; the tool also reports the
fraction of collisions that end within 0.2 m of the floor or ceiling. Run on the six existing split directories; tables go to `results.md`. **Review gate 1.**

**D2 schema 3, training inputs, guards.**
- `collect` writes per-episode `scenario`; manifest gets `schema_version: 3`, `mix`, `eval_only`. The manifest
  `pilot` field keeps today's value for the default mix and is `"mix"` otherwise. The test that asserts
  version 2 is updated. The checkpoint's own `schema_version` is a different field and does not change.
- `--val-data` and per-directory `--train-transitions` as in §3 (`0` maps to no cap). With `--val-data`, the
  checkpoint's `val_layout_ids` are the ids of those sets, `data_sources` gains a separate `val` list, and the
  per-source validation loss is keyed by validation directory. Without it, all three are as today. A test
  asserts these fields.
- `train_world` refuses any train or validation input whose manifest split is `test`, whose manifest has
  `eval_only: true`, or that contains a `layout_id >= 2_000_000`.
- One shared helper refuses to fly any id in `[2_500_000, 3_000_000)` (the phase 03 reservation, taken whole
  because its smoke range has no stated end). `collect` and `evaluate` both call it; `evaluate` has an explicit
  `--allow-reserved` flag for phase 03's own use.
- `collect` writes its manifest in a `finally` block, so an aborted run leaves a readable directory.
- `scripts/merge_episodes.py SRC... --output DST`: renumbers episode files, refuses duplicate `layout_id`,
  mixed splits, mixed scenarios or differing `env_config`, writes a merged manifest.

**D3 pilot registry.** `--pilots name:weight,...` on `collect`. Names: `random, guided, astar` (alias `route`),
`risky`, `yaw`. The default spec must reproduce today's episodes bit for bit: the per-episode choice consumes
the single `rng.random()` draw against cumulative weights in the order given, and the noise draws keep their
order (E5). New pilots draw from a separate generator seeded from `(seed, episode)` so they never shift the
main stream. Every episode, whatever its pilot, still consumes the main stream's per-episode draw and its
8-step noise draws in today's order.
- `risky`: base pilot; at each segment start, with probability 0.3, a 1–3 s excursion; otherwise a 1–3 s base
  segment. An excursion flies **horizontally** toward the shortest ray of the horizontal LiDAR ring only (the
  ±45° rings would mostly find the floor, E3) at a speed fraction uniform in [0.3, 1.0], vertical and yaw
  commands zero, plus `.2 * noise` like the base pilot. The plan names the frame conversion from the LiDAR
  code and tests it: in a room with one box, an excursion reduces the distance to that box.
- `yaw`: base pilot (with its `.2 * noise`), then the yaw-rate channel is overwritten by a value uniform in
  [-1, 1], held for 1–2 s segments.
- On challenge, the base `PathPilot.action` is called on every step, including during excursions, so its path
  index keeps tracking. It cannot replan (E6): after a long excursion it may fail to rejoin and the episode
  times out or crashes. That is accepted for collision data, and D1 reports the outcome mix.

**D4 route.** `astar`/`route` is D3's wrapper around the unchanged `PathPilot`. Add a test that `Controller`
and `CEMPlanner` never touch `env.obstacles`, `env.paths` or `env.gates` (scoped to those classes, E17).
`route-perturbed` and `train-recovery` are **conditional**: built only if gate 1 shows the challenge data's
off-route or near-miss coverage is low, and then with real replanning through `layouts.astar`, since
`PathPilot` cannot replan (E6). Otherwise recorded as skipped with the D1 numbers.

**D5 `--log-episodes DIR`** on `evaluate` and `demo`, plus on `evaluate`: `--layout-offset N` (layouts
`layout_seed(split, layout_offset + seed + k)`; the controller still receives `seed`) and `train` added to
`--split`. Logged episodes carry every key in E7 plus `scenario`, `pilot` = controller name,
`next_observations` = `info["model_next_observation"]`. The manifest records split, offset and range, and
`eval_only: true` when split is `test`. Without the flag, `episodes.csv` is unchanged. Logging rules, so that
the output is directly usable by `train-world`:
- episodes go to `DIR/<split>/`, one scenario and exactly one controller per logging run (more than one
  controller with `--log-episodes` is refused, since each would repeat the layouts, E16);
- each episode file is written as soon as it is flown, and the manifest in a `finally` block;
- `--log-transitions N` stops the run once N transitions are logged; `--episodes` remains the cap.

**Range pre-scan.** Before a challenge range is registered, a script calls `challenge_layout` on every id of
the needed span (E3b). A range is used only if the whole span generates; otherwise its start moves to the next
fully generable span, and if none exists within 10 000 ids the phase stops and reports.

**D6, D7 collections.** Ranges in §5. Planner-flown sets use the baseline model. D7's `train-collision` is
`risky:0.6,<base>:0.2,yaw:0.2` per scenario, 50k each. `mpc-train` is 50k per scenario, at most 5 000 episodes
each. `val-mpc` and `test-mpc` are 10k per scenario, at most 1 000 episodes each (TL's 2 000 per set); a set
that hits its cap is kept as collected and its count reported. If V5 falls short, `val-mpc` or the
default-mix validation sets are extended, never with risky data. A 5-episode timing run per scenario precedes
every planner-flown collection, and its estimate is written to `results.md` before any run over an hour.

### 4.2 Stage W — world model

**W1 Platt calibration.** Checkpoint gains float keys `collision_a`, `collision_b`, `risk_threshold`; absent
keys mean `1, 0` and the `MPCConfig` value. They are stored as Python floats (NumPy scalars would break
`weights_only=True` loading, E13); a test reloads a calibrated checkpoint through `load_world_model`. One
helper replaces the three sigmoid sites (E14) and keeps the planner's existing NaN-to-1 handling.
- **Threshold precedence.** The planner uses the checkpoint's `risk_threshold` when the key is present, else
  `MPCConfig.risk_threshold`. `--uncalibrated` on `evaluate`/`demo` ignores all three keys (run C of E1). A
  test asserts that a calibrated checkpoint makes the planner compare against `sigmoid(a·logit(.85)+b)`.
- `dreamnav calibrate --world CKPT --data DIR... --output NEW` fits `(a, b)` by NLL on one-step predictions
  over the `val/` of the given directories; it refuses `a <= 0`, refuses to overwrite, and refuses any
  directory whose manifest `mix` contains `risky`.
- `eval-world` gains ECE (10 bins), a reliability diagram, multiple `--data`, `--max-windows 0` for all
  windows, and calibrated collision Brier and recall at horizons 1/5/10 (the core part of W3).

**Early stopping.** `train-world --patience N` (default off, behaviour unchanged) with `--epochs` as the cap.

**W2 (optional)** rollout 5 vs 10 on the existing mixed data, 3 seeds each, patience 8, cap 100.
**W3 (optional remainder)** per-horizon precision in `eval-world`.

**W4 ensemble.** `--world` takes several checkpoints.
- Each member keeps its own hidden state, rolls out on its own predictions and is scored exactly as today on
  its own rollout with its own calibrated risk. A candidate's score is the mean of the member scores.
- A candidate is valid only if valid under every member. Because that raises fallbacks with ensemble size,
  `episodes.csv` gains fallback counts by reason (no valid candidate, risk above threshold, non-finite
  observation) so E1 can tell them apart.
- Hover rule: mean over members of the calibrated first-step risk of the winning sequence, against an
  ensemble threshold. `calibrate --ensemble CKPT... --data DIR... --output FILE.json` computes it as TL
  prescribes: the value exceeded by the ensemble-mean one-step probability on `val-mpc` as often as 0.85 is
  exceeded by the members' uncalibrated probabilities (mean of the members' fractions). If that fraction is
  zero, the threshold is the mean of the members' thresholds. `--ensemble-config FILE.json` supplies it.
- `--disagreement-weight w` (default 0) subtracts `w ×` the across-member population standard deviation of
  predicted LiDAR ranges, averaged over rays and horizon. The term is skipped when `w == 0` or there is one
  member, so it can never introduce NaN.
- One checkpoint, identity calibration, `w = 0` must equal today's planner exactly; the golden must include
  at least one episode with a hover fallback.
- Latency for 1 and 3 members is measured; the 3-member p95 must be under the 100 ms step. If the member loop
  misses it, the rollout is vectorised; if it still misses, the phase stops at gate 2 before any ensemble flight.

**W5 retraining.** Configs as in TL (each about 400k; `mixed-200k` = phase 02 checkpoints, reference only),
3 seeds, patience 8, cap 100, validation = `--val-data` on the planner-like set. Shortlist rule as in TL,
written to `predictions.md` before training. Each run's `pos_weight` is recorded; the configs are comparable
on validation loss only if it is the same for all (it is clamped at 20 today, E12). A timing estimate from one
run precedes the batch. **Review gate 2.** Test sets are read once, after the shortlist.

**W5-L lead-time arm (rev 3, user change 1, 2026-11-27).** Evidence: the stage D replay of the baseline along
the flown actions of all 1150 challenge crash episodes in `mpc-train-challenge` and `val-mpc-challenge`
(numbers to be recorded in `results.md`): open-loop risk at the crash step has median 0.050 one step ahead
and is indistinguishable from non-crash windows from four steps ahead (AUC 0.89, 0.86, 0.70, 0.55, 0.50 at
1–5 steps, 0.45 at 10). Every crash episode has one positive label, on its final step, so the head was never
asked to warn early.
- **Target.** `collision within the next k steps`, k ∈ {5, 10}: for an episode whose collision flag is at step
  T, steps T−k+1 … T are positive; every step of a non-collision episode is negative. Computed at training
  time from the existing flags; no new data, no schema change. About k times more positives; `pos_weight` is
  recomputed for the new label and recorded.
- **Arm.** Added to the W5 configs on the same data, seeds, patience and cap as the config it is compared
  with, so the label is the only difference.
- **Open for the stage W plan (decided there, before training):** whether the lead-time output is a second
  head next to the one-step head or replaces it. The planner's hover rule, its risk accumulation over the
  horizon, W1 calibration and the W3 metrics all assume a per-step probability; a within-k probability
  summed or compounded over 10 steps counts the same event repeatedly, and the 0.85 threshold has no meaning
  for it until remapped.
- **Disclosed approximation.** The label depends on what the pilot did after the step, so it is the risk
  under the data's behaviour, not under the candidate plan the planner is scoring. It is reported as such.
- **Criterion V-L (rev 3, user change 2 and the user's answers of 2026-11-27; all values confirmed by the
  user).** Every threshold below, the required lead and the baseline numbers are written into
  `predictions.md` before any W5 training.
  - *Tool.* `scripts/lead_time.py`, the stage D replay made a tested script (it must reproduce the baseline
    numbers above). Data: `val-mpc-challenge` (180 episodes: 169 crash, 11 without a crash) for the main
    metric, `val-mpc-sparse` (109 episodes, no crash) for the false-alarm check and `val-challenge-v2`
    (141 episodes flown by the scripted pilots: 60 crash, 81 without) for the ungated transfer report.
    `test-mpc-*` is read once, after the shortlist, like every test set.
  - *Window.* For lead L, the model is conditioned on the real history up to L steps before a reference step
    and rolled out L steps along the logged actions with no real observations, as the planner does. A crash
    window has the collision step as its reference step.
  - *Score.* The maximum predicted risk over the rollout, read from the output the planner would use. At
    lead k the rollout is exactly k steps along the logged actions for crash and control windows alike: a
    maximum over a longer rollout is higher by construction, so a window that cannot supply k steps of
    history and k logged actions is dropped, never scored on a shorter or longer rollout. The same rule for
    every arm, so a one-step head and a within-k head are compared on ranks, never on raw probabilities
    (their scales mean different things).
  - *Main metric: challenge courses only, at L = 3, 5 and 10 steps before impact.* Crash windows are
    compared with challenge control windows, and the controls are reported in two groups, never merged into
    one AUC:
    - *no-crash controls*: every reference step of a challenge episode that did not crash. There are 11 such
      episodes in `val-mpc-challenge`, so the episode and window counts are printed next to every number
      computed from them.
    - *early controls*: reference steps of crash episodes more than 20 steps before impact.

    The stage D replay drew 153 of its 1,570 control windows from episodes without a crash, so its AUCs are
    in effect against early controls only. Reported per lead: `AUC_L` against each group, and `recall_L`,
    the fraction of crash windows whose score exceeds the alarm threshold. The alarm threshold is set per
    model and lead as the value that 5% of the challenge control windows exceed, both groups together, each
    window counted once, with the false-alarm rate it gives on each group printed.
  - *Required lead (replaces "primary lead L = 5").* A warning that arrives after the drone can no longer
    stop does not count. Typical speed `v90` is the 90th percentile of per-step speed (position difference ×
    10 Hz) over all steps of `mpc-train-challenge` and `val-mpc-challenge`. The stop is measured in the
    simulator on an `empty` course, once flying forward and once sideways: fly straight at `v90` until the
    speed is steady, command the zero action (the planner's hover fallback) and keep stepping until the
    drone is at rest. The braking count is the number of navigation steps from the first zero action to the
    first step at which the drone is within 5 cm of its final resting position; the stopping distance in
    metres is recorded for both directions. `B` is the larger of the two counts and the required lead is
    `B + 1`. The gated lead `L*` is the smallest of 3, 5, 10 that is ≥ `B + 1`; shorter leads are reported
    and not gated. If the required lead is more than 10, no warning inside the planner's 10-step horizon
    leaves room to stop: W5-L stops there and goes back to the user.
  - *Range-and-closing-speed rule (the simple comparison every arm must beat).* It uses only the real LiDAR
    at the step the window is conditioned on (k steps before the reference step) and the scan one step
    earlier: `r` is the minimum valid range, `c` the decrease of that minimum over the last step × 10 Hz,
    and the score is `−(r − c · k / 10)`, the negated range expected k steps ahead at the current closing
    speed. It is scored on the same windows as the models. (The user named the rule; this formula is
    Claude's reading of it and is open to correction before `predictions.md` is written.)
  - *Sparse courses: a separate false-alarm check, not part of the metric.* With the alarm threshold fixed
    on the challenge controls as above, the script reports how often it is exceeded on `val-mpc-sparse`: the
    fraction of windows, and the fraction of episodes with at least one alarm. An alarm makes the planner
    hover; the baseline succeeds on 760 of 761 logged sparse episodes, and a model that warns on challenge
    courses but times out on sparse ones is not an improvement. The baseline model's sparse alarm rate is
    measured under the same protocol (its own threshold from the challenge controls) and is the reference
    for the gate below. The real test is the sparse success rate in stage E.
  - *Transfer report on `val-challenge-v2` (ungated).* Nearly every `mpc-train-challenge` flight crashes at
    about 49 steps, so a head trained on "crash within k steps" could score well by learning where in the
    flight it is, without reading the LiDAR. `val-challenge-v2` is flown by other pilots with other episode
    lengths, so that cue does not carry over. The `L*` AUC is reported there for crash windows against its
    own early controls and no-crash controls (separately, with counts), for every arm, the baseline and the
    range rule.
  - *Why sparse windows are not pooled into the AUC.* Crashes are nearly all on challenge courses (1361 of
    1419 logged challenge episodes) and sparse flights nearly all succeed. A pooled AUC would reward a model
    for telling the two course types apart from LiDAR alone, with no ability to warn before a crash.
  - *Baseline.* All of the above for `runs/world-matrix/mixed/seed0/world.pt` under exactly this protocol is
    computed and written to `predictions.md` first (the stage D replay scored the crash step only, so its
    0.70 / 0.50 / 0.45 are indicative, not the baseline of record).
  - *Pass.* Over the arm's 3 seeds, at `L*`, all of:
    1. mean `AUC` against early controls ≥ 0.75 and mean `recall` ≥ 0.40;
    2. the arm beats its same-data one-step-label comparison on that AUC: paired episode bootstrap, 2000
       resamples, the 95% interval on the AUC difference excludes zero;
    3. the arm beats the range-and-closing-speed rule on that AUC, by the same bootstrap and level;
    4. the arm's alarm rate on `val-mpc-sparse` windows is no higher than the baseline's plus 1 percentage
       point, and never above 5%.

    The AUC against no-crash controls is reported with its counts and not gated (11 episodes cannot carry a
    gate).
  - *Guard against buying lead time with one-step accuracy.* `AUC_1` (same protocol, L = 1) may
    not fall more than 0.03 below the comparison arm's; a larger drop is reported as a failure of the arm.
  - *What it does not show.* Passing V-L means the model warns in time along flown actions; whether the
    planner then avoids the crash is measured only in stage E.

### 4.3 Stage E — closed loop

**E1** as in TL: step 1 on 50 val courses per scenario (runs A–D, at most 600 episodes), step 2 on 100 fresh
test courses per scenario (600 episodes), logged `eval_only`. Decision rules, all on the 100 pooled selection
courses, with one ordering throughout: higher success rate, then fewer collisions, then more waypoints reached.
1. Winner = best of the four (config, single or ensemble) cells of runs A and B; a full tie goes to the
   single model, then to the first config in the shortlist.
2. Run C flies the winner uncalibrated. Calibration is kept unless C is strictly better under the ordering.
3. Run D flies the winner's config as an ensemble at weight 0.5, with the calibration setting from rule 2.
   Weight 0.5 is used in step 2 only if D is strictly better than that config's run B cell. If rule 2 chose
   uncalibrated, D and B differ in calibration as well as weight; this is recorded with the result.
4. Step 2 flies the baseline, the winning config's seed 0, and its ensemble, with the settings from rules 2–3.

`scripts/nav_compare.py` reports Wilson intervals and exact McNemar tests on success, paired by course.
**E2** hand-off: `runs/world-v2/` (un-ignored in `.gitignore`), README commands, `results.md` section.

## 5. Layout ranges (to be copied into `seed-ranges.md` with exact ends after each collection)

Reserved, never flown or trained on here: test **2500000–2599999** (phase 03 matrix at 2500000–2500099) and
**2600000–2999999** (phase 03 pilots and smokes). Already used: train 0–1533, val 1000000–1000155,
test 2000000–2000157. PPO trained on random train ids, which does not concern world-model data.

Overlap is judged per (scenario, id): the existing sparse and challenge sets already share ids, and a layout id
means a different course in each scenario. Index starts differ between splits so that no two `collect` runs
share a noise seed. Challenge starts are nominal until the pre-scan (§4.1) confirms them.

| Set | Split | Index start (sparse / challenge) |
|---|---|---|
| `train-collision` | train | 100000 / 110000 |
| `mpc-train` | train | 120000 / 130000 |
| `train-recovery` (conditional) | train | — / 140000 |
| `val-sparse-v2`, `val-challenge-v2` | val | 300000 / 310000 |
| `val-mpc` | val | 320000 / 330000 |
| E1 selection courses (50) | val | 350000–350049, both scenarios |
| `test-sparse-v2`, `test-challenge-v2` | test | 400000 / 410000 |
| `test-mpc` | test | 420000 / 430000 |
| `test-collision` | test | 440000 / 445000 |
| E1 final courses (100) | test | 450000–450099, both scenarios |
| pilots, smokes, timing runs | train / val | 900000 onward / 950000 onward; never test |

## 6. Verification criteria and pre-registered predictions

Criteria (a task is not done until they hold, or the failure is reported at a gate):
- **V1** Default `collect` on sparse and on challenge is identical before and after D2–D3 under
  `scripts/compare_episodes.py` with the golden as its first argument (it iterates only that side's keys,
  E16b), plus an assertion that `scenario` is the only added key.
- **V2** `evaluate` without new flags gives the same outcome columns in `episodes.csv` before and after D5, W1
  and W4; `train-world` and `eval-world` without new flags pass `compare_training.py` / `compare_forecast.py`.
- **V3** On a 20k sample per scenario, with the base pilot's own numbers measured and reported first:
  - `risky` collided-episode fraction at least 0.6 (TL's "5× events per 10k" is kept as a reported number,
    not a criterion: an episode holds at most one event, E4, and the ratio is undefined for a base near 0);
  - at least 70% of `risky` collisions end more than 0.2 m from floor and ceiling, i.e. against an obstacle
    or wall and not from a dive;
  - `risky` `< 0.3 m` near-miss fraction at least twice the base pilot's and at least 0.02;
  - `yaw`: commanded `|yaw_rate| > 0.2` on at least 30% of steps (TL's bar; a correct pilot gives about 80%,
    so this only catches a broken one, and the measured value is reported).
  The three `risky` thresholds are this spec's own; if the base pilot's measured numbers make one of them
  meaningless, that is raised at gate 1 and not adjusted silently.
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
- Platt parameters are fitted on teacher-forced one-step logits, but the planner applies them to open-loop
  steps 2–10 too. Calibration shrinks the collision penalty and raises survival for a fixed weight, so the
  planner may become less cautious. The per-horizon calibrated metrics show how far the fit carries; run C
  tests the effect in flight, but only on a winner that was itself chosen under calibration.
- Schema 3 adds fields only. Nothing reads the manifest version, so "readers accept 1, 2, 3" is checked by
  loading one fixture of each, not by a version branch.

## 9. Guards

G1 `compare_episodes.py` golden for V1, captured to WSL `~/dreamnav-golden/p04/` before any code edit.
G2 `episodes.csv` outcome-column comparator (`scripts/compare_nav_episodes.py`) with a known-bad pair, golden
captured before any code edit. G3 `compare_training.py` and `compare_forecast.py` goldens. G4 leakage-guard
fixtures (V4). G5 a range check script that reads every manifest under `data/` and fails on any overlap, per
(scenario, id), between sets or with the reserved ranges; proven on a synthetic overlapping pair and required
to pass on today's `data/`. G6 `git check-ignore` confirms raw
episodes stay ignored and `runs/world-v2/**/world.pt` is tracked.

## 10. Draft live-smoke checklist (real WSL runs, outputs under `/tmp` unless stated)

Stage D: (1) `collect` 2k train-split transitions with each of `risky`, `yaw`, default, both scenarios, then
`data-stats` on each (`check-data` needs all three splits, so it is not used here); (2) `evaluate --controllers
mpc --split train --layout-offset 900000 --episodes 2 --log-episodes` on both scenarios, then `data-stats` and
a 1-epoch `train-world` on the logged directory with `--val-data` pointing at existing data; (3) `train-world`
1 epoch on existing data plus a train-only directory with `--val-data`; (4) `train-world` on a test-split log
must refuse; (4b) `collect` and `evaluate` at a reserved id must refuse.
Stage W: (5) `calibrate` the baseline on real validation data and `eval-world` before/after; (6) one MPC
episode per scenario with the calibrated checkpoint, and one with a 3-checkpoint ensemble, latency recorded.
Stage E: the E1 flights are the smoke; (7) one command from the E2 hand-off section run verbatim.

## 11. Process notes

- Plans are written for local Qwen as executor; `data/flights-*` and any new raw data are parked outside the
  mount before each delegation. Collections, training, calibration and flights run on Claude in WSL.
- One-line commits, no trailers. Nothing is pushed.
- Report figures: at most four (dataset statistics, reliability before/after, W5 skill and Brier, E1 outcomes).

## 12. Review fold-in (rev 1 → rev 2)

| Finding | Resolution |
|---|---|
| B1 `risky` would dive at the floor; V3 could not fail | Horizontal ring and horizontal flight only; V3 restated with absolute floors and a floor/ceiling check. |
| B2 `--log-episodes` could not produce the D6/D7 sets | `DIR/<split>/`, one controller, per-episode writes, manifest in `finally`, `--log-transitions`. |
| B3 a failing challenge id aborts a run | Range pre-scan; manifests written in `finally`. |
| S1 calibrated threshold never used | Precedence rule, `--uncalibrated`, test. |
| S2 ensemble threshold deviated from TL unrecorded | TL quantile rule restored; recorded in §3. |
| S3 mean-observation scoring is optimistic | Mean of member scores; recorded in §3. |
| S4 fallbacks grow with ensemble size | Fallback counts by reason. |
| S5 NaN from the disagreement term | Term skipped for `w == 0` or one member; population std. |
| S6 one-step fit used on steps 2–10 | Disclosed in §8; per-horizon calibrated metrics made core. |
| S7 range check fails on existing data | Overlap is per (scenario, id). |
| S8 smokes 1 and 2 could not pass | `check-data` dropped there; `--val-data` added; smoke ranges per split. |
| S9 `--val-data` checkpoint metadata undefined | Fields specified and tested. |
| S10 reservation guard on `collect` only | Shared helper, also in `evaluate`, with `--allow-reserved`. |
| S11 `risky` on challenge without replanning | `PathPilot.action` called every step; failure to rejoin accepted and reported. |
| S12 identical noise seeds across splits | Staggered starts in §5. |
| S13 noise handling of new pilots undefined | Defined in D3. |
| S14 E1 selection rule incomplete | Decision rules 1–4, with TL's tie-breaks. |
| Minor: E3, E16, E19 wording; schema test; `compare_episodes` direction; cap 0; NumPy floats; NaN-to-1 | Corrected in §2, D2, W1, V1. |
| Dropped TL items: 2 000-episode cap, V5 remedy, no Platt on risky data, `"legacy"`, timing estimates, 100 ms as a requirement | Restored in D1, D6/D7, W1, W4, W5. |
| Not verified by the review: the test count in E22; how often `challenge_layout` fails in the new ranges | The pre-scan measures the second; the first is re-counted at the stage D baseline run. |
