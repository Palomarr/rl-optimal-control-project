# Phase 03 — Navigation evaluation (spec, rev 2)

> **Status (2026-12-01).** Halted before execution; never run. Superseded by phase 04 (which built the evaluation harness) and phases 05–06. Kept for the record.

> **Phase 04 note (2026-11-26).** From phase 04 stage D on, `dreamnav evaluate` refuses layout ids
> 2500000–2999999 (this phase's reserved test layouts) unless `--allow-reserved` is passed
> (`allow_reserved=True` from Python). Without it the command exits 2 with `... reserved ... Pass
> --allow-reserved`: that is the guard, not a broken run. Every command in this document that flies
> `--layout-offset 500000` or `600000` on the test split (the matrix runner, the pilots, the T1 smoke and
> known-bads, the dry run) and every test that calls `evaluate(..., layout_offset=6xx_xxx)` needs the flag
> or the argument. Phase 04 also implements `--layout-offset` itself (its plan, T5), so T1 here is to be
> re-scoped when this plan is revised after phase 04.

Branch `phase/navigation-evaluation` off `main` @ `7b323e3`. Date 2026-11-26.
Rev 2 folds in the adversarial review (6 blockers, 12 should-fix, 7 nits); see §10.

## 1. Goal

Phase 02 measured what each training set buys in open-loop forecast skill. This phase measures what it
buys in closed-loop flight: run the unchanged CEM planner with each of the fifteen phase 02 checkpoints
and the shipped model on the same fresh sparse and challenge courses, and report success, waypoints
reached, collisions and timeouts with intervals. No model is trained, tuned or selected here.

## 2. Evidence (opened or measured this session)

| # | Fact | Source |
|---|------|--------|
| E1 | `evaluate` takes `--scenario {empty,sparse,dense,challenge}`, `--split {val,test}` (default `test`), `--episodes 30`, `--seed 0`, `--controllers` (choices `guided hover mpc ppo`, default `mpc ppo`), one `--world`, one `--ppo`, `--output runs/evaluation`. `cli.py:114` calls `evaluate()` positionally. | `dreamnav/cli.py` `_main`, `environment_args`, `planner_args` (:11-21, :64-73, :114) |
| E2 | Episode `k` flies layout `layout_seed(split, seed + k)`; the same `seed` also seeds the planner and reaches nothing else. `SPLIT_OFFSET` is train 0, val 1 000 000, test 2 000 000; the index must be below 1 000 000. | `dreamnav/evaluate.py:143-146`, `dreamnav/config.py:5-11` |
| E3 | Dataset episodes use `layout_seed(split, 0 + episode)`. Test layouts used by phase 02 forecast scoring are 2000000–2000136 (D-base), 2000000–2000126 (D-challenge), 2000000–2000157 (`data/flights`). Val layouts, on which every checkpoint was selected, start at 1000000 and number at most 156. PPO trained on train-split ids only. | `dreamnav/data.py::collect` (:97), nine `data/*/{train,val,test}/manifest.json`, `dreamnav/train.py:128-134, :170-176` |
| E4 | `evaluate` with default split and seed therefore replays the phase 02 test courses, and it has no overlap check against `train_layout_ids` / `val_layout_ids` (`evaluate_world` has one). | `dreamnav/evaluate.py:146`, `:220-224` |
| E5 | A course is a pure function of scenario and layout id. There is no sensor noise, wind or moving obstacle; PPO acts deterministically. | `dreamnav/env.py:77-78, :156-165`, `dreamnav/layouts.py:120`, `dreamnav/evaluate.py:70` |
| E6 | The planner's generator is seeded once per `CEMPlanner` and not reseeded on `reset()`; `evaluate` reuses one controller across episodes. Episode `k`'s samples depend on the steps flown in episodes `0..k-1`. | `dreamnav/planner.py:14, :17-22`, `dreamnav/evaluate.py:143-146` |
| E7 | `MPCConfig` defaults: horizon 10, candidates 128, elites 16, iterations 4, discount 0.99, `min_std` 0.08, `risk_threshold` 0.85. Only the first four are CLI-exposed. | `dreamnav/config.py:48-56`, `dreamnav/cli.py:98` |
| E8 | The world model is the planner's only forward model. Per-step reward is `5·progress − 20·risk − 0.03·smoothness − 0.1·clearance − 0.01` plus a goal bonus of 5 on predicted arrival, discounted and weighted by predicted survival; `risk = sigmoid(collision logit)`; progress is the decrease in predicted goal distance over a 1 s horizon. If no candidate is plausible, or the winner's first-step risk exceeds 0.85, the planner hovers and counts a fallback. | `dreamnav/planner.py::CEMPlanner._rollout` (:36-72), `act` (:105-109) |
| E9 | An episode ends on collision (contact or out of bounds), on reaching all three goals within 0.3 m, or at `max_steps` 600 (60 s at 10 Hz). Success, collision and timeout are mutually exclusive and exhaustive. | `dreamnav/env.py:179-212`, `dreamnav/config.py:16-18, :26` |
| E10 | `episodes.csv` has one row per episode: `controller, layout_id, success, collision, timeout, waypoints_reached, path_length_m, duration_s, return, latency_mean_ms, latency_p95_ms, deadline_miss_fraction, fallbacks, training_transitions`. All rows are written at the end of the run, with CRLF line ends; `.gitattributes` checks `*.csv` out as LF. `summary.json` records no checkpoint path or hash. | `dreamnav/evaluate.py:122-129, :158-178`, `.gitattributes` |
| E11 | `.gitignore` ignores `runs/*` and re-includes `world`, `world-matrix`, `ppo`, `evaluation`, `forecasts`, `validation`, `forecasts-val`, `demo`, `demo-mpc`, `demo-ppo`. A negation for a file under a still-ignored `runs/navigation/` has no effect. | `.gitignore:12-24`, `git check-ignore -v` |
| E12 | Fifteen checkpoints exist at `runs/world-matrix/{base,base-half,challenge,challenge-half,mixed}/seed{0,1,2}/world.pt`, plus `runs/world/world.pt`. Normalisation statistics travel in the state dict; the architecture is fixed in code. Matrix checkpoints store their training `seed`. | directory listing, `dreamnav/model.py:9-17, :39-44`, `dreamnav/train.py:130-134` |
| E13 | `runs/ppo` holds a PPO policy trained on sparse courses only (200 704 timesteps, seed 0), with `training.json` and `vecnormalize.pkl` beside the zip. The loader ignores scenario, so it runs on challenge courses. | `runs/ppo/training.json`, `dreamnav/evaluate.py:25-29, :44-57` |
| E14 | On sparse test layouts 2000000–2000029 the shipped MPC, PPO and scripted guidance each succeeded 30/30. MPC mean latency was 12.4 ms and mean successful flight 8.8 s. | `runs/evaluation/summary.json` |
| E15 | Ten-step LiDAR skill, seed mean. D-base test: base 0.197, base-half 0.175, mixed 0.150, challenge 0.006, challenge-half −0.007, shipped 0.185. D-challenge test: challenge 0.253, challenge-half 0.237, mixed 0.232, base 0.031, base-half 0.022, shipped 0.026. `matrix.json` `cells` holds one row per `(config, seed, test, horizon)` with field `skill`, including `config == "shipped"`, `seed == 0`. On each test set the 16 values fall into two clusters. | `docs/phases/02-world-model-training/results.md:85-105`, `matrix.json` |
| E16 | Phase 02 smokes: `mixed/seed0` MPC crashed at 1.8 s on challenge layout 2000000 (one episode); `base/seed0` went 5/5 on sparse val. | `docs/phases/02-world-model-training/results.md:214-215` |
| E17 | Latency timing wraps `controller.act` only; the recurrent state update is outside it. The deadline is 100 ms. | `dreamnav/evaluate.py:96-98, :110, :127` |
| E18 | No test covers `evaluate()`, `run_episode` or `Controller`. The suite is run as `$PY -m pytest -q` in WSL; phase 02 recorded 104 passing (not rerun this session). No lint or typecheck is configured. | `tests/`, phase 02 `results.md:209`, `pyproject.toml` |
| E19 | No bootstrap, binomial interval, paired-comparison code or `episodes.csv` comparator exists (`scripts/compare_episodes.py` compares dataset `.npz` files). `scripts/world_matrix.py` has a tested run-tree walker that skips `_`-prefixed directories; `scripts/eval_world_matrix.sh` has the refuse-to-overwrite, parallel-jobs launcher pattern. | `scripts/`, `tests/test_world_matrix.py` |
| E20 | On 100 challenge val layouts, noise-free scripted guidance (`guided`) completed 15, collided on 7 and timed out on 78; it completed 16 of 78 gate legs. The A* `PathPilot` that generated D-challenge completed 97. `scripts/pilot_eval.py` derives leg kind from `challenge_layout(id)["leg_kinds"]` and `waypoints_reached`, and has no layout offset argument. | `docs/phases/01-data-generation/pilot_eval_after.json`, `scripts/pilot_eval.py:38-51` |
| E21 | Layouts 2500000–2500099 all generate in both scenarios (challenge solvable, sparse with all 6 obstacles); the challenge set has 111 gate, 110 blocker and 79 open legs. The WSL host has 24 cores and 45 GB. | reviewer's read-only generation, to be repeated as preflight (§3.1 item 3) |

## 3. Scope

### 3.1 Code changes

1. **`evaluate(..., split="test", layout_offset=0)`**, new keyword appended last, exposed as
   `--layout-offset N`. Episode `k` flies `layout_seed(split, layout_offset + seed + k)`. `Controller` still
   receives `seed`, never `seed + layout_offset`. Before the episode loop, `layout_seed(split,
   layout_offset + seed + episodes - 1)` is called so that an out-of-range index fails before any flight.
   `summary.json` gains `layout_offset`, `seed`, `world` (path as given, or null) and `world_sha256`
   (hex digest of the checkpoint file, or null); `layout_seed_start` reports the first layout flown.
2. **`scripts/compare_nav_episodes.py A B`**: parses two `episodes.csv` files and exits non-zero unless
   they have the same rows in the same order with exact string equality on every column except
   `latency_mean_ms`, `latency_p95_ms` and `deadline_miss_fraction`. Line ends are ignored.
3. **`scripts/run_nav_matrix.sh [--resume] [--jobs N]`** (default 12 jobs):
   - preflight: generate all 100 layouts of both scenarios without physics and fail on any error;
   - exports `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`;
   - launches the cells of §3.2 as separate `evaluate` processes into `runs/navigation/`, each with its
     output in an ignored `eval.log` in the cell directory;
   - refuses to start if any target `summary.json` exists, unless `--resume`, which skips finished cells;
   - waits for all cells, lists every cell that exited non-zero, and exits non-zero if any did.
4. **`scripts/pilot_eval.py --offset N`** (default 0): layouts become `layout_seed(split, offset + index)`;
   the output records `offset`.
5. **`.gitignore`**, these literal lines after the existing `runs/` block:
   ```
   !runs/navigation/
   runs/navigation/**
   !runs/navigation/**/
   !runs/navigation/**/summary.json
   !runs/navigation/**/episodes.csv
   !runs/navigation/pilot.json
   ```
6. **`scripts/nav_matrix.py --root runs/navigation --episodes 100 --output docs/phases/03-navigation-evaluation`**:
   walks the tree (skipping `_`-prefixed directories), runs guards G1 and G4, joins phase 02 `matrix.json`,
   computes §3.3, writes `matrix.json` and the figures, and evaluates §6.
7. **Tests**:
   - offset decoupling, MPC controller on `runs/world/world.pt`, 2 sparse episodes each: `(seed=0,
     layout_offset=N)` and `(seed=1, layout_offset=N-1)` give identical `layout_id` columns and differ in
     at least one of `return`, `path_length_m`; `(seed=0, layout_offset=0)` equals a golden captured at
     `7b323e3` under `compare_nav_episodes.py`;
   - `summary.json` new fields, including a `world_sha256` equal to `hashlib.sha256` of the file;
   - the comparator, interval, bootstrap and Spearman functions against hand-computed cases;
   - the aggregator and guards against synthetic trees (§7).

### 3.2 Evaluation matrix

Courses: test split, `--layout-offset 500000`, `--seed 0`, `--episodes 100`: layouts 2500000–2500099 in
each scenario. No dataset holds them (E3), so they were not used for training, checkpoint selection,
PPO training or forecast scoring. The episode count is fixed; there is no reduction rule.
Pilots and smokes that run before the matrix use `--layout-offset 600000` and never fly these courses.

| Cell | Controller | Scenarios | Processes | Episodes |
|---|---|---|---|---|
| `<config>/seed<k>/<scenario>/` | `mpc`, 15 matrix checkpoints | sparse, challenge | 30 | 3000 |
| `shipped/<scenario>/` | `mpc`, `runs/world/world.pt` | sparse, challenge | 2 | 200 |
| `reference/<scenario>/` | `guided`, `ppo` (`runs/ppo/ppo.zip`) | sparse, challenge | 2 | 400 |
| `pilot.json` | A* `PathPilot` via `pilot_eval.py --split test --offset 500000` | challenge | 1 | 100 |
| `_latency/<scenario>/` | `mpc`, `base/seed0`, run alone after the matrix | sparse, challenge | 2 | 200 |

Planner and environment settings are the defaults (E7, E9; waypoints 3). Cost bound: 3200 MPC episodes of
at most 600 steps; at 20–40 ms per step that is at most 11–21 CPU-hours, under 2 hours on 12 jobs, and
far less if sparse flights succeed in about 90 steps (E14). Smoke 2 measures ms per step for the record.

### 3.3 Statistics

Outcomes per episode: `success` (0/1) and `waypoints_reached` (0–3). On challenge courses both are
primary; waypoints reached is expected to be the more informative (§5, floor).

- **Per cell**: success, collision and timeout rates with 95% Wilson intervals (n = 100); mean waypoints;
  mean fallbacks per episode; fraction of episodes with any fallback; mean duration and path length over
  successes. Collision rate is always shown beside timeout rate and fallbacks.
- **Per config**: for each course, the config's score is the mean of the outcome over its seeds (three, or
  one for shipped), joined on `layout_id`. The config value is the mean over courses; its 95% interval is
  the course bootstrap below. Per-seed range is shown beside it. No Wilson interval on pooled episodes.
- **Config difference** A − B: per-course score differences `d` (length n = 100).
  `idx = np.random.default_rng(0).integers(0, n, size=(10000, n))`, a fresh generator per comparison;
  interval `np.percentile(d[idx].mean(axis=1), [2.5, 97.5])`.
- **Leg kinds** (challenge): for each episode, legs `0..waypoints_reached` were attempted and legs below
  `waypoints_reached` completed, with kinds from `challenge_layout(layout_id)["leg_kinds"]`
  (as `scripts/pilot_eval.py`). Completion per kind and config is reported descriptively.
- **Skill versus navigation**: per scenario, across the 16 checkpoints, Spearman correlation computed as
  Pearson on average ranks, between ten-step LiDAR skill and mean waypoints reached. Join:
  scenario `sparse` → `cells` rows with `test == "base"`, `challenge` → `test == "challenge"`,
  `horizon == 10`, key `(config, seed)`, shipped as `("shipped", 0)`. If either vector is constant the
  correlation is "not evaluable". Also reported: the same correlation within each skill cluster.
- **Latency**: from the `_latency` cells only.

### 3.4 Report

`docs/phases/03-navigation-evaluation/results.md` with at most four figures:
1. success and mean waypoints by config and scenario, with course-bootstrap intervals and reference rows;
2. challenge outcome breakdown by config (success / collision / timeout) with leg-kind completion;
3. skill versus mean waypoints, both scenarios;
4. one challenge course flown by `base/seed0` and `challenge/seed0`: the lowest `layout_id` where the
   first fails and the second succeeds, else 2500000. Geometry from `challenge_layout(id)`, paths from the
   local untracked `trajectories.npz`.

## 4. Set-aside ledger

| Item | Why not now |
|---|---|
| Retraining any world model, the 400k mixed config | This phase evaluates the phase 02 matrix as it stands. |
| Tuning `risk_threshold`, cost weights, horizon or CEM settings | Candidate 2 from phase 02. Tuning on these courses would spend them. |
| Giving the planner a route (A* subgoals) so it can pass gates | A planner change. If the floor of §5 materialises, this is the leading next-phase candidate. |
| Collision-head recalibration | The Q5 failure is carried into this phase as a possible explanation, not fixed. |
| PPO retraining, a challenge-trained PPO | PPO is a reference row only. |
| Reseeding the planner per episode | Changes default behaviour and the tracked `runs/evaluation` numbers. Disclosed in §5. |
| New `episodes.csv` columns (minimum clearance, collision position) | Not needed for the predictions; leg kind is derived without them. |
| Including the state update in latency timing | Would shift every recorded latency. Disclosed in §5. |
| Fixing `first_course.json` for challenge courses | Not read by this phase. |
| `dense` and `empty` scenarios, the `hover` controller | No model was trained or scored on them; hover carries no prediction. |
| Layout-overlap check inside `evaluate` | Guard G1 covers this phase's runs. |

## 5. Disclosed narrowings

- **Challenge floor.** The planner optimises goal-distance progress over a 1 s horizon (E8) and has no
  route. Scripted guidance, equally local, completed 15% of challenge courses and 21% of gate legs (E20),
  and about 88% of the evaluation courses contain a gate (E21). Full-course success may be near zero for
  every model. Waypoints reached and leg-kind completion are there to keep the comparison informative;
  if those are also flat, the finding is that the planner, not the model, limits challenge flight.
- **Sparse ceiling.** If every config is at or near 100% (E14), the sparse comparison shows absence of a
  large regression and nothing finer.
- **Resolution.** With 100 paired courses the success-rate difference detectable at 80% power is roughly
  12–20 points (14–20 against the single shipped checkpoint). A bootstrap interval can exclude zero on as
  few as four discordant courses, so each sign result is reported with its point estimate, and a
  difference under 10 points is described as small whatever its interval.
- One planner seed. The three training seeds are the only replication within a config.
- Pairing is on courses only. After episode 0 the planner's random stream depends on the steps that
  checkpoint has flown (E6), so runs do not share random numbers, and a course flown alone could give a
  different outcome. A whole cell rerun is reproducible.
- The course bootstrap treats the checkpoints as fixed. Conclusions are about these checkpoints, not the
  training recipe in general. The 16 checkpoints are six recipes, not 16 independent points.
- PPO was trained on sparse courses only; its challenge row is a floor reference. Scripted guidance is a
  weak reference on challenge courses; A* `PathPilot` is the attainable ceiling and the data source.
- Latency is measured on one checkpoint per scenario and excludes the state update (E17).
- The shipped model was trained on a dataset whose episodes no longer exist (`data/flights`, manifests only).
- Ten intervals are tested at 95% each (P1 and P2 on two outcomes; P5 on two outcomes for two configs; P3; P4) with no multiplicity correction.

## 6. Pre-registered predictions

Config values and intervals are the course bootstrap of §3.3. "(a)" is success, "(b)" waypoints reached;
each part is judged and reported separately.

| ID | Prediction | Falsified if |
|---|---|---|
| P1a, P1b | On challenge courses, `challenge` does better than `base`. | Interval for `challenge − base` has lower bound ≤ 0. |
| P2a, P2b | On challenge courses, `mixed` does better than `base`. | Interval for `mixed − base` has lower bound ≤ 0. |
| P3 | On sparse courses, `mixed` success is not worse than `base` by 10 points or more. | Interval for `mixed − base` has lower bound < −0.10. |
| P4 | On sparse courses, `challenge` succeeds less often than `base`. | Interval for `challenge − base` has upper bound ≥ 0. |
| P5a, P5b | On challenge courses, `challenge` and `mixed` each do better than the shipped model. | Either interval has lower bound ≤ 0. |
| P6 | Forecast skill ranks navigation: Spearman (§3.3) ≥ 0.5 in each scenario. Judged per scenario. | The correlation is below 0.5. Not evaluable if either vector is constant. |
| P7 | On challenge courses, most failed episodes are collisions, for each of `base`, `challenge`, `mixed` and shipped. | Any of the four has collisions below half of its failed episodes, pooled over seeds. A config with fewer than 10 failures is not evaluable; if all four are, P7 is not evaluable. |
| P8 | Sparse-trained PPO succeeds on fewer than 10% of challenge courses. | PPO challenge success rate ≥ 0.10. |

P6 on challenge is largely implied by P1: the skill values form two clusters (E15), and any outcome that
separates base-trained from challenge-trained checkpoints gives a correlation above 0.5. The within-cluster
correlations are reported to show whether skill ranks anything beyond that split.
`base-half` and `challenge-half` are reported descriptively, with no prediction.

## 7. Guards

Each guard is proven on a known-good and a known-bad fixture before it is trusted.

- **G1 course integrity.** For every cell and controller, the `layout_id` column equals
  `list(range(2500000, 2500000 + N))` exactly. Known-bad: synthetic trees with a run at offset 0, a
  missing row, a duplicated id, and a permuted order.
- **G2 default behaviour.** Golden captured at `7b323e3` before any edit:
  `evaluate --controllers mpc --world runs/world/world.pt --episodes 10 --output /tmp/nav-golden`.
  The same command after change 1 passes `compare_nav_episodes.py` against it. Known-bad: the pair
  `(seed 0, offset N)` / `(seed 1, offset N−1)`, which has equal `layout_id` columns and must fail.
- **G3 tracked evidence.** After the full matrix, `git status --porcelain -- runs data ':!runs/navigation'`
  is empty. Known-bad: shown to report a touched file in a scratch clone.
- **G4 completeness and identity.** Exactly 30 matrix cells, 2 shipped and 2 reference cells. For each:
  `split == "test"`, `layout_offset == 500000`, `seed == 0`, `layout_seed_start == 2500000`,
  `env_config.scenario` equals the directory name, `max_steps == 600`, `waypoints == 3`, `mpc_config`
  equals E7, episodes per controller equal N, controller set `{mpc}` or `{guided, ppo}`. Each MPC cell's
  `world_sha256` equals the digest of the checkpoint its directory names, and the 16 digests per scenario
  are distinct. Known-bad: synthetic trees missing a cell, with `horizon` 12, with the wrong scenario in a
  directory, and with two seed directories sharing a digest.
- **G5 ignore rules.** `git check-ignore -q` fails for `runs/navigation/base/seed0/sparse/summary.json`,
  `.../episodes.csv` and `runs/navigation/pilot.json`, and succeeds for `.../trajectories.npz`,
  `.../comparison.png` and `.../eval.log`.

## 8. Draft live-smoke checklist

1. `evaluate --layout-offset 600000 --episodes 2` on `base/seed0`, both scenarios, `/tmp` output:
   `layout_id` values are 2600000 and 2600001; `summary.json` records offset, seed, world and digest.
2. Timing: 5 episodes per scenario for `base/seed0` and `challenge/seed0` at offset 600000, sequential.
   Record ms per step.
3. G2 on the real environment, including its known-bad.
4. Full matrix through `scripts/run_nav_matrix.sh`; all 34 cells exit zero; `pilot.json` written; G3 and G5 clean.
5. Rerun `mixed/seed1` challenge alone to `/tmp`; `compare_nav_episodes.py` passes against the matrix copy.
6. `--resume` after deleting one cell reruns exactly that cell.
7. The two `_latency` cells, run alone.
8. `scripts/nav_matrix.py` on the real tree: G1 and G4 pass; `matrix.json`, the figures and the P1–P8 table
   are produced.

## 9. Process notes

- All runs in WSL Ubuntu, `~/venvs/dreamnav/bin/python`, launched from a script file via PowerShell.
- Every exploratory `evaluate`, `demo` or `eval-world` call passes `--output /tmp/...`.
- Qwen executes the plan's implementation tasks; `data/flights-*` and mutable run directories are parked
  outside the mount first. Matrix runs, known-bad proofs and smokes stay on Claude.
- The README gains the `--layout-offset` flag in the handoff update.
- One-line commits, no trailers. Nothing is pushed.

## 10. Review fold-in (rev 1 → rev 2)

| Finding | Change |
|---|---|
| B1 challenge success likely floored by the planner | Waypoints reached made co-primary (P1b, P2b, P5b); leg-kind completion added; floor narrowing in §5; E20, E21 added; route-following planner added to the ledger. |
| B2 P6 ill-defined and partly implied by P1 | Average-rank Spearman on mean waypoints, literal join, "not evaluable" on constant input, judged per scenario, overlap with P1 stated, within-cluster values reported. |
| B3 `.gitignore` negation was a no-op | Literal lines given; guard G5 added. |
| B4 E11 incomplete, G3 too narrow | E11 corrected; G3 covers `runs` and `data`. |
| B5 no record of which checkpoint a cell flew | `world`, `world_sha256`, `seed` in `summary.json`; G4 checks digests. |
| B6 change 1 test admitted a wrong diff; no CSV comparator | `compare_nav_episodes.py` in scope; MPC decoupling test and golden command stated; signature named. |
| S1 episode-count drop rule | Deleted; N fixed at 100; aggregator takes `--episodes`. |
| S2 pilots flew evaluation courses | Pilots and smokes use offset 600000. |
| S3 pooled Wilson interval anti-conservative | Wilson per cell only; config intervals by course bootstrap. |
| S4 no minimum effect | Resolution narrowing in §5 with the 10-point reading. |
| S5 P7 scope | Four configs named; evaluability rule stated. |
| S6 no upper reference on challenge | A* `PathPilot` row via `pilot_eval.py --offset`. |
| S7 figure 4 selection | Rule pre-registered; source stated. |
| S8 latency output location | `runs/navigation/_latency/`, skipped by the walker. |
| S9 launcher failure modes | Preflight, range check, thread variables, per-cell logs, exit status. |
| S10, S11 G4 and G1 too weak | Both tightened. |
| S12 bootstrap not literal | Generator, shapes and percentile call given. |
| N1–N7 | Pairing wording, E1, E8, E18 corrected; `hover` dropped; multiplicity count updated; README noted. |
