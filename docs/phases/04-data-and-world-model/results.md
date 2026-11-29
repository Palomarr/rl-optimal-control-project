# Phase 04 results

## Name mapping

From the spec (§3), task-list names that differ from the code:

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

From the stage D plan (mapping decisions approved with it):

| Spec says | Plan does | Why |
|---|---|---|
| `risky` uses "the horizontal LiDAR ring" (§4.1 D3; E3 says the LiDAR has a horizontal ring) | The two **±15° rings**, ray indices 8–23 | `env.lidar_directions` has elevations −45, −15, 15, 45 only; there is no 0° ring. The ±45° rings (0–7, 24–31) are still excluded. |
| `data_sources` "gains a separate `val` list" | New sibling key `val_sources` in the checkpoint and in `training.json`, present only with `--val-data` | `data_sources` is a list of per-directory records pinned by `tests/test_train_sources.py`. |
| Manifest `mix` holds "index range" | `mix.layout_ranges`: a list of inclusive `[first_id, last_id]` pairs of full layout ids | A merged set is not one contiguous range, and G5 needs the ranges from manifests alone. |
| G5 "required to pass on today's `data/`" | `check_ranges.py --retired data/flights` | `data/flights` (schema 1, raw data deleted, manifests only) and `data/flights-local` are both sparse from index 0. Rev 4: a retired directory keeps its ranges in the overlap check (tolerated only against pre-schema-3 sets), must keep its manifests, and must hold no episode files. |
| `eval_only` on `collect` | `collect(..., eval_only=False)` and `--eval-only`; the manifest value is `eval_only or split == "test"` (rev 2; rev 1 never set it automatically) | Same rule as `EpisodeLog`, so no T7 test-split manifest says `false`. The flag is for a train- or val-split set that must never be trained or validated on. |
| "aborted run leaves a readable directory" | Every schema-3 manifest carries `complete` (bool): the run finished writing without an exception. It does **not** mean the transition target was reached; a planner-flown set that stops at its episode cap is `complete: true` and its shortfall is `requested_transitions - transitions`. `merge_episodes.py` and `train-world` refuse `complete: false` (rev 3). | So an aborted set cannot be mistaken for, merged into or trained as a finished one. |
| (nothing) | `merge_episodes.py` refuses sources whose `mix.pilots` differ | A merged manifest has one `mix.pilots`; T7 only merges workers and top-ups of the same mix. Exceeds the spec. Different mixes are combined by multi-directory training (`--data A B`, `--val-data V1 V2 V3`; one flag with several directories, since a repeated `--data` keeps only the last), never by merging. Pre-schema-3 sets (`flights-local`, `flights-challenge`: no `mix` key) are refused by merge and stay separate directories. |
| §5 lists the E1 courses (val 350000–350049, test 450000–450099) as ranges of this phase | `data/planned-ranges.json`, read by `check_ranges.py` without a flag (rev 5): a set of a listed scenario entering a planned range is problem 7 | Those ranges have no manifest until stage E, so G5 could not see them, and `test-collision` (challenge) ends at 449999 with a top-up rule. Exceeds the spec. |

## Baseline datasets

`dreamnav data-stats` (commit `Add data-stats`) on the six existing split directories, 2026-11-26. `episodes`, `transitions`, `collision_episodes`, `success_episodes` and `timeout_episodes` of `all` equal the manifest values in all six.

### `data/flights-local/train`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 1529 | 200068 | 1015 | 503 | 11 | 25.141 | 0.032 | 0.067 | 0.024 | 0.187 | 0.539 | 0.155 | 0/0 |
| pilot=guided | 1015 | 143307 | 1015 | 0 | 0 | 0.000 | — | 0.011 | 0.000 | 0.000 | 0.511 | 0.001 | 0/0 |
| pilot=random | 514 | 56761 | 0 | 503 | 11 | 88.617 | 0.032 | 0.206 | 0.085 | 0.659 | 0.609 | 0.541 | 0/0 |
| scenario=sparse | 1529 | 200068 | 1015 | 503 | 11 | 25.141 | 0.032 | 0.067 | 0.024 | 0.187 | 0.539 | 0.155 | 0/0 |

### `data/flights-local/val`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 156 | 20007 | 106 | 50 | 0 | 24.991 | 0.020 | 0.069 | 0.025 | 0.167 | 0.538 | 0.140 | 0/0 |
| pilot=guided | 106 | 15011 | 106 | 0 | 0 | 0.000 | — | 0.013 | 0.000 | 0.000 | 0.509 | 0.001 | 0/0 |
| pilot=random | 50 | 4996 | 0 | 50 | 0 | 100.080 | 0.020 | 0.237 | 0.098 | 0.668 | 0.622 | 0.555 | 0/0 |
| scenario=sparse | 156 | 20007 | 106 | 50 | 0 | 24.991 | 0.020 | 0.069 | 0.025 | 0.167 | 0.538 | 0.140 | 0/0 |

### `data/flights-local/test`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 137 | 20128 | 87 | 45 | 5 | 22.357 | 0.044 | 0.078 | 0.027 | 0.268 | 0.561 | 0.207 | 0/0 |
| pilot=guided | 87 | 12122 | 87 | 0 | 0 | 0.000 | — | 0.015 | 0.000 | 0.000 | 0.518 | 0.001 | 0/0 |
| pilot=random | 50 | 8006 | 0 | 45 | 5 | 56.208 | 0.044 | 0.172 | 0.068 | 0.673 | 0.627 | 0.518 | 0/0 |
| scenario=sparse | 137 | 20128 | 87 | 45 | 5 | 22.357 | 0.044 | 0.078 | 0.027 | 0.268 | 0.561 | 0.207 | 0/0 |

### `data/flights-challenge/train`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 1326 | 200196 | 847 | 479 | 0 | 23.927 | 0.006 | 0.285 | 0.029 | 0.092 | 0.548 | 0.147 | 1021/1546 |
| pilot=astar | 874 | 172243 | 847 | 27 | 0 | 1.568 | 0.000 | 0.271 | 0.009 | 0.000 | 0.540 | 0.083 | 1012/1029 |
| pilot=random | 452 | 27953 | 0 | 452 | 0 | 161.700 | 0.007 | 0.368 | 0.154 | 0.657 | 0.597 | 0.540 | 9/517 |
| scenario=challenge | 1326 | 200196 | 847 | 479 | 0 | 23.927 | 0.006 | 0.285 | 0.029 | 0.092 | 0.548 | 0.147 | 1021/1546 |

### `data/flights-challenge/val`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 133 | 20128 | 88 | 45 | 0 | 22.357 | 0.022 | 0.293 | 0.025 | 0.073 | 0.546 | 0.131 | 110/156 |
| pilot=astar | 90 | 17912 | 88 | 2 | 0 | 1.117 | 0.000 | 0.287 | 0.009 | 0.000 | 0.541 | 0.083 | 108/108 |
| pilot=random | 43 | 2216 | 0 | 43 | 0 | 194.043 | 0.023 | 0.341 | 0.157 | 0.666 | 0.586 | 0.522 | 2/48 |
| scenario=challenge | 133 | 20128 | 88 | 45 | 0 | 22.357 | 0.022 | 0.293 | 0.025 | 0.073 | 0.546 | 0.131 | 110/156 |

### `data/flights-challenge/test`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 127 | 20013 | 88 | 39 | 0 | 19.487 | 0.000 | 0.293 | 0.026 | 0.096 | 0.547 | 0.146 | 94/143 |
| pilot=astar | 88 | 17296 | 88 | 0 | 0 | 0.000 | — | 0.282 | 0.008 | 0.000 | 0.538 | 0.084 | 93/93 |
| pilot=random | 39 | 2717 | 0 | 39 | 0 | 143.541 | 0.000 | 0.363 | 0.141 | 0.710 | 0.603 | 0.541 | 1/50 |
| scenario=challenge | 127 | 20013 | 88 | 39 | 0 | 19.487 | 0.000 | 0.293 | 0.026 | 0.096 | 0.547 | 0.146 | 94/143 |
## Review gate 1 (T1 acceptance 4)

The base pilot is the scripted pilot `risky` and `yaw` will wrap: `guided` on sparse, `astar` on challenge.
Numbers are from the train splits above (val and test agree to the precision shown unless noted).

**(a) Base pilots against the V3 thresholds.**

| Scenario | Base pilot | Collided episodes | Floor/ceiling fraction of its collisions | `< 0.3 m` step fraction |
|---|---|---|---|---|
| sparse | `guided` | 0 / 1015 (0.000) | — (no collisions) | 0.00001 (val 0.00013, test 0.00008) |
| challenge | `astar` | 27 / 874 (0.031) | 0.000 (0 of 27) | 0.0091 (val 0.0089, test 0.0084) |

- `risky` collided fraction ≥ 0.6: meaningful in both scenarios (base 0.000 and 0.031).
- ≥ 70% of `risky` collisions more than 0.2 m from floor and ceiling: meaningful. The only collisions in
  today's data that end at the floor or ceiling are the random pilot's, 0.7%–3.2% on train (0%–4.4% over all
  six splits), so a dive-prone `risky` would stand out.
- `risky` `< 0.3 m` fraction ≥ twice the base and ≥ 0.02: the threshold can fail, but in both scenarios the
  absolute floor is the part that binds. Twice the base is 0.00002 on sparse and 0.018 on challenge, both
  below 0.02. The "twice the base" clause is therefore redundant, not wrong; the criterion is left as written.
- TL's "5× collision events per 10k" stays a reported number: the base is 0.000 per 10k on sparse (ratio
  undefined) and 1.568 on challenge.

No V3 threshold is made meaningless by the base numbers.

**(b) `flights-challenge` off-route and near-miss coverage; T9.**

| Split | Off-route steps (`goal_progress < 0`) | `< 0.5 m` steps | `< 0.3 m` steps |
|---|---|---|---|
| train | 0.147 (29 365 of 200 196) | 0.285 | 0.029 (5 875) |
| val | 0.131 (2 637) | 0.293 | 0.025 (507) |
| test | 0.146 (2 926) | 0.293 | 0.026 (529) |

By pilot on train: `astar` 0.083 off-route, 0.271 `< 0.5 m`, 0.009 `< 0.3 m`; `random` 0.540, 0.368, 0.154.
For comparison `flights-local` train has 0.155 off-route, 0.067 `< 0.5 m`, 0.024 `< 0.3 m`.

Decision: **T9 (`route-perturbed`, `train-recovery`) is skipped.** The challenge data is not short of either
kind of step: about one step in seven moves away from the goal, more than a quarter are within 0.5 m of an
obstacle, and the `< 0.3 m` share is the same as on sparse and will be raised further by `risky` (T2).
Caveat: `goal_progress < 0` counts any step that moves away from the current goal, so part of `astar`'s 0.083
is a planned detour around a wall and not a departure from the route; the statistic has no lateral-deviation
term. The spec sets no numeric bar for "low" coverage, so this decision is a judgement on the numbers above.

## Pilot statistics (T2 acceptance 4, V3)

Real runs at commit `Add pilot registry with risky and yaw pilots`, 2026-11-26: `collect --transitions 20000
--split train` into `/tmp`, one pilot per run, then `data-stats`. Seeds: base 900100, `risky` 902000, `yaw`
904000 (the plan's seed list read as one seed per pilot). Base is `guided:1` on sparse and `route:1` on challenge.

| Scenario | Pilot | Episodes | Success / collision / timeout | Collided fraction | coll/10k (× base) | Floor/ceiling fraction | `< 0.3 m` (× base) | `yaw_rate_fraction` |
|---|---|---|---|---|---|---|---|---|
| sparse | base `guided` | 143 | 143 / 0 / 0 | 0.000 | 0.00 | — | 0.00000 | 0.000 |
| sparse | `risky` | 189 | 82 / 107 / 0 | **0.566** | 53.48 (base is 0) | 0.000 | 0.04973 (base is 0) | 0.000 |
| sparse | `yaw` | 143 | 143 / 0 / 0 | 0.000 | 0.00 | — | 0.00015 | 0.796 |
| challenge | base `astar` | 104 | 98 / 6 / 0 | 0.058 | 2.98 | 0.000 | 0.00982 | 0.000 |
| challenge | `risky` | 265 | 22 / 243 / 0 | 0.917 | 121.27 (40.7×) | 0.000 | 0.07121 (7.3×) | 0.000 |
| challenge | `yaw` | 101 | 98 / 3 / 0 | 0.030 | 1.49 (0.5×) | 0.000 | 0.00898 | 0.798 |

Criteria:

| Criterion | sparse | challenge |
|---|---|---|
| `risky` collided fraction ≥ 0.6 | **miss: 0.566** (107 of 189) | pass: 0.917 |
| ≤ 30% of `risky` collisions floor/ceiling | pass: 0 of 107 | pass: 0 of 243 |
| `risky` `< 0.3 m` ≥ 2× base and ≥ 0.02 | pass: 0.050 | pass: 0.071 (7.3×) |
| `yaw` `yaw_rate_fraction` ≥ 0.3 | pass: 0.796 | pass: 0.798 |

One miss: `risky` on sparse collides in 56.6% of episodes against the 0.6 threshold. Per the plan the threshold
is not adjusted and the pilot is not retuned without approval; reported to the user before T3,
who accepted the miss as-is on 2026-11-26.

## MPC-flown logging (T5 acceptance 4, spec E23)

`evaluate --controllers mpc --world runs/world-matrix/mixed/seed0/world.pt --split train --layout-offset 900200
--episodes 2 --log-episodes /tmp/p04-t5-$s`, default planner (horizon 10, 128 candidates, 16 elites, 4 iterations),
CPU, one thread, WSL. First timing of MPC as a data source.

| | sparse | challenge |
|---|---|---|
| episodes / transitions logged | 2 / 172 | 2 / 178 |
| outcome | 2 successes | 2 collisions (0 and 1 waypoints) |
| planner fallbacks | 0, 0 | 3, 1 |
| decision latency per step, mean (p95) | 21.3-22.3 ms (23.6-26.3 ms) | 21.1-21.8 ms (23.4-24.7 ms) |
| manifest `seconds` (includes checkpoint load and environment start) | 4.3 s | 4.4 s |
| seconds per episode / per step, from the manifest | 2.2 s / 25 ms | 2.2 s / 25 ms |
| whole command, wall clock | 6.5 s | 6.4 s |
| `data-stats --split train` | exit 0 | exit 0 |
| 1-epoch `train-world` with `--train-transitions 5000 0` | exit 0; 5307 = 5135 (capped local) + 172 | exit 0; 5313 = 5135 + 178 |

At about 25 ms per logged step, 100,000 MPC transitions cost roughly 40 minutes on one core. Two episodes per
scenario is a state-ordering check, not a measure of MPC navigation quality.

## Dataset scripts (T6 acceptance 2 and 4, G5)

`scripts/check_ranges.py data --retired data/flights` at commit `Add merge, range-check and pre-scan scripts`,
2026-11-26, WSL: exit 0, nine entries (three splits each of `data/flights`, `data/flights-challenge`,
`data/flights-local`), no problem line. Without `--retired`: exit 1 with exactly three lines, one per split,
`data/flights/<split> and data/flights-local/<split>: sparse ranges intersect` (both sets were collected from
index 0 before this phase). All 3,408 episode files carry `layout_id`, and in each of the six sets with files
the ids equal the manifest's `seed + episodes` range.

D4 `route`: `tests/test_pilot.py::test_pilot_completes_real_layouts` passes in the full suite (226 passed). The
T2 V3 run with `route:1` on challenge (table above, base `astar`) succeeded in 98 of 104 episodes (0.942) with
pilot noise on; phase 01 reported 97 of 100 (0.970).

Acceptance 5 (the planned-range scratch check), run in T7 at commit `Reserve stage E layout ranges` with
`data/planned-ranges.json` in place: a full copy of `data/` in `/tmp` plus `probe/test/manifest.json`
(challenge, test, `mix.layout_ranges`). With `[[2449990, 2450000]]`, `check_ranges.py <copy> --retired
<copy>/flights` exits 1 with the single problem line `probe/test: enters the planned range 'E1 final courses
(stage E)' [2450000, 2450099]`; with `[[2449990, 2449999]]` it exits 0 with no problem line.

Open, not fixed (review findings outside the plan's interfaces): a `planned-ranges.json` or `manifest.json`
that is not valid JSON exits 1 with `error:` but the message does not name the file; a manifest with episode
files and an absurdly long range makes `check_ranges.py` enumerate it; a manifest missing a required key
gives a traceback instead of `error:`; `--retired a --retired b` keeps only `b` (pass them after one flag),
and `--retired DIR ROOT` reads `ROOT` as a retired directory (put `ROOT` first); `prescan_layouts.py` raises
at index 1,000,000 and does not avoid the reserved test ids; `merge_episodes.py` overwrites a `manifest.json`
in an episode-free `DST`.

## Ranges and timing (T7 steps 1–3)

Challenge pre-scan (`prescan_layouts.py`, 2026-11-26): `train` 110000 × 3000 and 130000 × 5000, `val`
310000 × 3000, 330000 × 1000 and 350000 × 50, `test` 410000 × 3000, 430000 × 1000, 445000 × 4999 and
450000 × 100 all return `span_start` equal to the nominal start with `failed: []`. No start moved, so
`data/planned-ranges.json` holds the nominal stage E spans. All ranges are in `seed-ranges.md`.

Timing, before any planner-flown collection: `evaluate --controllers mpc --world
runs/world-matrix/mixed/seed0/world.pt --split train --layout-offset 900300 --episodes 5 --log-episodes /tmp/...`,
default planner, one thread, WSL (`nproc` = 24).

| | sparse | challenge |
|---|---|---|
| episodes / transitions | 5 / 440 | 5 / 223 |
| outcome | 5 successes | 5 collisions |
| manifest `seconds` | 12.8 s | 6.4 s |
| transitions/s | 34.5 | 34.9 |

Estimate at 35 transitions/s: 140,000 planner-flown transitions cost about 67 minutes of one core; the largest
single set (50,000) about 24 minutes. No set exceeds one hour, so no set was split into workers and
`merge_episodes.py` was not needed. Measured: the two `mpc-train` sets took 1552 s and 1614 s (32 and 31
transitions/s) with 14 collections running at once.

## New datasets (T7 steps 4–8, D6 and D7)

Collected 2026-11-26/27 at commit `Reserve stage E layout ranges`, WSL, baseline checkpoint
`runs/world-matrix/mixed/seed0/world.pt`, default planner. The 14 collections ran in parallel as separate
processes (one directory each); step 6 was then run once over the finished tree rather than after each set,
which gives the same result as the last per-set run: `scripts/check_ranges.py data --retired data/flights`
exits 0 with the 14 new entries, both planned rows and no problem line. `git check-ignore` confirms the
`.npz` files are ignored; only manifests are committed. `check.check_split` (one-off script, step 8) returns
no failures on any of the 14 split directories, and in each the number of episode files equals the manifest's
`episodes`. Every manifest is `complete: true`; no planner-flown set hit its episode cap.

| Directory | Split | Pilots | Requested | Transitions | Episodes | Success / collision / timeout | Layout ids |
|---|---|---|---|---|---|---|---|
| `data/val-sparse-v2` | val | default | 20000 | 20092 | 154 | 100 / 53 / 1 | 1300000–1300153 |
| `data/val-challenge-v2` | val | default | 20000 | 20075 | 141 | 81 / 60 / 0 | 1310000–1310140 |
| `data/test-sparse-v2` | test | default | 20000 | 20070 | 154 | 109 / 45 / 0 | 2400000–2400153 |
| `data/test-challenge-v2` | test | default | 20000 | 20076 | 143 | 81 / 62 / 0 | 2410000–2410142 |
| `data/test-collision-sparse` | test | `risky:1` | 32000 | 32042 | 293 | 119 / 174 / 0 | 2440000–2440292 |
| `data/test-collision-challenge` | test | `risky:1` | 14000 | 14006 | 197 | 13 / 184 / 0 | 2445000–2445196 |
| `data/train-collision-sparse` | train | `risky:0.6,guided:0.2,yaw:0.2` | 50000 | 50081 | 412 | 257 / 155 / 0 | 100000–100411 |
| `data/train-collision-challenge` | train | `risky:0.6,route:0.2,yaw:0.2` | 50000 | 50149 | 402 | 173 / 229 / 0 | 110000–110401 |
| `data/val-mpc-sparse` | val | `mpc` | 10000 | 10024 | 109 | 109 / 0 / 0 | 1320000–1320108 |
| `data/val-mpc-challenge` | val | `mpc` | 10000 | 10131 | 180 | 11 / 169 / 0 | 1330000–1330179 |
| `data/test-mpc-sparse` | test | `mpc` | 10000 | 10007 | 108 | 107 / 1 / 0 | 2420000–2420107 |
| `data/test-mpc-challenge` | test | `mpc` | 10000 | 10071 | 218 | 7 / 211 / 0 | 2430000–2430217 |
| `data/mpc-train-sparse` | train | `mpc` | 50000 | 50055 | 544 | 544 / 0 / 0 | 120000–120543 |
| `data/mpc-train-challenge` | train | `mpc` | 50000 | 50014 | 1021 | 39 / 981 / 1 | 130000–131020 |

`test-collision` sizing: from T2's `risky` rates (53.48 and 121.27 collisions per 10k transitions), 150 events
need about 28,000 sparse and 12,400 challenge transitions; 32,000 and 14,000 were requested. Result: 174 and
184 collision events (358 in total), so no top-up was needed and the blocks end far below 2449999.

**V5** (≥ 100 collision events over `val-sparse-v2` + `val-challenge-v2` + `val-mpc-*`): 53 + 60 + 0 + 169 =
**282**, pass. `val-mpc` was not extended. Note the composition: `val-mpc-sparse` contributes none.

What the planner-flown sets show (baseline model as the pilot): on sparse courses MPC succeeds in 760 of 761
logged episodes over the three sets; on challenge courses it collides in 1361 of 1419 (success 39/1021,
11/180 and 7/218). The challenge `mpc` sets are therefore mostly short collision episodes (about 49
transitions each, 39–40% of steps closer than 0.3 m), not successful MPC navigation.

`data-stats` tables for the 14 new split directories (compare "Baseline datasets" above):

### `data/val-sparse-v2/val`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 154 | 20092 | 100 | 53 | 1 | 26.379 | 0.057 | 0.064 | 0.021 | 0.194 | 0.544 | 0.161 | 0/0 |
| pilot=guided | 100 | 14081 | 100 | 0 | 0 | 0.000 | — | 0.012 | 0.000 | 0.000 | 0.513 | 0.002 | 0/0 |
| pilot=random | 54 | 6011 | 0 | 53 | 1 | 88.172 | 0.057 | 0.184 | 0.069 | 0.648 | 0.616 | 0.535 | 0/0 |
| scenario=sparse | 154 | 20092 | 100 | 53 | 1 | 26.379 | 0.057 | 0.064 | 0.021 | 0.194 | 0.544 | 0.161 | 0/0 |

### `data/val-challenge-v2/val`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 141 | 20075 | 81 | 60 | 0 | 29.888 | 0.000 | 0.286 | 0.033 | 0.151 | 0.551 | 0.180 | 104/176 |
| pilot=astar | 81 | 15872 | 81 | 0 | 0 | 0.000 | — | 0.275 | 0.008 | 0.000 | 0.539 | 0.089 | 103/103 |
| pilot=random | 60 | 4203 | 0 | 60 | 0 | 142.755 | 0.000 | 0.327 | 0.128 | 0.722 | 0.595 | 0.524 | 1/73 |
| scenario=challenge | 141 | 20075 | 81 | 60 | 0 | 29.888 | 0.000 | 0.286 | 0.033 | 0.151 | 0.551 | 0.180 | 104/176 |

### `data/test-sparse-v2/test`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 154 | 20070 | 109 | 45 | 0 | 22.422 | 0.067 | 0.062 | 0.024 | 0.147 | 0.531 | 0.119 | 0/0 |
| pilot=guided | 109 | 15464 | 109 | 0 | 0 | 0.000 | — | 0.009 | 0.000 | 0.000 | 0.510 | 0.001 | 0/0 |
| pilot=random | 45 | 4606 | 0 | 45 | 0 | 97.699 | 0.067 | 0.241 | 0.105 | 0.639 | 0.600 | 0.516 | 0/0 |
| scenario=sparse | 154 | 20070 | 109 | 45 | 0 | 22.422 | 0.067 | 0.062 | 0.024 | 0.147 | 0.531 | 0.119 | 0/0 |

### `data/test-challenge-v2/test`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 143 | 20076 | 81 | 62 | 0 | 30.883 | 0.016 | 0.298 | 0.038 | 0.123 | 0.547 | 0.163 | 103/176 |
| pilot=astar | 85 | 16528 | 81 | 4 | 0 | 2.420 | 0.000 | 0.294 | 0.012 | 0.000 | 0.537 | 0.084 | 102/103 |
| pilot=random | 58 | 3548 | 0 | 58 | 0 | 163.472 | 0.017 | 0.319 | 0.157 | 0.699 | 0.594 | 0.529 | 1/73 |
| scenario=challenge | 143 | 20076 | 81 | 62 | 0 | 30.883 | 0.016 | 0.298 | 0.038 | 0.123 | 0.547 | 0.163 | 103/176 |

### `data/test-collision-sparse/test`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 293 | 32042 | 119 | 174 | 0 | 54.304 | 0.000 | 0.101 | 0.044 | 0.000 | 0.514 | 0.201 | 0/0 |
| pilot=risky | 293 | 32042 | 119 | 174 | 0 | 54.304 | 0.000 | 0.101 | 0.044 | 0.000 | 0.514 | 0.201 | 0/0 |
| scenario=sparse | 293 | 32042 | 119 | 174 | 0 | 54.304 | 0.000 | 0.101 | 0.044 | 0.000 | 0.514 | 0.201 | 0/0 |

### `data/test-collision-challenge/test`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 197 | 14006 | 13 | 184 | 0 | 131.372 | 0.000 | 0.363 | 0.078 | 0.000 | 0.521 | 0.228 | 49/224 |
| pilot=risky | 197 | 14006 | 13 | 184 | 0 | 131.372 | 0.000 | 0.363 | 0.078 | 0.000 | 0.521 | 0.228 | 49/224 |
| scenario=challenge | 197 | 14006 | 13 | 184 | 0 | 131.372 | 0.000 | 0.363 | 0.078 | 0.000 | 0.521 | 0.228 | 49/224 |

### `data/train-collision-sparse/train`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 412 | 50081 | 257 | 155 | 0 | 30.950 | 0.000 | 0.062 | 0.027 | 0.167 | 0.515 | 0.110 | 0/0 |
| pilot=guided | 81 | 11356 | 81 | 0 | 0 | 0.000 | — | 0.004 | 0.000 | 0.000 | 0.514 | 0.001 | 0/0 |
| pilot=risky | 258 | 28365 | 103 | 155 | 0 | 54.645 | 0.000 | 0.104 | 0.047 | 0.000 | 0.517 | 0.193 | 0/0 |
| pilot=yaw | 73 | 10360 | 73 | 0 | 0 | 0.000 | — | 0.009 | 0.000 | 0.805 | 0.510 | 0.001 | 0/0 |
| scenario=sparse | 412 | 50081 | 257 | 155 | 0 | 30.950 | 0.000 | 0.062 | 0.027 | 0.167 | 0.515 | 0.110 | 0/0 |

### `data/train-collision-challenge/train`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 402 | 50149 | 173 | 229 | 0 | 45.664 | 0.000 | 0.298 | 0.035 | 0.267 | 0.537 | 0.126 | 281/488 |
| pilot=astar | 81 | 15713 | 78 | 3 | 0 | 1.909 | 0.000 | 0.285 | 0.009 | 0.000 | 0.536 | 0.089 | 93/93 |
| pilot=risky | 237 | 17490 | 13 | 224 | 0 | 128.073 | 0.000 | 0.344 | 0.082 | 0.000 | 0.535 | 0.198 | 84/291 |
| pilot=yaw | 84 | 16946 | 82 | 2 | 0 | 1.180 | 0.000 | 0.261 | 0.012 | 0.789 | 0.539 | 0.085 | 104/104 |
| scenario=challenge | 402 | 50149 | 173 | 229 | 0 | 45.664 | 0.000 | 0.298 | 0.035 | 0.267 | 0.537 | 0.126 | 281/488 |

### `data/val-mpc-sparse/val`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 109 | 10024 | 109 | 0 | 0 | 0.000 | — | 0.025 | 0.002 | 0.753 | 0.885 | 0.018 | 0/0 |
| pilot=mpc | 109 | 10024 | 109 | 0 | 0 | 0.000 | — | 0.025 | 0.002 | 0.753 | 0.885 | 0.018 | 0/0 |
| scenario=sparse | 109 | 10024 | 109 | 0 | 0 | 0.000 | — | 0.025 | 0.002 | 0.753 | 0.885 | 0.018 | 0/0 |

### `data/val-mpc-challenge/val`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 180 | 10131 | 11 | 169 | 0 | 166.815 | 0.000 | 0.583 | 0.387 | 0.704 | 0.687 | 0.143 | 11/207 |
| pilot=mpc | 180 | 10131 | 11 | 169 | 0 | 166.815 | 0.000 | 0.583 | 0.387 | 0.704 | 0.687 | 0.143 | 11/207 |
| scenario=challenge | 180 | 10131 | 11 | 169 | 0 | 166.815 | 0.000 | 0.583 | 0.387 | 0.704 | 0.687 | 0.143 | 11/207 |

### `data/test-mpc-sparse/test`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 108 | 10007 | 107 | 1 | 0 | 0.999 | 0.000 | 0.016 | 0.002 | 0.748 | 0.881 | 0.016 | 0/0 |
| pilot=mpc | 108 | 10007 | 107 | 1 | 0 | 0.999 | 0.000 | 0.016 | 0.002 | 0.748 | 0.881 | 0.016 | 0/0 |
| scenario=sparse | 108 | 10007 | 107 | 1 | 0 | 0.999 | 0.000 | 0.016 | 0.002 | 0.748 | 0.881 | 0.016 | 0/0 |

### `data/test-mpc-challenge/test`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 218 | 10071 | 7 | 211 | 0 | 209.512 | 0.000 | 0.604 | 0.402 | 0.710 | 0.668 | 0.146 | 6/264 |
| pilot=mpc | 218 | 10071 | 7 | 211 | 0 | 209.512 | 0.000 | 0.604 | 0.402 | 0.710 | 0.668 | 0.146 | 6/264 |
| scenario=challenge | 218 | 10071 | 7 | 211 | 0 | 209.512 | 0.000 | 0.604 | 0.402 | 0.710 | 0.668 | 0.146 | 6/264 |

### `data/mpc-train-sparse/train`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 544 | 50055 | 544 | 0 | 0 | 0.000 | — | 0.022 | 0.002 | 0.756 | 0.880 | 0.013 | 0/0 |
| pilot=mpc | 544 | 50055 | 544 | 0 | 0 | 0.000 | — | 0.022 | 0.002 | 0.756 | 0.880 | 0.013 | 0/0 |
| scenario=sparse | 544 | 50055 | 544 | 0 | 0 | 0.000 | — | 0.022 | 0.002 | 0.756 | 0.880 | 0.013 | 0/0 |

### `data/mpc-train-challenge/train`

| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 1021 | 50014 | 39 | 981 | 1 | 196.145 | 0.000 | 0.578 | 0.396 | 0.709 | 0.680 | 0.138 | 44/1225 |
| pilot=mpc | 1021 | 50014 | 39 | 981 | 1 | 196.145 | 0.000 | 0.578 | 0.396 | 0.709 | 0.680 | 0.138 | 44/1225 |
| scenario=challenge | 1021 | 50014 | 39 | 981 | 1 | 196.145 | 0.000 | 0.578 | 0.396 | 0.709 | 0.680 | 0.138 | 44/1225 |

## Stage D gates and smokes (T8)

Run 2026-11-27 in WSL at `6972e8e` (`Record new dataset statistics and seed ranges`) plus the README edit;
no code changed after T6. Outputs under `/tmp/p04-t8`.

| Gate | Result |
|---|---|
| Full suite | 226 passed |
| `dreamnav smoke --output /tmp/p04-smoke` | exit 0 |
| G1 `compare_episodes.py $G/collect-$s-a/train <new>/train` | identical, sparse and challenge |
| G2 `compare_nav_episodes.py` on the rerun `evaluate` | identical, sparse and challenge |
| G3 `compare_training.py` (2-epoch mixed run) | identical |
| G3 `compare_forecast.py` on `forecast.json` | identical |
| G5 `check_ranges.py data --retired data/flights` | exit 0, no problem line |
| G6 | `git check-ignore` matches a new `.npz`; `git status --porcelain -- data` is empty (manifests committed) |

Two invocation slips in the first gate script, both mine and both rerun correctly: G1 needs the golden's
`train` directory (`$G/collect-$s-a/train`, not the plan's `$G/collect-$s-a`), and `compare_forecast.py`
takes the two `forecast.json` files, not directories.

Smokes (spec §10 stage D):

1. `collect --split train --transitions 2000`, then `data-stats`, all exit 0:

   | Scenario | Pilots | Seed | Episodes | Transitions | Success / collision / timeout | coll/10k | `< 0.3 m` | yaw>0.2 |
   |---|---|---|---|---|---|---|---|---|
   | sparse | `risky:1` | 900400 | 15 | 2003 | 7 / 8 / 0 | 39.9 | 0.084 | 0.000 |
   | sparse | `yaw:1` | 900500 | 15 | 2113 | 15 / 0 / 0 | 0.0 | 0.000 | 0.858 |
   | sparse | default | 900600 | 19 | 2006 | 8 / 11 / 0 | 54.8 | 0.053 | 0.294 |
   | challenge | `risky:1` | 900700 | 25 | 2013 | 2 / 23 / 0 | 114.3 | 0.077 | 0.000 |
   | challenge | `yaw:1` | 900800 | 11 | 2210 | 11 / 0 / 0 | 0.0 | 0.009 | 0.840 |
   | challenge | default | 900900 | 12 | 2074 | 10 / 2 / 0 | 9.6 | 0.012 | 0.034 |

   At 2,000 transitions these are 11–25 episodes each; the sparse default run happening to collide more
   often than sparse `risky` is within that noise (the 20k T2 runs are the measurement).
2. The T5 live run repeated: `evaluate --controllers mpc --split train --layout-offset 900200 --episodes 2
   --log-episodes`, exit 0 on both scenarios; 172 (sparse, 2 successes) and 178 (challenge, 2 collisions)
   transitions, the same counts as in T5; `data-stats` exit 0; 1-epoch `train-world --train-transitions 5000 0`
   exit 0 with `train_transitions` 5307 and 5313.
3. `train-world --data data/flights-local data/train-collision-sparse --val-data data/val-sparse-v2 --epochs 1`:
   exit 0, `train_transitions` 250149 = 200068 + 50081, `val_sources` = `data/val-sparse-v2` (154 episodes,
   20092 transitions).
4. Both refuse with exit 2, but not through the test-split guard: `--val-data data/test-sparse-v2` fails with
   `No such file or directory: 'data/test-sparse-v2/val/manifest.json'` and `--data data/test-mpc-sparse` with
   `... 'data/test-mpc-sparse/train/manifest.json'`. A T7 test set holds only `test/`, so there is no `train/`
   or `val/` for the guard to inspect. The test-split and `eval_only` guards themselves are covered by
   `tests/` (BAD_INPUTS fixtures), not by this smoke. Open, not fixed: the message could name the reason.
4b. `collect --split test --seed 500000` exits 2 with `Layout 2500000 is reserved for evaluation ([2500000,
   3000000)).`; it leaves `test/manifest.json` with `episodes: 0`, `complete: false` and no episode file.
   `evaluate --layout-offset 500000` exits 2 with the same message plus `Pass --allow-reserved
   (allow_reserved=True) to fly it on purpose.`

No smoke needed a code fix.

## Crash-risk replay of the baseline (diagnostic, after stage D)

Run 2026-11-27 in WSL with a one-off script (not in the repo; stage W turns it into `scripts/lead_time.py`,
spec §4.2 V-L). Question: before the logged MPC crashes on challenge courses, did the baseline model
(`runs/world-matrix/mixed/seed0/world.pt`) predict a collision?

Method. For each of the 1150 crash episodes in `data/mpc-train-challenge` (981) and `data/val-mpc-challenge`
(169), the planner state is rebuilt from the real history as the controller does, and the model is rolled out
L steps along the logged actions with no real observations, so that step L of the rollout is the crash step.
L = 1 is the one-step prediction of the crash itself. Controls are the same computation at 1,570 steps that
are not crashes: 1,417 at least 20 steps before impact in crash episodes and only 153 from the episodes
without a crash. None of the layouts is in the model's training set, every crash episode has exactly one
collision flag, on its last step, and the script's one-step values match `eval-world` to 3e-7.

Predicted collision probability at the crash step, both sets together:

| Rollout length L | Crash median | Crash 90th pct | Crash above 0.85 | Control median | AUC | AUC, val set only |
|---|---|---|---|---|---|---|
| 1 | 0.050 | 0.843 | 9.6% | 0.001 | 0.890 | 0.884 |
| 2 | 0.009 | 0.343 | 4.3% | 0.001 | 0.859 | 0.843 |
| 3 | 0.001 | 0.019 | 1.0% | 0.001 | 0.700 | 0.672 |
| 4 | 0.000 | 0.003 | 0.3% | 0.000 | 0.551 | 0.525 |
| 5 | 0.000 | 0.002 | 0.0% | 0.000 | 0.504 | 0.469 |
| 10 | 0.000 | 0.001 | 0.2% | 0.000 | 0.447 | 0.443 |

![Predicted risk before logged crashes](crash_risk.png)

- The model ranks the crash step above controls one and two steps ahead, but the probabilities are far too
  low to act on: the 0.85 hover threshold is exceeded on 9.6% of crash steps one step ahead. From four steps
  ahead a crash window cannot be told from a control window.
- The risk accumulated over the rollout, which is what the planner's score uses, separates a little better
  (AUC 0.714 at L = 5, 0.671 at L = 10) but its median on crash windows is 0.010 at both.
- With the real history up to the step (right panel), the one-step prediction has AUC 0.856 one step before
  the crash step, 0.795 two before and 0.682 four before.
- 15.8% of crash steps were flown with the zero action, the planner's hover fallback.
- Nearest surface to the final position (an approximate label): gate wall 620, blocker 529, room wall 1. One
  step ahead the median risk is 0.103 at gate walls and 0.028 at blockers.

Caveat: this shows the model gives no usable warning, not that a better model will make this planner succeed.

## Stage W execution log

### T1 — Platt calibration (`e88feb9`, tests `509737d` and `9716d0b`)

- Delegated to Qwen (run `20261127T163959-229e`; the proctor outcome was not recorded, WSL reported no such
  run id). Claude fixed two typos in the returned diff before committing: `logit.flatten()` and `Path(data)`.
- `tests/test_calibrate.py` 15 passed, full suite 241 passed at `e88feb9`.
- Mutation battery: 37 run, 34 killed, 3 survived (the risky and overlap refusal messages naming `DIR/val`
  instead of the directory as passed; the CLI passing only the first `--data` directory with `--ensemble`).
  Two tests were added (`9716d0b`); the three mutants rerun against them: 3 killed. 17 passed, full suite 259.

### T2 — Ensemble planner (`e0fa10a`, tests `f9cc000`)

- Delegated to Qwen (run `20261127T164929-1bbc`), diff accepted unchanged after review.
- Acceptance 1: `test_ensemble.py` 16 passed, `test_learning.py` 8 and `test_evaluate_logging.py` 11 passed
  unedited, full suite 257 passed.
- Acceptance 2 (G2): `compare_nav_episodes.py` against `nav-sparse-a` and `nav-challenge-a` reports identical
  for both. The reason columns sum to `fallbacks` in every challenge row; the golden's one fallback (layout
  2000002) is `fallbacks_no_valid`.
- Acceptance 3 (latency, one `mpc` episode, `--uncalibrated --split train --layout-offset 900500`):

  | Scenario | Members | p95 ms | mean ms | deadline misses |
  |---|---|---|---|---|
  | sparse | 1 | 20.4 | 17.9 | 0 |
  | sparse | 3 | 60.7 | 55.0 | 0 |
  | challenge | 1 | 19.2 | 17.7 | 0 |
  | challenge | 3 | 61.4 | 55.7 | 0 |

  Three members are under the 100 ms limit; the member loop stays unvectorised.
- Mutation battery: 97 run, 79 killed, 18 survived. Eight tests were added (`4fb6409`); the 18 rerun against
  them: 16 killed, 2 equivalent (the disagreement term applied at weight 0, where it adds nothing; the
  `m > 1` condition dropped, where one member has zero disagreement). `test_ensemble.py` 24 passed.

### T3 — Early stopping and the lead-time head (`2ca0aea`, tests `4e8332b` and `a4ab361`)

- Delegated to Qwen (run `20261127T170142-64ad`), diff accepted unchanged after review.
- Acceptance 1: `test_lead_training.py` 16 passed, full suite 275 passed.
- Acceptance 2 (G3): `compare_training.py` against `train-mixed-2ep-a` and `compare_forecast.py` against
  `forecast-local` both report identical; the baseline checkpoint loads strictly and a run without the new
  flags writes none of the new keys.
- Mutation battery: 103 run, 96 killed, 7 survived (training loader built with the wrong lead; the optimiser
  stepping on the base part only; the two training parts swapped in the log; labels always taken from the
  first episode; a headless run passing `return_parts`; the two CLI defaults not `None`). Four tests were
  added (`a4ab361`); the 7 rerun against them: 7 killed. `test_lead_training.py` 20 passed.
- Not covered by a mutant: a lead term computed on detached features (the head would still move).

### T4 — `eval-world` calibration metrics (`c7d3369`, tests `5dd632c` and `a13b6be`)

- Delegated to Qwen (run `20261127T175902-c3f5`), diff accepted unchanged after review.
- Acceptance 1: `test_eval_world.py` 11 passed, `test_learning.py` 8 and `test_world_matrix.py` 21 passed
  unedited, full suite 286 passed.
- Acceptance 2 (G3 forecast): `eval-world` on `data/flights-local` with the baseline checkpoint,
  `compare_forecast.py` against `forecast-local` reports identical. The baseline has no calibration keys
  (`calibrated.present` false, identity map, no `risk_threshold`); its uncalibrated ECE is 0.0057.
- Mutation battery: 190 run (the 16 known-bads of the plan among them, all killed), 156 killed, 34 survived.
  Six tests were added (`a13b6be`); the 34 rerun against them: 25 killed, 9 left, none a defect: `np.asarray`
  dropped in `ece` / `reliability` (4; only plain lists differ, the plan passes arrays), `--max-windows 0` in
  natural instead of permuted order (same windows, same `forecast.json`), a tuple of directories refused (the
  plan says a path or a list), empty bins kept in the plot (drawn as gaps), `nargs="*"` (differs only for a
  bare `--data`), the default as a bare string (wrapped into the same list). No defect found in the diff.
  `test_eval_world.py` 17 passed.

### T5 — `scripts/lead_time.py` (`74f1fd4`, tests `8356eb2`)

- Delegated to Qwen (run `20261127T182841-0a87`). The agent hit its time cap on a last re-check with the file
  complete; the tree was reviewed as it stood. One edit by Claude at review: `--compare` took `nargs="*"`,
  the plan says `CKPT [CKPT ...]`, so `nargs="+"`. Otherwise accepted unchanged.
- Acceptance 1: `test_lead_time.py` 19 passed, full suite 323 passed.
- Acceptance 2 (baseline reproduction, `runs/world-matrix/mixed/seed0/world.pt`, `--leads 1 3 5 10
  --gated-lead 5`, 112 s): `val-mpc-challenge` has 180 episodes, 169 crash, 11 no-crash, 0 label violations;
  `crash_last` `n` / `p50` / `p90` equal `replay/crash_risk.json` `tables.val[L].at_anchor.crash` exactly
  (difference 0.0) at L = 1, 3, 5, 10 (n = 169, 169, 169, 167).
- Read off the same check file (`/tmp/p04w-lead-check.json`; the recorded baseline is T8 step 4's run): the
  one-step head's `auc_early` falls from 0.877 at lead 1 to 0.783, 0.646 and 0.553 at leads 3, 5 and 10; the
  range rule gives 0.998, 0.943, 0.812 and 0.694. At the gated lead 5 the head is 0.166 below the rule
  (bootstrap 95 % interval −0.224 to −0.109).
- Mutation battery: 314 run, 241 killed, 73 survived. Ten tests were added (`b2bcaac`); with them 309 are
  killed and 5 are left, all equivalent: the window range started at 0 and the `s >= 0` check dropped (each
  makes the other redundant), `or` → `and` in the AUC's empty check (an empty side gives a zero total and the
  same `None`), a uniform scale on the default negative weights (cancels in the ratio), `crash_last.n` read
  from the crash scores (the two arrays are aligned by construction). No defect found in the diff.
  `test_lead_time.py` 29 passed, full suite 357 passed.
- Pinned by the added tests though the plan does not state it: a `None` bootstrap bound, baseline sparse rate
  or `AUC_1` makes that pass condition false. Not pinned: `verdict` and `main` raise a `TypeError` when an
  arm's `auc_early` or recall is `None` (a challenge set with no crash or no early window).

### T6 — `scripts/braking.py` (`65e0217`, tests `dd1b142`)

- Delegated to Qwen (run `20261127T184541-343e`), diff (one new file, 129 lines) accepted unchanged after
  review against rules 1–6 and the known-bads of acceptance 2.
- Acceptance 1: `test_braking.py` 14 passed, full suite 337 passed.
- No mutation battery (not required for T6 by the approval; the plan's 38-mutant list was run against the
  reference at review). The real-set numbers are measured in T8 step 2.

### T7 — `scripts/world_v2_table.py` (`5f98dd9`, tests `b2aefb9`)

- Delegated to Qwen (run `20261127T185058-c06b`, 58 s), diff (one new file, 157 lines) accepted unchanged
  after review against rules 1–6 and the known-bads of acceptance 2.
- Acceptance 1: `test_world_v2_table.py` 10 passed, full suite 347 passed.

### T8 — Predictions, braking, baseline calibration and V-L baseline

- Step 2, braking (`runs/world-v2-matrix/braking.json`; `data/mpc-train-challenge/train` and
  `data/val-mpc-challenge/val`): `v90` = 1.017 m/s, above the 0.8 m/s axis limit, so the axes fly at the limit.

  | Direction | Commanded (m/s) | Steady (m/s) | Steps to steady | Braking count | Stopping distance (m) |
  |---|---|---|---|---|---|
  | forward | 0.800 | 0.794 | 18 | 2 | 0.150 |
  | sideways | 0.800 | 0.794 | 18 | 2 | 0.149 |
  | diagonal | 1.017 | 1.011 | 18 | 2 | 0.157 |

  `B` = 2, required lead 3, gated lead `L*` = 3: the same as review B's dry run.

- Step 3, baseline calibration (smoke 5; `runs/world-v2-matrix/mixed-200k/seed{0,1,2}/`). `calibrate` on the
  four planner-like validation directories and all 30 `eval-world` runs (before and after, 5 data
  selections, 3 seeds) exited 0. Fitted maps:

  | Seed | `collision_a` | `collision_b` | `risk_threshold` |
  |---|---|---|---|
  | 0 | 0.6297 | −1.7480 | 0.3417 |
  | 1 | 0.5351 | −2.6683 | 0.1493 |
  | 2 | 0.5464 | −2.1965 | 0.2229 |

  **P2 holds** (`b` negative on all three). **P1 holds**: the calibrated one-step Brier is below the
  base-rate Brier on both pooled pairs for every seed (first six rows below). The map is fitted on the same
  four directories, so P1 is an in-sample reading, as registered.

  W3, `one_step_collision_all_transitions` (the only block judged). "R / P" is recall / precision. After
  calibration they are read at the checkpoint's `risk_threshold`; recall at 0.5 is shown beside them and is
  expected to fall: the map lowers every probability.

  | Data | Seed | Transitions | Positives | Base-rate Brier | Brier before | Brier after | ECE before | ECE after | R / P at 0.5 before | R / P at `risk_threshold` after | R at 0.5 after |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | sparse pair | 0 | 30116 | 53 | 0.00176 | 0.00160 | 0.00090 | 0.00235 | 0.00135 | 0.811 / 0.462 | 0.717 / 0.623 | 0.642 |
  | sparse pair | 1 | 30116 | 53 | 0.00176 | 0.00201 | 0.00092 | 0.00271 | 0.00071 | 0.792 / 0.382 | 0.698 / 0.529 | 0.547 |
  | sparse pair | 2 | 30116 | 53 | 0.00176 | 0.00169 | 0.00095 | 0.00228 | 0.00095 | 0.792 / 0.452 | 0.660 / 0.593 | 0.472 |
  | challenge pair | 0 | 30206 | 229 | 0.00752 | 0.00727 | 0.00593 | 0.00480 | 0.00200 | 0.384 / 0.427 | 0.266 / 0.570 | 0.205 |
  | challenge pair | 1 | 30206 | 229 | 0.00752 | 0.01513 | 0.00611 | 0.01892 | 0.00147 | 0.585 / 0.215 | 0.410 / 0.311 | 0.179 |
  | challenge pair | 2 | 30206 | 229 | 0.00752 | 0.01047 | 0.00597 | 0.01059 | 0.00145 | 0.454 / 0.277 | 0.345 / 0.439 | 0.197 |
  | `val-sparse-v2` | 0 | 20092 | 53 | 0.00263 | 0.00189 | 0.00123 | 0.00239 | 0.00115 | 0.811 / 0.537 | 0.717 / 0.704 | 0.642 |
  | `val-sparse-v2` | 1 | 20092 | 53 | 0.00263 | 0.00262 | 0.00136 | 0.00285 | 0.00048 | 0.792 / 0.424 | 0.698 / 0.552 | 0.547 |
  | `val-sparse-v2` | 2 | 20092 | 53 | 0.00263 | 0.00205 | 0.00135 | 0.00239 | 0.00097 | 0.792 / 0.512 | 0.660 / 0.686 | 0.472 |
  | `val-challenge-v2` | 0 | 20075 | 60 | 0.00298 | 0.00283 | 0.00157 | 0.00366 | 0.00159 | 0.850 / 0.447 | 0.667 / 0.588 | 0.533 |
  | `val-challenge-v2` | 1 | 20075 | 60 | 0.00298 | 0.00380 | 0.00159 | 0.00478 | 0.00096 | 0.883 / 0.368 | 0.733 / 0.463 | 0.433 |
  | `val-challenge-v2` | 2 | 20075 | 60 | 0.00298 | 0.00288 | 0.00154 | 0.00338 | 0.00120 | 0.833 / 0.435 | 0.750 / 0.584 | 0.500 |
  | both `val-mpc` | 0 | 20155 | 169 | 0.00831 | 0.00858 | 0.00744 | 0.00468 | 0.00287 | 0.219 / 0.352 | 0.124 / 0.457 | 0.089 |
  | both `val-mpc` | 1 | 20155 | 169 | 0.00831 | 0.01928 | 0.00760 | 0.02480 | 0.00186 | 0.479 / 0.166 | 0.296 / 0.238 | 0.089 |
  | both `val-mpc` | 2 | 20155 | 169 | 0.00831 | 0.01331 | 0.00749 | 0.01326 | 0.00219 | 0.320 / 0.199 | 0.201 / 0.306 | 0.089 |

  Reading: calibration lowers the Brier and the ECE in all 15 rows and brings every row below its base
  rate; before it, 7 of the 15 were above (seed 1 on four selections, seed 2 on the challenge pair and on
  `val-mpc`, seed 0 on `val-mpc`). The gain over the base rate is small where it matters most: on `val-mpc`
  the calibrated Brier is 0.0074–0.0076 against 0.0083, and recall at the remapped threshold is 0.12–0.30,
  against 0.66–0.75 on the v2 sets. The model sees random-policy crashes coming one step ahead and mostly
  misses the planner's own. Recall at 0.5 after calibration on `val-mpc` is 0.089 (15 of 169) on all three
  seeds. Checked at the user's request (per-step probabilities recomputed from the three calibrated
  checkpoints): the equal count is a coincidence, not a wiring error and not a shared group of crashes. The
  three checkpoints have different weights and maps, the probabilities differ on every crash step, and the
  15 are different crashes per seed: 28 crash steps are above 0.5 on at least one seed and only 4 on all
  three. The next crash step below 0.5 is at 0.479 / 0.471 / 0.484, so no tie hides behind the count.
  Before calibration 37 / 81 / 54 crash steps are at or above 0.5 and 21 / 50 / 34 above 0.85 (the latter
  are the ones above `risk_threshold` afterwards, by construction).

  Reported, not judged (21 positives): horizon 20 on the pooled pairs. Horizons 1, 5 and 10 hold 0
  positives in every selection.

  | Data | Seed | Windows | Positives | Brier before | Brier after | R at 0.5 before | R at 0.5 after |
  |---|---|---|---|---|---|---|---|
  | sparse pair | 0 | 1205 | 4 | 0.00434 | 0.00338 | 0.250 | 0.250 |
  | sparse pair | 1 | 1205 | 4 | 0.00332 | 0.00356 | 0.250 | 0.000 |
  | sparse pair | 2 | 1205 | 4 | 0.00388 | 0.00321 | 0.250 | 0.250 |
  | challenge pair | 0 | 1229 | 17 | 0.01679 | 0.01488 | 0.000 | 0.000 |
  | challenge pair | 1 | 1229 | 17 | 0.01989 | 0.01690 | 0.000 | 0.000 |
  | challenge pair | 2 | 1229 | 17 | 0.01641 | 0.01484 | 0.000 | 0.000 |

- Step 4, V-L baseline (`runs/world-v2-matrix/lead-baseline.json`; seed 0 of the phase 02 mixed model,
  `--gated-lead 3`). The full table is `predictions.md` part 2. AUC against early controls / recall at
  leads 1, 3, 5, 10: baseline head 0.877 / 0.544, 0.783 / 0.272, 0.646 / 0.059, 0.553 / 0.072; range rule
  0.998 / 1.000, 0.943 / 0.633, 0.812 / 0.266, 0.694 / 0.108. All eight AUCs equal the rev 3 dry run.
  Bootstrap at `L*` = 3, head minus rule: −0.161 (−0.206, −0.122). The baseline head clears the 0.75 AUC
  bar and misses the 0.40 recall bar; a lead arm has to beat 0.943 to pass condition 3. Baseline sparse
  window alarm rate at `L*`: 0.0045, so the ceiling for an arm's seed mean is 0.0145.
- Step 5: `predictions.md` part 2 written and committed before any training.

### T5 and T7 batteries, second pass (tests `c47b010`)

- T7 (`scripts/world_v2_table.py` at `5f98dd9`): 211 mutants, the 21 known-bads of acceptance 2 among them
  and all killed by the committed tests; 150 killed, 61 survived. Nine tests were added; with them 199 are
  killed and 12 are left, all equivalent or outside the plan's domain (persistence `<= 0`, a lazy name
  pattern under `fullmatch`, unsorted run directories before the final sort, the existence check against the
  same `FileNotFoundError` from `read_text` (3), `exists` for `is_file`, the smaller of total and base
  loss, a Brier fallback behind the same `KeyError`, `abs` of a non-negative gap, `<= 1` distinct weights,
  `main()` without `SystemExit`). `test_markdown_literal` pins the accepted line format (seed count,
  `mean (min to max)`, 3 and 4 decimals), which is more than the plan states. No defect found.
  `test_world_v2_table.py` 19 passed.
- T5: the battery agent started before the session clear also finished (387 mutants at `74f1fd4`, 293 killed
  by the committed 19 tests, 48 of 49 known-bad variants among them). Its 13 test cases (`test_x_*`) were
  appended as well; they kill the one known-bad variant the committed fixture missed (the rule's sparse rate
  computed with the sparse set's own threshold) and leave 10 of its mutants: 3 equivalent, 6 on `None` inputs
  to `verdict`, 1 on when the output refusal fires. `test_lead_time.py` 42 passed, full suite 379 passed.
- Seen by reading, not a plan deviation: `main` takes `np.mean` of the lead-1 AUCs before `verdict`, so a
  `None` AUC raises a `TypeError` there; the `--compare` records at the gated lead are scored twice.

### T9 — W2: rollout 5 vs 10

- Six runs (`runs/world-v2-matrix/w2-rollout{5,10}/seed{0,1,2}`, not tracked): the phase 02 mixed command
  (`--data data/flights-local data/flights-challenge --train-transitions 100000`) with `--val-data` on the
  four planner-like validation directories, `--patience 8 --epochs 100`. All six exited 0, no `Traceback`
  or `Nonfinite` in any log; 441 s wall for training, calibration and five `eval-world` runs each, in
  parallel. 200162 training and 60322 validation transitions and `positive_weight` 20.0 in every run. Every
  calibration was accepted (`a` 0.62–0.70, `b` −2.40 to −3.17). The separate before-calibration `eval-world`
  runs were skipped: the calibrated `forecast.json` carries the uncalibrated block, checked equal in T8.

  | Run | Best epoch (seeds 0 / 1 / 2) | Epochs run | 10-step LiDAR skill, `val-sparse-v2` | 10-step LiDAR skill, `val-challenge-v2` | Calibrated Brier, `val-mpc` |
  |---|---|---|---|---|---|
  | `w2-rollout5` | 35 / 30 / 22 | 43 / 38 / 30 | 0.168 (0.160 to 0.173) | 0.205 (0.201 to 0.208) | 0.00734 (0.00704 to 0.00759) |
  | `w2-rollout10` | 29 / 31 / 36 | 37 / 39 / 44 | 0.202 (0.199 to 0.205) | 0.251 (0.249 to 0.254) | 0.00738 (0.00727 to 0.00757) |
  | `mixed-200k` (reference: 60 epochs, no early stopping) | n/a | 60 | 0.183 (0.180 to 0.186) | 0.223 (0.215 to 0.228) | 0.00751 (0.00744 to 0.00760) |

  Cells are the seed mean (minimum to maximum).
- **Decision by the rule as written (TL W2): rollout 5.** Rollout 10 is better on skill on both v2 sets
  (+0.034 and +0.046, outside both seed ranges) but its seed-mean calibrated Brier is 0.00738 against
  0.00734, so "each at least as good" fails on the third condition. That Brier difference (0.00004) is about
  a tenth of either config's seed range (0.0003 and 0.00055): the rule is decided by noise. Raised with the
  user before T10 starts; T10 waits for the answer.
- Seen beside the decision: with early stopping on the four directories and patience 8, rollout 5 stops at
  epochs 22–35 and has lower 10-step skill than the 60-epoch phase 02 baseline on the same data (0.168
  against 0.183 sparse, 0.205 against 0.223 challenge). Its calibrated Brier on `val-mpc` is slightly lower
  (0.00734 against 0.00751, inside the seed ranges). Validation losses are not comparable between the two
  (different validation sets).
- **User answers (2026-11-27).** W5 and W5-L train with **rollout 5**, the rule as written. The range rule is
  probed as a hover trigger before T10, at lead 3 and clearance below 0.063 m (next section).

### Rule probe — `mpc` vs `mpc+rule` on 50 challenge courses (`predictions.md` part 4)

- Controller: `2f5bbd9` (tests `387f72f`), pre-registered in `08c8a2e`. The first flight crashed at the first
  rule hover after the planner had flown (`RuntimeError: Inplace update to inference tensor`): the `mpc` arm
  had finished its 50 courses, the `mpc+rule` arm had no completed episode. Fixed in `f2c5206` with a
  regression test (the 13 unit tests never hovered after a real planner step); full suite 393 passed. The
  fix changes how the warm start is cleared, not when the rule fires. The probe was then flown again from
  the start; the `mpc` arm's 50 outcomes are identical to the crashed flight's.
- Run: `runs/rule-probe/` (not tracked), baseline `runs/world-matrix/mixed/seed0/world.pt`, validation
  challenge ids 1340000–1340049, `--rule-lead 3 --rule-clearance 0.063`, exit 0, 107 s, 50 rows per arm.

  | Arm | Collision | Success | Timeout | Mean waypoints | Steps flown | Planner fallbacks | Rule hover steps |
  |---|---|---|---|---|---|---|---|
  | `mpc` | 45 | 5 | 0 | 0.54 | 2632 | 31 | 0 |
  | `mpc+rule` | 48 | 2 | 0 | 0.42 | 2583 | 4 | 264 |

  Paired by course: 45 collide in both arms, 2 succeed in both, 3 succeed with `mpc` and collide with
  `mpc+rule`, none the other way (exact two-sided sign test p = 0.25).
- Predictions: R1 holds (45 of 50), R5 holds (the rule fires in 49 of 50 episodes; per episode 0 to 14
  hover steps, median 5). R2, R3 and R4 fail: the rule removed no collision, and nothing became a timeout.
- Every one of the 48 `mpc+rule` collisions happened in an episode where the rule had fired, and the mean
  time to collision is the same in both arms (4.55 s against 4.62 s). So the trigger is not missing the
  approaches; a zero-velocity command for the flagged steps does not stop the collision. The probe does not
  say why (too late to brake at lead 3, or the planner flying back in after each hover); it was not
  designed to separate these. The 3 extra collisions are not distinguishable from chance.
- No gate, shortlist or stage E decision depends on this probe (part 4). The stage E rule arm stays as
  approved unless the user changes it.

### T10 — timing run

- `mixed-400k`, seed 0, 3 epochs, rollout 5, `--val-data` on the four directories, into `/tmp`: 33.5 s
  (11.2 s per epoch, 400264 training transitions, one other core busy), exit 0, no `Traceback` or
  `Nonfinite`.
- Worst case for the 36 runs: 11.2 s × 100 epochs × 36 / 24 cores = 28 min. Expected at the phase 02 best
  epochs (54–59) plus patience 8: 17 to 19 min. The larger configs and 24 runs sharing the machine will
  stretch this (the six T9 runs took 441 s with calibration and evaluation), but nothing near the 2 hour
  limit: T10 proceeds without dropping an arm.

### Rule probe, post hoc — too late to brake, or the planner flying back in (2026-11-27, at the user's instruction)

- Not pre-registered; run after the probe result was known, on the saved probe output only, no new flights.
- **Limit of the logs.** The probe saved positions at 10 Hz and one `rule_hovers` count per episode. It did not
  save observations, attitude or which steps hovered. The rule is therefore reconstructed: layouts regenerated
  from their ids, velocity by central difference of positions, ranges by casting the 32 rays from a level
  drone at yaw 0. Check against the logged counts in the `mpc+rule` arm: 228 reconstructed firings against
  264 logged, correlation 0.94 over the 50 episodes, exact in 19. A second reconstruction (distance to the
  nearest surface instead of rays) gives 248, correlation 0.91, and the same picture below. Step counts here
  are good to about one step, not exact. The analysis script is not in the repository (scratch, untested).
- **Contact.** Both arms collide with the drone's centre 0.062 m from the surface (10–90%: 0.061–0.063), still
  moving at a median 0.34 m/s (`mpc+rule`) and 0.29 m/s (`mpc`).
- **Too late to brake: yes, in every crash.** In 46 of the 48 `mpc+rule` crashes the rule is firing on the
  last decision before impact (48 of 48 with the other reconstruction), and that last alarm began 1 / 2 / 3 /
  4 steps before impact in 6 / 22 / 16 / 3 crashes. At its first step the drone is a median 0.143 m from the
  surface, 0.08 m from contact, closing at 0.38 m/s. Scaling the measured stop (0.150 m from 0.794 m/s)
  linearly gives 0.07 m needed: no margin (median +0.009 m, negative in 18 of 48), and the drone did cover a
  median 0.080 m from onset to impact while hovering. The threshold places the alarm at about the stopping
  distance from steady flight, with nothing for the 0.1 s decision step or for a drone still accelerating.
- **The planner flies back in: yes, in about 60% of the crashes.** 29 of the 48 crashes have at least one
  earlier alarm that did not end in a collision (46 such alarms). These last 2 to 4 steps (1 step in 7 of 46,
  so one braking step is usually not enough to clear the rule), end with the drone a median 0.100 m from the
  surface, 0.04 m from contact, slowed to a median 0.10 m/s, and the next alarm follows a median 8 steps later
  (10–90%: 4–28). The remaining 19 crashes have a single alarm, 2 or 3 steps before impact in 16 of them.
- **The rule did not change how the drone flies near a wall.** Steps within 0.3 m of a surface before the
  crash: median 19 with the rule, 17 without.
- Reading: both mechanisms, as the user expected. A hover at this operating point starts with no margin, and
  when it does stop the drone it parks it 4 cm from contact with the alarm off and the planner free to fly on.
- **Decision (user, 2026-11-27):** the stage E rule arm is not kept as a hover trigger. Its replacement holds
  the stop for several steps, or vetoes only the velocity component toward the flagged surface, with the
  trigger distance set from stopping distance; to be specified with stage E. The lead head is treated with
  caution for the same reason: a better alarm cannot change outcomes through this response. Route subgoals for
  the planner, labelled as using the map, are added as a stage E candidate. The 36 stage W runs finish as
  planned.

### T10 — W5 and W5-L training runs

- 36 runs (`runs/world-v2-matrix/<config>[-lead5|-lead10]/seed{0,1,2}`), rollout 5, `--val-data` on the four
  planner-like directories, `--patience 8 --epochs 100`, at most 24 at a time. All 36 exited 0, 36
  `training.json`, no `Traceback` or `Nonfinite` in any log. Wall 2390 s (40 min): above the 28 min computed
  from the timing run, which was one run on an idle machine (single runs took 830 to 1700 s here).
- Sizes read back from `training.json` (no set was short, nothing topped up); 60322 validation transitions
  in every run:

  | Config | Training transitions | Per source |
  |---|---|---|
  | `mixed-400k` | 400264 | `flights-local` 200068, `flights-challenge` 200196 |
  | `mixed+collision` | 400403 | 150057, 150116, `train-collision-sparse` 50081, `train-collision-challenge` 50149 |
  | `mixed+mpc` | 400242 | 150057, 150116, `mpc-train-sparse` 50055, `mpc-train-challenge` 50014 |
  | `mixed+collision+mpc` | 400461 | 100074, 100088, 50081, 50149, 50055, 50014 |

- `positive_weight` is 20.0 in all 36 runs and `lead_positive_weight` is 20.0 in all 24 lead runs, so the
  configs are comparable on validation loss. No run reached the epoch cap (latest best epoch 53, longest run
  61 epochs).

  | Config | Best epoch (seeds 0 / 1 / 2) | Epochs run | Base validation loss | Lead validation loss |
  |---|---|---|---|---|
  | `mixed-400k` | 20 / 28 / 27 | 28 / 36 / 35 | 0.4974 / 0.5020 / 0.5070 | n/a |
  | `mixed-400k-lead5` | 16 / 17 / 16 | 24 / 25 / 24 | 0.5250 / 0.5326 / 0.5285 | 0.0770 / 0.0826 / 0.0712 |
  | `mixed-400k-lead10` | 16 / 17 / 16 | 24 / 25 / 24 | 0.5277 / 0.5292 / 0.5305 | 0.1270 / 0.1200 / 0.1230 |
  | `mixed+collision` | 32 / 22 / 36 | 40 / 30 / 44 | 0.4894 / 0.4995 / 0.4928 | n/a |
  | `mixed+collision-lead5` | 18 / 18 / 25 | 26 / 26 / 33 | 0.5262 / 0.5228 / 0.5238 | 0.0763 / 0.0734 / 0.0767 |
  | `mixed+collision-lead10` | 14 / 16 / 20 | 22 / 24 / 28 | 0.5392 / 0.5378 / 0.5262 | 0.1234 / 0.1238 / 0.1349 |
  | `mixed+mpc` | 42 / 32 / 46 | 50 / 40 / 54 | 0.3086 / 0.3081 / 0.3043 | n/a |
  | `mixed+mpc-lead5` | 34 / 25 / 36 | 42 / 33 / 44 | 0.3168 / 0.3258 / 0.3176 | 0.0494 / 0.0529 / 0.0481 |
  | `mixed+mpc-lead10` | 33 / 33 / 26 | 41 / 41 / 34 | 0.3193 / 0.3198 / 0.3275 | 0.0970 / 0.0998 / 0.0918 |
  | `mixed+collision+mpc` | 53 / 39 / 34 | 61 / 47 / 42 | 0.3070 / 0.3066 / 0.3096 | n/a |
  | `mixed+collision+mpc-lead5` | 36 / 42 / 40 | 44 / 50 / 48 | 0.3237 / 0.3240 / 0.3213 | 0.0551 / 0.0504 / 0.0497 |
  | `mixed+collision+mpc-lead10` | 36 / 31 / 29 | 44 / 39 / 37 | 0.3253 / 0.3307 / 0.3310 | 0.1044 / 0.1024 / 0.0992 |

  Base loss is `best_val_loss` for a run without a lead head and `best_val_base_loss` for a lead arm; a lead
  arm's total is not shown. Lead losses at 5 and at 10 steps are different targets and are not compared.
- Seen, not yet a verdict (T11 decides on calibrated metrics): the two configs with planner-flown data have
  a base validation loss near 0.31 against 0.49–0.51 without it, far outside the seed ranges. Half of the
  validation transitions are planner-flown, so this is the expected direction. Every lead arm has a higher
  base loss than its config without the head (by 0.01 to 0.04) and stops earlier.
- The `w2-*` runs were moved to `runs/world-v2-w2/` (ignored), as the plan requires before T11.

### T11 steps 1–2 — calibration, W5 table and W3

- 36 checkpoints calibrated on the four planner-like validation directories (`world.pt` → `world-cal.pt`),
  then five `eval-world --split val --max-windows 0` selections each (the two pooled pairs, the two v2 sets,
  both `val-mpc`): 36 `world-cal.pt`, 180 `forecast.json`, every run exited 0, no `Traceback`, `Nonfinite`
  or refusal in any `calibrate.log` or `eval.log`. For a lead arm the fit is of the one-step head only.
  **No calibration was refused**, so no name is excluded under `predictions.md` part 3. Fitted maps
  (seeds 0 / 1 / 2); `b` is negative in all 36:

  | Name | `collision_a` | `collision_b` | `risk_threshold` |
  |---|---|---|---|
  | `mixed-400k` | 0.7822 / 0.7135 / 0.7469 | −2.6872 / −2.4745 / −2.8274 | 0.2091 / 0.2250 / 0.1777 |
  | `mixed-400k-lead5` | 0.7026 / 0.7276 / 0.6836 | −2.6277 / −3.3027 / −2.9995 | 0.1964 / 0.1150 / 0.1402 |
  | `mixed-400k-lead10` | 0.7318 / 0.7847 / 0.7592 | −2.8486 / −3.3639 / −3.1063 | 0.1709 / 0.1189 / 0.1431 |
  | `mixed+collision` | 0.6807 / 0.6855 / 0.7077 | −2.5985 / −3.0540 / −2.8185 | 0.1950 / 0.1341 / 0.1693 |
  | `mixed+collision-lead5` | 0.6450 / 0.7046 / 0.5956 | −3.1324 / −2.6844 / −2.8258 | 0.1178 / 0.1881 / 0.1427 |
  | `mixed+collision-lead10` | 0.7854 / 0.7765 / 0.7361 | −3.1917 / −3.0483 / −2.8531 | 0.1383 / 0.1543 / 0.1713 |
  | `mixed+mpc` | 0.7290 / 0.8192 / 0.7079 | −2.8988 / −2.4049 / −2.7992 | 0.1632 / 0.2721 / 0.1720 |
  | `mixed+mpc-lead5` | 0.7084 / 0.8007 / 0.6940 | −2.4241 / −2.3706 / −2.4705 | 0.2323 / 0.2725 / 0.2198 |
  | `mixed+mpc-lead10` | 0.7837 / 0.8045 / 0.8490 | −2.4808 / −2.4624 / −2.8383 | 0.2458 / 0.2560 / 0.2033 |
  | `mixed+collision+mpc` | 0.6713 / 0.7676 / 0.7512 | −2.7708 / −2.1275 / −2.7362 | 0.1671 / 0.3109 / 0.1926 |
  | `mixed+collision+mpc-lead5` | 0.7187 / 0.6544 / 0.6482 | −2.2039 / −2.5260 / −2.6819 | 0.2774 / 0.1993 / 0.1740 |
  | `mixed+collision+mpc-lead10` | 0.7948 / 0.8098 / 0.8639 | −2.6328 / −2.2994 / −2.6506 | 0.2220 / 0.2901 / 0.2401 |

- The W5 table (`scripts/world_v2_table.py` → `runs/world-v2-matrix/table.json` and `table.md`, copied
  unchanged; cells are the seed mean with minimum to maximum; skill is the 10-step LiDAR skill, Brier the
  calibrated one-step Brier on both `val-mpc`). `positive_weight` is 20.0 in every run of every row.

  | name | seeds | skill val-sparse-v2 | skill val-challenge-v2 | Brier | val loss without lead term | shortlist |
  |---|---|---|---|---|---|---|
  | mixed+collision | 3 | 0.187 (0.182 to 0.192) | 0.237 (0.232 to 0.241) | 0.0069 (0.0069 to 0.0070) | 0.494 (0.489 to 0.499) |  |
  | mixed+collision+mpc | 3 | 0.200 (0.196 to 0.203) | 0.233 (0.231 to 0.237) | 0.0046 (0.0045 to 0.0047) | 0.308 (0.307 to 0.310) | yes |
  | mixed+collision+mpc-lead10 | 3 | 0.172 (0.161 to 0.178) | 0.210 (0.202 to 0.216) | 0.0048 (0.0047 to 0.0048) | 0.329 (0.325 to 0.331) |  |
  | mixed+collision+mpc-lead5 | 3 | 0.181 (0.174 to 0.186) | 0.221 (0.215 to 0.225) | 0.0048 (0.0048 to 0.0050) | 0.323 (0.321 to 0.324) |  |
  | mixed+collision-lead10 | 3 | 0.168 (0.165 to 0.172) | 0.206 (0.204 to 0.210) | 0.0073 (0.0072 to 0.0075) | 0.534 (0.526 to 0.539) |  |
  | mixed+collision-lead5 | 3 | 0.168 (0.160 to 0.175) | 0.218 (0.211 to 0.226) | 0.0074 (0.0073 to 0.0076) | 0.524 (0.523 to 0.526) |  |
  | mixed+mpc | 3 | 0.193 (0.180 to 0.199) | 0.227 (0.224 to 0.230) | 0.0047 (0.0045 to 0.0048) | 0.307 (0.304 to 0.309) | yes |
  | mixed+mpc-lead10 | 3 | 0.175 (0.166 to 0.182) | 0.212 (0.208 to 0.215) | 0.0048 (0.0046 to 0.0050) | 0.322 (0.319 to 0.327) |  |
  | mixed+mpc-lead5 | 3 | 0.180 (0.176 to 0.182) | 0.216 (0.213 to 0.218) | 0.0048 (0.0047 to 0.0048) | 0.320 (0.317 to 0.326) |  |
  | mixed-200k | 3 | 0.183 (0.180 to 0.186) | 0.223 (0.215 to 0.228) | 0.0075 (0.0074 to 0.0076) | 0.254 (0.251 to 0.256) |  |
  | mixed-400k | 3 | 0.175 (0.174 to 0.177) | 0.224 (0.223 to 0.226) | 0.0069 (0.0068 to 0.0070) | 0.502 (0.497 to 0.507) |  |
  | mixed-400k-lead10 | 3 | 0.156 (0.151 to 0.162) | 0.205 (0.202 to 0.206) | 0.0074 (0.0072 to 0.0076) | 0.529 (0.528 to 0.530) |  |
  | mixed-400k-lead5 | 3 | 0.155 (0.143 to 0.163) | 0.206 (0.202 to 0.210) | 0.0072 (0.0069 to 0.0074) | 0.529 (0.525 to 0.533) |  |

  The `val loss without lead term` column decides nothing, and the `mixed-200k` value in it is on a
  different validation set (phase 02's) and is not comparable with the other rows.
- Seen in the table:
  - Planner-flown training data is what moves the Brier on planner-flown validation data: 0.0046–0.0047
    with it against 0.0069 without, a gap ten times any seed range. Collision-rich data alone leaves it
    where it was (0.00695 against 0.00694).
  - Twice the random-policy data does not buy skill under early stopping: `mixed-400k` stops at epochs
    20–28 and is at 0.175 / 0.224 against 0.183 / 0.223 for the 60-epoch `mixed-200k` reference.
  - Every lead arm has lower 10-step skill than its config without the head, by 0.011 to 0.031 on each
    set, and a Brier that is equal or slightly worse. The lead head costs the rest of the model something;
    whether it buys lead time is step 4.
- W3 on both `val-mpc` (`one_step_collision_all_transitions`, the only block judged; 20155 transitions,
  169 positives, base-rate Brier 0.00831; seed mean with minimum to maximum; "R / P" is recall /
  precision, after calibration read at the checkpoint's `risk_threshold`; recall at 0.5 after calibration
  is shown for continuity and nothing is judged on it):

  | Name | Brier before | Brier after | ECE after | R / P at `risk_threshold` after | R at 0.5 after |
  |---|---|---|---|---|---|
  | `mixed-400k` | 0.01833 (0.01611 to 0.02033) | 0.00694 (0.00682 to 0.00704) | 0.00155 | 0.312 (0.296 to 0.337) / 0.368 (0.329 to 0.388) | 0.136 |
  | `mixed-400k-lead5` | 0.02875 (0.02112 to 0.03609) | 0.00720 (0.00694 to 0.00744) | 0.00141 | 0.398 (0.325 to 0.497) / 0.243 (0.223 to 0.279) | 0.081 |
  | `mixed-400k-lead10` | 0.03768 (0.03015 to 0.04390) | 0.00745 (0.00719 to 0.00763) | 0.00192 | 0.371 (0.314 to 0.438) / 0.201 (0.187 to 0.218) | 0.095 |
  | `mixed+collision` | 0.02115 (0.01519 to 0.02782) | 0.00695 (0.00685 to 0.00704) | 0.00154 | 0.355 (0.296 to 0.385) / 0.314 (0.235 to 0.397) | 0.114 |
  | `mixed+collision-lead5` | 0.02654 (0.02352 to 0.02955) | 0.00739 (0.00727 to 0.00758) | 0.00186 | 0.363 (0.337 to 0.385) / 0.236 (0.204 to 0.284) | 0.051 |
  | `mixed+collision-lead10` | 0.03337 (0.02883 to 0.03919) | 0.00735 (0.00717 to 0.00748) | 0.00182 | 0.353 (0.337 to 0.361) / 0.233 (0.196 to 0.269) | 0.063 |
  | `mixed+mpc` | 0.01075 (0.00903 to 0.01187) | 0.00465 (0.00454 to 0.00481) | 0.00099 | 0.633 (0.562 to 0.698) / 0.550 (0.514 to 0.605) | 0.428 |
  | `mixed+mpc-lead5` | 0.00954 (0.00861 to 0.01003) | 0.00480 (0.00475 to 0.00482) | 0.00128 | 0.586 (0.556 to 0.609) / 0.598 (0.559 to 0.662) | 0.355 |
  | `mixed+mpc-lead10` | 0.01214 (0.00922 to 0.01518) | 0.00485 (0.00456 to 0.00503) | 0.00141 | 0.625 (0.604 to 0.669) / 0.533 (0.487 to 0.618) | 0.418 |
  | `mixed+collision+mpc` | 0.00989 (0.00733 to 0.01167) | 0.00463 (0.00453 to 0.00474) | 0.00112 | 0.629 (0.568 to 0.692) / 0.582 (0.525 to 0.691) | 0.410 |
  | `mixed+collision+mpc-lead5` | 0.01055 (0.00891 to 0.01172) | 0.00485 (0.00477 to 0.00498) | 0.00106 | 0.639 (0.574 to 0.675) / 0.526 (0.489 to 0.588) | 0.404 |
  | `mixed+collision+mpc-lead10` | 0.01182 (0.00960 to 0.01332) | 0.00479 (0.00473 to 0.00482) | 0.00137 | 0.633 (0.562 to 0.686) / 0.544 (0.524 to 0.579) | 0.416 |

  The same block on the two v2 sets, for the four configs without a lead head (20092 transitions and 53
  positives, base rate 0.00263; 20075 and 60, base rate 0.00298):

  | Name | `val-sparse-v2` Brier after | R / P at `risk_threshold` | `val-challenge-v2` Brier after | R / P at `risk_threshold` |
  |---|---|---|---|---|
  | `mixed-400k` | 0.00114 | 0.792 / 0.621 | 0.00129 | 0.767 / 0.569 |
  | `mixed+collision` | 0.00132 | 0.774 / 0.588 | 0.00133 | 0.811 / 0.518 |
  | `mixed+mpc` | 0.00102 | 0.830 / 0.662 | 0.00119 | 0.828 / 0.601 |
  | `mixed+collision+mpc` | 0.00126 | 0.742 / 0.599 | 0.00129 | 0.789 / 0.574 |

  Reading: after calibration the Brier is below the base rate in all 180 name × seed × selection rows
  (before it, every seed of every config without planner-flown data is above the base rate on `val-mpc`).
  On `val-mpc`, recall at the remapped threshold doubles with planner-flown training data, 0.31–0.36 →
  0.63, with precision up from 0.31–0.37 to 0.55–0.58. On the v2 sets the four configs differ little (recall
  0.74–0.83) and in no consistent order. More than a third of the planner's own crashes are still not
  flagged one step ahead by the best configs.
- Reported, not judged: horizon 20 on the pooled pairs (4 positives in 1205 windows on the sparse pair, 17
  in 1229 on the challenge pair; horizons 1, 5 and 10 hold 0 positives in every selection and run).
  Calibrated Brier over the 36 runs: 0.0022–0.0077 on the sparse pair and 0.0132–0.0224 on the challenge
  pair, against 0.0138 for the three `mixed-400k` seeds there; recall at 0.5 after calibration is 0 to 3 of
  17 on the challenge pair. The configs with planner-flown data have the higher horizon-20 Brier on the
  challenge pair (0.0140–0.0170 without a lead head, against 0.0132–0.0146).

### T11 step 2 — shortlist and P3–P5

- **Shortlist (the rule of `predictions.md` part 1, as `shortlist()` computes it): `mixed+collision+mpc`
  and `mixed+mpc`.** Candidates are the four configs without a lead head. Best seed-mean skill is 0.200 on
  `val-sparse-v2` (`mixed+collision+mpc`) and 0.237 on `val-challenge-v2` (`mixed+collision`). Nobody is
  excluded: the largest shortfall is `mixed-400k` on `val-sparse-v2`, 0.025 below the best, inside the
  0.03. Ranking by seed-mean calibrated Brier on `val-mpc`: `mixed+collision+mpc` 0.00463, `mixed+mpc`
  0.00465, `mixed-400k` 0.00694, `mixed+collision` 0.00695. One distinct `positive_weight` (20.0).
- The order inside the shortlist (0.00463 against 0.00465) is a tenth of either seed range and means
  nothing; the cut between the second and the third place (0.00465 against 0.00694) is ten seed ranges
  wide. Both shortlisted configs are the ones trained on planner-flown data.
- **P3 holds**, **P4 holds**, **P5 holds**; the numbers are on the `Result:` lines of `predictions.md`
  part 1.

### T11 steps 3–5 — ensemble thresholds, V-L verdicts, figures

- Step 3, `calibrate --ensemble` (three calibrated seeds, both `val-mpc` directories, 20155 transitions,
  quantile rule; `runs/world-v2-matrix/<name>/ensemble.json`). Both exited 0.

  | Name | Ensemble `risk_threshold` | Target fraction | Achieved fraction |
  |---|---|---|---|
  | `mixed+collision+mpc` | 0.2054 | 0.00929 | 0.00928 |
  | `mixed+mpc` | 0.2076 | 0.00976 | 0.00977 |

- Step 4, V-L (`scripts/lead_time.py`, 8 arms × 3 seeds against the same config's three one-step seeds,
  `--gated-lead 3`, `--baseline-json runs/world-v2-matrix/lead-baseline.json`; output
  `runs/world-v2-matrix/<name>-lead<k>/lead-time.json`). All 8 exited 0, no `Traceback` in any log, 2000 of
  2000 bootstrap resamples used everywhere. `val-mpc-challenge`: 180 episodes, 169 with a crash, 11 without,
  no label violation; at `L*` = 3 that is 169 crash windows, 5252 early-control windows (124 episodes) and
  1146 no-crash windows (11 episodes). Range rule at `L*`: AUC 0.943, recall 0.633, as in `predictions.md`
  part 2. Cells are the seed mean; intervals are the 95% paired episode bootstrap.

  **Verdict table** (conditions as in `predictions.md` part 1; the sparse ceiling is 0.0145 for the seed mean
  and 0.05 for any seed):

  | Arm | AUC vs early / recall at `L*` | 1: AUC ≥ 0.75 and recall ≥ 0.40 | 2: arm − one-step comparison | 3: arm − range rule | 4: sparse window alarm rate (mean; max seed) | Guard: `AUC_1` arm / comparison | Passed |
  |---|---|---|---|---|---|---|---|
  | `mixed-400k-lead5` | 0.896 / 0.523 | pass | +0.047 (0.028, 0.068) pass | −0.047 (−0.071, −0.023) fail | 0.0004; 0.0006 pass | 0.898 / 0.920 pass | no |
  | `mixed-400k-lead10` | 0.864 / 0.432 | pass | +0.015 (−0.007, 0.039) fail | −0.080 (−0.106, −0.052) fail | 0.0000; 0.0001 pass | 0.862 / 0.920 fail | no |
  | `mixed+collision-lead5` | 0.892 / 0.493 | pass | +0.051 (0.033, 0.069) pass | −0.051 (−0.072, −0.029) fail | 0.0001; 0.0001 pass | 0.905 / 0.931 pass | no |
  | `mixed+collision-lead10` | 0.863 / 0.391 | fail (recall) | +0.021 (−0.001, 0.043) fail | −0.080 (−0.106, −0.055) fail | 0.0000; 0.0000 pass | 0.862 / 0.931 fail | no |
  | `mixed+mpc-lead5` | 0.964 / 0.826 | pass | +0.025 (0.013, 0.038) pass | +0.021 (0.006, 0.037) pass | 0.0005; 0.0009 pass | 0.973 / 0.986 pass | **yes** |
  | `mixed+mpc-lead10` | 0.949 / 0.732 | pass | +0.009 (−0.007, 0.026) fail | +0.005 (−0.012, 0.022) fail | 0.0000; 0.0000 pass | 0.956 / 0.986 pass | no |
  | `mixed+collision+mpc-lead5` | 0.967 / 0.862 | pass | +0.026 (0.015, 0.037) pass | +0.024 (0.009, 0.040) pass | 0.0002; 0.0003 pass | 0.974 / 0.986 pass | **yes** |
  | `mixed+collision+mpc-lead10` | 0.954 / 0.724 | pass | +0.013 (−0.000, 0.025) fail | +0.011 (−0.006, 0.027) fail | 0.0000; 0.0001 pass | 0.965 / 0.986 pass | no |

  **Two arms pass V-L: `mixed+mpc-lead5` and `mixed+collision+mpc-lead5`.** Both are lead-5 heads on the two
  shortlisted configs, and both beat the range rule (condition 3) by about 0.02 AUC with the interval above
  zero. No calibration was refused, so neither is excluded under `predictions.md` part 3.

  Not gated, at `L*` = 3 (seed mean with minimum to maximum). AUC against no-crash controls: 169 crash
  windows against 1146 windows from 11 episodes. Transfer on `val-challenge-v2`: 60 crash windows (60
  episodes), 2977 early-control windows (42 episodes), 15386 no-crash windows (81 episodes), threshold from
  that set's own controls.

  | Scorer | AUC vs no-crash controls | Sparse episode alarm rate (109 episodes) | Transfer AUC vs early | Transfer AUC vs no-crash | Transfer recall |
  |---|---|---|---|---|---|
  | range rule | 0.972 | 0.0183 | 0.987 | 0.997 | 0.983 |
  | `mixed-400k` (one-step) | 0.957 (0.954 to 0.961) | 0.0826 (0.0550 to 0.1101) | 0.986 (0.985 to 0.986) | 0.993 (0.992 to 0.993) | 0.983 |
  | `mixed-400k-lead5` | 0.966 (0.964 to 0.969) | 0.0306 (0.0183 to 0.0459) | 0.989 (0.988 to 0.990) | 0.999 (0.998 to 0.999) | 0.983 |
  | `mixed-400k-lead10` | 0.970 (0.966 to 0.974) | 0.0031 (0.0000 to 0.0092) | 0.986 (0.983 to 0.988) | 1.000 (0.999 to 1.000) | 0.989 |
  | `mixed+collision` (one-step) | 0.940 (0.934 to 0.947) | 0.0734 (0.0367 to 0.1284) | 0.986 (0.984 to 0.988) | 0.993 (0.992 to 0.993) | 0.961 |
  | `mixed+collision-lead5` | 0.968 (0.963 to 0.972) | 0.0061 (0.0000 to 0.0092) | 0.984 (0.983 to 0.987) | 0.995 (0.993 to 0.997) | 0.978 |
  | `mixed+collision-lead10` | 0.974 (0.971 to 0.978) | 0.0000 | 0.973 (0.967 to 0.976) | 0.997 (0.995 to 0.997) | 0.978 |
  | `mixed+mpc` (one-step) | 0.958 (0.952 to 0.962) | 0.0306 (0.0275 to 0.0367) | 0.992 (0.991 to 0.993) | 0.997 (0.997 to 0.998) | 0.978 |
  | `mixed+mpc-lead5` | 0.970 (0.963 to 0.979) | 0.0122 (0.0000 to 0.0183) | 0.989 (0.987 to 0.991) | 0.998 (0.997 to 0.999) | 0.983 |
  | `mixed+mpc-lead10` | 0.960 (0.958 to 0.963) | 0.0000 | 0.978 (0.974 to 0.982) | 0.998 (0.997 to 0.999) | 0.983 |
  | `mixed+collision+mpc` (one-step) | 0.955 (0.941 to 0.967) | 0.0703 (0.0367 to 0.1284) | 0.990 (0.987 to 0.992) | 0.995 (0.993 to 0.997) | 0.972 |
  | `mixed+collision+mpc-lead5` | 0.976 (0.973 to 0.980) | 0.0092 (0.0000 to 0.0183) | 0.981 (0.978 to 0.985) | 0.990 (0.988 to 0.994) | 0.967 |
  | `mixed+collision+mpc-lead10` | 0.959 (0.952 to 0.968) | 0.0031 (0.0000 to 0.0092) | 0.960 (0.958 to 0.963) | 0.977 (0.972 to 0.982) | 0.950 |

  Seen in the two tables:
  - Planner-flown training data does most of the work, not the lead head. The one-step heads of `mixed+mpc`
    and `mixed+collision+mpc`, with no lead head, already score 0.939 and 0.941 against early controls at
    `L*` with recall 0.744 and 0.728, level with the rule's 0.943 / 0.633 (no bootstrap was run for that
    pair). Without planner-flown data the one-step heads are at 0.842–0.848 / 0.34. The lead-5 head adds
    0.025 AUC and about 0.1 recall on top.
  - Lead 5 beats lead 10 on every config, at the gated lead of 3. No lead-10 arm beats its own one-step
    comparison, and the two lead-10 arms without planner-flown data also fail the guard (`AUC_1` 0.862
    against 0.920 and 0.931).
  - No arm is anywhere near the false-alarm ceiling: the highest seed is 0.0009 against 0.05, and every arm
    alarms less often on `val-mpc-sparse` than its one-step comparison.
  - Transfer on `val-challenge-v2` separates nothing (every scorer is at 0.96–0.99 against early controls),
    and the lead arms on `mixed+collision+mpc` are slightly below their one-step comparison there.
  - The cost stands as in step 2: every lead arm has 0.011–0.031 lower 10-step skill than its config.
  - What this does not show (`predictions.md` part 1): the arms warn in time along flown actions. The rule
    probe showed a warning that fired in every crash and prevented none, so whether a better alarm changes
    flight outcomes depends on the response and is a stage E question.

- Step 5, figures. Figure 1 is `crash_risk.png` (above). The generator for figures 2 and 3,
  `stage_w_figures.py`, is a scratch script and is not in the repository; it reads the committed
  `forecast.json` files and `table.json`.

  ![One-step crash risk on planner-flown validation data, before and after calibration](reliability.png)

  Figure 2. Reliability of the one-step crash probability on both `val-mpc` sets (20155 transitions, 169
  crashes, three seeds pooled per bin), before and after calibration, for the `mixed-200k` baseline and
  `mixed+collision+mpc`. Open markers are bins with fewer than 30 transitions.

  ![10-step LiDAR skill and calibrated Brier per config](w5_configs.png)

  Figure 3. 10-step LiDAR skill on the two v2 validation sets and calibrated one-step Brier on `val-mpc`
  per config: seed mean with the lowest-to-highest seed range.

### Veto gate check (provisional) — would a velocity veto block gate passes? (`scripts/veto_gate_check.py`)

Asked for by the user (approval amendments 2 and 3) before the veto is specified: how often would the
trigger fire while a pilot that passes gates is passing one? The script reads logged validation episodes
only. It flies nothing and refuses test data. Every number below is in
`runs/world-v2-matrix/veto-gate-check.json`. The script has no tests; it was reviewed by reading it against
`dreamnav/env.py` and `dreamnav/layouts.py` (room boxes, ray directions, observation layout, gate rows) and
re-run from the repository, which reproduced the first run exactly. The stopping distance in it is the
single measured point (0.150 m from 0.794 m/s), scaled two ways, so everything here is provisional until
stage E measures stopping distance at several speeds.

- Data. `astar`: the 81 `pilot == astar` episodes of `data/val-challenge-v2/val` (15872 steps, no crash, 103
  gates, 103 passes). MPC: the 180 episodes of `data/val-mpc-challenge/val` (10131 steps, 169 crashes, 207
  gates, 11 passes). True clearance is the distance from the drone centre to the nearest box surface (room
  and obstacles as stored in each episode). A gate pass is a crossing of the wall plane inside the opening,
  with a window of 5 steps either side.
- Where the pilots fly. Steps with true clearance under 0.30 m / 0.25 m: `astar` 2.02% / 0.37%, MPC 41.6% /
  33.4%. By the smallest LiDAR range the same counts are 0.76% / 0.26% and 38.7% / 30.5%, so the earlier
  "under 1%" for `astar` was the LiDAR figure; the true-geometry figure is 2.0%. Smallest true clearance
  during a pass (median / 10th percentile / minimum): `astar` 0.315 / 0.259 / 0.204 m, MPC 0.128 / 0.078 /
  0.070 m. Gates are 0.7–1.0 m wide in walls 0.12 m thick, and `astar` plans with 0.30 m inflation. Of the
  169 MPC crashes, 78 end nearest a gate wall and 91 nearest another surface.
- Triggers on true geometry (margin 0.05 m), passes with at least one firing step:

  | trigger | `astar` passes | MPC passes | MPC steps firing |
  |---|---|---|---|
  | fixed 0.25 m | 8/103 | 11/11 | 33.4% |
  | fixed 0.30 m | 43/103 | 11/11 | 41.6% |
  | closing speed toward the nearest surface, linear stop | 1/103 | 9/11 | 16.7% |
  | closing speed toward the nearest surface, squared stop | 0/103 | 8/11 | 13.5% |
  | horizontal speed, linear stop | 35/103 | 11/11 | 37.9% |
  | horizontal speed, squared stop | 18/103 | 11/11 | 34.5% |

  A fixed distance or a speed that ignores direction fires on a large share of `astar`'s passes. Closing
  speed does not: a drone flying through an opening moves along the wall faces, not toward them.
- Gap between the smallest LiDAR range and the true clearance (LiDAR reads long because 32 rays miss
  corners and edges between them; it reads short on at most 0.05% of steps):

  | steps | n | median | p90 | p95 | p99 |
  |---|---|---|---|---|---|
  | `astar`, true < 0.5 m | 7100 | 0.056 | 0.213 | 0.352 | 0.927 |
  | `astar`, true < 0.3 m | 320 | 0.038 | 0.403 | 0.628 | 1.107 |
  | MPC, true < 0.5 m | 6274 | 0.010 | 0.057 | 0.108 | 0.200 |
  | MPC, true < 0.3 m | 4218 | 0.007 | 0.030 | 0.055 | 0.123 |
  | pooled, true < 0.5 m | 13374 | 0.017 | 0.165 | 0.226 | 0.730 |
  | pooled, true < 0.3 m | 4538 | 0.008 | 0.043 | 0.081 | 0.318 |

  The floor or ceiling is never the nearest surface on these steps.
- The trigger as the user defined it, on the logged LiDAR: for each ray `v_i` = the velocity component along
  the ray (zero if receding); it fires if any ray has range < 0.062 + stop(`v_i`) + 0.1 `v_i` + margin (0.1
  `v_i` is one decision step of delay). Margins: the 0.05 m placeholder, and the pooled p90 and p95 of the
  gap inside 0.5 m.

  | stop | margin (m) | `astar` passes firing | `astar` pass-window steps | `astar` all steps | MPC passes firing | MPC all steps | crashes with the trigger on at the last step | run began 1 / 2 / 3 / 4 / 5+ steps before the end |
  |---|---|---|---|---|---|---|---|---|
  | linear | 0.05 | 0/103 | 0% | 0.20% | 6/11 | 17.3% | 169/169 | 0 / 28 / 56 / 36 / 49 |
  | linear | 0.165 | 21/103 | 2.5% | 0.60% | 11/11 | 38.1% | 169/169 | 0 / 2 / 16 / 18 / 133 |
  | linear | 0.226 | 52/103 | 9.0% | 1.86% | 11/11 | 47.1% | 169/169 | 0 / 0 / 7 / 11 / 151 |
  | squared | 0.05 | 0/103 | 0% | 0.19% | 4/11 | 13.7% | 169/169 | 1 / 48 / 47 / 33 / 40 |
  | squared | 0.165 | 7/103 | 0.9% | 0.43% | 11/11 | 36.1% | 169/169 | 0 / 3 / 20 / 16 / 130 |
  | squared | 0.226 | 36/103 | 5.7% | 1.21% | 11/11 | 45.6% | 169/169 | 0 / 0 / 6 / 15 / 148 |

Seen:
- At the 0.05 m margin the per-ray trigger leaves every `astar` pass alone and is on at the last step of
  every MPC crash, on about one MPC step in six.
- A margin from the pooled p90 gap (0.165 m) fires on 21 or 7 of `astar`'s 103 passes and on all 11 of
  MPC's; the p95 margin fires on a third to a half of `astar`'s. The pooled gap is dominated by `astar`
  steps, where the drone is beside a wall edge that the rays miss. The MPC steps near a surface, which are
  the ones the veto is for, have a p90 gap of 0.057 m.
- The veto would have been on during 4 to 6 of MPC's 11 logged passes at the smallest margin and during all
  of them at the larger ones, so successes lost have to be counted separately from collisions prevented when
  it flies.
- This table does not choose between the linear and the squared stopping distance (user, amendment 3): both
  rest on one measured point. It also says nothing about what the drone does once the veto is on; these are
  logged flights, and a veto changes the flight from its first firing.

### T11 step 6 — test sets, read once

- Run after the shortlist and the V-L verdicts were committed (`2364849`). `eval-world --split test
  --max-windows 0` on each of the 39 calibrated checkpoints (13 names × 3 seeds) for `test-sparse-v2`,
  `test-challenge-v2`, both `test-mpc` directories together, `test-collision-sparse` and
  `test-collision-challenge`: 195 `forecast.json`, all exit 0, no `Traceback`. The first batch looked for
  `world-cal.pt` under `mixed-200k`, whose calibrated checkpoint is `world.pt` (calibrated in place in T8),
  so those 15 evaluations failed on the missing file before reading any data and were run once afterwards
  with the right name. No test set was evaluated twice by any checkpoint. Nothing below changes the
  shortlist or a verdict; those were fixed on validation data.
- 10-step LiDAR skill, seed mean (lowest to highest seed), with the validation seed mean beside it:

  | Name | `test-sparse-v2` | `val-sparse-v2` | `test-challenge-v2` | `val-challenge-v2` |
  |---|---|---|---|---|
  | `mixed-200k` | 0.180 (0.169 to 0.189) | 0.183 | 0.223 (0.217 to 0.232) | 0.223 |
  | `mixed-400k` | 0.181 (0.179 to 0.183) | 0.175 | 0.227 (0.224 to 0.231) | 0.224 |
  | `mixed-400k-lead5` | 0.160 (0.152 to 0.164) | 0.155 | 0.209 (0.208 to 0.210) | 0.206 |
  | `mixed-400k-lead10` | 0.158 (0.150 to 0.162) | 0.156 | 0.210 (0.208 to 0.211) | 0.205 |
  | `mixed+collision` | 0.189 (0.183 to 0.197) | 0.187 | 0.241 (0.235 to 0.248) | 0.237 |
  | `mixed+collision-lead5` | 0.167 (0.162 to 0.175) | 0.168 | 0.222 (0.211 to 0.233) | 0.218 |
  | `mixed+collision-lead10` | 0.163 (0.156 to 0.169) | 0.168 | 0.210 (0.206 to 0.214) | 0.206 |
  | `mixed+mpc` | 0.194 (0.180 to 0.205) | 0.193 | 0.227 (0.218 to 0.236) | 0.227 |
  | `mixed+mpc-lead5` | 0.183 (0.180 to 0.186) | 0.180 | 0.219 (0.218 to 0.221) | 0.216 |
  | `mixed+mpc-lead10` | 0.175 (0.172 to 0.179) | 0.175 | 0.216 (0.213 to 0.221) | 0.212 |
  | `mixed+collision+mpc` | 0.201 (0.199 to 0.204) | 0.200 | 0.235 (0.231 to 0.243) | 0.233 |
  | `mixed+collision+mpc-lead5` | 0.184 (0.176 to 0.187) | 0.181 | 0.225 (0.224 to 0.226) | 0.221 |
  | `mixed+collision+mpc-lead10` | 0.176 (0.171 to 0.181) | 0.172 | 0.214 (0.206 to 0.222) | 0.210 |

  Every test mean is within 0.006 of its validation mean. The best config per set is the same
  (`mixed+collision+mpc` on sparse, `mixed+collision` on challenge), the largest shortfall of a candidate
  is 0.020 (`mixed-400k` on sparse, inside the 0.03 of the shortlist rule), and every lead arm is again
  below its own config.
- W3 on `test-mpc` (both directories; 20078 transitions, 212 crashes, base-rate Brier 0.01045), read as in
  step 2: the all-transition one-step block only. Horizon 20 has 15 positive windows of 701 and is
  reported, not judged.

  | Name | Brier, uncalibrated | Brier, calibrated | ECE, calibrated | Recall / precision at `risk_threshold` | Recall at 0.5, uncalibrated | h20 calibrated Brier (not judged) | Seeds at or above the base rate |
  |---|---|---|---|---|---|---|---|
  | `mixed-200k` | 0.01551 (0.01020 to 0.02127) | 0.00963 (0.00955 to 0.00969) | 0.00435 (0.00367 to 0.00519) | 0.154 (0.075 to 0.255) / 0.287 (0.236 to 0.372) | 0.296 (0.189 to 0.429) | 0.02155 (0.02124 to 0.02179) | 0 |
  | `mixed-400k` | 0.02066 (0.01875 to 0.02301) | 0.00911 (0.00897 to 0.00921) | 0.00316 (0.00282 to 0.00353) | 0.270 (0.255 to 0.297) / 0.343 (0.304 to 0.393) | 0.546 (0.495 to 0.618) | 0.02139 (0.02138 to 0.02140) | 0 |
  | `mixed-400k-lead5` | 0.03134 (0.02477 to 0.03830) | 0.00925 (0.00901 to 0.00947) | 0.00305 (0.00243 to 0.00398) | 0.338 (0.278 to 0.420) / 0.238 (0.218 to 0.272) | 0.585 (0.481 to 0.665) | 0.02176 (0.02139 to 0.02244) | 0 |
  | `mixed-400k-lead10` | 0.04042 (0.03239 to 0.04683) | 0.00957 (0.00945 to 0.00978) | 0.00302 (0.00247 to 0.00407) | 0.316 (0.203 to 0.420) / 0.195 (0.182 to 0.210) | 0.618 (0.505 to 0.722) | 0.02168 (0.02139 to 0.02209) | 0 |
  | `mixed+collision` | 0.02266 (0.01561 to 0.02842) | 0.00906 (0.00887 to 0.00922) | 0.00373 (0.00308 to 0.00442) | 0.300 (0.222 to 0.387) / 0.304 (0.281 to 0.351) | 0.539 (0.481 to 0.627) | 0.02169 (0.02138 to 0.02228) | 0 |
  | `mixed+collision-lead5` | 0.02574 (0.02394 to 0.02702) | 0.00924 (0.00919 to 0.00928) | 0.00361 (0.00334 to 0.00410) | 0.294 (0.259 to 0.316) / 0.262 (0.243 to 0.271) | 0.547 (0.542 to 0.552) | 0.02174 (0.02141 to 0.02213) | 0 |
  | `mixed+collision-lead10` | 0.03328 (0.02907 to 0.03587) | 0.00931 (0.00921 to 0.00947) | 0.00304 (0.00268 to 0.00342) | 0.296 (0.255 to 0.344) / 0.247 (0.219 to 0.279) | 0.572 (0.533 to 0.613) | 0.02180 (0.02150 to 0.02200) | 0 |
  | `mixed+mpc` | 0.01256 (0.01151 to 0.01336) | 0.00593 (0.00588 to 0.00597) | 0.00179 (0.00133 to 0.00221) | 0.638 (0.608 to 0.656) / 0.553 (0.519 to 0.597) | 0.818 (0.774 to 0.844) | 0.02211 (0.02001 to 0.02384) | 0 |
  | `mixed+mpc-lead5` | 0.01135 (0.01050 to 0.01255) | 0.00624 (0.00610 to 0.00638) | 0.00219 (0.00208 to 0.00238) | 0.582 (0.519 to 0.623) / 0.574 (0.527 to 0.621) | 0.808 (0.764 to 0.840) | 0.02484 (0.02337 to 0.02595) | 0 |
  | `mixed+mpc-lead10` | 0.01403 (0.01166 to 0.01747) | 0.00611 (0.00602 to 0.00622) | 0.00128 (0.00090 to 0.00182) | 0.619 (0.571 to 0.679) / 0.546 (0.503 to 0.571) | 0.822 (0.797 to 0.858) | 0.02513 (0.02139 to 0.02897) | 0 |
  | `mixed+collision+mpc` | 0.01093 (0.00913 to 0.01295) | 0.00613 (0.00593 to 0.00642) | 0.00256 (0.00210 to 0.00293) | 0.593 (0.505 to 0.693) / 0.587 (0.546 to 0.609) | 0.799 (0.726 to 0.854) | 0.02590 (0.02192 to 0.02857) | 0 |
  | `mixed+collision+mpc-lead5` | 0.01135 (0.01034 to 0.01249) | 0.00626 (0.00623 to 0.00630) | 0.00238 (0.00188 to 0.00307) | 0.627 (0.575 to 0.679) / 0.552 (0.520 to 0.581) | 0.813 (0.788 to 0.825) | 0.02437 (0.02304 to 0.02636) | 0 |
  | `mixed+collision+mpc-lead10` | 0.01286 (0.01121 to 0.01371) | 0.00606 (0.00595 to 0.00614) | 0.00157 (0.00134 to 0.00176) | 0.613 (0.585 to 0.632) / 0.561 (0.539 to 0.593) | 0.800 (0.774 to 0.825) | 0.02887 (0.02173 to 0.03717) | 0 |

  - Every calibrated checkpoint is below the base rate. The two shortlisted configs are at 0.0059 and
    0.0061 and the configs without planner-flown data at 0.0091–0.0096, so the wide cut after second place
    holds on test. The order inside the shortlist swaps (`mixed+mpc` 0.00593, `mixed+collision+mpc`
    0.00613; 0.00465 and 0.00463 on validation), which step 2 already said carries no meaning.
  - The Brier values are higher than on `val-mpc` (0.0046) because the test set has more crashes (base
    rate 0.01045 against 0.0083). As a share of the base rate the shortlisted configs score about 0.57 on
    both.
  - At `risk_threshold` the shortlisted configs keep their validation operating point: `mixed+mpc` 0.638 /
    0.553 (validation 0.633 / 0.550), `mixed+collision+mpc` 0.593 / 0.587 (0.629 / 0.582). Without
    planner-flown data recall at the threshold is 0.15–0.34.
- Stress test, the scripted-collision test sets, same columns. `test-collision-sparse`: 32042 transitions,
  174 crashes, base-rate Brier 0.00540, 6 positive h20 windows of 1325. `test-collision-challenge`: 14006
  transitions, 184 crashes, base-rate Brier 0.01296, 8 positive h20 windows of 562.

  `test-collision-sparse`:

  | Name | Brier, uncalibrated | Brier, calibrated | ECE, calibrated | Recall / precision at `risk_threshold` | Recall at 0.5, uncalibrated | h20 calibrated Brier (not judged) | Seeds at or above the base rate |
  |---|---|---|---|---|---|---|---|
  | `mixed-200k` | 0.00283 (0.00251 to 0.00346) | 0.00253 (0.00247 to 0.00261) | 0.00158 (0.00122 to 0.00194) | 0.634 (0.557 to 0.718) / 0.845 (0.762 to 0.907) | 0.749 (0.672 to 0.810) | 0.00463 (0.00372 to 0.00622) | 0 |
  | `mixed-400k` | 0.00337 (0.00275 to 0.00443) | 0.00245 (0.00210 to 0.00264) | 0.00197 (0.00141 to 0.00237) | 0.634 (0.575 to 0.724) / 0.810 (0.716 to 0.901) | 0.772 (0.741 to 0.816) | 0.00491 (0.00453 to 0.00553) | 0 |
  | `mixed-400k-lead5` | 0.00397 (0.00279 to 0.00463) | 0.00281 (0.00261 to 0.00316) | 0.00267 (0.00235 to 0.00314) | 0.651 (0.540 to 0.730) / 0.781 (0.672 to 0.949) | 0.768 (0.695 to 0.822) | 0.00464 (0.00454 to 0.00476) | 0 |
  | `mixed-400k-lead10` | 0.00368 (0.00275 to 0.00447) | 0.00300 (0.00271 to 0.00341) | 0.00304 (0.00277 to 0.00354) | 0.632 (0.517 to 0.701) / 0.837 (0.756 to 0.947) | 0.732 (0.667 to 0.782) | 0.00361 (0.00243 to 0.00453) | 0 |
  | `mixed+collision` | 0.00584 (0.00512 to 0.00636) | 0.00204 (0.00179 to 0.00235) | 0.00117 (0.00064 to 0.00147) | 0.791 (0.753 to 0.810) / 0.627 (0.580 to 0.712) | 0.887 (0.851 to 0.914) | 0.00444 (0.00359 to 0.00504) | 0 |
  | `mixed+collision-lead5` | 0.00669 (0.00502 to 0.00876) | 0.00228 (0.00217 to 0.00239) | 0.00145 (0.00138 to 0.00156) | 0.814 (0.776 to 0.851) / 0.569 (0.464 to 0.678) | 0.889 (0.874 to 0.897) | 0.00360 (0.00265 to 0.00517) | 0 |
  | `mixed+collision-lead10` | 0.00849 (0.00704 to 0.00999) | 0.00241 (0.00227 to 0.00265) | 0.00139 (0.00097 to 0.00170) | 0.785 (0.776 to 0.805) / 0.545 (0.478 to 0.582) | 0.891 (0.868 to 0.920) | 0.00589 (0.00258 to 0.01167) | 0 |
  | `mixed+mpc` | 0.00338 (0.00293 to 0.00366) | 0.00212 (0.00193 to 0.00224) | 0.00162 (0.00139 to 0.00176) | 0.692 (0.626 to 0.759) / 0.783 (0.742 to 0.838) | 0.780 (0.764 to 0.793) | 0.00327 (0.00245 to 0.00447) | 0 |
  | `mixed+mpc-lead5` | 0.00382 (0.00329 to 0.00466) | 0.00221 (0.00220 to 0.00222) | 0.00172 (0.00145 to 0.00186) | 0.688 (0.649 to 0.718) / 0.722 (0.641 to 0.796) | 0.791 (0.776 to 0.816) | 0.00315 (0.00262 to 0.00416) | 0 |
  | `mixed+mpc-lead10` | 0.00357 (0.00219 to 0.00428) | 0.00248 (0.00238 to 0.00262) | 0.00200 (0.00158 to 0.00279) | 0.634 (0.569 to 0.672) / 0.764 (0.650 to 0.961) | 0.745 (0.701 to 0.776) | 0.00312 (0.00184 to 0.00428) | 0 |
  | `mixed+collision+mpc` | 0.00493 (0.00434 to 0.00610) | 0.00188 (0.00179 to 0.00199) | 0.00069 (0.00067 to 0.00071) | 0.799 (0.736 to 0.839) / 0.662 (0.586 to 0.711) | 0.895 (0.885 to 0.908) | 0.00377 (0.00327 to 0.00452) | 0 |
  | `mixed+collision+mpc-lead5` | 0.00535 (0.00479 to 0.00618) | 0.00202 (0.00178 to 0.00214) | 0.00113 (0.00082 to 0.00147) | 0.824 (0.810 to 0.845) / 0.636 (0.576 to 0.691) | 0.895 (0.885 to 0.902) | 0.00331 (0.00318 to 0.00355) | 0 |
  | `mixed+collision+mpc-lead10` | 0.00564 (0.00506 to 0.00609) | 0.00221 (0.00205 to 0.00229) | 0.00092 (0.00071 to 0.00105) | 0.768 (0.724 to 0.793) / 0.657 (0.634 to 0.700) | 0.889 (0.879 to 0.902) | 0.00329 (0.00262 to 0.00412) | 0 |

  `test-collision-challenge`:

  | Name | Brier, uncalibrated | Brier, calibrated | ECE, calibrated | Recall / precision at `risk_threshold` | Recall at 0.5, uncalibrated | h20 calibrated Brier (not judged) | Seeds at or above the base rate |
  |---|---|---|---|---|---|---|---|
  | `mixed-200k` | 0.00722 (0.00688 to 0.00776) | 0.00769 (0.00735 to 0.00803) | 0.00655 (0.00553 to 0.00740) | 0.457 (0.408 to 0.505) / 0.834 (0.775 to 0.894) | 0.649 (0.603 to 0.690) | 0.01408 (0.01221 to 0.01584) | 0 |
  | `mixed-400k` | 0.00870 (0.00784 to 0.00963) | 0.00736 (0.00726 to 0.00752) | 0.00627 (0.00596 to 0.00651) | 0.518 (0.495 to 0.549) / 0.758 (0.711 to 0.803) | 0.694 (0.663 to 0.717) | 0.01363 (0.01252 to 0.01421) | 0 |
  | `mixed-400k-lead5` | 0.01032 (0.00856 to 0.01122) | 0.00832 (0.00807 to 0.00879) | 0.00768 (0.00702 to 0.00832) | 0.529 (0.408 to 0.609) / 0.681 (0.618 to 0.781) | 0.701 (0.614 to 0.750) | 0.01413 (0.01402 to 0.01422) | 0 |
  | `mixed-400k-lead10` | 0.00984 (0.00892 to 0.01060) | 0.00946 (0.00921 to 0.00987) | 0.00907 (0.00862 to 0.00956) | 0.409 (0.342 to 0.446) / 0.726 (0.656 to 0.829) | 0.607 (0.549 to 0.641) | 0.01422 (0.01420 to 0.01423) | 0 |
  | `mixed+collision` | 0.01376 (0.01366 to 0.01382) | 0.00605 (0.00563 to 0.00633) | 0.00264 (0.00158 to 0.00369) | 0.757 (0.734 to 0.783) / 0.569 (0.562 to 0.574) | 0.870 (0.848 to 0.891) | 0.01527 (0.01421 to 0.01659) | 0 |
  | `mixed+collision-lead5` | 0.01782 (0.01527 to 0.02146) | 0.00651 (0.00637 to 0.00660) | 0.00274 (0.00235 to 0.00298) | 0.790 (0.734 to 0.821) / 0.490 (0.429 to 0.534) | 0.888 (0.853 to 0.908) | 0.01444 (0.01314 to 0.01621) | 0 |
  | `mixed+collision-lead10` | 0.01738 (0.01519 to 0.01896) | 0.00729 (0.00703 to 0.00756) | 0.00407 (0.00357 to 0.00461) | 0.676 (0.652 to 0.696) / 0.538 (0.518 to 0.574) | 0.828 (0.810 to 0.842) | 0.01553 (0.01363 to 0.01881) | 0 |
  | `mixed+mpc` | 0.00849 (0.00767 to 0.00895) | 0.00623 (0.00587 to 0.00644) | 0.00495 (0.00446 to 0.00519) | 0.605 (0.565 to 0.641) / 0.743 (0.700 to 0.825) | 0.741 (0.712 to 0.793) | 0.01246 (0.01160 to 0.01370) | 0 |
  | `mixed+mpc-lead5` | 0.00836 (0.00787 to 0.00884) | 0.00692 (0.00678 to 0.00719) | 0.00555 (0.00515 to 0.00596) | 0.569 (0.543 to 0.603) / 0.750 (0.741 to 0.763) | 0.712 (0.690 to 0.728) | 0.01328 (0.01187 to 0.01423) | 0 |
  | `mixed+mpc-lead10` | 0.00855 (0.00698 to 0.00950) | 0.00739 (0.00712 to 0.00779) | 0.00631 (0.00513 to 0.00773) | 0.507 (0.435 to 0.543) / 0.768 (0.709 to 0.879) | 0.654 (0.587 to 0.712) | 0.01533 (0.01427 to 0.01663) | 0 |
  | `mixed+collision+mpc` | 0.01122 (0.00916 to 0.01285) | 0.00533 (0.00510 to 0.00561) | 0.00179 (0.00164 to 0.00190) | 0.761 (0.712 to 0.799) / 0.632 (0.592 to 0.693) | 0.853 (0.837 to 0.870) | 0.01298 (0.01188 to 0.01420) | 0 |
  | `mixed+collision+mpc-lead5` | 0.01207 (0.01057 to 0.01449) | 0.00575 (0.00571 to 0.00580) | 0.00250 (0.00236 to 0.00271) | 0.768 (0.717 to 0.810) / 0.619 (0.550 to 0.656) | 0.861 (0.853 to 0.864) | 0.01334 (0.01280 to 0.01385) | 0 |
  | `mixed+collision+mpc-lead10` | 0.01277 (0.01208 to 0.01385) | 0.00604 (0.00563 to 0.00654) | 0.00238 (0.00180 to 0.00283) | 0.683 (0.630 to 0.712) / 0.625 (0.595 to 0.667) | 0.842 (0.821 to 0.875) | 0.01530 (0.01469 to 0.01588) | 0 |

  Every checkpoint stays below the base rate on both. The configs trained with collision data recall more
  at the threshold (0.77–0.82 sparse, 0.68–0.79 challenge) than those without (0.63–0.69, 0.41–0.61), at
  lower precision. `mixed+collision+mpc` has the lowest calibrated Brier on both sets. For `mixed-200k` on
  `test-collision-challenge` the calibration map, fitted on other data, raises the Brier slightly (0.00722
  to 0.00769).

### T11 step 6 — V-L on the test sets (a check; the verdicts were fixed on validation)

- `scripts/lead_time.py --split test` once per arm (8 arms × 3 seeds against the same config's three
  one-step seeds, `--gated-lead 3`), after the baseline (`runs/world-v2-matrix/lead-baseline-test.json`);
  output `runs/world-v2-matrix/<name>-lead<k>/lead-time-test.json`. All 8 finished and wrote their file, no `Traceback`
  in any log, 2000 of 2000 bootstrap resamples used everywhere. The script refuses to overwrite its output,
  and the test sets were read by this one run only. The table generator is a scratch script; run on the
  validation files it reproduces the committed verdict table cell for cell.
- `test-mpc-challenge`: 218 episodes, 211 with a crash, 7 without, no label violation; at `L*` = 3 that is
  211 crash windows, 4760 early-control windows (146 episodes) and 744 no-crash windows (7 episodes).
  Range rule at `L*`: AUC 0.946, recall 0.635 (validation 0.943 / 0.633). `mixed-200k` baseline at `L*`:
  0.796 / 0.303 (validation 0.783 / 0.272), 0.150 below the rule (0.107 to 0.195).
- Same columns as the validation verdict table. The sparse ceiling for the seed mean is the baseline's
  rate plus 0.01: 0.0140 from the test baseline, 0.0145 from the validation one. Every arm is at 0.0007 or
  below, so condition 4 does not depend on which is used.

  | Arm | AUC vs early / recall at `L*` | 1: AUC ≥ 0.75 and recall ≥ 0.40 | 2: arm − one-step comparison | 3: arm − range rule | 4: sparse window alarm rate (mean; max seed) | Guard: `AUC_1` arm / comparison | Would pass |
  |---|---|---|---|---|---|---|---|
  | `mixed-400k-lead5` | 0.898 / 0.517 | pass | +0.032 (0.014, 0.049) pass | −0.047 (−0.070, −0.025) fail | 0.0007; 0.0009 pass | 0.902 / 0.925 pass | no |
  | `mixed-400k-lead10` | 0.876 / 0.442 | pass | +0.010 (−0.012, 0.033) fail | −0.069 (−0.096, −0.043) fail | 0.0001; 0.0003 pass | 0.864 / 0.925 fail | no |
  | `mixed+collision-lead5` | 0.899 / 0.488 | pass | +0.039 (0.020, 0.059) pass | −0.047 (−0.070, −0.027) fail | 0.0004; 0.0008 pass | 0.905 / 0.925 pass | no |
  | `mixed+collision-lead10` | 0.868 / 0.400 | fail (recall, just under 0.40) | +0.008 (−0.016, 0.034) fail | −0.078 (−0.106, −0.052) fail | 0.0000; 0.0000 pass | 0.861 / 0.925 fail | no |
  | `mixed+mpc-lead5` | 0.970 / 0.848 | pass | +0.016 (0.006, 0.026) pass | +0.024 (0.013, 0.036) pass | 0.0001; 0.0003 pass | 0.980 / 0.990 pass | **yes** |
  | `mixed+mpc-lead10` | 0.951 / 0.754 | pass | −0.003 (−0.016, 0.012) fail | +0.005 (−0.009, 0.020) fail | 0.0001; 0.0001 pass | 0.960 / 0.990 pass | no |
  | `mixed+collision+mpc-lead5` | 0.970 / 0.864 | pass | +0.015 (0.006, 0.025) pass | +0.024 (0.013, 0.036) pass | 0.0001; 0.0001 pass | 0.980 / 0.990 pass | **yes** |
  | `mixed+collision+mpc-lead10` | 0.956 / 0.773 | pass | +0.001 (−0.011, 0.015) fail | +0.010 (−0.003, 0.023) fail | 0.0000; 0.0001 pass | 0.966 / 0.990 pass | no |

  Not gated, at `L*` = 3 (seed mean with minimum to maximum). AUC against no-crash controls: 211 crash
  windows against 744 windows from 7 episodes. Transfer on `test-challenge-v2`: 62 crash windows (62
  episodes), 2688 early-control windows (47 episodes), 15602 no-crash windows (81 episodes).
  `test-mpc-sparse` has 108 episodes, one with a crash.

  | Scorer | AUC vs no-crash controls | Sparse episode alarm rate | Transfer AUC vs early | Transfer AUC vs no-crash | Transfer recall |
  |---|---|---|---|---|---|
  | range rule | 0.962 | 0.0093 | 0.988 | 0.999 | 1.000 |
  | `mixed-400k` (one-step) | 0.959 (0.955 to 0.965) | 0.1340 (0.0935 to 0.1682) | 0.978 (0.978 to 0.979) | 0.993 (0.992 to 0.994) | 0.941 |
  | `mixed-400k-lead5` | 0.966 (0.963 to 0.969) | 0.0374 (0.0187 to 0.0561) | 0.981 (0.977 to 0.984) | 0.998 (0.996 to 0.999) | 0.978 |
  | `mixed-400k-lead10` | 0.976 (0.975 to 0.977) | 0.0093 (0.0000 to 0.0187) | 0.969 (0.966 to 0.974) | 0.999 (0.997 to 0.999) | 0.978 |
  | `mixed+collision` (one-step) | 0.931 (0.924 to 0.945) | 0.0935 (0.0748 to 0.1308) | 0.979 (0.977 to 0.983) | 0.990 (0.988 to 0.993) | 0.952 |
  | `mixed+collision-lead5` | 0.955 (0.950 to 0.963) | 0.0249 (0.0093 to 0.0374) | 0.978 (0.976 to 0.980) | 0.997 (0.995 to 0.998) | 0.973 |
  | `mixed+collision-lead10` | 0.967 (0.964 to 0.972) | 0.0000 | 0.973 (0.971 to 0.976) | 0.999 (0.999 to 0.999) | 0.989 |
  | `mixed+mpc` (one-step) | 0.964 (0.962 to 0.965) | 0.0530 (0.0467 to 0.0561) | 0.983 (0.982 to 0.984) | 0.996 (0.994 to 0.997) | 0.973 |
  | `mixed+mpc-lead5` | 0.971 (0.969 to 0.973) | 0.0125 (0.0000 to 0.0280) | 0.987 (0.985 to 0.989) | 1.000 (0.999 to 1.000) | 1.000 |
  | `mixed+mpc-lead10` | 0.972 (0.970 to 0.974) | 0.0062 (0.0000 to 0.0093) | 0.974 (0.968 to 0.978) | 0.999 (0.999 to 1.000) | 0.984 |
  | `mixed+collision+mpc` (one-step) | 0.959 (0.953 to 0.966) | 0.0748 (0.0467 to 0.1121) | 0.981 (0.977 to 0.985) | 0.992 (0.988 to 0.996) | 0.946 |
  | `mixed+collision+mpc-lead5` | 0.977 (0.976 to 0.978) | 0.0093 (0.0093 to 0.0093) | 0.979 (0.969 to 0.986) | 0.994 (0.986 to 0.999) | 0.978 |
  | `mixed+collision+mpc-lead10` | 0.966 (0.959 to 0.975) | 0.0031 (0.0000 to 0.0093) | 0.979 (0.971 to 0.983) | 0.999 (0.998 to 1.000) | 0.984 |

  Seen:
  - Every one of the 40 pass/fail cells is the same as on validation, so the same two arms would pass:
    `mixed+mpc-lead5` and `mixed+collision+mpc-lead5`.
  - Their margin over the range rule holds (+0.024 for both, +0.021 and +0.024 on validation). Their margin
    over the one-step comparison is smaller than on validation (+0.016 and +0.015 against +0.025 and
    +0.026), with the interval still above zero.
  - The one-step heads trained on planner-flown data again reach the rule without a lead head: 0.954 AUC
    against early controls with recall 0.760 and 0.768 (rule 0.946 / 0.635). Without planner-flown data
    they are at 0.866 / 0.453 and 0.860 / 0.354.
  - The no-crash controls come from 7 episodes, and transfer again separates nothing (0.97–0.99 for every
    scorer).

## Review gate 2 (T11 step 7) — evidence and open questions for the team

Stage W stops here. This section records what stage W found and what is still undecided. It contains no
stage E plan: the team decides the arms and the open points below, and the plan is written after that
(user, 2026-11-28). The plan's step 7 text describes the rule arm as a hover trigger; approval amendments
1–3 (2026-11-27 and 2026-11-28) replaced that, and this section follows the amendments.

### What stage W found

- **Headline: a warning that fired in every crash and prevented none.** In the rule probe (50 challenge
  courses) the range rule fired in 49 of 50 episodes and in every one of the 48 episodes that crashed;
  collisions were 48 with the rule and 45 without. Post hoc: the alarm starts at about the stopping
  distance with no margin, and when the hover does stop the drone it leaves it about 0.10 m from the
  surface (0.04 m from contact) with the planner free to fly back in a median 8 steps later.
- **Shortlist: `mixed+collision+mpc` and `mixed+mpc`**, the two configs trained on planner-flown data.
  Calibrated one-step Brier on `val-mpc` 0.00463 and 0.00465 against 0.0069 for the other two; on `test-mpc`
  0.00613 and 0.00593 against 0.0091–0.0096 (base rate 0.01045). The order inside the shortlist carries no
  meaning (it swaps between validation and test). 10-step skill on test is within 0.006 of validation for
  every config.
- **Two arms passed V-L: `mixed+mpc-lead5` and `mixed+collision+mpc-lead5`.** Both beat the range rule by
  about 0.02 AUC at the required lead of 3 (validation +0.021 and +0.024, test +0.024 and +0.024, intervals
  above zero). On test all 40 pass/fail cells repeat. No lead-10 arm passed.
- **Most of that comes from the training data, not the lead head.** The one-step heads of the two
  shortlisted configs already match the rule (validation 0.939 and 0.941 AUC against the rule's 0.943; test
  0.954 against 0.946, with higher recall). The lead-5 head adds 0.015–0.026 AUC on top and costs
  0.011–0.031 of 10-step skill.
- **What is not shown.** Every number above scores a warning along flights that were already flown. Nothing
  in stage W shows that a better warning changes a flight; the one closed-loop test of a warning (the probe)
  says the response matters more than the alarm.

### Stage E arms as they stand after the amendments

Order (amendment 2): route subgoals first, the velocity veto second, the model arms last. 100 of the 600
validation episodes are already used (the probe).

1. **Route subgoals for the planner**, labelled as using the map. Expected to matter most for challenge
   success: the planner reaches a wall, loiters within 0.3 m of it and crashes after about 4.6 s.
2. **Velocity veto** (replaces the hover trigger). For each LiDAR ray, take the closing speed along the
   ray (zero if receding); if the range is under the keep-out distance, remove the velocity component toward
   that surface. Keep-out distance = 0.062 m (contact) + stopping distance at that closing speed + a margin.
   - Stopping distance is measured in stage E before the trigger is specified: empty course at about 0.2,
     0.4, 0.6 and 0.8 m/s plus the diagonal, plus one decision step of delay. Today there is one measured
     point (0.150 m from 0.794 m/s). No choice between linear and speed-squared scaling is made from the
     gate-check table.
   - The margin comes from the logged gap between the smallest LiDAR range and the true clearance. Its size
     is open (below).
   - Every stage E arm logs rule firings per step. There is no exact replay of the probe.
   - The veto is reported as paired outcomes by course, with successes lost counted separately from
     collisions prevented.
3. **Model arms**, on the shortlisted configs. A lead-head arm is allowed (two arms beat the rule) and
   takes the place of the disagreement-weight run in E1 without growing the 600 episodes. It is treated
   with caution: a head that beats the rule by 0.02 AUC changes little if the response cannot stop the
   drone. Before a lead head flies, the stage E plan needs as tested tasks (plan step 7 a–c): (a) its own
   Platt fit on lead labels, stored under its own keys and refused when the slope is not positive; (b) its
   own threshold, chosen on the two `val-mpc` directories by a rule written into `predictions.md` before
   it is computed; (c) planner latency re-measured with the lead head read in the planner (p95 limit 100 ms;
   61 ms was without it).

### Predictions to register before any stage E flight

To be written into `predictions.md` as a new part once the team has fixed the arms; parts 1–4 stay frozen.

- Veto: fewer collisions and more stalls (timeouts), not more successes. Sideways motion earns no progress
  toward a goal behind a wall.
- Veto: the trigger is active on about one MPC step in six (17% of logged `val-mpc-challenge` steps at the
  0.05 m placeholder margin; 36–38% at a 0.165 m margin).
- Veto and gates: `astar` has 2.0% of its steps inside 0.3 m true clearance (not "under 1%", which was the
  LiDAR minimum). On logged flights the per-ray trigger fires on 0 of `astar`'s 103 gate passes at the
  0.05 m margin, and on 4 to 6 of MPC's 11, so some of MPC's few successes may be lost.

### Open for the team

1. **The veto margin.** The pooled 90th-percentile gap inside 0.5 m is 0.165 m, and a margin that size
   fires on 7 (squared stop) to 21 (linear stop) of `astar`'s 103 gate passes and on all 11 of MPC's. The
   pooled gap is dominated by `astar` steps beside wall edges that the rays miss. On MPC steps near a
   surface, the ones the veto is for, the 90th percentile is 0.057 m. Which population sets the margin?
2. **How the lead-head arm flies**: alarm on the maximum over the rollout feeding the veto or a hover, a
   cost term, or not at all. Given the probe, is the lead-head arm worth one of the E1 runs?
3. **The rule as a clearance cost** on the model's predicted LiDAR (approved with the original rule arm):
   keep it beside the veto, and at what weight? The amendments do not say.
4. **Tests for `scripts/veto_gate_check.py`.** It has none; it was reviewed by reading and re-run with
   identical output. Its numbers are quoted above. Is that enough for a provisional analysis, or does it
   get tests before stage E cites it?
5. **Episode budget.** 500 of the 600 validation episodes remain for three kinds of arm plus the stopping
   measurement (which uses an empty course, not the validation courses). How are they split?

Known limits that the decisions rest on: the stopping distance is one point at 0.8 m/s; the probe's post
hoc analysis is a reconstruction from 10 Hz positions (228 firings reconstructed against 264 logged) by a
script that is not in the repository; the no-crash controls in V-L are 11 validation and 7 test episodes;
with early stopping `mixed-400k` stops at epochs 20–28 and has slightly lower skill than the 60-epoch
phase 02 baseline on `val-sparse-v2` (0.175 against 0.183).

**STOP. No stage E plan, no T12 and no merge until the team has decided.**

## Stage W — close (T12, 2026-11-28)

Gate 2 was decided by the user on 2026-11-28 without a team reply (approval amendments 4–5). The closed-loop
work that the spec called stage E continues as phase 05, `docs/phases/05-closed-loop-fixes/`, on branch
`yikai-closed-loop-fixes`. This branch was renamed from `wm/phase-04` / `yikai-world-model-stage-w` to
`yikai-world-model-warnings` and pushed to the fork remote `yikai` (user, 2026-11-28). E1 runs A–D are set aside
and the test courses 2450000–2450099 stay unflown.

### Gates (code at `36cda6c`, WSL, outputs under `/tmp/p04w-t12`)

- Full suite: 393 passed.
- `dreamnav smoke`: exit 0.
- G2: `evaluate` on the T0 commands for both scenarios. `compare_nav_episodes.py` against `nav-sparse-a` and
  `nav-challenge-a` reported identical for both. In the challenge file, `fallbacks_risk + fallbacks_no_valid +
  fallbacks_non_finite` equals `fallbacks` in all 6 rows.
- G3: `train-world` (2 epochs) identical to `train-mixed-2ep-a`. `eval-world` on `data/flights-local`
  matches every golden key of `forecast-local`. `runs/world-matrix/mixed/seed0/world.pt` loads strictly.
- G5: `check_ranges.py data --retired data/flights` exit 0. The E1 planned spans are still registered.
- G6: `.npz` files ignored; `git status --porcelain -- data runs` is empty.

### Smoke 5

Baseline calibration was done in T8 step 3 (above).

### Smoke 6

One `mpc` episode per scenario, `--split train --layout-offset 900500`, layout 900500, `runs/world-v2-matrix/mixed+mpc`.
`summary.json` records `uncalibrated: false` and the stored Platt pairs. Seed 0's pair is (0.729, −2.899);
its single-checkpoint risk threshold is 0.163.

| Setting | Scenario | Outcome | Waypoints | Fallbacks | Latency mean / p95 (ms) |
|---|---|---|---|---|---|
| seed0 `world-cal.pt` | sparse | success | 3 | 0 | 18.4 / 20.6 |
| seed0 `world-cal.pt` | challenge | collision | 1 | 6 | 18.0 / 19.0 |
| seeds 0–2 + `--ensemble-config ensemble.json` | sparse | success | 3 | 1 | 55.8 / 63.4 |
| seeds 0–2 + `--ensemble-config ensemble.json` | challenge | collision | 1 | 0 | 56.1 / 62.7 |

The three-member p95 (62.7–63.4 ms) is under the 100 ms limit and in line with T2's 61.4 ms. The challenge
collisions are one episode each and are not a performance result: MPC on challenge courses is the problem
phase 05 addresses.

### README

`calibrate` (both forms), `--uncalibrated`, `--ensemble-config`, `--disagreement-weight`, several `--world`,
`--patience`, `--lead-steps`, the `eval-world` options and keys, and the three stage W scripts.
