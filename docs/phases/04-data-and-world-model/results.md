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

Acceptance 5 (the planned-range scratch check) needs T7's `data/planned-ranges.json` and is recorded there.

Open, not fixed (review findings outside the plan's interfaces): a `planned-ranges.json` or `manifest.json`
that is not valid JSON exits 1 with `error:` but the message does not name the file; a manifest with episode
files and an absurdly long range makes `check_ranges.py` enumerate it; a manifest missing a required key
gives a traceback instead of `error:`; `--retired a --retired b` keeps only `b` (pass them after one flag),
and `--retired DIR ROOT` reads `ROOT` as a retired directory (put `ROOT` first); `prescan_layouts.py` raises
at index 1,000,000 and does not avoid the reserved test ids; `merge_episodes.py` overwrites a `manifest.json`
in an episode-free `DST`.
