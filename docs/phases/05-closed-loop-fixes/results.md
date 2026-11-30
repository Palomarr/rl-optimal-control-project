# Phase 05 results

## T0 — stopping table and blind zone

Code `519e852` (Qwen run `20261129T141847-0c13`, accepted first time). Suite 398 passed (393 + 5).
Mutation battery: 7 run / 7 killed (diagonal without sqrt 2, commanded stored for steady, decreasing
order, RuntimeError swallowed, overwrite, no kinematics refresh, FACING azimuth 4). The eighth
(`performCollisionDetection` missing) is checked in the run below: collision is True at d = 0.05 m.

### Stopping table

`runs/phase05/stopping-table.json`, sha256
`7ff36e793312f04f06dfcc1774988760e6fcbe2a13646ba1b77356f04fcc410c`. No RuntimeError at any speed.

| Direction | Commanded (m/s) | Steady (m/s) | Stopping distance (m) |
|---|---|---|---|
| forward | 0.2 / 0.4 / 0.6 / 0.8 | 0.201 / 0.398 / 0.588 / 0.794 | 0.029 / 0.065 / 0.125 / 0.150 |
| sideways | 0.2 / 0.4 / 0.6 / 0.8 | 0.201 / 0.398 / 0.588 / 0.794 | 0.035 / 0.061 / 0.115 / 0.149 |
| diagonal | 0.283 / 0.566 / 0.849 / 1.131 | 0.278 / 0.564 / 0.841 / 1.116 | 0.042 / 0.099 / 0.144 / 0.205 |

**S0: holds.** `s(c)` is non-decreasing in every direction, and `s(0.2)` is 0.029 m (forward) and
0.035 m (sideways), both < 0.10 m.

### Blind zone

`scripts/blind_zone.py --distances 0.12 0.075 0.05`; facing rays at azimuth 0, elevations -45 / -15 /
15 / 45:

| d (m) | Ranges (m) | Collision |
|---|---|---|
| 0.12 | 0.170 / 0.124 / 0.124 / 0.170 | no |
| 0.075 | 0.106 / **4.636** / **5.000** / 0.106 | no |
| 0.05 | 1.697 / 4.636 / 5.000 / 5.000 | yes |

The ±15° rays are blind at 0.075 m: their origin (0.09 m from the centre, 0.087 m along x) is behind
the wall face, so they miss it. This is the stop condition of plan T0. The user chose (2026-11-29) to
proceed with T2 as specified, without the spec §3.2 fix, and to record the limit here.

**Known limit:** inside about 0.09 m of a surface the facing rays do not report it, and the veto can
release at the closest approach (spec §7). The veto still fires before the drone gets there: the
smallest keep-out, at zero closing speed with the default margin, is 0.062 + 0.057 = 0.119 m > 0.09 m.
T2 pins that with a test.

## T1 — veto gate check tests

`tests/test_veto_gate_check.py`, 6 tests, all pass against the unchanged script. Suite 404 passed.
Mutation battery: 7 run / 7 killed. `gap_statistics` with `<=` first survived. A case exactly at the
limit was added (`gap_statistics([table], 0.4)["n"] == 1`), which kills it.

## T2 — cone-projection veto

`dreamnav/veto.py` `fcc8331` (Qwen run `20261129T154927-5288`, accepted first time; the sandbox has no
scipy/pybullet, so it was graded on py_compile only and tested in WSL). `tests/test_veto.py` has 12 tests:
the plan's literal block holds 11 (its text says "twelve") plus one added for the blind zone, which pins the
smallest keep-out at 0.062 + 0.057 = 0.119 m > 0.09 m. Suite 416 passed. Mutation battery: 15 run / 15
killed (the plan's 14 known-bads, heading rotation split forward / back). Adversarial review clean; noted
below threshold: no guard on a scipy `nnls` maxiter error, and the stop table is flat above 1.116 m/s
while c can reach about 1.2 m/s (margin covers it).

## T3a — ranges

`data/planned-ranges.json` and `seed-ranges.md` `e22e5fd` (Qwen run `20261129T161238-5a2b`, accepted first
time; the test ran in the sandbox). G5 clean; suite 417 passed. The plan lists no known-bads for T3a;
Claude's battery: 6 run / 6 killed. The review found that the test did not check the repurposed row's
scenarios, so `b2ded7e` added that check before close. Claude also fixed `seed-ranges.md` saying "both
spans" were pre-scanned: 1350050–1350074 was not pre-scanned.

## T3b — controller wiring, shadow veto, step log

`dreamnav/evaluate.py`, `dreamnav/cli.py` `b8e896a` (Qwen run `20261129T164325-4213`, accepted first time;
the first launch was refused by the delegate's pre-flight because a py_compile verify already passed at HEAD,
so no diff was made; reissued with an AST check). G2 equals the goldens on both scenarios. Plan gap: two
`tests/test_rule_controller.py` assertions required `rule_hovers` to be the last episode column, while the
plan appends `vetoed_steps` after it; Claude updated both (`8804bc9`). Mutation battery: 13 run / 13 killed
(the plan's 12 known-bads, `vetoed_steps` split into shadow / firing). The first run had 5 survivors (latency
window, position after step, hard-coded `privileged`, `>` for the lead threshold, NaN alarm), and
`8804bc9` added 4 tests for them. Suite 430 passed. Adversarial review clean.

Live smoke (`mpc+veto`, L5 `world-cal.pt`, train 900500, 1 episode): **collision** at 4.0 s, 1 waypoint,
`vetoed_steps` 3, latency p95 20.6 ms, `steps.csv` 40 rows = 40 steps. The veto first fired at step 38
(min range 0.306 m; it did not fire at 0.46 m on step 37) and again at step 39 (0.096 m) before contact. The
logged position moved about 0.15–0.17 m per step on steps 37–39 (about 1.7 m/s), above `max_speed_xy` 0.8
and above the stop table's top row 1.116 m/s. Wiring works; whether the veto works at this speed is an open
question for T5, not a T3b defect. Log frozen at `~/dreamnav-golden/p05/smoke-C-steps.csv`.

Speed follow-up (2026-11-29, asked by the user; scripts `_scripts/p05/smoke_speed.py`, `smoke_replay.py`,
`speed_count.py`). `steps.csv` holds the position before each step, so the speeds above belong one step
earlier: the drone averaged 1.285 m/s over step 37 and 1.713 m/s over step 38. A replay of the logged
actions (it reproduces the logged positions) shows:

- Not a bounce. Contact is first reported on control sub-step 0 of step 39; true horizontal speed peaked at
  1.75 m/s during step 38, before contact.
- Not a fall. Vertical speed stayed between -0.15 and -0.32 m/s over steps 36-38.
- Flight-controller overshoot. At step 36 the planner's own action (+0.94, -1.00), unchanged by the veto,
  asked for 1.10 m/s from 0.17 m/s; the PID tilted about 40 degrees and accelerated at about 8 m/s^2. The
  tilt took about 0.25 s to unwind, so speed kept rising to 1.59 m/s through step 37 (command 0.90) and
  1.75 m/s through step 38 (command 0.54, veto-reduced). The veto had last changed an action at step 30.
- Arm A on the same course (`mpc` with the shadow veto, `/tmp/p05-smoke-A`, not a golden): collision at
  7.0 s, 2 waypoints, max step-average speed 1.086 m/s, no step above 1.116. The two flights are identical
  only up to step 30.
- Logged `mpc-train-challenge` flights (plain MPC, 1021 episodes, 981 crashed, 49,033 pre-impact steps):
  p90 1.018, p99 1.227, max 2.917 m/s; 1,629 steps (3.3%) exceed 1.116 m/s, 650 exceed 1.2, 262 exceed
  1.3, 80 exceed 1.5; 467 episodes have at least one such step. In 48 of the 981 crashes one of the last
  five pre-impact steps exceeds 1.116 m/s (16 exceed 1.3).

The user's stop test (A under about 1.1 m/s, C at 1.7 m/s on 900500) is met on this course, so work stopped
here for the user's decision. The evidence points at the flight controller under plain MPC commands, not at
the veto: plain MPC exceeds the table's top speed in 46% of logged episodes.

Decision (user, 2026-11-29): treated as flight-controller overshoot, not a veto bug. The burst came from the
planner's own unchanged command, the veto had not altered an action for six steps, and plain MPC overspeeds
in 467 of 1,021 logged episodes with no veto. Nothing in the veto is fixed before it flies. Recorded with it:
spec amendments A1 (slope extension above 1.116 m/s; test `e44747c`, code `03ad186`; T2 battery now 18 run /
18 killed; suite 438 passed) and A2 (report-only overspeed-crash line), the two limits arm C carries (spec
§8), and a per-step command-change limit as a follow-up idea (spec §2.3). With A1 the table gives 0.345 m at
1.75 m/s where the flat rule gave 0.205 m. Arm A smoke frozen at `~/dreamnav-golden/p05/smoke-A-900500/`.

## T3c — paired nav comparison

`scripts/nav_compare.py` `00b9df4` (Qwen run `20261129T171816-f3f0`, accepted first time; the five tests ran
in the sandbox, standard library only). Tests `cd6d4c1`. Mutation battery on the plan's 9 known-bads: 9 run /
9 killed. The adversarial review found one blocker the plan's formula carries: with b = c = 0 and a = d the
Newcombe radicand is exactly zero and rounds below it, so `newcombe(k, 0, 0, k)` raised a math domain error
for 15 of k = 1..199 (1, 2, 13, 22, 41, 88, ...). Two arms with identical per-course outcomes at a 50% rate
would have stopped `main` with nothing written. It also found that no test pinned the argument order of the
`newcombe` and `wilson` calls inside `compare`, and that empty input divided by zero. Claude added 3 tests
(`f71ebe9`) and the fix (`8e5b54a`): both radicands are clamped at 0 and `compare` raises `ValueError` on no
rows. This is a deviation from the plan's literal formula; values are unchanged wherever the old code
returned. Final battery: 16 run / 16 killed (the 9, plus swapped `newcombe` arguments, swapped Wilson
blocks, swapped rates, each clamp removed, empty rows accepted, repeated layout accepted). Suite 438 passed.
`evaluate` writes every controller of a run into one `episodes.csv`, and `nav_compare` requires one
controller per file, so each arm must be flown to its own directory (T4b/T5/T7).

## T3d — step log analysis

`scripts/step_log_analysis.py` `0b3acc9` (Qwen run `20261129T182335-2106`, accepted first time, identical to the
block; only a syntax check ran in the sandbox, which has no pybullet). Tests `5a78feb`. Two things were added
to the plan's T3d before delegation (plan `111a559`, Resolutions 10 and 11): positions in `steps.csv` are
read as the position before the step, and the script now computes spec §8 A2 (`crash_speeds`: per crashed
episode the peak speed over the last five logged moves and whether it is above 1.116 m/s), which no task
covered. The crash flag comes from each run's `episodes.csv`. The plan's 4 tests became 11.

The adversarial review found no blocker. It confirmed from `evaluate.py` and `env.py` that the logged
position is the one before the step, that a crashed episode's last row is the impact step, and that
`layout_episode` rebuilds the same room and obstacles the simulator used. Two silent-wrong-answer cases were
closed by Claude (tests `7a00ced`, code `c44d594`, not delegated): a `steps.csv` holding two controllers was merged
into one episode, and a crashed layout with no logged steps was dropped from the count; both now raise.
Three pinning tests were added with them (exact clearance in an empty room, `layout_episode` against the
layout's own boxes, the gate window reaching back before the crossing). Left as is: the scenario is not
checked (the script assumes a challenge run), and a position exactly on a gate plane is not a crossing
(`veto_gate_check.gate_crossings`, unchanged).

Mutation battery: 29 run / 29 killed (the plan's 8 known-bads, the 6 added with A2, and 15 more). T3d tests
16 passed; suite 454 passed. On the frozen arm A smoke (`~/dreamnav-golden/p05/smoke-A-900500/`): 70 steps,
firing fraction 0.214, 10 shadow changes, 0 applied, 1 crash with peak 1.014 m/s over the last five moves
(not overspeed), no gate crossing.

## T4a — arm B: route subgoals

`dreamnav/route_subgoals.py` `15f306d` (Qwen run `20261129T184656-7fa2`, accepted first time, identical to the
block; the sandbox ran the block's check of the three path functions with numpy, the controller tests need
torch and ran only in WSL). Tests `2f19633` (the plan's 6 plus guard 2's 2).

The adversarial review found no blocker. It confirmed from `layouts.py` and `evaluate.py` that each leg's
path is xy, ends exactly at its waypoint and has at least 3 points, that there is one path per waypoint, and
that `set_context` is never called after the last waypoint. Closed by Claude (tests `b5d3266`, docstring
`8991fb9`, not delegated): the plan had dropped spec §3.1's module docstring naming the privilege, and four
wrong implementations passed the plan's tests (always using leg 0's path or waypoint; `reset` keeping the
previous episode's leg and arc; `act` writing into the caller's observation; no name check). Left as is and
known:

- The candidate-path overlay in videos is drawn from the true waypoint, so for arm B it is shifted by
  (waypoint − subgoal). Metrics and logs are not affected; no arm B video is used in this phase.
- The projection takes the nearest path point at or after the previous arc over the whole remaining path
  (as the plan's interface says), not a bounded window. On a path that folds back the arc could jump ahead.
  In the smoke the only subgoal jumps above 0.3 m are the two leg changes (steps 25 and 51).
- With `--stop-table`, the shadow veto columns for arm B are computed from the observation with the
  substituted goal slot. The veto is never applied in arm B.

Mutation battery: 24 run / 24 killed after the added tests (the plan's 12 known-bads and 12 more; 5 survived
the plan's tests first, one of them, zeroing `obs[38:41]`, only because that slice is zero at reset). T4a
tests 14 passed; suite 466 passed.

Live smoke (train course 900500, `mpc+subgoal`, `world-cal.pt`, stop table, step log): success, 3/3
waypoints in 8.3 s, latency p95 21.7 ms, 83 rows for 83 steps, `subgoal_*` finite on every row, subgoal
0.31–0.98 m from the drone in xy (median 0.74), 0 shadow changes, 0 applied, minimum range 0.21 m,
`summary.json["privileged"] == ["map A* path", "true position"]`, `arm == "mpc+subgoal"`. Arm A on the same
course crashed after 2 waypoints at 7.0 s (one course, a smoke, not a result). Log frozen at
`~/dreamnav-golden/p05/smoke-B-steps.csv` (sha256 `cabf334bc5841f31…`).

## T4b — flights A and B

Prescan of val 350000–350074 printed `"span_start": 350000` with no failures. Checkpoint for A, B and C
(spec §2): `runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt`, sha256
`47598535a89ccd91f2519a1cb62373a9aee2d7548aa2fca6b9b47dbbd235e2d1`; stop table sha256
`7ff36e793312f04f06dfcc1774988760e6fcbe2a13646ba1b77356f04fcc410c`. Arm A smoke on train course 900500:
both hashes in `summary.json` match, 70 step rows for 70 steps, 0 vetoed steps, and `steps.csv` is
byte-identical to the frozen `~/dreamnav-golden/p05/smoke-A-900500/steps.csv`.

Both arms flew the same 75 val courses (layout ids 1350000–1350074, `--seed 0`), one after the other, to
`runs/phase05/A` and `runs/phase05/B`. Each `episodes.csv` has 75 rows with the right ids, `summary.json["arm"]`
matches, both carry the two hashes above, step rows equal steps flown (A 5986, B 9044), 0 vetoed steps.

| arm | success | collision | timeout | mean waypoints (of 3) | latency p95, median over episodes |
|---|---|---|---|---|---|
| A `mpc` | 12/75 = 0.160 (Wilson 0.094–0.259) | 62/75 = 0.827 | 1 | 0.97 | 18.7 ms |
| B `mpc+subgoal` | 67/75 = 0.893 (Wilson 0.803–0.945) | 8/75 = 0.107 | 0 | 2.85 | 21.1 ms |

Paired (`runs/phase05/compare-AB.json`): B succeeded on all 12 courses where A did and on 55 more; no course
went the other way; 8 failed in both. Success difference +0.733 (Newcombe 0.610 to 0.811), exact McNemar
p < 1e-15. Collision difference −0.720 (−0.800 to −0.596). Arm B reads the map's A* path and the true
position; arm A does not. No tuning between arms; B1/B2 are scored against predictions part 5 in T8.

## T5 — flight C

No parameter was changed after A and B were seen (margin 0.057, stop table from T0, same hashes). Smoke on
train course 900500 (`/tmp/p05-smoke-C`): both hashes match, 40 step rows for 40 steps, 3 vetoed steps,
crash after 1 waypoint at 4.0 s (one course, a smoke, not a result).

Flight on the same 75 val courses to `runs/phase05/C`: 75 rows, layout ids 1350000–1350074, `arm` is
`mpc+veto`, both hashes as in T4b, step rows equal steps flown (14530). The veto changed the action on 2910
steps (20 % of steps), in 74 of 75 episodes.

| arm | success | collision | timeout | mean waypoints (of 3) | latency p95, median over episodes |
|---|---|---|---|---|---|
| A `mpc` | 12/75 = 0.160 (Wilson 0.094–0.259) | 62/75 = 0.827 | 1 | 0.97 | 18.7 ms |
| C `mpc+veto` | 20/75 = 0.267 (Wilson 0.180–0.376) | 49/75 = 0.653 | 6 | 1.40 | 20.9 ms |

Paired (`runs/phase05/compare-AC.json`): C succeeded on 9 courses where A failed, A on 1 where C failed, 11
in both. Success difference +0.107 (Newcombe 0.027 to 0.191), exact McNemar p = 0.021. Collision difference
−0.173 (−0.273 to −0.072), p = 0.002: 15 courses crashed only under A, 2 only under C. Timeouts 1 → 6
(p = 0.125); mean episode length 8.0 s → 19.4 s. Scored against predictions part 5 in T8.

## T8 — three arms, predictions scored

### Arm D was not flown

The user dropped arm D (`mpc+lead-veto`) on 2026-11-29, **after seeing the results of A, B and C**. This is
a decision made with the data in hand, not the time-out case of the pre-committed drop order, though D is
the arm that order drops first. The reason given: D is arm C's veto switched on only while the lead alarm is
raised, so it was expected to land between A (12/75) and C (20/75), and it still needed T6a–T6c and a
flight. That expectation is an argument, not a measurement. T6a–T7 were not run; predictions D0–D3 are
marked not tested. T6a's tests had been committed red (`e6f271c`, `8f2c4ab`) and were reverted (`c6e549b`,
`952673f`). `--controllers mpc+lead-veto` and `--lead-threshold` remain in the CLI from T3b, but the
controller raises `NotImplementedError("T6b")` and `calibrate --lead` does not exist.

### Outcomes

75 validation challenge courses (layout ids 1350000–1350074), the same for every arm, one flight per arm,
controller seed 0, checkpoint and stop table as in T4b. `runs/phase05/compare.json` (three pairs) and
`runs/phase05/steps-summary.json`; the two-arm files `compare-AB.json` and `compare-AC.json` hold the same
numbers for their pairs.

| arm | success (Wilson 95%) | collision (Wilson 95%) | timeout | mean waypoints (of 3) |
|---|---|---|---|---|
| A `mpc` | 12/75 = 0.160 (0.094–0.259) | 62/75 = 0.827 (0.726–0.896) | 1 | 0.97 |
| B `mpc+subgoal` | 67/75 = 0.893 (0.803–0.945) | 8/75 = 0.107 (0.055–0.197) | 0 | 2.85 |
| C `mpc+veto` | 20/75 = 0.267 (0.180–0.376) | 49/75 = 0.653 (0.541–0.751) | 6 | 1.40 |

Paired by course (difference = second − first, Newcombe 95% interval, exact two-sided McNemar):

| pair | outcome | only first / only second | difference | interval | p |
|---|---|---|---|---|---|
| A → B | success | 0 / 55 | +0.733 | 0.610 to 0.811 | < 1e-15 |
| A → B | collision | 54 / 0 | −0.720 | −0.799 to −0.596 | < 1e-15 |
| A → B | timeout | 1 / 0 | −0.013 | −0.072 to 0.037 | 1.0 |
| A → C | success | 1 / 9 | +0.107 | 0.027 to 0.191 | 0.021 |
| A → C | collision | 15 / 2 | −0.173 | −0.273 to −0.072 | 0.0023 |
| A → C | timeout | 1 / 6 | +0.067 | −0.007 to 0.152 | 0.125 |
| B → C | success | 49 / 2 | −0.627 | −0.727 to −0.486 | 1e-12 |
| B → C | collision | 3 / 44 | +0.547 | 0.401 to 0.658 | 2e-10 |
| B → C | timeout | 0 / 6 | +0.080 | 0.015 to 0.164 | 0.031 |

![Outcome counts of B and C beside A on the 75 courses](paired_outcomes.png)

Figure (`scripts/paired_outcomes_figure.py --compare runs/phase05/compare.json`): this is figure 4 of 4 for
the project.

### Reading B

B succeeded on every course A did and on 55 more; no course went the other way. The limits of that result:

- **B is privileged.** It reads the map's A* path and the drone's true position and feeds the planner a
  subgoal 0.8 m along that path. A and C read neither.
- **It does not show the learned planner beating a scripted one.** The scripted `astar` pilot, which uses
  the same map and position, completed 97 of 100 challenge validation layouts in phase 01 (after its one
  tuning pass) and 98 of 104 episodes (0.942) in phase 04. B's 67/75 = 0.893 is on different courses and is
  not above those rates.
- **What it does show:** with the route handed to it, the same planner, model and cost that crash on 83%
  of courses complete 89%. Most of A's failures on these courses are therefore failures of global
  route-finding (a 10-step horizon aimed at a goal behind a wall), not of local control along a feasible
  route.
- B's 8 failures are all collisions, and all 8 are courses where A also failed.

### B's 8 failures

Read from B's step log (`runs/phase05/B/steps.csv`); B flew with the veto in shadow mode, so the log records
what the veto would have done without it acting.

| course | steps flown | waypoints | veto firing, final consecutive steps | of last 5 steps, veto would change | max speed in last 5 steps (m/s) |
|---|---|---|---|---|---|
| 1350008 | 160 | 2 | 4 | 1 | 1.789 |
| 1350013 | 62 | 1 | 3 | 3 | 1.701 |
| 1350018 | 129 | 2 | 4 | 4 | 1.135 |
| 1350020 | 137 | 2 | 4 | 3 | 0.553 |
| 1350024 | 120 | 2 | 3 | 2 | 0.826 |
| 1350039 | 87 | 2 | 2 | 1 | 1.829 |
| 1350046 | 19 | 0 | 4 | 3 | 0.875 |
| 1350064 | 96 | 2 | 2 | 3 | 1.420 |

- All 8 are collisions. In all 8 the shadow veto was firing on the last 2 to 4 steps before impact and would
  have changed the command on 1 to 4 of the last 5 steps.
- 5 of the 8 were flying faster than 1.116 m/s, the top row of the stop table, in those last 5 steps. The
  table is flat above that speed, so the veto's stopping distance is too short there.
- The veto would also have acted in flights that succeeded without it: in 50 of B's 67 successes it would
  have changed at least one step (median 3 steps over all 67, most 11). Applying it could cost some of
  those, as it cost A one course in arm C.
- This is a count of what the veto would have changed, not a result. Whether B with the veto applied
  finishes more courses has not been flown.
- **Future work, not done in this phase (user's decision, 2026-11-29): B with the veto applied.** The most
  it could add is 8 courses (67 to 75); the veto would also act in 50 of B's 67 successes, so a net loss
  is as plausible as a gain; and 5 of the 8 crashes were above the stop table's top speed, where the veto
  acts too late. It would need a new controller (the veto applies only to `mpc+veto`), predictions
  registered before the flight, and a gate rerun.

### Reading C

The veto's effect is reported per outcome, because the three move differently:

- **Collisions fell**: 62 → 49. 15 courses crashed only under A and 2 only under C (p = 0.0023). C1 holds.
- **Successes rose**: 12 → 20. 9 courses gained, 1 lost (1350074), p = 0.021, interval 0.027 to 0.191.
  This was predicted *not* to happen (C3), and C3 fails. The stated power analysis expected effects under
  about 10 points to be "not shown"; this one is 10.7 points with a 9–1 discordant split, which exact
  McNemar does detect. The interval's lower end is 2.7 points, with one flight per arm and one controller
  seed: the gain is supported by the pre-registered test and its size is poorly pinned down.
- **Timeouts**: 1 → 6 (p = 0.125). C2 predicted a significant rise; the direction is as predicted and the
  test does not reach 0.05, so C2 fails as stated and the stall effect is not shown. Mean episode length
  went from 8.0 s to 19.4 s (T5).
- C still crashes on 65% of courses.

Veto activity (`steps-summary.json`): a ray fires on 0.232 of C's 14530 steps (C4 holds, band 0.10–0.30);
the command was changed on 0.200 of steps; per-episode median firing fraction 0.221. True clearance at
applied steps: median 0.160 m (p10 0.073, p90 0.235); nuisance fraction 0.0. For comparison the shadow veto
(logged, never applied) fired on 0.251 of A's steps and 0.041 of B's.

C5 fails: the one course C lost (1350074) has no gate crossing in A's log, so there is no gate pass for the
veto to have interfered with. Across all courses A's log has 8 gate crossings, B's 86 and C's 16.

Crash speed (report-only, added before any arm flew): the peak step-average speed over the last five steps
before impact exceeded 1.116 m/s, the stopping table's top measured speed, in 21 of A's 62 crashes (34%),
37 of C's 49 (76%) and 5 of B's 8. Three quarters of C's crashes are above the speed range the stopping
table was measured on (extended by slope under A1).

### Predictions (part 5)

| | result |
|---|---|
| S0 | holds |
| B1 | holds |
| B2 | holds |
| C1 | holds |
| C2 | fails (not shown: 6 vs 1 timeouts, p = 0.125) |
| C3 | fails (C gained successes, +0.107, interval above 0) |
| C4 | holds (0.232) |
| C5 | fails (the lost course has no gate pass in A) |
| D0–D3 | not tested (D not flown) |

### Is the retrained model a better pilot than the old baseline?

Not answerable from paired data. The phase 04 hover probe flew the old baseline (`world-matrix/mixed/seed0`,
uncalibrated) on ids 1340000–1340049; phase 05 flew 1350000–1350074. The two sets share no course. Unpaired,
on different courses: old baseline 5/50 successes and 45/50 collisions, arm A 12/75 and 62/75 (Fisher exact
p = 0.43 and 0.31). Nothing is shown either way.

### Records

Mutation batteries (run / killed): T0 7/7, T1 7/7, T2 18/18 after A1, T3a 6/6, T3b 13/13, T3c 16/16,
T3d 29/29, T4a 24/24; the per-task sections give the survivors that led to added tests, the re-delegations
and the take-overs. Live smokes: T3b (C, collision at 4.0 s), T4a (B, success 3/3), T4b (A, byte-identical
to the frozen log), T5 (C); the T6b smoke and the re-diff of the B golden after T6b were not run because
T6b was not built. Checkpoint sha256 `47598535…e2d1`, stop table `7ff36e79…410c` (full values in T4b).

Gates at `7aa925e`, after the last code change: full suite 468 passed; `dreamnav smoke` exit 0; G2 sparse and
challenge `episodes.csv` identical to the phase 04 golden; G3 training half identical to the golden
(`train-mixed-2ep-a`); G5 range check exit 0; G6 run outputs git-ignored and `git status -- data runs` empty.
The G3 forecast half was skipped on purpose: spec §2 forbids `eval-world --split test` in this phase, and no
training or model code changed.

## PPO on challenge

Exploratory, at the user's instruction after A, B and C were scored; set-up and predictions Q1–Q3 were
committed first (`predictions.md` part 6, `7aa925e`). Not in the phase 05 spec.

**The challenge-trained PPO completed none of the 75 courses.** It crashed on 25 and ran out the 60 s clock
on 50.

- Training: `dreamnav train-ppo --scenario challenge --transitions 400000 --envs 4 --seed 0`, code unchanged,
  401,408 transitions in 789 s, one run, no rerun, no tuning. `runs/ppo-challenge/ppo.zip` sha256
  `c6448f0bb1a8093766d359b01f019ffc9a78035027b6720f00522e526485213b`.
- Flight: the same 75 validation courses as A–C (ids 1350000–1350074), `--controllers ppo --seed 0`, to
  `runs/phase05/PPO`; 75 rows, ids checked. Reference with no prediction: the sparse-trained
  `runs/ppo/ppo.zip` (200,704 transitions, sha256 `9ddbb4f4…a8db`) on the same courses, to
  `runs/phase05/PPO-sparse`; the command accepted it.
- Comparison: `runs/phase05/compare-ppo.json` (A, B, C, PPO; `compare.json` is untouched).

| arm | success (Wilson 95%) | collision (Wilson 95%) | timeout | mean waypoints (of 3) |
|---|---|---|---|---|
| PPO, challenge-trained | 0/75 = 0.000 (0.000–0.049) | 25/75 = 0.333 (0.237–0.446) | 50 | 0.19 |
| PPO, sparse-trained (reference) | 0/75 = 0.000 (0.000–0.049) | 63/75 = 0.840 (0.741–0.906) | 12 | 0.20 |
| A `mpc` (from T8) | 12/75 = 0.160 (0.094–0.259) | 62/75 = 0.827 (0.726–0.896) | 1 | 0.97 |

Paired by course against the challenge-trained PPO (difference = PPO − first, Newcombe 95% interval, exact
two-sided McNemar):

| pair | outcome | only first / only PPO | difference | interval | p |
|---|---|---|---|---|---|
| A vs PPO | success | 12 / 0 | −0.160 | −0.259 to −0.078 | 0.00049 |
| A vs PPO | collision | 43 / 6 | −0.493 | −0.619 to −0.333 | 5.7e-08 |
| A vs PPO | timeout | 0 / 49 | +0.653 | 0.531 to 0.749 | < 1e-14 |
| B vs PPO | success | 67 / 0 | −0.893 | −0.945 to −0.791 | < 1e-15 |
| C vs PPO | success | 20 / 0 | −0.267 | −0.376 to −0.167 | 1.9e-06 |

Predictions: Q1 holds (fewer successes than B). Q2 fails: PPO was predicted to be no different from A and is
worse, 0 against 12. Q3 holds (at most 15).

What this shows and does not:

- PPO crashes less than A (25 against 62) but only because it does not get anywhere: it reached the first
  waypoint on 14 courses and the second on none, while flying 29.4 m per course on average against A's
  5.6 m. It wanders and times out.
- Training on the challenge courses changed how PPO fails, not whether it succeeds: the sparse-trained
  PPO crashes on 63 of the same courses, the challenge-trained one on 25, and both complete none.
- This is one seed, one training run, 400,000 transitions and untuned hyperparameters. Mean episode reward was
  still rising in the last logged updates. It says this PPO at this budget does not fly these courses; it does
  not say PPO cannot.

## PPO at a longer budget

Added after phase 05 closed, at the user's instruction, to answer the objection that the 400,000-transition
PPO was only undertrained. Set-up and predictions R1–R4 were committed before training (`predictions.md`
part 7, `beab041`).

**Five times the budget, three seeds: still no course completed.**

- Training: `dreamnav train-ppo --scenario challenge --transitions 2000000 --envs 4 --seed S` for S = 0, 1,
  2; code and hyperparameters unchanged; 2,002,944 transitions each, about 77 minutes each, one run per
  seed, no rerun. Policies and logs in `runs/ppo-challenge-2m/seedS/`.
- Flight: each seed's end-of-training policy on the same 75 validation courses (ids 1350000–1350074), to
  `runs/phase05/PPO-2m-sS`; 75 rows each, ids checked. Comparison in `runs/phase05/compare-ppo-2m.json`.

| PPO, 2M transitions | success | collision | timeout | courses reaching waypoint 1 / 2 | training reward: start, at 400k, end |
|---|---|---|---|---|---|
| seed 0 | 0/75 | 51 | 24 | 8 / 1 | −33.4, −18.8, −18.1 |
| seed 1 | 0/75 | 44 | 31 | 10 / 0 | −32.8, −19.4, −21.6 |
| seed 2 | 0/75 | 37 | 38 | 3 / 1 | −33.0, −21.2, −23.2 |

Training reward is the mean of ten consecutive log rows (mean episode reward on training courses).

![PPO training reward against transitions, three seeds](ppo_learning_curves.png)

The curves rise until about 400,000 to 500,000 transitions and are flat or slightly falling for the
remaining 1.5 million, in all three seeds (`scripts/ppo_learning_curves.py`; figure 5 of the project).

Predictions: R1 holds (no seed above A's 12), R2 holds (each seed is significantly worse than A, 0 against
12, p = 0.00049), R3 holds (each significantly worse than B). R4 fails: at least one seed was predicted to
complete at least one course, and none did.

What this shows and does not:

- The 0/75 at 400,000 transitions was not a matter of stopping early. More of the same training does not
  help: the reward stops improving at about the point where the first run ended.
- This is PPO at this budget: 2,000,000 transitions, the default network and hyperparameters, no tuning,
  no curriculum, no reward change. It does not show that PPO cannot fly these courses.
- A against PPO is the like-for-like comparison (both read only the observation): 12 against 0 of 75.
- The same six arms were then flown once on the 100 reserved test courses:
  [final confirmation](../../final-confirmation.md).

## Exploratory checks

Run on 2026-11-30 at the user's instruction, after phase 05 and the final confirmation closed. Flights only:
no code, parameter or training change. Predictions X1–X8 were committed first (`predictions.md` part 9,
commit `0014edf`). These results are **exploratory**: they do not change any conclusion above. All flights
use validation ids 1350000–1350074, 75 courses, one pass, output `runs/exploratory/`. The challenge
courses are the ones every phase 05 arm already flew, so checks 2 and 3 are not on fresh courses. The
sparse courses are fresh.

**1. Sparse courses: do the changes hurt on easy courses?** No sign of it.

| flight | model | success | collision | timeout | vetoed steps |
|---|---|---|---|---|---|
| `sparse-A` `mpc` | final | 75/75 | 0 | 0 | 0 |
| `sparse-C` `mpc+veto` | final | 75/75 | 0 | 0 | 13 |
| `sparse-old` `mpc` | old | 75/75 | 0 | 0 | 0 |

Every flight completed every course (Wilson 95% interval 0.951–1.000), so no pair differs on any course.
The veto acted on 13 steps in the whole run and caused no timeout. The retrained model with its lower risk
threshold (0.232 against 0.85) flies sparse courses as well as the old one. With 75 courses a loss of a
few percent could not be seen.

Arm B (`mpc+subgoal`) was not flown, and X2 is recorded as not applicable. Sparse courses carry no route
(`env.paths` is `None`), so the command crashed at the first course before writing a result
(`dreamnav/route_subgoals.py:80`). The only sensible code change makes the subgoal equal to the plain
waypoint when a course has no route. B would then fly exactly as A does, and A already completed 75 of 75,
so the flight would test the new fallback code and nothing about the method. The code was left unchanged.

**2. Old model on arm A's courses: does the retrained model fly better?** Yes, on these courses.

| flight | success | Wilson 95% | collision | timeout |
|---|---|---|---|---|
| A (final model, phase 05) | 12/75 | 0.094–0.259 | 62 | 1 |
| `old-challenge` (old model) | 3/75 | 0.014–0.111 | 72 | 0 |

9 courses were completed only by A and none only by the old model (exact McNemar p = 0.0039); collisions
62 against 72 (p = 0.0020). This was predicted to be a null (X5), and that prediction failed. The two
models differ in training data, the lead head, calibration and the risk threshold at once, so the gain
belongs to the retrained package as a whole and cannot be credited to the new data alone. Both remain far
below arm B (67/75). The check reused the 75 validation courses, so it is exploratory.

**3. Longer planning horizon: does looking further ahead help?** No. It does not help at 20 and it hurts
at 30.

| flight | horizon | success | collision | timeout | A only / this only | McNemar p | mean planning time | fallbacks |
|---|---|---|---|---|---|---|---|---|
| A | 10 | 12/75 | 62 | 1 | n/a | n/a | 18.1 ms | 68 |
| `h20` | 20 | 9/75 | 65 | 1 | 6 / 3 | 0.51 | 36.5 ms | 83 |
| `h30` | 30 | 5/75 | 68 | 2 | 7 / 0 | 0.016 | 53.6 ms | 149 |

Horizon 20 is not shown to differ from horizon 10 (X6 holds). Horizon 30 is significantly worse (X7
predicted "not significant" and fails; the direction is the one expected). Planning time grew in proportion
to the horizon and no step missed the 100 ms deadline (highest per-course 95th percentile 62.9 ms), so
the result is not an effect of slow planning (X8 holds). The planner fell back more often as the horizon
grew.

What this changes: the 1-second horizon is not the bottleneck. The planner lacks a route, and a longer
horizon with this model does not supply one. Two explanations fit the drop, and this check cannot separate
them. First, model error compounds over more steps (the model was trained with 5-step rollouts). Second,
the candidate count was not scaled with the horizon: the same 128 candidates were spread over an action
sequence up to three times as long, so the search got thinner. The check reused the 75 validation courses,
so it is exploratory.

Scoring: `runs/exploratory/compare-sparse.json`, `runs/exploratory/compare-challenge.json`
(`scripts/nav_compare.py`). No figure was added.

### Two further checks

Run on 2026-11-30 after the three checks above were seen. Predictions Y1–Y5 were committed first
(`predictions.md` part 10, commit `f0c30a5`). Flights only, same 75 validation challenge courses, one pass
each. These courses have been flown by every earlier arm, so both checks are **exploratory**.

**4. Arm B with the old model: once the planner has a route, does the retrained model still matter?**
Yes. The route gives most of the gain, and the retrained model adds a further, significant part.

| flight | model | route subgoals | success | Wilson 95% | collision |
|---|---|---|---|---|---|
| `old-challenge` | old | no | 3/75 | 0.014–0.111 | 72 |
| A | final | no | 12/75 | 0.094–0.259 | 62 |
| `B-old` | old | yes | 49/75 | 0.541–0.751 | 26 |
| B | final | yes | 67/75 | 0.803–0.945 | 8 |

With the old model, adding the route raises success from 3 to 49 (46 courses only `B-old` completed, none
only `old-challenge`; p < 1e-13). With the route, the retrained model raises it from 49 to 67 (21 courses
only B, 3 only `B-old`; p = 0.00028), and collisions fall from 26 to 8. Both predictions held (Y1, Y2). As
before, the two models differ in data, lead head, calibration and risk threshold at once, so the second
step is credited to the retrained package, not to the data alone.

**5. Longer horizon with more candidates: was the drop caused by a thinner search?** Not shown. Scaling
the candidate count with the horizon did not bring a significant recovery.

| flight | horizon | candidates | success | against the part 9 flight at this horizon | against A | mean planning time | deadline misses |
|---|---|---|---|---|---|---|---|
| A | 10 | 128 | 12/75 | n/a | n/a | 18.1 ms | none |
| `h20` | 20 | 128 | 9/75 | n/a | p = 0.51 | 36.5 ms | none |
| `h20-c256` | 20 | 256 | 12/75 | p = 0.55 | p = 1 | 56.4 ms | none |
| `h30` | 30 | 128 | 5/75 | n/a | p = 0.016 | 53.6 ms | none |
| `h30-c384` | 30 | 384 | 7/75 | p = 0.63 | p = 0.0625 | 118.0 ms | every step |

At horizon 20 the scaled flight equals A's count (12), but neither horizon-20 flight differs significantly
from A or from the other. At horizon 30 the scaled flight stays low (7 against 5), with significantly more
collisions than A (68 against 62, p = 0.031), and it cannot run at 10 Hz on this machine: every planning
step took longer than 100 ms. All three predictions held (Y3, Y4, Y5). So more candidates do not make a
longer horizon useful. This points towards compounding model error as the main cause of the horizon-30
drop, but it does not prove it: elites (16) and iterations (4) were not scaled, the differences between
flights at the same horizon are within what 75 courses can resolve, and even 384 candidates may be too
few for a 30-step sequence. The statement above stands: the planner lacks a route, and a longer horizon
with this model does not supply one.

Scoring: `runs/exploratory/compare-part10.json`. No figure was added.

Not run, noted for later: flying A and B once on a new, never-used challenge validation span, as an
untouched replication of the main comparison. It needs a new id range and its own predictions first.

### Which part of the retraining helps arm B

Run on 2026-11-30 after check 4 was seen. Predictions Z1–Z4 were committed first (`predictions.md` part 11,
commit `84005ba`), before the calibration fit and before any flight. No code change and no model training.
Same 75 validation challenge courses, one pass each, so this is **exploratory**; these courses have now
carried many comparisons, and each step of the ladder is a single training seed.

**6. A ladder of models under arm B.** Check 4 left a gap of 18 courses between the old model (49/75) and
the final model (67/75), with several differences mixed together. Every flight below is the phase 05 B
command with only the checkpoint changed.

| flight | model | change from the row above | success | Wilson 95% | collision | against the row above |
|---|---|---|---|---|---|---|
| `B-old` | old, not calibrated | n/a | 49/75 | 0.541–0.751 | 26 | n/a |
| `B-old-cal` | old, calibrated | calibration alone | 48/75 | 0.527–0.739 | 27 | 8 / 7, p = 1 |
| `B-400k` | `mixed-400k` | about twice the data, still no planner-flown data; stage W recipe | 56/75 | 0.638–0.831 | 18 | 10 / 18, p = 0.19 |
| `B-mpc` | `mixed+mpc` | planner-flown data in the training set | 71/75 | 0.871–0.979 | 4 | 2 / 17, p = 0.00073 |
| B | `mixed+mpc-lead5` (final) | lead head | 67/75 | 0.803–0.945 | 8 | 7 / 3, p = 0.34 |

The pairs are "courses only the row above completed / courses only this row completed". One course in
`B-400k` timed out.

- **Calibration alone changes nothing measurable** (49 against 48). Reading the code showed that
  calibration does enter the planner's score (`dreamnav/planner.py:79`, `:85`), so this had to be tested
  and could not be assumed. The old model's fitted curve is a = 0.630, b = -1.748, threshold 0.342.
- **More data without planner-flown data gives a gain that is not shown to be real** (48 to 56, p = 0.19).
- **Planner-flown data is the step that matters** (56 to 71, p = 0.00073; collisions 18 to 4). This is
  the only significant step on the ladder, and all four predictions held. It answers the question left
  open by checks 2 and 4: the gain of the retrained package comes mainly from the planner-flown data,
  not from calibration, the threshold or the lead head.
- **The lead head does not help plain flying** (71 without it, 67 with it, p = 0.34). Arm B does not use
  the lead head to act, so this is the expected null. The lead head's own purpose, warning ahead of a
  collision, is judged in phase 04, not here.

Limits. One training seed per step: the significant step compares two single models, and the stage W
matrix holds seeds 1 and 2 of each that were not flown. The step from `B-old-cal` to `B-400k` changes the
amount of data and the training recipe together. `mixed+mpc` and `mixed-400k` have nearly the same number
of transitions (400,242 and 400,264), so the planner-flown step is not an effect of size.

Scoring: `runs/exploratory/compare-part11.json`; calibrated old model in `runs/exploratory/old-cal/`. No
figure was added.

### The planner-flown data step across training seeds

Run on 2026-11-30 after check 6 was seen. Predictions S1–S3 were committed first (`predictions.md` part 12,
commit `7abc686`), before any flight. No code change, no training and no calibration fit: seeds 1 and 2 of
`mixed-400k` and `mixed+mpc` come from the stage W matrix and had not been flown. Same 75 validation
challenge courses, one pass each, so this is **exploratory**.

**7. Seeds 1 and 2 of the two models on either side of the significant step.** Check 6 compared one
trained model per side (seed 0). Every flight below is the arm B command of check 6 with only the
checkpoint changed; seed 0 is the check 6 flight and was not flown again.

| training seed | `mixed-400k` success | collision | `mixed+mpc` success | collision | only `mixed-400k` / only `mixed+mpc` |
|---|---|---|---|---|---|
| 0 (check 6) | 56/75 (0.638–0.831) | 18 | 71/75 (0.871–0.979) | 4 | 2 / 17, p = 0.00073 |
| 1 | 53/75 (0.596–0.798) | 21 | 57/75 (0.652–0.842) | 17 | 10 / 14, p = 0.54 |
| 2 | 57/75 (0.652–0.842) | 18 | 64/75 (0.756–0.916) | 11 | 7 / 14, p = 0.19 |
| mean | 55.3 | 19.0 | 64.0 | 10.7 | n/a |

Intervals are Wilson 95%. One course timed out in each of `mixed-400k` seeds 0 and 1 and `mixed+mpc` seed 1.

- **The direction holds for all three seeds, the size does not** (S1 holds; S2 and S3 fail). The model
  trained with planner-flown data completes more courses at every seed, but the gain is 15, 4 and 7
  courses, and only the seed 0 pair is significant.
- **Seed 0 of `mixed+mpc` is the best of its three seeds.** It differs from seed 1 of the same model by
  14 courses (3 only seed 1, 17 only seed 0; p = 0.0026). The spread between training seeds of one model
  (57 to 71) is as large as the step check 6 reported. The three `mixed-400k` seeds agree closely (53 to
  57; no pair differs, p at least 0.58).
- **This weakens check 6.** "Planner-flown data is the step that matters" rested on the most favourable
  seed. What the three seeds support is: planner-flown data helps on average (about 9 courses, 55.3 to
  64.0), with a size that depends strongly on the training seed and is not shown for seeds 1 and 2 taken
  alone. The other steps of the ladder (calibration, more data, lead head) were flown at seed 0 only, so
  their nulls carry the same limit.
- **It also bears on the final model.** The phase 05 model (`mixed+mpc-lead5`, 67/75 here) is a seed 0
  model with the same training data as `mixed+mpc`. Its seeds 1 and 2 exist in the stage W matrix but were not flown, so how much of the
  arm B result depends on that seed is not known.

Limits. Three seeds per side are too few for a test across seeds; the across-seed reading is descriptive.
Seed 1 of one model and seed 1 of the other share only the seed number. All nine cross pairs are in the
scoring file.

Scoring: `runs/exploratory/compare-part12.json`. No figure was added.

### Arm B with the other training seeds of the final model

Run on 2026-11-30 after check 7 was seen. Predictions T1–T3 were committed first (`predictions.md` part 13,
commit `623dc57`), before any flight. No code change, no training and no calibration fit: seeds 1 and 2 of
`mixed+mpc-lead5` come from the stage W matrix and had not been flown. Same 75 validation challenge
courses, one pass each, so this is **exploratory**.

**8. Seeds 1 and 2 of the final model under arm B.** Check 7 showed that `mixed+mpc`, the same training
data without the lead head, completes 71, 57 and 64 courses depending on the training seed. The phase 05
model is seed 0 of `mixed+mpc-lead5`. Both flights below are the phase 05 arm B command with only the
checkpoint changed.

| training seed | `mixed+mpc-lead5` success | Wilson 95% | collision | against arm A (12/75) | `mixed+mpc` (check 7) | only lead5 / only `mixed+mpc` |
|---|---|---|---|---|---|---|
| 0 (phase 05 arm B) | 67/75 | 0.803–0.945 | 8 | 0 / 55, p = 5.6e-17 | 71/75 | 3 / 7, p = 0.34 |
| 1 | 69/75 | 0.836–0.963 | 6 | 1 / 58, p = 2.1e-16 | 57/75 | 14 / 2, p = 0.0042 |
| 2 | 69/75 | 0.836–0.963 | 6 | 1 / 58, p = 2.1e-16 | 64/75 | 8 / 3, p = 0.23 |
| mean | 68.3 | n/a | 6.7 | n/a | 64.0 | n/a |

"Against arm A" is "courses only A completed / courses only this flight completed". No flight timed out.

- **The arm B result does not depend on the training seed of the final model** (T1 and T2 hold). The
  three seeds complete 67, 69 and 69 courses; no pair of them differs (p at least 0.77), and each is far
  above arm A. The concern raised in check 7 for the final model is not borne out.
- **The final model is steadier across seeds than `mixed+mpc`** (67 to 69 against 57 to 71). At seed 1
  the model with the lead head completes 12 more courses than the one without, and that pair is
  significant (T3 fails).
- **Check 6's reading of the lead head is weakened.** "The lead head does not help plain flying" rested
  on seed 0, the one seed where `mixed+mpc` flew best. Over three seeds the model with the lead head
  averages 68.3 against 64.0 and is better at two of three seeds. That training with the lead head makes
  the model more reliable for flying is suggested, not shown: it is one significant pair out of three,
  on courses that have carried many comparisons, and arm B still does not use the lead head to act.

Limits. Three seeds per side are too few for a test across seeds; the across-seed reading is descriptive.
The stopping table was built for the seed 0 model; in arm B it only logs.

Scoring: `runs/exploratory/compare-part13.json`. No figure was added.

### Three last checks

Run on 2026-11-30 after check 8 was seen. Predictions U1–U3 and V1–V2 were committed first
(`predictions.md` part 14, commit `257a55c`), before any flight. No code change, no training and no
calibration fit. Same 75 validation challenge courses, one pass each, so this is **exploratory**.

**9. Arms A and C with seeds 1 and 2 of the final model.** The validation veto result rested on seed 0.
The stopping table is reused: it holds measured stopping distances and does not depend on the world model.

| training seed | A `mpc` success | collision | timeout | C `mpc+veto` success | collision | timeout | only A / only C |
|---|---|---|---|---|---|---|---|
| 0 (phase 05) | 12/75 | 62 | 1 | 20/75 | 49 | 6 | 1 / 9, p = 0.021 |
| 1 | 8/75 | 52 | 15 | 20/75 | 27 | 28 | 2 / 14, p = 0.0042 |
| 2 | 5/75 | 65 | 5 | 20/75 | 30 | 25 | 0 / 15, p = 0.000061 |

- **The veto gain holds at every seed and is larger at seeds 1 and 2** (U1–U3 hold). Arm C completes 20
  courses at all three seeds; the three C flights do not differ in success (p = 1 for each pair). The
  seed 0 result was the least favourable of the three for the veto, because arm A did best at seed 0.
- **Arm A varies with the seed (12, 8, 5), arm C does not.** No pair of A flights differs significantly
  in success (smallest p = 0.065, seed 0 against seed 2).
- **At seeds 1 and 2 the veto turns more collisions into timeouts.** Collisions fall from 52 to 27 and
  from 65 to 30, while timeouts rise to 28 and 25. A timeout is a course not completed, so the success
  count is the fair summary; the veto stops the drone, it does not find the way.

**10. The lead head without planner-flown data.** With checks 7 and 8 this completes a two-by-two design
under arm B, three training seeds per cell.

| | no lead head | lead head (5 steps) |
|---|---|---|
| no planner-flown data | `mixed-400k`: 56, 53, 57 (mean 55.3) | `mixed-400k-lead5`: 69, 65, 69 (mean 67.7) |
| planner-flown data | `mixed+mpc`: 71, 57, 64 (mean 64.0) | `mixed+mpc-lead5`: 67, 69, 69 (mean 68.3) |

Collisions for `mixed-400k-lead5` are 6, 10 and 6; no timeouts.

- **Both predictions failed, and the failure is informative.** The lead head alone lifts `mixed-400k`
  from 55.3 to 67.7, significant at every seed (3 courses lost and 16 gained, p = 0.0044; 6 and 18,
  p = 0.023; 4 and 16, p = 0.012).
- **With the lead head, planner-flown data adds nothing measurable** (67.7 against 68.3; same-seed pairs
  p = 0.77, 0.34 and 1).
- **This replaces the reading of check 6.** Check 6 concluded, from seed 0 alone, that planner-flown data
  was the step that mattered and that the lead head did not help plain flying. Over three seeds and all
  four cells the picture is the reverse: training with the lead head is the consistent step (about 12
  courses without planner-flown data, about 4 with it, and a much smaller spread between seeds), and
  planner-flown data helps only when the lead head is absent (about 9 courses, seed-dependent). Arm B
  never uses the lead head to act, so the gain comes from what the extra training target does to the
  model, not from the warning itself. Why it does this was not examined.
- The final model has both, so the phase 05 arm B result stands as reported.

**11. Planner fallbacks (no flight, no prediction).** A fallback is a step on which the planner returns a
hover command: the observation is not finite, no candidate passes the plausibility filter, or the chosen
plan's first-step risk is above the threshold (`dreamnav/planner.py:114`, `:144`, `:150`). Arm B flights
of checks 6 to 8 showed either about 490 to 500 fallbacks or 19 to 63.

| flight | success | fallbacks | largest single course | the rest |
|---|---|---|---|---|
| `B-400k` | 56 | 495 | 458 (course 1350057, timeout) | 37 |
| `B-400k-s1` | 53 | 488 | 393 (course 1350072, timeout) | 95 |
| `B-mpc-s1` | 57 | 498 | 466 (course 1350005, timeout) | 32 |
| the other nine flights of the two-by-two design | 57 to 71 | 18 to 63 | at most 12 | n/a |

- **The two groups are an artefact of one course per flight.** In each high flight a single course
  carries almost all fallbacks, and it is that flight's one timeout: the planner finds no valid candidate,
  hovers, and stays in that state to the 600-step limit. It is a different course in each flight, and the
  same course has at most 2 fallbacks in the eight other flights of checks 6 to 8. That the three totals are all near 490 is
  coincidence.
- **Fallbacks do not explain the differences between seeds.** The stuck hover costs each of those three
  flights exactly one course. The gaps between seeds are collisions. Nearly all fallbacks are of the
  "no valid candidate" kind; risk-threshold fallbacks are 1 to 9 per flight, and neither the threshold nor
  the calibration curve relates to fallback counts or to success across flights.
- Not determined: which plausibility test rejects every candidate in the stuck state, and why the state
  does not clear. That would need the model replayed on those three courses.

Scoring: `runs/exploratory/compare-part14-veto.json`, `runs/exploratory/compare-part14-lead.json`. No
figure was added.
