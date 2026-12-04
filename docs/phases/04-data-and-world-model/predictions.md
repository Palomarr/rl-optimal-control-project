# Phase 04 stage W — pre-registered predictions

Part 1 was written on 2026-11-27 on branch `wm/phase-04` and committed **before any `calibrate` run**
(plan T8 step 1). Part 2 (the lead-time baseline and the required lead) is committed before any training
(plan T8 step 5). Sources: `spec.md` §4.2 and §6, the mapping table of `plan-stage-w.md`, the user's
approval of 2026-11-27, and the code as committed (`scripts/world_v2_table.py`, `scripts/lead_time.py`).
A failed prediction is a result, not a blocker. Nothing in part 1 is edited after its commit; results are
added on the `Result:` lines only.

## Part 1

### Predictions P1–P5 (verbatim from `spec.md` §6)

- **P1** After Platt scaling, the baseline model's one-step Brier is below the base-rate Brier on the
  planner-like validation set for both scenarios. Fails if either is at or above.

  Reading: the "planner-like validation set" is the four directories `val-sparse-v2`, `val-challenge-v2`,
  `val-mpc-sparse` and `val-mpc-challenge`. "Both scenarios" pools the two directories of each scenario
  (sparse: `val-sparse-v2` + `val-mpc-sparse`; challenge: `val-challenge-v2` + `val-mpc-challenge`),
  because `val-mpc-sparse` alone has no collision. Read from `eval-world --split val --max-windows 0` on
  each pooled pair: `calibrated.one_step_collision_all_transitions.brier_score` against
  `base_rate_brier_score` of the same block. The baseline model is the phase 02 mixed checkpoints
  (`runs/world-matrix/mixed/seed<s>/world.pt`, s = 0, 1, 2) after `calibrate` on the four directories.

  Result: **holds** on all three seeds and both scenarios (T8 step 3). Calibrated one-step Brier, seeds
  0 / 1 / 2: sparse pair 0.00090 / 0.00092 / 0.00095 against a base-rate Brier of 0.00176; challenge pair
  0.00593 / 0.00611 / 0.00597 against 0.00752. Before calibration seeds 1 and 2 were above the base rate
  on the challenge pair (0.01513, 0.01047) and seed 1 on the sparse pair (0.00201). The two-parameter map
  was fitted on these same four directories, so this is an in-sample reading, as registered.

- **P2** Fitted `b` is negative for all three phase 02 mixed seeds (the weight of 20 inflates the logits).

  Reading: `collision_b` of each of the three calibrated checkpoints `mixed-200k/seed<s>/world.pt`.

  Result: **holds** (T8 step 3). `collision_b` = −1.7480 / −2.6683 / −2.1965 for seeds 0 / 1 / 2
  (`collision_a` = 0.6297 / 0.5351 / 0.5464; `risk_threshold` = 0.3417 / 0.1493 / 0.2229).

- **P3** `mixed-400k` is within 0.02 of `mixed-200k` or better on 10-step LiDAR skill on both v2 validation sets.

  Reading: seed-mean `skill` (horizon 10, `1 − lidar_rmse / persistence_lidar_rmse`) of the
  `world_v2_table.py` table on `val-sparse-v2` and on `val-challenge-v2`.

  Result: **holds** (T11 step 2). `mixed-400k` 0.175 against `mixed-200k` 0.183 on `val-sparse-v2` (0.008
  below, inside the 0.02) and 0.224 against 0.223 on `val-challenge-v2` (better). Twice the data did not
  raise the skill; the `mixed-400k` runs stopped early at epochs 20–28, the reference ran 60.

- **P4** `mixed+mpc` has a lower calibrated Brier on `val-mpc` than `mixed-400k`, by more than the seed range.

  Reading: the table's `brier` column (calibrated one-step Brier over all transitions of the two `val-mpc`
  directories, seed mean, minimum and maximum). "By more than the seed range" is not defined in the spec
  or the plan; the reading fixed here, before any run (chosen at T8, not yet confirmed by the user): the
  seed-mean Brier of `mixed-400k` minus that of `mixed+mpc` is larger than the larger of the two configs'
  seed ranges (maximum − minimum over the three seeds).

  Result: **holds** (T11 step 2). Seed-mean Brier 0.00465 for `mixed+mpc` against 0.00694 for `mixed-400k`:
  a difference of 0.00229 against seed ranges of 0.00027 and 0.00022.

- **P5** No new-data config loses more than 0.03 of 10-step LiDAR skill against `mixed-400k` on either v2 set.

  Reading: seed-mean `skill` of `mixed+collision`, `mixed+mpc` and `mixed+collision+mpc` against
  `mixed-400k`, on each of the two v2 validation sets.

  Result: **holds** (T11 step 2). No config loses skill at all: against `mixed-400k` (0.175 / 0.224 on
  `val-sparse-v2` / `val-challenge-v2`), `mixed+collision` has 0.187 / 0.237, `mixed+mpc` 0.193 / 0.227 and
  `mixed+collision+mpc` 0.200 / 0.233.

- Closed-loop predictions are written at gate 2, before any E1 flight.

### Shortlist rule (as `shortlist()` in `scripts/world_v2_table.py` implements it)

The table has one row per run-directory name with the seed mean, minimum and maximum of the 10-step LiDAR
skill on `val-sparse-v2` and on `val-challenge-v2`, of the calibrated one-step Brier on `val-mpc`, and of
the validation loss without the lead term.

1. Candidates are the rows that are not a lead arm (`lead is None`) and are not `mixed-200k`.
   `mixed-200k` is a reference only: it is never a candidate and never sets the bar.
2. For each of the two v2 sets, the best skill is the highest seed-mean skill among the candidates.
3. A candidate is excluded when its seed-mean skill is more than 0.03 below the best on either set
   (strictly more: a candidate exactly 0.03 below is kept). Each failing set is listed.
4. The remaining candidates are ranked by seed-mean calibrated Brier, ascending, ties by name.
5. The shortlist is the first two of the ranking.
6. Only seed means of skill and Brier are read. No validation loss enters any ranking or exclusion, and
   no single seed's minimum or maximum does.
7. The distinct `positive_weight` values over every run of every row are listed, with whether there is
   exactly one.

### Criterion V-L: thresholds and pass conditions (`spec.md` §4.2, as `scripts/lead_time.py` computes them)

Protocol. For lead L the model is conditioned on the real history up to L steps before a reference step
and rolled out exactly L steps along the logged actions with no real observation. The score of a window
is the maximum predicted risk over the rollout, read from the lead head for a model that has one and from
the one-step head otherwise, as a raw sigmoid with no Platt map. A window that cannot supply the L steps
is dropped. A crash window has the collision step as its reference step. Controls are kept in two groups
and never merged into one AUC: early controls (reference steps of crash episodes more than 20 steps
before impact) and no-crash controls (every reference step of an episode without a crash). Data:
`val-mpc-challenge` for the main metric, `val-mpc-sparse` for the false-alarm check, `val-challenge-v2`
for the ungated transfer report. Leads 1, 3, 5 and 10 are reported; only the gated lead `L*` is gated.

Alarm threshold. Per model and lead: the value that 5% of the challenge control windows exceed, both
groups together, each window counted once (the ⌈0.95 · n⌉-th smallest control score); an alarm is a score
strictly above it. `recall` is the fraction of crash windows that alarm; the false-alarm rate on each
control group is printed.

Required lead. `B` is the largest braking count of the measured directions, the required lead is `B + 1`,
and the gated lead `L*` is the smallest of 3, 5, 10 that is at least `B + 1`. If the required lead is
more than 10, W5-L stops and goes back to the user.

Pass. Over the arm's 3 seeds, at `L*`, all of:

1. the seed-mean AUC against early controls is at least 0.75 **and** the seed-mean recall is at least 0.40;
2. the arm beats its same-data one-step-label comparison on that AUC: paired episode bootstrap, 2000
   resamples, 95% interval on the AUC difference. One resample of the `val-mpc-challenge` episodes per
   draw is applied to every model; the statistic is the arm's seed-mean AUC against early controls minus
   the comparison's seed mean; "beats" means the 2.5th percentile of the difference is above zero;
3. the arm beats the range rule on that AUC, by the same bootstrap and level (the statistic is the arm's
   seed mean minus the rule's AUC);
4. the arm's alarm rate on `val-mpc-sparse` windows, mean over its seeds, is no higher than the
   baseline's plus 1 percentage point (0.01), **and** no seed's rate is above 5% (0.05). The baseline's
   rate is measured under the same protocol with its own threshold from the challenge controls.

Guard against buying lead time with one-step accuracy. `AUC_1` (the same protocol at L = 1, against early
controls, seed mean) may not fall more than 0.03 below the comparison arm's; a larger drop is a failure
of the arm. `lead_time.py` reports an arm as passed only when the four conditions and the guard all hold.

Not gated. The AUC against no-crash controls is reported with its episode and window counts (11 no-crash
episodes in `val-mpc-challenge` cannot carry a gate). The sparse episode alarm rate and the transfer AUCs
on `val-challenge-v2` at `L*` (against its own early and no-crash controls, separately, with counts) are
reported for every arm, the baseline and the range rule.

What it does not show. Passing V-L means the model warns in time along flown actions; whether the planner
then avoids the crash is measured only in stage E.

### Readings from the mapping table (`plan-stage-w.md`, approved 2026-11-27)

- Lead head: a second head beside the unchanged one-step head; one k per model; arms are 4 configs ×
  k ∈ {5, 10} × 3 seeds.
- An arm's training and validation loss add 0.2 × the lead-head loss. The lead term and the original
  terms are logged separately, the total is used inside one run only, and no choice between arms or
  configs reads it.
- "If the required lead is more than 10" applies to the required lead `B + 1`.
- Braking is measured on the two axes at `min(v90, max_speed_xy)` and on a diagonal at
  `min(v90, √2 · max_speed_xy)`; `B` is the largest of the three counts.
- The baseline reproduction check of `lead_time.py` compares the crash-window scores at the crash step
  with the stage D replay (`n`, `p50`, `p90`) and the episode counts; AUCs are not compared, because the
  replay scored a sample of controls and the script scores every control step.
- Platt parameters are fitted on the four planner-like validation directories and early stopping uses all
  four; the ensemble threshold is computed on the two `val-mpc` directories only.
- `calibrate` refuses a checkpoint that is already calibrated, and a fit with `a <= 0`; a refusal is a
  result, and that config is not a candidate.
- W3 is reported at horizons 1, 5, 10 and 20, with no relabelling. On the real sets every collision flag
  is on an episode's last step, so a 20-step window can hold a positive only at horizon 20.
- Recall after calibration is reported at the checkpoint's remapped threshold
  (`calibrated.risk_threshold`, the image of 0.85 under the fitted map, compared strictly above, as the
  planner hovers) next to the value at 0.5. The 0.5 column is kept for continuity with phase 02 and
  nothing is judged on it.

### Statements fixed at approval (word for word from the plan)

"Range rule (frozen before any training, no tuned constant): score = −min over valid rays i of (r_i − v_i · k / 10), where r_i is the range of ray i at the conditioning step, v_i the component of the world velocity along ray i's world direction (positive toward the ray, not clamped) and k the lead in 10 Hz steps. It is `predicted_clearance` in `scripts/lead_time.py` and is not changed after this commit."

"The range rule is a stage E arm at gate 2: applied to the model's predicted LiDAR as a clearance cost and to the real observation as a hover trigger."

"If no arm beats the rule, the rule arm goes forward and the lead head is dropped." ("Beats the rule" is V-L pass 3 at the gated lead, as `lead_time.py` computes it.)

"In E1 the lead-head arm replaces the disagreement-weight run; the budget does not grow. The lead head gets its own calibration and its own hover threshold before it flies."

"W3 is judged on the all-transition one-step block only. Horizon 20 is reported and not judged (21 positives); horizons 1, 5 and 10 hold no positive. After calibration, recall is read at the remapped threshold (`recall_at_risk_threshold`); a lower recall at 0.5 is expected."

"The total validation loss of a lead arm (with the lead term) is never compared across arms or configs; the loss without the lead term is reported, and it ranks nothing."

## Part 2 — lead-time baseline and required lead (to be filled in T8 step 5, before any training)

Written on 2026-11-27 from `runs/world-v2-matrix/braking.json` and `runs/world-v2-matrix/lead-baseline.json`
(T8 steps 2 and 4), before any stage W training run.

### Required lead

`v90` = 1.017 m/s. Braking counts: forward 2, sideways 2 (both at the 0.8 m/s axis limit), diagonal 2 (at
1.017 m/s); stopping distances 0.150 / 0.149 / 0.157 m. **`B` = 2, required lead = 3, gated lead `L*` = 3.**

### Baseline under the V-L protocol

Baseline model: `runs/world-matrix/mixed/seed0/world.pt` (phase 02 mixed, seed 0, one-step head, raw
sigmoid). `val-mpc-challenge`: 180 episodes, 169 with a crash, 11 without. `val-mpc-sparse`: 109 episodes,
none with a crash. `val-challenge-v2`: 141 episodes, 60 with a crash, 81 without. No label violation in any
of the three. Counts in the AUC columns are windows (crash / early controls, and no-crash controls) with
the episodes they come from.

| Scorer | Lead | AUC vs early controls (crash / early windows; episodes) | AUC vs no-crash controls (windows; episodes) | Recall | Threshold | False alarms, early | False alarms, no-crash | Sparse window alarm rate (windows) | Sparse episode alarm rate (episodes) |
|---|---|---|---|---|---|---|---|---|---|
| baseline head | 1 | 0.877 (169 / 5595; 169 / 129) | 0.951 (1212; 11) | 0.544 | 0.03961 | 0.0586 | 0.0099 | 0.0040 (10024) | 0.1009 (109) |
| baseline head | **3** | **0.783** (169 / 5252; 169 / 124) | 0.914 (1146; 11) | **0.272** | 0.04430 | 0.0585 | 0.0105 | **0.0045** (9370) | 0.0826 (109) |
| baseline head | 5 | 0.646 (169 / 4925; 169 / 119) | 0.827 (1080; 11) | 0.059 | 0.04924 | 0.0587 | 0.0102 | 0.0055 (8716) | 0.0917 (109) |
| baseline head | 10 | 0.553 (167 / 4154; 167 / 113) | 0.706 (915; 11) | 0.072 | 0.05861 | 0.0578 | 0.0142 | 0.0079 (7081) | 0.0917 (109) |
| range rule | 1 | 0.998 (169 / 5595; 169 / 129) | 1.000 (1212; 11) | 1.000 | −0.1320 | 0.0556 | 0.0239 | 0.0000 (10024) | 0.0000 (109) |
| range rule | **3** | **0.943** (169 / 5252; 169 / 124) | 0.972 (1146; 11) | **0.633** | −0.0632 | 0.0546 | 0.0279 | 0.0006 (9370) | 0.0183 (109) |
| range rule | 5 | 0.812 (169 / 4925; 169 / 119) | 0.891 (1080; 11) | 0.266 | 0.0333 | 0.0542 | 0.0306 | 0.0008 (8716) | 0.0183 (109) |
| range rule | 10 | 0.694 (167 / 4154; 167 / 113) | 0.769 (915; 11) | 0.108 | 0.3642 | 0.0522 | 0.0393 | 0.0023 (7081) | 0.0734 (109) |

Transfer on `val-challenge-v2` at `L*` = 3 (ungated; 60 crash windows from 60 episodes, 2977 early-control
windows from 42 episodes, 15386 no-crash windows from 81 episodes; the threshold is taken from this set's
own controls):

| Scorer | AUC vs early controls | AUC vs no-crash controls | Recall | Threshold | False alarms, early | False alarms, no-crash |
|---|---|---|---|---|---|---|
| baseline head | 0.982 | 0.992 | 0.983 | 0.001565 | 0.1767 | 0.0255 |
| range rule | 0.987 | 0.997 | 0.983 | −0.3250 | 0.1068 | 0.0390 |

Paired episode bootstrap at `L*` = 3, baseline head minus range rule, AUC against early controls: −0.161,
95% interval (−0.206, −0.122), 2000 resamples, all used. The rule is ahead of the baseline head.

### What these numbers fix

- Pass 1 at `L*` = 3 needs AUC ≥ 0.75 and recall ≥ 0.40. The baseline head has 0.783 and 0.272: it clears
  the AUC and misses the recall. The range rule has 0.943 and 0.633.
- Pass 3 means an arm's seed-mean AUC against early controls must exceed the rule's 0.943 with the
  bootstrap interval above zero. It is the binding condition, as the dry run indicated.
- Pass 4: the baseline's sparse window alarm rate at `L*` is 0.0045 (seed 0), so an arm's seed-mean rate
  may be at most 0.0145, and no seed above 0.05.
- These are the rule's numbers; `predicted_clearance` and `rule_scores` are not edited after this commit.
- All eight AUCs against early controls equal the rev 3 dry-run values quoted in the plan.


## Part 3 — rules fixed on 2026-11-27 at the user's instruction

Written after part 2 was committed, while the six W2 runs (T9) were running, before any of their results
was read and before any W5 or W5-L training run.

- **Refused calibration.** `calibrate` refuses a fit with `a <= 0`. Any run-directory name (a config, or a
  lead arm) with a refused calibration on at least one seed is excluded as a whole: it is not a shortlist
  candidate, it does not set the best skill of shortlist step 2, and it is listed in `results.md` with the
  refused seed(s) and the fitted `a`. Its other seeds are not used to stand in for it. `shortlist()` has no
  code for this; the exclusion is applied by leaving the name out of the table's input and is reported.
  A lead arm excluded this way still gets its V-L verdict reported (V-L reads raw scores), but it cannot
  go forward to stage E.
- **P4 reading confirmed.** The user confirmed the reading of "by more than the seed range" given under P4
  in part 1 (seed-mean difference larger than the larger of the two configs' maximum − minimum).


## Part 4 — early probe of the range rule as a hover trigger (2026-11-27, at the user's instruction)

Written after the `mpc+rule` controller was committed (`Add the mpc+rule controller`) and before any
flight with it: the only runs so far are the unit tests, which use an untrained model and a 10 m level.
This is a probe. No gate, shortlist or stage E decision depends on it, and it does not replace the rule
arm that the approval adds to stage E. Its result is reported whichever way it comes out.

### Set-up (fixed here)

- Pilot: the baseline checkpoint `runs/world-matrix/mixed/seed0/world.pt` with the default planner, the
  same pilot that flew `val-mpc-challenge` (uncalibrated, hover threshold 0.85), controller seed 0.
- Courses: challenge, validation ids 1340000–1340049 (`--split val --layout-offset 340000 --episodes 50`),
  recorded in `seed-ranges.md`. The block is unused and was not pre-scanned. If an id cannot be generated
  the run stops there; the ids flown by both arms are then the sample and the count is reported.
- Two arms on the same 50 courses in one `evaluate` call: `mpc` and `mpc+rule`. The comparison is paired
  by course.
- Trigger (level confirmed by the user): lead 3, hover when the predicted clearance is below 0.063 m
  (`--rule-lead 3 --rule-clearance 0.063`). 0.063 is the rule's threshold at `L*` = 3 in part 2
  (−0.0632 as a score, 5% false alarms on early controls). The clearance is `predicted_clearance` on the
  real observation with all 32 rays valid, unchanged from part 2 (`dreamnav/rule.py` is a copy that a test
  holds identical to `scripts/lead_time.py`). A rule hover commands zero velocity for that step without
  asking the planner and clears the planner's warm start, as the planner's own hover does. The planner
  flies again as soon as the predicted clearance is back at or above the level.
- Outcome per episode as `evaluate` reports it: success, collision or timeout (600 steps).

### Predictions

- **R1.** The `mpc` arm collides in at least 42 of the 50 courses (reference: 169 of 180 on
  `val-mpc-challenge`, 94%).
  Result: **holds** — 45 of 50.
- **R2.** The `mpc+rule` arm collides in fewer courses than the `mpc` arm, and the paired difference is
  clear: among the courses where exactly one arm collides, the `mpc` arm is the one colliding in enough of
  them for a two-sided exact sign test to give p < 0.05.
  Result: **fails**, in the opposite direction — `mpc+rule` collides in 48 of 50 against 45. No course has
  only the `mpc` arm colliding; 3 have only the `mpc+rule` arm colliding (sign test p = 0.25).
- **R3.** The rule does not remove the collisions. Expected `mpc+rule` collisions: between 15 and 35 of 50.
  Reason: at lead 3 the rule flagged 63% of the crash windows in part 2, and after each hover the planner
  flies at the obstacle again, so every new approach is another chance of an unflagged crash. Fewer than
  15 or more than 35 means this reading is wrong.
  Result: **fails** — 48 of 50, above the range. The reading is wrong: the rule removed no collision.
- **R4.** Most collisions that the rule removes become timeouts, not successes: `mpc+rule` successes exceed
  `mpc` successes by at most 5 courses, and `mpc+rule` timeouts are at least 10.
  Result: **fails** — no timeouts (0 against at least 10). Successes fell from 5 to 2, so the first clause
  holds only trivially.
- **R5.** The rule fires in at least 45 of the 50 `mpc+rule` episodes (`rule_hovers` > 0).
  Result: **holds** — 49 of 50 (264 hover steps in all; the one episode without a hover is a success).

What the probe cannot show: whether the rule helps a better model (W5), or as a clearance cost on
predicted LiDAR. Both stay with stage E.

## Part 5 — phase 05 closed-loop fixes (committed 2026-11-29, before any phase 05 flight)

Source: `docs/phases/05-closed-loop-fixes/spec.md` §4 (rev 2, approved 2026-11-29), copied verbatim below,
then two pins from `plan.md` task P. Results go on the `Result:` lines only, in phase 05 task T8.

### Predictions (verbatim from spec §4)


Parts 1–4 stay frozen. Each prediction states its fail condition. Results go on `Result:` lines only.
Significance means exact McNemar two-sided p < 0.05 on the 75 paired courses. With few discordant pairs a
null result is reported as "not shown", not as "no effect".

*Power, stated in advance.* A crashes on about 90% of challenge courses and succeeds on about 5%
(`lead-time.json` 169/180 crashes; probe 45/50). Exact McNemar needs discordant splits of at least 6–0,
8–1 or 10–2 (9–2 gives p ≈ 0.065). For success (B1) this gives roughly 70% power for a true gain of 15
points and about 20% for 7 points. For collisions (C1) the minimum detectable reduction is of the same
order, about 15 points. Wilson 95% half-width at p = 0.1, n = 75 is about ±0.07. Effects below about 10
points are expected to be "not shown".

- **S0 (stopping).** `s(c)` is non-decreasing in c, and `s(0.2) < 0.10 m`. Fails if either is false.
  Result: **holds** — `s(c)` is non-decreasing in every direction; `s(0.2)` is 0.029 m forward and 0.035 m sideways (`results.md` T0).
- **B1.** B has more successes than A, significant. Fails otherwise. Subgoals target the loiter-at-wall
  failure directly.
  Result: **holds** — B 67/75, A 12/75; 55 courses gained, 0 lost; exact McNemar p < 1e-15 (`compare.json`).
- **B2.** B has no more collisions than A. Fails if B's collisions exceed A's.
  Result: **holds** — B 8 collisions, A 62.
- **C1.** C has fewer collisions than A, significant. Fails otherwise.
  Result: **holds** — C 49 collisions, A 62; 15 courses crashed only under A, 2 only under C; p = 0.0023.
- **C2.** C has more timeouts than A, significant. Fails otherwise. This is the stall prediction.
  Result: **fails (not shown)** — C 6 timeouts, A 1; discordant 6–1, p = 0.125. The direction is as predicted; the test does not reach 0.05.
- **C3.** C does not gain successes over A. Fails if the paired 95% interval on C − A success lies entirely
  above 0 or its point estimate exceeds +0.05. Sideways motion earns no progress toward a goal behind a wall.
  Result: **fails** — C gained successes: 20/75 against 12/75, difference +0.107 (Newcombe 0.027 to 0.191, entirely above 0; point estimate above +0.05); 9 courses gained, 1 lost, p = 0.021.
- **C4.** C's rays fire (any firing ray, §3.2 step 5) on 10%–30% of logged steps, pooled. Logged
  `val-mpc-challenge` gave 17% trigger-active at the 0.05 m placeholder; this is the same statistic. Fails
  outside that band. The changed-command fraction and the per-episode median firing fraction are reported
  beside it, with no band.
  Result: **holds** — 0.232 of C's 14530 steps have a firing ray. Changed-command fraction 0.200; per-episode median firing fraction 0.221.
- **C5.** C loses at least one course that A succeeds on, and that course's per-step log shows the veto
  changing the command within 10 steps of the gate pass A made. Fails otherwise. MPC's few gate passes were
  vetoed 4–6 of 11 on logged flights.
  Result: **fails** — C lost one course that A flew (1350074), but A's log for it records no gate crossing, so `gate_vetoes[1350074]["c_applied_near"]` is empty (`steps-summary.json`).
- **D0 (threshold rule, fixed before computing).** Logged episodes end at the crash, so a window at step t
  rolls `min(10, T − t)` logged actions. Without that, no window could both have 10 future actions and be
  positive. `p_lead` at t is the max of the calibrated lead probabilities over those rollout steps, which is
  the same statistic as at flight time, truncated at the episode's end. The hidden state is warmed from the
  last goal change, as in `lead_time.py:model_scores` (lines 52–58). Windows whose rollout crosses a goal
  change are excluded. The label matches the alarm's reach: with a lead-5 head (label at s means a crash in
  s…s+4), rollout step k ≤ 10 reaches up to k + 4 steps ahead. The label is therefore "crash within t…t+14".
  The plan pins that index against `lead_labels` before the threshold is computed. Choose
  `lead_risk_threshold` so that the fraction of windows with `p_lead ≥ τ` equals the fraction with a positive
  label (base-rate matching; this is *not* `quantile_threshold`, which matches member firing fractions).
  Refused if fewer than 50 positive windows.
  Result: **not computed** — T6a–T6c were not run; arm D was not flown (dropped 2026-11-29 by the user's decision after A, B and C were seen; `results.md` T8).
- **D1.** D's changed-command fraction is at most 0.5× C's. Fails otherwise.
  Result: **not tested** — arm D was not flown (dropped 2026-11-29 by the user's decision after A, B and C were seen; `results.md` T8).
- **D2.** D is not significantly worse on collisions than C (D-vs-C McNemar) and not significantly worse than
  A (D-vs-A McNemar). Fails if either test shows D with significantly more collisions.
  Result: **not tested** — arm D was not flown (dropped 2026-11-29 by the user's decision after A, B and C were seen; `results.md` T8).
- **D3.** D's planner p95 latency, measured by the task 6(c) protocol, is ≤ 100 ms. Fails otherwise. One
  member was 18–21 ms in phase 04 smoke 6; that was measured on `mixed+mpc`, not lead5.
  Result: **not tested** — the lead path was not built; arm D was not flown (dropped 2026-11-29 by the user's decision after A, B and C were seen; `results.md` T8).


### Pins (plan task P)

1. **D0 label** = `dreamnav.data.lead_labels(collisions, 14)`. `lead_labels(c, k)` marks steps T−k+1 … T true for
   every crash at T (`data.py`), so the label at t means "a crash in t … t+13". Rollout step j of window t
   consumes action t+j, and its lead-5 target covers crashes in t+j … t+j+4. The max over j ≤ 9 therefore
   reaches t … t+13, which is 14 steps. Spec §4's "t … t+14" is one step too far; this pin replaces it.
2. **D0 rule (as T6c implements it).**
   - Window t rolls n = min(10, T − t) logged actions, from the hidden state warmed from the last goal change.
   - Windows with `goal_changed[t:t+n-1].any()` are excluded.
   - Episodes whose collision flags are not only at the last step are skipped and counted.
   - The alarm is the max over the n steps of `sigmoid(lead_a · logit + lead_b)`.
   - τ is the k-th largest alarm, where k is the number of positive windows. Refused if k < 50.
   - Data: `data/val-mpc-sparse data/val-mpc-challenge`. val-mpc-sparse has 0 crash episodes in 109, so every
     positive window comes from val-mpc-challenge (169 crash episodes of 180).
3. **Applied, not shadow.**
   - D1's "changed-command fraction" and C5's "veto changing the command" count only steps where the veto
     was applied and the final action differs from the raw one by more than 1e-6. These are the `applied`
     and `changed_applied` columns of the per-step log.
   - Shadow firings, logged in A, B and on D's ungated steps, never count toward D1 or C5.
   - C4's firing fraction counts any firing ray, applied or shadow, in arm C. Every C step is applied.

### Added 2026-11-29 at the user's instruction, before any arm flew (spec §8, A1 and A2)

- **Report-only, no pass condition.** For each crash in A and in C: the peak step-average speed over the
  last five steps before impact, and whether it exceeds 1.116 m/s (the stopping table's top measured speed).
  The two arms' shares of overspeed crashes are reported side by side.
- The veto's stopping table now continues its last segment's slope above 1.116 m/s instead of staying flat
  (A1). Predictions C1–C5 are unchanged.

## Part 6 — PPO on the challenge courses (committed 2026-11-29, before PPO was trained or flown there)

At the user's instruction, after arms A, B and C were seen and scored. Exploratory: it is not in the phase
05 spec, which listed PPO on challenge courses as team work. Parts 1–5 stay frozen.

### Set-up (fixed here)

- Training: `dreamnav train-ppo --scenario challenge --transitions 400000 --envs 4 --seed 0 --output
  runs/ppo-challenge`. The code is unchanged: the same PPO, network and hyperparameters as `runs/ppo`
  (the sparse-course PPO), random train-split layouts. 400,000 transitions matches the 400,242 training
  transitions of the world model that arms A–C fly. One seed, one run, no tuning; a rerun for any reason
  other than a crash of the command is recorded as such.
- Flight: the same 75 validation courses as A–C (ids 1350000–1350074), `--controllers ppo --seed 0`, to
  `runs/phase05/PPO`. The existing sparse-trained `runs/ppo/ppo.zip` flies the same courses to
  `runs/phase05/PPO-sparse` as a reference with no prediction attached.
- Analysis: `scripts/nav_compare.py` on A, B, C and PPO; significance as in part 5 (exact McNemar,
  two-sided, p < 0.05; a null result is "not shown").
- PPO reads only the observation, like A and C. B stays the privileged arm.

### Predictions

- **Q1.** PPO has fewer successes than B, significant. Fails otherwise.
  Result: **holds** — PPO 0/75, B 67/75; 67 courses only B completed, 0 only PPO; exact McNemar p < 1e-15 (`compare-ppo.json`).
- **Q2.** PPO's success count is not significantly different from A's. Fails if PPO-vs-A success is
  significant in either direction. Reason: 400,000 steps of an MLP policy on 32 rays is unlikely to learn
  to route around walls, which is where A fails too.
  Result: **fails** — PPO is worse than A: 0/75 against 12/75, discordant 12–0, p = 0.00049 (Newcombe −0.259 to −0.078).
- **Q3.** PPO completes at most 15 of 75 courses. Fails above 15.
  Result: **holds** — 0 of 75.

## Part 7 — PPO on the challenge courses at a longer budget, three seeds (committed 2026-11-29, before any of these runs was trained or flown)

At the user's instruction, after part 6 was scored. Part 6 was one seed at 400,000 transitions with the
training reward still rising, which leaves open that PPO was only undertrained. Parts 1–6 stay frozen; the
part 6 run and its 0/75 stay as reported.

### Set-up (fixed here)

- Training: `dreamnav train-ppo --scenario challenge --transitions 2000000 --envs 4 --seed S --output
  runs/ppo-challenge-2m/seedS` for S = 0, 1, 2. Code and hyperparameters unchanged from part 6. 2,000,000
  is five times the part 6 budget and five times the world model's training transitions; it was chosen
  before any run and is not extended after seeing results. One run per seed, no tuning; a rerun for any
  reason other than a crash of the command is recorded as such.
- Flight: each seed's final policy on the same 75 validation courses (ids 1350000–1350074),
  `--controllers ppo --seed 0`, to `runs/phase05/PPO-2m-sS`. No checkpoint selection: only the policy at
  the end of training is flown.
- Analysis: `scripts/nav_compare.py` per seed against A and B (exact McNemar, two-sided, p < 0.05; a null
  result is "not shown"). Reported per seed and as the range over seeds, never pooled as 225 courses.
  Whatever the outcome, it is reported as "PPO at this budget".
- Learning curves: the training log's mean episode reward against transitions, one line per seed, one
  figure. This is figure 5 of the project.

### Predictions

- **R1.** No seed completes more than 12 of 75 courses (A's count). Fails if any seed does.
  Result: **holds** — seeds 0, 1 and 2 each completed 0 of 75 (`compare-ppo-2m.json`).
- **R2.** No seed is significantly better than A on success. Fails if any seed's PPO-vs-A success test is
  significant with PPO ahead.
  Result: **holds** — every seed is significantly worse than A: 0/75 against 12/75, discordant 12–0, p = 0.00049.
- **R3.** Every seed has significantly fewer successes than B.
  Result: **holds** — every seed 0/75 against B's 67/75, p < 1e-15.
- **R4.** At least one seed completes at least 1 course (the longer budget is not another 0 across the
  board). Fails if all three seeds complete 0.
  Result: **fails** — all three seeds completed 0 courses. Five times the budget did not produce a single success.

## Part 8 — final confirmation on the reserved test courses (committed 2026-11-30, before any test course was flown)

At the user's instruction (2026-11-29). The phase 05 spec forbade test-split flights; this is a separate,
final step after phase 05 closed, recorded in its own note (`docs/final-confirmation.md`). Parts 1–7 stay
frozen. The 100 test courses (challenge, ids 2450000–2450099) have never been flown and are flown once.

### Set-up (fixed here)

- Arms, all on the same 100 courses, one flight each, `--scenario challenge --split test --layout-offset
  450000 --episodes 100 --seed 0`:
  A `mpc`, B `mpc+subgoal`, C `mpc+veto` with the same checkpoint (`world-v2-matrix/mixed+mpc-lead5/seed0/
  world-cal.pt`), stop table and flags as the validation flights; and the three part 7 PPO policies
  (`runs/ppo-challenge-2m/seed0|1|2/ppo.zip`, 2,002,944 transitions each). Output `runs/final-confirmation/`.
- No code or parameter change between the validation flights and this run: the code tree is the one that
  passed the phase 05 gates (no commit since then touches `dreamnav/` or `scripts/`), and the flight script
  refuses to run on a dirty tree.
- One pass. An arm is reflown only if its command crashes before writing results, and that is recorded.
  No arm is added, dropped or tuned after any test result is seen.
- Analysis: `scripts/nav_compare.py` on the six runs; Wilson 95% intervals; exact two-sided McNemar,
  p < 0.05; a null result is "not shown", not a reversal.
- "Inside the validation interval" means the test success rate lies within the arm's Wilson 95% interval
  from its 75 validation courses. In counts out of 100:

| arm | validation | Wilson 95% | test successes that count as inside |
|---|---|---|---|
| A `mpc` | 12/75 | 0.094–0.259 | 10 to 25 |
| B `mpc+subgoal` | 67/75 | 0.803–0.945 | 81 to 94 |
| C `mpc+veto` | 20/75 | 0.180–0.376 | 18 to 37 |
| PPO seed 0 | 0/75 | 0.000–0.049 | 0 to 4 |
| PPO seed 1 | 0/75 | 0.000–0.049 | 0 to 4 |
| PPO seed 2 | 0/75 | 0.000–0.049 | 0 to 4 |

  This check does not allow for the test sample's own noise, so an arm can fall just outside by chance;
  a miss is reported with both intervals.

### Predictions

- **T1.** A's test success count is 10 to 25.
  Result: **fails, by one course** — A 9/100, one below the 10 to 25 range. Test Wilson interval 0.048–0.162 overlaps the validation interval 0.094–0.259.
- **T2.** B's test success count is 81 to 94.
  Result: **holds** — B 84/100.
- **T3.** C's test success count is 18 to 37.
  Result: **holds** — C 23/100.
- **T4.** Each PPO seed's test success count is 0 to 4. Fails if any seed is outside.
  Result: **holds** — seeds 0, 1 and 2 each 0/100.
- **T5.** B has more successes than A, significant.
  Result: **holds** — B 84, A 9; 76 courses only B completed, 1 only A; exact McNemar p < 1e-15 (`runs/final-confirmation/compare.json`).
- **T6.** A has more successes than each PPO seed, significant for all three. Fails if any seed's test is
  not significant or has PPO ahead.
  Result: **holds** — A 9, each PPO seed 0; discordant 9–0, p = 0.0039 for all three seeds.

C against A is reported without a prediction.

## Part 9 — three exploratory checks (committed 2026-11-30, before any of these flights)

At the user's instruction (2026-11-30), after phase 05 and the final confirmation closed. Parts 1–8 stay
frozen. These are flights only: no code or parameter change, no training. The results are **exploratory**.
They do not change any phase 05 conclusion or the final confirmation. The test courses (2450000–2450099)
are spent and are not flown.

### Set-up (fixed here)

All flights use `--split val --layout-offset 350000 --episodes 75 --seed 0`, so ids 1350000–1350074, one
pass each, output under `runs/exploratory/`. A flight is repeated only if its command crashes before
writing results, and that is recorded. "Final checkpoint" is `runs/world-v2-matrix/mixed+mpc-lead5/seed0/
world-cal.pt` with `--stop-table runs/phase05/stopping-table.json --step-log`, as in the phase 05 flights.
"Old model" is `runs/world-matrix/mixed/seed0/world.pt` (the phase 04 baseline: no planner-flown data, no
lead head, not calibrated, risk threshold 0.85), flown as `--controllers mpc --world` with no other flag.
Analysis: `scripts/nav_compare.py`, Wilson 95% intervals, exact two-sided McNemar, p < 0.05. A null result
is "not shown", not a reversal.

1. **Sparse check** (`--scenario sparse`). An id names a different course in each scenario, and ids
   1350000–1350074 have never been flown or logged in the sparse scenario, so these are fresh courses.
   Four flights on the same 75 courses: `sparse-A` (`mpc`), `sparse-B` (`mpc+subgoal`), `sparse-C`
   (`mpc+veto`) with the final checkpoint, and `sparse-old` (old model, `mpc`). Question: do the phase 05
   changes hurt on easy courses, in particular does the veto stall into timeouts? Reference: the old model
   completed 760 of 761 planner-flown sparse episodes in phase 04.
2. **Old model on arm A's courses** (`--scenario challenge`). One flight, `old-challenge`, paired against
   `runs/phase05/A` (12/75). Question: does the retrained model fly better than the old one? The two models
   differ in training data, the lead head, calibration and the risk threshold (0.232 against 0.85) at once,
   so a difference could not be credited to the new data alone.
3. **Longer planning horizon** (`--scenario challenge`). Arm A's exact command with `--horizon 20`
   (`h20`) and `--horizon 30` (`h30`) instead of the default 10, each paired against `runs/phase05/A`.
   Candidates, elites and iterations are unchanged (128, 16, 4). The model was trained with 5-step
   rollouts on 32-step sequences, so both horizons ask for longer predictions than it was trained to make.

Limits, stated before flying: the 75 challenge courses have already been flown by every phase 05 arm and
were used to judge them, so checks 2 and 3 are not on fresh courses. Nothing is tuned here, and nothing
is added, dropped or changed after a result is seen. With 75 courses, only large differences can be
detected. The simulator does not run in real time, so a planner that takes longer than the 100 ms control
period still flies the same simulated course; a deadline miss therefore does not distort the simulated
result, but it means the result would not carry over to a real 10 Hz loop. At horizon 10 the mean planning
time was 18 ms and no step missed the deadline.

### Predictions

- **X1.** `sparse-A` completes at least 70 of 75.
  Result: **holds** — `sparse-A` 75/75, no collision, no timeout.
- **X2.** `sparse-B` completes at least 70 of 75, and B against A is not significant.
  Result: **not applicable** — the `sparse-B` command crashed at the first course, before writing any result: sparse courses carry no route (`env.paths` is `None`), so `mpc+subgoal` cannot fly them without a code change. The only sensible change makes the subgoal equal to the plain waypoint when a course has no route, and then B flies exactly as A does (75/75). Such a flight would test the new fallback code and nothing about the method, so the code was left unchanged and B was not flown (decided 2026-11-30 after review).
- **X3.** `sparse-C` completes at least 66 of 75, has at most 6 timeouts, and is not significantly below A.
  Fails if any of the three does not hold. Expected: sparse courses rarely trigger the veto, so it costs
  little there.
  Result: **holds** — `sparse-C` 75/75, no timeout; the veto acted on 13 steps in the whole run.
- **X4.** `sparse-old` completes at least 70 of 75, and A against the old model is not significant.
  Result: **holds** — `sparse-old` 75/75; A and the old model agree on every course.
- **X5.** `old-challenge` completes 2 to 14 of 75, and A against the old model is not significant.
  Expected: a null. The old model completed 5 of 50 on the probe courses and 4–6% of the planner-flown
  challenge episodes; A completed 12 of 75. Fails if the count is outside 2 to 14 or the test is
  significant in either direction.
  Result: **fails** — the count is inside the range (3/75) but the test is significant: A 12, old model 3; 9 courses only A completed, 0 only the old model; exact McNemar p = 0.0039. The predicted null was wrong: the retrained model does fly these courses better.
- **X6.** `h20` against A is not significant for success. Expected: no gain.
  Result: **holds** — `h20` 9/75 against A 12/75; 6 courses only A, 3 only `h20`; p = 0.51.
- **X7.** `h30` against A is not significant for success. Expected: no gain, possibly fewer successes,
  because the same 128 candidates must cover an action sequence three times as long and the model's
  predictions are least reliable far ahead.
  Result: **fails** — `h30` 5/75 against A 12/75; 7 courses only A, 0 only `h30`; p = 0.016. The direction is the expected one (fewer successes), but the prediction said the difference would not be significant.
- **X8.** Planning time grows roughly in proportion to the horizon: mean 27 to 50 ms at horizon 20 and
  40 to 75 ms at horizon 30. At horizon 20 no course has a 95th-percentile planning time above 100 ms. At
  horizon 30 the mean `deadline_miss_fraction` over courses is at most 0.01. If a horizon's mean
  `deadline_miss_fraction` is above 0.01, its result is reported as not achievable at 10 Hz on this
  machine, whatever its success count.
  Result: **holds** — mean planning time 36.5 ms at horizon 20 and 53.6 ms at horizon 30; highest per-course 95th percentile 62.9 ms and 62.0 ms; no step missed the 100 ms deadline at either horizon.

`sparse-B` against `sparse-C`, collisions and timeouts for every pair, and the two horizons against each
other are reported without a prediction.

## Part 10 — two more exploratory checks (committed 2026-11-30, before any of these flights)

At the user's instruction (2026-11-30), after the part 9 results were seen. Parts 1–9 stay frozen. Flights
only: no code or parameter change, no training. The results are **exploratory**. Same rules as part 9:
`--scenario challenge --split val --layout-offset 350000 --episodes 75 --seed 0` (ids 1350000–1350074), one
pass each, output under `runs/exploratory/`, a flight repeated only if its command crashes before writing
results; `scripts/nav_compare.py`, Wilson 95% intervals, exact two-sided McNemar, p < 0.05; a null result
is "not shown". These 75 courses have been flown by every earlier arm, so nothing here is on fresh courses.

### Set-up (fixed here)

1. **Arm B with the old model.** `B-old`: `--controllers mpc+subgoal --world runs/world-matrix/mixed/seed0/
   world.pt`, no other flag (as `old-challenge` in part 9), paired against `runs/phase05/B` (67/75).
   Question: once the planner has a route, does the retrained model still matter? As in part 9, the two
   models differ in data, lead head, calibration and risk threshold at once.
2. **Longer horizon with more candidates.** Arm A's exact command (final checkpoint) with
   `--horizon 20 --candidates 256` (`h20-c256`) and `--horizon 30 --candidates 384` (`h30-c384`): the
   candidate count is scaled in proportion to the horizon. Elites (16) and iterations (4) are **not**
   scaled, so a smaller share of the candidates is kept at each iteration; this is a second difference
   from part 9 and is not separated here. Each is paired against A (`runs/phase05/A`, 12/75) and against
   the part 9 flight at the same horizon (`h20` 9/75, `h30` 5/75). Question: was the part 9 drop caused
   by a thinner search? If success recovers with more candidates, the thinner search was at least part
   of the cause. If it does not, compounding model error is the more likely cause, though too few
   candidates even after scaling cannot be excluded.

Planning time is expected to grow with both horizon and candidate count, and `h30-c384` is expected to
exceed the 100 ms control period. As stated in part 9, this does not distort the simulated flight, but
such a setting would not run at 10 Hz on this machine.

### Predictions

- **Y1.** `B-old` completes at least 45 of 75. Expected: the route does most of the work, whichever model
  is used.
  Result: **holds** — `B-old` 49/75 (Wilson 0.541–0.751), against 3/75 for the old model without a route.
- **Y2.** `B-old` completes fewer courses than B (at most 66). Expected: the old model predicts collisions
  worse, so it still hits more obstacles along the route. Significance is reported, not predicted.
  Result: **holds** — `B-old` 49, B 67; 21 courses only B completed, 3 only `B-old`; exact McNemar p = 0.00028, so the difference is significant.
- **Y3.** `h20-c256` against `h20` is not significant for success, and `h20-c256` against A is not
  significant. Expected: more candidates do not recover anything.
  Result: **holds** — `h20-c256` 12/75 against `h20` 9/75 (4 courses only `h20`, 7 only `h20-c256`, p = 0.55) and against A 12/75 (7 and 7, p = 1).
- **Y4.** `h30-c384` against `h30` is not significant for success, and `h30-c384` completes at most 11 of
  75 (stays below A's 12). Expected: the drop at horizon 30 is mainly model error, not a thin search.
  Result: **holds** — `h30-c384` 7/75 against `h30` 5/75 (1 and 3, p = 0.63); 7 is below A's 12 (5 courses only A, 0 only `h30-c384`, p = 0.0625, not significant; collisions 68 against 62, p = 0.031).
- **Y5.** Mean planning time is 45 to 90 ms for `h20-c256` and 100 to 200 ms for `h30-c384`. The mean
  `deadline_miss_fraction` of `h30-c384` is above 0.01, so its result is reported as not achievable at
  10 Hz on this machine, whatever its success count; the same label applies to `h20-c256` if its mean is
  above 0.01.
  Result: **holds** — mean planning time 56.4 ms for `h20-c256` (no deadline miss) and 118.0 ms for `h30-c384`, where every step missed the 100 ms deadline (mean `deadline_miss_fraction` 1.0). `h30-c384` is not achievable at 10 Hz on this machine.

Collisions and timeouts for every pair, `B-old` against A and against `old-challenge`, and the two scaled
flights against each other are reported without a prediction.

## Part 11 — which part of the retraining helps arm B (committed 2026-11-30, before the calibration fit and before any of these flights)

At the user's instruction (2026-11-30), after the part 10 results were seen. Parts 1–10 stay frozen. No
code change and no model training; one Platt calibration fit of the old model is new. The results are
**exploratory**. Same rules as parts 9 and 10: `--scenario challenge --split val --layout-offset 350000
--episodes 75 --seed 0` (ids 1350000–1350074), one pass each, output under `runs/exploratory/`, a flight
repeated only if its command crashes before writing results; `scripts/nav_compare.py`, Wilson 95%
intervals, exact two-sided McNemar, p < 0.05; a null result is "not shown". These 75 courses have now
carried many comparisons, so a chance finding is more likely than in a single planned test.

Question: part 10 found that with route subgoals the old model completes 49/75 and the final model 67/75.
The two differ in several ways at once. Which of them carries the gap?

### Code reading done before this part (no flight)

Calibration changes what the planner does, so it cannot be set aside. The risk threshold itself is
equivalent: the calibrated threshold is the old 0.85 passed through the calibration curve
(`calibrate.log`: `uncalibrated_threshold` 0.85 gives 0.232 for the final model), and it is only compared
with the chosen plan's first-step risk (`dreamnav/planner.py:150`). But the calibrated probability also
enters every candidate's score, as the collision penalty and as the survival factor
(`dreamnav/planner.py:66`, `:79`, `:85`). A calibration that lowers the probabilities therefore makes the
planner weigh collisions less against progress.

### Set-up (fixed here)

All flights are arm B: `--controllers mpc+subgoal --world CKPT --stop-table runs/phase05/stopping-table.json
--step-log`, the phase 05 B command with only the checkpoint changed. They form a ladder, seed 0 at each
step:

| name | checkpoint | training data | recipe | lead head | calibrated |
|---|---|---|---|---|---|
| `B-old` (part 10, 49/75) | `world-matrix/mixed/seed0/world.pt` | mixed, 200,162 transitions | phase 04 baseline | no | no |
| `B-old-cal` | the same model, calibrated here | same | same | no | yes |
| `B-400k` | `world-v2-matrix/mixed-400k/seed0/world-cal.pt` | mixed, 400,264 transitions, no planner-flown data | stage W (early stopping) | no | yes |
| `B-mpc` | `world-v2-matrix/mixed+mpc/seed0/world-cal.pt` | mixed plus planner-flown, 400,242 transitions | stage W | no | yes |
| B (phase 05, 67/75) | `world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt` | same as `B-mpc` | stage W | yes (5 steps) | yes |

- The old model is calibrated with the same command and the same four validation sets as every stage W
  checkpoint: `dreamnav calibrate --world runs/world-matrix/mixed/seed0/world.pt --data data/val-sparse-v2
  data/val-challenge-v2 data/val-mpc-sparse data/val-mpc-challenge --output runs/exploratory/old-cal/
  world-cal.pt`. These sets do not contain the flight courses. The original checkpoint is not modified.
- Steps of the ladder: `B-old` to `B-old-cal` is calibration alone. `B-old-cal` to `B-400k` is more data
  of the same kind together with the stage W recipe (not separated). `B-400k` to `B-mpc` is a training
  set that includes planner-flown data, at nearly the same size. `B-mpc` to B is the lead head.
- Limits: one training seed per step, so a difference between two steps can be seed noise as much as the
  named change. `B-old` flew without `--stop-table --step-log`; in arm B these only log, they do not act
  (`dreamnav/evaluate.py:157` applies the veto only for `mpc+veto` and `mpc+lead-veto`).

### Predictions

- **Z1.** `B-old-cal` against `B-old` is not significant for success, and `B-old-cal` completes 40 to 58.
  Expected: calibration alone moves little. The direction is not predicted.
  Result: **holds** — `B-old-cal` 48/75 against `B-old` 49/75; 8 courses only `B-old`, 7 only `B-old-cal`; p = 1.
- **Z2.** `B-400k` completes 45 to 66 (not above B's 67) and is not significantly different from `B-old`.
  Expected: more data of the same kind helps a little at most.
  Result: **holds** — `B-400k` 56/75; against `B-old` 6 courses only `B-old`, 13 only `B-400k`; p = 0.17, not significant.
- **Z3.** `B-mpc` completes more courses than `B-400k`. Expected: the planner-flown data is the main part
  of the gain. Significance is reported, not predicted.
  Result: **holds** — `B-mpc` 71/75 against `B-400k` 56/75; 17 courses only `B-mpc`, 2 only `B-400k`; exact McNemar p = 0.00073, so the difference is significant.
- **Z4.** `B-mpc` against B is not significant for success, and `B-mpc` completes at least 58. Expected:
  the lead head adds little to plain flying, since arm B does not use it to act.
  Result: **holds** — `B-mpc` 71/75 against B 67/75; 7 courses only `B-mpc`, 3 only B; p = 0.34. The model without the lead head completed four more courses, not significant.

Collisions and timeouts for every pair, and every other pair on the ladder, are reported without a
prediction.

## Part 12 — the planner-flown data step across training seeds (committed 2026-11-30, before any of these flights)

At the user's instruction (2026-11-30), after the part 11 results were seen. Parts 1–11 stay frozen. No
code change, no model training and no calibration fit: the four checkpoints below were trained and
calibrated in stage W and have not been flown. The results are **exploratory**. Same rules as parts 9 to
11: `--scenario challenge --split val --layout-offset 350000 --episodes 75 --seed 0` (ids
1350000–1350074), one pass each, output under `runs/exploratory/`, a flight repeated only if its command
crashes before writing results; `scripts/nav_compare.py`, Wilson 95% intervals, exact two-sided McNemar,
p < 0.05; a null result is "not shown". These 75 courses have now carried many comparisons, so a chance
finding is more likely than in a single planned test.

Question: part 11 found one significant step on the ladder, `B-400k` 56/75 to `B-mpc` 71/75
(p = 0.00073), and named its limit: each side is a single trained model (seed 0). Does the step hold for
the other two training seeds?

### Set-up (fixed here)

All flights are arm B, the part 11 command with only the checkpoint changed: `--controllers mpc+subgoal
--world CKPT --stop-table runs/phase05/stopping-table.json --step-log`.

| name | checkpoint | training data |
|---|---|---|
| `B-400k-s1` | `world-v2-matrix/mixed-400k/seed1/world-cal.pt` | mixed, no planner-flown data |
| `B-400k-s2` | `world-v2-matrix/mixed-400k/seed2/world-cal.pt` | same |
| `B-mpc-s1` | `world-v2-matrix/mixed+mpc/seed1/world-cal.pt` | mixed plus planner-flown |
| `B-mpc-s2` | `world-v2-matrix/mixed+mpc/seed2/world-cal.pt` | same |

- Seed 0 of each is the part 11 flight (`B-400k` 56/75, `B-mpc` 71/75); it is not flown again.
- The training seed changes the model's initial weights and batch order, not the training set. The flight
  seed stays 0, so every flight meets the same 75 courses and the same planner sampling seed.
- Seed 1 of one model and seed 1 of the other share only the seed number. The same-seed pairs (s1 with
  s1, s2 with s2) are the pairs named in the predictions; the two cross pairs are reported as well.
- Three seeds per side are too few for a test across seeds. The across-seed reading is descriptive:
  the three counts on each side, and whether the two sets of counts overlap.

### Predictions

- **S1.** `B-mpc-s1` completes more courses than `B-400k-s1`, and `B-mpc-s2` more than `B-400k-s2`.
  Expected: the step is a property of the training data, not of seed 0. Significance of each pair is
  reported, not predicted.
  Result: **holds** — `B-mpc-s1` 57/75 against `B-400k-s1` 53/75 (10 courses only `B-400k-s1`, 14 only `B-mpc-s1`; p = 0.54); `B-mpc-s2` 64/75 against `B-400k-s2` 57/75 (7 only `B-400k-s2`, 14 only `B-mpc-s2`; p = 0.19). The direction holds for both seeds; neither pair is significant.
- **S2.** Each of `B-mpc-s1` and `B-mpc-s2` completes at least 62; each of `B-400k-s1` and `B-400k-s2`
  completes 45 to 66.
  Result: **fails** — `B-mpc-s1` completes 57, below 62. `B-mpc-s2` 64, `B-400k-s1` 53 and `B-400k-s2` 57 are inside their ranges.
- **S3.** Over all three training seeds, the lowest `mixed+mpc` count is above the highest `mixed-400k`
  count (the two sets of counts do not overlap). Held with less confidence than S1.
  Result: **fails** — `mixed+mpc` counts are 71, 57, 64 and `mixed-400k` counts are 56, 53, 57: the lowest `mixed+mpc` count equals the highest `mixed-400k` count, so the two sets touch.

If S1 fails for either seed, the part 11 reading "planner-flown data is the step that matters" is
weakened to "shown for one training seed, not reproduced", and the results say so. Collisions and
timeouts for every pair are reported without a prediction.

## Part 13 — arm B with the other training seeds of the final model (committed 2026-11-30, before any of these flights)

At the user's instruction (2026-11-30), after the part 12 results were seen. Parts 1–12 stay frozen. No
code change, no model training and no calibration fit: the two checkpoints below were trained and
calibrated in stage W and have not been flown. The results are **exploratory**. Same rules as parts 9 to
12: `--scenario challenge --split val --layout-offset 350000 --episodes 75 --seed 0` (ids
1350000–1350074), one pass each, output under `runs/exploratory/`, a flight repeated only if its command
crashes before writing results; `scripts/nav_compare.py`, Wilson 95% intervals, exact two-sided McNemar,
p < 0.05; a null result is "not shown". These 75 courses have now carried many comparisons, so a chance
finding is more likely than in a single planned test.

Question: part 12 found that `mixed+mpc` completes 71, 57 and 64 courses under arm B at training seeds
0, 1 and 2. The phase 05 model is `mixed+mpc-lead5` seed 0 (arm B 67/75). Does the arm B result depend
on that seed in the same way?

### Set-up (fixed here)

Both flights are the phase 05 arm B command with only the checkpoint changed: `--controllers mpc+subgoal
--world CKPT --stop-table runs/phase05/stopping-table.json --step-log`.

| name | checkpoint |
|---|---|
| `B-lead5-s1` | `world-v2-matrix/mixed+mpc-lead5/seed1/world-cal.pt` |
| `B-lead5-s2` | `world-v2-matrix/mixed+mpc-lead5/seed2/world-cal.pt` |

- Seed 0 is the phase 05 flight `runs/phase05/B` (67/75); it is not flown again. Arm A is
  `runs/phase05/A` (12/75, the seed 0 model without route subgoals); it is not flown again either.
- The stopping table was built for the seed 0 model. In arm B it only logs and does not act
  (`dreamnav/evaluate.py:157`), so it is kept unchanged.
- The flight seed stays 0: the same 75 courses and the same planner sampling seed.
- Three seeds are too few for a test across seeds; the across-seed reading is descriptive.

### Predictions

- **T1.** Each of `B-lead5-s1` and `B-lead5-s2` completes significantly more courses than arm A (12/75).
  Expected: the headline "route subgoals let the planner complete most challenge courses" does not
  depend on the training seed.
  Result: **holds** — `B-lead5-s1` 69/75 and `B-lead5-s2` 69/75 against arm A 12/75; for each, 1 course only A and 58 only the arm B flight; exact McNemar p = 2.1e-16.
- **T2.** Each of `B-lead5-s1` and `B-lead5-s2` completes 52 to 70.
  Expected: about the spread seen for `mixed+mpc` in part 12.
  Result: **holds** — both complete 69, inside 52 to 70.
- **T3.** Neither flight differs significantly from the `mixed+mpc` flight of the same training seed
  (`B-mpc-s1` 57/75, `B-mpc-s2` 64/75). Expected: as in part 11, the lead head does not change plain
  flying. Held with less confidence than T1.
  Result: **fails** — `B-lead5-s1` 69/75 against `B-mpc-s1` 57/75: 14 courses only `B-lead5-s1`, 2 only `B-mpc-s1`; p = 0.0042, significant. `B-lead5-s2` 69/75 against `B-mpc-s2` 64/75: 8 against 3; p = 0.23, not significant.

Collisions and timeouts, and the pairs among the three `mixed+mpc-lead5` seeds, are reported without a
prediction.

## Part 14 — three last exploratory checks (committed 2026-11-30, before any of these flights)

At the user's instruction (2026-11-30), after the part 13 results were seen. Parts 1–13 stay frozen. No
code change, no model training and no calibration fit: every checkpoint below was trained and calibrated
in stage W. The results are **exploratory**. Same rules as parts 9 to 13: `--scenario challenge --split
val --layout-offset 350000 --episodes 75 --seed 0` (ids 1350000–1350074), one pass each, output under
`runs/exploratory/`, a flight repeated only if its command crashes before writing results;
`scripts/nav_compare.py`, Wilson 95% intervals, exact two-sided McNemar, p < 0.05; a null result is "not
shown". These 75 courses have now carried many comparisons, so a chance finding is more likely than in a
single planned test.

### Check 9 — arms A and C with the other training seeds of the final model

Question: the veto result on validation (C 20/75 against A 12/75; 9 courses gained, 1 lost; p = 0.021)
rests on seed 0 of `mixed+mpc-lead5`. Part 12 showed seed spreads of up to 14 courses. Does the veto gain
hold at seeds 1 and 2?

| name | controller | checkpoint |
|---|---|---|
| `A-lead5-s1`, `A-lead5-s2` | `mpc` | `world-v2-matrix/mixed+mpc-lead5/seedN/world-cal.pt` |
| `C-lead5-s1`, `C-lead5-s2` | `mpc+veto` | the same |

- Commands are the phase 05 A and C commands with only the checkpoint changed; all four carry
  `--stop-table runs/phase05/stopping-table.json --step-log`. Seed 0 is `runs/phase05/A` and
  `runs/phase05/C`; neither is flown again.
- The stopping table is reused unchanged. It holds measured stopping distances by speed and direction,
  and the veto reads only the range observation and that table (`dreamnav/evaluate.py:154`,
  `dreamnav/veto.py`), so it does not depend on the world model.

Predictions:

- **U1.** Each of `A-lead5-s1` and `A-lead5-s2` completes 5 to 22.
  Expected: without a route the planner fails on most courses at any seed.
  Result: **holds** — `A-lead5-s1` 8/75, `A-lead5-s2` 5/75.
- **U2.** At each of seeds 1 and 2, arm C completes more courses than arm A of the same seed.
  Significance of each pair is reported, not predicted.
  Result: **holds** — seed 1: C 20/75 against A 8/75 (2 courses only A, 14 only C; p = 0.0042). Seed 2: C 20/75 against A 5/75 (0 only A, 15 only C; p = 0.000061). Both pairs are significant.
- **U3.** At each of seeds 1 and 2, the veto loses at most 3 courses that arm A completed.
  Result: **holds** — the veto loses 2 courses at seed 1 and none at seed 2.

If U2 fails at either seed, the results say that the veto gain is shown for one training seed and not
reproduced.

### Check 10 — the lead head without planner-flown data

Question: parts 12 and 13 give three cells of a two-by-two design under arm B, three training seeds each:
`mixed-400k` 56, 53, 57; `mixed+mpc` 71, 57, 64; `mixed+mpc-lead5` 67, 69, 69. The missing cell is the
lead head without planner-flown data.

| name | checkpoint |
|---|---|
| `B-400k-lead5-s0`, `-s1`, `-s2` | `world-v2-matrix/mixed-400k-lead5/seedN/world-cal.pt` |

All three are the arm B command of part 11 with only the checkpoint changed.

Predictions:

- **V1.** Each of the three flights completes 45 to 66.
  Expected: the lead head does not replace planner-flown data.
  Result: **fails** — the three flights complete 69, 65 and 69; two are above 66.
- **V2.** The mean of the three is within 5 courses of the `mixed-400k` mean (55.3), that is 50.3 to 60.3.
  Held with less confidence than V1.
  Result: **fails** — the mean is 67.7, far above 50.3 to 60.3. Against `mixed-400k` of the same seed: 3 courses only `mixed-400k` and 16 only the lead-head model (p = 0.0044), 6 and 18 (p = 0.023), 4 and 16 (p = 0.012); all three significant.

The four cell means and the same-seed pairs against `mixed-400k` and against `mixed+mpc-lead5` are
reported. Three seeds per cell are too few for a test of the interaction; the reading is descriptive.

### Check 11 — planner fallbacks (no flight, no prediction)

The arm B flights of parts 11 to 13 fall into two groups by total planner fallbacks over the 75 courses:
about 490 to 500 (`B-400k` 495, `B-400k-s1` 488, `B-mpc-s1` 498) or 19 to 63 (the other six). The
existing step logs and episode files are read to find what triggers a fallback, where the fallbacks sit
(which courses, which steps) and whether they go with failure. This is description of flights already
seen; it is reported as such and carries no prediction.

## Part 15 — transformer world model (committed 2026-11-30, before any training or flight)

Three models with three training seeds (0, 1, 2) each: `gru`, the existing
`runs/world-v2-matrix/mixed+mpc-lead5/seed{0,1,2}/world-cal.pt` (not retrained); `tf-small`
(`d_model` 64, 2 layers, 4 heads, feed-forward 128, context 32) and `tf-large` (`d_model` 128,
3 layers, 4 heads, feed-forward 256, context 32), both trained once per seed with the GRU's data and
recipe and no tuning. Every flight is on the new, never-used challenge validation span
1360000–1360074 (75 courses), arm A `mpc` and arm B `mpc+subgoal`, one flight per model, seed and arm.
The flight command is `evaluate --scenario challenge --split val --layout-offset 360000 --episodes 75
--seed 0` with `--stop-table runs/phase05/stopping-table.json --step-log`; a transformer flies only
if it passes the latency gate (p95 of `act` + `observe_transition` below 100 ms on its trained,
calibrated seed 0 checkpoint).

Counts are of 75 on courses 1360000–1360074. Arm A is counted in successes; arm B, which sits near
the ceiling (phase 05: 67/69/69), is counted in **failures** so that an improvement is reachable.

- **R1 (GRU baseline, arm A):** each seed 3–15 successes.
- **R2 (GRU baseline, arm B):** each seed 3–17 failures.
- **R3 (transformers, arm A):** each seed of each size 2–16 successes, and the improvement rule below
  is not met.
- **R4 (transformers, arm B):** each size's three-seed mean is at most 30 failures, and the
  improvement rule below is not met. (More failures than the GRU is allowed and would not surprise:
  an untuned transformer with a 32-step window may fly worse.)
- **R5 (route still decides):** for every transformer seed, arm B has at least 35 more successes than
  arm A.
- **R6 (latency):** `tf-small` passes the gate; `tf-large` has a higher mean than `tf-small`. No
  prediction on whether `tf-large` passes.
- **R7 (open loop):** neither transformer's `best_val_loss` in `training.json` is more than 10 % below
  the GRU's at the same seed.

**Decision rules**, fixed now. The paired test is `success.mcnemar_p` from `scripts/nav_compare.py`
(two-sided, exact) on seed-matched flights (seed s against seed s), significant at 0.05 **in the
stated direction**.

- **Improvement, arm A:** the transformer's three-seed mean is at least 6 successes above the GRU's
  **and** at least two of three paired tests are significant in the transformer's favour.
- **Improvement, arm B:** the transformer's three-seed mean failures are at most half the GRU's
  **and** at least two of three paired tests are significant in the transformer's favour.
- **Worse, either arm:** the transformer's three-seed mean is at least 8 successes below the GRU's
  **and** at least two of three paired tests are significant in the GRU's favour.
- Anything else is reported as "no difference shown". A size that did not fly is "not scored".

### Part 15 outcomes (added 2026-12-01, after all flights; the text above is unchanged)

Successes of 75, seeds 0 / 1 / 2 — GRU: arm A 8 / 2 / 4, arm B 58 / 65 / 68. `tf-small`: arm A
7 / 5 / 12, arm B 36 / 25 / 55. `tf-large`: arm A 8 / 1 / 4, arm B 19 / 57 / 64. Both sizes passed the
latency gate (p95 32.8 ms and 77.4 ms; GRU 21.2 ms) and flew.

- R1: **fails** — GRU arm A seed 1 has 2 successes, below 3.
- R2: **holds** — GRU arm B failures 17, 10, 7.
- R3: **fails** — `tf-large` seed 1 has 1 success, below 2. The improvement rule is not met, as predicted.
- R4: **fails** — `tf-small` mean failures 36.3, above 30 (`tf-large` 28.3). The improvement rule is not met.
- R5: **fails** — arm B minus arm A: `tf-small` 29, 20, 43; `tf-large` 11, 56, 60; three of six below 35.
- R6: **holds** — `tf-small` passes; `tf-large` mean 71.6 ms against 29.6 ms.
- R7: **holds** — `best_val_loss` ratios to the GRU 0.987 to 1.026.

Decision rules: `tf-small` arm A no difference shown (means 8.0 against 4.7; one seed significant for
the transformer); `tf-small` arm B **worse** (38.7 against 63.7; all three seeds significant for the
GRU, p = 0.00094, 1.5e-9, 0.011); `tf-large` arm A no difference shown (4.3 against 4.7); `tf-large`
arm B no difference shown (46.7 against 63.7; only seed 0 significant for the GRU, p = 1.8e-8, 0.096,
0.48). Full tables: `docs/phases/06-transformer-world-model/results.md`.

## Part 16 — transformer diagnosis (committed 2026-12-01, before any stage O run or flight)

Phase 07 asks why the untuned transformer world models of part 15 flew worse than the GRU in arm B.
Spec: `docs/phases/07-transformer-diagnosis/spec.md`; plan: `plan.md` in the same directory.

**Flights.** Arm B (`mpc+subgoal`) only, on the new, never-used challenge validation span
1370000–1370074 (75 courses): `evaluate --scenario challenge --controllers mpc+subgoal --split val
--layout-offset 370000 --episodes 75 --seed 0 --stop-table runs/phase05/stopping-table.json --step-log`,
run by `_scripts/p07/fly.sh`. Four arms, three training seeds (0, 1, 2) each, one flight per arm and seed,
all on the same 75 courses:

- `gru`: `runs/world-v2-matrix/mixed+mpc-lead5/seed{s}/world-cal.pt` (reflown, not retrained);
- `tf-small`: `runs/phase06/world/tf-small/seed{s}/world-cal.pt` (reflown, not retrained);
- `tf-small-r22` (T-r): `runs/phase07/world/tf-small-r22/seed{s}/world-cal.pt`, `tf-small` retrained with
  `--rollout-burn 22 --rollout-steps 10`, otherwise phase 06's recipe; flies only if its seed 0 passes
  the 100 ms latency gate;
- `tf-small-pcal` (T-c): `runs/phase07/world/tf-small-pcal/seed{s}/world-pcal.pt`, the phase 06
  `tf-small` weights recalibrated with `calibrate --regime planner`; dropped only by the pcal drop rule
  below, evaluated in stage O before any flight.

**Stage O (offline, no flights).** `scripts/planner_regime_eval.py` on the two challenge validation sets
`data/val-challenge-v2` and `data/val-mpc-challenge`, for the nine phase 06 checkpoints (GRU, `tf-small`,
`tf-large` × seeds 0–2). Modes: `subgoal` (the arm B route subgoal replayed into the observation, primary)
and `waypoint` (the logged waypoint); `--keep 5` for the six transformers (O2); `--truncate 22` for the
three GRUs (O3); a planner-regime Platt fit in `subgoal` mode (O4). Anchors: regular (every 5th step of
every segment with at least 10 steps left) and collision-end (every step t in [end−10, end−1] of each
segment that ends in a collision, scored only for k ≤ end − t), each counted once. Strata: history
length h ≤ 22 and h > 22, weighted by the arm B h distribution of S2. `subgoal` mode is dropped, as the
spec's disclosed narrowing, if the T3 live check or the goals check over every episode fails.

**Approved amendments.** Spec §10, approved by the user on 2026-12-01 (spec commit `df58d490a9e23cd5d7228f7cd78f4a04e1ec1715`),
verbatim:

Found while writing the plan and its adversarial review (2026-12-01). Approved by the user 2026-12-01 ("approve plan and S1–S7"); in force from then. Part 16 quotes
this section verbatim.

- **S1 (corrects §3.3 and review-log row 5).** `EpisodeWindows.__getitem__` pads every window to
  `length` (32) with a zero mask, so T is always 32.
  - With `--rollout-burn 22 --rollout-steps 10`, a window with 22 or fewer valid steps has every
    imagined step on padding and contributes **no** rollout loss. The rev 1 reviewer's "dropped" was
    right, and rev 2's "clamped to T−1" was wrong.
  - A window with 23–31 valid steps contributes only its valid imagined steps.
  - T7 records the share of training windows with at least 23 valid steps.
- **S2 (arm B h distribution).** The distribution comes from the nine phase 06 arm B flights.
  - Each `steps.csv` row's leg is rebuilt from its `x, y, z` (the position before the step), the
    regenerated `challenge_layout` goals, and the env's reach rule: the leg advances after step t iff
    `‖goal_leg − pos_{t+1}‖ < goal_radius` and there is no collision.
  - The rebuild is validated on a logged arm B flight (known-good) and on a row-shifted copy
    (known-bad). If validation fails, the distribution is reported as "not measured".
  - It does not come from `val-mpc-challenge`, which is plain `mpc` and weighted towards collisions.
- **S3 (`subgoal`-mode targets).** Target channels 41:44 are shifted by `s_t − goal_leg`, so the goal
  offset is scored against the subgoal that the planner holds fixed through its rollout.
  `state_no_goal` (channels 32:41) is reported alongside, so no conclusion rests on the goal channels
  alone.
- **S4 (`--regime planner` refusals).** Nothing is written in any of these cases:
  - imagined logits with `std < 1e-6` (the §5 constant-logit known-bad, kept);
  - an already calibrated input (today's check, applying to both regimes);
  - any episode whose goals do not match `challenge_layout` (`layout`);
  - labels without both classes (today's `fit_platt`);
  - a slope ≤ 0 (today's check).
- **S5 (O2 keep-5).** Implemented as `expand_hidden(hidden, 1, context − 5)`, with no model change. It
  is pinned in tests to `tests/reference_transformer.py` `reference_outputs` on explicit windows.
- **S6 (metric definitions, pinning O1 and O5).**
  - `rollout_mse` = {state (channels 32:44, std-normalized, angles wrapped), state_no_goal (32:41),
    lidar (valid rays, raw)}. It is each regular anchor's mean over k = 1…10, averaged over the
    regular anchors of the stratum. It is the **primary offline metric**; state and lidar are both
    reported.
  - `pooled` collision NLL, Brier and implausible rate are taken over all anchors (regular and
    collision-end) and all their steps, each step weighted once.
  - O5 correlates `rollout_mse.all.state`, `rollout_mse.all.lidar`, `pooled.all.collision_nll`,
    `pooled.all.implausible_rate` and `best_val_loss` (from the nine checkpoints' `training.json`)
    with the phase 06 arm B successes.
- **S7 (Q9 with two seeds).** If the `tf-small-r22` seed 2 flight is dropped (the second item in the
  drop order), Q9's "improvement" needs mean failures at least 8 below `tf-small` over seeds 0–1
  **and both** seed-paired McNemar tests significant in its favour. Otherwise "no difference shown".

**Predictions.** Spec §4, verbatim:

Counts are of 75 on 1370000–1370074; arm B is counted in failures, as in phase 06. "Mean" is over three
seeds.

- **Q1 (O1, near step).** At k = 1 (`subgoal` mode, regular anchors), every transformer's state MSE is
  within 15 % of the GRU mean, which matches E2.
- **Q2 (O1, growth; descriptive).** The `tf-small` mean / GRU mean ratio of state MSE at k = 10 is at
  least 1.15 times the ratio at k = 1. Growth with k is reported as a description only. It is not
  specific to cause (b): any compounding error grows with k.
- **Q3 (O2, position variant).** For at least 2 of 3 `tf-small` seeds, rollout MSE over **k = 1…5**
  (positions 5–9 under keep-5, the trained positions) is lower with 5 kept tokens than with 22,
  **and** the gap at k = 2…5 is larger than at k = 1. The k = 1 comparison is the context control:
  there, both settings differ only in how much real history they hold. If keep-5 is worse at k = 1 by
  as much as or more than at k = 2…5, the difference is read as context loss, not a position effect.
- **Q4 (O3, short context).** On h > 22 anchors, the GRU truncated to 22 tokens has rollout MSE no more
  than 5 % above the full-history GRU at every seed.
- **Q5 (O4, calibration shift).** For every transformer seed, the planner-regime threshold differs from
  the teacher-forced refit (same two sets) by more than for any GRU seed (absolute difference).
- **Q6 (O5, tracking; descriptive).** O1 rollout MSE or collision NLL has Spearman ρ ≤ −0.6 against
  phase 06 arm B successes over the nine checkpoints (more error, fewer successes), and `best_val_loss`
  does not. `tf-large` seed 0 is the worst of the six transformers on whichever metric meets this.
- **Q6b (cause f; descriptive).** For every model, rollout MSE in `subgoal` mode is higher than in
  `waypoint` mode, and the transformer / GRU ratio is larger in `subgoal` mode.
- **Q7 (GRU baseline; sanity check, not a finding).** Each GRU seed has 3–22 arm B failures. Phase 06
  had 17/10/7 and earlier phases up to 18. A miss flags the course set, not the models.
- **Q8 (original `tf-small` reflown; descriptive).** Fewer successes than the GRU at every seed.
- **Q9 (T-r, confirmatory).** `tf-small-r22` "improves" on `tf-small`: mean failures at least 8 below,
  and at least 2 of 3 seed-paired McNemar tests significant in its favour.
- **Q10 (T-c, confirmatory).** `tf-small-pcal` shows "no difference" from `tf-small` by the same rule.
  Calibration does act on flight, through every step's risk in the CEM score and survival product (E5),
  not only through the fallback. But a Platt refit is a monotone map of the same logits: it rescales
  the risk's weight against progress and clearance more than it reorders candidates. Low confidence.

**Decision rules.** These are phase 06's rules (paired exact McNemar from `scripts/nav_compare.py`,
seed s against seed s, significant at 0.05 in the stated direction), applied to arm B:

- **Improvement:** mean failures at least 8 below the comparison **and** 2 of 3 paired tests
  significant for it.
- **Worse:** at least 8 above **and** 2 of 3 significant against it.
- Otherwise "no difference shown".

**Multiplicity.** Only the two fix-versus-`tf-small` comparisons (Q9, Q10) are confirmatory, with three
tests each and no correction. All comparisons with the GRU are reported with the same statistics but
labelled **descriptive**: Q8, and each fix against the GRU ("did it close the gap?").

Attribution, fixed now:

- Cause (b) is **supported** if Q9's improvement rule is met.
- Cause (c) is supported if T-c meets it.
- Cause (d): the result is **consistent with** short context mattering if Q4 fails. It is never
  "supported": truncation of the GRU is not the transformer.
- Cause (e) reads "consistent with a worse model, not luck" if Q6 holds.
- Cause (f) reads "consistent with the subgoal input mattering" if Q6b holds.
- A cause whose test is null is reported as "not shown", never as "ruled out".
- **Dropping the `tf-small-pcal` flights** (§3.4) requires two things for every `tf-small` seed. First,
  the planner-regime Platt fit improves imagined-step NLL over the teacher-forced refit by less than
  2 %. Second, |Δa| < 0.1 and |Δb| < 0.25. Otherwise they fly.

### Part 16 outcomes (added 2026-12-01, after stage O and all flights; the text above is unchanged)

Arm B successes of 75 on 1370000–1370074, seeds 0 / 1 / 2 — GRU 59 / 71 / 73; `tf-small` (reflown)
39 / 29 / 65; `tf-small-r22` 68 / 64 / 39; `tf-small-pcal` 46 / 68 / 50 (18 / 3 / 18 timeouts, every
other flight 0–1). The pcal drop rule said "fly" (imagined NLL 0.106–0.108 against 0.162–0.170;
|Δa| 0.32–0.40; |Δb| 1.73–1.85).

- Q1: **fails** — k = 1 transformer / GRU state MSE 0.824–0.939; `tf-large` s1 is 17.6 % below (better).
- Q2: **holds** — `tf-small` growth 1.181 (`tf-large` 1.146).
- Q3: **holds** — 3 of 3 `tf-small` seeds; gap at k = 2…5 0.0037–0.0046 against |gap| ≤ 0.0006 at k = 1.
- Q4: **holds** — truncated / full GRU 0.9999–1.0000 at every seed.
- Q5: **fails** — threshold shifts overlap: GRU 0.191–0.242, `tf-small` 0.222–0.258, `tf-large` 0.193–0.279.
- Q6: **fails** — no metric reaches ρ ≤ −0.6 (state −0.32, lidar −0.52, collision NLL −0.47, implausible
  rate +0.88; `best_val_loss` −0.42).
- Q6b: **fails** — `subgoal` MSE is below `waypoint` for 8 of 9 models; the ratio clause holds.
- Q7: **fails** — GRU failures 16, 4, 2; seed 2 below 3. Flags the course set, not the models.
- Q8: **holds** — `tf-small` below the GRU at every seed; "worse" (3 of 3 significant against).
- Q9: **holds** — 12.7 fewer failures, 2 of 3 seeds significant for `tf-small-r22` (p = 2.4e-6, 7.9e-8),
  but seed 2 significant against it (29 / 3, p = 2.6e-6). Cause (b) is "supported", seed-dependent.
- Q10: **holds** — 10.3 fewer failures but 1 seed for (p = 2.2e-10) and 1 against (p = 0.00073):
  "no difference shown". Cause (c) not shown.

Causes (d), (e), (f): not shown. Full tables: `docs/phases/07-transformer-diagnosis/results.md`.

## Part 17 — replication, seeds, pcal mechanism (committed 2026-12-01, before any training, evidence flight or stage M read)

Phase 08 replicates phase 07 on fresh courses, adds training seeds 3–5, and asks why `tf-small-pcal`
times out. Spec: `docs/phases/08-replication-seeds-pcal/spec.md` (rev 2 `70e42e234085f0328419481162f7018eb29669b3`, section 4 as amended
by the dated note of plan rev 2 `5f9f869b3c8f951045ec1546212cba04185f2ee0`); plan: `plan.md` in the same directory.

**Flights.** The new, never-flown challenge validation span 1380000–1380149 (150 courses):
`evaluate --scenario challenge --controllers <controller> --split val --layout-offset 380000 --episodes 150
--seed 0 --stop-table runs/phase05/stopping-table.json --step-log`, run only by `_scripts/p08/fly.sh`, four
flights at a time (the concurrency check of plan T1 found both goldens unchanged under load). 27 flights,
all on the same 150 ids:

- `gru-A` / `gru-B` / `gru-C` (controllers `mpc` / `mpc+subgoal` / `mpc+veto`), seeds 0–2:
  `runs/world-v2-matrix/mixed+mpc-lead5/seed{s}/world-cal.pt`;
- `tf-small` (arm B), seeds 0–2: `runs/phase06/world/tf-small/seed{s}/world-cal.pt`; seeds 3–5:
  `runs/phase08/world/tf-small/seed{s}/world-cal.pt` (phase 06 recipe, `--rollout-steps 5`, teacher
  calibration);
- `tf-small-r22` (arm B), seeds 0–2: `runs/phase07/world/tf-small-r22/seed{s}/world-cal.pt`; seeds 3–5:
  `runs/phase08/world/tf-small-r22/seed{s}/world-cal.pt` (`--rollout-steps 10 --rollout-burn 22`, teacher
  calibration);
- `tf-small-pcal` (arm B), seeds 0–2: `runs/phase07/world/tf-small-pcal/seed{s}/world-pcal.pt`; seeds 3–5:
  `runs/phase08/world/tf-small-pcal/seed{s}/world-pcal.pt` (`calibrate --regime planner` on
  `runs/phase08/world/tf-small/seed{s}/world.pt` with `data/val-challenge-v2 data/val-mpc-challenge`).

**Stage M (exploratory, spent span 1370000–1370074, seeds 0–2).** M-log reads the phase 07 arm B flights
`runs/phase07/{tf-small,tf-small-pcal}-seed{s}-B`; M-risk replays the stage O imagined steps with
`runs/phase06/world/tf-small/seed{s}/world.pt` under the teacher (`world-cal.pt`) and pcal (`world-pcal.pt`)
a, b. Six variant flights (`--layout-offset 370000 --episodes 75`, arm B): `pcal-nofb` (pcal a, b,
`risk_threshold` 1.0) and `tf-small-nofb` (teacher a, b, `risk_threshold` 1.0), seeds 0–2, written by
`scripts/calibration_variant.py` under `runs/phase08/stage-m/`.

**Drop order** (applied only inside the evidence batch, at its deadline): (1) `tf-small-pcal` seeds 3–5
flights; then pcal comparisons use seeds 0–2 (k = 3): rule v2 needs 2 of 3 significant for and none against,
and R2's "≥ 4 of 6" becomes "≥ 2 of 3". (2) `gru-C` seeds 0–2; R4 is then reported "not flown". Nothing
else is droppable.

**User decisions (2026-12-01, spec rev 2 `70e42e234085f0328419481162f7018eb29669b3` approved):** (i) 150 courses; (ii) flights four at
a time; (iii) GRU arms A and C included; (iv) rule v2 primary, rule v1 reported beside it; (v) question B
(R1) scored on seeds 3–5 alone, seeds 0–2 and 0–5 descriptive.

**Predictions (spec section 4, verbatim):**

*Note (2026-12-01, plan rev 2):* flights on the smoke ids 1950000–1950004 (T0/T1 goldens, T8/T10
smokes) are not evidence and are exempt from "before any flight".

**What was looked at before this commit.** While drafting, only the column headers of the phase 07
`episodes.csv` / `steps.csv` and the per-flight wall times in `~/p07-logs/fly_all.out` were read. No
M-log quantity (fallback shares, near-zero action shares, durations per course, timeout positions,
`min_range`) and no M-risk quantity was computed. The only pcal timeout facts known are those in phase 07
`results.md` (18/3/18 timeouts; 5/12/22 at 0/1/2 waypoints; collisions 7.3 mean). So M1–M6 stay
predictions.

**Rule v2 (primary, same-lineage comparisons only).** Used where seed s of the two arms shares a
lineage: pcal seed s vs `tf-small` seed s (same model, recalibrated); r22 vs `tf-small` with the same
`--seed`; GRU arm B / C vs arm A on the same checkpoint. Paired exact McNemar
(`scripts/nav_compare.py`), success, significant at 0.05. With k seeds:

- **Improvement:** mean failures at least 16 below (of 150), **and** significant for it at
  ≥ ⌈2k/3⌉ seeds (2 of 3; 4 of 6), **and** significant against it at **no** seed.
- **Worse:** the mirror image.
- **Seed-dependent:** significant for at ≥ 1 seed **and** against at ≥ 1 seed.
- Otherwise "no difference shown".

Rule v1 (phase 07 §4, margin scaled to 16; 2 of 3 or 4 of 6 significant for, reversals not counted) is
reported beside every verdict.

**Comparisons with the GRU (descriptive only).** Seed indices across lineages are arbitrary, so every
transformer seed is paired with every GRU seed (3 × k pairings). Reported: the mean failure gap, and the
count of pairings significant for and against. Labelled "worse" if the gap is at least 16 and at least
two thirds of pairings are significant against with none for; "better" mirrored; else "no difference
shown".

**Confirmatory:**

- **R1 (question B: r22 vs `tf-small`, seeds 3–5 alone).** Fresh training runs, fresh courses.
  (a) r22's mean failures are lower than `tf-small`'s. (b) A reversal recurs: at least one of seeds 3–5 is
  significant **against** r22. *Reasoning:* phase 07 had one reversal in three seeds. Seeds 0–2 (a
  replication of phase 07 Q9 on new courses) and seeds 0–5 are reported as descriptive lines with both
  rules.
- **R2 (pcal vs `tf-small`, seeds 0–5).** Directional on outcome type: (a) pcal's timeouts persist: ≥ 10
  of 150 at ≥ 4 of 6 seeds, while every non-pcal arm B flight times out on ≤ 5. (b) pcal does not collide
  more: pcal collisions ≤ `tf-small` collisions at ≥ 4 of 6 seeds. (c) The rule v2 success verdict is
  not "improvement". *Thresholds:* phase 07 gave 18/3/18 timeouts of 75 (≈ 36/6/36 per 150), so 10 of 150
  sits below two of three seeds and above the third; ≤ 5 allows twice the phase 07 non-pcal maximum
  (1 of 75). Phase 07 pcal collisions averaged 7.3 against 30.0 for `tf-small`. Under drop item 1, k = 3
  and "≥ 4 of 6" becomes "≥ 2 of 3".
- **R3 (phase 05 replication, B vs A, GRU seeds 0–2).** "Improvement", significant at 3 of 3 seeds.
- **R4 (phase 05 replication, C vs A, GRU seeds 0–2).** "Improvement".

**Descriptive:**

- **R5 (sanity).** GRU arm B fails ≥ 6 of 150 courses at every seed. If not, the span is reported as easier
  than expected; the models are not blamed.
- **R6 (phase 07 Q8 replication).** `tf-small` (seeds 0–5) vs GRU, all 18 cross-pairings: "worse".
- **R7 (seed spread).** `tf-small` successes span ≥ 23 courses (15 %) across its six seeds.
- **R8 (gap).** Neither r22 nor pcal is "better" than the GRU (all cross-pairings).
- **R9 (replication of seeds 0–2).** At least 10 of the 12 phase 07 arm B flights have a fresh-span
  success rate within 0.15 of their phase 07 rate; the count is reported.

**Mechanism (stage M, exploratory, seeds 0–2, 1370000–1370074):**

- **M1 (not the fallback).** In pcal timeouts, the median per-course risk-fallback share is < 0.10.
- **M2 (fallback off does not fix it).** `pcal-nofb` times out on ≥ 20 courses, summed over seeds 0–2
  (pcal: 39).
- **M3 (slow).** On courses both `tf-small` and pcal complete (same seed), pcal's median `duration_s` is
  ≥ 15 % longer, at ≥ 2 of 3 seeds.
- **M5 (hover chosen on score).** In pcal timeouts, the median per-course near-zero action share is
  ≥ 0.25 (at least 0.15 above the M1 bound, so not explained by fallbacks).
- **M6 (control).** `tf-small-nofb` success is within 5 courses of `tf-small` at every seed (the fallback
  is rarely decisive for `tf-small`, which times out on 0–1 courses).
- **M4 (descriptive, no attribution role).** Median risk on label-0 imagined steps under pcal and under
  teacher calibration, per seed, with the implied 10-step survival.

Attribution, fixed now:

- **Consistent with the risk term in the plan score** if M1 **and** M2 hold **and** at least one of M3
  and M5 holds (the fallback is rare, switching it off does not help, and the planner flies slowly or
  picks near-hover plans).
- **Consistent with the risk fallback** if M1 fails **and** M2 fails (pcal hovers on the fallback, and
  `pcal-nofb` completes most of those courses).
- Any other pattern is reported as **mixed**, with the numbers. Nothing is "ruled out".

**Part 17 outcomes (recorded 2026-12-01 after all flights; `docs/phases/08-replication-seeds-pcal/results.md`):**

- R1a: **failed** — r22 had 4.0 more mean failures than `tf-small` on seeds 3–5 (129.7 vs 133.7 successes of 150).
- R1b: held — seed 3 significant against r22 (29 / 10, p = 0.0034).
- R2a: **failed** — pcal ≥ 10 timeouts at 3 of 6 seeds (26, 5, 35, 3, 3, 17); non-pcal arm B maximum 2.
- R2b: held — pcal collisions ≤ `tf-small` at 6 of 6 seeds.
- R2c: held — rule v2 verdict seed-dependent (2 for, 1 against), not "improvement".
- R3: held — `gru-B` vs `gru-A` improvement, 115.7 fewer failures, significant at 3 of 3 seeds.
- R4: held — `gru-C` vs `gru-A` improvement, 24.3 fewer failures, significant at 3 of 3 seeds.
- R5: held — GRU arm B fails 25, 17, 8.
- R6: **failed** — `tf-small` vs GRU "no difference shown" (gap 26.3, 9 of 18 pairings against, 1 for; 12 against needed).
- R7: held — `tf-small` successes span 93 courses (49 to 142).
- R8: held — r22 and pcal vs GRU both "no difference shown" (r22 1 for / 6 against; pcal 3 for / 7 against).
- R9: held — 12 of 12 phase 07 arm B flights within 0.15.
- M1: held — pooled median risk-fallback share 0.0 (39 timeout records).
- M2: held — `pcal-nofb` timeouts 15 + 3 + 18 = 36.
- M3: held — duration ratios 1.188, 1.066, 1.351 (2 of 3 seeds ≥ 1.15).
- M5: **failed** — pooled median near-zero share 0.015.
- M6: **failed** — `tf-small-nofb` vs `tf-small` successes 33 vs 39, 28 vs 29, 57 vs 65.
- M4 (descriptive): label-0 lower-median risk teacher 4.79e-5 / 2.86e-5 / 5.58e-5, pcal 7.83e-3 / 7.61e-3 / 7.48e-3; pcal 10-step survival 0.924 / 0.926 / 0.928.
- Attribution: consistent with the risk term in the plan score (M1, M2, M3 hold; M5 fails).

## Part 18 — pcal fix (committed 2026-12-02, before any arm R fit, W0 flight or evidence flight)

Phase 09 asks whether the phase 07/08 planner-regime calibration (`tf-small-pcal`) can keep its collision
cut without its timeouts. Spec: `docs/phases/09-pcal-fix/spec.md` (rev 2 `c2757db79d115f7a1c12fc3329781e247fa3493c`, approved by the
user 2026-12-02); plan: `plan.md` in the same directory (rev 2 `50c3b7a26ed5e7a937f20b11b4e7edb4bca16bb8`, approved by the user 2026-12-02).
No model weights change; only calibration (arm R) and a planner-only penalty weight (arm W).

**Flights.** The new, never-flown challenge validation span 1390000–1390149 (150 courses):
`evaluate --scenario challenge --controllers mpc+subgoal --split val --layout-offset 390000 --episodes 150
--seed 0 --stop-table runs/phase05/stopping-table.json --step-log` (arm W adds `--collision-weight <w>`),
run only by `_scripts/p09/fly.sh`. At most 27 flights, all on the same 150 ids, all arm B:

- `gru-B`, seeds 0–2: `runs/world-v2-matrix/mixed+mpc-lead5/seed{s}/world-cal.pt`;
- `tf-small`, seeds 0–2: `runs/phase06/world/tf-small/seed{s}/world-cal.pt`; seeds 3–5:
  `runs/phase08/world/tf-small/seed{s}/world-cal.pt` (teacher calibration);
- `tf-small-pcal`, seeds 0–2: `runs/phase07/world/tf-small-pcal/seed{s}/world-pcal.pt`; seeds 3–5:
  `runs/phase08/world/tf-small-pcal/seed{s}/world-pcal.pt`;
- arm R `tf-small-pcalr`, seeds 0–5: `runs/phase09/world/tf-small-pcalr/seed{s}/world-pcalr.pt`
  (`calibrate --regime planner --dedupe` on the uncalibrated `world.pt` of the same seed —
  `runs/phase06/world/tf-small/seed{0,1,2}/world.pt`, `runs/phase08/world/tf-small/seed{3,4,5}/world.pt` —
  with the same fit data as pcal); flown only if gate R0 passes at every seed;
- arm W `tf-small-pcalw`, seeds 0–5: the `tf-small-pcal` checkpoint of the same seed with
  `--collision-weight <w>`, w frozen by stage W0; flown only if W0 selects a weight.

**Stage W0 (exploratory, spent span 1370000–1370074, `--layout-offset 370000 --episodes 75`, pcal seeds
0–2).** Weights 10, 5 and 2.5: 9 flights. The weight-20 reference is the phase 07 pcal flights on that span.

**Drop rules.** Gate drops: R0 fails at any seed → arm R dropped entirely (its six flights removed); W0
selects nothing → arm W dropped (its six flights removed). Deadline drop (evidence batch only, launch +
2 h 30 min): `gru-B` seeds 0–2 if not started; P5 is then reported "not flown". Nothing else is droppable.

**Predictions (spec section 4, verbatim):**

For each surviving arm X, same seed, on 1390000–1390149:
- **P1 (timeouts fixed, paired):** ΣX timeouts ≤ 0.5 × Σpcal timeouts over seeds 0–5, and X timeouts ≤ 5
  at ≥ 5/6 seeds. Testable only if pcal has ≥ 10 timeouts at ≥ 3 seeds on this span; otherwise P1 is
  reported "not testable" (and the phase cannot claim a fix).
- **P2 (collision cut kept):** X collisions < `tf-small` collisions at ≥ 5/6 seeds, and
  ΣX collisions ≤ 1.5 × Σpcal collisions.
- **P3 (success not worse than pcal):** no seed with a significant McNemar result against X vs pcal, and
  mean X failures ≤ mean pcal failures + 5.
- **P4 (vs tf-small):** rule v2 (phase 08 §4) X vs `tf-small`: "improvement".
- **P5 (descriptive):** rule v1 cross-lineage X vs `gru-B`; no directional prediction.
X "fixes pcal" iff P1 ∧ P2 ∧ P3. R0 and W0 are gates, not predictions.

**Gates (spec sections 3.2 and 3.3, verbatim):**

- **Gate R0 (before any arm-R flight), every seed 0–5:** on the fit data, label-0 median of a·p(1−p) under
  arm R ≤ 1/3 of pcal's. Failing seeds → arm R dropped entirely, recorded.
- **Selection stage W0 (exploratory, spent span 1370000–1370074, pcal seeds 0–2):** weights {10, 5, 2.5};
  9 flights; the weight-20 reference is the phase 07 pcal flights on that span (18/3/18 timeouts).
  Rule: among weights whose total collisions over the 3 seeds ≤ 1.5 × pcal's, pick the one with the
  fewest total timeouts; ties → larger weight. None qualifies → arm W dropped, recorded.

### Part 18 outcomes (added 2026-12-02, after all flights; the text above is unchanged)

`docs/phases/09-pcal-fix/results.md`, `artifacts/score.json`.

- Gate R0: passed at all six seeds (slope ratio 0.263–0.276 ≤ 1/3) → arm R flown.
- Stage W0: no weight qualifies (collisions / timeouts over seeds 0–2: w10 39/10, w5 70/2, w2.5 83/2;
  limit 33 vs pcal 22/39) → **arm W dropped**, six flights removed.
- P1 (arm R): held — 19 timeouts vs pcal 111 (limit 55.5); ≤ 5 timeouts at 5 of 6 seeds; testable (pcal
  ≥ 10 at 3 of 6: 31, 38, 25).
- P2 (arm R): **failed** — below `tf-small` collisions at 5 of 6 seeds, but 170 collisions > 1.5 × 67 = 100.5.
- P3 (arm R): **failed** — seed 1 significant against R (pcal-only 44 / R-only 10, p < 0.0001); mean
  failures 31.5 vs pcal 29.7 (within + 5).
- P4 (arm R): **failed** — rule v2 vs `tf-small` "no difference shown" (13.0 fewer mean failures, below
  margin 16; significant for R at 2 of 6, against at 0).
- P5 (descriptive, arm R vs `gru-B`): "no difference shown" (gap −16.2; 8 of 18 pairings against R, 2 for).
- Arm R fixes pcal: **no** (P1 ∧ P2 ∧ P3 false).

## Part 19 — transformer–GRU gap (committed 2026-12-02, before seeds 6–11 train or any screen or evidence flight)

Phase 10 asks whether the `tf-small`–GRU gap closes by ensembling three `tf-small` members (arm E) or by
selecting seeds on a closed-loop screen (arm S). Spec: `docs/phases/10-tf-gap/spec.md` (rev 2 `2e9b854f08868afc70a7576d573f7d2817a970be`,
approved by the user 2026-12-02; T4 threshold corrected to ρ ≥ 29/35 in `a016af56e78299884f7c46bca6b5020f17a1f7bf`, confirmed by the user at
plan approval); plan: `plan.md` in the same directory (rev 2 `13902ac71aa52244430fa6f7bc902511aad6b1f6`, approved 2026-12-02). Decision rules:
`scripts/phase10_rules.py` at `42eed233a7834aca227be1907828bbbebc0415fc` (M1 fixtures on real phase 08 flights: known-bad `tf-small` s0–5 vs
`gru-B` gap 26.333, 9 of 18 against → not closed; known-good s3–5 gap −0.333, 1 of 9 against → closed).

**Flights.** The new, never-flown challenge validation span 1400000–1400149 (150 courses):
`evaluate --scenario challenge --controllers mpc+subgoal --split val --layout-offset 400000 --episodes 150
--seed 0 --stop-table runs/phase05/stopping-table.json --step-log`, arm B, run only by `_scripts/p10/fly.sh`.
At most 19 flights, all on the same 150 ids:

- `gru-B`, seeds 0–2: `runs/world-v2-matrix/mixed+mpc-lead5/seed{0,1,2}/world-cal.pt`;
- `tf-small`, seeds 0–2: `runs/phase06/world/tf-small/seed{0,1,2}/world-cal.pt`; seeds 3–5:
  `runs/phase08/world/tf-small/seed{3,4,5}/world-cal.pt`; seeds 6–11 (new, `train_tf.sh` recipe unchanged,
  teacher `calibrate`): `runs/phase10/world/tf-small/seed{6..11}/world-cal.pt`;
- ensembles `runs/phase10/ens/{E-a,E-b,E-c,G-E}/ensemble.json` (`calibrate --ensemble`, quantile threshold),
  members always in this order: E-a = `tf-small` s0, s1, s2; E-b = s3, s4, s5; E-c = s6, s7, s8; G-E = GRU
  s0, s1, s2.

**Screen (spent span 1370000–1370074, `--layout-offset 370000 --episodes 75`).** Seeds 6–11 as singles
(arm S selection, gate S0) and E-a once (early read E1, threshold 52 successes of 75). A selection set, not evidence.

**Gates and early read.** E0 (latency) and S0 (screen span) are gates; E1 is a recorded early read; none is
a prediction. **E0 result (T2, provisional):** E-a smoke config (`calibrate --ensemble` on the three E-a
`world-cal.pt`, risk_threshold 0.2165), 300 steps, one thread: p95 95.63 ms ≤ 100 ms → deployable at 10 Hz
(mean 85.98 ms, max 100.37 ms). **Pre-registered:** T6 compares the real E-a `ensemble.json` with the smoke
one (`members`, `risk_threshold`); if they differ, E0 is rerun on the real config and **that rerun replaces
this E0 result**. If E0 fails, arm E still flies and every E result is labelled "not deployable at 10 Hz" (Q1).

**Drop rule (T9 only).** Deadline = T9 launch + 3 h 15 min. The only automatic drop is `gru-ens-B` (G-E, the
last flight in the batch; T6 is descriptive only, reported "not flown"). If any other flight has not started
at the deadline — including `tf-small-seed9..11-B` — the phase stops and asks the user; nothing else is
dropped without that answer. A running flight is never killed. Gate outcomes are not drops.

**Predictions (spec section 4, verbatim):**

Rule v2 / v1 and the cross-lineage rule as in phase 08 §4 (`scripts/phase08_rules.py`).

**The gap is measured in successes, everywhere in this phase:** gap = `gru-B` mean successes − arm mean
successes (of 150; positive = the arm is behind). `scripts/phase08_rules.py` `cross_pairings()["gap"]`
has the **opposite sign** (arm mean − base mean, `exact_gap`); any phase 10 scorer that reuses it must
negate it, and must assert the sign on a fixture before use.

**Gap closed** (an arm with k flights against `gru-B` s0–2, 3k pairings, exact McNemar on success): gap
≤ 8 **and** at most k of the 3k pairings are significant against the arm (one third).
Pre-registered scorer fixtures: known-bad — phase 08 `tf-small` s0–5 vs phase 08 `gru-B` (gap 26.3) must
score "not closed"; known-good — phase 08 `tf-small` s3–5 vs phase 08 `gru-B` (gap −0.3, E-b-like) must
score "closed". If the known-good fixture does not score "closed" on its pairing count, the rule is revised
before Part 19 is committed, not after.

- **T0 (testability):** gap(`tf-small` s0–5) ≥ 16 on 1400000–1400149. If not, T2 and T5 are "not
  testable" (there is no gap to close on this span).
- **T1 (E-a rescues bad seeds, confirmatory):** E-a successes ≥ mean(`tf-small` s0, s1, s2) + 16, and
  E-a is significant *for E-a* in its paired test against `tf-small` s0 and, separately, against s1.
- **T2 (arm E closes the gap, confirmatory):** E-a is "gap closed" (k = 1) **and** E-c is "gap closed"
  (k = 1), each on its own. E-b is descriptive only: its members already close the gap as single models
  (p08 s3–5 gap −0.3), so E-b closing it would not show anything about ensembling.
- **T3 (spread vs a null, confirmatory):** for each ensemble, the null prediction is its members' mean
  single-model fresh-span successes (E-a: s0–2, E-b: s3–5, E-c: s6–8, all flown as singles on this span).
  T3 holds iff (max − min over the actual E-a, E-b, E-c successes) ≤ ½ × (max − min over the three
  member-mean predictions). *Split bias:* E-a and E-b were split by known quality, so the null range is
  inflated by design and T3 is easier to pass than with a random split; this is stated, not corrected.
- **T4 (screen predicts, confirmatory):** Spearman ρ(screen successes, fresh successes) over seeds 6–11
  ≥ 29/35 ≈ 0.8286, exact (one-sided p = 0.029 < 0.05 at n = 6; corrected from 0.83 with user approval 2026-12-02); ties get average ranks. "Not testable" if S0 fails. ρ is also
  reported descriptively in every case.
- **T5 (arm S closes the gap, confirmatory):** S-sel (k = 3) is "gap closed", and S-sel mean successes
  ≥ S-rest mean + 16.
- **T6 (descriptive, no direction):** G-E vs `gru-B` singles (cross-lineage rule); E-b vs `gru-B`; arm E
  vs G-E gap; `tf-small` s6–11 vs s0–5 success distribution; collisions, timeouts and fallback reasons per
  flight.

Compound verdicts take three values — **true / false / not testable**:
"Ensembling closes the gap" = not testable if T0 fails; else true iff T1 ∧ T2, false otherwise.
"Screening closes the gap" = not testable if T0 fails or S0 fails; else true iff T4 ∧ T5, false otherwise.
E0 and S0 are gates; E1 is a recorded early read; none is a prediction.

**Gates, early read and reported columns (spec sections 3.3, 3.4 and 3.6, verbatim):**

- **Gate E0 (latency, before any E flight):** `bench_planner.py` gains `--ensemble-config PATH`; when it
  is given, the `--world` entries are the ensemble's members (at least 2 required, else exit non-zero) and
  one planner is benched over all of them; without it, behaviour is unchanged (one row per `--world`).
  E-a, 300 steps, one thread. p95 ≤ 100 ms → deployable; > 100 ms → arm E still
  flies (outcomes are unaffected) but every E result is labelled "not deployable at 10 Hz" (open question
  Q1 in §10).
- **Early read E1 (recorded, not a gate; spent span 1370000–1370074, 75 courses):** fly E-a once and
  record whether E-a successes ≥ 52 (its members' phase 07 mean 44.3 on this span + 8, the full 16-of-150
  margin scaled to 75 courses). Whatever the result, E-a, E-b and E-c all fly the fresh span; if E-a
  misses 52, T1 is still scored on its fresh flight (and is then expected to fail).
- **Gate S0:** if the screen's success span over seeds 6–11 is < 10, the selection is declared
  uninformative and T4 and T5 are "not testable" (arm S still reported).

Every flight reports successes, collisions, timeouts and fallback reasons (`fallbacks_risk`,
`fallbacks_no_valid`, `fallbacks_non_finite` from `episodes.csv`), pre-registered as reported columns.
For ensembles, `CEMPlanner.last_predictions` (and so any logged forecast) comes from member 0 only
(`_rollout` returns `predictions[0]`); scores and risks are member means.

### Part 19 outcomes (added 2026-12-02, after all flights; the text above is unchanged)

`docs/phases/10-tf-gap/results.md`, `artifacts/score.json`.

- Gate E0: passed (E-a p95 95.63 ms ≤ 100 ms) → every E result is "deployable at 10 Hz".
- Gate S0: holds (screen span 21: 66, 57, 45, 63, 52, 62); S-sel 6, 9, 11; S-rest 7, 8, 10. Early read E1:
  `ens-a-E1` 67 ≥ 52.
- All 19 flights flown on 1400000–1400149 (no deadline drop; `gru-ens-B` flown).
- T0: held — gap 27.2 (`gru-B` mean 133.7 vs `tf-small` s0–5 mean 106.5; ≥ 16).
- T1: held — E-a 125 vs members' mean 79.7 (+ 16 = 95.7); significant for E-a vs s0 (65 / 10) and vs s1
  (76 / 5), both p < 0.0001.
- T2: **failed** — E-a gap 8.7 > 8 (1 of 3 against), E-c gap 10.7 > 8 (1 of 3 against); neither closed.
- T3: held — ensemble range 18 (125, 141, 123) ≤ ½ × null range 53.7 (79.7, 133.3, 110.0).
- T4: held — ρ = 29/35 = 0.8286, exactly at the threshold (screen 66, 57, 45, 63, 52, 62; fresh 129, 118,
  83, 125, 108, 107).
- T5: **failed** — S-sel gap 13.3, 5 of 9 pairings against (3 allowed) → not closed; the margin part holds
  (S-sel mean 120.3 ≥ S-rest 103.0 + 16).
- T6 (descriptive): G-E vs `gru-B` "no difference shown" (gap −1.3, 0 for / 1 against); E-b vs `gru-B` gap
  −7.3, 0 of 3 against → closed; G-E minus E-a / E-b / E-c = 10 / −6 / 12; `tf-small` s6–11 mean 111.7
  (83–129) vs s0–5 106.5 (54–144); per-flight collisions, timeouts and fallbacks in results.md §3.
- Ensembling closes the gap: **false** (T1 ∧ T2 false). Screening closes the gap: **false** (T4 ∧ T5 false).

## Part 20 — ensemble no-valid locks (committed 2026-12-02, before any D0, FB, K0 or fresh flight)

Phase 11 asks whether the ensemble planner's "no valid candidate" locks (AND validity: every member must accept a
candidate) cause the E-a / E-c / G-E timeouts of phase 10, and whether a tiered validity quorum (AND first; a K-of-3
re-run only at a step where AND finds no valid candidate) removes them without costing successes. Spec:
`docs/phases/11-ens-fallback/spec.md` (rev 2 `3895c50f88f29d43a396e91e348d9bba1515fa62`, Q5 as changed in rev 3 `5ffc265b5ddf3bfcd7dd2bd4e586a01a8a8f8abd`); plan: `plan.md` in the same directory
(rev 3, rev 3a review rulings). Decision rules: `scripts/phase11_rules.py` at `9c776ae979a4de246ee89d1a4a457fa21a627ad1` (real-data fixtures
on phase 10 files, `t4_fixtures.py` 19/19 as stated in spec §4 and C1; F3 judges E-a and E-c only; `flight` /
`paired` require exactly 150 courses and one outcome per course; F3 "not testable" (None) is mapped to "not
testable" before `phase10_rules.compound`; F6 also reports the per-ensemble FB-vs-AND McNemar via `paired`).

**Spans.** Spent span 1400000–1400149 (`--layout-offset 400000`, phase 10's courses; stages D0 and K0, a
selection set, not evidence). Fresh span 1410000–1410149 (`--layout-offset 410000`, registered in
`data/planned-ranges.json`, never flown before this commit). Every flight: `evaluate --scenario challenge
--controllers mpc+subgoal --split val --episodes 150 --seed 0 --stop-table runs/phase05/stopping-table.json
--step-log`, arm B, run only by `_scripts/p11/fly.sh`. Members: E-a = `runs/phase06/world/tf-small/seed{0,1,2}/world-cal.pt`; E-c = `runs/phase10/world/tf-small/seed{6,7,8}/world-cal.pt`; G-E = `runs/world-v2-matrix/mixed+mpc-lead5/seed{0,1,2}/world-cal.pt`;
ensemble configs `runs/phase10/ens/{E-a,E-c,G-E}/ensemble.json` (`--ensemble-config`, unchanged from phase 10).

**The 18 flights.** Spent span: `ens-a-D0`, `ens-c-D0`, `gru-ens-D0` (`--validity-stats`); `ens-a-FB`,
`ens-c-FB` (`--fallback-action best-mean`); `ens-a-K2`, `ens-a-K1`, `ens-c-K2`, `ens-c-K1` (`--valid-quorum 2`
/ `1`). Fresh span: `gru-B-seed0..2` (single GRU, `runs/world-v2-matrix/mixed+mpc-lead5/seed{0,1,2}/world-cal.pt` one each); `ens-a-AND`, `ens-c-AND`, `gru-ens-AND` (no
new flag); `ens-a-KSEL`, `ens-c-KSEL`, `gru-ens-KSEL` (`--valid-quorum Ksel`, Ksel ∈ {1, 2} chosen by
`k_select` on the K0 flights: higher summed successes, tie → fewer summed collisions, tie → 2; frozen in a
commit before any fresh flight).

**Counters.** `quorum_rescues` = steps where AND found no valid candidate and the K-of-3 tier found one (tier-found,
not necessarily flown: the risk check still applies); rescue rate = `quorum_rescues / (quorum_rescues +
fallbacks_no_valid)`. `best_mean_picks` = steps that flew a best-by-mean-score pick, counted after the risk check:
a risk-vetoed pick counts only `risk_above_threshold`, so hovered picks are bounded by `fallbacks_risk` FB − AND.
`best_mean` counts the planner's returned action, not proof the drone moved under a veto controller; every phase 11
flight is `mpc+subgoal` (no veto), so here it is the flown action. FB's `validity.csv`-style counts are not
recorded (FB flies without `--validity-stats`).

**Drop rule (plan, verbatim).** Pre-committed drop order (nothing else is dropped without asking the user):
1. **D0b fails** (E-a non-empty fraction < ½, T8): T9 and T10 are dropped; the phase reports D0, F4 and FB
   vs AND (F6 "fb only"). Recorded, not asked.
2. **T10 deadline** = fresh launch + 2 h 45 min: only `gru-ens-AND` / `gru-ens-KSEL` may be dropped
   automatically, and **only as a pair** (rev 2): if either is unstarted at the deadline, the unstarted one is
   not launched and G-E leaves F0, F1 and F2 (sums and the per-ensemble clauses over E-a, E-c; F0's floor stays
   8); a finished G-E flight of the pair is reported descriptively (F5) only. Recorded. Any other unstarted
   name → stop and ask.
3. **T8 deadline** = launch + 2 h 10 min; **T9 deadline** = launch + 1 h 20 min. Nothing in T8/T9 is
   auto-droppable (FB is "always" by the user's decision): an unstarted name at the deadline → stop and ask.
4. Within code tasks nothing is droppable; T3 is not optional.

**Spec erratum (plan-review clarification C1, verbatim).**

- **C1 (erratum, §4 F2 fixture).** The s1→E-c McNemar counts are stand-in-only 21 / AND-only 12 (p = 0.16,
  stand-in ahead), not "12/21"; recomputed from `runs/phase10/{gru-B-seed1,ens-c-B}/episodes.csv`. The other
  pairs (17/18, 15/5) and every sum stand. The fixture's purpose (G-E exercises the direction check) is unchanged.

**Predictions (spec section 4, verbatim):**

Rules module `scripts/phase11_rules.py`, reusing `phase10_rules.gap_successes` / `gap_closed` (gap in
successes, GRU − arm, positive = arm behind; sign asserted as in phase 10) and `nav_compare.mcnemar_exact`
(two-sided, p < 0.05). Sums are over E-a, E-c, G-E; comparisons are exact (`Fraction`).

- **F0 (testability):** Σ AND timeouts on 1410000–1410149 ≥ 8 (phase 10: 20). If not, F1 and F2 are "not
  testable" (no locks to remove on this span).
- **F1 (locks removed, confirmatory):** Σ Ksel timeouts ≤ ¼ × Σ AND timeouts, **and** Ksel timeouts ≤ 2 for
  each of E-a, E-c, G-E, **and** Σ Ksel `fallbacks_no_valid` ≤ ¼ × Σ AND `fallbacks_no_valid`.
- **F2 (removed locks become successes, confirmatory):** Σ Ksel successes − Σ AND successes ≥
  ½ × (Σ AND timeouts − Σ Ksel timeouts), **and** for no ensemble is the paired McNemar test of Ksel vs AND
  (same 150 courses) significant with AND ahead.
- **F3 (gap closes, confirmatory):** for each of E-a and E-c whose AND flight is *not* "gap closed" against
  `gru-B` s0–2 on this span (`gap_closed`, k = 1), the Ksel flight is "gap closed". If both AND flights are
  already closed, F3 is "not testable".
- **F4 (mechanism, confirmatory, D0 on spent courses — the quantity has never been observed):** `n_any ≥ 1`
  at ≥ 80 % of E-a's no-valid steps and at ≥ 80 % of G-E's.
- **F5 (descriptive, no direction):** G-E Ksel vs `gru-B` (phase 08 cross-lineage rule); `fallbacks_risk`
  AND vs Ksel; collisions per flight; per-term and per-member rejection shares from D0; lock start steps;
  measured rescue rate `quorum_rescues / (quorum_rescues + fallbacks_no_valid)` per Ksel flight; D0
  hover-rejection step k distribution; collisions on the AND flights' lock courses under Ksel.

Compound verdicts (true / false / not testable): "AND aggregation causes the locks" = F4 (∧ D0a).
"Relaxing aggregation removes the locks at no collision cost" = not testable if F0 fails or D0b drops the
arms; else F1 ∧ F2. "…and closes the gap" = additionally F3 (F3 not testable → reported as such).
D0a, D0b are gates; the K0 timeout read is a recorded early read; none is a prediction.

**Scorer fixtures (pre-registered, real phase 10 data, all exist):** F1 known-bad — phase 10 AND ensembles
scored against themselves (20 vs 20 timeouts) → false; known-good — phase 10 `gru-B` s0–2 standing in for
Ksel (0 timeouts) vs the AND ensembles → true. F2 known-good — `gru-B` s0–2 (401 successes) vs AND (383;
+18 ≥ ½ × 20) → true, with the fixed stand-in pairing s0→E-a, s1→E-c, s2→G-E (McNemar, stand-in-only /
AND-only: 17/18 p = 1.0; 12/21 p = 0.16; 15/5 p = 0.041 with the stand-in ahead — so the "AND ahead"
direction check is exercised); known-bad (sum clause) — `tf-small` s0–2 (239) vs AND → false; known-bad
(McNemar clause, rev 2, synthetic from the real AND maps, timeouts unchanged so the sum clause holds at
0 ≥ 0) — E-a with 10 AND successes flipped to failures, E-c with 10 AND failures flipped to successes →
false because E-a's McNemar is 0/10, p ≈ 0.002, AND ahead. F3 — phase 10 E-a (gap 8.7) → not
closed; E-b (closed) → closed. F0 — phase 10 AND (20) → testable; a fixture with 7 → not testable. F4 —
synthetic `validity.csv` with 79 % and 80 % rows → false / true. If a known-good fixture does not score as
stated, the rule is revised before Part 20 is committed.

**Decisions 2026-12-02 (spec, verbatim; binding over §3–§7):**

- **Q4 — tiered quorum.** The arm is §3.2's tier: AND first; the K-of-M re-run happens only at a step where
  AND finds no valid candidate. Rev 1's plain quorum stays in the ledger.
- **Q5 — the fallback-action comparator arm is always flown** (+2 flights, E-a and E-c, spent span
  1400000–1400149, regardless of D0's outcome; total 16 → **18** flights). Definition (from R3;
  **superseded by "Q5 rev 3" below**): **warm-start continuation.** At a step where AND finds no valid candidate and the step-0 member-mean risk
  of the warm-start candidate (candidate 0 of the last CEM iteration) is ≤ the risk threshold, fly
  `mean[0]` — the next action of the last plan every member accepted — and shift the plan
  (`mean ← [mean[1:], 0]`), so movement lasts at most `horizon` (10) consecutive fallback steps before the
  plan is used up and the action is hover again. Otherwise (risk above threshold) the unchanged hover
  fallback. Each such step still counts `fallbacks` and `fallback_reasons["no_valid_candidate"]`, plus
  `fallback_reasons["warm_start"]` (episodes.csv column `warm_start_fallbacks`). Config:
  `MPCConfig.fallback_action ∈ {"hover", "warm-start"}`, default `"hover"` (byte-identical default
  path); CLI `--fallback-action`; refused together with `valid_quorum`. No RNG is drawn by the fallback, so a
  flight is identical to AND up to its first no-valid step.
  - *Why this action.* R3 says the competing explanation is "any movement breaks the lock" (hover is
    absorbing under `mpc+subgoal`). The comparator must therefore move the drone **without** enlarging the
    valid set, so that it shares nothing with the quorum except "not hover". (a) "Best candidate by mean
    score ignoring validity" (§10's tentative wording) is rejected: the plausibility filter exists because
    implausible forecasts inflate scores (`_member_rollout` comment), so it would systematically fly the
    most hallucinated candidate and needs NaN ordering rules — a test of the filter, not of movement.
    (b) "Best among candidates valid under ≥ 1 member" is K1's candidate set — confounded with the arm.
    The warm-start plan is the most conservative movement available: it was accepted by every member one
    step earlier, and it keeps the planner's own risk check. This is a fallback *action*, distinct from the
    ledger's "keeping the warm start on fallback (cannot matter)", which keeps it only as a *candidate*.
  - *What it is not.* Not a deployable fix and not a prediction: it is read descriptively (F6).
- **F6 (descriptive comparator read, pre-registered rule; spent span; E-a + E-c sums).**
  removed_k = Σ AND T − Σ K0-selected T; removed_fb = Σ AND T − Σ FB T (AND = phase 10 `ens-a-B`,
  `ens-c-B`; K0-selected = the K0 flight with K = Ksel). Label: removed_k ≤ 0 → "inconclusive";
  removed_fb ≥ removed_k → "movement suffices"; 2·removed_fb ≤ removed_k → "favours aggregation"; else
  "inconclusive". Also reported: FB S/C/T, `fallbacks_no_valid`, `fallbacks_risk`, `best_mean_picks` (Q5 rev 3), and the paired
  McNemar FB vs AND per ensemble. If D0b drops K0, F6 reports FB vs AND only (label "fb only"). F6 never
  enters a compound verdict; a "movement suffices" read is stated next to F1/F2 as the competing explanation.
- **Scope widening.** §3.2's "only planner change" and §5's diff scope additionally allow
  `MPCConfig.fallback_action`, `planner_args --fallback-action`, the `act` warm-start branch and the
  `warm_start_fallbacks` column. §7 gains smoke 8 (`SMOKE=1` E-a with `--fallback-action warm-start`:
  `steps.csv` equals the no-flag run up to each episode's first all-zero `raw_a` step;
  `warm_start_fallbacks` ≤ `fallbacks_no_valid` per row and > 0 on at least one course).
- **Q5 rev 3 (user, 2026-12-02; plan rev 3).** Q5 form changed by user to best-by-mean-score; supersedes the
  warm-start definition. At a step where AND finds no valid candidate in any CEM round (no quorum set), fly
  the first action of the candidate with the best plain member-mean score, plausibility ignored, among the
  candidates of every round of that AND search whose forecasts and risks are finite under every member at
  every step, whose mean score is finite and whose first action is not all zero (NaN/inf masked with
  `torch.where`; never ranked). None → the unchanged hover fallback. The pick takes the place a T1 rescue
  takes: same risk check (strictly above the threshold → hover, counted `risk_above_threshold`), otherwise
  flown like a normal step and not counted as a fallback. Counter `fallback_reasons["best_mean"]` =
  steps that flew a pick (column `best_mean_picks`). Config `MPCConfig.fallback_action ∈ {"hover",
  "best-mean"}`, default `"hover"` (byte-identical); CLI `--fallback-action best-mean`; refused with
  `valid_quorum` and with a nonzero `disagreement_weight`. No RNG is drawn by the fallback, so a flight is
  identical to AND up to its first no-valid step. Scope widening and smoke 8 read `best-mean` /
  `best_mean_picks` for `warm-start` / `warm_start_fallbacks` (smoke 8: `best_mean_picks` > 0 on at least one
  course).
  - *F6 under rev 3 (rule unchanged).* The comparator now flies candidates outside the AND-valid set, so it
    no longer "moves without enlarging the valid set": it ignores plausibility entirely, and the rev 2
    objection stands as a caveat — it may fly the most hallucinated finite candidate. Its movement is
    unbounded (every lock step with a kept pick), so C2's one-`horizon`-burst caveat no longer applies.
    "Movement suffices" therefore means "flying the best finite candidate regardless of plausibility removes
    at least as many timeouts as the quorum", not that any movement would; "favours aggregation" means the
    quorum's member-validity aggregation beats ignoring validity altogether. FB's pool shares candidates
    with K1's (both include candidates some member rejects) but ranks them by all members' mean, not the
    accepting members'; F6 is read beside F1/F2 with that overlap stated. `best_mean_picks` counts flown
    picks, `quorum_rescues` found ones (C3): the two rates are not compared directly.
- **Q1–Q3:** not answered explicitly; the defaults stand (keep D0; K0 selection; no E-b).

### Part 20 outcomes (added 2026-12-03, after all flights; the text above is unchanged)

`docs/phases/11-ens-fallback/results.md`, `artifacts/score.json`.

- Gates: D0a passed ×3; D0b passed (E-a `n_any` ≥ 1 at 4089/4109); K0 → Ksel = 1 (K1 259/41/0 vs K2 258/42/0).
- All 9 fresh flights flown on 1410000–1410149 (no deadline drop; `gru-ens` pair flown); prefix check OK
  (flight-level, 1–2 episodes per pair).
- F0: held — Σ AND timeouts 13 ≥ 8.
- F1: held — Σ Ksel timeouts 0 ≤ ¼ × 13; 0 per ensemble; Σ `fallbacks_no_valid` 34 ≤ ¼ × 8468.
- F2: **failed** — gain 4 (404 vs 400) < ½ × 13; McNemar clause holds (E-a 9 / 11, E-c 13 / 6, G-E 6 / 7;
  none significant).
- F3: held — target E-c only (E-a AND already closed, gap 1.7); E-c gap 11.7 (AND) → 4.7 (Ksel), closed.
- F4: held — `n_any` ≥ 1 at E-a 0.995, G-E 0.995 of no-valid steps.
- F5 (descriptive): G-E Ksel vs `gru-B` gap −5.3, 0 against, 1 for (s0 G-E-Ksel-only / `gru-B`-only 19 / 6, p 0.015); collisions AND →
  Ksel 14 → 18, 17 → 19, 6 → 9; AND timeout courses 13 → 10 S / 3 C (12 locks by §3.5: 9 S / 3 C); rescue rates 239/248, 289/302, 359/371.
- F6 (descriptive): **inconclusive** — removed_k 15, removed_fb 14 (FB E-a 127 / 23 / 0, E-c 130 / 19 / 1).
- AND aggregation causes the locks: **true**. Relaxing aggregation removes the locks at no collision cost:
  **false** (F2). …and closes the gap: **false**.

## Part 21 — training a policy inside the GRU world model (committed 2026-12-03, before S0, D0, any smoke or any flight)

Phase 12 asks whether a PPO policy trained inside the frozen GRU world model (seed 0, calibrated) reaches a task
level faster in wall-clock than the same PPO trained in PyBullet. Arms: **P-sim** (PyBullet, SB3 PPO, 16
subprocess envs, 2M transitions per seed), **P-wm** (`DreamVecEnv`, 1024 dream envs on CUDA, same PPO settings,
budget = P-sim's median wall-clock at 2M) and **B-wm** (backprop through the dream, droppable). Seeds 0, 1, 2 per
arm, run sequentially. Spec: `docs/phases/12-dream-speed/spec.md` (rev 2, approved; header `085cb02`), whose "Decisions 2026-12-03"
are binding over §3–§7; plan: `plan.md` in the same directory (rev 2). Check set C = val 1350000–1350049 (50
courses, spent; checkpoint curves and S0 only). Fresh span 1420000–1420149 (`--layout-offset 420000`, registered
in `data/planned-ranges.json` in this commit, never flown before it): each arm's final checkpoint per seed, `mpc`
and `mpc+subgoal` with the GRU seed 0.

**Metric (spec Decisions, verbatim).**

  - **Metric = straight-line goal progress `gp`** per course: Σ over legs of (start distance to the waypoint − closest distance reached), finished legs counted in full, divided by Σ start distances; mean over courses. Validated 2026-12-03 on 177 challenge flights / 19,650 episodes (`_scripts/p12/metric_compute.py`, `metric_validation.py`): hover 0.000, success exactly 1.000, Spearman vs success 0.985, observation-only PPO 0.17–0.23 vs plain MPC 0.43–0.46 on 1350000–1350049 (gap 4.3 SE at n=50). Route progress rejected (hover 0.047, weakest separation, prior seed z was a wander-credit artefact).

**Predictions (spec §4 with the Decisions 2026-12-03 substitutions; un-substituted lines verbatim):**

- **P0 (S0).** S0: P-sim challenge+subgoal at ~400k transitions, seed 0, flown on C = val 1350000–1350049,
  reaches `gp` ≥ 0.35. If it does not, the task falls back to sparse observation-only (T then capped at 0.92 `gp`).
- **P1.** `DreamVecEnv` env-step throughput is ≥ 200× PyBullet's 16-subprocess throughput, measured by the §3.4
  method (env-step-only transitions/s over 1,000 steps after a 50-step warm-up, random actions; PyBullet 16
  subprocesses, `DreamVecEnv` N=1024 with `torch.cuda.synchronize()`).
- **P2.** P-wm crosses T in ≤ 1/3 of P-sim's wall-clock to crossing (median over 3 seeds; a "> budget" seed
  counts as budget). It is falsified if the ratio is > 1/3, or if ≥ 2 P-wm seeds are "> budget".
  - **T is in `gp`:** T = 0.8 × median over P-sim seeds of the mean of each seed's last 3 checkpoints' `gp`,
    where a run's checkpoints are its wall-clock grid checkpoints (`ckpt-t*`) plus `ckpt-final`, ordered by
    `wall_seconds` (the per-200k `ckpt-n*` are not used). If T < 0.35, P2 and P7 are "not applicable". Under the
    sparse fallback, T is capped at 0.92.
  - **Crossing:** the first of two consecutive checkpoints of that curve with `gp` ≥ T, at its grid minute
    (`ckpt-final` sits at `wall_seconds`/60 and can only be the second of the pair). A P-wm/B-wm seed that never
    crosses counts as the budget; a P-sim seed that never crosses counts as its `ckpt-final` minute. Every such
    seed is censored: `score12.py` writes `censored: true` for it and results.md reports its time as "≥ N min" (a
    lower bound, never a measured crossing), and states beside every ratio how many seeds of each arm are
    censored. Primary minutes include setup time (interpreter, data, StartWindows); crossings with setup excluded
    are reported beside them. Seeds are compared paired on the same courses; env return is a secondary curve.
- **P3** (applies only if P-sim's fresh mean is ≥ 30/150). P-wm's fresh mean success is ≥ P-sim's mean − 15. Success here is the headline course success on
  the fresh 150 (1420000–1420149).
- **P4.** P-wm's fresh mean collisions are ≥ P-sim's (model exploitation).
- **P5.** PPO updates take ≥ 50% of P-wm's training wall-clock. The dream speed-up is then bounded by update
  cost, not the env. Measured from each P-wm run's `training.json` (env-time / update-time split).
- **P6.** The implausible-exit rate is ≤ 5% of P-wm episodes in the final rollout. Measured from the last `rollouts.csv` row.
- **P7 (B-wm, if run).** B-wm crosses T with ≥ 10× fewer imagined transitions than P-wm (median).

**Accounting.** Dream arms' simulator transitions are reported marginal 0 and total 460,564 + 1528.98 s + calibration.
Spec Decisions, verbatim:

- **Q4 accounting:** dream-arm simulator transitions reported both ways (marginal 0; total 460,564 + world-model training/calibration time).

**Disclosed `gp` limits (spec Decisions, verbatim).**

  - Limits disclosed: `gp` not yet shown to rise with training (no intermediate checkpoints existed); a fly-straight-and-crash policy scores ≈ 0.2; 0.35 calibrated on non-subgoal flights.

**Drop order (plan, verbatim).**

- **Pre-committed drop order** (use when the machine-time budget of about 11 h, or the user's deadline, is at
  risk; each step is recorded under Deviations):
  1. **B-wm**: T15 runs, its flights in T16/T17, and P7 (reported "not run"). If T8 fails twice (second
     failure taken over by Claude and failing again), B-wm is dropped at that point.
  2. P-sim per-200k (`ckpt-n*`) curve flights in T16 (grid and final flights are kept).
  3. The fresh `mpc` (controller A) flight in T17 (the `mpc+subgoal` flight is kept).
  - Anything else: stop and ask the user.

## Part 22 — frozen-GRU training speed, phase 13 salvage (committed 2026-12-04, before any fresh flight)

Source: `docs/phases/13-frozen-gru-speed/spec.md` rev 2 (approved 2026-12-04), §4, §3.3 and §3.2, verbatim.

### Predictions (spec §4)
P0–P7 (Part 21) stand.
- **P8 (selection generalises, B-wm).** The median over the 3 B-wm seeds of (fresh gp of `sel` − C gp of `sel`) is
  ≥ −0.10. It is falsified if < −0.10. B-wm's peak is narrow, so this is a real test. For P-sim and P-wm the same
  quantity is reported, not judged.
- **P9 (planning beats a policy trained in the same model).** gru-B fresh success > the B-wm `sel` arm-mean fresh
  success (per-course mean over seeds), by the paired comparison. It is falsified if the paired mean difference
  (gru-B − B-wm `sel`) is ≤ 0.
- **P10 (model exploitation persists at the best checkpoint).** The B-wm `sel` arm-mean fresh collision rate ≥ the
  P-sim `sel` arm-mean fresh collision rate. It is falsified if it is lower.

### Amendment A: checkpoint selection on C (spec §3.3)
- **Why:** a final-checkpoint rule reports B-wm at its collapsed point. This rule is added after the C results were
  seen, so the selection is fixed **now** and committed with Part 22, before any fresh flight.
- **Rule:**
  - Over `score12.py`'s curve (`ckpt-t*` + `ckpt-final`; `ckpt-n*` excluded), pick the maximum C gp.
  - Ties go to the smallest `wall_seconds`, then the smallest grid label.
  - The rule is the same for every arm.
- **Selected checkpoints:**

  | Run | sel | Fresh flight |
  |---|---|---|
  | psim-s0 | t015 (C 0.989) | `fresh/psim-s0-sel` |
  | psim-s1 | final | reuses the final |
  | psim-s2 | final | reuses the final |
  | pwm-s0 | t010 | `fresh/pwm-s0-sel` |
  | pwm-s1 | t007 | `fresh/pwm-s1-sel` |
  | pwm-s2 | t010 | `fresh/pwm-s2-sel` |
  | bwm-s0 | t003 (0.806) | `fresh/bwm-s0-sel` |
  | bwm-s1 | t010 (0.877) | `fresh/bwm-s1-sel` |
  | bwm-s2 | t003 (0.833) | `fresh/bwm-s2-sel` |

  The plan's first task recomputes this table with the tested `select_checkpoint` and must reproduce it exactly.
  Any mismatch stops the phase for the user.
- **Reporting:** `sel` results sit beside the pre-registered finals, never in place of them. P3 and P4 stay on
  finals. The C gp of `sel` is optimistic, because C did the selecting; its fresh score is not.
- **Time to near-best (descriptive):** per run, the first curve point by `wall_seconds` whose C gp is within one
  course-level SE of the run's maximum. This avoids the plateau argmax noise of the raw `sel` time. Both marginal
  and total accounting are given.

### P7 reporting rule (spec §3.2)
**Reporting P7 (user, 2026-12-04).** T = 0.8 × median(0.960, 0.945, 0.982) = 0.768, and all three P-wm seeds are
censored (P-wm max 0.753). P7's condition (a P-wm crossing to compare against) therefore never arises. P7 is
reported as **"not testable (no P-wm seed reached the target)"**, with the literal output of
`phase12_rules.p7` (`holds: False`) printed beside it. The rule is not edited.

Verdicts are computed by `scripts/phase13_select.py::p8/p9/p10` (T1 commit 8eaa8e2d207f326382fc18e04adeac1af5b7e25a) on `docs/phases/13-frozen-gru-speed/selection.json`.


### Part 21 outcomes (added 2026-12-04, after all flights; the text above is unchanged)

`docs/phases/13-frozen-gru-speed/results.md`, `score12.json` (pinned `score12.py`, hashes equal spec 13 §2).
Measured in phase 13 (phase 12 T17/T18); fresh span 1420000–1420149.

- P0: held — S0 gp 0.553 ≥ 5/25.
- P1: **failed** — 175,997 / 1,969 transitions/s = 89.4× < 200×.
- P2: **failed** — ratio 2.775 > 1/3; all 3 P-wm seeds > budget (27.75 min); P-sim crossed at 7 / 10 / 10 min.
- P3: **failed** — P-wm fresh mean success 51.7 vs P-sim 140 − 15 (applies: P-sim ≥ 30/150).
- P4: held — P-wm fresh mean collisions 78.3 ≥ P-sim 6.7.
- P5: held — median update share 0.820 ≥ 0.5.
- P6: **failed** — median implausible-exit rate 0.091 > 0.05.
- P7: **not testable (no P-wm seed reached the target)**; literal `p7`: bwm 10,510,336 imagined, pwm null, holds False.
- Training a policy inside the frozen GRU is faster than PyBullet once the GRU's cost is counted: **false** (B-wm crosses at 3 min marginal on 2/3 seeds, ≈ 110 min total with 107 min of GRU training + data collection).

### Part 22 outcomes (added 2026-12-04, after all flights; the text above is unchanged)

`docs/phases/13-frozen-gru-speed/results.md`, `score13.json` (`scripts/phase13_score.py`); 7 `-sel` flights after `score12.json` was committed (e2b82a8).

- P8: held — median (fresh − C) gp of B-wm `sel` −0.017 (+0.009 / −0.036 / −0.017) ≥ −0.10; reported: P-sim −0.013, P-wm −0.061.
- P9: held — gru-B − B-wm `sel` fresh success, paired, +0.178 (SE 0.038; 74 / 19 / 57) > 0.
- P10: held — B-wm `sel` collision rate 0.109 ≥ P-sim `sel` 0.033.
- D1 (report-only): **weakened** for B-wm (final > sel 3/3, whole-curve rho +0.06 / +0.23 / −0.18) and P-wm; P-wm drifts as far (10.7–13.3) without collapsing.

