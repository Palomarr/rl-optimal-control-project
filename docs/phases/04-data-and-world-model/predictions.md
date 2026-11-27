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

  Result:

- **P2** Fitted `b` is negative for all three phase 02 mixed seeds (the weight of 20 inflates the logits).

  Reading: `collision_b` of each of the three calibrated checkpoints `mixed-200k/seed<s>/world.pt`.

  Result:

- **P3** `mixed-400k` is within 0.02 of `mixed-200k` or better on 10-step LiDAR skill on both v2 validation sets.

  Reading: seed-mean `skill` (horizon 10, `1 − lidar_rmse / persistence_lidar_rmse`) of the
  `world_v2_table.py` table on `val-sparse-v2` and on `val-challenge-v2`.

  Result:

- **P4** `mixed+mpc` has a lower calibrated Brier on `val-mpc` than `mixed-400k`, by more than the seed range.

  Reading: the table's `brier` column (calibrated one-step Brier over all transitions of the two `val-mpc`
  directories, seed mean, minimum and maximum). "By more than the seed range" is not defined in the spec
  or the plan; the reading fixed here, before any run (chosen at T8, not yet confirmed by the user): the
  seed-mean Brier of `mixed-400k` minus that of `mixed+mpc` is larger than the larger of the two configs'
  seed ranges (maximum − minimum over the three seeds).

  Result:

- **P5** No new-data config loses more than 0.03 of 10-step LiDAR skill against `mixed-400k` on either v2 set.

  Reading: seed-mean `skill` of `mixed+collision`, `mixed+mpc` and `mixed+collision+mpc` against
  `mixed-400k`, on each of the two v2 validation sets.

  Result:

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

