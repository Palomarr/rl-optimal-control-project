# Phase 07 — why the transformer world models flew worse: spec (rev 2, 2026-12-01)

Rev 2 folds in the adversarial review; §9 is the review log. In summary:

- `--rollout-burn` keeps today's clamping by default.
- Stage O replays the arm B route subgoal, adds collision-end anchors, scores the position variant on
  the trained positions, and stratifies by history length.
- T-r and T-c are disclosed as two-change and calibration-wide fixes, with all calibration on one data
  set.
- Attribution is softened, and the GRU comparisons and ρ are descriptive.

**Scope decisions that are the user's** (drafted as below; unchanged by the review): tuning (cause a) is
set aside; the fixes are tested on `tf-small` only.

Branch `yikai-transformer-diagnosis`, cut from local main `b936843`. Nothing is pushed in this phase
without asking; `origin` is never touched.

## 1. Question

Phase 06 found that two untuned transformer world models flew worse than the GRU in arm B
(`mpc+subgoal`). `tf-small` was worse at every seed (36/25/55 against 58/65/68 of 75), and `tf-large` was
bad at one seed (19/57/64). Their open-loop validation loss was within 4 % of the GRU's. Phase 06 named
four untested causes. This phase tests the ones that cost no tuning:

- **(b) Rollout regime.** The training rollout loss feeds the model its own predictions at window
  positions 5–9. The planner feeds them at positions 22–31, after a 22-token trimmed history.
- **(c) Calibration regime.** The collision head is Platt-calibrated on teacher-forced one-step logits
  from a sliding 32-token window. The planner reads collision logits on imagined steps 1–10.
- **(d) Short context.** The transformer's history is a sliding window of the last 32 tokens
  (`TransformerWorldModel.step`). When a plan starts, `expand_hidden` trims that window to 22 tokens only
  if it holds more than 22. So the planner sees h = min(history, 22) real tokens, while the GRU carries
  the whole goal segment. This cause was named in phase 06 spec §6, not in results §8.
- **(f) Route-subgoal input shift.** In arm B, `RouteSubgoalMPC` (`dreamnav/route_subgoals.py`, `act`
  and `update`) overwrites observation channels 41:44 with a moving look-ahead subgoal. It does so both
  in what the planner sees and in the history it stores. Every model was trained on the true waypoint
  vector, so arm B flies on an input distribution no model trained on. This is a new candidate, found in
  review. It can only be measured here (stage O replays it), not fixed.
- **(e) Seed luck against a bad model.** Is `tf-large` seed 0 (19 of 75) visibly worse on some offline
  measure, or is it indistinguishable offline?

Cause **(a) no tuning** is set aside (§2.6), for a reason that comes from the evidence: validation loss
did not predict flight, so a tuning search has nothing to select on until this phase finds an offline
measure that does.

The phase is diagnostic. It first runs offline measurements on the nine existing checkpoints (no flights,
no training). It then runs two fixes that need no tuning, one for (b) and one for (c), on `tf-small` only.
Each fix flies once per seed, alongside a shared baseline, on one fresh set of courses.

## 2. Evidence (opened this session)

| # | Fact | Source |
|---|------|--------|
| E1 | Arm B successes of 75: GRU 58/65/68, `tf-small` 36/25/55, `tf-large` 19/57/64. `tf-small` is "worse" by the pre-registered rule. | `docs/phases/06-transformer-world-model/results.md` §1, §6 |
| E2 | `best_val_loss` ratio transformer/GRU is 0.987–1.026, so validation loss did not predict flight. GRU 0.366 and `tf-large` seed 0 0.371 flew 58 and 19. | results §3, §8 |
| E3 | The rollout loss burns in on `min(5, T-1)` real steps, then steps `min(rollout_steps, T-burn)` imagined steps under grad. This clamping is why the tests' length-8 windows train with the defaults. Weight 0.2, divided by the step count even where steps are masked. The rollout term is also in the **validation** loss that drives early stopping. **No collision term on imagined steps.** | `dreamnav/train.py` `batch_loss`, `train_world` validation loop; `tests/test_lead_training.py`, `test_train_sources.py`, `test_transformer_training.py` (`length=8`) |
| E4 | `expand_hidden` trims to the last `context - steps` tokens (22) **only when the window holds more**, recomputing from position 0. Imagined steps then sit at positions h…h+9 with h = min(history, 22). The history itself is a sliding 32-token window. | `dreamnav/model.py` `TransformerWorldModel.expand_hidden`, `step` |
| E5 | The planner calls `expand_hidden(hidden, n, horizon)`, then `step` for each of the `horizon` steps. Each step's risk `collision_probability(logits, a, b)` enters the CEM score twice: as `- collision_weight * risk`, and through the survival product `(1 - risk)`. The fallback threshold reads `risks[winner, 0]`. | `dreamnav/planner.py` `_member_rollout`, `act` |
| E5b | Arm B substitutes obs[41:44] with `subgoal(path, waypoint, position, arc) - position`, in `act` and in the stored history (`update`). Logged validation episodes store the true waypoint vector, plus `positions` and `goals`. Challenge layouts regenerate their `paths` on `reset`. | `dreamnav/route_subgoals.py`; `dreamnav/data.py` (`positions`, `goals`); `dreamnav/env.py` `reset` |
| E5c | Collision ends the episode (`terminated = collision or success`), so a collision label is only ever on a segment's last step. | `dreamnav/env.py` `step` |
| E5d | Training windows start every `length // 2` = 16 steps and are cut at the segment end, so windows shorter than 32 occur. | `dreamnav/data.py` `EpisodeWindows` |
| E6 | Calibration is `one_step_logits`: teacher-forced, 128-step chunks with carried hidden state. For the transformer that is the sliding 32-token step loop. Platt fit on all four validation sets: 60,322 transitions, **282 positives**. | `dreamnav/calibrate.py`; `runs/phase06/world/*/seed*/calibrate.log` |
| E7 | Transformer calibrated thresholds range 0.177–0.287 across the six checkpoints (`collision_a` 0.63–0.86). | the six `calibrate.log` files |
| E8 | Arm B fallbacks are mostly `no_valid_candidate` (non-finite or implausible forecast). Examples (no_valid/risk): GRU s0 472/0, `tf-small` s2 1700/0, `tf-large` s0 310/6. Risk fallbacks per seed are small but nonzero, and higher for the transformers: GRU 0/1/1, `tf-small` 9/5/0, `tf-large` 6/5/4. Transformer arm B failures are almost all collisions. | `runs/phase06/*-B/episodes.csv` (`fallbacks_no_valid`, `fallbacks_risk`); results §5 |
| E9 | `evaluate_world` rolls out 20 steps from a sliding window of up to 32 tokens. That is **not** the planner's trimmed regime, so its numbers do not describe the computation that flies. | `dreamnav/evaluate.py` `evaluate_world`; results §8 |
| E10 | Training times (one thread each, six in parallel): `tf-small` 571–729 s, `tf-large` 1161–1472 s. Arm B flights: GRU about 3.5 min, `tf-small` about 5–7 min, `tf-large` about 10–13 min (folder times). | results §3; `runs/phase06/` mtimes |
| E11 | Span 1370000–1370074 is unused, on four checks. (1) `layout_seed_start` over every `runs/**/summary.json` takes the values 1350000, 1360000, 2000000 and 2450000, nothing in 137xxxx. (2) Every `--layout-offset` in `_scripts/` is 350000, 360000, 450000, 900500 or 950000. (3) `data/planned-ranges.json` has no row at or above 1370000. (4) Every 137xxxx string under `docs/` is a float in a JSON artifact. Two doc gaps for the plan's range task: `planned-ranges.json` omits the 1340000–1340049 probe span that `seed-ranges.md` lists, and `seed-ranges.md` still says 1950000 "none run so far" although the phase 06 goldens used it. | `runs/**/summary.json`; `_scripts/**`; `seed-ranges.md`; `data/planned-ranges.json` |
| E12 | Arm A floor is 1–12 of 75 for every model, so arm A cannot separate models. | results §8 |

## 3. Scope

### 3.1 Fixed set-up (unchanged from phase 06 unless named)

Data, validation sets, optimiser, patience 8, sequence length 32, batch 64, `lead_steps` 5, `MPCConfig`
defaults (horizon 10, 128 candidates, 16 elites, 4 iterations), `--stop-table
runs/phase05/stopping-table.json --step-log`, CPU, one thread per run, WSL Ubuntu. All of these come from
phase 06 spec §2.1.

Checkpoints:
- GRU `runs/world-v2-matrix/mixed+mpc-lead5/seed{0,1,2}/world-cal.pt`
- `tf-small` and `tf-large` `runs/phase06/world/<size>/seed{0,1,2}/world-cal.pt`

None of these checkpoints is changed.

### 3.2 Stage O — offline diagnostics (all nine checkpoints, no flight, no training)

A new script, `scripts/planner_regime_eval.py`, reproduces the planner's world-model computation on
logged validation episodes. For each anchor step t inside a goal segment:

1. Build the history the planner would hold by feeding every real (observation, action) pair since the
   segment start through `CEMPlanner.observe_transition`'s own model calls. For the transformer this
   gives the sliding 32-token window. A test pins the replayed hidden state equal to a real
   `observe_transition` sequence.
2. Call `model.expand_hidden(hidden, 1, 10)`. It trims to 22 tokens only when the window holds more.
3. Roll out up to 10 steps with the **logged** actions, using `step` exactly as `_member_rollout` does.
4. At each k, record:
   - normalised state MSE and lidar MSE against the logged next observations;
   - the calibrated collision probability and its label, the logged collision at t+k−1;
   - whether the forecast fails the planner's plausibility filter.

The plausibility filter is the expression copied from `_member_rollout`, and a test pins it equal to the
planner's.

**Two input modes, both reported** (cause f):

- `waypoint`: the observations as logged, with the true waypoint vector.
- `subgoal`: obs[41:44] is replaced, in the history and in the rollout's starting observation, by
  `subgoal(path, waypoint, position, arc) - position`, as `RouteSubgoalMPC` does in arm B. The inputs
  come from the episode's logged `positions` and `goals` and from the `paths` of the layout regenerated
  on `reset`, with the arc carried from the segment start. The forecast targets keep the logged
  waypoint vector, as `observe_transition` sees it in flight. Before use, a check confirms that every
  regenerated layout's `goals` equal the logged `goals`. If any episode fails the check, the whole
  `subgoal` mode is dropped, and that is disclosed as a narrowing (§3.5).

`subgoal` is the mode that matches arm B and is the primary one. `waypoint` is the comparison that shows
whether the substitution matters.

**Data:** `data/val-challenge-v2` and `data/val-mpc-challenge`, the challenge validation sets. These
were already used for early stopping and calibration (disclosed in §3.5). Calibration fits in O4 and T-c
use the same two sets (§3.3).

**Anchors**, fixed and identical for every model:

- **regular:** every 5th step of every segment with at least 10 steps left;
- **collision-end:** every step t in [end−10, end−1] of each segment that ends in a collision. Rollouts
  are scored only for k ≤ end − t, so the collision label falls at k = end − t.

A regular anchor that is also a collision-end anchor is counted once. Positives are reported per k,
since collisions only end segments (E5c). Without the collision-end rule, every positive would sit at
k = 10.

**Stratified** by h (the real tokens at the rollout start): h ≤ 22 against h > 22. The h distribution
of arm B flights is taken from the phase 06 `steps.csv` (step index within each goal segment), so the
strata can be weighted the way flight weights them.

Measurements:

- **O1, rollout skill by step.** Mean state and lidar MSE at each k, and the mean over k = 1…10 on
  regular anchors (the **primary offline metric**, "rollout MSE"). Collision NLL and Brier per k and
  pooled, over all anchors, with positive counts. The implausible-forecast rate.
- **O2, position variant (cause b).** Transformers only. An inference-only option keeps 5 real tokens,
  so imagined steps k = 1…5 sit at positions 5–9, which are exactly the positions the training rollout
  used. It is scored on **k = 1…5**, against the 22-token default on the same k. A context control
  separates context loss from the position effect: the same comparison at k = 1, where both settings
  feed one real-input step. This option is an argument to the evaluation script; `expand_hidden` is
  untouched.
- **O3, truncated GRU (cause d).** O1 for the GRU with history limited to the last 22 real tokens.
  It is reported for h > 22 anchors, the only ones where truncation changes anything.
- **O4, calibration regime (cause c).** For every checkpoint, fit Platt (`fit_platt`, unchanged) on
  the pooled imagined-step logits and labels from O1, in `subgoal` mode. Report:
  - the fitted (a, b) and threshold, set against a teacher-forced refit on the same two sets;
  - imagined-step NLL under each calibration.

  This fit is in-sample on the validation data; the out-of-sample check is the flight in §3.4.
- **O5, does any offline measure track flight (cause e).** Spearman rank correlation, over the nine
  checkpoints, between each O1 metric and the phase 06 arm B successes on 1360000–1360074. It is
  computed for O1 rollout MSE, collision NLL and implausible rate, and for `best_val_loss` as the
  control known to fail. With n = 9 and seed confounded with architecture, ρ is **descriptive only**.

### 3.3 Stage T — the two fixes (`tf-small` only, three seeds)

- **T-r, matched rollout regime (cause b).** New flag `train-world --rollout-burn N`.
  - When the flag is **not given**, `batch_loss` keeps today's clamping exactly: burn `min(5, T-1)`,
    steps `min(rollout_steps, T-burn)`. So defaults with `length=8` still train, a test pins that, and the
    GRU golden training stays bit-identical.
  - When it **is given**, `burn + rollout_steps > sequence length` is rejected.
  - `tf-small` is retrained with `--rollout-burn 22 --rollout-steps 10`, so imagined steps sit at
    positions 22–31 as in the planner when h > 22. Burn 22 plus 10 is exactly the 32-step sequence, so no
    window slides.
  - Everything else is the phase 06 recipe, calibrated with the teacher regime on the same data as the
    others.

  **Disclosed:** T-r changes two things at once (burn 5→22, steps 5→10, to match the planner's horizon).
  The rollout term is part of the validation loss, so the early-stopping objective changes too, and
  T-r's `best_val_loss` is not comparable with phase 06. Windows shorter than 23 steps (E5d) get burn
  clamped to `T-1` and at most one imagined step. Masked steps still count in the divisor. A null T-r
  therefore reads "(b) not shown", never "(b) ruled out".
- **T-c, planner-regime calibration (cause c).** New flag `calibrate --regime {teacher,planner}`,
  default `teacher`, which leaves today's behaviour and file contents unchanged. With `planner`, the
  Platt fit uses the O4 imagined-step logits from the two challenge validation sets in `subgoal` mode.
  Applied to the existing `tf-small` seeds 0–2 (no retraining). The output goes to `world-pcal.pt`.
  Calibration acts on flight through every step's risk in the CEM score and survival product (E5), not
  only through the fallback threshold. The comparison flight `tf-small` keeps its phase 06 `world-cal.pt`
  (all four validation sets), unchanged. The difference in data is part of what T-c changes, and it is
  disclosed.

Both fixes change one thing each and are not combined.

### 3.4 Flights (arm B only, one fresh span, one at a time)

New challenge validation span **1370000–1370074** (75 courses), flown with `evaluate --scenario
challenge --split val --layout-offset 370000 --episodes 75 --seed 0 --controllers mpc+subgoal`.
Before any training or flight, the span is registered:

- in `data/planned-ranges.json` and `seed-ranges.md` (CRLF);
- with `tests/test_phase07_ranges.py`, modelled on `tests/test_phase06_ranges.py`;
- with a clean `scripts/check_ranges.py data --retired data/flights`.

Before registration, a span smoke confirms that all 75 ids generate with a route.

| Arm | Checkpoints | Flights |
|---|---|---|
| `gru` (shared baseline) | GRU seeds 0/1/2, unchanged | 3 |
| `tf-small` (as phase 06) | `tf-small` seeds 0/1/2 `world-cal.pt`, unchanged | 3 |
| `tf-small-r22` | T-r seeds 0/1/2 | 3 |
| `tf-small-pcal` | T-c seeds 0/1/2 | 3 |

That makes 12 flights, all on the same 75 ids, driven by `_scripts/p07/fly.sh` (outside the repo). The
script has the same refusals as phase 06's `fly.sh`: output exists, `dreamnav` or `scripts` dirty,
predictions commit not an ancestor. It also has the same post-flight assertions, with
`layout_seed_start == 1370000`. `tf-small` is reflown so that the fixes are compared against the
original on the same courses. The phase 06 numbers on 1360000 are not reused for the paired tests.

Droppable, in this order:
1. `tf-small-pcal` flights, but only if O4 shows no calibration shift (rule in §4).
2. `tf-small-r22` seed 2.

The plan's range task also fixes the two doc gaps named in E11.

### 3.5 Disclosed narrowings

- **(User decision.)** Fixes are tested on `tf-small` only. It is the size with the "worse" verdict, the
  faster one to train, and the one with latency headroom (p95 33 ms against `tf-large` 77 ms).
  `tf-large` takes part in stage O only.
- If the regenerated-goals check fails for any episode, `subgoal` mode is dropped. Stage O then sees the
  logged waypoint vector, not the arm B input, and cause (f) is reported as "not measured".
- Cause (f) is measured, never fixed. No arm trains on subgoal-substituted inputs.
- T-r changes burn and step count together and changes the early-stopping objective (§3.3).
- T-c changes the calibration data set as well as the regime (§3.3).
- Stage O uses the validation sets that already chose the epoch and fitted the calibration. Its numbers
  rank models and regimes; they are not out-of-sample skill estimates.
- O1 uses logged actions, not the planner's CEM candidates. It measures the forecast along flown paths,
  not along the candidates the planner rejects.
- Collision labels are sparse: 282 positive transitions over all four validation sets, and fewer over
  the two challenge sets used in O1. Each collision appears at up to 10 values of k through the
  collision-end anchors, so pooled collision numbers are not independent events. O4's fit, and any
  collision metric, carry that noise; counts of distinct collisions and of labels per k are reported
  with every collision number.
- Three seeds per arm again: enough to see a consistent shift, not to estimate seed spread.
- The fix for (b) is the matched regime, not a search over burn and step counts.

### 3.6 Set-aside ledger (not in this phase)

- **(User decision.) Any tuning** (cause a): learning rate, warm-up, dropout, size, context length. This is a candidate
  next phase if O5 finds an offline metric that tracks flight. Without such a metric, a search would be
  selected on flights alone, which is too costly.
- Matched-regime training or planner-regime calibration for the GRU. These would show whether the fixes
  are transformer-specific. That is a follow-up, not the question here.
- A collision term on imagined steps in the rollout loss. E3 shows there is none for either model; adding
  one changes the recipe for both models.
- `tf-large` retraining or flights; arm A; arm C (veto); sparse courses; ensembles; longer horizons.
- The phase 05 fresh-course A/B replication. The three GRU arm B flights here are the baseline, not a
  new claim.
- New figures: the report is at 5 of 5; results are tables.

## 4. Pre-registered predictions (`predictions.md` part 16, committed before stage O runs)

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

## 5. Acceptance and gates

- Full test suite green after the last code change: baseline 513 passed, plus new tests. No existing
  test is edited except to add cases.
- Defaults are unchanged:
  - `--rollout-burn` default reproduces the phase 06 golden training bit-identically
    (`_scripts/p06/golden_train.sh`, `check_golden.sh`);
  - `calibrate` without `--regime` gives an identical `world-cal.pt` for one GRU and one `tf-small`
    seed;
  - the five-course GRU golden flight on 1950000–1950004 is identical before and after, latency excluded.
- `planner_regime_eval.py` tests:
  - at k = 1…10 its rollout equals `CEMPlanner._member_rollout`'s `model.step` outputs for the same
    history and actions (n = 1), to 1e-5;
  - its plausibility mask equals the planner's;
  - the anchor set is identical across models;
  - the O2 keep-5 option equals the reference window function on the explicit 5-plus-imagined window
    (`tests/reference_transformer.py` `reference_window_output`).
- `--regime planner` tests: refuses an already calibrated input; a known-good fixture gives a positive
  slope; a known-bad fixture (constant logits) is refused or flagged.
- `--rollout-burn` tests:
  - without the flag, training with `length=8` and default `rollout_steps` still runs, and `batch_loss`
    is unchanged (clamped);
  - with the flag, `burn + steps > length` is rejected;
  - at burn 22, steps 10, the imagined positions are 22–31, checked against the reference function.
- Stage O history replay equals a real `CEMPlanner.observe_transition` sequence (same hidden, both
  architectures). `subgoal` mode equals `RouteSubgoalMPC`'s substitution on a regenerated course.
- No reserved test course is used. `python tools/port-guard.py` is not affected (no ports).

## 6. Compute and time

- Stage O: nine checkpoints, two input modes, plus O2 (six transformers) and O3 (three GRUs). For each
  anchor, the history replay plus a rollout of at most 10 steps. Expected about 1–2 hours in total. If one model projects past an hour,
  the anchor stride is raised for all models alike.
- T-r: three `tf-small` trainings in parallel. Phase 06 took 571–729 s; burn 22 plus 10 cached rollout
  steps is a guess of up to 2×, about 25 min wall. Smoke 4 records the real epoch time before the three
  runs start.
- T-c: three planner-regime calibrations, minutes each.
- Flights: 3 GRU at about 3.5 min, 9 `tf-small`-family at about 5–7 min, so about 1–1.5 h in total.
- Total compute is roughly 4 hours; the phase is dominated by implementation and review.

## 7. Live-smoke checklist (real WSL runs, never mocked)

1. Span 1370000–1370074 generates 75 challenge layouts with a route.
2. GRU golden training and golden flight are identical before the first code commit and at the branch
   head.
3. `planner_regime_eval.py` on GRU seed 0 and `tf-small` seed 0, both modes: finishes; prints anchor
   count, positives per k and per-k metrics; equal anchor ids across the two; the regenerated-goals
   check passes (or `subgoal` mode is dropped and recorded).
4. One-epoch `train-world --architecture transformer --rollout-burn 22 --rollout-steps 10` on real
   data: finishes, epoch time recorded, projected full run recorded. Stop and ask if the projection is
   above 1 hour per run.
5. `calibrate --regime planner` on `tf-small` seed 0 writes `world-pcal.pt` with a positive slope.
6. One five-course arm B flight with `tf-small-r22` seed 0 on 1950000–1950004: finishes, outputs
   complete.
7. The 12 (or fewer, per §3.4) flights; every `summary.json` present; course ids identical across
   flights.

## 8. Risks and open points

- **Q9 may fail for a reason other than (b).** Burn 22 trains the rollout on fewer windows' early
  positions, and the imagined-step loss still has weight 0.2. A null T-r says "this fix did not help",
  not "(b) is not a cause". O2 is the second, independent look at (b).
- **O1 versus planner.** Logged actions come from a different policy than CEM candidates. If O5 finds no
  tracking metric, that may be the reason; it is stated with the result.
- **Collision sparsity** may make O4 and collision NLL too noisy to read. Counts are reported, and Q5 is
  allowed to fail on noise.
- **Small samples in O5.** Nine checkpoints, with three architectures confounded with seed. ρ is
  descriptive, not a significance claim.

## 9. Review log (rev 1 → rev 2)

Each finding was checked against the code or files before it was folded.

| # | Finding | Checked | Folded |
|---|---------|---------|--------|
| 1 | `--rollout-burn` rejection breaks the defaults with `length=8` tests | Confirmed: `SMALL = dict(..., length=8)` in the three test files; `batch_loss` clamps burn and steps | §3.3 T-r: the rejection applies only when the flag is given; default clamping kept; test added (§5) |
| 2 | Arm B substitutes obs[41:44] with a moving subgoal; stage O sees a different input | Confirmed in `route_subgoals.py` `act` and `update`. Replay is feasible: episodes store `positions` and `goals`; challenge `reset` regenerates `paths`; `subgoal` is deterministic given the carried arc | New cause (f). Stage O runs `subgoal` (primary) and `waypoint` modes, with a regenerated-goals check that falls back to a disclosed narrowing; Q6b; test in §5 |
| 3 | Rev 1 anchors put every collision positive at k = 10 | Confirmed: collision terminates (`env.py` `step`); rev 1 anchors needed at least 10 steps left | Collision-end anchors, k ≤ end−t, de-duplication, positives per k and distinct collisions reported (§3.2, §3.5) |
| 4 | Q3 scored k = 6…10, positions 10–14, which training never used | Confirmed: keep-5 puts k = 1…5 at positions 5–9 | Q3 scored on k = 1…5 with a k = 1 context control (§3.2 O2, §4 Q3) |
| 5 | T-r changes two things; validation loss includes the rollout term; short windows; masked divisor | Confirmed in `train_world`'s validation loop, `EpisodeWindows` (stride `length // 2`) and the `/ max(count, 1)` divisor. Windows of 22 steps or fewer are clamped, not dropped. | Kept burn 22 / steps 10; all of it disclosed (§3.3, §3.5); null reads "not shown" |
| 6 | Trim happens only when the history exceeds 22 | Confirmed (`expand_hidden`, `if tokens.shape[1] > keep`). The 67 % / 43 % shares were not re-measured here; stage O measures them | E4 and §1(d) corrected; O1–O3 stratified by h; arm B h distribution from phase 06 `steps.csv` |
| 7 | Calibration enters the CEM score, not only the fallback | Confirmed: `- collision_weight * risk` and `survival *= (1 - risk)` in `_member_rollout` | Q10 reasoning restated; drop rule based on Δ(a, b) and imagined-step NLL |
| 8 | O4 and T-c used different data | Confirmed (rev 1: O4 on two challenge sets, T-c on all four) | Both now use the two challenge sets in `subgoal` mode; the teacher-forced comparison is refit on the same sets; the data change against the flown `world-cal.pt` is disclosed |
| 9 | Q7's 3–17 range is already contradicted by history | Phase 06 GRU seed 0 had 17 failures, on the edge. The earlier 57/75 cited by the reviewer was not re-opened here | Q7 widened to 3–22 and demoted to a sanity check |
| 10 | Weak attribution; Q2 not specific to (b); McNemar multiplicity | Agreed on reading | (d), (e), (f) are "consistent with"; Q2 descriptive; only Q9 and Q10 confirmatory; GRU comparisons descriptive |
| 11 | O5 uses 1360000 counts only; n = 9 | Agreed | ρ labelled descriptive; source span named |
| 12 | E11 freshness evidence; two doc gaps | Confirmed: `layout_seed_start` scan gives {1350000, 1360000, 2000000, 2450000}; `_scripts` offsets are {350000, 360000, 450000, 900500, 950000}; `planned-ranges.json` lacks 1340000–1340049; `seed-ranges.md` 1950000 row stale | E11 rewritten; the doc fixes are assigned to the range task |
| 13 | §7.4 stop threshold of 3 h inconsistent with the estimate | Agreed | Stop above 1 h per run |
| 14 | Transformer history is a sliding 32-token window | Confirmed (`step`, full-window branch) | Stated in §1(d) and E4; stage O replay pinned against `observe_transition` (§5) |
| 15 | E8 should cite nonzero transformer risk fallbacks | Confirmed from `episodes.csv`: GRU 0/1/1, `tf-small` 9/5/0, `tf-large` 6/5/4 | E8 rewritten |
| 16 | The 2× T-r time is a guess | Agreed | Labelled as a guess; smoke 4 records the real epoch time first |

No finding was rejected. Finding 5 is folded with one correction: short windows are clamped, not
dropped. Finding 6 is folded without re-measuring the reviewer's percentages.

## 10. Amendments (pending user approval)

Found while writing the plan and its adversarial review (2026-12-01). They are not in force until the
user approves them, and they must be approved before `predictions.md` part 16 is committed (plan T1
step 4). Part 16 quotes this section verbatim.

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
