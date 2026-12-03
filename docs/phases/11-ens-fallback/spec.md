# Phase 11 — ensemble "no valid candidate" locks: spec (rev 2, 2026-12-02)

**Approved by the user 2026-12-02; Q4 and Q5 decided (see "Decisions 2026-12-02" at the end, which
overrides §3–§7 where they differ).** Branch `yikai-ens-fallback` from local main 26e10d8. Never push. Rev 2 folds the
adversarial review (§9); the main change is that the quorum is a **fallback tier** (AND first, quorum only
where AND finds nothing), not a replacement of AND.

## 1. Question

In phase 10 every 3-member ensemble hit the planner's "no valid candidate" fallback thousands of times on
1400000–1400149 (E-a 4109, E-b 1192, E-c 3497, G-E 3950) against 35–1597 for single models, and E-a / E-c
missed the gap-closed line (gap 8.7 / 10.7, limit 8). Is the ensemble's **validity aggregation** — a
candidate must be valid under *every* member — what produces those fallbacks, and does relaxing only that
aggregation recover the lost successes without buying collisions?

## 2. Evidence (opened this session)

### 2.1 Mechanism in code
- **What "valid" means.** `dreamnav/planner.py` `CEMPlanner._member_rollout`: per member, per step k,
  `valid &= finite & plausible`, where `finite` = prediction and risk finite and `plausible` = predicted
  goal-vector change `‖pred[41:44] − obs[41:44]‖ < 0.6`, predicted velocity `‖pred[32:35]‖ < 4`, predicted
  lidar `min > −0.25` and `max < lidar_range + 0.5` (`EnvConfig.lidar_range` 5.0, `dreamnav/config.py`).
  Validity is a **forecast-plausibility** test, not a collision-risk test; collision risk never makes a
  candidate invalid.
- **The ensemble-specific term.** `CEMPlanner._rollout`: `valid = valids[0]; valid &= member_valid` for every
  further member (logical AND), then `score[~valid] = -inf`. Scores are the plain member mean
  (`torch.stack(scores).mean(0)`); risks the member mean; `disagreement_weight` is 0 in every phase 10 flight
  (`dreamnav/evaluate.py` controller set-up passes it through; `runs/phase10/*/summary.json`), so there is no
  disagreement penalty, no max-risk and no union of collision predictions. An ensemble's valid set is the
  **intersection** of its members' valid sets, so whenever any member rejects every candidate the ensemble
  does too, and it can also reject everything when no single member does.
- **Where the fallback is counted.** `CEMPlanner.act`: CEM runs `MPCConfig.iterations` 4 × `candidates` 128
  (candidate 0 = warm-start mean, candidate 1 = hover); an iteration with zero finite scores is skipped
  (`continue`, mean/std unchanged). If no iteration had a valid candidate (`best_sequence is None`):
  `fallbacks += 1`, `fallback_reasons["no_valid_candidate"] += 1`, `last_predictions = None`,
  `self.mean.zero_()`, return `np.zeros(4)`. `dreamnav/evaluate.py` (per-episode row) writes it as
  `fallbacks_no_valid`; `fallbacks_risk` is the separate `best_risk > risk_threshold` branch.
- **What is flown on fallback:** the zero action (hover), with the warm start reset to zero. Controller
  `mpc+subgoal` with `--stop-table` does not apply the veto (`Controller.act`: `apply` only for
  `mpc+veto`/`mpc+lead-veto`), so the zero action is flown as is.
- **Why the warm-start reset is not the lock (rev 2).** Every iteration contains candidate 0 = the warm-start
  mean and candidate 1 = hover. At a lock's *entry* step the warm start is still intact and all 512
  candidates, including it and hover, are rejected; after it the reset mean makes candidate 0 = hover too.
  So keeping the warm start cannot prevent a no-valid step; only a different *fallback action* (one that
  moves the drone) or a larger valid set can.
- **Why hover is absorbing (rev 2).** `mpc+subgoal` (`dreamnav/route_subgoals.py` `RouteSubgoalController.act`)
  overwrites `obs[41:44]` with `subgoal − position`, where the subgoal is a point 0.8 m ahead of the
  drone's forward-only projection on the A* path. A hovering drone does not advance its projection, so the
  subgoal, the substituted observation and (after a few steps) the members' recurrent/context state all
  stay fixed, and the same members reject the same forecasts at the next step. Non-lock fallbacks end
  because the drone still drifts while decelerating; a lock is the stopped case.
- **What is plotted, not flown.** `_rollout` returns member 0's predictions; `act` keeps them only as
  `last_predictions`, which `evaluate` uses for `env.set_candidate_paths` (drawing). They do not touch the
  action or any logged CSV column.
- `calibrate --ensemble` (`dreamnav/calibrate.py` `ensemble_threshold`) sets only the shared
  `risk_threshold` (E-a 0.2165); it does not touch validity.

### 2.2 Existing data (phase 10 T9, `runs/phase10/*/episodes.csv` and `steps.csv`; read-only, no flight)
A step whose logged `raw_a0..3` are all exactly 0 is a fallback (or a hover win); those counts match
`fallbacks_no_valid + fallbacks_risk` within 0–2 per flight (E-a 4116 vs 4114), so `steps.csv` locates them.

**The fallbacks are mostly absorbing hover locks that end in a timeout.** Timeouts are 600 steps.

| flight | S / C / T | `fb_no_valid` | in timeout eps | locks (timeout eps with ≥ 100) | non-timeout eps: per episode |
|---|---|---|---|---|---|
| E-a (s0–2) | 125 / 17 / 8 | 4109 | 3455 (84 %) | 8 | 4.61 |
| E-b (s3–5) | 141 / 7 / 2 | 1192 | 1052 (88 %) | 2 | 0.95 |
| E-c (s6–8) | 123 / 20 / 7 | 3497 | 3145 (90 %) | 6 | 2.46 |
| G-E (GRU s0–2) | 135 / 10 / 5 | 3950 | 2488 (63 %) | 5 | 10.08 |
| `gru-B` s0 / s1 / s2 | 0 timeouts each | 101 / 115 / 35 | 0 | 0 | 0.67 / 0.77 / 0.23 |
| `tf-small` s0 / s1 / s2 | 0 / 1 / 3 | 66 / 399 / 1354 | 0 / 293 / 1257 | 0 / 1 / 3 | 0.44 / 0.71 / 0.66 |
| `tf-small` s6 / s7 / s8 | 0 / 3 / 2 | 52 / 1597 / 1305 | 0 / 1531 / 1119 | 0 / 3 / 2 | 0.35 / 0.45 / 1.26 |

- In a lock the trailing run of fallback steps lasts to step 600 (e.g. E-a: 271–531 steps, starting at step
  69–329), and the drone moves 0.02–0.45 m over the whole run: it hovers, the observation barely changes,
  and every later step is rejected again.
- **Locks are consistent with aggregation, not member-inherited (rev 2: not proven — the singles flew other
  trajectories, so they never visited the lock states; D0 measures it).** On E-a's 8 locked courses no member single timed out
  (members: 4 locks in 450 episodes, all on other courses, vs E-a 8 in 150). G-E locked 5 courses; its GRU
  members have 0 timeouts in 450 episodes. E-c: 6 locks vs its members' 5 in 450; one course (1400138) is
  locked by E-c and by members s7 and s8 alike. Off-lock, the ensembles' per-episode `fb_no_valid` is 2–44×
  their members' (E-a 4.61 vs 0.44–0.71; G-E 10.08 vs 0.23–0.77).
- **The locks are most of the gap.** GRU singles mean 133.7 successes / 16.3 collisions / 0 timeouts.
  E-a (gap 8.7) has 17 collisions, within 0.7 of the GRU mean: its deficit is its 8 timeouts. E-c (gap
  10.7) has 7 timeouts and 3.7 extra collisions. If half the
  locks became successes, E-a's gap would be ≈ 4.7 and E-c's ≈ 7.2 (arithmetic, not a prediction).
- **Lock courses are hard courses (rev 2).** The member singles' outcomes on the ensembles' own lock courses:
  E-a 12 S / 12 C of 24 member flights; E-c 12 S / 4 C / 2 T of 18; G-E 11 S / 4 C of 15 (GRU singles
  collide on 11 % of all courses but 27 % of these). Pooled 35 / 57 = 61 % successes: the "removed lock →
  success" rate F2 needs (½) is close to what members achieve there, and for E-a it is exactly ½. F2 is a
  real test, not a formality, and a removed lock may well become a collision.
- `fb_no_valid` barely tracks collisions: per-episode Spearman ρ(`fb_no_valid`, collision) −0.01–0.17 for
  the ensembles, −0.10–0.31 for singles. Fallback steps happen nearer walls (median `min_range` 0.17–0.35
  vs 0.57–0.61 on other steps) and almost never in the first 10 steps (≤ 0.3 %).
- G-E has 47.1 no-valid steps per collision episode and 26 % of its last 10 pre-collision steps are
  fallbacks (GRU singles 4–13 %): hovering near a wall does not always save the drone.
- The phase 10 screen (`runs/phase10/screen/ens-a-E1`, spent 1370000–1370074) shows the same pattern: 3
  timeouts, all locks (1405 of 1458 no-valid steps).

**What the logs cannot say:** which plausibility term fails, under which member, and whether *any* member
would have accepted a candidate at a lock step (`steps.csv` has no observations and no per-member validity).
Stage D0 measures exactly this before any arm flies.

## 3. Scope

### 3.1 Fixed set-up
As phase 10 arm B: controller `mpc+subgoal`, `--split val --scenario challenge --seed 0 --stop-table
runs/phase05/stopping-table.json --step-log`, horizon 10, 128 candidates, 4 iterations,
`disagreement_weight` 0, teacher Platt per member. Members fixed, never re-chosen: **E-a** = `tf-small`
`runs/phase06/world/tf-small/seed{0,1,2}/world-cal.pt`; **E-c** = `runs/phase10/world/tf-small/seed{6,7,8}/world-cal.pt`;
**G-E** (control) = `runs/world-v2-matrix/mixed+mpc-lead5/seed{0,1,2}/world-cal.pt`. Ensemble configs are the
phase 10 files `runs/phase10/ens/{E-a,E-c,G-E}/ensemble.json`, unchanged (same `risk_threshold`).
Baseline `gru-B` = the same three GRU checkpoints as singles. No training, no recalibration.

### 3.2 Code change (the only planner change): validity quorum
- `MPCConfig.valid_quorum: int | None = None` (`dreamnav/config.py`); CLI `--valid-quorum K` in
  `dreamnav/cli.py` `planner_args`; `dreamnav/evaluate.py` passes it through and records it in
  `mpc_planner["valid_quorum"]`; with one `--world` and a quorum given → `ValueError`; K < 1 or
  K > members → `ValueError`.
- **Fallback tier, not a replacement (rev 2).** `CEMPlanner.act` first runs the existing CEM loop unchanged
  (AND). Only if it ends with `best_sequence is None` **and** `valid_quorum` is set **and**
  `valid_quorum < len(self.models)`, `act` re-runs the same loop once more from the same start
  (`mean = self.mean.clone()`, `std` 0.6, fresh draws from `self.generator`) with `_rollout(..., quorum=K)`.
  If that run finds a candidate, the normal risk check and return path follow (a `risk_above_threshold`
  fallback stays possible); if not, the existing `no_valid_candidate` fallback runs. Consequences: every
  step at which AND finds a candidate is unchanged, a flight is byte-identical to AND up to its first
  no-valid step, and K = member count (or no flag) never re-runs and never draws extra random numbers.
  New counter `fallback_reasons["quorum_rescue"]` (+ `episodes.csv` column `quorum_rescues`, appended last;
  absent → column not written, so no-flag CSVs stay byte-identical) counts steps the tier rescued.
- `CEMPlanner._rollout(observation, actions, quorum=None)`: `quorum=None` is the existing code path,
  textually unchanged. With `quorum=K`: `stacked = torch.stack(valids)`, `count = stacked.sum(0)`,
  `valid = count >= K`, `masked = torch.where(stacked, torch.stack(scores), 0.0)` (**never** `score · valid`:
  an invalid member's score can be ±inf or NaN after `nan_to_num` of an inf forecast, and `inf · 0 = NaN`
  survives `isfinite` filtering only by luck while `topk` ranks NaN highest),
  `score = masked.sum(0) / count.clamp_min(1)`, then `score[~valid] = -inf`.
  Score = mean over the members under which the candidate is valid.
- Unchanged: risk aggregation (member mean over **all** members, as now — an implausible member's finite
  risk and a non-finite member's `nan→1` risk still count), the hover rule and its threshold,
  `predictions[0]` (drawing only, §2.1), the fallback action, plausibility constants.
- `valid_quorum` with `disagreement_weight != 0` → `ValueError` (the combination is undefined and unflown).
- Arms: **K2** = `--valid-quorum 2` (AND, then majority of 3), **K1** = `--valid-quorum 1` (AND, then any
  member). The current behaviour is **AND** (no flag).

### 3.3 Stage D0 — lock diagnosis (gate; spent span 1400000–1400149, logging only)
- Opt-in `--validity-stats` (evaluate) makes `CEMPlanner` write `validity.csv`, one row per
  `no_valid_candidate` fallback: episode, step, and summed over the 4 iterations: candidates valid under
  ≥ 1 member (`n_any`), under ≥ 2 (`n_two`), under all (`n_all`, = 0 by definition), and per member the
  number of candidates rejected by each term (`nonfinite`, `goal_jump`, `speed`, `lidar_low`, `lidar_high`),
  plus per member (rev 2) whether the hover candidate (index 1) was valid in iteration 0 and the first
  horizon step k at which it failed (k = 0 means a state-driven rejection no action choice can avoid).
  The per-term masks are computed inside `_member_rollout` from the same tensors as `valid` (not from a copy
  such as `planner_regime.plausible`, which could drift). It draws no random numbers and changes no score.
- Fly E-a, E-c and G-E (AND) with `--validity-stats` on 1400000–1400149 (3 flights; rev 2 adds E-c because
  K0 compares E-c arms against its phase 10 AND flight, which D0a must therefore cover).
- **Determinism check (D0a, gate):** each D0 flight's `episodes.csv` equals phase 10 `ens-a-B` / `ens-c-B` /
  `gru-ens-B` (success/collision/timeout, `fallbacks_no_valid`, `fallbacks_risk` per episode). A mismatch
  stops the phase and is reported; before reporting, the first mismatching course is re-flown without
  `--validity-stats` to tell instrumentation drift from environment drift.
- **Gate D0b:** fraction of E-a no-valid steps with `n_any ≥ 1`. If < 0.5, a lock is mostly a state every
  member rejects; quorum arms cannot fix it — K0 and the fresh arms are dropped, the phase reports D0 and the
  per-term attribution as the next lead (§3.7 row "fallback action"). Prediction F4 states the expected value.
  `n_any ≥ 1` is the K1 rescue condition only; the K2 condition is `n_two ≥ 1`, reported beside it (rev 2).
  Because the tier re-draws candidates, D0 fractions are a proxy for the rescue rate, not the rate itself;
  the fresh flights' `quorum_rescues` / (`quorum_rescues` + `fallbacks_no_valid`) is the measured rate (F5).

### 3.4 Stage K0 — quorum selection (spent span 1400000–1400149; a selection set, not evidence)
Fly K2 and K1 for E-a and E-c (4 flights; the AND reference is phase 10 T9 on the same courses).
**Rule:** pick the K with the higher summed E-a + E-c successes; ties → fewer summed collisions; then K2.
Ksel is frozen and applied unchanged to E-a, E-c and G-E on the fresh span. Recorded early read (not a gate):
summed Ksel timeouts ≤ 3 (AND 15).

### 3.5 Fresh span and flights (1410000–1410149, `--layout-offset 410000`)
Register in `data/planned-ranges.json` and `docs/phases/04-data-and-world-model/seed-ranges.md` before any
D0 flight (unspent: last registered val span is phase 10's 1400000–1400149). Shared baseline on this one
span: `gru-B` s0–2 (3), AND E-a / E-c / G-E (3), Ksel E-a / E-c / G-E (3). **9 flights**, four at a time;
every flight reports S/C/T and `fallbacks_no_valid` / `fallbacks_risk` / `fallbacks_non_finite` and lock
count (timeout episodes with ≥ 100 no-valid steps, from `episodes.csv`).
Total phase: 3 (D0) + 4 (K0) + 9 (fresh) = **16 flights**, 9 of them on fresh courses.
Range check (rev 2, verified): 1410000–1410149 is in no `data/` block (val data ends at 1339999), no
planned range (`planned-ranges.json` lists 1340000–1340049, 1350000–1350074, 1360000–1400149 and test
2450000–2450099) and not the smoke block (1950000 onward). The pre-scan never covered val 410000+, as it
never covered phases 08–10's spans; a layout that fails to generate is a stop-and-ask, not a skip.

### 3.6 Disclosed narrowings
- Only the validity rule changes; risk is still the all-member mean, so a member whose forecast is rejected
  as implausible still contributes its (nan→1) risk to the hover rule — locks could move to `fallbacks_risk`.
- K1 lets a candidate valid under one member be scored by that member alone: selection may favour candidates
  only the most optimistic member accepts (and mean-over-valid lets a candidate drop a pessimistic member's
  low score by making that member's forecast implausible). The tier confines this to steps where AND found
  nothing; F2 guards the consequence; the bias is not measured separately.
- The tier answers "does a larger valid set at would-be fallback steps remove the locks?". It does not
  separate "AND aggregation" from "any non-hover action at a lock state": a fallback-action arm (ledger) is
  the competing explanation, and F4/D0 (k = 0 hover rejections, per-member validity) is the only evidence
  on which one the data favour.
- K0 selects on courses where AND was already flown and scored (phase 10); the fresh span is the evidence.
- E-b is not flown (2 locks; its members close the gap alone). G-E is a control, not a target.
- Member singles are not re-flown on the fresh span; member lock rates are cited from phase 10 (§2.2).
- One fresh span; E-a's phase 10 gap (8.7) sat 0.7 over the line, so span variance matters (F3 testability).

### 3.7 Set-aside ledger
Changing the fallback action itself (hover + zeroed warm start is absorbing; e.g. fly the best
plausibility-ignoring candidate, back off, or keep the warm start) — the direct follow-up if D0b fails or
single-model locks (11 in 1800 `tf-small` episodes) matter; plausibility constants (0.6, 4, −0.25,
range + 0.5); a plain (non-tiered) quorum replacing AND at every step (rev 1's arm: it changes every
step's candidate set and so mixes lock removal with general behaviour change); keeping the warm start on
fallback (cannot matter, §2.1); risk aggregation over valid members only; disagreement penalty; max-risk/pessimistic
aggregation (adds rejections — the wrong direction here); E-b; ensemble sizes ≠ 3; per-member pcal;
re-flying member singles on the fresh span; optimizer recipe changes; reserved test courses.

## 4. Pre-registered predictions (`docs/phases/04-data-and-world-model/predictions.md` Part 20, committed before any D0, K0 or fresh flight)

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

## 5. Acceptance and gates
Full pytest green (count at 26e10d8 recorded first) + new tests in `tests/test_ensemble.py`:
(i) quorum None, quorum = 3 and no-flag give `torch.equal` scores on a 3-member GRU list, and over 50 `act`
steps with forced no-valid steps (a member stub that is always implausible) quorum = 3 gives identical
actions **and** an identical `generator.get_state()` to no-flag (no tier re-run, no extra draws);
(ii) 2 members, candidate j invalid under member 1 only: quorum 2 → `-inf`, quorum 1 → exactly member 0's
single-model score; (iii) candidate invalid under both → `-inf` for every quorum; (iv) quorum 0, quorum 4 with
3 members, a quorum with one `--world`, and a quorum with `disagreement_weight != 0` raise `ValueError`;
(v) `--validity-stats` leaves `act` outputs and the generator state identical over 50 steps and writes
`n_any` equal to a hand count on a fixture;
(vi, rev 2, known-bad for the masking) 3 members, member 1 returns `+inf` in `pred[41:44]` for candidate j
(so its `nan_to_num` score is non-finite), members 0 and 2 valid: quorum 2 → finite score equal to the mean
of members 0 and 2; the same test against a `score · valid` implementation must fail (run once on a
planted variant during review, not committed);
(vii, rev 2, tier) with quorum 1 and a step where AND has a valid candidate, `act` returns the same action
and generator state as no-flag; at a forced AND-no-valid step with one member valid it returns a non-zero
action, `fallback_reasons["quorum_rescue"]` is 1 and `"no_valid_candidate"` is 0.
`git diff 26e10d8 -- dreamnav/` touches only `config.py` (`MPCConfig`), `cli.py` (`planner_args`, evaluate
args), `planner.py` (`_rollout`, `act` tier, stats hook), `evaluate.py` (pass-through, `mpc_planner`,
`quorum_rescues` column, `validity.csv`).
Goldens byte-identical with no new flags: GRU and `tf-small` s0 (`~/dreamnav-golden/p10`), and the phase 10
5-course E-a smoke (`~/p10-smoke/fly/ens-a-B`). Port-guard clean. Scorer `--selftest` on §4 fixtures.

## 6. Compute
No training. D0 + K0: 7 ensemble flights on 150 spent courses, four at a time. Fresh: 6 ensembles + 3 singles.
Rev 2 recalibration: phase 10's spec costed a 150-course ensemble flight at ≈ 40 min and a single at
≈ 13 min; T9's 79 min was one wave of 4 ensembles with the 15 singles alongside. Here the ensembles are
the bulk: D0 + K0 = two waves (4 + 3) ≈ 80–100 min (`--validity-stats` adds per-term bookkeeping; the
tier re-runs CEM only at would-be fallback steps). Fresh = 6 ensembles + 3 singles ≈ two ensemble waves,
≈ 80–100 min. Rev 1's 50–70 min fresh estimate assumed 9 flights in one wave of four.
Drop rule: deadline = fresh launch + 2 h 45 min (estimate + 30 %, as phase 10); only G-E AND/Ksel may be
dropped automatically (then F1/F2 sums are over E-a, E-c only and that is recorded); anything else → stop
and ask. Launch order: `gru-B` ×3 and AND E-a first, so the shared baseline exists before any arm.

## 7. Live-smoke checklist (real WSL)
1. `SMOKE=1` E-a with `--valid-quorum 3`: `episodes.csv` and `steps.csv` byte-identical to the no-flag run
   and to `~/p10-smoke/fly/ens-a-B`.
2. `SMOKE=1` E-a with `--valid-quorum 2` completes; `summary.json` `mpc_planner.valid_quorum` = 2 and
   `members` lists the three checkpoints; `steps.csv` equals the no-flag run up to each episode's first
   all-zero `raw_a` step (tier invariant, rev 2), and `quorum_rescues` is present in `episodes.csv`.
3. `--valid-quorum 1` with one `--world` exits non-zero; `--valid-quorum 4` with three members exits non-zero.
4. `SMOKE=1` E-a with `--validity-stats`: `validity.csv` has one row per `fallbacks_no_valid` count in
   `episodes.csv`; `episodes.csv`/`steps.csv` byte-identical to the no-flag run.
5. Goldens (GRU, `tf-small` s0) byte-identical to the phase 10 head.
6. Scorer refuses without the Part 20 commit (exit 6, nothing written).
7. Range registration: `evaluate` with offset 410000 is accepted; the span appears in `planned-ranges.json`.

## 8. Risks
- **Fallbacks traded for collisions:** a member that rejects a candidate may be the one that is right about
  the wall; K1 especially. E-a's members alone collide 80 / 95 / 32 times in 150 (E-a 17), and the lock
  courses are collision-prone for members (§2.2), so part of the ensemble's collision advantage may come from
  AND-validity hovers. F2 catches it (ΔS ≥ ½·ΔT removed is equivalent to "collisions grow by at most half
  the removed timeouts" when S + C + T is fixed); Ksel selection uses successes, not timeouts.
- Locks may move to `fallbacks_risk` (all-member mean risk unchanged, §3.6) — timeouts still count in F1.
- D0b may show the union is empty at most lock steps (a state no member accepts): aggregation cannot help;
  the fallback action becomes the lead.
- The fresh span may have few locks (F0) or the AND ensembles may already close the gap (F3 not testable).
- Determinism of a 150-course ensemble replay is assumed from the goldens (5 courses); D0a tests it.

## 9. Review fold (rev 2, adversarial review 2026-12-02; every count re-derived from `runs/phase10/*`)
Verified as stated: AND in `_rollout` is the only ensemble-specific validity term (scores/risks plain means,
`disagreement_weight` 0.0 in every phase 10 `summary.json`); `mpc+subgoal` flies the raw zero action; all
§2.2 S/C/T, `fb_no_valid` and lock counts; 11 single-model locks in 1800 `tf-small` episodes; F2 fixture
sums (401 / 383 / 239, Σ AND T = 20); `gap_closed` use (k = 1, 3 cross pairings, limit 8); Part 20 is next.

| # | Sev | Finding | Resolution |
|---|---|---|---|
| R1 | BLOCKER | Rev 1 score rule `Σ score_i · valid_i / count` is NaN-unsafe: an invalid member's score can be ±inf/NaN (inf forecast → `nan_to_num` → 3.4e38 → overflowing norm), `inf · 0 = NaN`, and `topk` ranks NaN first. Test (ii) could not catch it. | §3.2 mandates `torch.where` masking + `clamp_min(1)`; §5 test (vi) is the known-bad fixture, checked against a planted `score · valid` variant. |
| R2 | MAJOR | A plain quorum replaces AND at **every** step, so it changes non-lock behaviour too (ensembles average 1–10 no-valid steps per non-timeout episode and E-a's collision edge over its members may come partly from AND hovers): lock removal confounded with general behaviour change, and K1 exposed to single-member hallucination everywhere. | §3.2 redesigned as a fallback tier (AND first; quorum re-run only when AND finds nothing); flights identical to AND up to the first no-valid step; `quorum_rescues` counter; plain quorum moved to the ledger; Q4. |
| R3 | MAJOR | "Is the lock the warm-start reset?" — No: the lock's entry step rejects the intact warm-start candidate and hover alike; but hover is absorbing because the `mpc+subgoal` subgoal only advances with the drone. Hence the competing explanation is the *fallback action*, not the warm start, and quorum results alone cannot separate "aggregation" from "any movement breaks the lock". | §2.1 two new bullets; §3.6 disclosure; D0 logs the hover candidate's per-member validity and first failing step k; ledger notes keep-warm-start cannot matter; Q5. |
| R4 | MAJOR | §2.2 "aggregation-made" was over-claimed: singles never visited the lock states. Lock courses are hard (members 35/57 S; E-a's members 12/24, exactly F2's ½). | Claim softened; new §2.2 bullet; §8 collision risk restated with the member counts. |
| R5 | MAJOR | D0a covered E-a and G-E, but K0 compares E-c arms against phase 10 `ens-c-B` — unverified replay. | D0 adds E-c (3 flights; total 16). D0a mismatch triage re-flies one course without stats. |
| R6 | MAJOR | Compute under-estimated: phase 10 costed ensembles at ≈ 40 min/150 courses; 7 + 6 ensemble flights are ≥ 2 waves each. Fresh 50–70 min and a 2 h deadline were too tight. | §6 re-estimated (≈ 80–100 min each block), deadline + 2 h 45 min, baseline launched first. |
| R7 | MINOR | F2's McNemar clause had no known-bad fixture and the stand-in pairing was unstated. | §4 fixed pairing s0→E-a, s1→E-c, s2→G-E (p values listed) + synthetic McNemar-only known-bad. |
| R8 | MINOR | D0b's `n_any` is the K1 condition only; D0 candidates differ from the tier's re-drawn ones. | §3.3 reports `n_two` for K2; fraction called a proxy; measured rescue rate in F5. |
| R9 | MINOR | Quorum + `disagreement_weight ≠ 0` undefined; quorum = members must not draw extra RNG; stats masks could drift if copied from `planner_regime.plausible`. | `ValueError`; test (i) checks generator state; stats computed in `_member_rollout`. |
| R10 | MINOR | `predictions[0]` under quorum may be an invalid member's forecast. | Verified drawing-only (`env.set_candidate_paths`); noted in §2.1, no change. |
| R11 | MINOR | Range check: 1410000–1410149 unspent (verified); never pre-scanned (nor were phases 08–10's). | §3.5 note; generation failure = stop-and-ask. |

Not changed: F0's floor (≥ 8 vs 20 seen; Poisson P(< 8 | 20) < 0.1 %, and the 75-course screen had 3 for
E-a alone) is reasonable; F1's ≤ 2 per ensemble sits above the members' own lock rate (≈ 1 per 150 for
`tf-small`); K0's tie rule is pre-registered and K0 is on spent courses, so selecting on successes there is
legitimate; the shared-baseline rule holds (gru-B + every fresh arm on 1410000–1410149).

## 10. Open questions for the user
- Q1: Is D0 worth its 3 flights, or fly K0 directly (F4 would then be untested and D0b absent)? Default: keep D0.
- Q2: Fly both K1 and K2 on the fresh span (+3 flights, no selection) instead of K0 selection? Default: K0.
- Q3: Add E-b to the fresh span as a descriptive fourth ensemble (+2 flights)? Default: no.
- Q4 (rev 2): Tiered quorum (AND, then K only where AND fails) as the arm, replacing rev 1's plain quorum?
  Default: tiered — it isolates the lock steps and protects AND's collision behaviour elsewhere.
- Q5 (rev 2): Add one fallback-action comparator arm in K0 (AND, but on no-valid fly the best candidate by
  mean score ignoring validity) to separate "aggregation" from "any movement breaks the lock"? +2 spent-span
  flights, descriptive only. Default: no (ledger), unless D0 shows mostly k = 0 hover rejections.

## Decisions 2026-12-02 (user; binding, overrides §3–§7 where they differ)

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

## Plan-review clarifications (plan rev 2, 2026-12-02; do not change any decision above)

- **C1 (erratum, §4 F2 fixture).** The s1→E-c McNemar counts are stand-in-only 21 / AND-only 12 (p = 0.16,
  stand-in ahead), not "12/21"; recomputed from `runs/phase10/{gru-B-seed1,ens-c-B}/episodes.csv`. The other
  pairs (17/18, 15/5) and every sum stand. The fixture's purpose (G-E exercises the direction check) is unchanged.
- **C2 (Q5 comparator counting; superseded by Q5 rev 3).** The warm-start action is flown only when the remaining plan's next action
  `mean[0]` is non-zero; a no-valid step whose remaining plan is zero is the unchanged hover fallback and does
  not count `warm_start`. Behaviour is the Decision's (the zero action is flown either way); only the counter
  changes, so `warm_start_fallbacks` counts steps that actually moved the drone. F6 is read with the caveat
  that the comparator moves for at most one `horizon` burst per all-member-accepted plan (a risk hover
  discards the plan): "favours aggregation" means bounded stale-plan movement did not suffice, not that no
  movement could.
- **C3 (§3.2 `quorum_rescue`).** Counts steps at which the tier found a candidate, including ones the risk
  check then hovers (those also count `risk_above_threshold`); so `quorum_rescues + fallbacks_no_valid` =
  the steps at which AND found nothing, and F5's rescue rate is the tier-found share, reported beside
  `fallbacks_risk` Ksel − AND.
