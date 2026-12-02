# Phase 09 — pcal fix: results (2026-12-02)

Spec `docs/phases/09-pcal-fix/spec.md` (rev 2), plan `plan.md` (rev 2), predictions `predictions.md` Part 18
(`PRED` 2b6c184). Scores: `artifacts/score.json` (`_scripts/p09/score9.py`, copied to `artifacts/`).

## 1. Short answer

**No arm fixes pcal.** Arm W (a lower planner-only collision weight) was dropped at stage W0: every weight
tried went over the collision limit. Arm R (de-duplicated planner Platt) passed gate R0 at all six seeds and
removes pcal's timeouts (19 vs 111 over six seeds), but it gives back the collision cut (170 collisions vs
pcal 67, limit 100.5). At seeds 0 and 1 it collides about as much as uncalibrated-regime `tf-small`. P1 held;
P2, P3 and P4 failed. So "fixes pcal" (P1 ∧ P2 ∧ P3) is false.

On this evidence, pcal's collision cut and its timeouts move together: removing the over-confident risk slope
removes both. This fits the phase 08 finding that pcal's timeouts track the plan-score risk term. It does not
show that no calibration can separate them.

## 2. Set-up and gates

- Fresh span 1390000–1390149 (150 courses), arm B (`mpc+subgoal`), every flight by `_scripts/p09/fly.sh`;
  21 flights (27 planned minus the six arm W flights), launched 12:34, done 13:44 (deadline 15:04 not
  reached; nothing skipped). All 21 pass `check_flight.py`, share one sorted layout list, and their summary
  rates match `episodes.csv`.
- **Gate R0** (T6): R slope median / pcal's = 0.263–0.276 at all six seeds (≤ 1/3 needed) → arm R flown.
- **Stage W0** (T8, spent span 1370000–1370074, pcal seeds 0–2): collisions / timeouts summed over the 3
  seeds were w10 39/10, w5 70/2 and w2.5 83/2, vs the pcal reference (w20) 22/39. The limit is 1.5 × 22 = 33,
  so no weight qualifies and **arm W is dropped**. Lowering the weight removes the timeouts and brings back
  collisions.

## 3. Flights (success / collision / timeout of 150; timeout = neither success nor collision)

| seed | tf-small | tf-small-pcal | tf-small-pcalr (R) | gru-B |
|---|---|---|---|---|
| 0 | 85 / 65 / 0 | 98 / 21 / 31 | 86 / 59 / 5 | 125 / 25 / 0 |
| 1 | 49 / 101 / 0 | 129 / 15 / 6 | 95 / 49 / 6 | 138 / 12 / 0 |
| 2 | 114 / 31 / 5 | 97 / 15 / 38 | 115 / 31 / 4 | 141 / 7 / 2 |
| 3 | 139 / 11 / 0 | 138 / 6 / 6 | 145 / 4 / 1 | — |
| 4 | 136 / 14 / 0 | 143 / 2 / 5 | 138 / 12 / 0 | — |
| 5 | 110 / 39 / 1 | 117 / 8 / 25 | 132 / 15 / 3 | — |
| **sum** | 633 / 261 / 6 | 722 / 67 / 111 | 711 / 170 / 19 | 404 / 44 / 2 |

## 4. Predictions Part 18 (arm R; arm W dropped at W0)

- **P1 (timeouts fixed): held.** It was testable because pcal had ≥ 10 timeouts at 3 of 6 seeds (31, 38,
  25). R had 19 timeouts against pcal's 111 (limit 55.5), and R had ≤ 5 timeouts at 5 of 6 seeds.
- **P2 (collision cut kept): failed.** R collided less than `tf-small` at 5 of 6 seeds (seed 2 tied at 31),
  but R's 170 collisions are over 1.5 × pcal's 67 = 100.5.
- **P3 (success not worse than pcal): failed.** pcal vs R (pcal-only / R-only, exact McNemar p):
  31/19 0.119; **44/10 < 0.0001 (against R)**; 8/26 0.003 (for R); 1/8 0.039 (for R); 7/2 0.180;
  10/25 0.017 (for R). One seed is significant against R, so P3 fails. The failure-mean condition holds: R
  averages 31.5 failures against pcal's 29.7, within the + 5 allowance (31.5 ≤ 34.7).
- **P4 (rule v2, R vs `tf-small`): failed.** The verdict was "no difference shown". R has 13.0 fewer mean
  failures (below the margin of 16) and is significant at 2 of 6 seeds (4 needed), 0 against.
  Per seed (tf-small-only / R-only): 28/29, 7/53, 12/13, 3/9, 8/10, 10/32.
- **P5 (descriptive, R vs `gru-B`, 18 cross pairings): "no difference shown".** The gap is −16.2 mean
  successes. 8 pairings are significant against R and 2 for (12 needed).
- **fixes pcal: false.**

## 5. What this does and does not show

- It shows that, on a fresh span, de-skewing the planner-regime Platt fit (arm R) removes pcal's timeouts.
  It also loses most of pcal's collision cut, and loses it unevenly across seeds. At seeds 0 and 1, R is
  close to `tf-small`. At seeds 3–5, R matches or beats pcal on success.
- It shows that lowering the planner's collision weight on pcal (arm W, w ≤ 10) brings collisions back
  faster than it removes timeouts, on the W0 span.
- Neither arm gives a calibration that keeps the cut without the timeouts. Both trade along one curve.
- It does not test weights between 10 and 20, or anything other than Platt calibration, such as
  per-step calibration (the per-step AUC falls from 0.98 to about 0.89 by k 9, T6).
- `tf-small` is very seed-dependent again (49 to 139 successes). Every same-seed comparison inherits that.
- Next (phase 10, queued): close the transformer–GRU gap. GRU arm B still leads every transformer arm here
  (404 successes over 3 seeds, 134.7 mean, vs R 118.5 and pcal 120.3).

## 6. Process record

- The T1–T3 code was delegated to Qwen. Every diff was accepted on the first try (T3 needed one follow-up
  block); mutants were killed; status rows in `plan.md`.
- `score9.py`: selftest 15/15, with a known-good and a known-bad fixture per P. Mutants all killed: P1 on 5
  seeds, margin 8, P3 counting pro-X significance, P4 rows reversed, P4 held on "not worse".
- **Live smokes:** 1a (dedupe calibrate) and 1b (R smoke flight) in T1/T7; 2 (collision weight) in T2;
  3 (goldens at the final head: pcal seed 0 equals `pcal-head-a`, 5 episodes / 1288 steps; GRU equals the
  phase 07 golden, 5 / 471) and 4 (the scorer refuses with a fake `PRED`, exit 6, nothing written) in T10.
- Deviation: spec §4 words P5 as "rule v1 cross-lineage". Following plan T10 (and phase 08 R6), it is
  scored with `cross_pairings`, the cross-lineage rule.
- No aborted flight, no deadline drop, no refly.
