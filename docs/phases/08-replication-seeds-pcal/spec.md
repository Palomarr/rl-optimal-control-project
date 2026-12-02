# Phase 08 — fresh-course replication, more seeds, and why pcal times out: spec (rev 2, 2026-12-01)

Rev 2 folds in the adversarial review of rev 1 (`157cffc`); §9 is the review fold. In summary: question B
is scored on seeds 3–5 alone; rule v2 applies only within a lineage and GRU comparisons are descriptive
over all cross-pairings; R2 and the stage M predictions are directional; M4 leaves the attribution and M5
(near-hover plans) and M6 (control) are added; drop-order consequences and the seed 3–5 pcal check are
specified.

**Scope decisions that are the user's** (decided 2026-12-01 as drafted, see §8): 150 courses rather than
75; flights four at a time; arms A and C of phase 05 included; rule v2 (§4) is the primary decision rule.

Branch `yikai-replication-seeds-pcal`, cut from local main `877a702`. Nothing is pushed in this phase;
`origin` is never touched.

## 1. Question

Phase 07 ended with three open threads (`docs/phases/07-transformer-diagnosis/results.md`,
`artifacts/score.json`):

- **The r22 fix is seed-dependent.** `tf-small-r22` met phase 07's improvement rule against `tf-small`
  (57.0 against 44.3 mean successes of 75; seeds 0 and 1 significant for it, p 2e-6 and 8e-8), but seed 2
  is significant **against** it (29 courses only `tf-small` completed against 3, p 2.6e-6). The rule does
  not count significant reversals, so a reversal-aware rule would not have called it an improvement.
- **pcal swaps collisions for timeouts.** `tf-small-pcal` collides about as often as the GRU but times out
  on 18/3/18 courses (every other flight 0 or 1). Why was not examined.
- **The course set may be easy.** The sanity floor Q7 failed: GRU seed 2 failed only 2 of 75 courses.

Phase 05 also left one item open (`docs/phases/05-closed-loop-fixes/results.md`, "Two further checks"):
"flying A and B once on a new, never-used challenge validation span, as an untouched replication of the
main comparison. It needs a new id range and its own predictions first."

This phase answers three questions:

- **(A) Replication.** On a new, never-flown span, do the phase 05 headline (B over A, C over A) and the
  phase 07 arm B comparisons hold?
- **(B) Seeds.** With three more training seeds of `tf-small` and `tf-small-r22` (six each), is r22's gain
  over `tf-small` consistent, or does the seed 2 reversal recur?
- **(C) Mechanism.** Do pcal's timeouts come from the risk fallback (the planner hovers) or from the risk
  term in the plan score (the planner chooses slow plans)?

## 2. Evidence (opened this session)

| # | Fact | Source |
|---|---|---|
| E1 | Spent val challenge spans: 1340000–1340049, 1350000–1350074, 1360000–1360074, 1370000–1370074; dataset val blocks 1300000–1339999; no span starts at 1380000 | `docs/phases/04-data-and-world-model/seed-ranges.md`, `data/planned-ranges.json` |
| E2 | Phase 07 flights: `evaluate --scenario challenge --controllers mpc+subgoal --world $CKPT --stop-table runs/phase05/stopping-table.json --step-log --split val --layout-offset 370000 --episodes 75 --seed 0` | `docs/phases/07-transformer-diagnosis/artifacts/fly.sh` |
| E3 | Phase 07 arm B successes of 75 (s0/s1/s2): gru 59/71/73, tf-small 39/29/65, r22 68/64/39, pcal 46/68/50 | `artifacts/score.json` |
| E4 | Phase 07 flight wall times (75 courses, one at a time): gru about 3.0 min, tf-small 4.6–5.2, r22 4.5–4.8, pcal 6.3–11.4 | `~/p07-logs/fly_all.out` timestamps |
| E5 | `tf-small` training 571–729 s (phase 06, six in parallel); r22 training 881–1006 s (phase 07, three in parallel), one thread each | phase 07 spec E10; phase 07 `plan.md` T7 row |
| E6 | r22 recipe: `train-world --data <4 sets> --train-transitions 150000 150000 0 0 --val-data <4 sets> --patience 8 --epochs 100 --rollout-burn 22 --rollout-steps 10 --lead-steps 5 --architecture transformer --d-model 64 --layers 2 --heads 4 --feedforward 128 --context 32 --seed S` | `_scripts/p07/train_r22.sh` |
| E7 | The planner falls back to a zero action (hover) when the best candidate's risk exceeds `risk_threshold` (`fallback_reasons["risk_above_threshold"]`); risk also enters the score as `- collision_weight * risk` and as `survival *= (1 - risk)` over the horizon | `dreamnav/planner.py` `CEMPlanner._member_rollout`, `act` |
| E8 | Risk is `sigmoid(a * logit + b)`; a, b and the threshold come from the checkpoint (`checkpoint_calibration`) | `dreamnav/model.py` `collision_probability`, `checkpoint_calibration` |
| E9 | pcal (a / b / threshold) against phase 06 teacher calibration: s0 0.418/−1.130/0.400 vs 0.806/−2.783/0.200; s1 0.433/−1.081/0.418 vs 0.856/−2.964/0.185; s2 0.425/−0.821/0.479 vs 0.765/−2.476/0.241 | phase 07 `plan.md` T9 row |
| E10 | `episodes.csv` has per-course `timeout`, `waypoints_reached`, `duration_s`, `fallbacks_risk`, `fallbacks_no_valid`; `steps.csv` has per-step actions, `x,y,z`, `min_range`, subgoal | `runs/phase07/tf-small-pcal-seed0-B/` headers |
| E11 | Phase 05 arms on 1350000–1350074 with the final GRU (`mixed+mpc-lead5`): A `mpc` 12/8/5, C `mpc+veto` 20/20/20 (seeds 0/1/2); B (seed 0) 67; A→B 0/55, A→C 1/9, 2/14, 0/15 | phase 05 `results.md` T8 Outcomes, check 9 |
| E12 | Flight outcome does not depend on wall-clock latency: `deadline_miss_fraction` is measured, not acted on | `dreamnav/evaluate.py` (only use of "deadline") |
| E13 | The machine has 24 cores and 45 GB RAM (WSL) | `nproc`, `free -g` |
| E14 | The top-level `runs/world-v2-matrix/mixed+mpc-lead5/world-cal.pt` does not exist; seeds live under `seed{0,1,2}/` | `ls` |

## 3. Scope

### 3.1 Fixed set-up (unchanged from phase 07 unless named)

Arm B command as E2, controller seed 0, CPU, `OMP_NUM_THREADS=1`, WSL Ubuntu, `MPCConfig` defaults, stop
table `runs/phase05/stopping-table.json`. Existing checkpoints are reused unchanged:

- GRU `runs/world-v2-matrix/mixed+mpc-lead5/seed{0,1,2}/world-cal.pt`
- `tf-small` `runs/phase06/world/tf-small/seed{0,1,2}/world-cal.pt` (phase 07 `fly.sh`)
- `tf-small-r22` and `tf-small-pcal` seeds 0–2 under `runs/phase07/world/`

### 3.2 Stage S — the fresh span

New challenge validation span **1380000–1380149** (150 courses): `--layout-offset 380000 --episodes 150`.
Registered before any training or flight, as in phase 07: `data/planned-ranges.json` and
`seed-ranges.md` (CRLF), `tests/test_phase08_ranges.py` (modelled on `tests/test_phase07_ranges.py`), and
a clean `scripts/check_ranges.py data --retired data/flights`. A span smoke first confirms all 150 ids
generate with a route.

**Why 150.** At 75 courses the GRU failed 16/4/2 times (E3); two of three seeds sit at or under the Q7
floor, so most paired tests against the GRU are decided by a handful of courses. Doubling the span
doubles the expected discordant counts and halves the share any one course carries. It costs about
twice the flight time (§6). The improvement margin scales with it: 8 of 75 becomes **16 of 150**.

### 3.3 Stage T — three more seeds

- `tf-small` seeds 3, 4, 5 with the phase 06 recipe, copied exactly from `_scripts/p06/train.sh` (size
  `small`):
  `train-world --data <D> --train-transitions 150000 150000 0 0 --val-data <VAL4> --patience 8 --epochs 100
  --rollout-steps 5 --lead-steps 5 --seed S --architecture transformer --d-model 64 --layers 2 --heads 4
  --feedforward 128 --context 32`, with `D` and `VAL4` as in that script. Then teacher calibration
  (`calibrate`, default regime) on the same calibration data as seeds 0–2.
- `tf-small-r22` seeds 3, 4, 5 with E6 (note `--rollout-steps 10 --rollout-burn 22`), then teacher
  calibration.
- `tf-small-pcal` seeds 3, 4, 5: `calibrate --regime planner --world runs/phase08/world/tf-small/seedS/world.pt
  --data $VALC`, `VALC = data/val-challenge-v2 data/val-mpc-challenge`, as `_scripts/p07/calibrate_pcal.sh`.
  That script's check (`pcal_check.py` against `artifacts/stage-o/tf-small-s$s-subgoal.json`) exists for
  seeds 0–2 only and would stop the script under `set -e`. For seeds 3–5 the p08 script replaces it with:
  the written checkpoint's calibration metadata has `regime == "planner"`, finite a > 0 and b, a threshold
  in (0, 1); and `dreamnav.planner_regime.imagined_logits` runs on the new model over `VALC` and returns
  finite logits for at least 99 % of steps. Validated on a seed 0 file (known-good) and on its
  teacher-calibrated `world-cal.pt` (known-bad: regime is not planner).

Six trainings in parallel, one thread each. No phase 07 drop rule: pcal is fitted for every new seed.
New checkpoints live under `runs/phase08/world/{tf-small,tf-small-r22,tf-small-pcal}/seed{3,4,5}/`.

### 3.4 Flights on the fresh span

| Arm | Model | Controller | Seeds | Flights |
|---|---|---|---|---|
| `gru-B` | GRU | `mpc+subgoal` | 0–2 | 3 |
| `gru-A` | GRU | `mpc` | 0–2 | 3 |
| `gru-C` | GRU | `mpc+veto` | 0–2 | 3 |
| `tf-small` | `tf-small` | `mpc+subgoal` | 0–5 | 6 |
| `tf-small-r22` | r22 | `mpc+subgoal` | 0–5 | 6 |
| `tf-small-pcal` | pcal | `mpc+subgoal` | 0–5 | 6 |

27 flights, all on the same 150 ids, driven by `_scripts/p08/fly.sh` (outside the repo) with phase 07's
refusals (output exists, `dreamnav` or `scripts` dirty, predictions commit not an ancestor, latency gate)
and post-flight assertions (`layout_seed_start == 1380000`, 150 rows, 150 distinct ids). The latency gate
(phase 07 `fly.sh` exit 9) maps every seed 3–5 checkpoint to the bench row of **seed 0 of its source
model** (r22 → `bench-r22.json`, `tf-small` and pcal → `runs/phase06/bench.json`), so new seeds are not
refused for lacking a bench row.

**Four flights at a time**, one thread each (E12, E13). Before the batch, a determinism check flies the
five-course GRU golden while three other flights run and must equal `~/dreamnav-golden/p07/gru-B`,
latency excluded. Latency columns of concurrent flights are not comparable and are not reported.

**Drop order**, pre-committed: (1) `tf-small-pcal` seeds 3–5 flights; (2) `gru-C`. Consequences:

- If (1) is dropped, R2 and every pcal comparison use seeds 0–2 only (k = 3): rule v2 needs 2 of 3
  significant for, none against; R2's "≥ 4 of 6 seeds" counts become "≥ 2 of 3".
- If (2) is dropped, R4 is reported as "not flown"; nothing else changes.
- r22 and `tf-small` seeds 3–5 are never dropped: question B depends on them.

### 3.5 Stage M — pcal timeout mechanism (spent span 1370000–1370074, exploratory)

All on the phase 07 courses, paired with the phase 07 flights. No new courses are spent. The T-M
scripts refuse to run unless the part 17 predictions commit is an ancestor of `HEAD`.

- **M-log (no flight).** From phase 07 `episodes.csv` / `steps.csv`, per pcal timeout course: the
  risk-fallback share (`fallbacks_risk` ÷ that course's rows in `steps.csv`); the near-zero action share
  (rows with max |`raw_a0..raw_a3`| < 0.05 ÷ that course's rows; this counts both fallback steps and steps
  where the score-chosen plan is near hover — the CEM always includes a hover candidate,
  `actions[1].zero_()` in `CEMPlanner.act`); `duration_s` on courses both `tf-small` and pcal complete
  (same seed); and `min_range` over the last 100 rows.
- **M-risk (no flight, seeds 0–2 only).** On the stage O imagined steps with label 0 (no collision), the
  median risk under each seed's teacher calibration and under its pcal calibration, from the same logits
  (`dreamnav.planner_regime.imagined_logits`, about 90 s per seed), and the implied 10-step survival
  ∏(1 − risk). Seeds 3–5 have no stage O records and are not included.
- **M-flight (6 flights).** Two checkpoint variants written by a script outside the repo (a copy with only
  the calibration threshold changed): `pcal-nofb` (pcal a, b; threshold 1.0, so the risk fallback can
  never fire, since risk ≤ 1) and `tf-small-nofb` (teacher a, b; threshold 1.0) as the matched control.
  Seeds 0–2, arm B, 75 courses. The variant-script test asserts that the variant differs from its source
  only in `risk_threshold`, that `risk_threshold == 1.0`, and (live smoke 6) that `fallbacks_risk == 0` on
  every course of a five-course flight. Success, collision and timeout counts of each variant are
  reported paired with its source flight (McNemar per seed).

### 3.6 Disclosed narrowings

- Six training seeds is still few; seed 3–5 results are one training run each.
- One controller seed; validation split only (test courses are spent or reserved).
- Arms A and C use the final GRU only, three seeds; arm D is not flown (as phase 05).
- Rule v2 (§4) is written **after** seeing phase 07's reversal; it is motivated by that result and
  disclosed as such. Rule v1 verdicts are reported beside it.
- No multiplicity correction across the confirmatory comparisons (as phases 05–07).
- Training seed index s of a transformer and seed s of the GRU are unrelated runs, so comparisons with
  the GRU are descriptive only and use all cross-pairings (§4).
- Stage M is exploratory: the 1370000 courses have carried every phase 07 comparison. M-risk covers
  seeds 0–2 only.
- Concurrent flights: latency not measured; behaviour is latency-independent (E12) and checked (§3.4).
- The new seeds are not re-checked against the r22 latency gate (same architecture as phase 07 T7); the
  gate uses seed 0's bench row (§3.4).

### 3.7 Set-aside ledger (not in this phase)

- Combining the fixes (`r22` + pcal), tuning (cause a), short context (cause d), `tf-large`.
- PPO, arm D, sparse courses, ensembles, longer horizons.
- Why the lead head helps arm B (phase 05 check 10).
- Any new figure: the report is at 5 of 5; results are tables unless the user says otherwise.

## 4. Pre-registered predictions (`predictions.md` part 17, committed before any training or flight)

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

## 5. Acceptance and gates

- Full test suite green; baseline at `877a702` measured by T0 (phase 07 ended at 579 passed). New tests:
  `tests/test_phase08_ranges.py`, the stage M variant-script test.
- No change under `dreamnav/` is planned. If one becomes necessary, the phase 07 GRU flight, training
  and calibration goldens must stay identical.
- Every guard and checker (range test, post-flight assertions, scoring rules v1/v2 and the cross-pairing
  rule, the seed 3–5 pcal check, the variant-script check) is run against a known-good and a known-bad
  fixture before it is trusted.
- `python tools/port-guard.py` clean for this project (no ports are used).

## 6. Compute and time

| Step | Count | Estimate |
|---|---|---|
| Span smoke (150 ids) | 1 | minutes |
| Training smokes (one epoch, `tf-small` and r22 seed 3) | 2 | about 1 min |
| Trainings (six parallel) | 6 | about 17 min wall (E5) |
| Teacher calibrations + pcal fits + seed 3–5 pcal checks | 9 | under 15 min (phase 07 live smoke 3: 74–95 s per planner-regime replay) |
| Concurrency determinism flight (5-course GRU golden under load) | 1 | under 1 min |
| Smoke flights (5 courses: `mpc`, `mpc+veto`, `mpc+subgoal`, `pcal-nofb`, one seed 3 checkpoint) | 5 | about 5 min |
| Fresh-span flights (150 courses ≈ 2 × E4) | 27 | serial ≈ 5.2 h (gru-B/A ≈ 6 min, gru-C ≈ 10 min estimated, tf-small ≈ 10, r22 ≈ 9, pcal ≈ 22); four at a time ≈ 1.5–2 h |
| M-risk replays (seeds 0–2) | 3 | about 90 s each |
| Stage M flights (75 courses) | 6 | ≈ 50 min serial |
| Stage M log analysis | — | minutes |

Arm A and C flight times on challenge were not measured in a file opened here; the 6 and 10 min figures
are estimates (C has 25–28 timeouts per 75 at seeds 1–2, E11).

## 7. Live-smoke checklist (real WSL runs, never mocked)

1. Span smoke: all 150 ids of 1380000–1380149 generate with a route.
2. One-epoch training smoke of `tf-small` seed 3 and r22 seed 3; checkpoints load.
3. pcal fit for seed 3 reproduces deterministically (two runs equal) and passes the seed 3–5 check (§3.3);
   the known-bad (teacher `world-cal.pt`) fails it.
4. Concurrency determinism: GRU golden under load equals `p07/gru-B`.
5. One five-course flight per controller (`mpc`, `mpc+veto`, `mpc+subgoal`) through `_scripts/p08/fly.sh`
   on a scratch output, plus one seed 3 checkpoint (latency-gate mapping).
6. `pcal-nofb` five-course flight: `fallbacks_risk` is 0 on every course.
7. After the batch: 27 summaries present, identical 150-id lists.

## 8. Risks and open points

- **User decisions 2026-12-01** (spec rev 2 `70e42e2` approved): (i) **150 courses**; (ii) flights
  **four at a time**; (iii) GRU arms **A and C included**; (iv) **rule v2 primary**, rule v1 reported beside
  it; (v) question B scored on **seeds 3–5 alone**, 0–5 descriptive. The options below are kept as asked.
- **Asked of the user (decided above):** (i) 150 vs 75 courses (75 halves the flight time; §3.2 argues for 150); (ii) four
  concurrent flights vs one at a time; (iii) include arms A/C (9 flights, about 1 h serial); (iv) rule v2
  as primary vs phase 07's rule; (v) R1 scores question B on seeds 3–5 alone (three fresh runs), with
  0–5 descriptive — the alternative is six-seed scoring, which reuses the seeds that raised the question.
- 1380000–1380149 may contain ids that do not generate; the span smoke decides, and a failing span moves
  to the next free block before registration.
- Arm C with `--step-log` at 150 courses writes large step logs; `C:` has 2.6 TB free.
- M5's near-zero threshold (0.05 on raw actions in [−1, 1]) is a judgement; the share at 0.02 and 0.10 is
  reported beside it.

## 9. Review fold (rev 2)

| # | Finding | Verified? | Change |
|---|---|---|---|
| 1 | `tf-small` recipe given as "E6 without `--rollout-burn`" would train with `--rollout-steps 10`; phase 06 used 5 | Yes: `_scripts/p06/train.sh` has `--rollout-steps 5` | §3.3 gives the full command |
| 2 | `calibrate_pcal.sh` runs `pcal_check.py` against stage O files that exist for seeds 0–2 only (`set -e` stops it) | Yes: the script's last line | §3.3 replacement check for seeds 3–5 with known-good/bad; `VALC` named; M-risk / M4 limited to seeds 0–2 |
| 3 | Scoring R1 on seeds 0–5 mixes the seeds that raised the question with the test of it | Accepted | R1 on seeds 3–5 alone; 0–2 and 0–5 descriptive |
| 4 | Seed s of a transformer and seed s of the GRU are unrelated, so index pairing with the GRU is arbitrary | Accepted | Rule v2 only for same-lineage pairs; GRU comparisons descriptive with all cross-pairings |
| 5 | R2 ("no difference or seed-dependent") is close to unfalsifiable | Accepted | R2 split into timeouts persist, collisions not above, success not "improvement", thresholds justified |
| 6 | M4 (risk ratio) is nearly certain from E9's a, b alone, so it cannot attribute | Accepted | M4 descriptive, out of attribution; M5 (near-hover plan share) added |
| 7 | Attribution gaps: "risk term" did not need M1; no nofb outcome counts; hover candidate can win on score; `tf-small-nofb` had no prediction | Yes: `actions[1].zero_()` in `CEMPlanner.act` | M1 required; paired nofb counts; M5; M6 for the control |
| 8 | No fallback criteria when drop items shrink k | Accepted (cf. phase 07 S7) | §3.4 drop consequences, R2 k = 3 counts |
| 9 | Were any M-log quantities seen before the predictions? | Answered | §4 opening paragraph: none computed; T-M refuses without the predictions commit as ancestor |
| N1 | Rule v1 count for k = 6 unstated | Accepted | 4 of 6 |
| N2 | M1 denominator undefined | Accepted | rows in `steps.csv` for that course |
| N3 | R9 had no pass level | Accepted | ≥ 10 of 12, count reported |
| N4 | Phase 07 `fly.sh` exits 9 without a bench row for the checkpoint | Yes: `fly.sh` latency-gate line | Seeds 3–5 mapped to seed 0's bench row |
| N5 | Variant test too weak | Accepted | asserts `risk_threshold == 1.0` and `fallbacks_risk == 0` |
| N6 | §6 omitted the smokes | Accepted | all smokes listed |
