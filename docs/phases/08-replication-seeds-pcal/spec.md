# Phase 08 — fresh-course replication, more seeds, and why pcal times out: spec (rev 1, 2026-12-01)

Rev 1, before the adversarial review. §9 will hold the review log.

**Scope decisions that are the user's** (drafted as below, listed again in §8): 150 courses rather than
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

- `tf-small` seeds 3, 4, 5 with the phase 06 recipe (E6 without `--rollout-burn`; exact flags copied from
  `_scripts/p06/train.sh` by the plan), then teacher calibration (`calibrate`, default regime) on the
  same calibration data as seeds 0–2.
- `tf-small-r22` seeds 3, 4, 5 with E6, then teacher calibration.
- `tf-small-pcal` seeds 3, 4, 5: `calibrate --regime planner` on the new `tf-small` seeds, with the data
  and options of phase 07 T9 (`_scripts/p07/calibrate_pcal.sh`).

Six trainings in parallel, one thread each. No phase 07 drop rule: pcal is fitted for every new seed.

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
refusals (output exists, `dreamnav` or `scripts` dirty, predictions commit not an ancestor) and
post-flight assertions (`layout_seed_start == 1380000`, 150 rows, 150 distinct ids).

**Four flights at a time**, one thread each (E12, E13). Before the batch, a determinism check flies the
five-course GRU golden while three other flights run and must equal `~/dreamnav-golden/p07/gru-B`,
latency excluded. Latency columns of concurrent flights are not comparable and are not reported.

Droppable, in this order: (1) `tf-small-pcal` seeds 3–5 flights; (2) `gru-C`.

### 3.5 Stage M — pcal timeout mechanism (spent span 1370000–1370074, exploratory)

All on the phase 07 courses, paired with the phase 07 flights. No new courses are spent.

- **M-log (no flight).** From phase 07 `episodes.csv` / `steps.csv`: per-course risk-fallback share
  (`fallbacks_risk` / steps), `duration_s` on courses both `tf-small` and pcal complete (same seed),
  waypoint progress over time, and `min_range` in the last 100 steps of each pcal timeout.
- **M-risk (no flight).** On the stage O imagined steps with label 0 (no collision), the median risk under
  each seed's teacher calibration and under its pcal calibration, from the same logits
  (`dreamnav.planner_regime.imagined_logits`), and the implied 10-step survival.
- **M-flight (6 flights).** Two checkpoint variants written by a script outside the repo (a copy with only
  the calibration metadata changed): `pcal-nofb` (pcal a, b; threshold 1.0, so the risk fallback can never
  fire, since risk ≤ 1) and `tf-small-nofb` (teacher a, b; threshold 1.0) as the matched control. Seeds
  0–2, arm B, 75 courses. A script test checks that the variant differs from its source only in the
  threshold.

### 3.6 Disclosed narrowings

- Six training seeds is still few; seed 3–5 results are one training run each.
- One controller seed; validation split only (test courses are spent or reserved).
- Arms A and C use the final GRU only, three seeds; arm D is not flown (as phase 05).
- Rule v2 (§4) is written **after** seeing phase 07's reversal; it is motivated by that result and
  disclosed as such. Rule v1 verdicts are reported beside it.
- No multiplicity correction across the four confirmatory comparisons (as phases 05–07).
- Stage M is exploratory: the 1370000 courses have carried every phase 07 comparison.
- Concurrent flights: latency not measured; behaviour is latency-independent (E12) and checked (§3.4).
- The new seeds are not re-checked against the r22 latency gate (same architecture as phase 07 T7).

### 3.7 Set-aside ledger (not in this phase)

- Combining the fixes (`r22` + pcal), tuning (cause a), short context (cause d), `tf-large`.
- PPO, arm D, sparse courses, ensembles, longer horizons.
- Why the lead head helps arm B (phase 05 check 10).
- Any new figure: the report is at 5 of 5; results are tables unless the user says otherwise.

## 4. Pre-registered predictions (`predictions.md` part 17, committed before any training or flight)

**Rule v2 (primary).** Paired exact McNemar (`scripts/nav_compare.py`), seed s against seed s, success,
significant at 0.05. With k seeds:

- **Improvement:** mean failures at least 16 below (of 150), **and** significant for it at
  ≥ ⌈2k/3⌉ seeds, **and** significant against it at **no** seed.
- **Worse:** the mirror image.
- **Seed-dependent:** significant for at ≥ 1 seed **and** against at ≥ 1 seed.
- Otherwise "no difference shown".

Rule v1 (phase 07 §4, margin scaled to 16) is reported beside every verdict.

**Confirmatory** (four comparisons):

- **R1 (r22 vs `tf-small`, seeds 0–5).** (a) r22's mean failures are at least 16 below `tf-small`'s.
  (b) The rule v2 verdict is **not** "improvement": at least one seed is significant against r22, or fewer
  than four are significant for it. *Reasoning:* phase 07 seed 2.
- **R2 (pcal vs `tf-small`, seeds 0–5).** The rule v2 verdict is "no difference shown" or
  "seed-dependent". And pcal times out on ≥ 10 of 150 courses at ≥ 4 of 6 seeds, while every non-pcal
  arm B flight times out on ≤ 5.
- **R3 (phase 05 replication, B vs A, GRU seeds 0–2).** "Improvement", significant at 3 of 3 seeds.
- **R4 (phase 05 replication, C vs A, GRU seeds 0–2).** "Improvement".

**Descriptive:**

- **R5 (sanity).** GRU arm B fails ≥ 6 of 150 courses at every seed. If not, the span is reported as easier
  than expected; the models are not blamed.
- **R6 (phase 07 Q8 replication).** `tf-small` vs GRU (seeds 0–2) is "worse".
- **R7 (seed spread).** `tf-small` successes span ≥ 23 courses (15 %) across its six seeds.
- **R8 (gap).** Neither r22 nor pcal is an "improvement" over the GRU (seeds 0–2).
- **R9 (replication of seeds 0–2).** Each of the twelve phase 07 arm B flights' success rate on the fresh
  span is within 0.15 of its phase 07 rate.

**Mechanism (stage M, exploratory):**

- **M1 (not hovering).** In pcal timeouts, the median per-course risk-fallback share is < 0.10.
- **M2 (fallback off does not fix it).** `pcal-nofb` times out on at least half as many courses as pcal
  (summed over seeds 0–2: ≥ 20 of 39).
- **M3 (slow).** On courses both `tf-small` and pcal complete (same seed), pcal's median `duration_s` is
  ≥ 15 % longer, at ≥ 2 of 3 seeds.
- **M4 (risk floor).** On label-0 imagined steps, the median pcal risk is ≥ 3× the median teacher risk, at
  every seed.

Attribution, fixed now: if M2, M3 and M4 hold, the timeouts are reported as **consistent with the risk
term in the plan score** (higher risk on safe steps devalues progress via `survival`). If M1 and M2 fail
(pcal hovers and `pcal-nofb` mostly completes), they are **consistent with the risk fallback**. Any other
pattern is reported as "mixed", with the numbers. Nothing is "ruled out".

## 5. Acceptance and gates

- Full test suite green; baseline at `877a702` measured by T0 (phase 07 ended at 579 passed). New tests:
  `tests/test_phase08_ranges.py`, the stage M variant-script test.
- No change under `dreamnav/` is planned. If one becomes necessary, the phase 07 GRU flight, training
  and calibration goldens must stay identical.
- Every guard and checker (range test, post-flight assertions, scoring rule v2, variant-script check) is
  run against a known-good and a known-bad fixture before it is trusted.
- `python tools/port-guard.py` clean for this project (no ports are used).

## 6. Compute and time

| Step | Count | Estimate |
|---|---|---|
| Trainings (six parallel) | 6 | about 17 min wall (E5) |
| Teacher calibrations + pcal fits | 9 | under 15 min (phase 07 live smoke 3: 74–95 s per planner-regime replay) |
| Fresh-span flights (150 courses ≈ 2 × E4) | 27 | serial ≈ 5.2 h (gru-B/A ≈ 6 min, gru-C ≈ 10 min estimated, tf-small ≈ 10, r22 ≈ 9, pcal ≈ 22); four at a time ≈ 1.5–2 h |
| Stage M flights (75 courses) | 6 | ≈ 50 min serial |
| Stage M offline analysis | — | minutes |

Arm A and C flight times on challenge were not measured in a file opened here; the 6 and 10 min figures
are estimates (C has 25–28 timeouts per 75 at seeds 1–2, E11).

## 7. Live-smoke checklist (real WSL runs, never mocked)

1. Span smoke: all 150 ids of 1380000–1380149 generate with a route.
2. One-epoch training smoke of `tf-small` seed 3 and r22 seed 3; checkpoints load.
3. pcal fit for seed 3 reproduces deterministically (two runs equal).
4. Concurrency determinism: GRU golden under load equals `p07/gru-B`.
5. One five-course flight per controller (`mpc`, `mpc+veto`, `mpc+subgoal`) through `_scripts/p08/fly.sh`
   on a scratch output.
6. `pcal-nofb` five-course flight: `fallbacks_risk` is 0 on every course.
7. After the batch: 27 summaries present, identical 150-id lists.

## 8. Risks and open points

- **For the user:** (i) 150 vs 75 courses (75 halves the flight time; §3.2 argues for 150); (ii) four
  concurrent flights vs one at a time; (iii) include arms A/C (9 flights, about 1 h serial); (iv) rule v2
  as primary vs phase 07's rule.
- 1380000–1380149 may contain ids that do not generate; the span smoke decides, and a failing span moves
  to the next free block before registration.
- Arm C with `--step-log` at 150 courses writes large step logs; `C:` has 2.6 TB free.
- The phase 06 `tf-small` training flags must be copied exactly from `_scripts/p06/train.sh`.

## 9. Review log

Pending (adversarial review of rev 1).
