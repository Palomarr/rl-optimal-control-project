# Phase 08 — fresh-course replication, more seeds, and why pcal times out: results

Run 2026-12-01 on branch `yikai-replication-seeds-pcal` (off local main `877a702`). No code under
`dreamnav/` changed (`git diff 877a702 -- dreamnav/` empty). Spec: `spec.md` rev 2; plan: `plan.md` rev 2;
predictions: `predictions.md` part 17, committed (`a0cece0`, `PRED`) before any training, evidence flight
or stage M read. Evidence flights: 27 on the never-flown challenge span 1380000–1380149 (150 courses),
nothing dropped. Stage M: six flights on the spent phase 07 span 1370000–1370074 (75 courses).

## 1. Short answer

- **r22 (question B) did not replicate on fresh seeds.** On seeds 3–5, `tf-small-r22` failed on average
  4 courses *more* than `tf-small` (R1a failed), and seed 3 was significant **against** it (29 courses
  only `tf-small` completed vs 10 only r22 completed, p = 0.0034; R1b held). Over seeds 0–5 the rule v2
  verdict is **seed-dependent** (2 seeds for, 2 against).
- **pcal's timeouts did not persist at the pre-registered rate** (R2a failed: ≥ 10 of 150 at 3 of 6 seeds,
  4 needed). pcal collided no more than `tf-small` at 6 of 6 seeds (R2b held); its success verdict is
  seed-dependent, not "improvement" (R2c held).
- **The phase 05 GRU results replicated** on fresh courses: arm B and arm C are each an "improvement" over
  arm A at 3 of 3 seeds (R3, R4 held).
- **Stage M attribution (exploratory): consistent with the risk term in the plan score.** M1 (risk
  fallback share 0.0), M2 (36 nofb timeouts) and M3 (2 of 3 seeds ≥ 15 % slower) held; M5 (near-hover
  plans) failed at 0.015; the control M6 failed (`tf-small-nofb` lost 6 and 8 courses at seeds 0 and 2).

| Model | Arm B successes of 150 (seeds 0–5) | mean |
|---|---|---|
| GRU (seeds 0–2) | 125, 133, 142 | 133.3 |
| `tf-small` | 77, 49, 115, 136, 142, 123 | 107.0 |
| `tf-small-r22` | 136, 135, 80, 117, 142, 130 | 123.3 |
| `tf-small-pcal` | 101, 136, 97, 142, 143, 129 | 124.7 |

## 2. Set-up and disclosed narrowings

- Rule v2 (spec §4) is primary for same-lineage comparisons; rule v1 (margin 16) is reported beside every
  verdict. Rule v2 was written after seeing phase 07's reversal. GRU comparisons are descriptive only,
  over all cross-pairings.
- Flights ran four at a time (T1 verdict: concurrent flights bit-identical to solo goldens).
- No drop: all 27 T9 names flew by 22:25 against a 23:23 deadline, so R2 uses k = 6.
- Scoring interpretations made by `_scripts/p08/score8.py` (Claude-written), not fixed word for word by
  the spec:
  - R2a "every non-pcal arm B flight" = `gru-B` seeds 0–2, `tf-small` seeds 0–5, `tf-small-r22` seeds
    0–5 (15 flights).
  - R6 / R8 GRU side = `gru-B` seeds 0–2 (the transformer flights are arm B).
  - R1a decided on mean success (equivalent to mean failures on a fixed 150).
  - R3 requires the v2 "improvement" verdict and significance at 3 of 3 seeds.
- Stage M interpretations (`_scripts/p08/mlog.py`, `mrisk.py`, Claude-written):
  - M1 and M5 use the median pooled over all 39 timeout records (18 + 3 + 18); per-seed medians are in
    `runs/phase08/stage-m/mlog.json`.
  - M3 = median pcal `duration_s` ÷ median `tf-small` `duration_s`, over courses both complete, per seed.
  - M6 compares `tf-small-nofb` with the phase 07 `tf-small` flight on the same courses 1370000–1370074.
  - M4 uses the **lower median** (`torch.median`) of `sigmoid(a z + b)` over finite label-0 imagined
    steps.
- The `PRED` refusal known-bad for `mlog.py`, `mrisk.py` and `score8.py` used a parentless commit object
  (`07eba50`); a first attempt with branch `yikai-ppo-budget` was invalid (it is an ancestor of `HEAD`).

## 3. Flights (fresh span 1380000–1380149, success / collision / timeout of 150)

| Flight | s0 | s1 | s2 | s3 | s4 | s5 |
|---|---|---|---|---|---|---|
| `gru-A` | 17/133/0 | 19/108/23 | 17/120/13 | | | |
| `gru-B` | 125/25/0 | 133/17/0 | 142/8/0 | | | |
| `gru-C` | 36/96/18 | 41/33/76 | 49/45/56 | | | |
| `tf-small` | 77/73/0 | 49/101/0 | 115/33/2 | 136/14/0 | 142/8/0 | 123/27/0 |
| `tf-small-r22` | 136/14/0 | 135/15/0 | 80/69/1 | 117/33/0 | 142/8/0 | 130/20/0 |
| `tf-small-pcal` | 101/23/26 | 136/9/5 | 97/18/35 | 142/5/3 | 143/4/3 | 129/4/17 |

All 27 passed `check_flight.py` and share one sorted layout list (live smoke 7).

## 4. Paired tests (same lineage, same courses; exact two-sided McNemar on success)

Cells are courses only the base completed / only the arm completed, then p.

| Comparison | s0 | s1 | s2 | s3 | s4 | s5 |
|---|---|---|---|---|---|---|
| `tf-small` → r22 | 7 / 66, <0.001 | 6 / 92, <0.001 | 46 / 11, <0.001 | 29 / 10, 0.0034 | 8 / 8, 1.0 | 14 / 21, 0.31 |
| `tf-small` → pcal | 19 / 43, 0.0032 | 2 / 89, <0.001 | 34 / 16, 0.015 | 6 / 12, 0.24 | 4 / 5, 1.0 | 14 / 20, 0.39 |
| `gru-A` → `gru-B` | 2 / 110, <0.001 | 1 / 115, <0.001 | 2 / 127, <0.001 | | | |
| `gru-A` → `gru-C` | 3 / 22, <0.001 | 3 / 25, <0.001 | 1 / 33, <0.001 | | | |

| Comparison | seeds | failures below (arm vs base) | sig. for / against | rule v2 | rule v1 |
|---|---|---|---|---|---|
| r22 vs `tf-small` (R1, confirmatory) | 3–5 | −4.0 | 0 / 1 | no difference shown | no difference shown |
| r22 vs `tf-small` (descriptive) | 0–2 | 36.7 | 2 / 1 | seed-dependent | improvement |
| r22 vs `tf-small` (descriptive) | 0–5 | 16.3 | 2 / 2 | seed-dependent | no difference shown |
| pcal vs `tf-small` (R2c) | 0–5 | 17.7 | 2 / 1 | seed-dependent | no difference shown |
| `gru-B` vs `gru-A` (R3) | 0–2 | 115.7 | 3 / 0 | improvement | improvement |
| `gru-C` vs `gru-A` (R4) | 0–2 | 24.3 | 3 / 0 | improvement | improvement |

GRU cross-pairings (descriptive; gap = arm mean failures minus GRU mean, negative = arm fails more):

| Arm vs `gru-B` | pairings | gap | sig. for / against | label |
|---|---|---|---|---|
| `tf-small` (R6) | 18 | −26.3 | 1 / 9 | no difference shown |
| `tf-small-r22` (R8) | 18 | −10.0 | 1 / 6 | no difference shown |
| `tf-small-pcal` (R8) | 18 | −8.7 | 3 / 7 | no difference shown |

## 5. Stage M — pcal timeout mechanism (exploratory, seeds 0–2, courses 1370000–1370074)

Phase 07 pcal timeout courses (from `mlog.json`):

| Seed | timeouts | median risk-fallback share | median near-zero share at 0.02 / 0.05 / 0.10 | max near-zero share | median last-100-row min `min_range` (m) |
|---|---|---|---|---|---|
| 0 | 18 | 0.0 | 0.008 / 0.010 / 0.038 | 0.485 | 0.349 |
| 1 | 3 | 0.0 | 0.003 / 0.007 / 0.025 | 0.007 | 0.452 |
| 2 | 18 | 0.0 | 0.055 / 0.060 / 0.100 | 0.692 | 0.420 |
| pooled | 39 | 0.0 | — / 0.015 / — | | |

No timeout course has a risk fallback (maximum share 0.0) and none has `fallbacks_non_finite` > 0, so
the finite-only near-zero median equals the pooled one (0.015, 39 records). No-valid fallbacks occurred on
2 / 1 / 5 timeout courses; they are not part of M1, which counts risk fallbacks only.

Courses both complete, `duration_s` medians: seed 0 14.4 s → 17.1 s (29 courses, ratio 1.188); seed 1
12.1 → 12.9 (27, 1.066); seed 2 12.55 → 16.95 (48, 1.351).

nofb flights (risk threshold 1.0; success / collision / timeout of 75) and their sources:

| Seed | `pcal-nofb` | phase 07 pcal success / timeout | pair (only source / only nofb, p) | `tf-small-nofb` | phase 07 `tf-small` success | pair |
|---|---|---|---|---|---|---|
| 0 | 44/16/15 | 46 / 18 | 6 / 4, 0.75 | 33/42/0 | 39 | 12 / 6, 0.24 |
| 1 | 68/4/3 | 68 / 3 | 0 / 0, 1.0 | 28/45/2 | 29 | 1 / 0, 1.0 |
| 2 | 50/7/18 | 50 / 18 | 0 / 0, 1.0 | 57/16/2 | 65 | 9 / 1, 0.022 |

M4 (descriptive, lower median, `mrisk.json`), label-0 imagined steps (62 056 finite per seed):

| Seed | teacher median risk | 10-step survival | pcal median risk | 10-step survival |
|---|---|---|---|---|
| 0 | 4.79e-5 | 1.000 | 7.83e-3 | 0.924 |
| 1 | 2.86e-5 | 1.000 | 7.61e-3 | 0.926 |
| 2 | 5.58e-5 | 0.999 | 7.48e-3 | 0.928 |

## 6. Predictions part 17 (R1–R9, M1–M6)

| | Prediction | Outcome |
|---|---|---|
| R1a | r22 mean failures below `tf-small`, seeds 3–5 (confirmatory) | **failed** — 4.0 more failures (means 129.7 vs 133.7 successes) |
| R1b | ≥ 1 of seeds 3–5 significant against r22 (confirmatory) | held — seed 3 (29 / 10, p = 0.0034) |
| R2a | pcal ≥ 10 timeouts at ≥ 4 of 6 seeds, non-pcal ≤ 5 (confirmatory) | **failed** — 3 of 6 (26, 5, 35, 3, 3, 17); non-pcal max 2 |
| R2b | pcal collisions ≤ `tf-small` at ≥ 4 of 6 seeds (confirmatory) | held — 6 of 6 |
| R2c | pcal v2 verdict not "improvement" (confirmatory) | held — seed-dependent |
| R3 | `gru-B` vs `gru-A` improvement, 3 of 3 significant (confirmatory) | held — 115.7, 3 of 3 |
| R4 | `gru-C` vs `gru-A` improvement (confirmatory) | held — 24.3, 3 of 3 |
| R5 | GRU arm B fails ≥ 6 at every seed (descriptive) | held — 25, 17, 8 |
| R6 | `tf-small` vs GRU "worse" over 18 pairings (descriptive) | **failed** — no difference shown (gap −26.3, 9 against, 1 for; 12 against needed) |
| R7 | `tf-small` success span ≥ 23 (descriptive) | held — 93 (49 to 142) |
| R8 | neither r22 nor pcal "better" than GRU (descriptive) | held — both no difference shown |
| R9 | ≥ 10 of 12 phase 07 arm B flights within 0.15 (descriptive) | held — 12 of 12 |
| M1 | median risk-fallback share in pcal timeouts < 0.10 | held — 0.0 |
| M2 | `pcal-nofb` ≥ 20 timeouts over seeds 0–2 | held — 36 (15 + 3 + 18) |
| M3 | pcal median duration ≥ 15 % longer at ≥ 2 of 3 seeds | held — 1.188, 1.066, 1.351 |
| M5 | median near-zero share in pcal timeouts ≥ 0.25 | **failed** — 0.015 |
| M6 | `tf-small-nofb` within 5 successes of `tf-small` at every seed | **failed** — 33 vs 39, 28 vs 29, 57 vs 65 |
| M4 | descriptive | reported in §5 |

## 7. What this does and does not show

- Phase 07's support for cause (b) (r22) does not carry to fresh seeds: seeds 3–5 show no gain and one
  significant reversal; over six seeds r22 is seed-dependent. The matched rollout regime is not a reliable
  fix for `tf-small` on this evidence.
- pcal still times out far more often than any non-pcal arm B flight (max 2), but at fewer seeds than
  predicted: seeds 3 and 4 time out on 3 of 150 each. Its collision reduction is consistent across seeds.
- Stage M attribution by the rule fixed in spec §4: **consistent with the risk term in the plan score**
  (M1, M2 and M3 hold). The risk fallback never fired on a timeout course, and switching it off left the
  timeouts almost unchanged (36 vs 39). Hover-like plans are not the pattern (M5 failed: median near-zero
  share 0.015); pcal flies slower on completed courses at 2 of 3 seeds. M4 shows pcal's label-0 risk 134–266×
  the teacher's, a 10-step survival of 0.924–0.928 instead of ≥ 0.999. This is exploratory and on spent
  courses; nothing is ruled out.
- The control failed: for `tf-small` the fallback does matter at some seeds (seed 2: 9 courses lost vs 1
  gained, p = 0.022), so the "fallback rarely decisive for `tf-small`" premise of M6 does not hold.
- The `tf-small` vs GRU gap persists (26.3 mean failures) but does not meet the strict cross-pairing
  "worse" label, because seeds 3–5 of `tf-small` fly close to the GRU.

## 8. Process record

- Delegation: T4, T5, T6 code by local Qwen (T4 re-delegated once after review); review additions,
  T7–T11 scripts and scoring by Claude. Details: `plan.md`, "Deviations / takeovers".
- Known-bad checks: `score8.py --selftest` 18/18 with three mutants killed (R1 on seeds 0–5, margin 8,
  risk-term branch without M1) and a swapped-order pair known-bad; `mlog.py` known-good 39 records
  (18 / 3 / 18); `mrisk.py` identity error ≤ 2.7e-20 and label-1 medians differ; layout-list check good /
  bad fixtures rc 0 / 1; every T-M script exits 6 without `PRED` as ancestor.
- Final gates: `plan.md`, T11 status row.
- Artifacts (tracked): `artifacts/score.json`, `artifacts/compare-*.json`. Checkpoints, flights,
  `mlog.json`, `mrisk.json` and `variants.log` stay in the git-ignored `runs/phase08/`.
