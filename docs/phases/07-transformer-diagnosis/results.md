# Phase 07 — why the transformer world models flew worse: results

Run 2026-12-01 on branch `yikai-transformer-diagnosis`. Stage O ran on the code of `0eec765`; the T-r
trainings, the T-c calibrations and all flights ran on later commits that change only training flags,
the `calibrate --regime` option and documents (`plan.md`, status table). Spec: `spec.md` rev 2 with
amendments S1–S7; predictions: `predictions.md` part 16, committed (`cf89dde`) before any stage O run,
training or flight.

## 1. Short answer

Of the two no-tuning fixes, the matched rollout regime (T-r, `tf-small-r22`) met the pre-registered
"improvement" rule against the original `tf-small`, so cause (b) is **supported** by the rule fixed in
advance. The support is **strongly seed-dependent**: seeds 0 and 1 improved a lot, seed 2 got
significantly *worse* (29 courses only `tf-small` completed against 3 only `tf-small-r22` completed).
The planner-regime calibration (T-c, `tf-small-pcal`) showed **no difference** from `tf-small`, because
its seeds disagree, and it brought a new failure mode: timeouts (18, 3, 18 of 75). Neither fix closed
the gap to the GRU.

| Model | Arm B successes of 75 (seeds 0, 1, 2) | mean |
|---|---|---|
| GRU (`mixed+mpc-lead5`, shared baseline) | 59, 71, 73 | 67.7 |
| `tf-small` (phase 06 checkpoints, reflown) | 39, 29, 65 | 44.3 |
| `tf-small-r22` (T-r: rollout burn 22, 10 steps) | 68, 64, 39 | 57.0 |
| `tf-small-pcal` (T-c: planner-regime Platt fit) | 46, 68, 50 | 54.7 |

Verdicts by the pre-registered decision rules (arm B, failures; spec §4):

| Comparison | Role | Mean failures below comparison | Seeds significant for / against | Verdict |
|---|---|---|---|---|
| `tf-small-r22` vs `tf-small` | confirmatory (Q9) | 12.7 | 2 / 1 | **improvement** |
| `tf-small-pcal` vs `tf-small` | confirmatory (Q10) | 10.3 | 1 / 1 | no difference shown |
| `tf-small` vs GRU | descriptive (Q8) | −23.3 | 0 / 3 | **worse** |
| `tf-small-r22` vs GRU | descriptive | −10.7 | 0 / 1 | no difference shown |
| `tf-small-pcal` vs GRU | descriptive | −13.0 | 0 / 2 | **worse** |

Offline (stage O, nine phase 06 checkpoints, no flight): no offline measure tracked phase 06 flight
(Q6 failed), the short-context truncation made no difference to the GRU (Q4 held), and the planner-
regime calibration shift is as large for the GRU as for the transformers (Q5 failed).

## 2. Set-up and disclosed narrowings

- Courses: challenge validation span 1370000–1370074 (75 courses), never used before, registered
  (`6a29845`) before any training or flight. Arm B (`mpc+subgoal`) only; 12 flights (four models, three
  seeds), flown one at a time, 17:13–18:19. Every flight holds exactly these 75 ids (checked, live
  smoke 7).
- GRU and `tf-small`: the existing checkpoints, not retrained, reflown on the new courses. Phase 06's
  numbers on 1360000 are not reused for the paired tests.
- T-r (`tf-small-r22`): `tf-small` retrained with `--rollout-burn 22 --rollout-steps 10`, so the
  imagined positions in training (22–31) match the planner's. Same data and recipe otherwise. Only
  17902 of 28436 training windows (0.630) have the 23 or more valid steps needed for any rollout loss;
  the other 37 % train the one-step loss only (S1). This changes burn, step count and the early-stopping
  objective together (§3.5).
- T-c (`tf-small-pcal`): the phase 06 `tf-small` weights with the collision head re-fitted by Platt on
  the planner's imagined steps 1–10 (`calibrate --regime planner`, `subgoal` mode, the two challenge
  validation sets). This changes the calibration data set as well as the regime (§3.5).
- Fixes tested on `tf-small` only (user decision); `tf-large` took part in stage O only.
- Nothing was dropped: the pcal drop rule said "fly" (§4 below) and `tf-small-r22` seed 2 flew.
- No reserved test course was used. No tuning of any kind.

## 3. Stage O — offline diagnostics (nine phase 06 checkpoints)

7464 anchors (5231 regular, 2282 collision-end; the two counts sum to 49 more than the total, so the sets
overlap), 229 distinct collisions, identical anchors
across models; 27 runs, all from `0eec765`, one state normaliser for all nine. `subgoal` mode was kept:
all 321 challenge validation episodes regenerate their goals (known-bad +1e-3 fails). Numbers rank
models on the validation sets that already chose their epochs and fitted their calibrations; they are
not out-of-sample skill (§3.5).

| | Measure | Result |
|---|---|---|
| O1 near step (Q1) | `subgoal` state MSE at k = 1, transformer / GRU mean (GRU mean 0.0919) | `tf-small` 0.936, 0.937, 0.895; `tf-large` 0.878, 0.824, 0.939 — every transformer is **better** than the GRU at k = 1 |
| O1 growth (Q2) | ratio at k = 10 over ratio at k = 1 | `tf-small` 0.923 → 1.089 (growth 1.181); `tf-large` 0.880 → 1.009 (1.146) |
| O2 position (Q3) | rollout MSE k = 1…5, keep-22 → keep-5; gap at k = 1 vs k = 2…5 | `tf-small` s0 0.1368 → 0.1339, s1 0.1402 → 0.1370, s2 0.1335 → 0.1298; gap at k = 1 within ±0.0006, at k = 2…5 0.0037–0.0046 (3 of 3). `tf-large` 2 of 3 (s0 keep-5 worse) |
| O3 context (Q4) | GRU truncated to 22 tokens / full history, h > 22 anchors | 0.99994, 0.99999, 0.99991 |
| O4 calibration (Q5) | \|planner-regime threshold − teacher-forced refit\| | GRU 0.220, 0.191, 0.242; `tf-small` 0.222, 0.234, 0.258; `tf-large` 0.193, 0.221, 0.279 — overlapping |
| O5 tracking (Q6) | Spearman ρ against phase 06 arm B successes (nine checkpoints) | state MSE −0.32; lidar MSE −0.52; collision NLL −0.47; implausible rate +0.88; `best_val_loss` −0.42 — none ≤ −0.6 |
| Cause (f) (Q6b) | `subgoal` vs `waypoint` state MSE; transformer / GRU ratio | `subgoal` is **lower** than `waypoint` for 8 of 9 models (only `tf-large` s0 higher; differences ≤ 0.003); ratio slightly larger in `subgoal` (`tf-small` 1.021 vs 1.016; `tf-large` 0.937 vs 0.926) |

Arm B history length (S2, from the nine phase 06 arm B flights, leg rebuild validated): the share of
steps with more than 22 tokens of history is 0.46–0.47 for the GRU, 0.52–0.62 for `tf-small` and
0.45–0.63 for `tf-large`; 0.98–1.00 of steps are on legs that reach h > 22. So the trimmed window is
the usual planner regime, not an edge case.

Effect sizes are small: the O2 position effect is about 3 % of the MSE, and the O1 growth puts
`tf-small` at most 9 % above the GRU at k = 10.

**pcal drop rule (§4).** Every `tf-small` seed met all three "fly" conditions: imagined-step NLL
planner fit 0.106–0.108 against teacher-forced refit 0.162–0.170 (far more than 2 % better),
|Δa| 0.32–0.40, |Δb| 1.73–1.85. So the T-c flights flew.

Collision labels: 229 positives at each of k = 1–8, 226 at k = 9 and 224 at k = 10 (2282 in all); each
collision is seen from up to 10 anchors, so pooled collision numbers are not independent events.

## 4. Training and calibration of the fixes

T-r (`tf-small-r22`, three seeds trained in parallel, one thread each):

| Seed | Best epoch | Epochs run | Seconds | `best_val_loss` | `best_val_base_loss` |
|---|---|---|---|---|---|
| 0 | 29 | 37 | 881 | 0.3947 | 0.3410 |
| 1 | 35 | 43 | 1006 | 0.3913 | 0.3385 |
| 2 | 30 | 38 | 898 | 0.3944 | 0.3455 |

`best_val_loss` includes the burn-22 rollout term, so it is **not comparable** with phase 06's. The data
were checked equal to phase 06 `tf-small`'s. Latency gate passed: p95 30.4 ms (mean 28.2, max 35.7;
`artifacts/bench-r22.json`).

T-c (`tf-small-pcal`): each seed's (a, b) equals its stage O `subgoal` planner fit exactly (n = 64338
imagined steps, 2282 positive). (a, b, threshold) against phase 06 `world-cal.pt`:

| Seed | pcal a / b / threshold | phase 06 a / b / threshold |
|---|---|---|
| 0 | 0.418 / −1.130 / 0.400 | 0.806 / −2.783 / 0.200 |
| 1 | 0.433 / −1.081 / 0.418 | 0.856 / −2.964 / 0.185 |
| 2 | 0.425 / −0.821 / 0.479 | 0.765 / −2.476 / 0.241 |

The planner-regime fit halves the slope and roughly doubles the risk threshold at every seed.

## 5. Flights

Successes / collisions / timeouts of 75; latency is the mean over episodes of the episode mean, and the
largest episode p95; "miss" is the largest per-episode fraction of steps over 100 ms. From each flight's
`episodes.csv` (`runs/phase07/<flight>/`).

| Flight | Success | Collision | Timeout | Mean ms | Max p95 ms | Max miss | Fallbacks |
|---|---|---|---|---|---|---|---|
| `gru-seed0-B` | 59 | 16 | 0 | 18.2 | 21.3 | 0 | 59 |
| `gru-seed1-B` | 71 | 4 | 0 | 18.2 | 20.8 | 0 | 43 |
| `gru-seed2-B` | 73 | 2 | 0 | 17.2 | 21.1 | 0 | 44 |
| `tf-small-seed0-B` | 39 | 36 | 0 | 26.9 | 32.7 | 0 | 56 |
| `tf-small-seed1-B` | 29 | 45 | 1 | 27.4 | 33.1 | 0 | 814 |
| `tf-small-seed2-B` | 65 | 9 | 1 | 27.3 | 32.7 | 0 | 196 |
| `tf-small-r22-seed0-B` | 68 | 7 | 0 | 27.8 | 33.5 | 0 | 41 |
| `tf-small-r22-seed1-B` | 64 | 11 | 0 | 27.3 | 33.6 | 0 | 81 |
| `tf-small-r22-seed2-B` | 39 | 36 | 0 | 27.4 | 33.6 | 0 | 62 |
| `tf-small-pcal-seed0-B` | 46 | 11 | 18 | 27.9 | 33.5 | 0 | 124 |
| `tf-small-pcal-seed1-B` | 68 | 4 | 3 | 28.0 | 33.3 | 0 | 21 |
| `tf-small-pcal-seed2-B` | 50 | 7 | 18 | 27.9 | 33.3 | 0 | 56 |

No deadline misses in any flight.

**New failure mode: `tf-small-pcal` times out.** pcal has 18, 3 and 18 timeouts; every other flight has
0 or 1. Its collisions are as few as the GRU's (11 / 4 / 7, mean 7.3, against GRU 16 / 4 / 2, mean 7.3,
and `tf-small` 36 / 45 / 9, mean 30.0). Of the 39 pcal timeouts, 5 reached no waypoint, 12 one and 22
two. Planner fallbacks are not elevated (124 / 21 / 56). So pcal trades collisions for stalls: read with
the doubled threshold and halved slope (§4), it plausibly makes the planner more cautious, but that
mechanism was not predicted and is not tested here.

Other things seen, not predicted and not tested: `tf-small` seed 1 again has many fallbacks (814,
almost all "no valid candidate"); the reflown `tf-small` (39 / 29 / 65) is close to its phase 06 result
on other courses (36 / 25 / 55); `tf-small-r22` seed 2 (39) fails by collision, like the original
`tf-small` seeds 0 and 1.

## 6. Paired tests (same seed, same courses; exact two-sided McNemar)

Cells are "courses only the comparison completed / courses only the arm completed".

| Arm vs comparison | Seed 0 | Seed 1 | Seed 2 | Significant for arm | against |
|---|---|---|---|---|---|
| `tf-small-r22` vs `tf-small` (Q9) | 5 / 34, p = 2.4e-6 | 5 / 40, p = 7.9e-8 | 29 / 3, p = 2.6e-6 | 2 | 1 |
| `tf-small-pcal` vs `tf-small` (Q10) | 10 / 17, p = 0.25 | 2 / 41, p = 2.2e-10 | 17 / 2, p = 0.00073 | 1 | 1 |
| `tf-small` vs GRU (Q8) | 29 / 9, p = 0.0017 | 42 / 0, p = 4.5e-13 | 10 / 2, p = 0.039 | 0 | 3 |
| `tf-small-r22` vs GRU | 6 / 15, p = 0.078 | 10 / 3, p = 0.092 | 35 / 1, p = 1.1e-9 | 0 | 1 |
| `tf-small-pcal` vs GRU | 25 / 12, p = 0.047 | 6 / 3, p = 0.51 | 24 / 1, p = 1.5e-6 | 0 | 2 |

Only the Q9 and Q10 rows are confirmatory (three tests each, no correction); the GRU rows are
descriptive (spec §4, multiplicity).

## 7. Predictions Q1–Q10 (6 of 11 failed)

| | Prediction | Outcome |
|---|---|---|
| Q1 | k = 1 transformer state MSE within 15 % of the GRU mean | **failed** — ratios 0.824–0.939; `tf-large` s1 is 17.6 % *below* (better) |
| Q2 | `tf-small` growth k = 10 / k = 1 at least 1.15 (descriptive) | held — 1.181 |
| Q3 | keep-5 lower over k = 1…5 and larger gap at k = 2…5, ≥ 2 of 3 `tf-small` seeds | held — 3 of 3 (effects 0.003–0.005 MSE) |
| Q4 | truncated GRU ≤ 5 % above full history, every seed | held — ratios 0.9999–1.0000 |
| Q5 | every transformer's threshold shift larger than every GRU's | **failed** — GRU up to 0.242; `tf-small` s0 0.222, `tf-large` s0 0.193 |
| Q6 | some offline metric ρ ≤ −0.6, `best_val_loss` not; `tf-large` s0 worst | **failed** — best ρ −0.52 (lidar MSE) |
| Q6b | `subgoal` MSE above `waypoint` for every model, ratio larger in `subgoal` | **failed** — `subgoal` lower for 8 of 9 models; the ratio clause holds |
| Q7 | each GRU seed 3–22 arm B failures (sanity check) | **failed** — 16, 4, 2 (seed 2 below 3) |
| Q8 | `tf-small` fewer successes than the GRU at every seed (descriptive) | held — 39 < 59, 29 < 71, 65 < 73 |
| Q9 | `tf-small-r22` "improves" on `tf-small` (confirmatory) | held — 12.7 fewer failures, 2 of 3 seeds significant for it (one against) |
| Q10 | `tf-small-pcal` "no difference" from `tf-small` (confirmatory) | held — 10.3 fewer failures but 1 for / 1 against |

Q7 is a sanity check: by the spec, the miss flags the course set as easier than expected, not the
models. GRU seed 2 failed only 2 of 75 here against 7 of 75 on phase 06's span.

## 8. What this does and does not show

Attribution by the rules fixed in spec §4:

| Cause | Test | Reading |
|---|---|---|
| (b) rollout regime | Q9 met | **supported** — with the seed caveat below |
| (c) calibration regime | T-c did not meet the improvement rule | not shown |
| (d) short context | Q4 held (truncation does not hurt the GRU) | not shown |
| (e) seed luck vs a worse model | Q6 failed (no offline metric picks `tf-large` s0) | not shown |
| (f) route-subgoal input shift | Q6b failed | not shown |

"Not shown" is never "ruled out".

- **Cause (b) is supported, but by a seed-dependent result.** Two seeds of `tf-small-r22` gained 29 and
  35 courses over `tf-small`; the third lost 26 (29 / 3, p = 2.6e-6). The rule (2 of 3 for and mean ≥ 8
  better) was met; a rule that also counted significant reversals would not have called this an
  improvement. Three seeds cannot say whether seed 2 is a rare bad seed or a common outcome. Against the
  GRU, `tf-small-r22` is "no difference shown" (mean 57.0 against 67.7, seed 2 significant against);
  the gap is not closed.
- **The offline mechanism for (b) is small.** Q3 found the position effect predicted for (b), but it is
  about 3 % of the rollout MSE (O2), and the transformers are no worse than the GRU at k = 1 (O1). That
  small offline effect does not explain flight differences of 20–35 courses. Training on positions 22–31
  also cut the rollout loss to 63 % of the windows (S1), so T-r changed more than the position regime.
- **Cause (c): not shown, and not transformer-specific in any case.** O4 found the planner-regime
  calibration shift as large for the GRU (threshold 0.47 against 0.25 at seed 0) as for the transformers,
  and only `tf-small-pcal` flew. `tf-small-pcal` traded collisions for timeouts (§5); its seeds disagree
  (seed 1 significant for it, seed 2 against).
- **No offline measure tracked flight** (Q6). The implausible rate correlates *positively* with
  successes (+0.88), the opposite of the predicted sign; with nine checkpoints of three model types this
  is a description, not a finding. Cause (a), tuning, still has nothing offline to select on (spec §3.6).
- **Seed spread is again the largest effect.** Every transformer arm has one seed 25–35 courses away from
  its other two (`tf-small` 65 vs 39 / 29, r22 39 vs 68 / 64, pcal 68 vs 46 / 50). The GRU's spread is
  59–73.
- The course set looks easier than phase 06's for the GRU (Q7 missed; GRU mean 67.7 against 63.7), which
  compresses the room for any arm to beat it.
- Stage O ranks models on validation sets that already chose their epochs and calibrations, along
  flown paths (logged actions), not the planner's rejected candidates.

## 9. Process record

- Tests: 513 before the phase, 579 after (66 new). GRU behaviour pinned by the golden flight (five
  courses 1950000–1950004), the bit-identical training golden and the calibration golden, re-checked at
  the branch head (`plan.md`, T11).
- Known-bad mutants (Claude, scratch copies): T2 15 of 16 killed (one equivalent); T4 12 of 12 plus 3
  review mutants; T5 13 of 13; T8 per `plan.md`. Every guard and checker (goals check, leg rebuild,
  golden comparators, `fly.sh` refusals and routing, scoring rule) was checked on a known-good and a
  known-bad input.
- Delegation: T2, T4, T8 code by local Qwen, first try; T5 re-delegated once (plan defect, the sandbox
  has no torch); adversarial review of every diff before commit, review fixes folded by Claude. Delegation
  hygiene fix (`_scripts/p07/qwen_run.sh`) after `qwen-delegate.sh` staged a parked file as deleted.
- Deviations and review notes: `plan.md`, "Deviations / takeovers".
- Artifacts (tracked): `artifacts/stage-o-summary.json`, `artifacts/stage-o/`, `stage_o_report.py`,
  `artifacts/tf-small-r22/`, `bench-r22.json`, `compare-*.json` (15), `score.json`, `score.py`,
  `fly.sh`, `calibrate_pcal.sh`, `pcal_check.py`. Checkpoints and flight folders stay in the git-ignored
  `runs/phase07/`.
