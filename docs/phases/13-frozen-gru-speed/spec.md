# Phase 13: training speed with the frozen GRU world model (spec rev 2, 2026-12-04)

Branch `yikai-frozen-gru-speed`, cut from `yikai-dream-speed` 9b43f25. That branch is local main b89277b plus 24
phase 12 commits; the merge-base is b89277b, so no rebase is needed.
Scope decision (user, 2026-12-04): **salvage phase 12** instead of rebuilding it. Phase 12r (SuperMimic
reproduction) is paused at T7 on `yikai-supermimic` 508e6cb.

## 1. Question
The TA asked (2026-12-04): how fast can a policy be trained using the learned model we already have? Three arms
are compared, measured both by wall-clock time and by real-simulator transitions:

| Arm | Trains in | How |
|---|---|---|
| **P-sim** | PyBullet | SB3 PPO |
| **P-wm** | Frozen GRU | SB3 PPO on imagined rollouts |
| **B-wm** | Frozen GRU | BPTT (analytic policy gradients through the model) |

All arms are then judged on real PyBullet flights on one shared fresh course set.

## 2. Evidence (opened 2026-12-04; verified by the adversarial review)
- Phase 12's spec (`docs/phases/12-dream-speed/spec.md`, rev 2, approved 2026-12-03) asks exactly this question.
  Its plan status table shows T0–T16 done and T17 (fresh flights) and T18 (scoring) as todo.
- **Setup:**
  - Frozen GRU: `runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt`, loaded by
    `dreamnav/model.py::load_world_model`, trained on 400,242 transitions in 1529 s.
  - Task: challenge + subgoal (S0 passed, gp 0.553, `runs/phase12/task.json`).
  - Shared budget: 1665 s (`runs/phase12/budget_seconds`).
- **Runs (T13–T15):** 3 seeds per arm.
  - P-sim: 2,015,232 simulator transitions each.
  - P-wm: 12.45–12.90M imagined transitions.
  - B-wm: 193.5–284.3M imagined transitions.
- **C flights (T16):** 117 flights on C (val 1350000–1350049, 50 courses, spent), all OK.

  | gp on C | P-sim | P-wm | B-wm |
  |---|---|---|---|
  | final | 0.928 / 0.980 / 0.986 | 0.519 / 0.695 / 0.713 | 0.156 / 0.129 / 0.159 |
  | best | — | — | 0.806 / 0.877 / 0.833 |

- **Reported numbers:**
  - D0: dream crash rate per step 0.00112 against 0.00701 logged (6.3× under); 24.6% of windows end implausible.
  - P1: P-sim 1,969 transitions/s against P-wm 176k/s at 1024 envs.
  - P5: median update share 0.820.
  - P6: median implausible-exit rate 0.091.
- **Registered:**
  - P0–P7 in `docs/phases/04-data-and-world-model/predictions.md` Part 21.
  - Span 1420000–1420149 in `data/planned-ranges.json`. None of the 297 `summary.json` files starts in it.
- **Pinned tooling** (`_scripts/p12/` is not under git; sha256 first 16 hex):

  | File | sha256 |
  |---|---|
  | `score12.py` | 5f5476d65022a0a9 |
  | `fly.sh` | ace007889fc1b60c |
  | `check_flight.py` | 8f54b52a08d4af15 |
  | `fly_batch.sh` | b6c7f207924478bd |
  | `pred.inc` | 99cb4e482cc70318 |

  They are re-hashed before scoring, and any change is a recorded deviation.
- **Why phase 12 stopped:** its spec called B-wm "SuperMimic-style" without SuperMimic's online refit (memory
  `feedback-reproduce-paper-method-exactly`), and the user judged the phase off-target. On 2026-12-04, after the
  TA asked for the frozen-GRU training-speed comparison, the user chose to salvage it. "SuperMimic" appears 8 times
  in that spec and 0 times in its plan, code or predictions.

## 3. Scope

### 3.1 Framing correction
- B-wm is relabelled **"BPTT through the frozen GRU"**: a deterministic policy, analytic gradients over H = 16
  imagined steps, a TD(λ) critic and no model refit. Phase 13 claims to reproduce **no paper**.
- `results.md` carries a short note on how B-wm differs from SuperMimic. Phase 12r is the faithful attempt.
  - **Model structure (user, 2026-12-04).** SuperMimic's model is an MLP whose output *is* the predicted next
    state: the only thing carried between imagined steps is a physical state. Our GRU carries a 128-d hidden state
    h alongside its predicted observation, so BPTT gradients flow through h as well. The policy can therefore steer
    h into regions no real trajectory visits, and exploit the frozen model through a channel that has no physical
    meaning.
  - **Training regime:** H 16 vs 32; no online refit; the GRU is frozen and trained offline on data from other
    controllers.
- **Candidate mechanism.** B-wm's peak-then-collapse (§2) fits exploitation through h. Diagnostic D1 (§3.7) tests
  it on a correlational basis; phase 12r Part 2's S-mlp vs S-gru arms remain the causal test.

### 3.7 Diagnostic D1: hidden-state drift (user, 2026-12-04; report-only, no flights, no training)
- **Real reference:**
  - Run the frozen GRU teacher-forced over the logged flights of D0's 2,000 challenge windows (same seed), and
    collect every h_t after the 5-step burn-in.
  - Fit mean μ and covariance Σ on a random half (the fit half; Σ ridge 1e-4·I). The other half is held out.
- **Imagined states:**
  - For every `ckpt-t*` and `ckpt-final` of bwm-s{0,1,2}, and of pwm-s{0,1,2} as a control (PPO through the same
    GRU, no gradient through h), roll the checkpoint's policy in `DreamVecEnv` for 16 steps.
  - Use a fixed set of 1,024 start windows drawn from the held-out half, the same windows for every checkpoint.
  - Collect h at each step.
- **Metrics per checkpoint:**
  - median and 90th-percentile Mahalanobis distance of imagined h to (μ, Σ);
  - median Euclidean distance to the nearest held-out real h, normalised by the median nearest-neighbour distance
    among held-out real h.
  - The same metrics on held-out real h give the in-distribution reference level.
- **Pre-declared reading (report-only, no verdict in the P list):**
  - **Support:** for each B-wm seed, the distance at the collapsed `ckpt-final` exceeds the distance at `sel`, and
    the Spearman correlation between distance and C gp over that seed's curve points is negative. This must hold
    in ≥ 2 of 3 seeds.
  - **Weakened:** this holds in ≤ 1 seed.
  - P-wm is the contrast: if P-wm drifts just as far without collapsing, drift alone does not explain the collapse.
- **Output:** `runs/phase13/d1.json`, one line in `results.md`, and the curve drawn on figure 4 (B-wm curves) as a
  second axis, so the figure count stays at 5.
- **Implementation:** `scripts/phase13_d1.py`, with pure distance functions TDD'd: Mahalanobis on a hand-computed
  2-d fixture, a nearest-neighbour fixture, and normalisation. Known-good: held-out real h scores near the
  reference level. Known-bad: Gaussian noise added to real h scores higher.
- The phase 12 spec stays as the pre-registration record. A dated note at its top withdraws the "SuperMimic-style"
  label and points here.

### 3.2 Pre-registered measurement (unchanged from phase 12)
Computed by the pinned `score12.py` and by `scripts/phase12_rules.py`:
- target T;
- crossings (two consecutive grid checkpoints ≥ T);
- wall-clock and simulator transitions to crossing, the transitions counted both ways (marginal 0; total 460,564
  plus world-model training and calibration time);
- P0–P7;
- env return as a secondary curve (Part 21).

Confirmation flights fly **each run's `ckpt-final`**.

**Reporting P7 (user, 2026-12-04).** T = 0.8 × median(0.960, 0.945, 0.982) = 0.768, and all three P-wm seeds are
censored (P-wm max 0.753). P7's condition (a P-wm crossing to compare against) therefore never arises. P7 is
reported as **"not testable (no P-wm seed reached the target)"**, with the literal output of
`phase12_rules.p7` (`holds: False`) printed beside it. The rule is not edited.

**Total-accounting wall-clock (added).** Next to marginal wall-clock to crossing, report total = marginal + 1529 s
of GRU training + calibration time (from its run record). Data-collection wall-clock is added if recorded;
otherwise it is disclosed as not counted.

### 3.3 Amendment A: checkpoint selection on C (post hoc, disclosed, fixed now)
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

### 3.4 Fresh flights (phase 12 T17 plus Amendment A)
- Span 1420000–1420149 (`--layout-offset 420000`), 150 courses, the same for every controller. Each flight passes
  `check_flight.py`.
- **Order** (finding 12):
  1. 9 finals, `gru-A` (`mpc`) and `gru-B` (`mpc+subgoal`), both on GRU seed 0.
  2. Run `score12.py`, and commit its `score.json` copy as the pre-registered artifact.
  3. Then the 7 `-sel` flights.
- **Tooling:**
  - A new `_scripts/p13/fly13.sh` routes `fresh/<run>-sel`. It reads the checkpoint from the committed selection
    table (`docs/phases/13-frozen-gru-speed/selection.json`) and refuses any name not in it.
  - `fly13.sh` and the p13 batch exit non-zero on any refusal. The pinned `fly.sh` is not edited.
  - These routes are validated on known-good and known-bad names before use.
  - **Structural guard:** a `_scripts/p13/PRED` file holds the Part 22 commit SHA. Every fresh and `-sel` flight
    checks that SHA is an ancestor of HEAD, and finals are routed through a p13 wrapper that enforces it.
- **Span gate:** before step 1, no `layout_id` in [1420000, 1420149] appears in any `episodes.csv` under `runs/`,
  `data/` or the WSL `~/p12-*` and `~/p13-*` folders.

### 3.5 Scoring and results
- `scripts/phase13_select.py` is a pure module in git, written TDD. It holds:
  - `select_checkpoint(curve)`;
  - `near_best(curve, se)`;
  - `arm_course_means(flights)`: per-course mean over each arm's 3 seeds;
  - `paired_compare(a, b)`: per-course paired difference over 150 courses, giving the mean, SE and
    wins/losses/ties; it refuses mismatched course sets;
  - `p8(...)`, `p9(...)`, `p10(...)`: the verdicts.
- `scripts/phase13_score.py` is a thin CLI over those functions. It writes `runs/phase13/score13.json`:
  - `sel`, time to near-best, the fresh table (S/C/T/gp) for finals, `sel`, A and B;
  - paired comparisons of arm means against the P-sim arm mean and against gru-B;
  - the seed spread (min/max per arm), reported separately;
  - P8–P10.

  It is validated on a known-good fixture (expected verdicts) and a known-bad fixture (mismatched courses →
  refused), as T9 did for `score12.py`.
- `results.md` includes:
  - P0–P10 verdicts, each with its number and source;
  - D0 and P1;
  - both accountings;
  - Amendment A;
  - a Deviations section;
  - at most 5 figures: (1) gp on C against wall-clock, all 9 runs with T, marginal and total axes; (2) gp on C
    against simulator transitions, total accounting; (3) fresh S/C/T bars for finals, `sel`, A and B; (4) B-wm
    curves with the collapse; (5) the throughput and update-share breakdown.

### 3.6 Phase 12 close-out items carried over (from its T18)
- Append Part 21 outcomes to predictions.md (CRLF kept). Then append Part 22 outcomes.
- Close the phase 12 plan's T17 and T18 status rows as "done in phase 13".
- Goldens and versions: `t0_goldens.sh` + `golden_same.py`, both pairs exit 0.
- Merge to local main (it carries all 24 phase 12 commits). **Do not push**; ask about the fork.
- Memory note, the MEMORY.md line (1420000–1420149 spent), `continuation.md` updated (12r stays paused).

## 4. Predictions: Part 22 (committed before any fresh flight, together with `selection.json`)
P0–P7 (Part 21) stand.
- **P8 (selection generalises, B-wm).** The median over the 3 B-wm seeds of (fresh gp of `sel` − C gp of `sel`) is
  ≥ −0.10. It is falsified if < −0.10. B-wm's peak is narrow, so this is a real test. For P-sim and P-wm the same
  quantity is reported, not judged.
- **P9 (planning beats a policy trained in the same model).** gru-B fresh success > the B-wm `sel` arm-mean fresh
  success (per-course mean over seeds), by the paired comparison. It is falsified if the paired mean difference
  (gru-B − B-wm `sel`) is ≤ 0.
- **P10 (model exploitation persists at the best checkpoint).** The B-wm `sel` arm-mean fresh collision rate ≥ the
  P-sim `sel` arm-mean fresh collision rate. It is falsified if it is lower.

## 5. Acceptance and gates
- `phase13_select.py` tests are written failing first:
  - ties go to the smallest `wall_seconds` and then the grid label;
  - `ckpt-n*` is excluded;
  - `ckpt-final` can win;
  - `near_best` on a plateau fixture;
  - arm-mean pairing on a hand-computed fixture;
  - mismatched courses are refused;
  - each verdict at its boundary (equality).
- Mutants, each of which must go red: argmax → argmin; last tie-break; `ckpt-n` included; pairing on single seeds
  instead of arm means; P9 `>` → `≥`; P10 inverted.
- Full gates after the last code change:
  - `bash ../_scripts/p12/pytest.sh` green, with the count = 808 (the last recorded count, T8; tests unchanged
    since) + the new tests;
  - ruff total ≤ 195 and clean on touched files;
  - the goldens (§3.6).

## 6. Live-smoke checklist (real WSL, real PyBullet)
1. One `-sel` checkpoint per arm flies 5 episodes with `SMOKE=1` (offset 950000) through `fly13.sh`, giving a
   non-empty `episodes.csv`. A known-bad name is refused with a non-zero exit.
2. A guard check: `fly13.sh` refuses when `_scripts/p13/PRED` is not an ancestor.
3. The fresh flights (§3.4), each passing `check_flight.py`.
4. `score12.py` and `phase13_score.py` run end to end on the real outputs, with no REFUSED lines.

## 7. Compute
- 16 policy flights (9 finals + 7 `sel`) at a few minutes each.
- 2 MPC flights at about 13 min each.
- Scoring and figures in under 30 min.
- About 2 h of machine time on the local 4090, inside the 2026-12-11 presentation window.

## 8. Set-aside ledger
- Online refit and the GPU simulator: phase 12r, paused.
- The causal test of whether exploitation through the GRU hidden state causes B-wm's collapse (state-output MLP vs
  GRU): phase 12r Part 2 (S-mlp vs S-gru). Phase 13 gives only D1's correlational reading.

## Approval
Approved by the user 2026-12-04, with two changes folded in above: P7 is reported as "not testable" (§3.2), and
diagnostic D1 is added (§3.7).
- Re-running training on the current machine state: the user chose salvage.
- Early stopping or uncertainty penalties inside B-wm: a remedy, not part of this measurement.
- Multi-leg dreams, imagined-regime recalibration, learned reward and termination heads.
- More seeds, and PPO hyperparameter search.
- Pushing to the fork: asked at merge.

## 9. Risks
- **Selection on 50 courses is noisy** (gp SE ≈ 0.04–0.05). P8 measures this for B-wm.
- **Seed variance dominates B-wm** (C gp at t010: 0.40 / 0.88 / 0.15). Arm means hide it, so the seed spread is
  always reported next to them.
- **The pinned `fly.sh` only routes `fresh/(psim|pwm|bwm)-s[012]`** with `ckpt-final` (fly.sh:14–15), so the
  `-sel` flights need `fly13.sh` (§3.4). `fly_batch.sh` treats a refused route as rc 0 (fly_batch.sh:68–69); the
  p13 batch must not.

## 10. Review fold (rev 2, adversarial review 2026-12-04)
All 17 findings were accepted.
- 1: `fly13.sh` and a non-zero batch exit.
- 2: selection fixed now, with 7 `-sel` flights.
- 3: P9 and P10 replaced by tests that can fail, like with like.
- 4: P8 judged on B-wm only.
- 5: arm-mean pairing plus the seed spread.
- 6: time to near-best with a tie key.
- 7: total-accounting wall-clock, with calibration restored.
- 8: verdicts in tested functions, plus a fixture check.
- 9: the p13 PRED ancestor guard.
- 10: T18 items carried over (§3.6) and env return restored.
- 11: P7 reporting.
- 12: score12 runs before the `-sel` flights.
- 13: hashes pinned.
- 14: baseline 808.
- 15: span gate on `layout_id`.
- 16: framing.
- 17: flight count.
