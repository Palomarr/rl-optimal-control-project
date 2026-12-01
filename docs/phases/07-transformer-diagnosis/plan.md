# Phase 07 — why the transformer world models flew worse: task plan (rev 2)

Spec: `spec.md` rev 2 (`83d5fb0`), approved 2026-12-01 with both scope choices kept: tuning is set aside,
and the fixes are tested on `tf-small` only. The spec amendments found while planning are drafted as spec
§10 "Amendments (pending user approval)" and summarised under "Spec amendments" below; they gate T1's
`PRED` commit. Rev 2 folds in the adversarial plan review (see "Review log"). Branch `yikai-transformer-diagnosis`. Nothing is pushed; `origin` is never touched.
State lives in the status table below; update it in the same commit that closes a task.

## Status

| Task | What | Owner | Status |
|---|---|---|---|
| T0 | Baseline, re-check goldens at HEAD, calibration golden | Claude | done 2026-12-01 at `df58d49`. Baseline **513 passed**. GRU flight golden `~/dreamnav-golden/p07/gru-B` equals p06's (`steps.csv` 471 rows, 23 columns); `compare_golden.py` passed on itself and failed on a flipped `success` cell. Training golden `p07/smoke-train-a` (from `p06/smoke-data`) equals p06's (14 tensors); `compare_world.py` failed on one changed weight. Calibration golden (new) `p07/cal-a` = `cal-b` for both `cal-gru0.pt` (16 tensors) and `cal-tfs0.pt` (49 tensors), so calibration is deterministic and no 1e-12 fallback was needed; `compare_ckpt.py` failed on `collision_a` + 1e-9. GRU seed 0 calibration: a 0.70838, b −2.42410, threshold 0.23230 |
| T1 | Course span 1370000–1370074, range-doc fixes, predictions part 16 (gate: spec §10 S1–S7 user-approved) | Claude | done 2026-12-01. Red: `tests/test_phase07_ranges.py` 2 failed (KeyError (1370000, 1370074); assert False). **Live smoke 1 passed:** `75/75 generate with a route`; known-bad (`layout_id == layout + 1`) failed. Registered at `6a29845` (`Register phase 07 courses`): `planned-ranges.json` + phase 07 row and the 1340000–1340049 probe row (challenge only, as `seed-ranges.md` says); `seed-ranges.md` + 1370000 row, 1950000 row fixed, phase 07 sentence; `check_ranges` exit 0; CRLF kept; full suite **515 passed**. Gate: §10 approved at `df58d49` (user: "approve plan and S1–S7"), an ancestor of PRED. **`PRED` = `cf89dded54eefb58565668f37f4c3a5abc35cd2d`** (`Register predictions for the transformer diagnosis`; set-up, §10 verbatim, §4 verbatim; spec read from the committed blob). Not yet written into `fly.sh`/`stage_o.sh`: those scripts are created in T6/T10 |
| T2 | `dreamnav/planner_regime.py` (replay, subgoal substitution, anchors, rollout) | tests Claude, code Qwen | done: 30 tests; 15/16 known-bads killed (#11 equivalent); Qwen first try |
| T3 | Live check: subgoal replay against a real arm B flight; leg rebuild from `steps.csv` (S2) | Claude | done: (a)–(c) pass on 5 episodes / 471 steps; checker known-bads fail (subgoal_x +1e-3: 1 mismatch; rolled positions: 6); leg rebuild 0/471 disagreements, shifted copy 283; subgoal mode KEPT |
| T4 | `scripts/planner_regime_eval.py` (metrics, strata, Platt report) | tests Claude, code Qwen | done: adversarial review no blockers; review fixes folded (Claude): 13 tests; 12/12 known-bads + 3 review mutants (keep/truncate swap, drop either) killed; Qwen first try |
| T5 | `--rollout-burn` in `batch_loss` / `train_world` / CLI | tests Claude, code Qwen | done: adversarial review no blockers/should-fix; NITs 1 (burn with `rollout_steps < 1` rejected) and 2 (no-lead default path vs legacy copy, steps 0/5/7, length 8) folded by Claude, red first; NIT 3 skipped; 10 tests; 13/13 known-bads killed; training golden bit-identical after the nits; full suite 568; Qwen re-delegated once (plan defect, see Deviations) |
| T6 | Stage O runs O1–O5, the pcal drop decision | Claude | done 2026-12-01 at `0eec765`. **Goals check:** 321/321 VALC episodes match (rc 0); known-bad (goals +1e-3) fails (rc 1) → `subgoal` mode kept. `stage_o.sh` refusals validated (fake PRED, dirty evaluator, stale stub → exit 3; finished file → `skip`). **Live smoke 3:** GRU s0 74 s, `tf-small` s0 95 s; anchors 7464 (5231 regular, 2282 collision-end), 229 distinct collisions, positives per k equal across both (229 at k=1–8, 226, 224). 27/27 runs, all `code` = `0eec765`, `std_sha` equal across the nine. Q1 fails (`tf-large` s1 k=1 ratio 0.824; all transformers 0.82–0.94 of GRU, i.e. *better* at k=1); Q2 holds (`tf-small` growth 1.181; `tf-large` 1.146); Q3 holds (`tf-small` 3/3; `tf-large` 2/3; effects ≈0.003–0.005 MSE); Q4 holds (truncated/full 1.000 at all seeds); Q5 fails (threshold shift GRU 0.19–0.24, transformers 0.19–0.28, overlapping); Q6 fails (ρ: state −0.32, lidar −0.52, collision NLL −0.47, implausible +0.88, `best_val_loss` −0.42); Q6b fails (`subgoal` MSE is *below* `waypoint` for 8 of 9 models, only `tf-large` s0 above; differences ≤ 0.003; corrected at T11 merge, see `results.md`). S2 arm B share h>22: GRU 0.46–0.47, `tf-small` 0.52–0.62, `tf-large` 0.45–0.63; steps on legs reaching h>22 0.98–1.00. **Drop rule: FLY pcal** — every `tf-small` seed meets all three conditions (imagined NLL planner 0.106–0.108 vs teacher refit 0.162–0.170; |Δa| 0.32–0.40; |Δb| 1.73–1.85). Summary `artifacts/stage-o-summary.json` |
| T7 | T-r: train `tf-small-r22` ×3 (smoke first), calibrate, latency gate | Claude | done 2026-12-01 at `173e300`. **Live smoke 4:** one epoch 21.5 s (`OMP_NUM_THREADS=1`) → projected 21.5 × 32 ≈ 11.5 min/run (< 1 h); checkpoint loads with `rollout_burn` 22. **Window share (S1):** 17902 / 28436 training windows (0.630) have ≥ 23 valid steps; the other 37 % get no rollout loss; `window_share.py` fixture 2/6, known-bad (≥ 22) 3/6. Training (3 parallel, one thread each): seed 0 best epoch 29 / stopped 37 / 881 s / `best_val_loss` 0.3947 / base 0.3410; seed 1 35 / 43 / 1006 s / 0.3913 / 0.3385; seed 2 30 / 38 / 898 s / 0.3944 / 0.3455 (`best_val_loss` includes the burn-22 rollout term, so it is **not comparable** with phase 06, spec §3.3). Data check vs phase 06 `tf-small` (`check_data_r22.py`): passed; p06 `check_data.py` known-good passed; known-bad (`train_transitions` + 1) failed. Teacher calibration on `$VAL4` 12–13 s each. **Latency gate passed:** p95 30.4 ms (mean 28.2, max 35.7). JSONs in `artifacts/tf-small-r22/`, `artifacts/bench-r22.json` |
| T8 | `calibrate --regime planner` (**droppable**: skipped if T6 drops pcal) | tests Claude, code Qwen | **done.** Red: 8/8 failed for the missing feature (TypeError `regime`, no `imagined_logits` attribute, CLI `unrecognized arguments`). Qwen first try (run `20261201T164851-f1bd`, `_scripts/p07/t8_block.md`), diff exactly the block; `qwen_run.sh` index empty, `planned-ranges.json` = HEAD. Selection 28 passed; full suite 579 passed. Known-bads (`t8_mutants.py`, scratch `/tmp/p07-t8`): plan #1–#6 plus NaN-not-masked and ensemble+planner all killed; std-before-mask survives (equivalent); no-op control survives. Calibration golden `$G/cal-t8` equal to `cal-a` (gru0 16 tensors, tfs0 49 tensors); known-bad still fails (cal-t8 == cal-a is the guard against old teacher behaviour; `test_teacher_is_the_default_and_unchanged` compares two runs of the new code). Adversarial review: no blockers; SHOULD-FIX 1 and NITs 2–4 folded (see Deviations); mutants rerun, same outcome; full suite 579 passed |
| T9 | T-c: three `world-pcal.pt` (**droppable** with T8) | Claude | **done.** `_scripts/p07/calibrate_pcal.sh` (OMP_NUM_THREADS=1, `--data $VALC`), check `pcal_check.py`. Live smoke 5: every seed equals its T6 `subgoal` planner fit exactly (|Δa| = |Δb| = 0); known-bad (seed 0 checkpoint against seed 1's stage O fit) reports MISMATCH, exit 1. n = 64338, positives = 2282 each. (a, b, threshold) pcal vs phase 06 `world-cal.pt`: s0 0.4178/−1.1302/0.400 vs 0.8064/−2.7831/0.200; s1 0.4326/−1.0813/0.418 vs 0.8557/−2.9645/0.185; s2 0.4251/−0.8209/0.479 vs 0.7648/−2.4763/0.241 |
| T10 | Flights: five-course smoke, then 12 (or 9) arm B flights on 1370000–1370074 | Claude | **done.** `fly.sh` (copied to `artifacts/`): refusals 3/5/6/8 verified before any flight (exit 8 also for seed 3); DRY routing known-good (r22 → `bench-r22.json` + r22 ckpt) and known-bad (`tf-small-*` case first) detected. Live smoke 6: r22 seed 0, 5 courses 1950000–1950004, rc 0, 20 s, outputs complete. 12 evidence flights, all rc 0, 17:13–18:19. Successes/collisions/timeouts: gru 59/16/0, 71/4/0, 73/2/0; tf-small 39/36/0, 29/45/1, 65/9/1; r22 68/7/0, 64/11/0, 39/36/0; pcal 46/11/18, 68/4/3, 50/7/18. Live smoke 7 (`t10_smoke7.py`): 12 summaries present, `layout_seed_start` 1370000, 75 identical `layout_id`s 1370000–1370074. Score (`score.sh`, rule selftest known-good/known-bad pass, `need=1` mutant caught): Q9 improvement (2 of 3 for, seed 2 significant against), Q10 no difference shown, Q8 held (worse, 3 of 3), Q7 **failed** (GRU seed 2 has 2 failures < 3; flags the course set) |
| T11 | Score, `results.md`, predictions marked, final gates, goldens at head | Claude | done 2026-12-01. `results.md` written; part 16 outcomes added to `predictions.md` (Q2, Q3, Q4, Q8, Q9, Q10 held; Q1, Q5, Q6, Q6b, Q7 failed). **Final gates at `b7890c8`** (`_scripts/p07/t11_gates.sh`): full suite **579 passed**; GRU flight golden `gru-B-head` equals `p07/gru-B` (`steps.csv` 471 rows, 23 columns), known-bad (flipped `success`) rc 1; training golden `smoke-train-head` equals `smoke-train-a` (14 tensors); calibration golden `cal-head` equals `cal-a` (`cal-gru0` 16, `cal-tfs0` 49 tensors), known-bad (`collision_a` + 1e-9) rc 1; `python tools/port-guard.py` (Individual Projects): 3 findings, all in other projects (cs336, philosophical-practice), none here; `git status` clean except `.claude/`. Not merged (awaits the user) |

## Order and drop rule

T0 → T1 → T2 → T3 → T4 → T5 → T6 → T7 → (T8 → T9) → T10 → T11.

- T0 must finish before the first code commit.
- T1 (predictions part 16) must be committed before T6 runs anything on validation data. T6 and
  `fly.sh` refuse to run unless the `PRED` commit is an ancestor of HEAD.
- T3 and T6 step 0 (`goals_check.py`) gate T6's `subgoal` mode. If either fails, `subgoal` mode is
  dropped as the spec's disclosed narrowing, and T6 runs `waypoint` only.

Drop order, fixed now:

1. T8, T9 and the three `tf-small-pcal` flights. Dropped only if T6's rule (spec §4, last bullet)
   says so; the rule is evaluated and recorded in T6 **before** T8 starts.
2. The `tf-small-r22` seed 2 flight (T10). If it is dropped, Q9 is judged by the two-seed rule
   pre-registered in part 16 (S7): mean failures at least 8 below **and both** paired tests significant.

Nothing else is droppable. If time runs out before T10, the phase stops and asks.

## Conventions (every task)

- **Scripts.** WSL Ubuntu from the repo root. Command blocks go into script files under
  `C:\Users\Palomar\Desktop\RL&OC\Project\_scripts\p07\` and run from PowerShell as
  `wsl -d Ubuntu -- bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p07/<name>.sh' <args>"`.
  This is the working form found in phase 06; the `&` in the path breaks the plain form. Put any
  Python in a script file, never inline. Each shell script starts with:
  ```bash
  set -euo pipefail
  cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
  PY=~/venvs/dreamnav/bin/python; export PYTHONPATH=.
  G=~/dreamnav-golden/p07; G6=~/dreamnav-golden/p06
  L5=runs/world-v2-matrix/mixed+mpc-lead5; ST=runs/phase05/stopping-table.json
  TF6=runs/phase06/world; R7=runs/phase07
  D="data/flights-local data/flights-challenge data/mpc-train-sparse data/mpc-train-challenge"
  VAL4="data/val-sparse-v2 data/val-challenge-v2 data/val-mpc-sparse data/val-mpc-challenge"
  VALC="data/val-challenge-v2 data/val-mpc-challenge"
  ```
  `_scripts/p07/pytest.sh` is that header plus `$PY -m pytest -q "$@" 2>&1 | tail -15`.
- **Tests.** Tests are Claude's (phase 06 amendment A4). Claude writes the task's literal tests and
  runs them. They must fail **for the right reason**: the import or attribute of the new code is
  missing, not a fixture error. Claude records the red failure line and commits them red
  (`Add failing <x> tests`). Then Qwen writes the code (`Add <x>`). If a test is wrong (not the code),
  Claude fixes the test, records it under "Deviations / takeovers", and never weakens an assertion to
  make a diff pass. One-line commit messages, no trailers.
- **Qwen cannot run tests.** Its sandbox has no torch. Every delegation returns one unverified
  candidate. After each patch Claude runs `pytest.sh <task selection>`, then `pytest.sh` (full suite).
- **What Qwen may edit.** Qwen (`qwen-delegate`) edits only the files its task lists. It must NOT
  touch:
  - any file under `tests/`;
  - `dreamnav/planner.py`, `dreamnav/model.py`, `dreamnav/route_subgoals.py`, `dreamnav/evaluate.py`;
  - `dreamnav/calibrate.py` (except in T8) and `dreamnav/train.py` / `dreamnav/cli.py` (except in T5
    and T8 as listed).

  A wrong diff is re-delegated once with a tighter block. A second failure is taken over by Claude and
  recorded below.
- **Mutable state and delegation (CLAUDE.md parking rule).** `data/**` (except the tracked
  `data/planned-ranges.json`) and `runs/**` (except tracked artifacts) are git-ignored bulk inside the
  project directory. The `qwen-delegate` snapshot copies only tracked and untracked-non-ignored files,
  so that bulk is never in the mount; parking is structural, as in phase 06.

  Two things are still parked by hand **before every delegation**:
  - `data/planned-ranges.json` is tracked and would be in the mount. Move it to
    `~/p07-parked/planned-ranges.json` in the **WSL home** (`/home/<user>/p07-parked`, outside
    `/mnt/c`), and restore it after the patch is applied.
  - Goldens live in `~/dreamnav-golden/p07` and `p06` (WSL home), outside the mount.

  After every delegation, the whole-tree check is `git status --porcelain`. It must list only the
  task's files (plus `?? .claude/`); then restore the parked file and re-check.

  **From T5 on, every delegation goes through `_scripts/p07/qwen_run.sh <block.md>` (Git Bash), never
  `qwen-delegate.sh` directly.** Cause: after the run, `qwen-delegate.sh` does `git add -AN` on the
  real tree, which stages the parked file's absence as a deletion (and `.claude/` as intent-to-add); this
  happened in T2 and T4. The wrapper refuses a non-empty index or a modified `planned-ranges.json`, parks
  it in `~/p07-parked`, delegates, restores it, `git reset`s that path and `.claude`, and exits 5 unless
  `git diff --cached` is empty and the file equals HEAD. Validated with fake delegates
  (`QWEN_RUN_DELEGATE`): known-good (`git add -AN` only) exit 0, index empty; known-bad (also stages a
  README change) exit 5 with the staged file listed.
- **Adversarial review and known-bads.** After each accepted diff, an adversarial-review agent attacks
  the diff before the gates run. Then Claude runs the task's **Known-bads**: mutations in a scratch
  copy under `/tmp/p07-<task>`, never in the shared tree. Each mutant must be killed by a test; a
  survivor gets a test before the task closes.
- **No `--split test` anywhere.** Val smoke ids are 1950000–1950004 (`--layout-offset 950000`). The
  evidence span 1370000–1370074 is flown only by `_scripts/p07/fly.sh` in T10.
- **Every new guard or scan** (compare scripts, `fly.sh` refusals, the T3 checker, `legs_from_steps.py`,
  `goals_check.py`, `stage_o.sh` refusals, the T6 drop-rule script) is validated on a known-good and a known-bad before it is trusted. The result is recorded in
  the status row.

---

## T0 — baseline and goldens at HEAD (Claude)

Run at `83d5fb0` (main code plus docs), before T2's first commit.

1. Baseline: `pytest.sh` → record the count. Expected: 513 passed.
2. GRU flight golden. Copy `_scripts/p06/golden_fly.sh`, `compare_golden.py`, `compare_world.py`,
   `golden_train.sh`, `check_golden.sh` and `check_world.sh` into `_scripts/p07/`, with `G` →
   `~/dreamnav-golden/p07`. Run `golden_fly.sh $G/gru-B`, then `compare_golden.py $G6/gru-B $G/gru-B`;
   it must pass (the code is unchanged since phase 06's head). Re-validate `compare_golden.py`: it
   passes on `$G/gru-B` against itself and fails on a copy with one `success` cell flipped.
3. Training golden. Train from phase 06's `$G6/smoke-data` (not recollected) into `$G/smoke-train-a`
   with the same command as `golden_train.sh`. Then `compare_world.py $G6/smoke-train-a
   $G/smoke-train-a` must pass. Re-validate: it fails on a copy with one weight changed.
4. Calibration golden (new). `_scripts/p07/golden_cal.sh OUTDIR` runs the two commands below, and
   `_scripts/p07/compare_ckpt.py A B` asserts that two checkpoints are equal:
   ```bash
   $PY -m dreamnav calibrate --world $L5/seed0/world.pt --data $VAL4 --output $1/cal-gru0.pt
   $PY -m dreamnav calibrate --world $TF6/tf-small/seed0/world.pt --data $VAL4 --output $1/cal-tfs0.pt
   ```
   `compare_ckpt.py` checks the same key set; every tensor in `["model"]` `torch.equal`; and
   `collision_a`, `collision_b`, `risk_threshold`, `calibration` and every other non-tensor value equal
   with `==`.
   - Run into `$G/cal-a`, then `$G/cal-b`; `compare_ckpt.py` must pass on `cal-a` against `cal-b`
     (calibration is deterministic). If it does not, record that and fall back to comparing the
     `calibration` dict to 1e-12.
   - Known-bad: a copy of `cal-a/cal-gru0.pt` with `collision_a` changed by 1e-9 must fail.

Acceptance:
- the baseline count is recorded;
- all three goldens exist;
- `compare_golden.py`, `compare_world.py` and `compare_ckpt.py` each passed their known-good and failed
  their known-bad.

Nothing to commit except the status row.

---

## T1 — course span, range-doc fixes, predictions part 16 (Claude)

1. **Red test.** Write `tests/test_phase07_ranges.py`, modelled on `tests/test_phase06_ranges.py`:
   ```python
   import importlib.util
   from pathlib import Path


   def load(name):
       spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
       module = importlib.util.module_from_spec(spec)
       spec.loader.exec_module(module)
       return module


   def test_phase07_courses_are_planned_and_overlap_nothing():
       rows = load("check_ranges").collect_planned(Path(__file__).parents[1] / "data")
       by_range = {(row["first"], row["last"]): row for row in rows}
       assert by_range[(1370000, 1370074)] == {"name": "phase 07 transformer diagnosis courses",
                                               "first": 1370000, "last": 1370074, "scenarios": ["challenge"]}
       others = [row for row in rows if (row["first"], row["last"]) != (1370000, 1370074)]
       assert all(row["last"] < 1370000 or row["first"] > 1370074 for row in others)


   def test_the_phase04_probe_span_is_planned():
       rows = load("check_ranges").collect_planned(Path(__file__).parents[1] / "data")
       assert any(row["first"] == 1340000 and row["last"] == 1340049 for row in rows)
   ```
   Run it: both tests fail (KeyError, then the assert). Record that.
2. **Span smoke (live smoke 1).** `_scripts/p07/span_smoke.py` is phase 06's with the range
   1370000–1370075. It must print `75/75 generate with a route`. Known-bad: the same script on a
   deliberately wrong expected id (`assert env.layout_id == layout + 1`) must fail.
3. **Registration.** `_scripts/p07/register_ranges.py`, modelled on phase 06's. It keeps CRLF and
   asserts every anchor string occurs exactly once.
   - `data/planned-ranges.json`:
     - append the row `{"name": "phase 07 transformer diagnosis courses", "first": 1370000, "last": 1370074, "scenarios": ["challenge"]}`;
     - append the missing probe row `{"name": "stage W range-rule probe", "first": 1340000, "last": 1340049, "scenarios": ["challenge"]}`.
       Before adding it, open `seed-ranges.md`'s 1340000 row and copy its scenario list exactly. If
       that row says something other than challenge only, use what it says and record it.
   - `docs/phases/04-data-and-world-model/seed-ranges.md`:
     - add `| 1370000–1370074 | val | challenge | phase 07 transformer diagnosis courses |` after the
       1360000 row;
     - replace `| 1950000 onward | val | reserved for val-split smokes; none run so far |` with
       `| 1950000 onward | val | reserved for val-split smokes; used by the phase 06 and 07 goldens and smokes (1950000–1950004) |`;
     - add a probe sentence for 1370000–1370074 after the phase 06 sentence.

   Then:
   - `$PY scripts/check_ranges.py data --retired data/flights` exits 0;
   - `tests/test_phase07_ranges.py` passes;
   - the CRLF check passes (`raw.count(b"\n") == raw.count(b"\r\n")` for both files);
   - full suite passes (514 or 515).

   Commit: `Register phase 07 courses`.
4. **Amendment gate (hard).** Before step 5, the user has approved spec §10 S1–S7 (the coordinator
   commits `spec.md` with §10 marked approved, recording the approving message). If any amendment is
   rejected or changed, revise §10, this plan and the affected tests first; do **not** write part 16
   against an unapproved §10.
5. **Predictions.** `_scripts/p07/add_part16.py` appends `## Part 16 — transformer diagnosis
   (committed <date>, before any stage O run or flight)` to
   `docs/phases/04-data-and-world-model/predictions.md`. The text is spec §4 verbatim: Q1–Q10 and
   Q6b, the decision rules, the multiplicity note, the attribution rules and the pcal drop rule. It is
   preceded by a set-up paragraph naming:
   - the span and the flight command;
   - the four arms and their checkpoint paths (T7 and T9 paths below);
   - the stage O data (`VALC`), modes, anchors and strata;
   - the approved amendments S1–S7 verbatim from spec §10 (S6 is the metric definitions, S7 the
     two-seed Q9 rule), with the spec commit SHA that approved them.

   Commit `Register predictions for the transformer diagnosis`. Record its full SHA here as
   **`PRED`**; it is also written into `_scripts/p07/fly.sh` and `_scripts/p07/stage_o.sh`.

Acceptance:
- the two commits exist, and the approved-§10 spec commit is an ancestor of `PRED`;
- `PRED` is recorded;
- live smoke 1 is recorded;
- `check_ranges` is clean.

---

## T2 — `dreamnav/planner_regime.py` (tests Claude, code Qwen)

Riskiest task: everything in stage O and T-c rests on this replay matching the planner exactly.

### Interfaces

```python
# dreamnav/planner_regime.py  (new file; imports only numpy, torch and these:)
from .config import EnvConfig
from .data import segments
from .layouts import challenge_layout
from .model import collision_probability
from .route_subgoals import subgoal

HORIZON = 10          # equals MPCConfig().horizon; a test pins it

def plausible(previous, prediction, risk, env_config):
    """Bool tensor [n]: the planner's validity test for one rollout step, exactly as in
    CEMPlanner._member_rollout:
        finite = torch.isfinite(prediction).all(-1) & torch.isfinite(risk)
        ok = (prediction[:, 41:44] - previous[:, 41:44]).norm(dim=-1) < .6
        ok &= prediction[:, 32:35].norm(dim=-1) < 4
        ok &= prediction[:, :32].min(-1).values > -.25
        ok &= prediction[:, :32].max(-1).values < env_config.lidar_range + .5
        return finite & ok
    previous, prediction: [n, 44]; risk: [n]."""

def layout_matches(episode):
    """True iff str(episode.get("scenario", "")) == "challenge", "goals" and "positions" are in the
    episode, and challenge_layout(int(episode["layout_id"]))["goals"] has the same shape as
    episode["goals"] and np.allclose(..., atol=1e-9). Otherwise False. Never raises for a missing key."""

def segment_legs(episode):
    """[(begin, end, leg), ...]: data.segments(episode) in order, leg = 0, 1, 2, ... (the segment's
    ordinal, which is the env's goal_index during that segment)."""

def substituted_observations(episode, begin, end, leg):
    """Returns (observations, subgoals):
    observations: float32 copy of episode["observations"][begin:end] with columns 41:44 replaced, row by
                  row, by (s_tau - positions[tau]), the float64 difference cast to float32 on assignment;
    subgoals:     float64 [end - begin, 3], s_tau for each row.
    path = challenge_layout(int(episode["layout_id"]))["paths"][leg]
    waypoint = np.asarray(episode["goals"][leg], dtype=np.float64)
    arc = 0.0 at begin; for tau in begin..end-1:
        s_tau, arc = subgoal(path, waypoint, np.asarray(episode["positions"][tau], dtype=np.float64), arc)
    (This is RouteSubgoalController.set_context + act, with arc reset when the leg changes.)"""

def anchors(episode):
    """List of dicts, sorted by t, one per distinct t:
    {"begin", "end", "leg", "t", "steps", "regular", "collision_end"} (ints and bools).
    For each (begin, end, leg) in segment_legs(episode):
      regular       = {t for t in range(begin, end - HORIZON + 1, 5)}       # t + HORIZON <= end
      collision_end = {t for t in range(max(begin, end - HORIZON), end)} if bool(episode["collisions"][end - 1]) else set()
      for t in sorted(regular | collision_end): steps = min(HORIZON, end - t)"""

def rollout(model, hidden, observation, actions, a, b, env_config, keep=None):
    """CEMPlanner._member_rollout for n = 1, without the score. Under torch.inference_mode():
      expand = HORIZON if keep is None else model.context - keep
        (keep is not None and the model has no `context` attribute -> ValueError containing "keep")
      h = model.expand_hidden(hidden, 1, expand)
      obs = torch.as_tensor(observation, dtype=torch.float32)[None]          # [1, 44]
      acts = torch.as_tensor(actions, dtype=torch.float32)                   # [K, 4], 1 <= K <= HORIZON
      for k in range(K):
          prediction, logits, h = model.step(obs, acts[k:k + 1], h)
          risk = collision_probability(logits, a, b).reshape(-1)
          ok = plausible(obs, prediction, risk, env_config)
          prediction = torch.nan_to_num(prediction); risk = torch.nan_to_num(risk, nan=1.)
          record prediction[0], logits.reshape(-1)[0], risk[0], ok[0]
          obs = prediction
    Returns {"predictions": float32 [K, 44], "logits": float32 [K], "risks": float32 [K],
             "plausible": bool [K]} as numpy arrays."""

def replay(model, episode, mode, a=1.0, b=0.0, env_config=None, keep=None, truncate=None):
    """mode "waypoint" (logged inputs) or "subgoal" (substituted inputs); any other mode -> ValueError
    containing "mode". "subgoal" and not layout_matches(episode) -> ValueError containing "layout".
    env_config None -> EnvConfig(scenario="challenge").
    For each segment (begin, end, leg) and its anchors in t order:
      inputs = episode["observations"][begin:end] (float32) or substituted_observations(...)[0]
      Walk the history once per segment, under torch.inference_mode(): hidden = None at begin; before
      the anchor at t, every tau < t not yet fed is fed as
          _, _, hidden = model.step(torch.as_tensor(inputs[tau - begin])[None],
                                    torch.as_tensor(episode["actions"][tau], dtype=torch.float32)[None], hidden)
      (this is CEMPlanner.observe_transition's call; a goal change resets to None, which is the per-segment reset).
      If truncate is not None, the anchor's hidden is instead rebuilt from None by the same step call
      over taus max(begin, t - truncate) .. t - 1. The walked hidden is unaffected.
      result = rollout(model, hidden, inputs[t - begin], episode["actions"][t:t + steps], a, b, env_config, keep)
      targets = float32 copy of episode["next_observations"][t:t + steps]
      in "subgoal" mode: targets[:, 41:44] += (subgoals[t - begin] - goals[leg]).astype(float32)
    One record per anchor: the anchor dict | {"h": t - begin, "targets", "labels": collisions[t:t+steps]
    as bool, "validity": sensor_validity[t:t+steps] as bool} | result. The episode is never modified."""

def imagined_logits(model, episodes, mode="subgoal", env_config=None):
    """(torch float32 [N], numpy bool [N]): concatenation of record["logits"] and record["labels"] over
    replay(model, ep, mode, 1.0, 0.0, env_config) for ep in episodes, in episode, anchor and k order."""
```

### Tests (literal; Claude commits these red): `tests/test_planner_regime.py`

```python
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav import planner_regime as pr
from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.layouts import challenge_layout
from dreamnav.model import GRUWorldModel, TransformerWorldModel
from dreamnav.planner import CEMPlanner
from dreamnav.route_subgoals import point_at, subgoal

HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("reference_transformer", HERE / "reference_transformer.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

LAYOUT = 1_950_010
CFG = EnvConfig(scenario="challenge")
MEAN, STD = np.linspace(-.5, .5, 44), np.linspace(.5, 2., 44)


def spread(model, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        model.delta.weight.normal_(std=.3)
        model.collision.weight.mul_(8)
    return model.eval()


def tf(seed=0):
    torch.manual_seed(seed)
    return spread(TransformerWorldModel(mean=MEAN, std=STD, lead_steps=5, d_model=16, layers=2, heads=2,
                                        feedforward=32, context=32), seed + 100)


def gru(seed=0):
    torch.manual_seed(seed)
    return spread(GRUWorldModel(mean=MEAN, std=STD, lead_steps=5), seed + 100)


def episode(lengths=(40, 30), collide=True, seed=3, goals=None):
    layout = challenge_layout(LAYOUT)
    goals = layout["goals"].astype(np.float64) if goals is None else goals
    rng = np.random.default_rng(seed)
    positions, legs = [], []
    for leg, n in enumerate(lengths):
        for i in range(n):
            xy = point_at(layout["paths"][leg], .04 * i) + rng.normal(scale=.03, size=2)
            positions.append([xy[0], xy[1], 1.2 + rng.normal(scale=.02)])
            legs.append(leg)
    positions.append(positions[-1])
    positions = np.asarray(positions, dtype=np.float64)
    total = sum(lengths)
    obs = rng.normal(size=(total, 44)).astype(np.float32)
    nxt = rng.normal(size=(total, 44)).astype(np.float32)
    for t in range(total):
        obs[t, 41:44] = goals[legs[t]] - positions[t]
        nxt[t, 41:44] = goals[legs[t]] - positions[t + 1]          # old goal at a switch, as the env does
    changed = np.zeros(total, dtype=bool)
    edge = 0
    for n in lengths[:-1]:
        edge += n
        changed[edge - 1] = True
    ended = np.zeros(total, dtype=bool)
    ended[-1] = True
    collisions = np.zeros(total, dtype=bool)
    collisions[-1] = collide
    return {"observations": obs, "next_observations": nxt, "actions": rng.uniform(-1, 1, (total, 4)).astype(np.float32),
            "collisions": collisions, "goal_changed": changed, "terminated": ended,
            "truncated": np.zeros(total, dtype=bool), "sensor_validity": np.ones((total, 32), dtype=bool),
            "layout_id": np.array(LAYOUT), "positions": positions, "goals": goals, "scenario": np.array("challenge")}


def planner_hidden(model, inputs, actions):
    planner = CEMPlanner(model, CFG)
    for o, a in zip(inputs, actions):
        planner.observe_transition(o, a)
    return planner.hiddens[0]


def test_horizon_is_the_planners():
    assert pr.HORIZON == MPCConfig().horizon == 10


def test_layout_matches():
    ep = episode()
    assert pr.layout_matches(ep)
    assert not pr.layout_matches(episode(goals=challenge_layout(LAYOUT)["goals"] + 1e-3))
    assert not pr.layout_matches(ep | {"scenario": np.array("sparse")})
    assert not pr.layout_matches({k: v for k, v in ep.items() if k != "goals"})
    assert not pr.layout_matches({k: v for k, v in ep.items() if k != "scenario"})


def test_segment_legs():
    assert pr.segment_legs(episode()) == [(0, 40, 0), (40, 70, 1)]
    assert pr.segment_legs(episode((12, 9, 20))) == [(0, 12, 0), (12, 21, 1), (21, 41, 2)]


def test_substitution_follows_the_route_controller_and_resets_the_arc_per_leg():
    ep = episode()
    layout = challenge_layout(LAYOUT)
    for begin, end, leg in [(0, 40, 0), (40, 70, 1)]:
        observations, subgoals = pr.substituted_observations(ep, begin, end, leg)
        arc = 0.0
        expected = ep["observations"][begin:end].copy()
        for row, tau in enumerate(range(begin, end)):
            s, arc = subgoal(layout["paths"][leg], np.asarray(ep["goals"][leg], dtype=np.float64), ep["positions"][tau], arc)
            np.testing.assert_array_equal(subgoals[row], s)
            expected[row, 41:44] = s - ep["positions"][tau]
        assert observations.dtype == np.float32 and subgoals.dtype == np.float64
        np.testing.assert_array_equal(observations, expected)
        np.testing.assert_array_equal(observations[:, :41], ep["observations"][begin:end, :41])
    # the subgoal really moves (otherwise substitution would be a no-op the test could not see)
    assert np.ptp(pr.substituted_observations(ep, 0, 40, 0)[1][:, 0]) > .1


def test_anchors_regular_and_collision_end():
    got = [(x["t"], x["steps"], x["regular"], x["collision_end"], x["leg"]) for x in pr.anchors(episode())]
    expected = [(t, 10, True, False, 0) for t in range(0, 31, 5)]
    expected += [(t, 10, True, False, 1) for t in (40, 45, 50, 55)]
    expected += [(60, 10, True, True, 1)] + [(t, 70 - t, False, True, 1) for t in range(61, 70)]
    assert got == expected
    no_hit = [(x["t"], x["steps"]) for x in pr.anchors(episode(collide=False))]
    assert no_hit == [(t, 10) for t in range(0, 31, 5)] + [(t, 10) for t in range(40, 61, 5)]
    short = [(x["t"], x["steps"], x["regular"]) for x in pr.anchors(episode((40, 7)))]
    assert short[-7:] == [(t, 47 - t, False) for t in range(40, 47)]


def test_plausible_checks_each_condition():
    previous = torch.zeros(6, 44)
    prediction = torch.ones(6, 44)
    prediction[:, 32:44] = 0.
    risk = torch.full((6,), .1)
    prediction[1, 41] = .61                                   # goal offset jump
    prediction[2, 32] = 4.01                                  # speed
    prediction[3, 5] = -.26                                   # lidar below range
    prediction[4, 7] = CFG.lidar_range + .51                  # lidar above range
    risk[5] = float("nan")
    assert pr.plausible(previous, prediction, risk, CFG).tolist() == [True, False, False, False, False, False]
    prediction[0, 0] = float("nan")
    assert not bool(pr.plausible(previous, prediction, risk, CFG)[0])
    edge = torch.zeros(2, 44)
    edge[0, 41] = .6                                          # exactly .6 is NOT plausible (strict <)
    edge[1, 41] = .59
    assert pr.plausible(torch.zeros(2, 44), edge, torch.zeros(2), CFG).tolist() == [False, True]


class NanLogits:
    def expand_hidden(self, hidden, n, steps):
        return hidden

    def step(self, observation, action, hidden):
        return observation.clone(), torch.full((observation.shape[0],), float("nan")), hidden


def test_nan_risk_becomes_one_and_implausible():
    out = pr.rollout(NanLogits(), None, np.zeros(44, np.float32), np.zeros((3, 4), np.float32), 1., 0., CFG)
    assert out["risks"].tolist() == [1., 1., 1.] and out["plausible"].tolist() == [False, False, False]
    assert np.isnan(out["logits"]).all()


@pytest.mark.parametrize("make", [gru, tf])
@pytest.mark.parametrize("history", [0, 5, 30, 40])
def test_rollout_equals_the_planners_member_rollout(make, history):
    model = make()
    rng = np.random.default_rng(history)
    obs = rng.normal(size=(history + 11, 44)).astype(np.float32)
    act = rng.uniform(-1, 1, (history + 11, 4)).astype(np.float32)
    hidden = planner_hidden(model, obs[:history], act[:history])
    planner = CEMPlanner(model, CFG)
    with torch.inference_mode():
        _, valid, predictions, risks = planner._member_rollout(
            model, hidden, 1.3, -.4, torch.as_tensor(obs[history]), torch.as_tensor(act[history:history + 10])[None], 1, 10)
    ours = pr.rollout(model, hidden, obs[history], act[history:history + 10], 1.3, -.4, CFG)
    np.testing.assert_allclose(ours["predictions"], torch.stack(predictions)[:, 0].numpy(), atol=1e-5)
    np.testing.assert_allclose(ours["risks"], torch.stack(risks)[:, 0].numpy(), atol=1e-6)
    assert bool(np.logical_and.accumulate(ours["plausible"])[-1]) == bool(valid[0])
    assert ours["predictions"].shape == (10, 44) and ours["logits"].shape == (10,)
    np.testing.assert_allclose(1 / (1 + np.exp(-(1.3 * ours["logits"] - .4))), ours["risks"], atol=1e-6)


@pytest.mark.parametrize("keep,history,real", [(None, 30, 22), (None, 5, 5), (None, 40, 22), (5, 30, 5), (5, 3, 3)])
def test_rollout_windows_match_an_explicit_window(keep, history, real):
    model = tf()
    rng = np.random.default_rng(1)
    obs = rng.normal(size=(history + 6, 44)).astype(np.float32)
    act = rng.uniform(-1, 1, (history + 6, 4)).astype(np.float32)
    hidden = planner_hidden(model, obs[:history], act[:history])
    ours = pr.rollout(model, hidden, obs[history], act[history:history + 6], 1., 0., CFG, keep=keep)
    window_obs = [obs[i] for i in range(history - real, history)] + [obs[history]]
    window_act = [act[i] for i in range(history - real, history + 1)]
    for k in range(6):
        with torch.no_grad():
            prediction, logit, _ = ref.reference_outputs(model, torch.as_tensor(np.stack(window_obs))[None],
                                                         torch.as_tensor(np.stack(window_act))[None])
        np.testing.assert_allclose(ours["predictions"][k], prediction[0].numpy(), atol=1e-5)
        np.testing.assert_allclose(ours["logits"][k], logit[0].item(), atol=1e-5)
        window_obs.append(ours["predictions"][k])
        window_act.append(act[history + k + 1] if k + 1 < 6 else act[history])


def test_keep_needs_a_context():
    with pytest.raises(ValueError, match="keep"):
        pr.rollout(gru(), None, np.zeros(44, np.float32), np.zeros((3, 4), np.float32), 1., 0., CFG, keep=5)


@pytest.mark.parametrize("make", [gru, tf])
@pytest.mark.parametrize("mode", ["waypoint", "subgoal"])
def test_replay_equals_the_planner_fed_step_by_step(make, mode):
    model = make()
    ep = episode()
    records = pr.replay(model, ep, mode, 1.3, -.4, CFG)
    assert [r["t"] for r in records] == [x["t"] for x in pr.anchors(ep)]
    for r in records:
        begin, end, leg, t, steps = r["begin"], r["end"], r["leg"], r["t"], r["steps"]
        inputs = ep["observations"][begin:end] if mode == "waypoint" else pr.substituted_observations(ep, begin, end, leg)[0]
        hidden = planner_hidden(model, inputs[:t - begin], ep["actions"][begin:t])
        expected = pr.rollout(model, hidden, inputs[t - begin], ep["actions"][t:t + steps], 1.3, -.4, CFG)
        for key in ("predictions", "logits", "risks"):
            np.testing.assert_allclose(r[key], expected[key], atol=1e-5)
        np.testing.assert_array_equal(r["plausible"], expected["plausible"])
        assert r["h"] == t - begin and len(r["predictions"]) == steps


def test_replay_targets_labels_and_validity():
    ep = episode()
    waypoint = pr.replay(gru(), ep, "waypoint")
    sub = pr.replay(gru(), ep, "subgoal")
    for w, s in zip(waypoint, sub):
        t, steps, begin, leg = w["t"], w["steps"], w["begin"], w["leg"]
        np.testing.assert_array_equal(w["targets"], ep["next_observations"][t:t + steps])
        subgoals = pr.substituted_observations(ep, begin, w["end"], leg)[1]
        shift = (subgoals[t - begin] - ep["goals"][leg]).astype(np.float32)
        np.testing.assert_allclose(s["targets"][:, 41:44], ep["next_observations"][t:t + steps, 41:44] + shift, atol=1e-6)
        np.testing.assert_array_equal(s["targets"][:, :41], ep["next_observations"][t:t + steps, :41])
        np.testing.assert_array_equal(w["labels"], ep["collisions"][t:t + steps])
        assert w["labels"].dtype == bool and w["validity"].shape == (steps, 32)
    assert sum(r["labels"].sum() for r in waypoint) == 10          # the one collision, seen from 10 anchors


def test_truncated_history_rebuilds_from_the_last_tokens():
    model = gru()
    ep = episode((40, 30))
    records = pr.replay(model, ep, "waypoint", truncate=22)
    for r in records:
        t, begin = r["t"], r["begin"]
        start = max(begin, t - 22)
        hidden = planner_hidden(model, ep["observations"][start:t], ep["actions"][start:t])
        expected = pr.rollout(model, hidden, ep["observations"][t], ep["actions"][t:t + r["steps"]], 1., 0., CFG)
        np.testing.assert_allclose(r["predictions"], expected["predictions"], atol=1e-5)
    full = pr.replay(model, ep, "waypoint")
    late = [i for i, r in enumerate(records) if r["h"] > 22]
    assert late and any(not np.allclose(records[i]["predictions"], full[i]["predictions"]) for i in late)


def test_refusals_and_no_mutation():
    ep = episode()
    copy = {k: np.array(v, copy=True) for k, v in ep.items()}
    with pytest.raises(ValueError, match="mode"):
        pr.replay(gru(), ep, "teacher")
    with pytest.raises(ValueError, match="layout"):
        pr.replay(gru(), episode(goals=challenge_layout(LAYOUT)["goals"] + 1e-3), "subgoal")
    pr.replay(tf(), ep, "subgoal", keep=5)
    for k, v in copy.items():
        np.testing.assert_array_equal(ep[k], v)


def test_imagined_logits_pool_every_record():
    model = tf()
    eps = [episode(), episode((25, 30), seed=4)]
    logits, labels = pr.imagined_logits(model, eps, "subgoal", CFG)
    records = [r for ep in eps for r in pr.replay(model, ep, "subgoal", 1., 0., CFG)]
    np.testing.assert_allclose(logits.numpy(), np.concatenate([r["logits"] for r in records]), atol=1e-6)
    np.testing.assert_array_equal(labels, np.concatenate([r["labels"] for r in records]))
    assert logits.dtype == torch.float32 and labels.dtype == bool and labels.sum() == 20
```

Selection: `pytest.sh tests/test_planner_regime.py`.

### Delegation block (to Qwen)

Files: `dreamnav/planner_regime.py` (new) only. The block contains the Interfaces block verbatim.

Instructions for the block:
- Copy the four plausibility lines and the `nan_to_num` lines from `CEMPlanner._member_rollout`
  textually.
- `logits` are recorded raw (before `nan_to_num`); only `risk` and `prediction` are cleaned.
- Do not add parameters, caching across calls, or any `detach`/`no_grad` outside the stated
  `inference_mode`.

### Acceptance

- The selection passes.
- The full suite passes (expected 515 + 30-ish new).
- `git status --porcelain` shows only `dreamnav/planner_regime.py`.

### Known-bads (Claude, scratch copy)

Each must be killed by a test:
1. arc not reset per leg (carried from the previous segment);
2. `leg` taken from `episode["goals"]` index `leg + 1`;
3. positions indexed `tau + 1`;
4. regular stride 4;
5. `range(begin, end - HORIZON, 5)` (off by one);
6. collision-end range starting at `end - HORIZON + 1`;
7. `steps = HORIZON` always;
8. `expand_hidden(hidden, 1, len(actions))`;
9. `keep` mapped to `expand = keep`;
10. history fed including `t`;
11. `truncate` modifying the walked hidden;
12. subgoal targets not shifted;
13. targets shifted by `goals - subgoal` (sign);
14. `plausible` with `<= .6` (killed by the exact-.6 case);
15. risk not `nan_to_num`'d (killed by `NanLogits`);
16. labels taken from `collisions[t + 1 : ...]`.

---

## T3 — live check: subgoal replay against a real arm B flight (Claude)

Inputs: T2 merged. Live smoke for the replay, which the spec's stage O and T-c rest on.

1. `_scripts/p07/t3_fly.sh` flies the five val smoke courses in arm B, logging episodes and steps:
   ```bash
   OUT=/tmp/p07-t3; test ! -e $OUT
   $PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $L5/seed0/world-cal.pt \
     --stop-table $ST --step-log --split val --layout-offset 950000 --episodes 5 --seed 0 \
     --log-episodes $OUT/log --output $OUT/flight
   ```
   If `--log-episodes` writes somewhere other than `$OUT/log/val`, use the real location and record it.
2. `_scripts/p07/t3_check.py LOGDIR STEPS_CSV` reads the logged episodes with `read_episodes`. For every
   episode it checks:
   - (a) `layout_matches(ep)`;
   - (b) `ep["observations"][t, 41:44]` equals `ep["goals"][leg] - ep["positions"][t]` to 1e-4 for
     every step (the logged waypoint frame);
   - (c) for every segment, `substituted_observations(...)[1]` (s_tau) equals the `steps.csv` row's
     `(subgoal_x, subgoal_y, subgoal_z)` to 1e-6, matched on (`layout_id`, `step`) with
     `controller == "mpc+subgoal"` (the logged file order is not assumed to equal the csv `episode`
     column).

   It prints the counts checked and exits nonzero on any mismatch.
3. **Leg rebuild for S2.** `_scripts/p07/legs_from_steps.py STEPS_CSV OUT.csv` rebuilds each
   `steps.csv` row's leg without episode files, using the env's rule (`DreamNavEnv.step`:
   `reached = distance_after < cfg.goal_radius and not collision`). Per (`controller`, `layout_id`) in
   step order:
   - goals = `challenge_layout(layout_id)["goals"]`; leg starts at 0;
   - the csv's `x, y, z` is the position **before** the step (`evaluate.py` takes `position` before
     `env.step`), so the position after step `t` is row `t + 1`'s;
   - leg advances after step `t` iff `np.linalg.norm((goals[leg] - pos_{t+1}).astype(np.float32)) <
     EnvConfig().goal_radius` (collision steps end the episode, so the last row never advances);
   - it writes `layout_id, step, leg, h` (h = steps since the leg began).

   Validation:
   - Known-good: on the T3 flight, the rebuilt `(layout_id, step) → leg` equals the `segment_legs`
     of the logged episodes for every row.
   - Known-bad: a copy of the T3 `steps.csv` with the `x, y, z` columns shifted by one row must
     disagree on at least one leg boundary.
4. Validate the checker:
   - Known-good: the real flight.
   - Known-bad 1: a copy of `steps.csv` with one `subgoal_x` changed by 1e-3 must fail.
   - Known-bad 2: a copy of the logged episode directory, written to `/tmp/p07-t3-bad`, in which one
     episode's `positions` array is shifted by one row (`np.roll(positions, 1, axis=0)`, saved with
     `np.savez`, other keys unchanged), must fail. No checker flag exists for this.

Acceptance: (a)–(c) pass on all five episodes, both checker known-bads fail, and the leg rebuild passes
its known-good and fails its known-bad. If (b) or (c) fails on the real
flight, `subgoal` mode is **dropped**: record it, T6 runs `waypoint` only, and spec narrowing (f) "not
measured" applies. Do not "fix" the replay to match without a new spec amendment approved by the
user.

---

## T4 — `scripts/planner_regime_eval.py` (tests Claude, code Qwen)

### Interfaces

```python
# scripts/planner_regime_eval.py  (new; imports from dreamnav: calibrate.fit_platt, calibrate.one_step_logits,
#   calibrate._read_validation_data, config.EnvConfig, config.MPCConfig, model.load_world_model,
#   model.checkpoint_calibration, model.prediction_difference, planner_regime)

STRATA = ("all", "h_le_22", "h_gt_22")      # h <= 22 / h > 22

def in_stratum(record, stratum): ...        # "all" -> True; "h_le_22" -> record["h"] <= 22; "h_gt_22" -> > 22

def step_metrics(records, std, k):
    """Metrics over the records that have step k (1-based, i.e. record["steps"] >= k), using row k-1:
    error = prediction_difference(torch pred, torch target) (float64 numpy after)
    n                  number of such records
    state_mse          mean over records of mean over channels 32:44 of (error / std)^2
    state_mse_no_goal  same over channels 32:41
    lidar_mse          mean over records with any valid ray of mean over valid rays of error[:32]^2; None if none
    positives          int(sum of labels)
    collision_nll      mean of -(y log p + (1-y) log(1-p)), p = clip(risk, 1e-7, 1 - 1e-7)
    collision_brier    mean of (risk - y)^2
    implausible_rate   mean of (not plausible)
    Returns None if n == 0."""

def summarize(records, std):
    """{"strata": {stratum: {"regular": {str(k): step_metrics(...)}, "all": {...}}  for k in 1..10, None entries kept},
        "rollout_mse": {stratum: {"state", "state_no_goal", "lidar"}}      # S6, the PRIMARY offline metric
            each = mean over REGULAR records in the stratum of (mean over that record's steps of the per-step
            value, per-step values defined exactly as in step_metrics); for "lidar", steps with no valid ray
            are skipped and a record with none is excluded; a value is None if no record contributes.
        "pooled": {stratum: {"n_steps", "positives", "collision_nll", "collision_brier", "implausible_rate"}}
            over ALL records (regular and collision-end) and all their steps, each step weighted once
            (n-weighted over k); same per-step formulas as step_metrics; None if no step.
        "anchors_regular": count of regular records, "anchors_collision_end": count of collision_end records,
        "anchors": len(records), "h_share_gt_22": share of regular records with h > 22 (None if none)}"""

def threshold(a, b):
    """sigmoid(a * log(r / (1 - r)) + b), r = MPCConfig().risk_threshold: dreamnav.calibrate.calibrate's formula."""

def nll(logits, labels, a, b):
    """float(BCE-with-logits(a * z + b, y)), z, y float64."""

def platt_report(logits, labels, teacher_logits, teacher_labels, own_a, own_b):
    """{"planner": {"a", "b", "threshold"}, "teacher_refit": {"a", "b", "threshold"},
        "own": {"a": own_a, "b": own_b},
        "imagined_nll": {"planner": nll(logits, labels, planner a, b), "teacher_refit": ..., "own": ...},
        "positives": int(labels.sum()), "n": len(labels)}
    planner (a, b) = fit_platt(logits, labels); teacher_refit (a, b) = fit_platt(teacher_logits, teacher_labels).
    NaN-logit rule (T2 review NIT 2): before any fit or nll, steps whose planner logit is non-finite are
    masked out of BOTH logits and labels (joint mask); the count is reported as "nan_masked" (int), and
    "n", "positives" and every nll are over the kept steps. The
    teacher pair gets the same mask with its own "teacher_nan_masked". A test feeds one NaN logit and
    asserts the fit equals the fit on the remaining steps and nan_masked == 1."""

def main(argv=None):
    """--world PATH --data DIR [DIR ...] --mode {waypoint,subgoal} [--keep K] [--truncate N]
       [--fit-platt] --output OUT.json
    Refuses an existing --output (exit code 2, message containing "exists").
    model, checkpoint = load_world_model(world); a, b, _ = checkpoint_calibration(checkpoint)
    env_config = EnvConfig(**checkpoint["env_config"]); _, episodes = _read_validation_data(checkpoint, data)
    records = [r for ep in episodes for r in planner_regime.replay(model, ep, mode, a, b, env_config, keep, truncate)]
    out = {"world", "data", "mode", "keep", "truncate", "episodes": len(episodes),
           "distinct_collisions": number of segments whose last step is a collision,
           "code": git HEAD SHA (subprocess `git rev-parse HEAD`)} | summarize(records, model.std numpy)
    with --fit-platt: raw = [r for ep in episodes for r in replay(model, ep, mode, 1., 0., env_config, keep, truncate)];
       out["platt"] = platt_report(np.concatenate(raw logits), np.concatenate(raw labels),
                                   *one_step_logits(model, episodes), a, b)
    Writes JSON (indent 1), prints one line with episodes, anchors and rollout_mse["all"]["state"]."""
```

### Tests (literal; Claude commits these red): `tests/test_planner_regime_eval.py`

```python
import importlib.util
import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav import planner_regime as pr
from dreamnav.calibrate import fit_platt, one_step_logits
from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.model import GRUWorldModel

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("planner_regime_eval", ROOT / "scripts/planner_regime_eval.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)
_spec2 = importlib.util.spec_from_file_location("test_planner_regime", ROOT / "tests/test_planner_regime.py")
fx = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(fx)


def record(h, steps, regular, value, lidar, risks, labels, plausible, valid_rows=None):
    target = np.zeros((steps, 44), np.float32)
    target[:, 32:35] = value
    target[:, 38:44] = value                              # attitude 35:38 stays 0 (no angle wrap)
    target[:, :32] = lidar
    validity = np.ones((steps, 32), bool)
    for row in valid_rows or []:
        validity[row] = False
    return {"t": 0, "h": h, "steps": steps, "regular": regular, "collision_end": not regular,
            "predictions": np.zeros((steps, 44), np.float32), "targets": target, "validity": validity,
            "risks": np.asarray(risks, np.float32), "labels": np.asarray(labels, bool),
            "plausible": np.asarray(plausible, bool), "logits": np.zeros(steps, np.float32)}


STD = np.full(44, 2.)
A = record(10, 2, True, 2., 1., [.2, .5], [0, 1], [True, False])
B = record(30, 2, True, 4., 3., [.1, .9], [0, 1], [True, True], valid_rows=[0])
C = record(30, 1, False, 6., 0., [.8], [1], [True])


def test_step_metrics_literal():
    m = ev.step_metrics([A, B, C], STD, 1)
    assert m["n"] == 3
    assert m["state_mse"] == pytest.approx((.75 + 3. + 6.75) / 3)
    assert m["state_mse_no_goal"] == pytest.approx((6 / 9 * 1 + 6 / 9 * 4 + 6 / 9 * 9) / 3)
    assert m["lidar_mse"] == pytest.approx((1. + 0.) / 2)                  # B's row 0 has no valid ray
    assert m["positives"] == 1
    assert m["collision_brier"] == pytest.approx((.04 + .01 + .04) / 3)
    assert m["collision_nll"] == pytest.approx(-(math.log(.8) + math.log(.9) + math.log(.8)) / 3)
    assert m["implausible_rate"] == 0.
    m2 = ev.step_metrics([A, B, C], STD, 2)
    assert m2["n"] == 2 and m2["positives"] == 2 and m2["implausible_rate"] == .5
    assert m2["lidar_mse"] == pytest.approx((1. + 9.) / 2)
    assert m2["collision_brier"] == pytest.approx((.25 + .01) / 2)
    assert ev.step_metrics([A, B, C], STD, 3) is None


def test_summarize_strata_and_rollout_mse():
    s = ev.summarize([A, B, C], STD)
    assert s["strata"]["all"]["regular"]["1"]["state_mse"] == pytest.approx((.75 + 3.) / 2)
    assert s["strata"]["all"]["all"]["1"]["state_mse"] == pytest.approx(3.5)
    assert s["strata"]["h_le_22"]["regular"]["1"]["state_mse"] == pytest.approx(.75)
    assert s["strata"]["h_gt_22"]["all"]["1"]["n"] == 2
    assert s["strata"]["h_gt_22"]["regular"]["2"]["n"] == 1
    assert s["strata"]["all"]["regular"]["3"] is None
    assert set(s["strata"]["all"]["regular"]) == {str(k) for k in range(1, 11)}
    assert s["rollout_mse"]["all"]["state"] == pytest.approx((.75 + 3.) / 2)
    assert s["rollout_mse"]["all"]["state_no_goal"] == pytest.approx((6 / 9 + 6 / 9 * 4) / 2)
    assert s["rollout_mse"]["all"]["lidar"] == pytest.approx((1. + 9.) / 2)     # B's mean is over its row 1 only
    assert s["rollout_mse"]["h_le_22"]["state"] == pytest.approx(.75)
    assert s["rollout_mse"]["h_gt_22"]["lidar"] == pytest.approx(9.)
    pooled = s["pooled"]["all"]
    assert pooled["n_steps"] == 5 and pooled["positives"] == 3
    assert pooled["collision_brier"] == pytest.approx((.04 + .25 + .01 + .01 + .04) / 5)
    assert pooled["collision_nll"] == pytest.approx(-(math.log(.8) + math.log(.5) + 2 * math.log(.9) + math.log(.8)) / 5)
    assert pooled["implausible_rate"] == pytest.approx(1 / 5)
    assert s["pooled"]["h_gt_22"]["n_steps"] == 3
    assert (s["anchors"], s["anchors_regular"], s["anchors_collision_end"]) == (3, 2, 1)
    assert s["h_share_gt_22"] == .5


def test_angle_error_is_wrapped():
    d = record(10, 1, True, 0., 0., [.5], [0], [True])
    d["predictions"][0, 35], d["targets"][0, 35] = 3.1, -3.1
    wrapped = 2 * float(np.float32(3.1)) - 2 * math.pi
    assert ev.step_metrics([d], STD, 1)["state_mse"] == pytest.approx((wrapped / 2) ** 2 / 12, rel=1e-4)


def test_h_22_is_in_the_low_stratum():
    e = record(22, 1, True, 2., 1., [.5], [0], [True])
    assert ev.in_stratum(e, "h_le_22") and not ev.in_stratum(e, "h_gt_22")
    s = ev.summarize([e], STD)
    assert s["strata"]["h_gt_22"]["all"]["1"] is None and s["h_share_gt_22"] == 0.


def test_threshold_and_platt_report():
    r = MPCConfig().risk_threshold
    assert ev.threshold(1., 0.) == pytest.approx(r)
    assert ev.threshold(.7, -2.) == pytest.approx(1 / (1 + math.exp(-(.7 * math.log(r / (1 - r)) - 2.))))
    rng = np.random.default_rng(0)
    z = rng.normal(size=400)
    y = rng.random(400) < 1 / (1 + np.exp(-(2 * z - 1)))
    tz = rng.normal(size=300)
    ty = rng.random(300) < 1 / (1 + np.exp(-(.5 * tz)))
    rep = ev.platt_report(torch.as_tensor(z, dtype=torch.float32), y, torch.as_tensor(tz, dtype=torch.float32), ty, .9, -.1)
    a, b = fit_platt(torch.as_tensor(z, dtype=torch.float32), y)
    ta, tb = fit_platt(torch.as_tensor(tz, dtype=torch.float32), ty)
    assert (rep["planner"]["a"], rep["planner"]["b"]) == pytest.approx((a, b))
    assert (rep["teacher_refit"]["a"], rep["teacher_refit"]["b"]) == pytest.approx((ta, tb))
    assert rep["teacher_refit"]["threshold"] == pytest.approx(ev.threshold(ta, tb))
    assert rep["own"] == {"a": .9, "b": -.1} and rep["positives"] == int(y.sum()) and rep["n"] == 400
    z32 = z.astype(np.float32).astype(np.float64)
    expected = float(np.mean(np.log1p(np.exp(-(2 * y - 1) * (.9 * z32 - .1)))))
    assert rep["imagined_nll"]["own"] == pytest.approx(expected, rel=1e-6)
    assert rep["imagined_nll"]["planner"] <= rep["imagined_nll"]["own"] + 1e-9


def write_val(root, episodes, first_id):
    directory = root / "val"
    directory.mkdir(parents=True)
    for index, ep in enumerate(episodes):
        np.savez(directory / f"episode-{index:06d}.npz", **ep)
    (directory / "manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig(scenario="challenge")),
                                                         "split": "val"}))
    return root


def test_cli_end_to_end(tmp_path):
    model = fx.gru()
    world = tmp_path / "world.pt"
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig(scenario="challenge")),
                "train_layout_ids": [0], "val_layout_ids": [fx.LAYOUT], "lead_steps": 5,
                "collision_a": 1.2, "collision_b": -.3}, world)
    data = write_val(tmp_path / "d", [fx.episode(), fx.episode((25, 30), seed=4)], fx.LAYOUT)
    out = tmp_path / "o.json"
    run = subprocess.run([sys.executable, str(ROOT / "scripts/planner_regime_eval.py"), "--world", str(world),
                          "--data", str(data), "--mode", "subgoal", "--fit-platt", "--output", str(out)],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    got = json.loads(out.read_text())
    assert got["episodes"] == 2 and got["distinct_collisions"] == 2 and got["mode"] == "subgoal"
    eps = [fx.episode(), fx.episode((25, 30), seed=4)]
    assert got["anchors"] == sum(len(pr.anchors(ep)) for ep in eps)
    loaded, _ = __import__("dreamnav.model", fromlist=["load_world_model"]).load_world_model(world)
    records = [r for ep in eps for r in pr.replay(loaded, ep, "subgoal", 1.2, -.3, EnvConfig(scenario="challenge"))]
    expected = ev.summarize(records, loaded.std.numpy())
    assert got["rollout_mse"]["all"] == pytest.approx(expected["rollout_mse"]["all"])
    assert got["pooled"]["all"]["collision_nll"] == pytest.approx(expected["pooled"]["all"]["collision_nll"])
    raw = [r for ep in eps for r in pr.replay(loaded, ep, "subgoal", 1., 0., EnvConfig(scenario="challenge"))]
    assert got["pooled"]["all"]["collision_nll"] != pytest.approx(ev.summarize(raw, loaded.std.numpy())["pooled"]["all"]["collision_nll"])
    assert got["platt"]["n"] == sum(r["steps"] for r in records) and got["platt"]["positives"] == 20
    pa, pb = fit_platt(*pr.imagined_logits(loaded, eps, "subgoal", EnvConfig(scenario="challenge")))
    ta, tb = fit_platt(*one_step_logits(loaded, eps))
    assert (got["platt"]["planner"]["a"], got["platt"]["planner"]["b"]) == pytest.approx((pa, pb), abs=1e-9)
    # abs 1e-5, not 1e-9: the batched teacher forward differs at float32 rounding when the in-process thread
    # count (other tests set 1) differs from the subprocess's
    assert (got["platt"]["teacher_refit"]["a"], got["platt"]["teacher_refit"]["b"]) == pytest.approx((ta, tb), abs=1e-5)
    assert got["platt"]["own"] == {"a": 1.2, "b": -.3}
    again = subprocess.run([sys.executable, str(ROOT / "scripts/planner_regime_eval.py"), "--world", str(world),
                            "--data", str(data), "--mode", "subgoal", "--output", str(out)],
                           capture_output=True, text=True, cwd=ROOT)
    assert again.returncode == 2 and "exists" in (again.stderr + again.stdout)


def test_platt_report_masks_nan_logits():                     # T2 review NIT 2
    rng = np.random.default_rng(1)
    z = rng.normal(size=200)
    y = rng.random(200) < 1 / (1 + np.exp(-2 * z))
    tz = rng.normal(size=150)
    ty = rng.random(150) < 1 / (1 + np.exp(-tz))
    zn = z.copy()
    zn[7] = np.nan
    rep = ev.platt_report(torch.as_tensor(zn, dtype=torch.float32), y, torch.as_tensor(tz, dtype=torch.float32), ty, 1., 0.)
    keep = np.arange(200) != 7
    a, b = fit_platt(torch.as_tensor(z[keep], dtype=torch.float32), y[keep])
    assert rep["nan_masked"] == 1 and rep["teacher_nan_masked"] == 0
    assert (rep["planner"]["a"], rep["planner"]["b"]) == pytest.approx((a, b))
    assert rep["n"] == 199 and rep["positives"] == int(y[keep].sum())
    assert all(math.isfinite(v) for v in rep["imagined_nll"].values())

def test_nll_clips_certain_risks():                            # known-bad 4 survived the block above
    d = record(10, 1, True, 0., 0., [1.], [0], [True])
    assert 15. < ev.step_metrics([d], STD, 1)["collision_nll"] < 17.          # clip bound, float32 or float64
```

Selection: `pytest.sh tests/test_planner_regime_eval.py tests/test_planner_regime.py`.

Delegation: files `scripts/planner_regime_eval.py` (new) only. Known-bads:
1. `std` applied to the lidar error;
2. no angle wrap (plain `pred - target`);
3. `state_mse_no_goal` over 32:44;
4. NLL without clipping;
5. `rollout_mse` over all records instead of regular; `pooled` over regular only;
6. `h <= 22` placed in `h_gt_22`;
7. `positives` counted over records instead of labels;
8. `--fit-platt` fitting on calibrated logits (a, b from the checkpoint);
9. existing output overwritten;
10. lidar record mean over all rows instead of rows with a valid ray (killed by B's lidar value);
11. NaN logits not masked before the fit (T2 review NIT 2; killed by `test_platt_report_masks_nan_logits`).

---

## T5 — `--rollout-burn` (tests Claude, code Qwen)

### Interfaces

```python
# dreamnav/train.py
def batch_loss(model, batch, positive_weight, rollout_steps=0, lead_weight=None, return_parts=False,
               rollout_burn=None):
    # rollout_burn None: today's lines exactly:  burn = min(5, obs.shape[1] - 1); count = min(rollout_steps, obs.shape[1] - burn)
    # rollout_burn int:  burn = rollout_burn;    count = rollout_steps
    # nothing else in the function changes (same loss terms, weights, masks and divisor).

def train_world(..., architecture="gru", model_config=None, rollout_burn=None):
    # new argument checks, with the existing ones (before seed_everything and any file access):
    #   rollout_burn is not None and rollout_burn < 1                  -> ValueError containing "rollout_burn"
    #   rollout_burn is not None and rollout_burn + rollout_steps > length -> ValueError containing "rollout_burn"
    # every batch_loss call in train_world passes rollout_burn=rollout_burn as a KEYWORD. There are SIX:
    #   lead_steps set:   (1) training  `loss, base, lead = batch_loss(model, batch, pos_weight, rollout_steps,
    #                                        lead_weight=lead_weight, return_parts=True)`
    #                     (2) validation `val_parts = [batch_loss(model, {k: v.to(device) ...}, pos_weight, rollout_steps,
    #                                        lead_weight=lead_weight, return_parts=True) for batch in val_loader]`
    #                     (3) per-source `val_source_losses = ([float(np.mean([batch_loss(model, ..., pos_weight, rollout_steps,
    #                                        lead_weight=lead_weight, return_parts=True)[0].item() ...`
    #   lead_steps None:  (4) training  `loss = batch_loss(model, batch, pos_weight, rollout_steps)`
    #                     (5) validation `val_losses = [batch_loss(model, ..., pos_weight, rollout_steps).item() ...`
    #                     (6) per-source `val_source_losses = ([float(np.mean([batch_loss(model, ..., pos_weight, rollout_steps).item() ...`
    # T7 trains with --lead-steps 5, so sites (1)-(3) are the ones the evidence uses.
    # training.json gains "rollout_burn": rollout_burn (null by default).
    # the checkpoint gains "rollout_burn" ONLY when rollout_burn is not None (default checkpoints unchanged).

# dreamnav/cli.py, train-world parser: --rollout-burn type=int default=None; passed as rollout_burn=args.rollout_burn.
```

### Tests (literal; Claude commits these red): `tests/test_rollout_burn.py`

```python
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from dreamnav.model import GRUWorldModel, TransformerWorldModel, prediction_difference
from dreamnav.train import batch_loss, train_world

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("ttt", ROOT / "tests/test_transformer_training.py")
ttt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ttt)


def batch(length=32, valid=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(4, length)
    mask[:, :valid] = 1
    return {"observations": torch.randn(4, length, 44, generator=g), "actions": torch.rand(4, length, 4, generator=g) * 2 - 1,
            "next_observations": torch.randn(4, length, 44, generator=g), "mask": mask,
            "collisions": (torch.rand(4, length, generator=g) < .1).float(), "sensor_validity": torch.ones(4, length, 32)}


def model():
    torch.manual_seed(0)
    return TransformerWorldModel(mean=torch.zeros(44), std=torch.ones(44) * 1.5, d_model=16, layers=1, heads=2,
                                 feedforward=32, context=32)


def expected(m, b, burn, steps):
    base = batch_loss(m, b, torch.tensor(1.))
    obs, actions, target, mask = b["observations"], b["actions"], b["next_observations"], b["mask"]
    _, _, hidden = m(obs[:, :burn], actions[:, :burn])
    current, total = obs[:, burn], torch.zeros(())
    for k in range(steps):
        t = burn + k
        current, _, hidden = m.step(current, actions[:, t], hidden)
        err = prediction_difference(current, target[:, t]) / m.std
        valid = torch.cat([b["sensor_validity"][:, t], torch.ones_like(err[:, 32:])], -1) * mask[:, t, None]
        total = total + (err.square() * valid).sum() / valid.sum().clamp_min(1)
    return base + .2 * total / steps


def test_lead_path_with_default_burn_is_todays_code():
    legacy = importlib.util.module_from_spec(spec := importlib.util.spec_from_file_location("legacy", ROOT / "tests/legacy_batch_loss.py"))
    spec.loader.exec_module(legacy)
    torch.manual_seed(1)
    m = TransformerWorldModel(mean=torch.zeros(44), std=torch.ones(44) * 1.5, lead_steps=5, d_model=16, layers=1,
                              heads=2, feedforward=32, context=32)
    b = batch() | {"lead": (torch.rand(4, 32, generator=torch.Generator().manual_seed(2)) < .2).float()}
    for steps in (0, 5):
        new = batch_loss(m, b, torch.tensor(1.), steps, lead_weight=torch.tensor(3.), return_parts=True)
        old = legacy.batch_loss(m, b, torch.tensor(1.), steps, lead_weight=torch.tensor(3.), return_parts=True)
        assert all(torch.equal(x, y) for x, y in zip(new, old))


def test_default_is_todays_burn_five():
    m, b = model(), batch()
    assert batch_loss(m, b, torch.tensor(1.), 5) == batch_loss(m, b, torch.tensor(1.), 5, rollout_burn=None)
    assert torch.allclose(batch_loss(m, b, torch.tensor(1.), 5), expected(m, b, 5, 5), atol=1e-6)


def test_short_windows_keep_todays_clamping():
    m, b = model(), batch(length=8, valid=8)
    assert torch.allclose(batch_loss(m, b, torch.tensor(1.), 5), expected(m, b, 5, 3), atol=1e-6)
    m, b = model(), batch(length=4, valid=4)
    assert torch.allclose(batch_loss(m, b, torch.tensor(1.), 5), expected(m, b, 3, 1), atol=1e-6)


@pytest.mark.parametrize("valid", [32, 20])
def test_burn_22_steps_10(valid):
    m, b = model(), batch(valid=valid)
    got = batch_loss(m, b, torch.tensor(1.), 10, rollout_burn=22)
    assert torch.allclose(got, expected(m, b, 22, 10), atol=1e-6)


def test_imagined_positions_are_22_to_31(monkeypatch):
    m, b = model(), batch()
    seen = []
    original = TransformerWorldModel.step

    def spy(self, observation, action, hidden=None, return_lead=False):
        seen.append(int(hidden[0].shape[1]))
        return original(self, observation, action, hidden, return_lead)

    monkeypatch.setattr(TransformerWorldModel, "step", spy)
    batch_loss(m, b, torch.tensor(1.), 10, rollout_burn=22)
    assert seen == list(range(22, 32))
    seen.clear()
    batch_loss(m, b, torch.tensor(1.), 5)
    assert seen == list(range(5, 10))


def test_train_world_checks_and_records(tmp_path):
    data = ttt.dataset(tmp_path / "a")
    with pytest.raises(ValueError, match="rollout_burn"):
        train_world(data, tmp_path / "x", epochs=1, batch_size=4, length=8, rollout_burn=5, rollout_steps=5)
    with pytest.raises(ValueError, match="rollout_burn"):
        train_world(data, tmp_path / "y", epochs=1, batch_size=4, length=8, rollout_burn=0)
    assert not (tmp_path / "x").exists() and not (tmp_path / "y").exists()
    train_world(data, tmp_path / "d", epochs=1, batch_size=4, length=8)                   # defaults still train
    assert json.loads((tmp_path / "d/training.json").read_text())["rollout_burn"] is None
    assert "rollout_burn" not in torch.load(tmp_path / "d/world.pt", weights_only=True)
    train_world(data, tmp_path / "e", epochs=1, batch_size=4, length=16, rollout_burn=6, rollout_steps=10,
                architecture="transformer", model_config=ttt.TINY | {"context": 16})
    assert json.loads((tmp_path / "e/training.json").read_text())["rollout_burn"] == 6
    assert torch.load(tmp_path / "e/world.pt", weights_only=True)["rollout_burn"] == 6


@pytest.mark.parametrize("lead_steps", [None, 5])
def test_every_call_site_uses_the_burn(tmp_path, monkeypatch, lead_steps):
    import dreamnav.train as train
    calls = []
    original = train.batch_loss

    def spy(model, batch, *args, **kwargs):
        calls.append((torch.is_grad_enabled(), kwargs.get("rollout_burn", "missing")))
        return original(model, batch, *args, **kwargs)

    monkeypatch.setattr(train, "batch_loss", spy)
    data = ttt.dataset(tmp_path / "a")
    other = tmp_path / "b"                      # a second val directory: per-source loaders exist only for >= 2
    ttt.write_split(other, "val", (30, 30), 1_500_000)
    train_world(data, tmp_path / "o", epochs=1, batch_size=4, length=16, rollout_burn=6, rollout_steps=10,
                val_data=[data, other], lead_steps=lead_steps)
    assert json.loads((tmp_path / "o/training.json").read_text())["val_sources"] is not None
    assert {burn for _, burn in calls} == {6}
    assert any(grad for grad, _ in calls) and any(not grad for grad, _ in calls)   # training AND validation
    validation = sum(1 for grad, _ in calls if not grad)
    batches = len(calls) - validation
    assert validation >= 2 and batches >= 1        # val_loader and per-source loader both called


def test_cli_flag(tmp_path):
    data = ttt.dataset(tmp_path / "a")
    run = subprocess.run([sys.executable, "-m", "dreamnav", "train-world", "--data", str(data), "--epochs", "1",
                          "--batch-size", "4", "--sequence-length", "16", "--rollout-burn", "6",
                          "--rollout-steps", "10", "--output", str(tmp_path / "o")],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr[-2000:]
    assert json.loads((tmp_path / "o/training.json").read_text())["rollout_burn"] == 6
```

Before committing red, Claude checks two things:
- `test_every_call_site_uses_the_burn`'s `val_data=[data]` is accepted by `train_world` (the
  validation set overlapping the training layouts may be refused). If it is refused, Claude writes a
  separate val dir with `ttt.write_split(root, "val", ..., 1_000_000)` and records the change.
- The spy test sees `hidden[0]` as the token tensor at every step. Phase 06's training path uses the
  plain `(tokens, caches)` tuple, and Claude confirms it on the red run (the failure must be the
  missing `rollout_burn` keyword, not an index error).
- `tests/legacy_batch_loss.py` is a verbatim copy of `batch_loss` from `83d5fb0` (plus its imports),
  committed with the red tests and never edited after; `git diff 83d5fb0 -- dreamnav/train.py` must show
  the original lines unchanged except the two `burn`/`count` lines.

Selection: `pytest.sh tests/test_rollout_burn.py tests/test_lead_training.py tests/test_train_sources.py tests/test_transformer_training.py`.

Delegation: files `dreamnav/train.py`, `dreamnav/cli.py` only. The block states the two literal
`burn`/`count` lines and quotes all **six** `batch_loss` call sites in `train_world` (Interfaces).

Gates after the patch:
- full suite;
- the **training golden**: `golden_train.sh` into `$G/smoke-train-t5`, then
  `compare_world.py $G/smoke-train-a $G/smoke-train-t5` must pass (bit-identical by default).

Known-bads:
1. default `burn = min(5, …)` replaced by `5`;
2. count not clamped by default;
3. any one of the six call sites not passing the burn (six mutants; the parametrized spy kills each:
   the lead sites under `lead_steps=5`, the others under `None`);
4. check `>=` instead of `>`;
5. checkpoint key always written (the T0 compare and the checkpoint test catch it);
6. `rollout_burn=0` accepted.

---

## T6 — stage O runs and the pcal drop decision (Claude)

Inputs: T1 (`PRED`), T2–T4 merged; T3's verdict on `subgoal` mode. Outputs:
`runs/phase07/stage-o/*.json`, copied to `docs/phases/07-transformer-diagnosis/artifacts/stage-o/`,
plus `artifacts/stage-o-summary.json`.

0. **Goals check (before any `subgoal` run).** `_scripts/p07/goals_check.py DIR [DIR ...]` reads every
   `val` episode of `$VALC` with `read_episodes` and applies `planner_regime.layout_matches`. It prints
   the count checked and every failing `layout_id`, and exits nonzero on any failure.
   - Known-good: the real `$VALC` (expected to pass; if it does not, that is a finding, not a bug).
   - Known-bad: a copy of one `$VALC` episode in `/tmp/p07-goals-bad/val/` with `goals` shifted by
     1e-3 (plus a copied `manifest.json`) must fail.

   Record the result in the status row. **On any failure on the real data, `subgoal` mode is dropped**
   per the spec's narrowing, before any `subgoal` run.
1. `_scripts/p07/stage_o.sh` checks, **per output file**, before starting that file's run:
   - `git merge-base --is-ancestor $PRED HEAD` (once, at start);
   - `git status --porcelain -- dreamnav scripts` is empty (once, at start);
   - if the file exists and its `code` equals HEAD, it is **skipped** (a finished run; this makes a
     crashed batch resumable);
   - if the file exists with another `code`, or cannot be parsed, the script **refuses** (exit
     nonzero) and names the file; Claude moves it aside by hand after inspecting it.

   `planner_regime_eval.py` writes to `<name>.json.tmp` and renames on success, so a crash never
   leaves a half-written file. (This is a script-side wrapper: `stage_o.sh` passes `--output
   <name>.json.tmp` and does the `mv`, deleting any leftover `.tmp` first; the evaluator is unchanged.)

   Validate the refusals once, before the real run:
   - a fake `PRED` → exit nonzero;
   - a dirty `scripts/planner_regime_eval.py` → exit nonzero;
   - a stale file (a `{"code": "0000"}` stub at one output path) → exit nonzero naming it;
   - known-good: a finished file with `code` == HEAD is skipped (log line `skip <name>`).

   It then runs `scripts/planner_regime_eval.py` with `--data $VALC` on every checkpoint, as below,
   each to `$R7/stage-o/<name>.json`, up to three in parallel (one thread each; `torch` is single
   threaded by the CLI convention, so set `OMP_NUM_THREADS=1`):
   - nine checkpoints (`$L5/seed{s}/world-cal.pt`, `$TF6/tf-{small,large}/seed{s}/world-cal.pt`)
     × modes `subgoal` and `waypoint` (`--fit-platt` on `subgoal`) → O1, O4;
   - six transformers × `--mode subgoal --keep 5` → O2;
   - three GRUs × `--mode subgoal --truncate 22` → O3.

   That is 18 + 6 + 3 = 27 runs. If T3 dropped `subgoal`, every `subgoal` run becomes `waypoint`, and
   `--fit-platt` moves to `waypoint`.
2. **Live smoke 3 first.** Run GRU seed 0 and `tf-small` seed 0, `subgoal` mode, alone. Check that:
   - both finish;
   - the anchor count, positives per k and `distinct_collisions` are equal across the two;
   - the wall time is recorded.

   If one run projects past 1 h, raise the regular stride for all models alike (a new `--stride`
   argument is then a takeover, recorded) before the rest.
3. **Analysis.** `_scripts/p07/stage_o_report.py` writes `stage-o-summary.json` containing:
   - Q1–Q5 and Q6b values and verdicts;
   - O5 Spearman ρ of each metric against the phase 06 arm B successes
     (`docs/phases/06-transformer-world-model/artifacts/score.json` `successes`, keyed
     `gru-B`/`tf-small-B`/`tf-large-B`, seeds 0–2), with ρ computed by ranking (average ranks for ties)
     and Pearson on ranks, written in the script. The metrics are `rollout_mse.all.{state,lidar}`,
     `pooled.all.{collision_nll,implausible_rate}` (S6), and `best_val_loss` read from the nine
     `training.json` files: `$L5/seed{s}/training.json` and `$TF6/tf-{small,large}/seed{s}/training.json`.
     The nine O1 outputs' `std_sha` must be equal (one normaliser, so `rollout_mse.state` is on one
     scale); if they differ, O5 still reports ρ but marks the state metrics "per-checkpoint scale";
   - the arm B h distribution (S2): `legs_from_steps.py` (validated in T3) over the nine phase 06 arm B
     `steps.csv` files (`runs/phase06/<model>-seed<s>-B/steps.csv`), reported per model as the share of
     steps with h > 22 and the share of steps on legs reaching h > 22. If T3's rebuild validation
     failed, this is reported as "not measured" (no substitute data);
   - the pcal drop rule result.

   Validate the ρ helper on a known-good (`[1,2,3]` vs `[2,4,6]` → 1.0; vs `[6,4,2]` → −1.0;
   `[1,2,2,3]` vs `[1,2,3,4]` → 0.9486832980505138) and a known-bad (Spearman of a list against its
   reversal must not be +1).
4. **Drop rule** (spec §4 last bullet), computed per `tf-small` seed from the `subgoal` `--fit-platt`
   output: `imagined_nll.planner < 0.98 * imagined_nll.teacher_refit`, or `|a_planner − a_teacher| ≥ 0.1`,
   or `|b_planner − b_teacher| ≥ 0.25` means **fly pcal**. Pcal is dropped only if no seed meets any of
   these. Record the numbers and the decision in the status row **before T8 starts**.

Acceptance:
- 27 JSON files exist (or the recorded reduced set), each with `code` equal to HEAD;
- the summary is written;
- the drop decision is recorded;
- artifacts are committed (`Record stage O results`).

---

## T7 — T-r: train `tf-small-r22` (Claude)

Inputs: T5 merged, T6 recorded. Outputs: `$R7/world/tf-small-r22/seed{0,1,2}/{world.pt,training.json,world-cal.pt}`.

1. `_scripts/p07/train_r22.sh S OUT` is phase 06's `train.sh` (`small` architecture line) plus
   `--rollout-burn 22 --rollout-steps 10` in place of `--rollout-steps 5`. All else is identical:
   `--train-transitions 150000 150000 0 0`, `--val-data $VAL4`, `--patience 8 --epochs 100
   --lead-steps 5`, sequence length default 32.
2. **Live smoke 4.** One epoch (`--epochs 1`) into `/tmp/p07-r22-smoke`. Record:
   - the epoch seconds;
   - the projected full run (epoch seconds × phase 06 `tf-small` mean epochs run, 32);
   - a loadable checkpoint with `rollout_burn == 22`.

   **Stop and ask** if the projection exceeds 1 h per run.

   Also record the share of training windows with at least 23 valid steps.
   `_scripts/p07/window_share.py` builds `EpisodeWindows` over the capped training episodes and counts
   `end - start >= 23`. Known-good: a fixture of three single-segment episodes of lengths 40, 10 and 22
   with length 32 gives windows (0,32), (16,40), (32,40), (0,10), (0,22), (16,22) → share **2/6**.
   Known-bad: the same counter using `>= 22` gives **3/6** and must be told apart.
3. Train seeds 0, 1, 2 in parallel (one thread each). Check that each `training.json` matches phase
   06 `tf-small` seed s on `train_transitions`, `validation_transitions`, `positive_weight`,
   `lead_positive_weight` and `data_sources`. Use `_scripts/p06/check_data.py`, adapted to the new
   paths, with its phase 06 known-good / known-bad re-run.
4. Calibrate each with the teacher regime on `$VAL4` (as phase 06's `t6_calibrate.sh`) →
   `world-cal.pt`.
5. **Latency gate.** `scripts/bench_planner.py --world $R7/world/tf-small-r22/seed0/world-cal.pt
   --output $R7/bench-r22.json`. p95 must be below 100 ms (same architecture as `tf-small`, expected
   about 33 ms).

Acceptance:
- three trained and calibrated checkpoints;
- the training table (best epoch, epochs run, seconds, `best_val_loss`, `best_val_base_loss`) is
  recorded with the note that `best_val_loss` is not comparable with phase 06 (spec §3.3);
- the gate passes;
- `Record T-r training` is committed with the training JSONs copied to `artifacts/`.

---

## T8 — `calibrate --regime planner` (tests Claude, code Qwen) — droppable

Skipped together with T9 if T6 dropped pcal.

### Interfaces

```python
# dreamnav/calibrate.py
from .planner_regime import imagined_logits

def calibrate(world, data, output, uncalibrated_threshold=None, regime="teacher"):
    # regime not in ("teacher", "planner") -> ValueError containing "regime" (before any file access)
    # "teacher": today's body unchanged; the written checkpoint and returned dict are byte-for-byte today's
    #            (no "regime" key anywhere).
    # "planner": every episode must satisfy planner_regime.layout_matches, else ValueError containing
    #            "layout" naming the first failing layout_id; nothing written.
    #            logits, labels = imagined_logits(model, episodes, "subgoal", EnvConfig(**checkpoint["env_config"]))
    #            NaN-logit rule (T2 review NIT 2): steps with a non-finite logit are masked out of logits AND
    #            labels (joint mask) BEFORE the std refusal and the fit; calibration["nan_masked"] = count.
    #            A test monkeypatches imagined_logits to return one NaN logit among separable ones and asserts
    #            the written (a, b) equals fit_platt on the finite steps and nan_masked == 1.
    #            float(logits.std()) < 1e-6 -> ValueError containing "constant" (spec §5 known-bad), nothing written
    #            then today's fit, a <= 0 refusal, threshold and file writing, with calibration["regime"] = "planner"
    #            and calibration["transitions"] = len(labels) (the number of imagined steps).
    # The existing "already exists" and "already calibrated" refusals stay first and apply to both regimes.

# dreamnav/cli.py, calibrate parser: --regime choices ["teacher", "planner"], default "teacher";
#   with --world: calibrate_world(args.world, args.data, args.output, regime=args.regime)
#   with --ensemble and --regime planner: parser.error containing "regime" (exit 2)
```

### Tests (literal; Claude commits these red): `tests/test_calibrate_regime.py`

```python
import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav import planner_regime as pr
from dreamnav.calibrate import calibrate, fit_platt
from dreamnav.config import EnvConfig
from dreamnav.layouts import challenge_layout

ROOT = Path(__file__).parents[1]
_s = importlib.util.spec_from_file_location("tpr", ROOT / "tests/test_planner_regime.py")
fx = importlib.util.module_from_spec(_s)
_s.loader.exec_module(fx)
_e = importlib.util.spec_from_file_location("tpre", ROOT / "tests/test_planner_regime_eval.py")
ev = importlib.util.module_from_spec(_e)
_e.loader.exec_module(ev)


def world(tmp_path, make=fx.tf):
    model = make()
    path = tmp_path / "world.pt"
    extra = {"architecture": "transformer", "model_config": model.model_config} if make is fx.tf else {}
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig(scenario="challenge")),
                "train_layout_ids": [0], "val_layout_ids": [fx.LAYOUT], "lead_steps": 5} | extra, path)
    return path


EPISODES = lambda: [fx.episode(), fx.episode((25, 30), seed=4), fx.episode((50,), seed=5)]


def overlapping(n, seed=0):
    """Correlated but not separable logits, so the Platt fit is finite and positive."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n, bool)
    y[rng.choice(n, max(2, n // 10), replace=False)] = True
    return torch.as_tensor(2. * y - 1. + rng.normal(scale=1.5, size=n), dtype=torch.float32), y


def test_teacher_is_the_default_and_unchanged(tmp_path, monkeypatch):
    import dreamnav.calibrate as cal
    monkeypatch.setattr(cal, "one_step_logits", lambda model, episodes: overlapping(sum(len(e["actions"]) for e in episodes)))
    w = world(tmp_path, fx.gru)
    data = ev.write_val(tmp_path / "d", EPISODES(), fx.LAYOUT)
    calibrate(w, data, tmp_path / "a.pt")
    calibrate(w, data, tmp_path / "b.pt", regime="teacher")
    a, b = torch.load(tmp_path / "a.pt", weights_only=True), torch.load(tmp_path / "b.pt", weights_only=True)
    assert set(a) == set(b) and "regime" not in a["calibration"]
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    assert {k: a[k] for k in a if k != "model"} == {k: b[k] for k in b if k != "model"}


@pytest.mark.parametrize("make", [fx.gru, fx.tf])
def test_planner_regime_fits_the_imagined_logits(tmp_path, make):
    w = world(tmp_path, make)
    data = ev.write_val(tmp_path / "d", EPISODES(), fx.LAYOUT)
    from dreamnav.model import load_world_model
    model, ckpt = load_world_model(w)
    logits, labels = pr.imagined_logits(model, EPISODES(), "subgoal", EnvConfig(scenario="challenge"))
    a, b = fit_platt(logits, labels)
    if a <= 0:
        with pytest.raises(ValueError, match="not positive"):
            calibrate(w, data, tmp_path / "p.pt", regime="planner")
        assert not (tmp_path / "p.pt").exists()
        return
    result = calibrate(w, data, tmp_path / "p.pt", regime="planner")
    saved = torch.load(tmp_path / "p.pt", weights_only=True)
    assert saved["collision_a"] == pytest.approx(a, abs=1e-12) and saved["collision_b"] == pytest.approx(b, abs=1e-12)
    assert saved["calibration"]["regime"] == "planner" and saved["calibration"]["transitions"] == len(labels)
    assert saved["calibration"]["positives"] == int(labels.sum()) == 30     # three colliding episodes x 10 anchors
    assert result["collision_a"] == saved["collision_a"]


def test_planner_regime_uses_the_regime_logits(tmp_path, monkeypatch):
    import dreamnav.calibrate as cal
    w = world(tmp_path)
    data = ev.write_val(tmp_path / "d", EPISODES(), fx.LAYOUT)
    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    y = rng.random(500) < 1 / (1 + np.exp(-(1.7 * z - 2)))
    monkeypatch.setattr(cal, "imagined_logits", lambda *args, **kwargs: (torch.as_tensor(z, dtype=torch.float32), y))
    calibrate(w, data, tmp_path / "p.pt", regime="planner")
    a, b = fit_platt(torch.as_tensor(z, dtype=torch.float32), y)
    saved = torch.load(tmp_path / "p.pt", weights_only=True)
    assert (saved["collision_a"], saved["collision_b"]) == pytest.approx((a, b), abs=1e-12)


def test_planner_regime_refusals_write_nothing(tmp_path):
    w = world(tmp_path)
    bad = EPISODES()
    bad[1]["goals"] = challenge_layout(fx.LAYOUT)["goals"] + 1e-3
    cases = [(ev.write_val(tmp_path / "bad", bad, fx.LAYOUT), "layout", "planner"),
             (ev.write_val(tmp_path / "nohit", [fx.episode(collide=False)], fx.LAYOUT), "both classes", "planner"),
             (ev.write_val(tmp_path / "ok", EPISODES(), fx.LAYOUT), "regime", "student")]
    for directory, message, regime in cases:
        out = tmp_path / f"{directory.name}.pt"
        with pytest.raises(ValueError, match=message):
            calibrate(w, directory, out, regime=regime)
        assert not out.exists()


def test_planner_regime_refuses_constant_logits_and_calibrated_input(tmp_path, monkeypatch):
    import dreamnav.calibrate as cal
    w = world(tmp_path)
    data = ev.write_val(tmp_path / "d", EPISODES(), fx.LAYOUT)
    y = np.zeros(400, bool)
    y[:40] = True
    monkeypatch.setattr(cal, "imagined_logits", lambda *args, **kwargs: (torch.full((400,), .7), y))
    with pytest.raises(ValueError, match="constant"):
        calibrate(w, data, tmp_path / "c.pt", regime="planner")
    assert not (tmp_path / "c.pt").exists()
    monkeypatch.setattr(cal, "imagined_logits", lambda *args, **kwargs: overlapping(400))
    calibrate(w, data, tmp_path / "p.pt", regime="planner")
    with pytest.raises(ValueError, match="already calibrated"):
        calibrate(tmp_path / "p.pt", data, tmp_path / "pp.pt", regime="planner")
    assert not (tmp_path / "pp.pt").exists()


def test_cli_regime(tmp_path):
    w = world(tmp_path)
    data = ev.write_val(tmp_path / "d", EPISODES(), fx.LAYOUT)
    run = subprocess.run([sys.executable, "-m", "dreamnav", "calibrate", "--world", str(w), "--data", str(data),
                          "--regime", "planner", "--output", str(tmp_path / "c.pt")], capture_output=True, text=True, cwd=ROOT)
    assert run.returncode in (0, 2), run.stderr[-2000:]     # cli._main maps ValueError -> parser.error -> exit 2
    if run.returncode == 0:
        assert torch.load(tmp_path / "c.pt", weights_only=True)["calibration"]["regime"] == "planner"
    else:
        assert "not positive" in run.stderr + run.stdout
    bad = subprocess.run([sys.executable, "-m", "dreamnav", "calibrate", "--ensemble", str(w), str(w), "--data",
                          str(data), "--regime", "planner", "--output", str(tmp_path / "e.pt")],
                         capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode == 2 and "regime" in bad.stderr
```

Claude checks before committing red:
- the CLI maps `ValueError` to `parser.error`, exit 2 (`dreamnav/cli.py` `_main`, verified in review);
- `_read_validation_data`'s refusals do not fire on the fixture (val layout id `fx.LAYOUT` is not in
  `train_layout_ids`).

Selection: `pytest.sh tests/test_calibrate_regime.py tests/test_calibrate.py`.

Delegation: files `dreamnav/calibrate.py`, `dreamnav/cli.py` only.

Gates after the patch:
- full suite;
- **calibration golden**: `golden_cal.sh $G/cal-t8`, then `compare_ckpt.py` against `$G/cal-a` for
  both files, which must pass.

Known-bads:
1. `"regime"` key written in teacher mode;
2. `mode="waypoint"` passed to `imagined_logits`;
3. `transitions` left as the episode transition count;
4. the layout check skipped; the constant-logit check skipped (killed by the constant-logit test) or
   applied in teacher mode (equivalent on real data, so no test can kill it; the diff review checks the branch);
5. the regime check after file access;
6. `--regime` ignored by the CLI.

---

## T9 — T-c: three `world-pcal.pt` (Claude) — droppable with T8

`_scripts/p07/calibrate_pcal.sh`, for s in 0 1 2:

```bash
$PY -m dreamnav calibrate --regime planner --world $TF6/tf-small/seed$s/world.pt --data $VALC \
  --output $R7/world/tf-small-pcal/seed$s/world-pcal.pt
```

Live smoke 5:
- seed 0 first; it writes `world-pcal.pt` with `collision_a > 0`;
- (a, b) equal the T6 `subgoal` `--fit-platt` `planner` values for that seed to 1e-9 (same data, same
  code). A mismatch stops the task.

Then seeds 1 and 2. Record (a, b, threshold) against the phase 06 `world-cal.pt` values.

---

## T10 — flights (Claude)

Inputs: T7 (and T9 unless dropped).

1. `_scripts/p07/fly.sh NAME CKPT` is phase 06's `fly.sh` with these changes:
   - `PRED` is part 16's;
   - the controller is fixed to `mpc+subgoal`;
   - `--layout-offset 370000`, and the post-flight assert is `layout_seed_start == 1370000`;
   - the output goes to `$R7/$NAME`;
   - `CKPT` is derived from `NAME`, never passed: `gru-seed<s>-B` → `$L5/seed<s>/world-cal.pt`;
     `tf-small-seed<s>-B` → `$TF6/tf-small/seed<s>/world-cal.pt`; `tf-small-r22-seed<s>-B` →
     `$R7/world/tf-small-r22/seed<s>/world-cal.pt`; `tf-small-pcal-seed<s>-B` →
     `$R7/world/tf-small-pcal/seed<s>/world-pcal.pt`;
   - the gate `case` lists `tf-small-r22-*` and `tf-small-pcal-*` **before** `tf-small-*` (first
     match wins): r22 reads `$R7/bench-r22.json`; pcal and plain `tf-small` read the phase 06 bench
     `tf-small` row; `gru-*` reads the phase 06 GRU row.

   Validate the refusals before any evidence flight: an existing output → exit 3; dirty `dreamnav` →
   exit 5; a fake `PRED` → exit 6; an unknown name → exit 8. Gate routing: a dry-run mode (`DRY=1`
   prints the resolved checkpoint and bench file, then exits 0 before `evaluate`) on
   `tf-small-r22-seed0-B` must print `bench-r22.json` and the r22 checkpoint (known-good); a copy of
   `fly.sh` with the `tf-small-*` case moved first must not (known-bad). Use a throwaway name, and never the
   evidence span in a refused run (each check exits before `evaluate`).
2. **Live smoke 6.** `tf-small-r22` seed 0, five courses on 1950000–1950004 (`golden_fly.sh`-style
   command with `--world $R7/world/tf-small-r22/seed0/world-cal.pt`, output `/tmp/p07-smoke-r22`).
   It must finish with outputs complete and no errors.
3. **Evidence flights**, one at a time, in this order:
   - `gru-seed{0,1,2}-B`;
   - `tf-small-seed{0,1,2}-B`;
   - `tf-small-r22-seed{0,1,2}-B`;
   - `tf-small-pcal-seed{0,1,2}-B` (unless dropped).

   The order is fixed so that a dropped flight is never one that an earlier arm's comparison needs: the
   pcal block is last, and the r22 seed 2 flight is the only r22 flight that can be skipped. After each flight, record
   successes / collisions / timeouts and latency in the status row.
4. Live smoke 7: every `summary.json` present, and the 75 `layout_id`s are identical across flights
   (script check).

---

## T11 — score, results, gates (Claude)

1. `_scripts/p07/score.py`, modelled on phase 06's. It takes `nav_compare.py` pairs for each fix
   against `tf-small` (confirmatory, Q9/Q10) and for each arm against `gru` (descriptive), with the
   decision rules and Q7–Q10 verdicts, and writes `artifacts/score.json`. With r22 seed 2 dropped, Q9
   uses the pre-registered two-seed rule (S7: both tests significant). Validate the rule code on a
   known-good synthetic set (one "improvement", one "worse", one "no difference") and on a known-bad
   (an improvement with only 1 of 3 tests significant must not be "improvement").
2. `results.md`, in phase 06's shape. It covers:
   - the short answer and attribution per cause, with the spec's wording rules ("not shown", never
     "ruled out"; "consistent with");
   - stage O tables;
   - training;
   - flights;
   - paired tests;
   - predictions;
   - process record.

   Mark part 16 outcomes in `predictions.md`.
3. Final gates at the branch head:
   - full suite;
   - GRU flight golden (`golden_fly.sh $G/gru-B-head`, `compare_golden.py $G/gru-B $G/gru-B-head`);
   - training golden;
   - calibration golden;
   - `python tools/port-guard.py` unaffected;
   - `git status` clean.

Then merge per `/phase` step 8 (the user is asked first), and run the handoff sync.

---

## Spec amendments (drafted as spec §10, pending user approval; they gate T1's `PRED`)

The full text is in `spec.md` §10. Summary:

- **S1.** Corrects review-log row 5 and §3.3: windows are padded to `length`, so with burn 22 a window
  with 22 or fewer valid steps contributes **no** rollout loss (it is not "clamped"). T7 records the
  share of windows with at least 23 valid steps.
- **S2.** The arm B h distribution is rebuilt from the nine phase 06 arm B `steps.csv` files. Each
  row's leg is rebuilt from `x, y, z` and the regenerated goals with the env's reach rule, validated in
  T3. It does not come from `val-mpc-challenge`, which is plain `mpc` and weighted towards collisions.
- **S3.** In `subgoal` mode, the targets' goal channels 41:44 are shifted by `s_t − goal`, so they are
  scored against the subgoal held fixed through the rollout. `state_no_goal` is reported alongside.
- **S4.** `--regime planner` refusals:
  - logits that are constant (`std < 1e-6`) are refused; this is the spec's known-bad, kept;
  - an already calibrated input is refused (today's check, now tested for this regime);
  - goals that do not match the layout are refused;
  - labels without both classes are refused (today's `fit_platt`).

  Each refusal is tested with monkeypatched `imagined_logits` or a fixture.
- **S5.** Keep-5 is `expand_hidden(hidden, 1, context − 5)`, with no model change. It is pinned to
  `reference_outputs`.
- **S6.** Metric definitions:
  - the primary offline metric is `rollout_mse` = {state, state_no_goal, lidar}, the per-record mean
    over k = 1..10 averaged over regular anchors in each stratum;
  - `pooled` collision NLL, Brier and implausible rate are taken over all anchors and steps, each step
    weighted once;
  - O5 uses `rollout_mse.all.state`, `rollout_mse.all.lidar`, `pooled.all.collision_nll`,
    `pooled.all.implausible_rate`, and `best_val_loss` from the nine `training.json` files.
- **S7.** If the r22 seed 2 flight is dropped, Q9 is judged on two seeds: mean failures at least 8
  below **and both** paired tests significant.

## Review log (plan rev 1 → rev 2)

Each finding was checked against the code before it was folded in. None were rejected.

| # | Finding | Verified | Action |
|---|---|---|---|
| 1 | T5: six `batch_loss` sites, not four (lead branch) | Yes. `train_world` has calls at the training, validation and per-source sites in both branches | All six are quoted in the Interfaces. The spy test is parametrized over `lead_steps` None/5 and also covers training-loop calls. Known-bad 3 is six mutants |
| 2 | T8: three colliding episodes → 30 positives | Yes. Each collision is seen from 10 anchors | Assertion set to 30 |
| 3 | T8 CLI: `ValueError` → exit 2 | Yes. `cli._main` catches `ValueError` and calls `parser.error` | `(0, 2)` plus a check for "not positive" |
| 4 | S2 source wrong | Yes. `val-mpc-challenge` is plain `mpc`. `env.py` reach rule confirmed. `steps.csv` x,y,z is the pre-step position (`evaluate.py`) | `legs_from_steps.py` added in T3, with a known-good on the T3 flight and a known-bad shifted copy; T6 uses it |
| 5 | No full-data goals check | Yes | T6 step 0 `goals_check.py` (known-good and known-bad); subgoal mode is dropped on failure |
| 6 | Amendments must precede `PRED` | Yes | T1 step 4 hard gate; part 16 quotes S1–S7 |
| 7 | Primary metric under-defined | Yes. Spec O1 names state **and** lidar | S6. `rollout_mse` is {state, state_no_goal, lidar}; `pooled` block; tests are literal |
| 8 | S4 dropped the spec's constant-logit known-bad | Yes. The spec §5 gate names it | Constant-logit refusal restored; already-calibrated test added |
| 9 | Teacher test fragile (random-model fit may refuse) | Yes. A slope ≤ 0 is possible on a random model | `one_step_logits` monkeypatched to overlapping logits |
| 10 | T4 CLI test too weak | Yes | Asserts planner and teacher Platt values against independent fits, and the checkpoint (a, b) in the pooled NLL |
| 11 | Surviving known-bads | Yes, each one | Added: angle-wrap record; exactly .6; `NanLogits` stub; length-4 burn case; h = 22 stratum |
| 12 | No proof that the lead path is unchanged | Yes | `tests/legacy_batch_loss.py` is a verbatim copy at `83d5fb0`, plus an equality test |
| 13 | T3 known-bad was a checker flag; episode matching | Yes | The mutated episode copy is written to disk; matching is on (`layout_id`, `step`) |
| 14 | `window_share` fixture arithmetic | Yes. Windows are per segment with stride 16, so length 22 gives two windows | 2/6 and 3/6 |
| 15 | `fly.sh` case order, CKPT | Yes | r22 and pcal are matched first; CKPT is derived from NAME; dry-run known-good and known-bad |
| 16 | Two-seed Q9; "tail" wording | Yes | S7; wording fixed |
| 17 | `stage_o.sh` all-or-nothing | Yes | Per-file refuse or skip, a `.tmp` then rename, validated |
| 18 | O5 source; meaningless import ban; parking location | Yes | Nine `training.json` paths named; ban removed; parked in the WSL home |

## Deviations / takeovers

- **T0 (form only).** `check_golden.sh` / `check_world.sh` were not copied; their known-good/known-bad steps are inlined in `_scripts/p07/t0_goldens.sh`. `golden_train.sh` trains one run from `$G6/smoke-data` (no recollection), as T0 step 3 asks. A shared header is `_scripts/p07/header.inc`.
- **T1 (form only).** The T1 status row is committed after `PRED`, since `PRED` cannot contain its own SHA. `add_part16.py` reads the spec from the committed blob (`git show HEAD:...`): the working copy has mixed CRLF/LF endings, the blob is LF-only.
- **T1 (noted, not fixed).** In `seed-ranges.md`, the paragraph "The same ids in the **sparse** scenario …" refers to the phase 05 ids 1350000–1350074 but already sat after the phase 06 sentence; the phase 07 sentence (placed after the phase 06 one, as planned) moves it one line further. Out of scope here.
- **T2 (tests not committed red).** At the orchestrator's direction the red tests and Qwen's diff stay uncommitted together until the adversarial diff review; red was recorded instead (`ImportError: cannot import name 'planner_regime'`). Tests are the plan's literal block, unchanged (diffed). Qwen first try (run `20261201T150701-e3cc`); Qwen's patch apply also staged a deletion of the parked `data/planned-ranges.json` and an intent-to-add of `.claude/autoclear.json` in the index; both were unstaged (`git reset -- <path>`) and `planned-ranges.json` is identical to HEAD.
- **T2 known-bads.** 15 of 16 killed (`_scripts/p07/t2_mutants.py`, scratch copy `/tmp/p07-t2`; the runner mutates the last occurrence, because the docstrings repeat the code text: a first run that mutated the docstrings reported false survivors). #11 (truncate overwriting the walked hidden) is an **equivalent mutant**: with `truncate` set every anchor rebuilds its own hidden, so the walked hidden is never read; no public-API test can kill it. Recorded, not tested.
- **T2 review NIT 2 (plan change).** `imagined_logits` can return NaN logits (a non-finite rollout step; `rollout` records logits raw). T4 `platt_report` and T8 `calibrate --regime planner` now mask non-finite logits jointly with their labels before the `std < 1e-6` refusal, `fit_platt` and `nll`, and report the count (`nan_masked`); each task adds a test feeding a NaN logit.
- **T3 (form only).** `--log-episodes` wrote to `/tmp/p07-t3/log/val` as expected. Scripts: `_scripts/p07/t3_fly.sh`, `t3_check.py`, `t3_bad.py` (writes all three known-bad fixtures to `/tmp/p07-t3-bad`), `legs_from_steps.py`, `t3_legs_compare.py`, drivers `t3_check.sh` / `t3_check2.sh` (the second reruns the checker cases with pybullet's banner filtered out). The leg rebuild also writes `controller` and the known-good compare covers `h` as well as `leg`.
- **T4 known-bad 4 survivor (test added).** No fixture risk reached the clip bounds, so NLL without clipping survived; `test_nll_clips_certain_risks` (risk 1.0, label 0) was added to the T4 literal block and the test file. Its first literal pinned -log(1e-7) exactly and failed on correct code (`np.clip` on a float32 risk clips at float32(1 - 1e-7)); fixed to `15 < nll < 17`, which still kills the unclipped mutant.
- **T4 test tolerance (test fix).** `test_cli_end_to_end` passed alone but failed in the full suite: the teacher refit differed from the in-process fit beyond `abs=1e-9`, because earlier tests set `torch.set_num_threads(1)` in-process while the subprocess runs with the default thread count, and the batched `one_step_logits` forward rounds differently. The teacher assertion is now `abs=1e-5`; the planner assertion, which steps one token at a time, stays at `1e-9`.
- **T4 (delegation hygiene).** Qwen first try (run `20261201T152441-0efd`). Applying its patch again staged a deletion of the parked `data/planned-ranges.json` and an intent-to-add of `.claude/autoclear.json`; both unstaged and `git diff --cached --stat` checked empty before hand-back. Known-bads: `_scripts/p07/t4_mutants.py` in `/tmp/p07-t4`; #5 split into 5a (rollout over all records) and 5b (pooled over regular only); #8 implemented as fitting on `a * z + b` (the raw logits do not depend on the replay's a, b, so swapping the replay's (1, 0) would be an equivalent mutant).
- **T4 adversarial review (folded on Claude, no re-delegation; all small).** No blockers. SHOULD-FIX 1: no CLI test reached `--keep`/`--truncate`; added `test_cli_truncate_reaches_replay` (waypoint, `--truncate 3`, equals `summarize(replay(..., truncate=3))` and differs from the untruncated value) and `test_cli_keep_on_a_gru_is_refused` (non-zero exit, "keep" in stderr, no output written); both pass on the existing code, and in a scratch copy (`_scripts/p07/t4_review_mutants.sh`, `/tmp/p07-t4m`, with a no-op control that survives) the swap `args.keep`↔`args.truncate`, dropping `truncate` and dropping `keep` are each killed. NIT 2: Brier now uses the raw risk and the NLL clip runs in float64 (`min(max(r, 1e-7), 1 - 1e-7)`); `test_nll_clips_certain_risks` re-pinned to -log(1e-7) (rel 1e-9) and `test_brier_uses_the_raw_risk` added (risk 1, label 0 → exactly 1.0); both red first. NIT 4: a `ValueError` from `platt_report` is recorded as `platt = {"error": message}` and the metrics are kept (`test_cli_keeps_metrics_when_the_fit_fails`, red first). NIT 5: output gains `std_sha` (sha256 of `model.std` as float32), and T6 O5 now requires the nine to match. NIT 6: output gains `dirty` (`git status --porcelain` non-empty). NIT 7: teacher tolerance tightened to `abs=1e-6` (measured gap ~2e-7). NIT 3 (reuse the first replay's logits for the fit) not taken: the plan prescribes the second replay and known-bad #8 depends on it.
- **Delegation hygiene (structural fix, from T5).** Cause of the T2/T4 staged deletion found: `qwen-delegate.sh`'s post-run `git add -AN` on the real tree. It is shared tooling outside this project, so it is not changed; `_scripts/p07/qwen_run.sh` wraps it (Conventions, parking note) and was validated against a known-good and a known-bad fake delegate.
- **T5 red.** All 8 failures were the missing keyword/flag (`batch_loss()`/`train_world()` got an unexpected keyword argument 'rollout_burn'; CLI `unrecognized arguments: --rollout-burn 6`); `test_lead_path_with_default_burn_is_todays_code` and `test_short_windows_keep_todays_clamping` pass on today's code, as intended. Pre-red check 1: `val_data=[data]` is accepted by `train_world` with and without `lead_steps` (`_scripts/p07/t5_precheck.py`). Pre-red check 2: `test_imagined_positions_are_22_to_31` passes after the patch, so the spy reads `hidden[0]` as the token tensor. `tests/legacy_batch_loss.py` is `batch_loss` from `83d5fb0` verbatim (checked by string equality) plus imports. Tests and code stay uncommitted together until the adversarial review, as in T2/T4.
- **T5 delegation (plan defect, re-delegated once).** The first `qwen_run.sh` attempt was refused at pre-flight (the sandbox has no torch, so a `verify:` line cannot run; no agent ran, tree untouched, wrapper restored the parked file); the block was resent without `verify:` (n=1, as in T2/T4). Qwen run `20261201T154822-6b1a` followed the block exactly, but the block was wrong: passing `rollout_burn=rollout_burn` at all six sites adds a keyword to every default call, and the existing `tests/test_lead_training.py::test_a_run_without_the_head_calls_batch_loss_as_before` pins the default call's bound arguments to `{model, batch, positive_weight, rollout_steps}` (spec: no existing test is edited). Re-delegated once with a tighter block (`_scripts/p07/t5_block2.md`; run `20261201T155329-599d`): `burn_kw = {} if rollout_burn is None else {"rollout_burn": rollout_burn}` after the argument checks and `**burn_kw` at the six sites; the diff is exactly those seven lines. Interfaces now read "every `batch_loss` call in `train_world` passes `**burn_kw`" in effect: the keyword is present (and equal to the burn) at all six sites when set, absent when not.
- **T5 test fix (`test_every_call_site_uses_the_burn`).** Known-bads 3.4 and 3.6 (the two per-source validation sites) first survived: `train_world` builds per-source loaders only when there are at least two validation directories (`len(directory_val) > 1`), and the literal test passed one. The test now adds a second val directory (`ttt.write_split(tmp_path / "b", "val", (30, 30), 1_500_000)`; ids >= 2000000 are refused as test layouts) and asserts `training.json["val_sources"]` is not None. With it all six site mutants are killed (`_scripts/p07/t5_mutants.py`, `/tmp/p07-t5`, plus a no-op control that survives and mutant 7, keyword always passed, killed by the existing lead test). Plan literal updated to match.
- **T5 gates.** Selection 61 passed; full suite 568 passed; training golden `~/dreamnav-golden/p07/smoke-train-t5` equal to `smoke-train-a` (14 tensors, same checkpoint keys).
- **T4 known-bad runner refreshed.** The T4 review fix changed the clip line, so `t4_mutants.py` #4 now targets `clipped = min(max(risk, 1e-7), 1. - 1e-7)` and #12 (Brier on the clipped risk) is new; all 13 killed on the committed T4 code.
- **T5 review nits (Claude).** NIT 1: `train_world` now raises `ValueError("rollout_burn requires rollout_steps >= 1 ...")` when a burn is given with `rollout_steps < 1` (it would otherwise be recorded without effect); `test_train_world_checks_and_records` gained the case, red first (`DID NOT RAISE`). NIT 2: `test_lead_path_with_default_burn_is_todays_code` also compares the no-lead default `batch_loss` with `tests/legacy_batch_loss.py` at steps 0, 5, 7 on a length-8 batch. NIT 3 (weak `validation >= 2` count) skipped: the set check already catches a dropped keyword. Full suite 568 passed (cases added inside existing tests); training golden `smoke-train-t5` re-made and equal to `smoke-train-a`.
- **T4 defect found in T6 (Claude fix).** `platt_report`'s `imagined_nll.teacher_refit` was the teacher refit's NLL on the *teacher* (one-step) steps, while spec §3.2 O4 ("imagined-step NLL under each calibration") and the §4 drop rule compare calibrations on the imagined steps. The plan's Interfaces block (`"teacher_refit": ...`) left it open and both T4 reviews missed it. Fixed red-first: `test_threshold_and_platt_report` now pins `imagined_nll.teacher_refit = nll(imagined z, y, teacher a, b)` and `planner <= teacher_refit` (red: 0.6721 vs 0.5985); the old quantity is kept as `teacher_nll_on_teacher_steps`. Live smoke 3 had already started at `1f08e67`; its two outputs carry that code and are moved aside to `runs/phase07/stage-o-pre-fix/` (used only for wall time) and every stage O run is made at the fix commit.
- **T6 notes.** (1) Every stage O output has `dirty: true`: `_git_dirty` runs `git status --porcelain` on the whole repo, which lists the untracked `.claude/` directory. `stage_o.sh` separately required `dreamnav/` and `scripts/` clean before starting, and all `code` fields equal `0eec765`, so the runs are from committed code. (2) `stage_o_report.py` first failed writing the summary (numpy `bool_` not JSON-serialisable); fixed with a `default=` converter, no metric change. (3) Q4's ratio is 1.000 to three places but not identical (e.g. GRU s0 h>22 state 0.190909 full vs 0.190898 truncated); h≤22 strata are bit-identical, as they must be. (4) Planner-regime Platt fits move the threshold a similar amount for the GRU (0.47 vs 0.25 at s0) as for `tf-small`; the spec only flies `tf-small-pcal`, so a pcal gain in flight cannot by itself be read as transformer-specific (to note in results).
- **T8 tests beyond the plan's literal block (Claude).** (1) `test_planner_regime_masks_nan_logits` (the T2-review NaN rule in the Interfaces block had no literal test). (2) `test_unknown_regime_is_refused_before_file_access`: known-bad #5 survived the literal tests because the `student` case uses a loadable world, so the late check still raised. (3) `test_planner_regime_passes_subgoal_and_checks_layouts_itself` (spy on `imagined_logits`): known-bads #2 (`waypoint`) and #4 (layout check skipped) survived, #4 because `replay` raises its own "layout" error in subgoal mode, so only a stubbed `imagined_logits` shows that `calibrate` checks first. (4) `test_cli_passes_the_regime_through` (planner on mismatched goals must exit 2 with "does not match its challenge layout"): #6 survived because the fixture takes the exit-2 branch in both regimes. (5) Literal `test_cli_regime` edited: `"regime" in bad.stderr` was vacuous (pytest's `tmp_path` contains `test_cli_regime0`, so any stderr naming a path matched); it now asserts `"--regime planner applies to --world only"`. Equivalent survivor: a std check before the NaN mask (`NaN < 1e-6` is False, so it never fires).
- **T8 adversarial review fold (2026-12-01).** SHOULD-FIX 1: the fixture models' real imagined logits fit a negative
  slope (probe: a = −1.13 gru, −0.105 tf), so the success path was only reached with stubbed logits. The fits test now
  wraps the real `imagined_logits` to return `(−z, y)` and asserts the written (a, b) equals
  `planner_regime_eval.platt_report(−z, y, −z, y, 1, 0)["planner"]` exactly, ties `z` to a direct replay, and runs the
  `regime == "planner"` assertions unconditionally. NIT 2: the spy test's checkpoint carries `max_steps=601` (exempt from
  `validate_config`), so a hard-coded `EnvConfig(scenario="challenge")` fails it. NIT 4: `e.pt` absent after the ensemble
  refusal. NIT 3: cited in the status row. `_scripts/p07/stage_o_report.py` (the pcal drop rule) copied to
  `artifacts/stage_o_report.py` so the T6 decision is reproducible from the repo.
