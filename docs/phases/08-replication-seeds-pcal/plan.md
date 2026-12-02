# Phase 08 — fresh-course replication, more seeds, and why pcal times out: task plan (rev 2)

Spec: `spec.md` rev 2 (`70e42e2`), approved by the user 2026-12-01 with the decisions recorded in spec §8:
150 courses, four flights at a time, GRU arms A and C included, rule v2 primary, question B scored on
seeds 3–5 alone. Branch `yikai-replication-seeds-pcal`. Nothing is pushed; `origin` is never touched.
Rev 2 folds in the adversarial plan review of rev 1 (`037fa9f`); see "Review fold (rev 2)".
State lives in the status table below; update it in the same commit that closes a task.

## Status

| Task | What | Owner | Status |
|---|---|---|---|
| T0 | Baseline, `_scripts/p08` set-up, `qwen_run.sh` copy validated, GRU and `tf-small` goldens alone | Claude | done 2026-12-01: `_scripts/p08/{header.inc,pytest.sh,qwen_run.sh}` created; `qwen_run.sh` fake delegates: known-good exit 0, index empty; known-bad exit 5 naming `README.md`; status afterwards only `?? .claude/`. Full suite 579 passed (= expected). GRU golden `$G8/gru-B-head` equals `$G/gru-B` (5 episodes, 471 step rows); known-bad (row 0 `success` flipped) fails `episodes.csv: row 0 differs in ['success']`. `tf-small` golden flown twice alone (`$G8/tfs-B-a`, `tfs-B-b`, 20 s each): equal (5 episodes, 598 step rows) |
| T1 | **Riskiest:** concurrency determinism (both goldens while 3 other flights run) | Claude | done 2026-12-01, **verdict: parallel (four at a time)**. `_scripts/p08/concurrency_check.sh` with 20-course background flights (`tf-small` seeds 0-2): GRU golden under load (13 s) and `tf-small` golden under load (20 s) each finished with all three background PIDs alive and no background `summary.json` (rc 0); `compare_golden.py $G/gru-B $G8/gru-B-load` equal (5 / 471 rows) and `compare_golden.py $G8/tfs-B-a $G8/tfs-B-load` equal (5 / 598 rows). Overlap-guard known-bad (1-course background) prints `no overlap`, exit 7 |
| T2 | Span smoke, registration of 1380000–1380149, `tests/test_phase08_ranges.py` | Claude | done 2026-12-01: red `KeyError: (1380000, 1380149)` recorded. Span smoke `150/150 generate with a route`; known-bad (`layout + 1`) fails `AssertionError: (1380000, 1380000)`. `_scripts/p08/register_ranges.py` applied; `check_ranges.py data --retired data/flights` exit 0; CRLF holds for `seed-ranges.md` and `planned-ranges.json`; range test passes; full suite 580 (= 579 + 1) |
| T3 | Predictions part 17 → `PRED` | Claude | done 2026-12-01: `_scripts/p08/add_part17.py` appended part 17 (set-up paragraph + spec §4 verbatim, checked as a byte substring of the spec; CRLF kept; a rerun refuses with `AssertionError: b'17'`). `git diff PRED~1 PRED --stat`: only `predictions.md` (+122); PRED descends from `70e42e2` |
| PRED | full SHA of the part 17 commit (written into `fly.sh`, `mlog.py`, `mrisk.py`) | Claude | `a0cece08a881a9646650433d6e5866a6e56b1b2c` |
| T4 | `scripts/phase08_rules.py` (rules v1/v2, cross-pairings) | tests Claude, code Qwen | done 2026-12-01: red `FileNotFoundError` (18 tests, `66a2cdb`); Qwen diff 1 passed 18 and the plan's 7 mutants. Independent review: margin compared on float means (an exact 16 gap computes as 15.999999999999986) and 6 surviving mutants; 10 review tests added red (`cf47637`: 6 failed on diff 1); Qwen re-delegation with a literal block (`Fraction` means, empty-dict `ValueError`, `need` returned) correct on first try. 28/28 pass; 18/18 mutants killed in `/tmp/p08-t4` (`_scripts/p08/t4_mutants.py`); full suite 608 (= 580 + 28) |
| T5 | `scripts/calibration_variant.py` (threshold variants, planner-calibration check) | tests Claude, code Qwen | done 2026-12-01: red `FileNotFoundError` (8 tests, `4485ad3`); Qwen diff correct on review. Mutant battery: plan known-bad 3 (`allclose`) and 2 extras survived the plan tests, so 2 tests added; independent review (no blockers; ran on real pcal, teacher and GRU checkpoints) added 3 tests + 4 parametrised cases (red: 5 failed), folded by Claude. 16/16 pass; 22/22 mutants killed in `/tmp/p08-t5` (`_scripts/p08/t5_mutants.py`); full suite 624 (= 608 + 16) |
| T6 | `scripts/pcal_mechanism.py` (M-log per-course shares, durations) | tests Claude, code Qwen | done 2026-12-01: red (6 tests, `8df1ed0`); Qwen diff correct on review; 1 test added for a surviving str-compare mutant. Two independent reviews (no blockers): 7 surviving mutants (timeout taken as not-success, `fallbacks` column read, `raw_a3` dropped, durations cut to int, one-way layout-set check, string sort) and duplicate `layout_id`s accepted silently; 8 tests added (2 red), duplicate-layout `ValueError` guard folded by Claude. 15/15 pass; 20/20 mutants killed in `/tmp/p08-t6` (`_scripts/p08/t6_mutants.py`); full suite 639 (= 624 + 15) |
| T7 | Train seeds 3–5 (`tf-small`, r22), teacher calibrations, pcal fits + checks | Claude | done 2026-12-01: `train_tf.sh` / `train_r22.sh` `train-world` lines diff-identical to phase 06 / 07. `check_recipe.py`: known-good (p06 seed 1 vs 0; r22 seed 1 vs 0) pass; known-bads (`train_transitions` + 1; `tf-small` vs r22 reference: `rollout_training_steps` 5≠10, `rollout_burn`) fail. Smoke 2 found that current `train-world` writes `rollout_burn: null` where phase 06 has no key: the check treats a missing key as null (recorded); both 1-epoch models load, only the `stopped_epoch` assertion fails (expected). Training (6 parallel, `nohup setsid`), best/stopped epoch, s, best_val_loss: tf-small s3 26/34 637 0.3788, s4 24/32 605 0.3844, s5 28/36 670 0.3832; r22 s3 30/38 1022 0.3916, s4 27/35 965 0.3944, s5 25/33 918 0.4077; all six recipe OK. Teacher cal (a, b, thr): tf-small s3 0.809/−2.328/0.284, s4 0.710/−2.855/0.165, s5 0.772/−2.935/0.169; r22 s3 0.757/−2.312/0.269, s4 0.785/−2.178/0.307, s5 0.773/−2.439/0.250. pcal fits: s3 0.391/−0.832/0.462, s4 0.384/−1.063/0.402, s5 0.385/−1.259/0.356; `pcal_check8.py` pass (64338 logits, 100 % finite) on all three; known-good p07 pcal seed 0 passes, known-bads (p06 `world-cal.pt`: regime not planner; NaN-weight copy: 0 % finite) fail. Smoke 3: seed 3 refit equal (`compare_ckpt.py`, 49 tensors) |
| T8 | `_scripts/p08/fly.sh`, `check_flight.py`, `fly_batch.sh`; smoke flights | Claude | done 2026-12-01: `route_check.sh`: all 33 names match the literal table; `tf-small-seed6-B`, `gru-D-seed0`, `gru-B-seed3` exit 8; the check itself fails on a planted wrong entry (gru-C-seed1 as `mpc`). Refusals: existing output 3, untracked file in `scripts/` 5, fake `PRED` (env override) 6; tree clean afterwards. `check_flight.py`: known-good `runs/phase07/gru-seed0-B 1370000 75 mpc+subgoal` passes; known-bads 1380000, 74, `mpc`, seed 1 checkpoint, `--nofb` on pcal (thr 0.400) each fail. `fly_batch.sh` (SMOKE): listed name `skipped`, planted summary-less dir `aborted` (moved to `/tmp/p08-smoke/aborted`), rerun reports `done` for finished names; `skip.txt` emptied after. Smoke 5: `gru-A-seed0`, `gru-C-seed0`, `gru-B-seed0`, `tf-small-r22-seed3-B`, `tf-small-pcal-seed3-B` rc 0 and `check_flight.py ... 1950000 5` OK. Scripts copied to `artifacts/` |
| T9 | 27 evidence flights on 1380000–1380149 (droppables last) | Claude | done 2026-12-01: launched 20:53 (parallel, 4 at a time), drop deadline 23:23, BATCH DONE 22:25 — no drop, all 27 flown rc 0. Live smoke 7 (`_scripts/p08/t9_smoke7.sh`): 27/27 pass `check_flight.py`; all `episodes.csv` have the identical sorted layout list (check validated: good fixture rc 0, one altered layout_id rc 1); summary success/collision rates match episode counts on all 27. Success/collision/timeout of 150: gru-B s0-2 125/25/0, 133/17/0, 142/8/0; gru-A s0-2 17/133/0, 19/108/23, 17/120/13; tf-small s0-5 77/73/0, 49/101/0, 115/33/2, 136/14/0, 142/8/0, 123/27/0; tf-small-r22 s0-5 136/14/0, 135/15/0, 80/69/1, 117/33/0, 142/8/0, 130/20/0; tf-small-pcal s0-5 101/23/26, 136/9/5, 97/18/35, 142/5/3, 143/4/3, 129/4/17; gru-C s0-2 36/96/18, 41/33/76, 49/45/56 |
| T10 | Stage M: variants, nofb flights, M-log, M-risk | Claude | done 2026-12-01: step 1 `_scripts/p08/t10_variants.sh`, six nofb variants each `changed: ['risk_threshold']`; source/variant sha256 in `runs/phase08/stage-m/variants.log`. Live smoke 6 (`SMOKE=1 fly.sh pcal-nofb-seed0-M`): rc 0, `fallbacks_risk` 0 on 5/5 rows, `check_flight --nofb` OK. Six -M flights 22:28–22:41, rc 0, all pass `check_flight.py <dir> 1370000 75 --nofb`. S/C/T of 75: pcal-nofb s0-2 44/16/15, 68/4/3, 50/7/18 (sources 46/·/18, 68/·/3, 50/·/18); tf-small-nofb s0-2 33/42/0, 28/45/2, 57/16/2 (tf-small success 39, 29, 65). `_scripts/p08/mlog.py` → `mlog.json`: 39 timeout records (18/3/18, = known-good); pooled median fallback share 0.0, near-zero share 0.015 (0.02/0.10 per seed in json), no timeout course has `fallbacks_non_finite` > 0; both-success duration ratio pcal/tf-small 1.188, 1.066, 1.351. `_scripts/p08/mrisk.py` → `mrisk.json` (lower median): label-0 median risk teacher 4.79e-5 / 2.86e-5 / 5.58e-5, pcal 7.83e-3 / 7.61e-3 / 7.48e-3; 10-step survival pcal 0.924 / 0.926 / 0.928. Checks: both scripts exit 6 with PRED = parentless fixture 07eba50 (no output written); mrisk identity error ≤ 2.7e-20 and label-1 medians differ on all seeds; layout-list check good/bad fixtures rc 0/1. |
| T11 | Score, `results.md`, part 17 outcomes, final gates | Claude | done 2026-12-01: `score8.py --selftest` 18/18; mutants (R1 on seeds 0–5, margin 8, risk-term without M1) all killed; PRED refusal exit 6. `artifacts/score.json` + 18 same-lineage pair files. Outcomes: R1a failed (r22 mean successes 129.7 vs 133.7), R1b held (seed 3 29/10 p 0.0034), R2a failed (pcal ≥ 10 timeouts at 3 of 6), R2b/R2c held, R3/R4 held, R5 held, R6 failed (no difference shown, 9 against / 1 for), R7/R8/R9 held (R9 12/12); M1/M2/M3 held, M5 failed (0.015), M6 failed (33 vs 39, 57 vs 65); attribution: consistent with the risk term in the plan score. `results.md` written; part 17 outcomes appended to predictions.md (+22/−0, CRLF kept). Gates: suite 639 passed (= T6); `golden_fly.sh $G8/gru-B-final` equals `$G/gru-B` (5 episode rows / 16 cols, 471 step rows / 23 cols); `git diff 877a702 -- dreamnav/` empty; port-guard no finding for this project (3 findings in cs336 / philosophical-practice); status clean except `?? .claude/`. |

## Order and drop rule

T0 → T1 → T2 → T3 → T4 → T5 → T6 → T7 → T8 → T9 → T10 → T11.

- T1 runs before anything else that flies: if concurrency changes a flight, every later flight runs one
  at a time (spec §3.4 fallback; about 5.2 h serial for T9) and that is recorded under Deviations.
- T3 (`PRED`) is committed before any training (T7), any flight on 1380000–1380149 (T9) and any read of
  phase 07 `episodes.csv` / `steps.csv` values for stage M (T10). `fly.sh`, `mlog.py` and `mrisk.py`
  refuse to run unless `git merge-base --is-ancestor $PRED HEAD` succeeds (exit 6).
- T4–T6 (code) come before the runs that use them.
- **Smoke-id exemption.** Flights on the smoke ids 1950000–1950004 (T0 and T1 goldens, T8 and T10
  smokes) are not evidence and may run before `PRED` (spec §4, note of 2026-12-01).

Drop order, fixed now (spec §3.4), applied only inside T9 and only at the deadline:

- **Deadline: T9 launch time + 2 h 30 min** (four at a time; the budget is about 2 h), or **+ 6 h** if
  T1 forced serial flights. The launch time and the deadline are written into the T9 status row at
  launch. At the deadline, if drop-item names have not started, they are added to
  `_scripts/p08/skip.txt`; `fly_batch.sh` reads that file before starting each name and skips listed
  names. A running flight is never killed.

1. `tf-small-pcal` seeds 3–5 flights (the last three names in the batch list). Then pcal comparisons use
   seeds 0–2 (k = 3): rule v2 needs 2 of 3 for and none against; R2's "≥ 4 of 6" becomes "≥ 2 of 3".
2. `gru-C` seeds 0–2 (the three names before them). R4 is reported "not flown".

Nothing else is droppable. If time runs out before T9's first ten names are flown, the phase stops and
asks.

## Conventions (every task)

- **Scripts.** As phase 07 `plan.md` "Conventions", with `p08` for `p07`. Script files live in
  `C:\Users\Palomar\Desktop\RL&OC\Project\_scripts\p08\` and run from PowerShell as
  `wsl -d Ubuntu -- bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08/<name>.sh' <args>"`.
  Python goes in script files, never inline. Every shell script starts with `source
  "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08/header.inc"`, which is phase 07's
  `header.inc` plus:
  ```bash
  G8=~/dreamnav-golden/p08; R8=runs/phase08; S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08'
  S7='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p07'
  export OMP_NUM_THREADS=1
  ```
- **Tests are Claude's; code is Qwen's.** Claude writes the task's literal tests, runs them, records the
  red failure line (it must be the missing module/attribute, not a fixture error) and commits them red
  (`Add failing <x> tests`). Qwen writes the code (`Add <x>`). Claude never weakens an assertion to pass a
  diff; a wrong test is fixed by Claude and recorded under Deviations. One-line commit messages, no
  trailers.
- **Delegation.** Only through `bash _scripts/p08/qwen_run.sh <block.md>` (Git Bash), never
  `qwen-delegate.sh` directly (phase 07 Deviations: its `git add -AN` stages the parked file's absence).
  Qwen's sandbox has no torch: no `verify:` lines. Qwen edits only the one file its task names; it must
  not touch `tests/`, `dreamnav/`, or any other script. After every delegation `git status --porcelain`
  lists only that file plus `?? .claude/`.
- **Parking.** `data/planned-ranges.json` is tracked and is parked by `qwen_run.sh` in `~/p08-parked`
  (WSL home). `runs/**` and `data/**` bulk are git-ignored and never in the mount. Goldens live in
  `~/dreamnav-golden/p07` and `p08` (WSL home).
- **Review and known-bads.** After each accepted diff a **separate** adversarial-review agent attacks it
  before the gates. Then Claude runs the task's known-bads in a scratch copy under `/tmp/p08-<task>`,
  never in the shared tree. Each mutant must be killed; a survivor gets a test before the task closes.
- **No `--split test` anywhere.** Smoke ids are 1950000–1950004 (`--layout-offset 950000`). The evidence
  span 1380000–1380149 is flown only by `_scripts/p08/fly.sh` in T9.
- **Every guard** (`fly.sh` refusals and routing, `check_flight.py`, the concurrency overlap check, the
  recipe check, the pcal check, `score8.py`, `mlog.py`, `mrisk.py`) is validated on a known-good and a
  known-bad before it is trusted; both results go in the status row.
- **Long runs.** Training (T7) and batches (T9, T10) are launched detached:
  `nohup setsid bash <script> <args> > ~/p08-logs/<name>.out 2>&1 &`, so a closed terminal or a cleared
  session does not kill them.
- **Cold resume.** Every task's outputs are either committed or written to a path named in the task; a
  task that finds its output path already present stops and reads the status row instead of rerunning.
  A flight output directory without `summary.json` (`evaluate.py` writes every output at the end) is an
  aborted flight: move it to `$R8/aborted/<NAME>-<timestamp>`, fly it again, and record it under
  Deviations. `fly_batch.sh` skips a name whose `check_flight.py` already passes.

---

## T0 — baseline and set-up (Claude)

1. `git status` clean except `?? .claude/`; HEAD is the plan commit on `yikai-replication-seeds-pcal`.
2. Create `_scripts/p08/header.inc` (above), `pytest.sh` (header + `$PY -m pytest -q "$@" 2>&1 | tail -15`).
3. Copy `_scripts/p07/qwen_run.sh` to `_scripts/p08/qwen_run.sh`, replacing every `p07-parked` with
   `p08-parked`. Validate with the fake delegates as phase 07 did (`QWEN_RUN_DELEGATE`): known-good (only
   `git add -AN`) exit 0 with an empty index; known-bad (also stages a README change) exit 5 naming the
   file. Afterwards `git status --porcelain` shows only `?? .claude/`.
4. Full suite: record the count (expected 579 at `877a702`; any other number is recorded, not fixed).
5. Golden flights alone (no other flight running):
   - GRU: `bash $S7/golden_fly.sh $G8/gru-B-head`; `$PY $S7/compare_golden.py $G/gru-B $G8/gru-B-head`
     passes; known-bad (`$G/gru-B` against a copy with one `success` cell flipped) fails.
   - `tf-small` (new reference): `_scripts/p08/golden_tfs.sh <out>` = `golden_fly.sh` with `--world
     $TF6/tf-small/seed0/world-cal.pt`. Fly it twice alone, to `$G8/tfs-B-a` and `$G8/tfs-B-b`;
     `compare_golden.py` finds them equal (this is the reference for T1).

Acceptance: all five recorded in the status row. No commit except the status row.

## T1 — concurrency determinism (Claude) — riskiest, first

`_scripts/p08/concurrency_check.sh <golden-script> <out-dir> <bg-episodes>` (no `pgrep`):

1. Starts three background flights, i = 0, 1, 2:
   `$PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $TF6/tf-small/seed$i/world-cal.pt --stop-table $ST --split val --layout-offset 950000 --episodes <bg-episodes> --seed 0 --output /tmp/p08-t1/<run>/bg$i > /tmp/p08-t1/<run>/bg$i.log 2>&1 &`
   and stores each PID from `$!`.
2. Waits until every `bg$i.log` contains `PyTorch ready` (`dreamnav/cli.py` prints it with `flush=True`),
   timeout 120 s, else exit 4. Then sleeps 10 s, so all three are flying.
3. Flies the golden: `bash <golden-script> <out-dir>`.
4. Overlap check, written so that `set -e` cannot mask it: for every stored PID, `kill -0 $pid` must
   succeed, **and** `/tmp/p08-t1/<run>/bg$i/summary.json` must not exist yet (`evaluate.py` writes all
   outputs at the end). If either fails for any i: print `no overlap` and `exit 7`. Then `wait` for the
   three PIDs.

Runs:
- **Live smoke (the check):** with `<bg-episodes>` = 20,
  `concurrency_check.sh $S7/golden_fly.sh $G8/gru-B-load 20` and
  `concurrency_check.sh $S/golden_tfs.sh $G8/tfs-B-load 20`. **Both** must hold:
  `compare_golden.py $G/gru-B $G8/gru-B-load` and `compare_golden.py $G8/tfs-B-a $G8/tfs-B-load`.
- **Known-bad for the overlap guard:** `concurrency_check.sh $S7/golden_fly.sh /tmp/p08-t1/short 1`
  (background flights of one course finish before the golden does) must exit 7.
- The known-bad for `compare_golden.py` is T0 step 5's.

Decision, recorded in the status row: both equal → T9 and T10 fly four at a time. Otherwise → all later
flights one at a time, recorded under Deviations; T9's estimate becomes about 5.2 h and the T9 deadline
+ 6 h.

## T2 — span, registration, range test (Claude)

1. **Red test** `tests/test_phase08_ranges.py`:
   ```python
   import importlib.util
   from pathlib import Path


   def load(name):
       spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
       module = importlib.util.module_from_spec(spec)
       spec.loader.exec_module(module)
       return module


   def test_phase08_courses_are_planned_and_overlap_nothing():
       rows = load("check_ranges").collect_planned(Path(__file__).parents[1] / "data")
       by_range = {(row["first"], row["last"]): row for row in rows}
       assert by_range[(1380000, 1380149)] == {"name": "phase 08 replication courses",
                                               "first": 1380000, "last": 1380149, "scenarios": ["challenge"]}
       others = [row for row in rows if (row["first"], row["last"]) != (1380000, 1380149)]
       assert all(row["last"] < 1380000 or row["first"] > 1380149 for row in others)
   ```
   It fails with `KeyError: (1380000, 1380149)`. Record that.
2. **Span smoke (live smoke 1).** `_scripts/p08/span_smoke.py` is `_scripts/p07/span_smoke.py` with the
   range 1380000–1380150. It must print `150/150 generate with a route`. Known-bad: the same script with
   `assert env.layout_id == layout + 1` must fail. If any id fails to generate, stop: move the span to the
   next free block (1390000) in this plan and the spec, recorded under Deviations.
3. **Registration** `_scripts/p08/register_ranges.py` (modelled on phase 07's; keeps CRLF; asserts each
   anchor string occurs once):
   - `data/planned-ranges.json`: append `{"name": "phase 08 replication courses", "first": 1380000, "last": 1380149, "scenarios": ["challenge"]}`.
   - `seed-ranges.md`: add `| 1380000–1380149 | val | challenge | phase 08 replication courses |` after
     the 1370000 row of the Planned table, and the sentence "1380000–1380149 (val, challenge) are the
     phase 08 courses: flown in arm B by the GRU, `tf-small`, `tf-small-r22` and `tf-small-pcal`, and in
     arms A and C by the GRU, never logged to `data/`." after the phase 07 sentence.

   Then `$PY scripts/check_ranges.py data --retired data/flights` exits 0; the range test passes; CRLF
   check (`raw.count(b"\n") == raw.count(b"\r\n")`) passes for `seed-ranges.md`; full suite = T0 + 1.
   Commit `Register phase 08 courses`.

## T3 — predictions part 17 (Claude)

`_scripts/p08/add_part17.py` appends to `docs/phases/04-data-and-world-model/predictions.md`:
`## Part 17 — replication, seeds, pcal mechanism (committed <date>, before any training, evidence flight or stage M read)`.
Content: spec §4 **verbatim** (the "what was looked at" paragraph, rules v2/v1, the cross-pairing rule,
R1–R9, M1–M6 and M4, the attribution), preceded by a set-up paragraph naming the span and command
(`--layout-offset 380000 --episodes 150`), every arm with its checkpoint path (T7 paths below), the stage
M span and variants, the drop order and its k = 3 consequences, and the user decisions of spec §8 with
the spec SHA. The script asserts that the last `## Part` heading in the file is Part 16 and that "Part 17" does not yet occur.

Commit `Register predictions for phase 08`. Record its full SHA here as **`PRED`**; it is written into
`fly.sh`, `mlog.py` and `mrisk.py`.

Acceptance: the commit exists and is a descendant of `70e42e2`; `PRED` recorded; `git diff PRED~1 PRED
--stat` shows only `predictions.md`.

---

## T4 — `scripts/phase08_rules.py` (tests Claude, code Qwen)

### Interfaces

```python
# scripts/phase08_rules.py
import sys
from itertools import product
from math import ceil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_compare import mcnemar_exact  # noqa: E402

def need_for(k: int) -> int:            # ceil(2k/3): 2 for k = 2 or 3, 4 for k = 6
def rule_v2(base_successes, arm_successes, rows, margin=16) -> dict
def rule_v1(base_successes, arm_successes, rows, margin=16) -> dict
def cross_pairings(base_success, arm_success, margin=16) -> dict
```

- `rows` is a list of `{"base_only": int, "arm_only": int, "p": float, ...}`, one per seed, in the same
  order as the success lists. `ValueError` unless `len(base_successes) == len(arm_successes) == len(rows)`
  and that length ≥ 1 (empty lists raise `ValueError`).
- Significance is `p < 0.05` (strict). "For the arm" means `arm_only > base_only`; "against" means
  `base_only > arm_only`.
- Both rules return `{"base_mean", "arm_mean", "failures_below", "significant_for_arm",
  "significant_against_arm", "need", "verdict"}`, where `failures_below = arm_mean - base_mean` (success
  gap = failure gap with equal course counts) and `need = need_for(len(rows))`.
- `rule_v2` verdict, checked in this order: `"improvement"` if `failures_below >= margin` and
  for ≥ need and against == 0; `"worse"` if `-failures_below >= margin` and against ≥ need and for == 0;
  `"seed-dependent"` if for ≥ 1 and against ≥ 1; else `"no difference shown"`.
- `rule_v1` verdict: `"improvement"` if `failures_below >= margin` and for ≥ need; `"worse"` if
  `-failures_below >= margin` and against ≥ need; else `"no difference shown"`.
- `cross_pairings(base_success, arm_success, margin)`: each argument is `{seed: {layout_id: bool}}`.
  `ValueError` if any two maps have different layout sets. For every `(base_seed, arm_seed)` in
  `product(sorted(base), sorted(arm))`: `base_only` = layouts True in base and False in arm, `arm_only`
  the reverse, `p = mcnemar_exact(base_only, arm_only)`. `gap` = mean successes of arm seeds − mean of
  base seeds. With n pairings and `need = ceil(2n/3)`: `"better"` if gap ≥ margin, for ≥ need and
  against == 0; `"worse"` if −gap ≥ margin, against ≥ need and for == 0; else `"no difference shown"`.
  Returns `{"pairings": [{"base_seed", "arm_seed", "base_only", "arm_only", "p"}], "gap",
  "significant_for_arm", "significant_against_arm", "verdict"}`.
- No `main`, no file I/O.
- *(T4 review, 2026-12-01)* Means and the gap are computed exactly (`fractions.Fraction(sum, len)`); verdicts compare the exact value, the returned `base_mean`, `arm_mean`, `failures_below`, `gap` are floats. `cross_pairings` raises `ValueError` if either argument is empty and also returns `need`. Ten tests were added (28 in total).

### Tests (literal; Claude commits these red): `tests/test_phase08_rules.py`

```python
import importlib.util
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = load("phase08_rules")


def sig(base_only, arm_only):
    return {"base_only": base_only, "arm_only": arm_only, "p": 0.01}


def ns(base_only, arm_only):
    return {"base_only": base_only, "arm_only": arm_only, "p": 0.5}


def success_map(n_true, n=150, first=1380000):
    return {first + i: i < n_true for i in range(n)}


def test_need_for():
    assert [R.need_for(k) for k in (2, 3, 6)] == [2, 2, 4]


def test_v2_improvement_needs_margin_count_and_no_reversal():
    assert R.rule_v2([100] * 3, [120] * 3, [sig(1, 21)] * 2 + [ns(3, 5)])["verdict"] == "improvement"
    assert R.rule_v2([100] * 3, [115] * 3, [sig(1, 21)] * 3)["verdict"] == "no difference shown"
    assert R.rule_v2([100] * 3, [120] * 3, [sig(1, 21)] + [ns(3, 5)] * 2)["verdict"] == "no difference shown"
    assert R.rule_v2([100] * 3, [120] * 3, [sig(1, 21)] * 2 + [sig(21, 1)])["verdict"] == "seed-dependent"


def test_v2_margin_is_inclusive():
    assert R.rule_v2([100] * 3, [116] * 3, [sig(1, 17)] * 3)["verdict"] == "improvement"


def test_v2_worse_mirror_and_reversal():
    assert R.rule_v2([120] * 3, [100] * 3, [sig(21, 1)] * 2 + [ns(5, 3)])["verdict"] == "worse"
    assert R.rule_v2([120] * 3, [100] * 3, [sig(21, 1)] * 2 + [sig(1, 21)])["verdict"] == "seed-dependent"


def test_v2_six_seeds_need_four():
    assert R.rule_v2([100] * 6, [120] * 6, [sig(1, 21)] * 3 + [ns(3, 5)] * 3)["verdict"] == "no difference shown"
    out = R.rule_v2([100] * 6, [120] * 6, [sig(1, 21)] * 4 + [ns(3, 5)] * 2)
    assert out["verdict"] == "improvement" and out["need"] == 4 and out["significant_for_arm"] == 4


def test_v2_seed_dependent_without_margin():
    assert R.rule_v2([100] * 3, [101] * 3, [sig(1, 21), sig(21, 1), ns(3, 3)])["verdict"] == "seed-dependent"


def test_p_exactly_005_is_not_significant():
    edge = {"base_only": 1, "arm_only": 21, "p": 0.05}
    assert R.rule_v2([100] * 3, [120] * 3, [edge] * 3)["verdict"] == "no difference shown"


def test_v1_ignores_reversals():
    rows = [sig(1, 21)] * 2 + [sig(21, 1)]
    assert R.rule_v1([100] * 3, [120] * 3, rows)["verdict"] == "improvement"
    assert R.rule_v1([100] * 3, [115] * 3, rows)["verdict"] == "no difference shown"
    assert R.rule_v1([120] * 3, [100] * 3, [sig(21, 1)] * 2 + [sig(1, 21)])["verdict"] == "worse"


def test_rule_outputs():
    out = R.rule_v2([100, 110, 90], [120, 130, 110], [sig(1, 21)] * 3)
    assert out["base_mean"] == 100 and out["arm_mean"] == 120 and out["failures_below"] == 20
    assert out["significant_for_arm"] == 3 and out["significant_against_arm"] == 0 and out["need"] == 2


def test_rule_rejects_length_mismatch():
    with pytest.raises(ValueError):
        R.rule_v2([100] * 3, [120] * 2, [sig(1, 21)] * 3)
    with pytest.raises(ValueError):
        R.rule_v1([100] * 3, [120] * 3, [sig(1, 21)] * 2)


def test_cross_pairings_counts_every_pair():
    base = {0: success_map(140), 1: success_map(140)}
    arm = {0: success_map(100), 1: success_map(100), 2: success_map(100)}
    out = R.cross_pairings(base, arm)
    assert [(p["base_seed"], p["arm_seed"]) for p in out["pairings"]] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    assert all(p["base_only"] == 40 and p["arm_only"] == 0 for p in out["pairings"])
    assert out["significant_against_arm"] == 6 and out["verdict"] == "worse" and out["gap"] == -40


def test_cross_pairings_one_reverse_pair_blocks_verdict():
    out = R.cross_pairings({0: success_map(140), 1: success_map(100)}, {0: success_map(120)})
    assert out["significant_for_arm"] == 1 and out["significant_against_arm"] == 1
    assert out["verdict"] == "no difference shown"


def test_cross_pairings_better():
    out = R.cross_pairings({0: success_map(100)}, {0: success_map(120), 1: success_map(118)})
    assert out["verdict"] == "better" and out["gap"] == 19


def test_cross_pairings_p_uses_nav_compare():
    nav = load("nav_compare")
    out = R.cross_pairings({0: success_map(130)}, {0: success_map(120)})
    assert out["pairings"][0]["p"] == nav.mcnemar_exact(10, 0)


def test_rule_rejects_empty_lists():
    with pytest.raises(ValueError):
        R.rule_v2([], [], [])


def test_cross_pairings_mixed_base_seeds_no_difference():
    out = R.cross_pairings({0: success_map(140), 1: success_map(100)},
                           {0: success_map(100), 1: success_map(100), 2: success_map(100)})
    assert out["significant_against_arm"] == 3 and out["significant_for_arm"] == 0
    assert out["verdict"] == "no difference shown"


def test_cross_pairings_one_bad_arm_seed_no_difference():
    out = R.cross_pairings({0: success_map(100)}, {0: success_map(140), 1: success_map(140), 2: success_map(80)})
    assert out["significant_for_arm"] == 2 and out["significant_against_arm"] == 1
    assert out["verdict"] == "no difference shown"


def test_cross_pairings_rejects_different_layouts():
    with pytest.raises(ValueError):
        R.cross_pairings({0: success_map(10)}, {0: success_map(10, first=1370000)})
```

Red: `FileNotFoundError` / `No such file ... phase08_rules.py` at collection. Commit `Add failing phase 08
rules tests`.

### Delegation block (to Qwen)

Create `scripts/phase08_rules.py` exactly as the Interfaces block says (module docstring one line; each
function with a one-line docstring). Edit no other file. Do not add a `main`.

### Acceptance

`pytest.sh tests/test_phase08_rules.py` all pass (28 after the T4 review); full suite = T2 + 28. Known-bad selftest of the
scoring is not needed beyond the mutants below, since these tests are the known-good/bad set.

### Known-bads (Claude, `/tmp/p08-t4`)

1. v2 drops `against == 0` from improvement. 2. `p <= 0.05`. 3. `need` fixed at 2. 4. `margin` compared
with `>`. 5. `cross_pairings` pairs only equal seeds. 6. `cross_pairings` `gap` sign reversed.
7. `rule_v1` counts reversals (behaves as v2). Each must fail at least one test.

## T5 — `scripts/calibration_variant.py` (tests Claude, code Qwen)

### Interfaces

```python
# scripts/calibration_variant.py
import argparse
import math
from pathlib import Path

import torch

def same(x, y) -> bool
def differing_keys(a: dict, b: dict) -> set
def write_variant(source, output, threshold=1.0) -> set
def planner_calibration_problems(checkpoint: dict) -> list
def main(argv=None) -> int
```

- `same`: tensors → `isinstance` both, equal dtype and shape and `torch.equal`; dicts → same key set and
  `same` for every key; lists/tuples → same type, length and `same` elementwise; anything else → `x == y`.
- `differing_keys(a, b)`: the set of top-level keys present in only one of them or whose values are not
  `same`.
- `write_variant`: `FileExistsError` if `output` exists (nothing written). Loads `source` with
  `torch.load(source, map_location="cpu", weights_only=True)`; `ValueError` if `"collision_a"` is
  missing (nothing written). Writes a shallow copy with `risk_threshold = float(threshold)` via
  `torch.save`, re-loads the written file the same way, and returns `differing_keys(source_ckpt,
  reloaded)`.
- `planner_calibration_problems(checkpoint)`: returns a list of strings, empty when all hold:
  `checkpoint.get("calibration", {}).get("regime") == "planner"`; `collision_a` present, finite and > 0;
  `collision_b` present and finite; `risk_threshold` present, finite and 0 < t < 1. Never raises for a
  missing key.
- `main(argv)`: `calibration_variant.py SOURCE OUTPUT [--threshold FLOAT]` (default 1.0) calls
  `write_variant` through the module attribute (so a test can replace it), prints `changed: <sorted
  keys>`, and returns 0 if the result is exactly `{"risk_threshold"}`, or if it is empty **and** the
  source's `risk_threshold` (loaded with `weights_only=True`) equals the requested threshold; else 1.
  *(T5 review)* Before writing, `main` returns 2 (nothing written) unless `math.isfinite(t) and 0 < t <= 1`;
  when it returns 1 it deletes the output file.

### Tests (literal; Claude commits these red): `tests/test_calibration_variant.py`

```python
import importlib.util
import math
from pathlib import Path

import pytest
import torch


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V = load("calibration_variant")


def ckpt(**over):
    base = {"model": {"w": torch.arange(6.).reshape(2, 3), "b": torch.zeros(2)}, "config": {"d_model": 64},
            "collision_a": 0.418, "collision_b": -1.13, "risk_threshold": 0.4,
            "calibration": {"regime": "planner", "nan_masked": 0, "transitions": 10}}
    base.update(over)
    return base


def reload(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_variant_changes_only_the_threshold(tmp_path):
    torch.save(ckpt(), tmp_path / "src.pt")
    changed = V.write_variant(tmp_path / "src.pt", tmp_path / "v.pt")
    out = reload(tmp_path / "v.pt")
    assert changed == {"risk_threshold"}
    assert out["risk_threshold"] == 1.0 and isinstance(out["risk_threshold"], float)
    assert out["collision_a"] == 0.418 and out["collision_b"] == -1.13
    assert torch.equal(out["model"]["w"], torch.arange(6.).reshape(2, 3))
    assert V.differing_keys(reload(tmp_path / "src.pt"), out) == {"risk_threshold"}


def test_variant_threshold_argument(tmp_path):
    torch.save(ckpt(), tmp_path / "src.pt")
    V.write_variant(tmp_path / "src.pt", tmp_path / "v.pt", threshold=0.7)
    assert reload(tmp_path / "v.pt")["risk_threshold"] == 0.7


def test_variant_refuses_existing_output(tmp_path):
    torch.save(ckpt(), tmp_path / "src.pt")
    (tmp_path / "v.pt").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        V.write_variant(tmp_path / "src.pt", tmp_path / "v.pt")
    assert (tmp_path / "v.pt").read_bytes() == b"keep"


def test_variant_refuses_uncalibrated(tmp_path):
    source = ckpt()
    del source["collision_a"]
    torch.save(source, tmp_path / "src.pt")
    with pytest.raises(ValueError):
        V.write_variant(tmp_path / "src.pt", tmp_path / "v.pt")
    assert not (tmp_path / "v.pt").exists()


def test_differing_keys_sees_tensor_nested_and_missing_changes():
    a = ckpt()
    b = ckpt(model={"w": torch.arange(6.).reshape(2, 3) + 1e-6, "b": torch.zeros(2)})
    assert V.differing_keys(a, b) == {"model"}
    c = ckpt(calibration={"regime": "teacher", "nan_masked": 0, "transitions": 10})
    assert V.differing_keys(a, c) == {"calibration"}
    d = ckpt()
    del d["config"]
    assert V.differing_keys(a, d) == {"config"}
    e = ckpt(model={"w": torch.arange(6.).reshape(2, 3).double(), "b": torch.zeros(2)})
    assert V.differing_keys(a, e) == {"model"}
    assert V.differing_keys(a, ckpt()) == set()


def test_planner_calibration_problems():
    assert V.planner_calibration_problems(ckpt()) == []
    assert V.planner_calibration_problems(ckpt(calibration={"transitions": 10}))
    for bad in (dict(collision_a=0.0), dict(collision_a=-0.4), dict(collision_a=math.nan),
                dict(collision_a=None), dict(collision_b=math.inf), dict(risk_threshold=0.0),
                dict(risk_threshold=1.0), dict(risk_threshold=1.5), dict(risk_threshold=-0.2),
                dict(risk_threshold=math.nan)):
        assert V.planner_calibration_problems(ckpt(**bad)), bad
    assert V.planner_calibration_problems({"model": {}})
    for key in ("collision_b", "risk_threshold"):
        missing = ckpt()
        del missing[key]
        assert V.planner_calibration_problems(missing), key


def test_cli(tmp_path):
    torch.save(ckpt(), tmp_path / "src.pt")
    assert V.main([str(tmp_path / "src.pt"), str(tmp_path / "v.pt")]) == 0
    assert reload(tmp_path / "v.pt")["risk_threshold"] == 1.0
    assert V.main([str(tmp_path / "src.pt"), str(tmp_path / "w.pt"), "--threshold", "0.4"]) == 0


def test_cli_fails_when_more_or_nothing_changed(tmp_path, monkeypatch):
    torch.save(ckpt(), tmp_path / "src.pt")
    monkeypatch.setattr(V, "write_variant", lambda *a, **k: {"risk_threshold", "collision_b"})
    assert V.main([str(tmp_path / "src.pt"), str(tmp_path / "x.pt")]) == 1
    monkeypatch.setattr(V, "write_variant", lambda *a, **k: set())
    assert V.main([str(tmp_path / "src.pt"), str(tmp_path / "y.pt"), "--threshold", "1.0"]) == 1
```

Red: missing module at collection. Commit `Add failing calibration variant tests`.

### Delegation block, acceptance, known-bads

Qwen creates `scripts/calibration_variant.py` per the Interfaces; edits nothing else. Acceptance: 8
tests pass (16 after the T5 additions); full suite = T4 + 16. Known-bads (`/tmp/p08-t5`): (1) variant also rewrites `collision_b`;
(2) no `FileExistsError` check; (3) `same` uses `torch.allclose`; (4) `same` ignores dtype; (5)
`planner_calibration_problems` accepts threshold 1.0; (6) accepts a missing regime; (7) `differing_keys`
ignores keys missing on one side; (8) `main` returns 0 for any non-empty result; (9) `main` returns 0
for an empty result regardless of the threshold; (10) no upper bound on the threshold; (11) a missing
`collision_b` is accepted. Each must fail a test.

## T6 — `scripts/pcal_mechanism.py` (tests Claude, code Qwen)

### Interfaces

```python
# scripts/pcal_mechanism.py
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_compare import parse_bool  # noqa: E402

RAW = ("raw_a0", "raw_a1", "raw_a2", "raw_a3")

def read_csv(path) -> list                      # list of dicts, csv.DictReader
def timeout_course_shares(steps_rows, episodes_rows, zero_eps=0.05) -> list
def durations_both_success(base_episodes, arm_episodes) -> list
```

- `timeout_course_shares`: for every episode row with `parse_bool(row["timeout"])`, in increasing
  `layout_id`: `rows` = number of step rows with that `layout_id` (compared as int); `ValueError` if 0.
  Returns `{"layout_id": int, "rows": rows, "fallback_share": int(row["fallbacks_risk"]) / rows,
  "near_zero_share": (number of those step rows with max(abs(float(r[c])) for c in RAW) < zero_eps) /
  rows}`. Only `raw_a*` columns are read, never `a0..a3`.
- `durations_both_success(base, arm)`: `ValueError` if the two layout_id sets differ; else
  `[(layout_id, float(base duration_s), float(arm duration_s))]` for layouts where both `success` are
  True, in increasing layout_id.

### Tests (literal; Claude commits these red): `tests/test_pcal_mechanism.py`

```python
import importlib.util
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = load("pcal_mechanism")


def step(layout, *raw):
    return {"layout_id": str(layout), "raw_a0": str(raw[0]), "raw_a1": str(raw[1]),
            "raw_a2": str(raw[2]), "raw_a3": str(raw[3])}


def ep(layout, success, timeout, fallbacks_risk=0, duration=10.0):
    return {"layout_id": str(layout), "success": str(success), "timeout": str(timeout),
            "collision": str(not success and not timeout), "fallbacks_risk": str(fallbacks_risk),
            "duration_s": str(duration)}


def test_shares_only_for_timeouts():
    steps = ([step(1, 0, 0, 0, 0)] * 4 + [step(1, 0.5, 0, 0, 0)] * 6
             + [step(2, 0.01, -0.04, 0.0, 0.049)] * 5 + [step(3, 1, 1, 1, 1)] * 3)
    eps = [ep(2, False, True, fallbacks_risk=0), ep(1, False, True, fallbacks_risk=2), ep(3, True, False)]
    out = M.timeout_course_shares(steps, eps)
    assert out == [{"layout_id": 1, "rows": 10, "fallback_share": 0.2, "near_zero_share": 0.4},
                   {"layout_id": 2, "rows": 5, "fallback_share": 0.0, "near_zero_share": 1.0}]


def test_near_zero_threshold_is_strict_and_absolute():
    steps = [step(1, -0.05, 0, 0, 0), step(1, 0, 0, 0, -0.0499)]
    assert M.timeout_course_shares(steps, [ep(1, False, True)])[0]["near_zero_share"] == 0.5
    assert M.timeout_course_shares(steps, [ep(1, False, True)], zero_eps=0.1)[0]["near_zero_share"] == 1.0


def test_timeout_without_steps_is_an_error():
    with pytest.raises(ValueError):
        M.timeout_course_shares([step(2, 0, 0, 0, 0)], [ep(1, False, True)])


def test_shares_use_raw_not_applied_actions():
    row = step(1, 0, 0, 0, 0) | {"a0": "0.9", "a1": "0.9", "a2": "0.9", "a3": "0.9"}
    assert M.timeout_course_shares([row], [ep(1, False, True)])[0]["near_zero_share"] == 1.0


def test_durations_both_success():
    base = [ep(1, True, False, duration=10.0), ep(2, True, False, duration=12.0), ep(3, False, True)]
    arm = [ep(3, True, False, duration=9.0), ep(1, True, False, duration=15.0), ep(2, False, False)]
    assert M.durations_both_success(base, arm) == [(1, 10.0, 15.0)]
    base2 = [ep(5, True, False, duration=5.0), ep(4, True, False, duration=4.0)]
    arm2 = [ep(4, True, False, duration=8.0), ep(5, True, False, duration=6.0)]
    assert M.durations_both_success(base2, arm2) == [(4, 4.0, 8.0), (5, 5.0, 6.0)]
    with pytest.raises(ValueError):
        M.durations_both_success(base, arm[:2])


def test_read_csv(tmp_path):
    (tmp_path / "e.csv").write_text("layout_id,timeout\n7,True\n")
    assert M.read_csv(tmp_path / "e.csv") == [{"layout_id": "7", "timeout": "True"}]
```

Red: missing module. Commit `Add failing pcal mechanism tests`. Qwen creates the file only.
Acceptance: 6 pass; full suite = T5 + 6. Known-bads (`/tmp/p08-t6`): (1) reads `a0..a3`; (2) `<=`
instead of `<`; (3) no `abs`; (4) fallback share divided by all step rows of the flight; (5) unsorted
output (either function); (6) `durations_both_success` without the layout-set check. Each must fail a test.

---

## T7 — seeds 3–5: training, calibration, pcal (Claude)

Paths: `R8W=runs/phase08/world`; outputs `$R8W/tf-small/seed$s/{world.pt,world-cal.pt}`,
`$R8W/tf-small-r22/seed$s/{world.pt,world-cal.pt}`, `$R8W/tf-small-pcal/seed$s/world-pcal.pt`, s ∈ {3,4,5}.

1. **Scripts.** `_scripts/p08/train_tf.sh <seed> <out>` = `_scripts/p06/train.sh` (size small; flags
   exactly as spec §3.3, including `--rollout-steps 5`) with the p08 header. `_scripts/p08/train_r22.sh`
   = `_scripts/p07/train_r22.sh` with the p08 header. Both refuse an existing output.
2. **Recipe check** `_scripts/p08/check_recipe.py <new training.json> <reference training.json>`:
   compares `architecture`, `data_sources`, `val_sources`, `train_transitions`, `lead_steps`,
   `model_config`, `patience`, `positive_weight`, `lead_positive_weight`, `rollout_training_steps`,
   `sequence_length` (keys of phase 06 seed 0's `training.json`), plus every other key whose name
   contains `rollout`; prints the compared keys. `training.json` has no `epochs` key, so it also asserts
   `stopped_epoch == best_epoch + patience or stopped_epoch == 100`. Separately, `diff` of the
   `train-world` lines of `_scripts/p08/train_tf.sh` and `_scripts/p06/train.sh` (and of
   `train_r22.sh` and phase 07's) must show no flag difference. References: `$TF6/tf-small/seed0` for
   `tf-small`, `runs/phase07/world/tf-small-r22/seed0` for r22. Known-good: phase 06 seed 1 against seed 0
   passes. Known-bad: a copy with `train_transitions` changed fails; a `tf-small` file checked against the
   r22 reference fails (rollout settings differ).
3. **Live smoke 2.** One epoch (`--epochs 1`) of each recipe for seed 3 to `/tmp/p08-t7/`; each loads with
   `dreamnav.model.load_world_model`; `check_recipe.py` passes except the `stopped_epoch` assertion
   (one epoch; recorded).
4. **Training.** Six runs in parallel (`train_all.sh`, launched with `nohup setsid`), one thread each. Record per run: best epoch,
   stopped epoch, seconds, `best_val_loss`. Then `check_recipe.py` for all six.
5. **Teacher calibration** of all six: `calibrate --world <dir>/world.pt --data $VAL4 --output
   <dir>/world-cal.pt` (as `_scripts/p07/t7_train.sh`). Record a, b, threshold.
6. **pcal fits** for `tf-small` seeds 3–5: `calibrate --regime planner --world $R8W/tf-small/seed$s/world.pt
   --data $VALC --output $R8W/tf-small-pcal/seed$s/world-pcal.pt`.
7. **pcal check** `_scripts/p08/pcal_check8.py <world-pcal.pt> <world.pt>`: loads the checkpoint
   (`weights_only=True`), requires `planner_calibration_problems(ckpt) == []`
   (`scripts/calibration_variant.py`), then `model, checkpoint = load_world_model(<world.pt>)`, reads
   episodes with `dreamnav.calibrate._read_validation_data(checkpoint, VALC_LIST)` where `VALC_LIST =
   ["data/val-challenge-v2", "data/val-mpc-challenge"]` (a list), and runs
   `logits, labels = imagined_logits(model, episodes, "subgoal", EnvConfig(**checkpoint["env_config"]))`
   (as `dreamnav/calibrate.py` `calibrate`); requires ≥ 99 % finite logits. Known-good:
   `runs/phase07/world/tf-small-pcal/seed0/world-pcal.pt` with `$TF6/tf-small/seed0/world.pt` passes.
   Known-bads: `$TF6/tf-small/seed0/world-cal.pt` fails (regime not planner); a copy of
   `$TF6/tf-small/seed0/world.pt` in `/tmp/p08-t7/` with every weight set to NaN fails the
   finite-logits branch.
8. **Live smoke 3.** The seed 3 pcal fit is run a second time to `/tmp/p08-t7/pcal3b.pt`;
   `$S7/compare_ckpt.py` finds them equal.

Acceptance: six `world-cal.pt` and three `world-pcal.pt` exist; recipe and pcal checks pass with
known-good/bad recorded; smokes 2–3 recorded. Commit the status row (`Record phase 08 training`).

## T8 — flight scripts and smoke flights (Claude)

1. **`_scripts/p08/fly.sh <NAME>`**, from phase 07's `fly.sh`. Constants: `PRED=<T3 SHA>`. Names and
   routing (anything else exit 8):

   | NAME | checkpoint | controller | span |
   |---|---|---|---|
   | `gru-{A,B,C}-seed{0,1,2}` | `$L5/seed$s/world-cal.pt` | A `mpc`, B `mpc+subgoal`, C `mpc+veto` | fresh |
   | `tf-small-seed{0..5}-B` | s ≤ 2 `$TF6/tf-small/seed$s/world-cal.pt`; else `$R8W/tf-small/seed$s/world-cal.pt` | `mpc+subgoal` | fresh |
   | `tf-small-r22-seed{0..5}-B` | s ≤ 2 `$R7/world/tf-small-r22/seed$s/world-cal.pt`; else `$R8W/tf-small-r22/seed$s/world-cal.pt` | `mpc+subgoal` | fresh |
   | `tf-small-pcal-seed{0..5}-B` | s ≤ 2 `$R7/world/tf-small-pcal/seed$s/world-pcal.pt`; else `$R8W/tf-small-pcal/seed$s/world-pcal.pt` | `mpc+subgoal` | fresh |
   | `{pcal,tf-small}-nofb-seed{0,1,2}-M` | `$R8/stage-m/<variant>/seed$s/world.pt` | `mpc+subgoal` | stage M |

   Fresh: `--layout-offset 380000 --episodes 150`, output `$R8/<NAME>`. Stage M: `--layout-offset 370000
   --episodes 75`, output `$R8/stage-m/<NAME>`. All: `--scenario challenge --split val --seed 0 --stop-table
   $ST --step-log`. `SMOKE=1` overrides to `--layout-offset 950000 --episodes 5`, output
   `/tmp/p08-smoke/<NAME>`. Latency gate (phase 07 exit 9): the bench row of seed 0 of the source model
   (r22 → `$R7/bench-r22.json`, gru (arms A, B, C) → its row of `runs/phase06/bench.json` as phase 07 `fly.sh`, `tf-small` / pcal / nofb → `tf-small` seed 0's
   row of `runs/phase06/bench.json`). Refusals: output exists (3), `dreamnav` or `scripts` dirty (5),
   `PRED` not an ancestor (6), unknown name (8), gate (9). `DRY=1` prints `CKPT CONTROLLER OFFSET EPISODES
   OUT` and exits 0.
2. **Routing check** `_scripts/p08/route_check.sh`: `DRY=1` for all 33 names against a literal expected
   table in the script; known-bad names `tf-small-seed6-B`, `gru-D-seed0`, `gru-B-seed3` exit 8. Refusals 3,
   5 and 6 are each triggered once (existing dir; a scratch-dirty `scripts/`; a fake `PRED`) and the exit
   codes recorded.
3. **`_scripts/p08/check_flight.py <dir> <first> <n> <controller> <checkpoint> [--nofb]`**:
   `episodes.csv` has n rows, the layout_id set is exactly `range(first, first + n)`, every row's
   `controller` column equals `<controller>`; `summary.json` has `layout_seed_start == first`,
   `list(summary["controllers"]) == [<controller>]`, and `checkpoint_sha256` has exactly one entry whose
   value equals the sha256 of `<checkpoint>`. With `--nofb`: the checkpoint's `risk_threshold == 1.0` and
   `fallbacks_risk == 0` on every row. `fly.sh` calls it after every flight with its own routing.
   Known-good: `runs/phase07/gru-seed0-B 1370000 75 mpc+subgoal $L5/seed0/world-cal.pt`. Known-bads: the
   same with `1380000`; with `74`; with controller `mpc` (gru-B checked as A); with `$L5/seed1/world-cal.pt`;
   and `--nofb` on a pcal flight (threshold 0.40).
4. **`_scripts/p08/fly_batch.sh <names-file>`**: `xargs -P 4` (or `-P 1` if T1 failed) over the names.
   For each name, before starting: skip if listed in `_scripts/p08/skip.txt` (log `skipped NAME`); skip
   if `check_flight.py` already passes on its output (log `done NAME`); if the output exists without
   `summary.json`, move it to `$R8/aborted/<NAME>-<timestamp>` (log `aborted NAME`). Then `fly.sh NAME`,
   appending `flew NAME rc=<rc> <time>` to `~/p08-logs/batch.out`; one failure never stops the others.
   Launched with `nohup setsid`. Known-good/bad on smoke names: a listed name is skipped; a finished
   name is skipped; a planted summary-less directory is moved.
5. **Live smoke 5.** `SMOKE=1` flights of `gru-A-seed0`, `gru-C-seed0`, `gru-B-seed0`,
   `tf-small-r22-seed3-B` (latency-gate mapping for a new seed), `tf-small-pcal-seed3-B`: rc 0 and
   `check_flight.py /tmp/p08-smoke/<NAME> 1950000 5` passes for each.

Acceptance: routing table, refusals, `check_flight.py` known-good/bad and smoke 5 recorded. Copy the
scripts into `docs/phases/08-replication-seeds-pcal/artifacts/`; commit `Add phase 08 flight scripts`.

## T9 — evidence flights (Claude)

`_scripts/p08/t9_names.txt`, in this order (droppables last, drop item 1 at the very end):
`gru-B-seed0..2`, `gru-A-seed0..2`, `tf-small-seed0..5-B`, `tf-small-r22-seed0..5-B`,
`tf-small-pcal-seed0..2-B`, `gru-C-seed0..2`, `tf-small-pcal-seed3..5-B`.

0. *(T5 review)* No nofb variant flies in T9; `planner_calibration_problems` (T7 step 7) is applied only to
   the seed 3–5 `world-pcal.pt` files, never to a nofb variant.
1. `nohup setsid bash $S/fly_batch.sh $S/t9_names.txt > ~/p08-logs/t9.out 2>&1 &` (four at a time per
   T1). Write the launch time and the deadline (Order section) into the status row first.
2. **Live smoke 7.** Every flown name has rc 0 and passes `check_flight.py $R8/<NAME> 1380000 150`; a
   script asserts all flown `episodes.csv` have the identical sorted layout list.
3. If a drop is invoked, record which names were not flown and why under Deviations.

Acceptance: 27 (or fewer per the drop order) flights verified. Copy the summaries' success / collision
/ timeout counts into the status row. Commit `Record phase 08 flights`.

## T10 — stage M (Claude)

1. **Variants.** `python scripts/calibration_variant.py <src> $R8/stage-m/<variant>/seed$s/world.pt`
   for `pcal-nofb` (src `$R7/world/tf-small-pcal/seed$s/world-pcal.pt`) and `tf-small-nofb` (src
   `$TF6/tf-small/seed$s/world-cal.pt`), s = 0–2. Each prints `changed: ['risk_threshold']`.
   *(T5 review)* `mkdir -p $R8/stage-m/<variant>/seed$s` first. The T10 log records the sha256 of each
   source checkpoint beside the sha256 of its variant. `planner_calibration_problems` is never applied to
   the nofb variants (threshold 1.0 is outside its (0, 1) bound by design); `check_flight.py --nofb` checks
   them instead.
2. **Live smoke 6.** `SMOKE=1 fly.sh pcal-nofb-seed0-M`: rc 0 and `fallbacks_risk == 0` on all 5 rows.
3. **Flights.** `fly_batch.sh` over the six `-M` names; `check_flight.py <dir> 1370000 75` for each.
4. **M-log** `_scripts/p08/mlog.py` (refuses unless `PRED` is an ancestor, exit 6): for each seed 0–2,
   `timeout_course_shares` on `runs/phase07/tf-small-pcal-seed$s-B` (also at `zero_eps` 0.02 and 0.10),
   `durations_both_success(tf-small, pcal)`, the last-100-row `min_range` of each pcal timeout, the
   part of the near-zero share that falls on courses with `fallbacks_non_finite > 0` (reported beside
   M5), and the
   paired nav_compare of each variant against its source flight (`runs/phase07/<source>-seed$s-B`).
   Writes `$R8/stage-m/mlog.json`. Known-good: run on phase 07's flights produces 39 timeout records in
   total (18 + 3 + 18). Known-bad: run with `PRED` set to a non-ancestor exits 6.
5. **M-risk** `_scripts/p08/mrisk.py` (same refusal): for seeds 0–2,
   `logits, labels = imagined_logits(model, episodes, "subgoal", EnvConfig(**checkpoint["env_config"]))`
   with the model and episodes of `$TF6/tf-small/seed$s/world.pt` on `VALC_LIST` (as T7 step 7), lower median (`torch.median`) of `sigmoid(a z + b)` over finite,
   label-0 steps under the teacher (`world-cal.pt`) and pcal (`world-pcal.pt`) a, b, and `(1 − median)^10`.
   Writes `$R8/stage-m/mrisk.json`; `results.md` states that M4 uses the lower median. Known-good: with a = 1, b = 0 its median equals `sigmoid(torch.median(z))`
   over the same steps (monotone map, lower median is an element) to 1e-6. Known-bad: swapping the label mask (label-1 steps) changes the medians.

Acceptance: variants, smoke 6, six flights, `mlog.json`, `mrisk.json` recorded. Commit `Record phase 08
stage M`.

## T11 — score, results, gates (Claude)

1. **`_scripts/p08/score8.py`** (`--selftest` and run). Builds per-seed success maps from
   `episodes.csv`, `nav_compare` pair files (`compare-<base>-vs-<arm>-seed<s>.json`, written by the script
   via `scripts/nav_compare.py`) for same-lineage pairs, and applies `phase08_rules`:
   - R1: r22 vs `tf-small` seeds 3–5 (rule v2 and v1; R1a mean, R1b any of 3–5 significant against);
     descriptive lines for seeds 0–2 and 0–5.
   - R2a–c: pcal timeouts / collisions per seed, rule v2 success verdict, seeds 0–5 (k = 3 if dropped).
   - R3, R4: `gru-B` vs `gru-A`, `gru-C` vs `gru-A`, rule v2.
   - R5–R9 descriptive (R6, R8 via `cross_pairings`; R9 against `runs/phase07/<name>/episodes.csv`).
   - M1–M6 from `mlog.json`; M4 from `mrisk.json`; attribution per spec §4.
   Selftest, each a known-good and a known-bad synthetic set: R1b true / false; R2a at the thresholds
   (10 of 150 at exactly 4 of 6 seeds holds, at 3 of 6 fails; a non-pcal flight with 6 timeouts fails);
   R2 under drop item 1 (k = 3: 2 of 3 holds, 1 of 3 fails); each attribution branch (risk term: M1, M2
   and M5 hold, M3 fails → "risk term"; fallback: M1 and M2 fail → "fallback"; M1 holds and M2 fails →
   "mixed"). Mutants that must fail the selftest: R1 scored on seeds 0–5; margin 8 instead of 16; the
   risk-term branch without M1.
   *(T4 review)* `score8` maps a `nav_compare` pair file to a rule row as `base_only = cells[1]`, `arm_only =
   cells[2]`, `p = mcnemar_p`, which holds only when the base flight is `nav_compare`'s FIRST argument; the
   selftest includes a swapped-order known-bad (base and arm passed the other way round must change the
   verdict or fail an assertion). `score8` runs `parse_bool` on every `success` cell before building
   success maps for the rules.
   Writes `docs/phases/08-replication-seeds-pcal/artifacts/score.json`.
2. **`results.md`** in phase 07's shape, wording rules of spec §4 (never "ruled out"; descriptive vs
   confirmatory labelled; deviations disclosed). Tables only, no figure.
3. **Part 17 outcomes** appended under part 17 in `predictions.md` (held / failed with the deciding
   number).
4. **Gates**, after the last change: full suite (= T6 count); `golden_fly.sh $G8/gru-B-final` equals
   `$G/gru-B`; `git diff 877a702 -- dreamnav/` is empty (so training and calibration goldens are not
   rerun; if it is not empty, rerun phase 07 `t0_goldens.sh` comparisons); `python tools/port-guard.py`
   (in `C:\Users\Palomar\Documents\Individual Projects`) has no finding for this project; `git status`
   clean except `?? .claude/`.

Commit `Record phase 08 results and final gates`. The merge to local main waits for the user.

---

## Time

| Task | Wall estimate |
|---|---|
| T0–T3 | about 1.25 h |
| T4–T6 (three delegations, reviews, mutants) | about 2 h |
| T7 | about 45 min (17 min training, 15 min calibrations, smokes) |
| T8 | about 30 min |
| T9 | about 2 h four at a time (5.2 h serial if T1 fails) |
| T10 | about 1.25 h |
| T11 | about 1.5 h |
| **Total** | **about 9.5 h** (about 12.5 h if T1 forces serial flights) |

## Review fold (rev 2)

| # | Finding | Verified? | Change |
|---|---|---|---|
| B1 | T1 known-bad could not fail (`pgrep -fc ≥ 0`; `set -e` exits 1 on no match) | Yes | PIDs from `$!`, `kill -0` plus "no `summary.json` yet" (`evaluate.py` writes outputs at the end); known-bad = 1-course background flights → exit 7 |
| B2 | T1 evidence too weak (start timing, GRU only, broad `pgrep`) | Accepted | golden starts 10 s after every `PyTorch ready` line; `tf-small` golden alone (T0) and under load (T1), both equal |
| S3 | Long runs die with the session; no resume rule | Accepted | `nohup setsid` launches; aborted-dir rule; `fly_batch.sh` skips finished names |
| S4 | T5 mutants of `main` and bounds survive | Accepted | `main` tests via monkeypatch; thresholds 1.5, −0.2; `collision_a=None`; missing `collision_b` / `risk_threshold` |
| S5 | `cross_pairings` mixed-seed cases untested | Accepted | two tests added |
| S6 | `check_flight.py` did not check controller or checkpoint | Yes: `summary.json` has `controllers` and `checkpoint_sha256` | controller, checksum, `--nofb` assertions; gru-B-as-A known-bad |
| S7 | `pcal_check8` / `mrisk` call shapes and missing known-bad | Yes: `calibrate.py` passes `EnvConfig(**checkpoint["env_config"])` | exact call, `VALC_LIST`, NaN-weight known-bad |
| S8 | `check_recipe.py` relied on an `epochs` key that does not exist | Yes: `training.json` keys listed | explicit key list, stopped-epoch assertion, `train-world` line diff |
| S9 | `score8` selftest too thin | Accepted | known-good/bad per attribution branch, R2a thresholds, k = 3, margin mutant |
| S10 | Drop rule had no time trigger and could kill flights | Accepted | deadline T9 launch + 2 h 30 min (+ 6 h serial); `skip.txt` read before each name |
| N1 | T6 sort order of `durations_both_success` | Accepted | test with two both-success courses out of order |
| N2 | `rule_v2` on empty lists | Accepted | `ValueError`, test |
| N3 | Non-finite fallbacks inside the near-zero share | Accepted | reported beside M5 |
| N4 | Smoke flights before `PRED` | Accepted | exemption in Order; spec §4 dated note |
| N5 | `PRED` not in the status table | Accepted | row added |
| N6 | `mrisk` lower median undisclosed | Accepted | stated in T10 and `results.md` |

## Deviations / takeovers

- **T3 status row in a separate commit.** `PRED` must touch only `predictions.md` (T3 acceptance) and its own SHA cannot be written inside it, so the T3 and `PRED` rows are recorded in the commit after `PRED` (`Record phase 08 PRED`).
- **T4 review additions.** An independent review of the T4 diff found the margin compared on float means
  (exact 16-course gaps missed) and six surviving mutants (`>` margins in v1/v2/cross, cross `worse` without
  `for == 0`, cross `p <= 0.05`). Ten tests were added red (`cf47637`), the code re-delegated once to Qwen
  (accepted), the T4 interface amended (exact means, empty `cross_pairings` input, `need` returned), and two
  `score8` requirements were added to T11 (argument order of `nav_compare` pair files with a swapped-order
  known-bad; `parse_bool` on success cells).
- **T5 test fixture fixed (Claude).** The plan's `differing_keys` fixture (`+ 1e-6` on `arange`) does not
  separate `torch.equal` from `torch.allclose` (element 0 differs by more than `atol`), so known-bad 3
  survived; two extra mutants (`same` ignoring list/tuple type and dict key sets) also survived. Two tests
  added (`test_same_has_no_tolerance`, `test_same_containers_are_strict`); 17/17 mutants then killed.
- **T5 review additions (plan amendment, folded by Claude, not re-delegated).** The independent review found
  no blockers. Folded red first (5 failed): the on-disk re-load check is now tested (a `torch.save` that
  drops `collision_b` must be reported); `main` refuses a threshold that is not finite or not in (0, 1]
  with exit 2 and no output (`nan`, `inf`, `-0.2`, `0` tested); `main` deletes the output when it returns
  1. T10 step 1 amended (`mkdir -p`, source and variant sha256 in the log, nofb variants never checked by
  `planner_calibration_problems`); T9 note added. T5 has 16 tests (acceptance T4 + 16); 22/22 mutants killed.
- **T6 test added (Claude).** An extra mutant (step and episode `layout_id` compared as strings, against
  the interface's "compared as int") survived the plan's 6 tests; `test_layout_ids_compared_as_int` added
  (7 tests, acceptance T5 + 7); 12/12 mutants then killed.
- **T6 review fold (Claude).** `_unique_layouts` guard: either function raises `ValueError` on a duplicate
  `layout_id` in an episodes list (protects T10 against concatenated flights). Non-finite / no-valid
  fallback shares stay in T10 per N3. T6 has 15 tests (acceptance T5 + 15); 20/20 mutants killed.
