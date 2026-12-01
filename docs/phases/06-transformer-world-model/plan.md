# Phase 06 — transformer world model: task plan (rev 2)

Spec: `spec.md` rev 2 (`ef37e5e`) plus amendments A1–A6 (spec section 7). Branch
`yikai-transformer-world-model`. Nothing is pushed; `origin` is never touched. State lives in the
table below — update it in the same commit that closes a task.

Rev 2 folds in the adversarial plan review, which ran the rev 1 tests against a scratch prototype:
bench tests fixed (their tiny context was below the planner horizon) and strengthened; test models
get a non-trivial `mean`/`std` and a "cache is really used" test (both closed wrong-but-green diffs);
T2 split into T2a/T2b/T2c because Qwen's sandbox cannot run the tests; an untrained-model latency
benchmark in T5 becomes a stop-and-ask point for `tf-large` before any training; the binding gate
moves ahead of the first transformer flight; the `dreamnav smoke` golden is replaced by a
collect-once, train-twice instrument; `train.sh`, `eval-world`, `fly.sh` and the post-delegation
check are corrected; a GRU refly at the branch head and the "n independent rollouts" test are added.

| Task | What | Owner | Status |
|---|---|---|---|
| T0 | Goldens on unchanged code (GRU flight, GRU training determinism), test baseline | Claude | done 2026-11-30 at `f13fc5f` (code identical to `ef37e5e`). Baseline 471 passed, 0 failed (125 s). Flight golden `~/dreamnav-golden/p06/gru-B` (`layout_seed_start` 1950000, 3 of 5 successes, 471 step rows, 12 s wall); a repeat flight `gru-B-repeat` is equal row for row. Training golden `smoke-data`, `smoke-train-a`, `smoke-train-b` in the same folder: the two `world.pt` are bit-identical (14 tensors; 3 s each, collect 6 s). `compare_golden.py` and `compare_world.py` each passed the known-good and failed the known-bad (one `success` cell flipped; one weight changed) |
| T1 | Course span registration + predictions part 15 | Claude | done 2026-11-30. Courses `1dc9125` (`Register phase 06 courses`); **`PRED` = `1db869e0c5c4d432699fa7cb463c748daab91948`** (`Register predictions for the transformer comparison`), also in `_scripts/p06/fly.sh`. `check_ranges.py data --retired data/flights` exits 0; both range files `i/lf`; `tests/test_phase06_ranges.py` failed before the row was added and passes after; live smoke 1: 75/75 ids of 1360000–1360074 generate with a route (no flight). Full suite 472 passed |
| T2a | GRU `expand_hidden`; `TransformerBlock`; constructor; single-pass `forward` | tests Claude, code Qwen | done 2026-11-30 (`Add transformer block and single-pass forward`; tests red at `70e9aab`). Qwen run `20261130T210257-15ce`, first candidate accepted, `dreamnav/model.py` only. T2a selection 4 passed; the other 19 tests in the file fail with `NotImplementedError` as intended; 472 pre-existing tests pass |
| T2b | `step` with the key/value cache; `forward` returns the real hidden | tests Claude, code Qwen | done 2026-11-30 (`Add cached transformer step`). Qwen run `20261130T211018-176f`, first candidate accepted, `dreamnav/model.py` only; Claude removed five dead lines it left in `TransformerBlock.forward` (see Deviations). T2b selection 8 passed; the remaining 15 fail with `NotImplementedError` as intended; 472 pre-existing tests pass. T2a diff review: no findings |
| T2c | Transformer `expand_hidden`; chunked `forward` | tests Claude, code Qwen | done 2026-11-30 (`c469586`, `Add transformer state expansion and chunked forward`). Known-bads: all 12 plan mutants killed, plus wrong attention scale, `hidden is None` checked before `steps`, and no angle wrap (scratch copy `/tmp/p06-T2`, pristine 23 passed before and after); one extra output-equivalent variant survives and gets no test (see Deviations). Diff review of the whole model: no defect to fix (notes in Deviations). Qwen run `20261130T211434-4ca0`, first candidate accepted unchanged, `dreamnav/model.py` only. Whole file 23 passed; full suite 495 passed (472 + 23); the forbidden-pattern grep finds nothing |
| T3 | Planner line, loader dispatch, consumers | tests Claude, code Qwen | done 2026-11-30 (`f08e3b0`, `Add architecture dispatch and model-side state expansion`; tests red at `207996d`, 6 failing as intended). Qwen run `20261130T212755-a484`, first candidate accepted unchanged: `dreamnav/planner.py` (1 line) and `dreamnav/model.py` (`load_world_model`) only. Selection 30 passed (`test_ensemble.py` unchanged); full suite 501 passed (495 + 6). **Live smoke 2 passed:** GRU refly at `f08e3b0` equals the golden `gru-B` (5 episode rows on 16 columns, 471 step rows on 23 columns; 12 s). Known-bads: the plan's 4 plus 8 extra killed; one survivor that cannot differ on CPU (see Deviations). Diff review: no defect to fix (notes in Deviations) |
| T4 | `train_world` / `train-world` architecture flags | tests Claude, code Qwen | done 2026-11-30 (`7492411`, `Add architecture flags to world-model training`; tests red at `fc8a94b`, 5 failing as intended). Qwen run `20261130T214420-d044`, first candidate accepted unchanged: `dreamnav/train.py` and `dreamnav/cli.py` only. Selection 51 passed; full suite 506 passed (501 + 5). **Live smoke passed:** GRU training at `7492411` reproduces the golden `smoke-train-a/world.pt` (14 tensors equal, same checkpoint keys); `training.json` shows `gru`, `model_config` null, 95853 parameters. Known-bads: 17 of 18 killed (GRU init order by the training golden only, as planned); the survivor got a test (see Deviations). Diff review: no defect to fix (notes in Deviations) |
| T5 | `scripts/bench_planner.py` + untrained-model early warning (stop-and-ask) | tests Claude, code Qwen, runs Claude | done 2026-11-30 (`d386e66`, `Add planner latency benchmark`; tests red at `52fed6a`, 2 failing as intended). Qwen run `20261130T231203-ce84`, first candidate accepted, `scripts/bench_planner.py` only; Claude made a small hand cleanup (see Deviations). **Early warning, untrained models, 300 steps, 1 thread (mean / p95 ms):** before — GRU 18.1 / 19.6, `tf-small` 50.4 / 59.0, `tf-large` 160.2 / 171.4 (every step over 100 ms); GRU inside 10–30 ms, `tf-small` under the deadline, `tf-large` over, so Claude took the one allowed optimisation (`9c95d31`, `Store the shared history once for transformer planner rollouts`, recorded takeover, `dreamnav/model.py` only, no existing test changed). After, on an idle machine — GRU 17.7 / 18.3, `tf-small` 27.2 / 29.2, **`tf-large` 66.6 / 70.5** (max 76.3, no step over 100 ms): both sizes pass the early warning and both are trained. Files: `artifacts/bench-untrained-before.json`, `artifacts/bench-untrained-after.json`. Known-bads: the plan's six all killed (one only after a new test, `a6acfd8`), 21 of 31 benchmark mutants killed in all; two more real gaps got tests (`bfc3918`); 15 of 17 mutants of the optimisation killed, the other two only cost speed; new tests for the optimisation in `4c85ed4`. Diff review of both commits: no wrong-result defect (notes in Deviations). Full suite 513 passed (506 + 7) |
| T6 | One-epoch smokes, 6 trainings, data check, calibration, binding latency gate, smoke flight | Claude | done 2026-12-01, all at code `dc16b24`. **Smoke 3:** one epoch 15.9 s (`tf-small`) / 44.3 s (`tf-large`), 0.26 h / 0.74 h projected at 60 epochs; checkpoints load; parameters 90,542 / 430,574. **Trainings** (six in parallel, no rerun, no `Nonfinite`, none at the cap; best epoch / epochs run / seconds / `best_val_loss` / `best_val_base_loss`): `tf-small` seed 0 22 / 30 / 590 / 0.3759 / 0.3287, seed 1 21 / 29 / 571 / 0.3797 / 0.3283, seed 2 30 / 38 / 729 / 0.3725 / 0.3222; `tf-large` seed 0 15 / 23 / 1206 / 0.3713 / 0.3199, seed 1 21 / 29 / 1472 / 0.3739 / 0.3161, seed 2 14 / 22 / 1161 / 0.3650 / 0.3131 (GRU seed 0 for reference: 34 / 42 / 1529 / 0.3662 / 0.3168). **Data check** passed, 0 mismatches (400242 / 60322 in all six). **Smoke 4:** six calibrations, 17 s (`tf-small`) / 25 s (`tf-large`) each, all keys present, architecture and config kept, weights unchanged. **Smoke 5, binding gate (mean / p95 / max ms, 300 steps):** GRU 18.9 / 21.2 / 23.6, `tf-small` 29.6 / 32.8 / 35.9, `tf-large` 71.6 / 77.4 / 82.7; no step over 100 ms; 0 planner fallbacks on all three: **both sizes pass and both fly.** `eval-world --split val` on `tf-small` seed 0 finished (14 s). **Smoke 6:** five-course arm B flight of `tf-small` seed 0 finished in 22 s, 5 rows, 4 of 5 successes, latency 30–31 ms mean, 33–36 ms p95, no deadline miss. Tracked copies in `artifacts/` (`training-*.json`, `bench.json`) |
| T7 | 18 flights | Claude | done 2026-12-01 at `33c18e2` (docs-only commits after `dc16b24`), 00:01–02:10, one at a time, every `rc=0`, no refly. **Smoke 7 passed:** 18 `summary.json`, every `episodes.csv` holds exactly ids 1360000–1360074 and the intended controller. Successes of 75 (arm A / arm B) — GRU seed 0 8 / 58, seed 1 2 / 65, seed 2 4 / 68; `tf-small` 7 / 36, 5 / 25, 12 / 55; `tf-large` 8 / 19, 1 / 57, 4 / 64. Latency (mean of episode means): GRU 19 ms, `tf-small` 29–31 ms, `tf-large` 67–79 ms; deadline misses only on `tf-large` (seed 0 A: 6 episodes, seed 0 B: 4, seed 2 B: 33 episodes, worst 69% of steps — see Deviations). `summary-*.json` copied to `artifacts/` |
| T8 | Scoring, results, gates, GRU refly, merge, handoff | Claude | done 2026-12-01. Scoring (`score.sh`, `score.py`; `artifacts/score.json`, 12 `compare-*.json`): `tf-small` arm A no difference shown, arm B **worse**; `tf-large` arm A and arm B no difference shown; R2, R6, R7 held, R1, R3, R4, R5 failed. `results.md` written; part 15 outcomes added below the frozen text. Gates at `a750896` (no code change since `dc16b24`): full suite 513 passed; GRU refly at the branch head equals the golden `gru-B` (5 episode rows on 16 columns, 471 step rows on 23 columns). Merged to local `main` with `Merge transformer world model comparison into main`; not pushed |

## Order and drop rule

T0 → T1 → T2a → T2b → T2c → T3 → T4 → T5 → T6 → T7 → T8. T0 must finish before the first code
commit; T1 must be committed before any training (T6); the binding latency gate (T6 step 5) precedes
every transformer flight. Drop order if time runs out (spec 2.7): `tf-large` arm A flights, then all
of `tf-large` (its trainings may still be reported with validation loss only).

## Conventions (every task)

- WSL Ubuntu from the repo root. Command blocks go into script files under
  `C:\Users\Palomar\Desktop\RL&OC\Project\_scripts\p06\` and run from PowerShell as
  `wsl -d Ubuntu -- bash "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p06/<name>.sh"`
  (the `&` in the path breaks inline commands). Each script starts with:
  ```bash
  set -euo pipefail
  cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
  PY=~/venvs/dreamnav/bin/python; export PYTHONPATH=.
  G=~/dreamnav-golden/p06
  L5=runs/world-v2-matrix/mixed+mpc-lead5; ST=runs/phase05/stopping-table.json
  TF=runs/phase06/world
  D="data/flights-local data/flights-challenge data/mpc-train-sparse data/mpc-train-challenge"
  VAL4="data/val-sparse-v2 data/val-challenge-v2 data/val-mpc-sparse data/val-mpc-challenge"
  ```
- Tests are Claude's: committed red first (`Add failing <x> tests`), then Qwen's code (`Add <x>`).
  One-line commit messages, no trailers. The rev 1 test code was run by the plan review against a
  scratch prototype and passed; test code marked **(unrun)** below is new in rev 2 and Claude runs it
  against the known-good prototype (see next bullet) before committing it red. If a test is wrong
  (not the code), Claude fixes the test, says so in "Deviations / takeovers", and never weakens an
  assertion to make a diff pass.
- **The review's scratch prototype** (`tf_classes.py`, `apply.py`, `bench_planner.py`, `proto/` under
  the session scratchpad) is a known-good for validating tests only. It must NOT be given to Qwen,
  quoted in a task block, or copied into the repo. Claude may consult it only on a recorded takeover.
- **Qwen cannot run these tests.** The sandbox image has no torch and no pip, and the repo has no
  `requirements.txt`; a `verify:` line would be rejected. Every delegation therefore returns one
  unverified candidate. After each patch Claude runs, from PowerShell,
  `wsl -d Ubuntu -- bash "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p06/pytest.sh" <args>`
  where `pytest.sh` is the header above plus `$PY -m pytest -q "$@" 2>&1 | tail -15`: first with the
  task's own selection (given in each task), then with no arguments (full suite).
- Qwen (`qwen-delegate`) edits only the files its task lists. It must NOT touch:
  `tests/reference_planner.py`, any existing test file, `tests/reference_transformer.py`, the new test
  files, `dreamnav/planner.py` beyond the one line in T3, plot/report titles that say "GRU",
  `dreamnav/calibrate.py`, `dreamnav/evaluate.py`, `scripts/lead_time.py`.
  A wrong diff is re-delegated once with a tighter block; a second failure is taken over by Claude and
  recorded below.
- **Mutable state and delegation.** `data/**` (replay data) and `runs/*` outside the tracked
  exceptions are git-ignored bulk that sits inside the project directory. The `qwen-delegate` tool
  (`bestofn.py` `snapshot()`) copies only tracked and untracked-non-ignored files into an isolated
  snapshot, and the real tree only receives a patch, so the ignored bulk (including
  `runs/phase05/stopping-table.json`) is never in the mount: parking is structural. Because those
  paths are ignored, a `git status` limited to `data runs` would be blind; the check after every
  delegation is instead a whole-tree `git status --porcelain` that must list only the task's files
  (plus `?? .claude/`). The snapshot does contain this plan (it is committed), so each task block
  must still stand alone. Goldens live in `~/dreamnav-golden/p06`, outside the mount.
- After each accepted diff: an adversarial-review agent on the diff, then the task's "Known-bads"
  (Claude's mutations, in a scratch copy under `/tmp/p06-<task>`, never in the shared tree). Each
  must be killed by a test; a survivor gets a test before the task closes.
- No `--split test` anywhere. Val smoke ids are 1950000–1950004 (`--layout-offset 950000`).
  The evidence span 1360000–1360074 is flown only by `_scripts/p06/fly.sh` in T7.

---

## T0 — goldens on unchanged code (Claude)

Run at `ef37e5e` (no code change yet), before T2's first commit.

1. Baseline: `$PY -m pytest -q | tail -1` → record the count here (471 collected; expected all pass).
2. GRU flight golden, `_scripts/p06/golden_fly.sh OUT`:
   ```bash
   OUT=$1; test ! -e $OUT
   $PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $L5/seed0/world-cal.pt \
     --stop-table $ST --step-log --split val --layout-offset 950000 --episodes 5 --seed 0 --output $OUT
   ```
   First run: `OUT=$G/gru-B`.
3. GRU training golden (`dreamnav smoke` is not used: it recollects data, touches the test split and
   trains PPO). Collect once, train twice, on unchanged code:
   ```bash
   $PY -m dreamnav collect --data $G/smoke-data --split train --transitions 1200 --max-steps 100
   $PY -m dreamnav collect --data $G/smoke-data --split val --transitions 300 --max-steps 100
   $PY -m dreamnav train-world --data $G/smoke-data --epochs 3 --batch-size 16 --output $G/smoke-train-a
   $PY -m dreamnav train-world --data $G/smoke-data --epochs 3 --batch-size 16 --output $G/smoke-train-b
   ```
   (Flags as given by the review; if `collect --help` names one differently, use the real name and
   record it here.) `_scripts/p06/compare_world.py A B` asserts the two `world.pt` have the same key
   set and every tensor in `["model"]` is `torch.equal`. It must pass on `-a` vs `-b` (the known-good:
   training is deterministic on unchanged code) and fail on a copy of `-b` with one weight changed.
   If `-a` and `-b` differ, training is not deterministic: record it, and T4's smoke falls back to
   the in-suite test `test_the_default_is_still_the_gru` only.
4. `_scripts/p06/compare_golden.py A B` (plain Python, Claude writes it): asserts `episodes.csv` and
   `steps.csv` are equal row for row after dropping every column whose name contains `latency` or
   `deadline`, and prints the dropped column names. Validate the script first: it must pass on
   `$G/gru-B` against itself and fail on a copy with one `success` cell flipped.

Acceptance: `$G/gru-B/summary.json` has `layout_seed_start == 1950000`; the flight golden and the
two training goldens exist; both compare scripts passed their known-good and known-bad checks.
Nothing to commit except the status row.

## T1 — course span and predictions (Claude)

1. `data/planned-ranges.json` (CRLF in the working copy — edit with a Python `read_bytes` /
   `write_bytes` script that keeps the file's line endings): append the row
   `{"name": "phase 06 transformer comparison courses", "first": 1360000, "last": 1360074, "scenarios": ["challenge"]}`.
2. `docs/phases/04-data-and-world-model/seed-ranges.md` (CRLF, same method): in the "Planned" table,
   after the `1350050–1350074` row, add
   `| 1360000–1360074 | val | challenge | phase 06 transformer comparison courses |`; in "Probe ranges"
   add one sentence: these 75 ids are flown by the GRU and both transformers (arms A and B) in phase
   06, never logged to `data/`.
3. `tests/test_phase06_ranges.py`:
   ```python
   import importlib.util
   from pathlib import Path


   def load(name):
       spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
       module = importlib.util.module_from_spec(spec)
       spec.loader.exec_module(module)
       return module


   def test_phase06_courses_are_planned_and_overlap_nothing():
       rows = load("check_ranges").collect_planned(Path(__file__).parents[1] / "data")
       by_range = {(row["first"], row["last"]): row for row in rows}
       assert by_range[(1360000, 1360074)] == {"name": "phase 06 transformer comparison courses",
                                               "first": 1360000, "last": 1360074, "scenarios": ["challenge"]}
       others = [row for row in rows if (row["first"], row["last"]) != (1360000, 1360074)]
       assert all(row["last"] < 1360000 or row["first"] > 1360074 for row in others)
   ```
4. `$PY scripts/check_ranges.py data --retired data/flights` exits 0;
   `git ls-files --eol data/planned-ranges.json docs/phases/04-data-and-world-model/seed-ranges.md`
   shows `i/lf` for both (the phase 05 line-ending check).
5. Live smoke 1: a Python snippet builds `DreamNavEnv(EnvConfig(scenario="challenge"))`, resets it on
   each id 1360000–1360074 and asserts `env.paths` is not None; the count (75/75) goes to the status
   note. No flight.
6. `docs/phases/04-data-and-world-model/predictions.md` (LF): append
   `## Part 15 — transformer world model (committed 2026-11-30, before any training or flight)` with
   the fixed set-up in three sentences (models, span, flight command of spec 2.5) and then spec
   section 3 **verbatim** (R1–R7 and the decision rules).

Commits: `Register phase 06 courses`, then `Register predictions for the transformer comparison`.
Record the second commit's SHA as `PRED` in `_scripts/p06/fly.sh` and in this task's status note.

---

## T2 — `TransformerWorldModel` and `expand_hidden` (three delegations: T2a, T2b, T2c)

Seam: `dreamnav/model.py` only. Qwen adds one method to `GRUWorldModel` and two new classes; nothing
else in the file changes (`load_world_model` is T3). The Interfaces, Rules and test files below are
shared by the three sub-tasks; all tests are committed red once, before T2a. Each sub-task block
handed to Qwen contains the Interfaces, the Rules, the two test files and its own "does / does not"
list from "Sub-tasks" below.

### Interfaces

```python
# dreamnav/model.py
class GRUWorldModel(nn.Module):
    def expand_hidden(self, hidden, n, steps):
        """State for n parallel rollouts. steps is ignored."""
        # exactly: return None if hidden is None else hidden.expand(-1, n, -1).contiguous()

class TransformerBlock(nn.Module):
    # __init__(self, d_model, heads, feedforward)
    # attributes, with exactly these names:
    #   norm1 = nn.LayerNorm(d_model)
    #   query, key, value, out = nn.Linear(d_model, d_model)   (four separate layers, with bias)
    #   norm2 = nn.LayerNorm(d_model)
    #   ff1 = nn.Linear(d_model, feedforward); ff2 = nn.Linear(feedforward, d_model)
    # x = x + out(causal_attention(norm1(x)));  x = x + ff2(silu(ff1(norm2(x))))
    # attention: heads split of d_model, scores / sqrt(d_model // heads), causal mask, softmax.

class TransformerWorldModel(nn.Module):
    def __init__(self, mean=None, std=None, lead_steps=None, d_model=64, layers=2, heads=4,
                 feedforward=128, context=32): ...
    # raises ValueError if d_model % heads != 0 or context < 2
    # buffers: mean, std (as GRUWorldModel)
    # attributes, with exactly these names:
    #   encoder     = Sequential(Linear(44,128), SiLU, Linear(128,64), SiLU)   (same as the GRU model)
    #   token_proj  = nn.Linear(68, d_model)
    #   position    = nn.Embedding(context, d_model)
    #   blocks      = nn.ModuleList of `layers` TransformerBlock
    #   norm        = nn.LayerNorm(d_model)
    #   delta       = nn.Linear(d_model, 44)   weight normal std .001, bias 0
    #   collision   = nn.Linear(d_model, 1)    bias -3
    #   lead        = nn.Linear(d_model, 1)    bias -3; only when lead_steps is not None
    #   lead_steps, context (int)
    #   model_config = {"d_model":..., "layers":..., "heads":..., "feedforward":..., "context":...}
    def forward(self, observations, actions, hidden=None, return_lead=False): ...
    def step(self, observation, action, hidden=None, return_lead=False): ...
    def expand_hidden(self, hidden, n, steps): ...
```

Rules (spec 2.3; every one is pinned by a test below):

- Return tuples and shapes are the GRU model's: `forward` → `(prediction [B,T,44], collision [B,T],
  hidden)` plus `lead [B,T]` when `return_lead`; `step` → the same without the T axis.
  `return_lead=True` without a lead head raises `ValueError` with the GRU model's message.
- Token of a step: `token_proj(cat([encoder((obs - mean) / std), action], -1))`. The position
  embedding is added per window, index 0 for the oldest token **in the current window**.
- `step` on a window of fewer than `context` tokens appends and computes only the new position from
  cached keys/values. `step` on a full window drops the oldest token, appends, and recomputes the
  whole window from position 0.
- `forward` with `hidden=None` and `T <= context` is one causal pass and returns the hidden a step
  loop would have produced. Every other `forward` call loops over `step`.
- `expand_hidden(hidden, n, steps)`: raises `ValueError` (message contains `steps`) when
  `steps >= context`, **checked before anything else**; returns None for `hidden=None`; otherwise
  keeps the last `context - steps` tokens (all if fewer), recomputes the kept window from position 0
  at batch 1 **only if a token was dropped**, and expands tokens and caches to batch `n`.
- The hidden object is opaque (any Python object: tuple, dataclass). `step` and `expand_hidden`
  return a new object and never modify their input or any tensor inside it in place.
- No `detach`, `no_grad`, `inference_mode` or `.data` anywhere in the two classes.
- **Work per pass (pinned by a forward hook on `blocks[-1].ff1`):** each block's `ff1` is called
  exactly once per pass, on the new positions only — one position per batch row for a cached `step`,
  the whole window after a slide or a trim, all `T` positions in the single-pass `forward`.
- Normalisation is real: tokens use `(obs - mean) / std` and predictions use `delta * std` with the
  model's buffers (the tests build models with a non-trivial `mean` and `std`).

### Sub-tasks

| | Qwen implements | Must stay unimplemented | Claude's test selection (`pytest.sh tests/test_transformer_model.py -k "<names>"`) |
|---|---|---|---|
| **T2a** | `GRUWorldModel.expand_hidden`; `TransformerBlock` (full-window causal pass); `TransformerWorldModel.__init__`; `forward` for `hidden is None and T <= context` as one causal pass, returning `None` as the hidden for now | `step`, transformer `expand_hidden`, and `forward` with a hidden or `T > context` raise `NotImplementedError("T2b")` / `("T2c")` | `parameter_counts or configuration_heads or single_pass_forward or gru_expand_hidden` |
| **T2b** | `step` (cache while the window is not full; drop-oldest and full recompute when full); the single-pass `forward` now returns the hidden a step loop would have produced; `TransformerBlock` may gain cache-aware methods (attribute names unchanged) | transformer `expand_hidden` and `forward` with a hidden or `T > context` still raise `NotImplementedError("T2c")` | T2a's plus `step_loop_slides or gradient_flows or batch_loss_runs or only_the_new_position` |
| **T2c** | transformer `expand_hidden`; `forward` with a hidden or `T > context` as the step loop | — | the whole file (no `-k`) |

After each sub-task: its selection passes, every earlier selection still passes, later sub-tasks'
tests may stay red, and all pre-existing tests pass. Commits: `Add transformer block and single-pass
forward`, `Add cached transformer step`, `Add transformer state expansion and chunked forward`.

### Tests (literal; Claude commits these red)

`tests/reference_transformer.py`:

```python
"""From-scratch reference for TransformerWorldModel: explicit windows, no cache, no hidden state."""
import math

import torch
from torch.nn import functional as F


def reference_block(block, x, heads):
    batch, length, width = x.shape
    h = block.norm1(x)

    def split(t):
        return t.view(batch, length, heads, width // heads).transpose(1, 2)

    q, k, v = split(block.query(h)), split(block.key(h)), split(block.value(h))
    scores = q @ k.transpose(-1, -2) / math.sqrt(width // heads)
    future = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), 1)
    mixed = torch.softmax(scores.masked_fill(future, float("-inf")), -1) @ v
    x = x + block.out(mixed.transpose(1, 2).reshape(batch, length, width))
    return x + block.ff2(F.silu(block.ff1(block.norm2(x))))


def reference_window_output(model, tokens):
    """tokens [B, L, d_model] before positions, 1 <= L <= context -> last position's features [B, d_model]."""
    length = tokens.shape[1]
    assert 1 <= length <= model.context
    x = tokens + model.position(torch.arange(length, device=tokens.device))
    for block in model.blocks:
        x = reference_block(block, x, model.model_config["heads"])
    return model.norm(x)[:, -1]


def reference_outputs(model, observations, actions):
    """An explicit window of inputs [B, L, 44], [B, L, 4] -> (prediction [B, 44], collision [B], lead [B])."""
    encoded = model.encoder((observations - model.mean) / model.std)
    features = reference_window_output(model, model.token_proj(torch.cat([encoded, actions], -1)))
    prediction = observations[:, -1] + model.delta(features) * model.std
    angles = torch.atan2(torch.sin(prediction[..., 35:38]), torch.cos(prediction[..., 35:38]))
    prediction = torch.cat([prediction[..., :35], angles, prediction[..., 38:]], -1)
    return prediction, model.collision(features).squeeze(-1), model.lead(features).squeeze(-1)
```

`tests/test_transformer_model.py`:

```python
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.calibrate import one_step_logits
from dreamnav.data import segments
from dreamnav.model import GRUWorldModel, TransformerWorldModel
from dreamnav.train import batch_loss

_spec = importlib.util.spec_from_file_location("reference_transformer",
                                               Path(__file__).parent / "reference_transformer.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

TINY = dict(d_model=16, layers=2, heads=2, feedforward=32, context=8)
TOL = dict(atol=1e-5, rtol=1e-5)


def make(seed=0, **config):
    torch.manual_seed(seed)
    model = TransformerWorldModel(mean=np.linspace(-.5, .5, 44), std=np.linspace(.5, 2., 44), lead_steps=5,
                                  **(TINY | config))           # default mean 0 / std 1 would hide missing normalisation
    with torch.no_grad():
        model.delta.weight.normal_(std=.3)          # untrained deltas are ~0 and would hide wrong features
        model.collision.weight.mul_(8)
        model.lead.weight.mul_(8)
    return model.eval()


def inputs(batch, length, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(batch, length, 44, generator=generator),
            torch.rand(batch, length, 4, generator=generator) * 2 - 1)


def window(t, context=8):
    return slice(max(0, t + 1 - context), t + 1)


def count(model):
    return sum(p.numel() for p in model.parameters())


def close(got, want):
    assert got.shape == want.shape
    assert torch.allclose(got, want, **TOL), float((got - want).abs().max())


def test_parameter_counts():
    assert count(TransformerWorldModel(lead_steps=5)) == 90_542
    assert count(TransformerWorldModel()) == 90_542 - 65
    assert count(TransformerWorldModel(lead_steps=5, d_model=128, layers=3, heads=4, feedforward=256,
                                       context=32)) == 430_574
    assert count(GRUWorldModel(lead_steps=5)) == 95_982


def test_configuration_heads_and_refusals():
    torch.manual_seed(0)
    model = TransformerWorldModel(lead_steps=5)
    assert model.model_config == dict(d_model=64, layers=2, heads=4, feedforward=128, context=32)
    assert model.context == 32 and model.lead_steps == 5 and len(model.blocks) == 2
    assert float(model.delta.bias.abs().max()) == 0 and .0005 < float(model.delta.weight.std()) < .002
    assert bool((model.collision.bias == -3).all()) and bool((model.lead.bias == -3).all())
    plain = TransformerWorldModel()
    assert plain.lead_steps is None and not hasattr(plain, "lead")
    obs, act = inputs(1, 2)
    with pytest.raises(ValueError, match="no lead head"):
        plain(obs, act, return_lead=True)
    with pytest.raises(ValueError):
        TransformerWorldModel(d_model=30, heads=4)
    with pytest.raises(ValueError):
        TransformerWorldModel(context=1)
    assert set(model.state_dict()) >= {"mean", "std", "position.weight", "token_proj.weight", "norm.weight",
                                       "blocks.0.query.weight", "blocks.1.ff2.bias"}


def test_single_pass_forward_matches_the_reference_at_every_position():
    model = make()
    obs, act = inputs(3, 8)
    prediction, collision, hidden, lead = model(obs, act, return_lead=True)
    assert prediction.shape == (3, 8, 44) and collision.shape == (3, 8) and lead.shape == (3, 8)
    for t in range(8):
        want = ref.reference_outputs(model, obs[:, :t + 1], act[:, :t + 1])
        close(prediction[:, t], want[0])
        close(collision[:, t], want[1])
        close(lead[:, t], want[2])
    three = model(obs, act)
    assert len(three) == 3 and torch.equal(three[0], prediction) and torch.equal(three[1], collision)


def test_the_step_loop_slides_the_window():
    model = make()
    obs, act = inputs(2, 16)
    hidden = None
    for t in range(16):
        prediction, collision, hidden, lead = model.step(obs[:, t], act[:, t], hidden, return_lead=True)
        assert prediction.shape == (2, 44) and collision.shape == (2,) and lead.shape == (2,)
        want = ref.reference_outputs(model, obs[:, window(t)], act[:, window(t)])
        close(prediction, want[0])
        close(collision, want[1])
        close(lead, want[2])
    assert len(model.step(obs[:, 0], act[:, 0])) == 3


@pytest.mark.parametrize("chunks", [(16,), (5, 11), (8, 1, 7), (3, 3, 10), (8, 8)])
def test_forward_in_chunks_matches_the_reference(chunks):
    model = make()
    obs, act = inputs(2, 16)
    hidden, start, predictions, collisions, leads = None, 0, [], [], []
    for size in chunks:
        p, c, hidden, l = model(obs[:, start:start + size], act[:, start:start + size], hidden, return_lead=True)
        assert p.shape == (2, size, 44) and c.shape == (2, size) and l.shape == (2, size)
        predictions.append(p), collisions.append(c), leads.append(l)
        start += size
    predictions, collisions, leads = torch.cat(predictions, 1), torch.cat(collisions, 1), torch.cat(leads, 1)
    for t in range(16):
        want = ref.reference_outputs(model, obs[:, window(t)], act[:, window(t)])
        close(predictions[:, t], want[0])
        close(collisions[:, t], want[1])
        close(leads[:, t], want[2])


@pytest.mark.parametrize("history", [0, 3, 5, 12])
def test_a_rollout_after_expand_hidden_matches_the_reference(history):
    model = make()
    n, steps, keep = 4, 3, 5                                   # keep = context - steps
    obs, act = inputs(1, 12)
    hidden = None
    for t in range(history):
        _, _, hidden = model.step(obs[:, t], act[:, t], hidden)
    kept = slice(max(0, history - keep), history)
    starts, plans = inputs(n, steps, seed=2)
    state = model.expand_hidden(hidden, n, steps)
    assert (state is None) == (history == 0)
    current, fed = starts[:, 0], []
    for j in range(steps):
        fed.append(current)
        current, collision, state, lead = model.step(current, plans[:, j], state, return_lead=True)
        window_obs = torch.cat([obs[:, kept].expand(n, -1, -1), torch.stack(fed, 1)], 1)
        window_act = torch.cat([act[:, kept].expand(n, -1, -1), plans[:, :j + 1]], 1)
        want = ref.reference_outputs(model, window_obs, window_act)
        close(current, want[0])
        close(collision, want[1])
        close(lead, want[2])


def test_expand_hidden_edges():
    model = make()
    obs, act = inputs(1, 3)
    hidden = None
    for t in range(3):
        _, _, hidden = model.step(obs[:, t], act[:, t], hidden)
    assert model.expand_hidden(None, 4, 3) is None
    for steps in (8, 9):
        with pytest.raises(ValueError, match="steps"):
            model.expand_hidden(hidden, 4, steps)
        with pytest.raises(ValueError, match="steps"):
            model.expand_hidden(None, 4, steps)
    assert model.expand_hidden(hidden, 4, 7) is not None       # context - 1 is the largest allowed


def test_gru_expand_hidden():
    obs, act = inputs(1, 3)
    gru = GRUWorldModel()
    _, _, gru_hidden = gru.step(obs[:, 0], act[:, 0])
    expanded = gru.expand_hidden(gru_hidden, 4, 3)
    assert expanded.shape == (1, 4, 128) and expanded.is_contiguous()
    assert torch.equal(expanded, gru_hidden.expand(-1, 4, -1))
    assert gru.expand_hidden(None, 4, 3) is None
    assert gru.expand_hidden(gru_hidden, 4, 999).shape == (1, 4, 128)   # steps is ignored by the GRU


@pytest.mark.parametrize("history", [5, 10])                   # a part-filled and a full window
def test_step_and_expand_hidden_leave_their_input_alone(history):
    model = make()
    obs, act = inputs(1, 12)
    probe_obs, probe_act = inputs(1, 2, seed=3)
    starts, plans = inputs(4, 3, seed=2)

    def replay():
        state = None
        for t in range(history):
            _, _, state = model.step(obs[:, t], act[:, t], state)
        return state

    hidden = replay()
    before = model.step(probe_obs[:, 0], probe_act[:, 0], hidden)[0]
    rollouts = []
    for _ in range(2):
        state, current, out = model.expand_hidden(hidden, 4, 3), starts[:, 0], []
        for j in range(3):
            current, _, state = model.step(current, plans[:, j], state)
            out.append(current)
        rollouts.append(torch.stack(out))
    assert torch.equal(rollouts[0], rollouts[1])
    model.step(probe_obs[:, 1], probe_act[:, 1], hidden)        # result thrown away on purpose
    after = model.step(probe_obs[:, 0], probe_act[:, 0], hidden)[0]
    assert torch.equal(before, after)
    assert torch.equal(model.step(probe_obs[:, 0], probe_act[:, 0], replay())[0], after)


def test_the_training_rollout_gradient_flows_through_the_cache():
    model = make().train()
    obs, act = inputs(3, 8, seed=4)
    burn, steps = 5, 3
    weight = model.encoder[0].weight
    _, _, hidden = model(obs[:, :burn], act[:, :burn])
    current, total = obs[:, burn], 0
    for k in range(steps):
        current, _, hidden = model.step(current, act[:, burn + k], hidden)
        total = total + current.square().sum()
    got = torch.autograd.grad(total, weight)[0]
    fed, total = [obs[:, burn]], 0
    for k in range(steps):
        window_obs = torch.cat([obs[:, :burn], torch.stack(fed, 1)], 1)
        following = ref.reference_outputs(model, window_obs, act[:, :burn + k + 1])[0]
        total = total + following.square().sum()
        fed.append(following)
    want = torch.autograd.grad(total, weight)[0]
    assert float(want.abs().sum()) > 0
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), float((got - want).abs().max())


def test_batch_loss_runs_and_reaches_every_parameter():
    model = make().train()
    obs, act = inputs(3, 8, seed=5)
    batch = {"observations": obs, "actions": act, "next_observations": inputs(3, 8, seed=6)[0],
             "mask": torch.ones(3, 8), "sensor_validity": torch.ones(3, 8, 32),
             "collisions": torch.zeros(3, 8), "lead": torch.zeros(3, 8)}
    loss, base, lead = batch_loss(model, batch, torch.tensor(2.), rollout_steps=3,
                                  lead_weight=torch.tensor(2.), return_parts=True)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())


def test_calibration_logits_match_a_step_loop():
    model = make()
    rng = np.random.default_rng(0)
    goal_changed = np.zeros(150, dtype=bool)
    goal_changed[60] = True
    ended = np.zeros(150, dtype=bool)
    ended[-1] = True
    episode = {"observations": rng.normal(size=(150, 44)).astype(np.float32),
               "actions": rng.uniform(-1, 1, (150, 4)).astype(np.float32),
               "collisions": np.zeros(150, dtype=bool), "goal_changed": goal_changed,
               "terminated": ended, "truncated": np.zeros(150, dtype=bool)}
    logits, labels = one_step_logits(model, [episode])
    expected = []
    with torch.inference_mode():
        for begin, end in segments(episode):
            hidden = None
            for t in range(begin, end):
                _, logit, hidden = model.step(torch.tensor(episode["observations"][t:t + 1]),
                                              torch.tensor(episode["actions"][t:t + 1]), hidden)
                expected.append(logit)
    assert logits.shape == (150,) and len(labels) == 150
    close(logits, torch.cat(expected))


def test_only_the_new_position_is_computed_until_the_window_slides():
    model = make()
    obs, act = inputs(2, 12)
    rows = []
    model.blocks[-1].ff1.register_forward_hook(lambda module, args, output: rows.append(args[0].numel() // 16))
    hidden = None
    for t in range(12):
        _, _, hidden = model.step(obs[:, t], act[:, t], hidden)
    assert rows == [2] * 8 + [2 * 8] * 4
    rows.clear()
    model(obs[:, :8], act[:, :8])
    assert rows == [2 * 8]                                      # the training path is one pass


def test_expand_hidden_recomputes_once_then_rollouts_use_the_cache():
    model = make()
    obs, act = inputs(2, 12)
    rows = []
    model.blocks[-1].ff1.register_forward_hook(lambda module, args, output: rows.append(args[0].numel() // 16))
    one = model.step(obs[:1, 0], act[:1, 0])[2]
    for t in range(1, 7):
        one = model.step(obs[:1, t], act[:1, t], one)[2]
    rows.clear()
    state = model.expand_hidden(one, 4, 3)                      # 7 tokens -> keep 5: one recompute at batch 1
    starts, plans = inputs(4, 3, seed=2)
    for j in range(3):
        _, _, state = model.step(starts[:, j], plans[:, j], state)
    assert rows == [5] + [4] * 3


def test_a_batched_rollout_equals_independent_rollouts():
    model = make()
    obs, act = inputs(1, 12)
    hidden = None
    for t in range(10):
        _, _, hidden = model.step(obs[:, t], act[:, t], hidden)
    starts, plans = inputs(4, 3, seed=2)

    def rollout(first, actions):
        state, current, out = model.expand_hidden(hidden, len(first), 3), first, []
        for j in range(3):
            current, _, state = model.step(current, actions[:, j], state)
            out.append(current)
        return torch.stack(out, 1)

    together = rollout(starts[:, 0], plans)
    for i in range(4):
        close(together[i:i + 1], rollout(starts[i:i + 1, 0], plans[i:i + 1]))
```

The two hook tests are the review's single test (run on the prototype; it killed "cache never used"
and "`forward` always loops") split in two so the `step`/`forward` half belongs to T2b and the
`expand_hidden` half to T2c. The split, `test_gru_expand_hidden` (moved out of the edges test) and
`test_a_batched_rollout_equals_independent_rollouts` are **(unrun)** in this exact form.

### Acceptance

- Per sub-task: the selection in "Sub-tasks" passes. After T2c:
  `pytest.sh tests/test_transformer_model.py` all pass; full suite = T0 baseline + new tests, no
  existing test changed (whole-tree `git status --porcelain` lists `dreamnav/model.py` only for each
  of Qwen's patches).
- `! grep -nE "detach|no_grad|inference_mode|\.data\b" dreamnav/model.py` succeeds (no match).
- Known-bads (Claude, scratch copy, after T2c; each must fail at least one test): reuse the cache
  across a slide; skip the recompute after a trim in `expand_hidden`; positions counted from the
  start of the episode instead of the window; `detach()` on cached keys; in-place append to the token
  window; `expand_hidden` keeping `context - steps + 1` tokens; attention without the causal mask;
  post-norm instead of pre-norm; tokens without `(obs - mean) / std`; prediction without `* std`;
  `step` recomputing the whole window every time; `forward` always looping over `step`. (The review
  already saw the last four, plus no Euler wrap, `detach` and a wrong attention scale, killed on its
  prototype.)

Commits: `Add failing transformer world model tests`, then one per sub-task (names above).

---

## T3 — planner line, loader dispatch, consumers

Seams: `CEMPlanner._member_rollout` in `dreamnav/planner.py` (one line) and `load_world_model` in
`dreamnav/model.py`.

### Interfaces

```python
# dreamnav/planner.py, CEMPlanner._member_rollout — replace the line
#     hidden = None if hidden is None else hidden.expand(-1, n, -1).contiguous()
# with
#     hidden = model.expand_hidden(hidden, n, horizon)
# (`horizon` is that method's own argument; not self.config.horizon). Nothing else in the file changes.

# dreamnav/model.py
def load_world_model(path, device="cpu"):
    # architecture = checkpoint.get("architecture", "gru")
    # "gru"         -> GRUWorldModel(lead_steps=checkpoint.get("lead_steps"))            (as today)
    # "transformer" -> TransformerWorldModel(lead_steps=checkpoint.get("lead_steps"), **checkpoint["model_config"])
    #                  a missing "model_config" raises ValueError whose message contains "model_config"
    # anything else -> ValueError whose message contains "architecture"
    # then, as today: .to(device), load_state_dict, eval(), return model, checkpoint
```

### Tests (literal; Claude commits these red) — `tests/test_transformer_planner.py`

```python
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.evaluate import evaluate_world
from dreamnav.model import GRUWorldModel, TransformerWorldModel, load_world_model
from dreamnav.planner import CEMPlanner


def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).parent
ref = load_path("reference_transformer", HERE / "reference_transformer.py")
TINY = dict(d_model=16, layers=2, heads=2, feedforward=32, context=8)
SMALL = dict(horizon=4, candidates=16, elites=4, iterations=2)


def make(seed=0):
    torch.manual_seed(seed)
    model = TransformerWorldModel(mean=np.linspace(-.5, .5, 44), std=np.linspace(.5, 2., 44), lead_steps=5, **TINY)
    with torch.no_grad():
        model.delta.weight.normal_(std=.3)
        model.collision.weight.mul_(8)
        model.lead.weight.mul_(8)
    return model.eval()


def save(path, model, **extra):
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_layout_ids": [0],
                "val_layout_ids": [1_000_000], "lead_steps": 5} | extra, path)
    return path


def history(steps=12, seed=7):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(steps, 44)).astype(np.float32),
            rng.uniform(-1, 1, (steps, 4)).astype(np.float32))


def test_loader_dispatches_on_architecture(tmp_path):
    model = make()
    loaded, checkpoint = load_world_model(save(tmp_path / "tf.pt", model, architecture="transformer",
                                               model_config=TINY))
    assert isinstance(loaded, TransformerWorldModel) and not loaded.training
    assert loaded.model_config == TINY and loaded.lead_steps == 5 and checkpoint["architecture"] == "transformer"
    assert all(torch.equal(value, loaded.state_dict()[key]) for key, value in model.state_dict().items())
    torch.manual_seed(0)
    gru = GRUWorldModel(lead_steps=5)
    assert isinstance(load_world_model(save(tmp_path / "old.pt", gru))[0], GRUWorldModel)          # no key
    assert isinstance(load_world_model(save(tmp_path / "gru.pt", gru, architecture="gru"))[0], GRUWorldModel)
    with pytest.raises(ValueError, match="architecture"):
        load_world_model(save(tmp_path / "bad.pt", gru, architecture="lstm"))
    with pytest.raises(ValueError, match="model_config"):
        load_world_model(save(tmp_path / "bare.pt", model, architecture="transformer"))


@pytest.mark.parametrize("horizon", [2, 4])
def test_planner_rollouts_use_the_trimmed_window_for_the_horizon_they_are_given(horizon):
    model = make()
    planner = CEMPlanner(model, EnvConfig(), MPCConfig(**SMALL), seed=0)
    past_obs, past_act = history()
    for obs, act in zip(past_obs, past_act):
        planner.observe_transition(obs, act)
    n = 6
    generator = torch.Generator().manual_seed(3)
    current = torch.randn(44, generator=generator)
    actions = torch.rand(n, horizon, 4, generator=generator) * 2 - 1
    _, predictions, _ = planner._rollout(current, actions)
    assert predictions.shape == (n, horizon, 44)
    keep = 8 - horizon
    kept_obs = torch.as_tensor(past_obs[12 - keep:])[None].expand(n, -1, -1)
    kept_act = torch.as_tensor(past_act[12 - keep:])[None].expand(n, -1, -1)
    with torch.inference_mode():
        fed = [current[None].expand(n, -1)]
        for j in range(horizon):
            want = ref.reference_outputs(model, torch.cat([kept_obs, torch.stack(fed, 1)], 1),
                                         torch.cat([kept_act, actions[:, :j + 1]], 1))[0]
            assert torch.allclose(predictions[:, j], want, atol=1e-5, rtol=1e-5)
            fed.append(predictions[:, j])


def test_planning_leaves_the_real_history_alone_and_goal_changes_reset_it():
    model = make()
    planner = CEMPlanner(model, EnvConfig(), MPCConfig(**SMALL), seed=0)
    past_obs, past_act = history()
    for obs, act in zip(past_obs, past_act):
        action = planner.act(obs)
        assert action.shape == (4,) and np.isfinite(action).all()
        planner.observe_transition(obs, act)
    generator = torch.Generator().manual_seed(3)
    current = torch.randn(44, generator=generator)
    actions = torch.rand(16, 4, 4, generator=generator) * 2 - 1
    first = planner._rollout(current, actions)
    second = planner._rollout(current, actions)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    with torch.inference_mode():
        fresh = None
        for obs, act in zip(past_obs, past_act):
            _, _, fresh = model.step(torch.as_tensor(obs)[None], torch.as_tensor(act)[None], fresh)
        probe = torch.as_tensor(past_act[0])[None]
        assert torch.equal(model.step(current[None], probe, planner.hidden)[0],
                           model.step(current[None], probe, fresh)[0])
    planner.observe_transition(past_obs[0], past_act[0], goal_changed=True)
    assert planner.hidden is None and planner.hiddens == [None]
    assert np.isfinite(planner.act(past_obs[0])).all()


def test_the_planner_asks_the_model_to_expand_its_state(monkeypatch):
    torch.manual_seed(0)
    model = GRUWorldModel()
    original, calls = model.expand_hidden, []

    def spy(hidden, n, steps):
        calls.append((hidden is None, n, steps))
        return original(hidden, n, steps)

    monkeypatch.setattr(model, "expand_hidden", spy)
    planner = CEMPlanner(model, EnvConfig(), MPCConfig(**SMALL), seed=0)
    past_obs, past_act = history(2)
    planner.act(past_obs[0])
    planner.observe_transition(past_obs[0], past_act[0])
    planner.act(past_obs[1])
    assert calls == [(True, 16, 4)] * 2 + [(False, 16, 4)] * 2


def test_open_loop_evaluation_and_lead_time_run_with_a_transformer(tmp_path):
    eval_world_tests = load_path("eval_world_tests", HERE / "test_eval_world.py")
    world = save(tmp_path / "tf.pt", make(), architecture="transformer", model_config=TINY)
    data = eval_world_tests.write_data(tmp_path / "data")
    evaluate_world(world, data, tmp_path / "out")
    assert isinstance(json.loads((tmp_path / "out" / "forecast.json").read_text()), dict)
    lead_time = load_path("lead_time", HERE.parent / "scripts" / "lead_time.py")
    past_obs, past_act = history(40)
    episode = {"observations": past_obs, "actions": past_act, "goal_changed": np.zeros(40, dtype=bool)}
    lead_time.model_scores(load_world_model(world)[0], episode, [20, 30], 5)
```

### Acceptance

- New tests pass; `tests/test_ensemble.py` passes **unchanged** (bit-identity with
  `tests/reference_planner.py`); full suite green.
- Claude's selection: `pytest.sh tests/test_transformer_planner.py tests/test_ensemble.py`, then the
  full suite. Whole-tree `git status --porcelain` for Qwen's patch: `dreamnav/planner.py` (1 line
  changed) and `dreamnav/model.py` only.
- **Live smoke (this task, Claude; spec smoke 2):** `golden_fly.sh /tmp/p06-refly/gru-B`, then
  `compare_golden.py $G/gru-B /tmp/p06-refly/gru-B` passes. A difference stops the phase.
- Known-bads: `self.config.horizon` instead of `horizon`; loader ignoring the key; loader building
  the transformer without `lead_steps`; loader not calling `eval()`.

Commits: `Add failing transformer planner and loader tests`, `Add architecture dispatch and model-side state expansion`.

---

## T4 — training flags

Seams: `train_world` in `dreamnav/train.py`; the `train-world` parser block and its call in
`dreamnav/cli.py`.

### Interfaces

```python
# dreamnav/train.py
def train_world(data_dir, output, epochs=30, batch_size=64, length=32, seed=0, device="cpu",
                rollout_steps=5, train_transitions=None, val_data=None, patience=None, lead_steps=None,
                architecture="gru", model_config=None): ...
# - architecture not in ("gru", "transformer")            -> ValueError containing "architecture"
# - architecture == "gru" and model_config is not None     -> ValueError containing "model_config"
# - transformer: config = TransformerWorldModel defaults updated by model_config;
#   length > config["context"]                             -> ValueError containing "context"
#   (all three checks sit with the existing argument checks, before seed_everything and any file access)
# - the model line becomes: GRUWorldModel(mean, std, lead_steps=lead_steps) for "gru" (unchanged call),
#   TransformerWorldModel(mean, std, lead_steps=lead_steps, **model_config or {}) for "transformer"
# - checkpoint["architecture"] = architecture; checkpoint["model_config"] = model.model_config
#   for the transformer only (the GRU checkpoint has no "model_config" key)
# - training.json gains "architecture", "model_config" and "parameters"
#   (sum of p.numel() over model.parameters()). For the transformer "model_config" is
#   model.model_config — the FULL five-key dict with defaults filled in, not the partial dict that
#   was passed. For the GRU it is None.
# - the dict train_world returns also carries "parameters"
# Nothing else changes: optimiser, loss, loaders, loss.png title.

# dreamnav/cli.py, train-world parser
#   --architecture  choices ["gru", "transformer"], default "gru"
#   --d-model int 64, --layers int 2, --heads int 4, --feedforward int 128, --context int 32
# call: train_world(..., lead_steps=args.lead_steps, architecture=args.architecture,
#                   model_config=dict(d_model=args.d_model, layers=args.layers, heads=args.heads,
#                                     feedforward=args.feedforward, context=args.context)
#                                if args.architecture == "transformer" else None)
```

### Tests (literal; Claude commits these red) — `tests/test_transformer_training.py`

```python
import json
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig
from dreamnav.model import GRUWorldModel, TransformerWorldModel, load_world_model
from dreamnav.train import train_world

SMALL = dict(epochs=1, batch_size=4, length=8)
TINY = dict(d_model=16, layers=1, heads=2, feedforward=32, context=8)
GRU_KEYS = {"model", "epoch", "val_loss", "env_config", "train_transitions", "train_layout_ids",
            "val_layout_ids", "seed", "architecture", "schema_version", "data_sources"}


def write_split(root, split, lengths, first_id=0):
    directory = root / split
    directory.mkdir(parents=True)
    rng = np.random.default_rng(first_id)
    for index, length in enumerate(lengths):
        obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
        ended = np.zeros(length, dtype=bool)
        ended[-1] = True
        collisions = np.zeros(length, dtype=bool)
        collisions[-1] = True
        np.savez(directory / f"episode-{index:06d}.npz", observations=obs[:-1], next_observations=obs[1:],
                 actions=rng.uniform(-1, 1, (length, 4)).astype(np.float32), collisions=collisions,
                 goal_changed=np.zeros(length, dtype=bool), terminated=ended, truncated=np.zeros(length, dtype=bool),
                 sensor_validity=np.ones((length, 32), dtype=bool), layout_id=np.array(first_id + index))
    (directory / "manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig())}))


def dataset(root):
    write_split(root, "train", (30, 30, 30, 30), 0)
    write_split(root, "val", (30, 30), 1_000_000)
    return root


def count(model):
    return sum(p.numel() for p in model.parameters())


def test_training_a_transformer(tmp_path):
    result = train_world(dataset(tmp_path / "a"), tmp_path / "out", lead_steps=3, architecture="transformer",
                         model_config=TINY, **SMALL)
    checkpoint = torch.load(tmp_path / "out/world.pt", weights_only=True)
    assert checkpoint["architecture"] == "transformer" and checkpoint["model_config"] == TINY
    assert set(checkpoint) == GRU_KEYS | {"model_config", "lead_steps"}
    model, _ = load_world_model(tmp_path / "out/world.pt")
    assert isinstance(model, TransformerWorldModel) and model.lead_steps == 3
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert saved["architecture"] == "transformer" and saved["model_config"] == TINY
    assert saved["parameters"] == count(model) == result["parameters"]
    assert np.isfinite(saved["best_val_loss"])


def test_transformer_defaults_and_partial_configs(tmp_path):
    train_world(dataset(tmp_path / "a"), tmp_path / "out", architecture="transformer",
                model_config={"context": 16}, **SMALL)
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert saved["model_config"] == dict(d_model=64, layers=2, heads=4, feedforward=128, context=16)
    assert saved["parameters"] == count(TransformerWorldModel(context=16))


def test_the_default_is_still_the_gru(tmp_path):
    train_world(dataset(tmp_path / "a"), tmp_path / "out", **SMALL)
    checkpoint = torch.load(tmp_path / "out/world.pt", weights_only=True)
    assert set(checkpoint) == GRU_KEYS and checkpoint["architecture"] == "gru"
    assert isinstance(load_world_model(tmp_path / "out/world.pt")[0], GRUWorldModel)
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert saved["architecture"] == "gru" and saved["model_config"] is None and saved["parameters"] == 95_853
    train_world(tmp_path / "a", tmp_path / "again", architecture="gru", **SMALL)
    again = torch.load(tmp_path / "again/world.pt", weights_only=True)
    assert all(torch.equal(value, again["model"][key]) for key, value in checkpoint["model"].items())


def test_refusals_come_before_any_work(tmp_path):
    missing = tmp_path / "no-such-data"
    with pytest.raises(ValueError, match="context"):
        train_world(missing, tmp_path / "o1", epochs=1, batch_size=4, length=16, architecture="transformer",
                    model_config=TINY)
    with pytest.raises(ValueError, match="architecture"):
        train_world(missing, tmp_path / "o2", architecture="lstm", **SMALL)
    with pytest.raises(ValueError, match="model_config"):
        train_world(missing, tmp_path / "o3", model_config=TINY, **SMALL)
    assert not any((tmp_path / name).exists() for name in ("o1", "o2", "o3"))


def run_cli(tmp_path, *flags):
    return subprocess.run([sys.executable, "-m", "dreamnav", "train-world", "--data", str(tmp_path / "a"),
                           "--epochs", "1", "--batch-size", "4", "--sequence-length", "8", *flags],
                          capture_output=True, text=True)


def test_cli_flags(tmp_path):
    dataset(tmp_path / "a")
    done = run_cli(tmp_path, "--architecture", "transformer", "--d-model", "16", "--layers", "1", "--heads", "2",
                   "--feedforward", "32", "--context", "8", "--lead-steps", "3", "--output", str(tmp_path / "tf"))
    assert done.returncode == 0, done.stderr
    saved = json.loads((tmp_path / "tf/training.json").read_text())
    assert saved["architecture"] == "transformer" and saved["model_config"] == TINY and saved["lead_steps"] == 3
    done = run_cli(tmp_path, "--output", str(tmp_path / "gru"))
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "gru/training.json").read_text())["architecture"] == "gru"
    done = run_cli(tmp_path, "--architecture", "transformer", "--context", "4", "--output", str(tmp_path / "bad"))
    assert done.returncode != 0 and "context" in done.stderr
    done = run_cli(tmp_path, "--architecture", "lstm", "--output", str(tmp_path / "bad2"))
    assert done.returncode != 0
```

### Acceptance

- New tests pass; `tests/test_lead_training.py` and `tests/test_train_sources.py` pass unchanged;
  full suite green.
- Claude's selection: `pytest.sh tests/test_transformer_training.py tests/test_lead_training.py
  tests/test_train_sources.py`, then the full suite.
- **Live smoke (this task, Claude):**
  `$PY -m dreamnav train-world --data $G/smoke-data --epochs 3 --batch-size 16 --output /tmp/p06-smoke-train`
  then `compare_world.py $G/smoke-train-a/world.pt /tmp/p06-smoke-train/world.pt` passes (same key
  set, every model tensor equal: the GRU training path is unchanged bit for bit). Skipped, and
  recorded as skipped, only if T0 found training non-deterministic on unchanged code.
- Known-bads: the transformer built before `seed_everything`'s effect is undone (GRU init order
  changed — caught by the training golden); `"model_config"` written into GRU checkpoints; `length >
  context` check missing; CLI passing a config for the GRU.

Commits: `Add failing transformer training tests`, `Add architecture flags to world-model training`.

---

## T5 — `scripts/bench_planner.py`

New file only.

### Interfaces

```python
# scripts/bench_planner.py
"""Time one control step (plan + history update) of the CEM planner on a checkpoint."""
KEYS = ("world", "architecture", "parameters", "warmup", "steps", "deadline_ms", "mean_ms", "p95_ms",
        "max_ms", "act_mean_ms", "observe_mean_ms", "over_deadline_fraction")

def bench(world, warmup=40, steps=300, seed=0):
    # torch.set_num_threads(1)
    # model, metadata = load_world_model(world); a, b, threshold = checkpoint_calibration(metadata)
    # planner = CEMPlanner(model, EnvConfig(**metadata["env_config"]), MPCConfig(), seed,
    #                      calibration=[(a, b)], risk_threshold=threshold)
    # observation k (float32, 44): zeros; [:32] = 2.0; [41] = 3.0 - 0.001 * k      (k counts every transition)
    # warm-up: `warmup` calls of planner.observe_transition(observation_k, zeros(4)) — no act, not timed
    # then `steps` control steps: action = planner.act(observation_k)   (timed, time.perf_counter)
    #                             planner.observe_transition(observation_k, action)   (timed)
    #   a step's time is act + observe, in ms. goal_changed is never set.
    # returns a dict with exactly KEYS, in that order: "world": str(world) (the path exactly as passed),
    #   architecture = metadata.get("architecture", "gru"),
    #   parameters = sum of p.numel(); deadline_ms = 100.0; p95 = numpy.percentile(times, 95);
    #   mean_ms == act_mean_ms + observe_mean_ms; over_deadline_fraction = mean(times > 100)

def main(argv=None):
    # --world (nargs="+", required), --warmup 40, --steps 300, --seed 0, --output (required, JSON path)
    # prints one line per world, writes the list of result dicts to --output, returns 0
```

### Tests (literal; Claude commits these red) — `tests/test_bench_planner.py`

```python
import importlib.util
import json
import time
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

import dreamnav.planner
from dreamnav.config import EnvConfig
from dreamnav.model import GRUWorldModel, TransformerWorldModel

TINY = dict(d_model=16, layers=1, heads=2, feedforward=32, context=16)   # context must exceed MPCConfig().horizon (10)


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worlds(tmp_path):
    torch.manual_seed(0)
    base = {"env_config": asdict(EnvConfig()), "train_layout_ids": [0], "val_layout_ids": [1_000_000]}
    torch.save(base | {"model": GRUWorldModel().state_dict()}, tmp_path / "gru.pt")
    torch.save(base | {"model": TransformerWorldModel(**TINY).state_dict(), "architecture": "transformer",
                       "model_config": TINY, "collision_a": 1.5, "collision_b": -.2, "risk_threshold": .7},
               tmp_path / "tf.pt")
    return tmp_path / "gru.pt", tmp_path / "tf.pt"


def test_bench_counts_times_and_keys(tmp_path, monkeypatch):
    module = load("bench_planner")
    gru, tf = worlds(tmp_path)
    calls = {"act": 0, "observe": 0, "changed": 0, "threshold": None}
    act, observe = dreamnav.planner.CEMPlanner.act, dreamnav.planner.CEMPlanner.observe_transition

    def counted_act(self, observation):
        calls["act"] += 1
        calls["threshold"] = self.risk_threshold
        if calls["act"] in (3, 7):
            time.sleep(.11)                                     # two of ten steps miss the 100 ms deadline
        return act(self, observation)

    def counted_observe(self, observation, action, goal_changed=False):
        calls["observe"] += 1
        calls["changed"] += bool(goal_changed)
        return observe(self, observation, action, goal_changed)

    monkeypatch.setattr(dreamnav.planner.CEMPlanner, "act", counted_act)
    monkeypatch.setattr(dreamnav.planner.CEMPlanner, "observe_transition", counted_observe)
    torch.set_num_threads(2)                                    # bench must set it back to 1 itself
    result = module.bench(tf, warmup=3, steps=10)
    assert calls == {"act": 10, "observe": 13, "changed": 0, "threshold": .7}
    assert tuple(result) == module.KEYS and set(result) == set(module.KEYS)
    assert result["world"] == str(tf)
    assert result["architecture"] == "transformer" and result["warmup"] == 3 and result["steps"] == 10
    assert result["parameters"] == sum(p.numel() for p in TransformerWorldModel(**TINY).parameters())
    assert result["deadline_ms"] == 100.0 and 0 < result["mean_ms"] <= result["max_ms"]
    assert result["mean_ms"] + 20 < result["p95_ms"] <= result["max_ms"]   # p95 is not the mean
    assert result["act_mean_ms"] > result["observe_mean_ms"] > 0
    assert result["mean_ms"] == pytest.approx(result["act_mean_ms"] + result["observe_mean_ms"])
    assert result["over_deadline_fraction"] == pytest.approx(.2)
    assert torch.get_num_threads() == 1
    assert module.bench(gru, warmup=1, steps=2)["architecture"] == "gru"


def test_main_writes_one_record_per_world(tmp_path, capsys):
    module = load("bench_planner")
    gru, tf = worlds(tmp_path)
    assert module.main(["--world", str(gru), str(tf), "--warmup", "1", "--steps", "2",
                        "--output", str(tmp_path / "bench.json")]) == 0
    saved = json.loads((tmp_path / "bench.json").read_text())
    assert [row["architecture"] for row in saved] == ["gru", "transformer"]
    assert [row["world"] for row in saved] == [str(gru), str(tf)]
    assert len(capsys.readouterr().out.strip().splitlines()) == 2
```

The `TINY` change was run by the review (both tests pass on its prototype). The sleep, thread and
tighter assertions are **(unrun)**: to be run red by Claude before delegation, and against the
review's scratch `bench_planner.py` prototype as the known-good; fix the test if it is wrong on a
correct implementation (the assumption is that eight unslept steps of the tiny model stay well under
100 ms and average under ~70 ms).

### Acceptance

- `pytest.sh tests/test_bench_planner.py` passes; full suite green; whole-tree
  `git status --porcelain` lists `scripts/bench_planner.py` only.
- Known-bads: timing only `act`; warm-up through `act`; p95 replaced by the mean; threads not set
  to 1; `over_deadline_fraction` computed on `act` alone or as a count.
- **Early warning — stop-and-ask point (Claude; spec amendment A5).** Planner cost does not depend on
  the weights, so untrained models are benchmarked before any training. `_scripts/p06/bench_untrained.sh`:
  ```bash
  mkdir -p /tmp/p06-untrained
  $PY - <<'EOF'
  import torch
  from dreamnav.model import TransformerWorldModel
  env = torch.load("runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt", weights_only=True)["env_config"]
  for name, config in (("tf-small", dict(d_model=64, layers=2, heads=4, feedforward=128, context=32)),
                       ("tf-large", dict(d_model=128, layers=3, heads=4, feedforward=256, context=32))):
      torch.manual_seed(0)
      model = TransformerWorldModel(lead_steps=5, **config)
      torch.save({"model": model.state_dict(), "env_config": env, "architecture": "transformer",
                  "model_config": config, "lead_steps": 5}, f"/tmp/p06-untrained/{name}.pt")
  EOF
  $PY scripts/bench_planner.py --world $L5/seed0/world-cal.pt /tmp/p06-untrained/tf-small.pt \
    /tmp/p06-untrained/tf-large.pt --output /tmp/p06-untrained/bench.json
  ```
  Run with nothing else running. Expectation from the review's untuned prototype (mean / p95 ms):
  GRU 17.7 / 18.0, `tf-small` 51.8 / 61.0, `tf-large` 139.1 / 151.9 (without a cache: 409 / 466 and
  1376 / 1492). Qwen's implementation may differ either way.
  - GRU mean outside 10–30 ms: the benchmark is wrong; fix before going on.
  - `tf-small` p95 ≥ 100 ms: **stop and ask the user.**
  - `tf-large` p95 ≥ 100 ms (user decision 2026-11-30, no stop needed): Claude optimises the
    implementation **once** (recorded as a takeover; tests unchanged and all green afterwards; the
    architecture, layer sizes, context and planner settings are not changed; the change is committed
    before any training, so both sizes train and fly on the same code) and re-benches all three
    models. Still p95 ≥ 100 ms after that one attempt: `tf-large` is not trained and is recorded as
    "failed the latency gate" with both sets of numbers (spec 2.6). No second attempt.
  - Numbers go into this task's status note either way.

Commits: `Add failing planner benchmark tests`, `Add planner latency benchmark`.

---

## T6 — smokes, trainings, calibration (Claude)

`_scripts/p06/train.sh SIZE SEED OUT [extra flags]`:
```bash
SIZE=$1; S=$2; OUT=$3; shift 3
case $SIZE in
  small) A="--d-model 64 --layers 2 --heads 4 --feedforward 128 --context 32";;
  large) A="--d-model 128 --layers 3 --heads 4 --feedforward 256 --context 32";;
  *) exit 2;; esac
test ! -e $OUT
mkdir -p "$(dirname "$OUT")"
$PY -m dreamnav train-world --data $D --train-transitions 150000 150000 0 0 --val-data $VAL4 \
  --patience 8 --epochs 100 --rollout-steps 5 --lead-steps 5 --seed $S --architecture transformer $A \
  --output $OUT "$@" > $OUT.log 2>&1
```
Killed or crashed run: it may leave `$OUT/world.pt` without `training.json`. Rule: remove the whole
`$OUT` directory and `$OUT.log`, rerun the same command, and note the rerun in results. A run is
never resumed and never rerun once `training.json` exists.

1. **Smoke 3:** `train.sh small 0 /tmp/p06-epoch/small --epochs 1` and the same for `large`. Record
   seconds per epoch (`training.json` `seconds`) and the projection at 60 epochs. `tf-large` above
   12 hours per run: **stop and ask**. Check each checkpoint loads and `parameters` is 90,542 / 430,574.
2. **Trainings:** six runs in parallel (one thread each, `nohup`, own log), outputs
   `$TF/tf-small/seed{0,1,2}` and `$TF/tf-large/seed{0,1,2}`. HEAD must have `PRED` as an ancestor.
   Afterwards: every `training.json` exists, no log holds `Nonfinite`, `best_epoch == 100` is
   reported as "cap reached".
3. **Data equality** (`_scripts/p06/check_data.py`): for each of the six runs, against
   `$L5/seed<s>/training.json`, assert equal `train_transitions` (400242 at seed 0),
   `validation_transitions` (60322), `positive_weight`, `lead_positive_weight`, `sequence_length`,
   `rollout_training_steps`, `lead_steps`, `patience`, and `data_sources` (directory, cap,
   transitions per source). A mismatch stops the phase.
4. **Calibration (smoke 4):** for each run
   `$PY -m dreamnav calibrate --world $OUT/world.pt --data $VAL4 --output $OUT/world-cal.pt > $OUT/calibrate.log`;
   assert `collision_a`, `collision_b`, `risk_threshold`, `calibration` are in each `world-cal.pt` and
   `architecture` / `model_config` survived the copy. Over an hour for one model: raise it (spec 6).
5. **Binding latency gate (smoke 5), before any transformer flight:** with nothing else running,
   `$PY scripts/bench_planner.py --world $L5/seed0/world-cal.pt $TF/tf-small/seed0/world-cal.pt $TF/tf-large/seed0/world-cal.pt --output runs/phase06/bench.json`
   (paths exactly in this relative form: `fly.sh` looks rows up by the `world` string; a size that
   was not trained is left out). GRU mean outside 10–30 ms: the benchmark is wrong, stop.
   `tf-small` p95 ≥ 100 ms: **stop and ask**. `tf-large` p95 ≥ 100 ms: it does not fly ("failed the
   latency gate", flights "not flown", not scored).
6. **Open-loop consumers on a real checkpoint:**
   `$PY -m dreamnav eval-world --world $TF/tf-small/seed0/world-cal.pt --data $VAL4 --split val --output /tmp/p06-evalworld`
   (`--split val` is mandatory: the default is `test`). It must finish; numbers go to results as
   context, not evidence.
7. **Smoke 6 (only after step 5 passed for `tf-small`):** five-course arm B flight of
   `tf-small/seed0/world-cal.pt` on ids 1950000–1950004 (the `golden_fly.sh` command with `--world`
   swapped, output `/tmp/p06-smoke-fly/tf-small-B`): finishes, `episodes.csv` has 5 rows, latency
   columns filled.
8. **Tracked copies:** `runs/phase06/` stays git-ignored. Copy each `training.json` (as
   `artifacts/training-<size>-seed<s>.json`) and `bench.json` into
   `docs/phases/06-transformer-world-model/artifacts/` and commit:
   `Add transformer training records and latency gate`.

## T7 — flights (Claude)

1. The binding gate is T6 step 5; `fly.sh` refuses any model whose seed 0 row in
   `runs/phase06/bench.json` is missing or has `p95_ms >= 100`.
2. `_scripts/p06/fly.sh NAME CKPT CTRL`:
   ```bash
   set -uo pipefail
   cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
   PY=~/venvs/dreamnav/bin/python; export PYTHONPATH=.
   PRED=<sha from T1>; ST=runs/phase05/stopping-table.json
   NAME=$1; CKPT=$2; CTRL=$3; OUT=runs/phase06/$NAME; mkdir -p runs/phase06 ~/p06-logs
   test ! -e $OUT || { echo "$OUT exists; refusing to refly"; exit 3; }
   test -f "$CKPT" || { echo "$CKPT missing"; exit 4; }
   [ -z "$(git status --porcelain -- dreamnav scripts)" ] || { echo "code tree dirty; refusing"; exit 5; }
   git merge-base --is-ancestor $PRED HEAD || { echo "predictions not committed; refusing"; exit 6; }
   case $CTRL in mpc|mpc+subgoal) ;; *) echo "arm must be mpc or mpc+subgoal"; exit 7;; esac
   case $NAME in
     gru-*)      GATE=runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt;;
     tf-small-*) GATE=runs/phase06/world/tf-small/seed0/world-cal.pt;;
     tf-large-*) GATE=runs/phase06/world/tf-large/seed0/world-cal.pt;;
     *) echo "unknown model in $NAME"; exit 8;; esac
   $PY -c "import json,sys; rows=[r for r in json.load(open('runs/phase06/bench.json')) if r['world']=='$GATE']; assert len(rows)==1 and rows[0]['p95_ms']<100, rows" \
     || { echo "latency gate not passed for $NAME; refusing"; exit 9; }
   $PY -m dreamnav evaluate --scenario challenge --controllers $CTRL --world $CKPT --stop-table $ST --step-log \
     --split val --layout-offset 360000 --episodes 75 --seed 0 --output $OUT > ~/p06-logs/$NAME.log 2>&1
   rc=$?; echo "flew $NAME rc=$rc $(date +%H:%M:%S)"; [ $rc -eq 0 ] || { tail -5 ~/p06-logs/$NAME.log; exit $rc; }
   $PY -c "import json,sys; s=json.load(open('$OUT/summary.json')); assert s['env_config']['scenario']=='challenge' and s['layout_seed_start']==1360000, s['layout_seed_start']"
   ```
   A flight is repeated only if its command crashes before writing results (remove the partial
   directory, note it in results).
3. **Order, one at a time** (`_scripts/p06/fly_all.sh`): for model in `gru`, `tf-small`, `tf-large`
   (if it passed); for seed 0, 1, 2; arm A (`mpc`) then arm B (`mpc+subgoal`). Names
   `<model>-seed<s>-A|B`; checkpoints `$L5/seed<s>/world-cal.pt` and `$TF/<model>/seed<s>/world-cal.pt`.
4. **Smoke 7:** all `summary.json` present; one script asserts the sorted `layout_id` column of every
   `episodes.csv` is exactly 1360000…1360074.
5. Copy every `summary.json` to `docs/phases/06-transformer-world-model/artifacts/summary-<name>.json`
   (committed with the results in T8).

## T8 — scoring, results, gates, merge, handoff (Claude)

1. Scoring (`_scripts/p06/score.sh`): per seed and arm,
   `$PY scripts/nav_compare.py --runs gru=runs/phase06/gru-seed<s>-<arm> tf=runs/phase06/<tf>-seed<s>-<arm> --output runs/phase06/compare-<tf>-seed<s>-<arm>.json`;
   read `success.mcnemar_p` and the discordant counts; three-seed means per model and arm; apply the
   decision rules of spec section 3 mechanically (a small Python script prints "improvement",
   "worse" or "no difference shown" per size and arm, and R1–R7 as held / failed; a size that did
   not fly is "not scored"). R7 is reported with `best_val_base_loss` beside `best_val_loss` (A6).
   The `compare-*.json` files are copied into `artifacts/` too.
2. `docs/phases/06-transformer-world-model/results.md` — outline: set-up and disclosed narrowings;
   training table (epochs, seconds, `best_val_loss`, `best_val_base_loss`, parameters);
   latency gate table; flight table (successes / collisions / timeouts, mean and p95 latency,
   deadline misses, per model × seed × arm); paired tests; predictions R1–R7 outcome; decision-rule
   verdicts; what this does and does not show (untuned, 32-step window, imagined-input positions);
   mutation counts per task; deviations and takeovers. Tables only, **no new figure** without asking.
   Mark part 15 outcomes in `predictions.md` below the frozen text.
3. Gates, after the last code change: `pytest.sh` with no arguments (T0 baseline + new tests, all
   pass); `git status` clean apart from `.claude/`; and the GRU determinism refly **at the branch
   head** (spec section 4): `golden_fly.sh /tmp/p06-refly-head/gru-B`, then
   `compare_golden.py $G/gru-B /tmp/p06-refly-head/gru-B` passes.
4. Merge: temporary worktree outside the repo on `main`,
   `git merge --no-ff yikai-transformer-world-model -m "Merge transformer world model comparison into main"`,
   remove the worktree. **No push** (ask first; never `origin`).
5. Handoff: new memory `dreamnav-phase-06-transformer-world-model` + `MEMORY.md` line; delete
   `Project/.claude/continuation.md`; propose next-phase candidates.

---

## Live-smoke checklist → tasks

| Spec smoke | Task |
|---|---|
| 1 span generates with a route | T1 step 5 |
| 2 GRU determinism before/after | T0 step 2, T3 acceptance, T8 step 3 (and GRU training bit-identity: T0 step 3, T4 acceptance) |
| 3 one-epoch trainings, 12-hour rule | T6 step 1 |
| 4 calibrate writes keys | T6 step 4 |
| 5 latency gate | T5 early warning (untrained, stop-and-ask), T6 step 5 (binding) |
| 6 five-course `tf-small` flight | T6 step 7 |
| 7 all flights, same ids | T7 step 4 |

## Resolutions recorded against the spec (now spec amendments A1–A6)

- A1: `expand_hidden` raises for `steps >= context` even when `hidden` is None.
- A2: the latency benchmark feeds a fixed synthetic observation stream. Reviewed: `act` only
  short-circuits on non-finite observations, rollouts run before any fallback, there were zero
  fallbacks, and the window is full after warm-up.
- A3: tolerance for the gradient-equality test is 1e-4; outputs stay at 1e-5 (the review measured
  about 5–10× margin on both).
- A4: tests are written and committed red by Claude; Qwen writes only code.
- A5: the untrained-model benchmark in T5 is an early stop-and-ask point for `tf-large`.
- A6: R7 is reported with `best_val_base_loss` alongside `best_val_loss`.
- The GRU training path is additionally pinned bit for bit by the collect-once, train-twice golden.

## Open points for the user

- `runs/phase06/` is git-ignored. **Default unless the user objects:** keep it ignored (the six
  checkpoints stay local) and track copies of each `training.json`, `bench.json`, every flight
  `summary.json` and the `nav_compare` outputs under
  `docs/phases/06-transformer-world-model/artifacts/`.
- The review's untuned prototype put `tf-large` at about 139 ms mean per control step, over the
  100 ms deadline. If Qwen's implementation is similar, T5 stops and asks before any training.

## Deviations / takeovers

- T0: run at `f13fc5f`, not `ef37e5e`; the two commits in between change only `plan.md` and
  `spec.md` (`git diff --stat ef37e5e f13fc5f -- dreamnav scripts tests` is empty).
- T0: the `collect` flags in step 3 (`--data`, `--split`, `--transitions`, `--max-steps`) were checked
  against `python -m dreamnav collect --help` and are correct as written; nothing renamed.
- T0: the golden flight was flown twice (`gru-B`, then `gru-B-repeat`, same five ids) to show it is
  reproducible on unchanged code before any code change; the plan asked for one run.
- Conventions: `wsl -d Ubuntu -- bash "<path with &>"` fails from PowerShell (the path is cut at
  `&`). The working form is
  `wsl -d Ubuntu -- bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p06/<name>.sh' <args>"`.
- T0: helper scripts added beyond those named: `golden_train.sh` (step 3), `check_golden.sh` and
  `check_world.sh` (the known-good / known-bad checks; known-bad copies under `/tmp`).
- T1: `_scripts/p06/fly.sh` did not exist yet, so `PRED` is recorded in a stub `fly.sh` that only
  holds the `PRED=` line and exits 1; T7 writes the flight logic around that line.
- T1: the status row for T1 is its own third commit (`Record phase 06 course and prediction
  registration`), because it has to name the SHA of the predictions commit.
- T2 tests: committed exactly as written above (no test changed). Before the commit they were run in
  a scratch copy (`/tmp/p06-t2`) against the review's prototype: T2a selection 4 passed, T2b selection
  8 passed, whole file 23 passed, including the three tests marked (unrun). A prototype cut down to
  what T2a alone delivers passes the T2a selection (4), and one cut down to T2a + T2b passes the T2b
  selection (8), so the selections do not depend on later sub-tasks. Six mutants were each killed: no
  input normalisation, cache never used, `step` rolling a full token window in place, `step` updating
  and returning the same hidden object, trim without recompute in `expand_hidden`, `detach` on cached
  keys. In the repo the file fails at import (`TransformerWorldModel` missing); the other 472 pass.
- T2: until T2a lands, `pytest` with no arguments stops at that one collection error (`1 error`), so
  the "all pre-existing tests pass" check is run with `--ignore=tests/test_transformer_model.py`.
- T2b: Qwen's accepted patch left five dead lines at the top of `TransformerBlock.forward` (an unused
  shape unpack, an unused `norm1` call and an unused `split` helper before the call to
  `forward_with_cache`). Claude deleted them by hand instead of re-delegating; behaviour is unchanged
  and the T2b selection was re-run after the edit.
- T2: the adversarial diff review ran twice, not three times: once on the T2a diff (no findings) and
  once on the whole model after T2c, which covers the T2b code (T2c does not change it).
- T2c known-bads: an extra mutant beyond the plan's list survives — in `step`'s full-window branch the
  incoming hidden's cache list is overwritten in place. It cannot change any output: a full window's
  cached keys/values are never read again (`step` and any trimming `expand_hidden` recompute from the
  tokens). Only a test that looks inside the hidden could kill it, and the hidden is opaque by rule,
  so no test was added. The same in-place write in the part-filled branch, and an in-place token
  write in the full branch, are both killed.
- T2 review notes carried forward (no code change now): (1) `expand_hidden` with `n == 1` returns the
  input's own tensors (harmless while nothing writes in place); (2) `forward` with no hidden and
  `T > context` steps token by token from the start, so a training `--sequence-length` above the
  context would be slow; (3) every cached `step` builds a one-element index tensor and every step on a
  full window is a full pass — first places to look if T5's latency bench is over budget; (4) the
  rollout loss in `train.py` exercises only short windows (a 5-token prefix plus the rollout steps),
  while the planner and calibration read near-full windows — to be kept in mind when the results are
  interpreted in T8.
- T3 tests: the code block is plan lines 673–818 as counted by `sed` (not 673–819); extracted
  unchanged. Before the red commit they passed (6, and 30 with `test_ensemble.py`) in a scratch copy
  of the branch head plus the prototype's two T3 changes applied by hand (`apply.py` no longer applies
  to a tree that already has the real transformer), and the plan's four known-bads were each killed
  there.
- T3 known-bads on the real code (scratch `/tmp/p06-T3`, pristine 53 passed before and after): the
  plan's four, plus the old expand line, expanding only when the hidden is not `None`, `horizon - 1`,
  `n` and `horizon` swapped, loader default flipped to the transformer, unknown architecture falling
  back to the GRU, a missing `model_config` falling back to defaults, and no `load_state_dict` — all
  killed. Survivor: the transformer branch without `.to(device)`. On CPU it cannot change anything
  (`.to("cpu")` is a no-op); only a GPU-only test could kill it and every run in this phase is on
  CPU, so no test was added. Two mutants have a single killer: `self.config.horizon` (the horizon-2
  case of the trimmed-window test) and "expand only when not `None`" (the spy test).
- T3 and the earlier review findings: the planner line and the loader are as the review asked;
  `train.py` building the model and the checkpoint carrying `model_config` are T4. The suggested
  check "planner horizon < context" at planner construction is NOT added (the plan allows one line
  in `planner.py`): the model raises `ValueError` at the first `act` instead, which the CLI already
  turns into a usage error. With the default horizon 10 and context 32 it cannot fire.
- T3 review notes carried forward (no code change now): (1) `evaluate_world` warms up on up to 32
  steps and then steps 20 more, so for a transformer its forecast errors come from a sliding full
  window, not the planner's trimmed 22-token window — a caveat for reading open-loop numbers in T8,
  and slow; (2) calibration and the full-episode evaluation feed 128-step chunks with a carried
  hidden: correct but one full pass per step (T6 run time); (3) an unknown key inside a
  checkpoint's `model_config` raises `TypeError`, which the CLI does not catch (only hand-made
  checkpoints can have one); (4) the flight video label in `evaluate.py` still says "Learned GRU +
  MPC" (titles are out of scope by rule); (5) `expand_hidden` redoes the trim on every rollout call,
  about 4 times per `act` per member — another place to look if T5 is over budget.
- T4 tests: extracted unchanged (plan lines 877–988). Before the red commit they passed (5, and 51
  with the two existing training test files) in a scratch copy of the branch head plus the
  prototype's T4 changes; six of seven pre-check mutants were killed there, the seventh being the
  GRU init order that only the training golden catches.
- T4 known-bads on the real code (scratch `/tmp/p06-T4`, pristine 57 passed and golden equal before
  and after; the mutation agent was interrupted once by a session limit and resumed from a fresh
  extract): the plan's four plus fourteen extra. Survivor: the checkpoint storing the config that
  was passed in instead of `model.model_config` (with a partial config the checkpoint would then
  depend on future constructor defaults; with none it would store `{}`, which the loader refuses).
  **Test changed after the red commit:** `test_transformer_defaults_and_partial_configs` gained
  five lines (checkpoint config equals the full `training.json` config; a transformer trained with
  no config loads and carries the five default values). Checked both ways: passes on the real code,
  fails on the mutant (`t4_survivor.sh`). No assertion was weakened.
- T4 review notes carried forward (no code change now): (1) only `context` is checked early; other
  bad sizes surface when the model is built, after the output folder exists — `--heads 3` gives a
  clean error, `--heads 0` a `ZeroDivisionError` traceback, negative sizes a `RuntimeError`, and
  `--layers 0` / `--feedforward 0` / `--d-model 0` train a degenerate model without complaint. The
  T6 trainings use fixed, valid sizes, so this is left as a known gap; (2) the early check
  hard-codes the default context 32 rather than reading it from the class; (3) a sequence length
  below the context is accepted, leaving the later position embeddings untrained (not the case at
  32/32); (4) size flags given with `--architecture gru` are ignored without a message, and the
  parser help still says "Train a GRU dynamics model"; (5) calibration and full-episode evaluation
  of a transformer are one full pass per step — budget time in T6.
- T5 tests: extracted unchanged (plan lines 1045–1122 by `sed`). Before the red commit both passed three times in a scratch copy
  with the review's prototype `bench_planner.py`; seven of eight pre-check mutants were killed there. The survivor (over-deadline
  fraction computed on `act` alone, a plan known-bad: the sleeps sit inside `act`, so the two definitions agree) got its own test
  after the implementation landed (`a6acfd8`, a sleep inside `observe_transition`; passes on the real code, fails on the mutant).
- T5: Qwen's accepted `bench_planner.py` reused one observation array and changed it in place between steps, and imported
  `torch` inside `bench`. Neither was wrong (the model copies the observation when it normalises it), but Claude replaced them by
  hand with an `observation_at(k)` helper and a module-level import instead of re-delegating; the two tests were re-run after it.
- T5 known-bads on the real benchmark (scratch `/tmp/p06-T5`): 31 mutants, 21 killed. Survivors that were real gaps and got tests
  (`bfc3918`): `calibration=[(a, b)]` dropped; `main` ignoring `--warmup` / `--steps`. Survivors left without a test: `max_ms`
  replaced by p95 (with ten steps and two slept ones they coincide); the synthetic observation's counter, index or lidar value
  wrong, and `observe_transition` given a zero action (input details, not timing); the seed ignored (it changes the planner's
  noise, not its cost); the path resolved (temp paths are already absolute); `deadline_ms` as the int 100.
- **T5 takeover — the one latency optimisation (`9c95d31`).** Profile of the first implementation on `tf-large`: about a third of
  a control step was `torch.cat` growing each of the 128 candidates' key/value caches by one position per rollout step, plus the
  128-fold copy of the history in `expand_hidden`. Change, in `dreamnav/model.py` only: `expand_hidden` on a batch-1 hidden now
  returns a `RolloutHidden` — the history's tokens, keys and values stored once and shared, plus per-rollout buffers with `steps`
  slots; `TransformerBlock.step_shared` attends over the shared part with one matrix product per layer and writes the new
  position into its slot. A step writes in place only when its state is the buffers' newest one and into a copy otherwise, so an
  older state stays valid; a rollout that runs past its `steps`, or is expanded again, is converted back to the plain
  `(tokens, caches)` form. Architecture, layer sizes, context, planner settings, `planner.py` and the GRU are unchanged; outputs
  equal the first implementation up to float rounding (largest difference seen by the review 2.9e-6). The review's prototype was
  not consulted. No existing test was changed and all pass; two tests were added (`4c85ed4`: a branch from an older state; a
  rollout past its steps and a second expansion) and validated on 17 mutants of the new code: 15 killed, 7 of them only by the
  new tests. The two survivors (buffers copied on every step; the shared path switched off) give the same outputs and cost only
  speed, so their guard is the latency benchmark, not a unit test. The first re-bench (66.7 / 72.4 ms for `tf-large`) ran while a
  mutation subagent was working; the recorded numbers are a repeat on an idle machine.
- T5 review notes carried forward (no code change now): (1) a `RolloutHidden` is for inference: with gradients enabled a rollout
  of two or more steps fails at `backward()` ("modified by an inplace operation"), and a state made under `inference_mode` and
  then stepped outside it raises; both are loud, and the only caller (`planner.py`) runs wholly under `inference_mode`; (2)
  expanding a rollout state again with n > 1 falls back to the plain form (correct, slower; the planner never does it); (3) the
  benchmark's warm-up never calls `act` (as specified), so the first timed step carries first-call costs — visible in `max_ms`
  only; (4) the benchmark times one member with default planner settings: an ensemble flight costs about members × the number;
  (5) the benchmark does not record planner fallbacks; the review's probe of the bench observation gave none on the GRU and on an
  untrained transformer, and only a non-finite observation would shorten the timed work; (6) transformer outputs differ from the
  first implementation in the last float digits, which is harmless because no transformer was trained or flown before `9c95d31`.
- T6: helper scripts beyond `train.sh` and `check_data.py`: `t6_smoke3.sh`, `t6_train_all.sh`, `t6_calibrate.sh`, `t6_gate.sh`,
  `t6_consumers.sh` and `t6_fallback_probe.py`. `check_data.py` also asserts the `seed` field of both records.
- T6: the six calibrations ran in parallel (the plan does not say); the calibration check also asserts that the weights in
  `world-cal.pt` equal those in `world.pt`.
- T6 binding gate: started about 35 s after the calibrations ended, with no other job running (the 1-minute load average still
  read 2.08, a leftover of the six calibrations; it is a decaying average, not live load). The numbers are 2–5 ms above the T5
  untrained ones for all three models, the GRU included.
- T6 binding gate: because the benchmark does not record planner fallbacks (T5 review note 5), `t6_fallback_probe.py` replays the
  same 40 + 300 observation stream untimed on the three trained checkpoints and prints the planner's counters: 0 fallbacks of
  every kind on each, so no timed step was shortened.
- T6: `_scripts/p06/fly.sh` was written in full during T6 (the plan's T7 text, unchanged) but not run.
- T6: the `eval-world` output was copied to `runs/phase06/evalworld-tf-small-seed0.json` (ignored) so T8 can quote it; `/tmp` is
  not kept. The smoke flight (4 of 5) is on the five smoke ids and is not evidence.
- T7: `tf-large` passed the gate at p95 77 ms but missed the 100 ms deadline in three flights. In seed 0 arm A the first ~25
  episodes ran at 76–86 ms mean and then settled at 67–72; in seed 2 arm B episodes 15–63 ran at 76–112 ms mean (33 episodes
  with a miss, worst 69% of steps) and then fell back to ~70. The same model on the same machine flies at 67–70 ms otherwise, so
  this is machine speed drifting during the flight (cause not identified; one light status command ran during seed 0 arm B),
  not a model property. The simulator is not real-time and misses are logged, never penalised (spec 2.6), so outcomes are
  unaffected; the flights are kept and not reflown (reflying is allowed only after a crash). `tf-large` has about 25 ms of
  headroom on this machine, which the results must say.
- T7: `fly_all.sh` stops at the first failing flight; `t7_check.sh` also asserts each flight's `controller` column.
