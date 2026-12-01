# Phase 03 — Navigation evaluation (plan, rev 2)

> **Status (2026-12-01).** Halted before execution; never run. Superseded by phase 04 (which built the evaluation harness) and phases 05–06. Kept for the record.

> **Phase 04 note (2026-11-26).** From phase 04 stage D on, `dreamnav evaluate` refuses layout ids
> 2500000–2999999 (this phase's reserved test layouts) unless `--allow-reserved` is passed
> (`allow_reserved=True` from Python). Without it the command exits 2 with `... reserved ... Pass
> --allow-reserved`: that is the guard, not a broken run. Every command in this document that flies
> `--layout-offset 500000` or `600000` on the test split (the matrix runner, the pilots, the T1 smoke and
> known-bads, the dry run) and every test that calls `evaluate(..., layout_offset=6xx_xxx)` needs the flag
> or the argument. Phase 04 also implements `--layout-offset` itself (its plan, T5), so T1 here is to be
> re-scoped when this plan is revised after phase 04.

Implements `spec.md` rev 2 on branch `phase/navigation-evaluation`. Status column is the phase state;
update it as tasks close (never re-derive from `git log`). Rev 2 folds in the adversarial plan review
(2 blockers, 11 should-fix, 10 nits); see "Review fold-in" below.

| Task | What | Executor | Status |
|---|---|---|---|
| T0 | Suite baseline, G2 golden, `scripts/compare_nav_episodes.py` | Claude | pending |
| T1 | `evaluate(..., layout_offset=0)`, summary identity fields, `--layout-offset` | Qwen, Claude-written tests | pending |
| T2 | `scripts/pilot_eval.py --offset` | Qwen, Claude-written tests | pending |
| T3 | `scripts/nav_matrix.py` part 1: intervals, Spearman, tree reader, guards G1 and G4 | Qwen, Claude-written tests | pending |
| T4 | `scripts/nav_matrix.py` part 2: cell and config statistics, P1–P8, `matrix.json`, `main` | Qwen, Claude-written tests | pending |
| T5 | `scripts/run_nav_matrix.sh`, `.gitignore`, G5, dry run at offset 600000 | Claude | pending |
| T6 | `scripts/nav_matrix.py` part 3 (droppable): leg kinds, within-cluster correlations, figures | Qwen, Claude-written tests | pending |
| T7 | Smokes, the matrix, aggregation, results, gates, merge, handoff | Claude | pending |

Riskiest first: T1 changes the evaluation path every run depends on. T6 is the only droppable task and
comes after everything the matrix needs. Its four parts drop in this order if time runs out: figure 4
(`course.png`), within-cluster correlations, leg-kind completion, then figures 1–3. The guards,
`matrix.json` and every P1–P8 verdict are not droppable.

Resolutions of spec rev 2 points the plan had to pin (for approval with this plan):

- **Droppable statistics.** Spec §3.3 requires leg-kind completion and within-cluster correlations.
  The plan makes them droppable (order above). Dropping either is a departure from the spec; it is
  recorded in the status table and in `results.md` if it happens.
- **Launcher environment interface.** The launcher reads `ROOT`, `EPISODES`, `OFFSET` from the
  environment (defaults `runs/navigation`, 100, 500000) so all 34 cells can be rehearsed at offset 600000
  into `/tmp` first. This is launcher surface the spec does not name. Guard: it prints the three
  effective values and exits 1 unless either all three are the defaults, or `OFFSET` is not 500000 and
  `ROOT` is not under `runs/`.
- **Golden location.** G2's golden goes to WSL `~/dreamnav-golden/p03/`, not `/tmp` (it must outlive a reboot).
  The spec §3.1 item 7 golden comparison is a T1 acceptance step, not a pytest, for the same reason.
- **Preflight.** Sparse obstacles are generated inside `DreamNavEnv.reset`, so the launcher preflight
  resets a real environment per sparse layout (no stepping) and calls `challenge_layout` for challenge.
- **`world` fields.** `world` and `world_sha256` are recorded only when `mpc` is among the controllers;
  otherwise both are null, even if `--world` was passed.
- **`pilot.json` is required** by the aggregator, with `offset == 500000`, `split == "test"`, `layouts == N`.
  The A* row has counts only, so it gets a Wilson interval, not a course bootstrap.
- **P7 boundary.** Collisions exactly half of failures is not "below half": that config does not falsify.
- **Verdicts** are three-state strings (`"pass"`, `"fail"`, `"not evaluable"`), not phase 02's booleans.
- **Executor.** The comparator (T0) and launcher (T5) stay with Claude, as in phase 02 T0 and T4: the
  comparator is needed before any edit, and the launcher's only test is the live system.

## Review fold-in (rev 1 → rev 2)

| Finding | Change |
|---|---|
| B1 planner seed could be `layout_offset` with every T1 test green | T1 test spies on `CEMPlanner` and asserts the seeds `[0, 1, 0]`; the mutant is in T1's known-bad list. |
| B2 `main` fixture blind to P7, P8, timeout typing, prediction wiring, config intervals, `str` paths | Fixture failures alternate collision and timeout; PPO fails five of six challenge courses; typed fields asserted by value and type; `main` called with `str` paths; full verdict map, P7 details, P8, config interval and estimates asserted; P3 cases at 0.89 and 0.91; `root = Path(root)` in the Interfaces. |
| S1 G5 status check could not list files | T7 uses `git status --porcelain -uall`. |
| S2 launcher environment overrides unguarded | Guard and two known-bads in T5; listed among the pinned points. |
| S3 "a failed cell leaves no `summary.json`" was false | Completion rule restated; preflight warms the matplotlib cache. |
| S4 launcher modelled on a script that batches and names no failure | Job-pool skeleton given literally; `mkdir -p`, pilot log and quoting rules stated. |
| S5 aggregator first met real output after the matrix | T5 acceptance 6 runs `main` on the dry-run tree (T3 and T4 are done by then); T6 acceptance repeats it with figures. |
| S6 fix-and-resume could mix code versions | T7 step 3: a fix to `dreamnav/` or the launcher arguments means delete and rerun everything. |
| S7 droppable parts are spec-required; one test for four parts; `legs: []`; droppable before launcher | Pinned point added; launcher is now T5 and the droppable task T6; four tests in drop order; a dropped key is absent, and T4 names the optional keys. |
| S8 `pick_course` test blind to row-position pairing | Differently ordered cells added to the test. |
| S9 T6 left key discovery and figure judgement to the executor | `challenge_layout` keys written out; Claude reads the fixture PNGs before the commit. |
| S10 pilot offset could bypass the range check | `test_offset_is_range_checked` added; mutant in the known-bad list. |
| S11 delegation hygiene | Plan committed before T0; `.claude/` excluded in T0; parking sentence; evidence committed before any late delegation. |
| N1 range-check test could not pin the first check | The test also makes `Controller` raise. |
| N2 digest taken after the flights | Hashed before the controller loop. |
| N3 "T7 step 4" | Corrected to step 3. |
| N4 `_` filter on absolute paths | Rule 1 says "relative to `root`". |
| N5 `load` silent on two columns | `controller` and `training_transitions` are dropped. |
| N6 editable install shadows a scratch copy | Convention: `PYTHONPATH=$PWD` in a scratch copy. |
| N7 P3 known-bad misquoted the rule | Corrected. |
| N8 T2 runtime | "a few seconds". |
| N9 figure 1 lacked waypoint intervals | Error bars on both series. |
| N10 background launch | T7 step 3 keeps the `wsl.exe` call attached. |

## Conventions (every task)

- Everything runs in WSL Ubuntu from the repo root `/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project`
  with `PY=~/venvs/dreamnav/bin/python`. From Windows, put the commands in a `.sh` file in the scratchpad
  and run `wsl -d Ubuntu -- bash <file>` from PowerShell (Git Bash rewrites the `/mnt/...` path).
- Tests are always run as `$PY -m pytest -q` from the root of the tree under test, never bare `pytest`.
- `dreamnav` is an editable install, so from any other directory `import dreamnav` resolves to the repo.
  In a scratch copy every command (`pytest`, `$PY -m dreamnav`, `$PY scripts/x.py`) runs with
  `PYTHONPATH=$PWD` from the scratch root, and first prints
  `$PY -c "import dreamnav; print(dreamnav.__file__)"`; the path must start with the scratch root.
- "Suite green" means: `$PY -m pytest -q` passes, and the count equals the T0 baseline plus the tests
  collected so far from the new files (`$PY -m pytest --collect-only -q <file> | tail -1`).
- Goldens live in WSL `~/dreamnav-golden/p03/`, outside the repo.
- Every `demo`, `evaluate`, `eval-world` call names `--output` under `/tmp` unless the task says
  `runs/navigation/`. Tests write only under `tmp_path`.
- No run before T7 step 3 uses `--layout-offset 500000` or `--offset 500000`. Pilots, smokes and the dry
  run use 600000.
- The plan is committed (`Add phase 03 plan rev 2`) before T0 starts, so it is never an untracked file
  inside the delegate's mount.
- Delegation (T1–T4, T6): Claude commits the failing tests first. Before delegating, move
  `data/flights-local`, `data/flights-challenge` and `runs/navigation` (if present) to
  `C:\Users\Palomar\Desktop\RL&OC\Project\_parked\`; restore after the diff is back. Tracked manifests
  show as deleted while parked: no commit while parked. The delegate runs `git add -A` on return:
  run `git reset -q` first, restore the parked directories, and `git status --porcelain -- data runs`
  must be empty before anything else. The Qwen sandbox has no torch or pybullet: it does not run
  tests; Claude runs them in WSL on the returned diff.
- Parking follows CLAUDE.md and is kept for the whole phase, even though the `qwen-delegate` skill
  says its isolated snapshot makes parking unnecessary.
- No delegation while the matrix is writing into `runs/navigation` (parking would move a live
  directory). If T6 is delegated after T7 step 3, the matrix evidence is committed first (T7 step 10),
  so nothing uncommitted is parked.
- Qwen may edit only the files a task lists under "Files". A diff touching anything else, or any test
  file, is rejected. One re-delegation with a tighter block, then Claude takes over and records it here.
- Known-bad proofs are run by Claude in a scratch copy under `/tmp`, never in the working tree.
- Commits: one line, no trailers. `Add failing <x> tests`, then `Add <x>`.

## T0 — Baseline, golden, comparator (Claude)

On the plan commit (no `dreamnav/`, `scripts/` or `tests/` change since `7b323e3`):

0. Append the line `.claude/` to `.git/info/exclude` (a local file, not tracked), so the delegate's
   `git add -A` cannot stage it. `git status --porcelain` is then empty.
1. `$PY -m pytest -q | tail -1`; write the count into this task's status cell (expected 104).
2. Golden, twice:
   ```bash
   G=~/dreamnav-golden/p03; mkdir -p $G
   for d in default-10ep default-10ep-b; do
     $PY -m dreamnav evaluate --controllers mpc --world runs/world/world.pt --episodes 10 --output $G/$d
   done
   ```
3. `scripts/compare_nav_episodes.py`:
   ```python
   FREE = ("latency_mean_ms", "latency_p95_ms", "deadline_miss_fraction")
   def compare(a_path, b_path):
       """First difference between two episodes.csv files as a string, or None if they agree."""
   def main(argv):  # argv = [A, B]; prints the difference; returns 0 if compare() is None, else 1
   if __name__ == "__main__":
       sys.exit(main(sys.argv[1:]))
   ```
   Files are read with `open(path, newline="")` and `csv.DictReader`, so CRLF and LF files compare equal.
   Differences, checked in this order: header lists differ; row counts differ; first row index and column
   where a column not in `FREE` differs as a string.
4. `tests/test_compare_nav_episodes.py` (module loaded with `importlib.util.spec_from_file_location`, as
   `tests/test_world_matrix.py` does). One base file of three rows with the fourteen `episodes.csv`
   columns, then one test per line:
   - a file against itself → `None`;
   - a copy with all three `FREE` columns changed in every row → `None`;
   - the base written with `\r\n` against a copy written with `\n` → `None`;
   - a copy with `return` changed by `1e-9` in the last row → message naming row 2 and `return`;
   - a copy with `success` flipped → not `None`; a copy with `layout_id` changed → not `None`;
   - a copy missing the last row → not `None`; a copy with rows 0 and 1 swapped → not `None`;
   - a copy without the `fallbacks` column → not `None`;
   - `main` returns 0 for the first case and 1 for the fourth.

Acceptance (all shown):

1. Suite green (baseline + the new file's count).
2. `compare_nav_episodes.py $G/default-10ep/episodes.csv $G/default-10ep-b/episodes.csv` exits 0. If it
   does not, stop: G2 cannot be used as specified and the user is told before T1.
3. The golden has 10 rows, `layout_id` 2000000–2000009, controller `mpc`.
4. `git status --porcelain -- runs data` is empty.

Commit: `Add navigation episode comparator`.

## T1 — `layout_offset` in `evaluate`

Files: `dreamnav/evaluate.py`, `dreamnav/cli.py`. Tests (Claude): `tests/test_evaluate_offset.py`.

### Interfaces

`dreamnav/evaluate.py`: add `import hashlib` to the imports. New signature of `evaluate` (one parameter
appended, nothing reordered):

```python
def evaluate(config, output, controllers, world=None, ppo=None, mpc_config=None, episodes=30, seed=0,
             split="test", layout_offset=0):
```

Changes inside `evaluate`, and nothing else in the file:

1. Directly after the existing `episodes < 1` check, before `torch.set_num_threads(1)`:
   ```python
   layout_seed(split, layout_offset + seed)
   layout_seed(split, layout_offset + seed + episodes - 1)
   ```
   (`layout_seed` raises `ValueError` for an index outside `[0, 1000000)`.) Directly after these two
   lines, still before `torch.set_num_threads(1)` and before any `Controller` is built:
   ```python
   world_sha256 = hashlib.sha256(Path(world).read_bytes()).hexdigest() if "mpc" in controllers else None
   ```
   (the digest is of the file as it is about to be loaded; a read error fails before any flight).
2. The `Controller(...)` call is unchanged: its fifth argument stays `seed`, exactly. It must never
   receive `layout_offset`, alone or in a sum.
3. The `run_episode` call becomes
   `run_episode(env, controller, layout_seed(split, layout_offset + seed + episode))`.
4. The `result` dict has exactly these keys in this order: `env_config`, `mpc_config`, `split`,
   `layout_offset`, `seed`, `layout_seed_start`, `world`, `world_sha256`, `controllers`, `note`.
   - `layout_offset`: the argument; `seed`: the argument;
   - `layout_seed_start`: `layout_seed(split, layout_offset + seed)`;
   - `world`: `str(world) if "mpc" in controllers else None`; `world_sha256`: the variable from item 1;
   - the other four values are computed as now.

`run_episode`, `Controller`, `evaluate_world` and the two plots are not touched.

`dreamnav/cli.py::_main`:

- after the `evaluation.add_argument("--split", ...)` line add
  `evaluation.add_argument("--layout-offset", type=int, default=0)`;
- the `evaluate(...)` call in the `args.command == "evaluate"` branch gains `args.layout_offset` as a
  tenth positional argument, after `args.split`.

`demo`, `smoke_run` and every other subcommand are not touched.

### Tests (literal; Claude commits these red)

```python
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

import dreamnav.cli as cli
import dreamnav.evaluate as ev
from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.evaluate import evaluate

WORLD = Path(__file__).parents[1] / "runs/world/world.pt"
CFG = EnvConfig(max_steps=40)
FREE = ("latency_mean_ms", "latency_p95_ms", "deadline_miss_fraction")


def rows(directory):
    with (Path(directory) / "episodes.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def fixed(directory):
    return [{key: value for key, value in row.items() if key not in FREE} for row in rows(directory)]


def fly(output, seed, offset):
    return evaluate(CFG, output, ["mpc"], WORLD, None, MPCConfig(), episodes=2, seed=seed, layout_offset=offset)


def test_offset_moves_the_courses_and_not_the_planner_seed(tmp_path, monkeypatch):
    planner_seeds, planner = [], ev.CEMPlanner

    def spy(model, env_config, config=None, seed=0):
        planner_seeds.append(seed)
        return planner(model, env_config, config, seed)

    monkeypatch.setattr(ev, "CEMPlanner", spy)
    a = fly(tmp_path / "a", 0, 600_007)
    fly(tmp_path / "b", 1, 600_006)
    fly(tmp_path / "c", 0, 600_007)
    assert [row["layout_id"] for row in rows(tmp_path / "a")] == ["2600007", "2600008"]
    assert [row["layout_id"] for row in rows(tmp_path / "b")] == ["2600007", "2600008"]
    assert fixed(tmp_path / "a") == fixed(tmp_path / "c")
    assert planner_seeds == [0, 1, 0]
    assert [row["return"] for row in rows(tmp_path / "a")] != [row["return"] for row in rows(tmp_path / "b")]
    assert list(a) == ["env_config", "mpc_config", "split", "layout_offset", "seed", "layout_seed_start",
                       "world", "world_sha256", "controllers", "note"]
    assert (a["layout_offset"], a["seed"], a["layout_seed_start"]) == (600_007, 0, 2_600_007)
    assert a["world"] == str(WORLD)
    assert a["world_sha256"] == hashlib.sha256(WORLD.read_bytes()).hexdigest()
    assert json.loads((tmp_path / "a/summary.json").read_text()) == a


def test_default_offset_keeps_the_old_course_rule(tmp_path):
    a = evaluate(CFG, tmp_path / "a", ["guided"], WORLD, episodes=2, seed=3, split="val")
    assert [row["layout_id"] for row in rows(tmp_path / "a")] == ["1000003", "1000004"]
    assert (a["layout_offset"], a["seed"], a["layout_seed_start"]) == (0, 3, 1_000_003)
    assert a["world"] is None and a["world_sha256"] is None
    b = evaluate(CFG, tmp_path / "b", ["guided"], episodes=2, seed=3, split="val", layout_offset=10)
    assert [row["layout_id"] for row in rows(tmp_path / "b")] == ["1000013", "1000014"]
    assert (b["layout_offset"], b["seed"], b["layout_seed_start"]) == (10, 3, 1_000_013)


@pytest.mark.parametrize("seed, offset", [(0, 999_999), (1, 999_998), (0, -1)])
def test_out_of_range_course_fails_before_any_flight(tmp_path, monkeypatch, seed, offset):
    def flown(*args, **kwargs):
        raise AssertionError("the range check did not come first")
    monkeypatch.setattr(ev, "run_episode", flown)
    monkeypatch.setattr(ev, "Controller", flown)
    with pytest.raises(ValueError):
        evaluate(CFG, tmp_path / "a", ["guided"], episodes=2, seed=seed, layout_offset=offset)


def test_cli_passes_offset_and_seed_separately(tmp_path, monkeypatch):
    seen = {}

    def fake(config, output, controllers, world=None, ppo=None, mpc_config=None, episodes=30, seed=0,
             split="test", layout_offset=0):
        seen.update(episodes=episodes, seed=seed, split=split, layout_offset=layout_offset)
        return {}

    monkeypatch.setattr(ev, "evaluate", fake)
    base = ["dreamnav", "evaluate", "--controllers", "guided", "--output", str(tmp_path),
            "--episodes", "4", "--seed", "7", "--split", "val"]
    monkeypatch.setattr(sys, "argv", base + ["--layout-offset", "600000"])
    cli._main()
    assert seen == {"episodes": 4, "seed": 7, "split": "val", "layout_offset": 600_000}
    monkeypatch.setattr(sys, "argv", base)
    cli._main()
    assert seen == {"episodes": 4, "seed": 7, "split": "val", "layout_offset": 0}
```

### Acceptance

1. Red first (every test fails on `e7d9b0f` code for the stated reason, not an import error), then suite green.
2. Diff touches only `dreamnav/evaluate.py` and `dreamnav/cli.py`.
3. G2: `$PY -m dreamnav evaluate --controllers mpc --world runs/world/world.pt --episodes 10 --output /tmp/nav-g2`
   then `compare_nav_episodes.py ~/dreamnav-golden/p03/default-10ep/episodes.csv /tmp/nav-g2/episodes.csv` exits 0.
4. G2 known-bad, through the CLI: 2 episodes with `--seed 0 --layout-offset 600000` and with
   `--seed 1 --layout-offset 599999` (outputs under `/tmp`). `cut -d, -f2` of the two files is identical
   and the comparator exits non-zero.
5. Known-bad (scratch copy), each must turn a test red: `Controller` given `seed + layout_offset`;
   `Controller` given `layout_offset` alone; the two range checks moved below the controller loop; `seed` dropped from the `run_episode` index; both range checks removed; the second range check
   without `seed`; `layout_seed_start` without `layout_offset`; `world_sha256` of `str(world).encode()`;
   `world` recorded when `mpc` is not a controller; CLI passing `args.layout_offset` before `args.split`.
6. Live smoke for this task (spec §8.1): `--layout-offset 600000 --episodes 2 --controllers mpc` with
   `runs/world-matrix/base/seed0/world.pt` on `sparse` and on `challenge`, `/tmp` output: `layout_id`
   2600000 and 2600001; `summary.json` shows offset 600000, seed 0, the world path and a 64-hex digest
   equal to `sha256sum` of the file.
7. `git status --porcelain -- runs data` is empty.

Commits: `Add failing layout-offset tests`, `Add evaluate layout offset and checkpoint identity`.

## T2 — `pilot_eval.py --offset`

Files: `scripts/pilot_eval.py`. Tests (Claude): `tests/test_pilot_eval_offset.py`.

### Interfaces

In `scripts/pilot_eval.py::main`:

- add `parser.add_argument("--offset", type=int, default=0)` after the `--split` argument;
- `result` starts as `{"layouts": args.layouts, "split": args.split, "offset": args.offset}`;
- the layout id becomes `seed = layout_seed(args.split, args.offset + index)`: the offset goes inside
  the `layout_seed` call (so its range check applies), never added to its result. The same `seed`
  variable keeps feeding both `run(env, seed, ...)` and `challenge_layout(seed)`.

Nothing else changes.

### Test (literal)

```python
import importlib.util
import json
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("pilot_eval", Path(__file__).parents[1] / "scripts/pilot_eval.py")
pe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pe)


def run(tmp_path, monkeypatch, *extra):
    resets, kinds = [], []
    reset, layout = pe.DreamNavEnv.reset, pe.challenge_layout

    def spy_reset(self, *args, **kwargs):
        resets.append(kwargs["seed"])
        return reset(self, *args, **kwargs)

    def spy_layout(layout_id):
        kinds.append(layout_id)
        return layout(layout_id)

    monkeypatch.setattr(pe.DreamNavEnv, "reset", spy_reset)
    monkeypatch.setattr(pe, "challenge_layout", spy_layout)
    output = tmp_path / "pilot.json"
    monkeypatch.setattr(sys, "argv", ["pilot_eval.py", "--output", str(output), *extra])
    pe.main()
    return resets, kinds, json.loads(output.read_text())


def test_offset_shifts_every_layout(tmp_path, monkeypatch):
    resets, kinds, result = run(tmp_path, monkeypatch, "--layouts", "2", "--split", "test", "--offset", "600000")
    assert resets == [2_600_000, 2_600_001, 2_600_000, 2_600_001]
    assert kinds == resets
    assert (result["layouts"], result["split"], result["offset"]) == (2, "test", 600_000)
    assert result["astar"]["success"] + result["astar"]["collision"] + result["astar"]["timeout"] == 2


def test_default_offset_is_zero(tmp_path, monkeypatch):
    resets, kinds, result = run(tmp_path, monkeypatch, "--layouts", "1")
    assert resets == [1_000_000, 1_000_000] and kinds == resets
    assert (result["split"], result["offset"]) == ("val", 0)


def test_offset_is_range_checked(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        run(tmp_path, monkeypatch, "--layouts", "1", "--split", "val", "--offset", "1000000")
```

### Acceptance

1. Red first, then suite green. The file takes a few seconds (six short real challenge flights).
2. Diff touches only `scripts/pilot_eval.py`.
3. Known-bad (scratch copy), each must turn a test red: `--offset` parsed but not added to the index;
   `layout_seed(args.split, index) + args.offset` (bypasses the range check);
   `challenge_layout(layout_seed(args.split, index))` (leg kinds read from the un-offset course);
   `offset` left out of `result`.

Commits: `Add failing pilot offset tests`, `Add pilot evaluation offset`.

## T3 — `scripts/nav_matrix.py` part 1: statistics, tree, guards

Files: `scripts/nav_matrix.py` (new). Tests (Claude): `tests/test_nav_matrix.py` (new; T4 and T6 append to it).

### Interfaces

Imports allowed: `argparse`, `csv`, `hashlib`, `json`, `sys`, `pathlib.Path`, `numpy as np`. No scipy.

```python
CONFIGS = ("base", "base-half", "challenge", "challenge-half", "mixed")
SEEDS = (0, 1, 2)
SCENARIOS = ("sparse", "challenge")
LAYOUT_OFFSET = 500_000
LAYOUT_START = 2_500_000
MPC_DEFAULTS = {"horizon": 10, "candidates": 128, "elites": 16, "iterations": 4,
                "discount": 0.99, "min_std": 0.08, "risk_threshold": 0.85}
Z = 1.959963984540054


class GuardError(ValueError):
    pass


def wilson(successes, n):
    """95% Wilson score interval as (low, high) floats."""


def bootstrap_interval(d):
    """95% percentile course bootstrap of the mean of d, as (low, high) floats."""


def spearman(x, y):
    """Pearson correlation of average ranks, or None if x or y is constant."""


def expected_cells():
    """The 34 cells as dicts {"config", "seed", "scenario", "rel", "controllers"}."""


def checkpoint_path(repo, config, seed):
def check_tree(root, repo, episodes):
def load(root, repo, episodes):
```

Rules:

- `wilson`: with `p = successes / n`, `z = Z`: `centre = (p + z*z/(2*n)) / (1 + z*z/n)`,
  `half = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)`; return `(max(0.0, centre - half), min(1.0, centre + half))`.
- `bootstrap_interval`: `d = np.asarray(d, dtype=float)`, `n = len(d)`,
  `idx = np.random.default_rng(0).integers(0, n, size=(10000, n))`,
  `low, high = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])`, return `(float(low), float(high))`.
  A new generator on every call.
- `spearman`: average ranks (tied values share the mean of the ranks they occupy), then Pearson. If
  either input has all values equal, return `None`. The result is a Python `float`. The result must
  not depend on the order of the pairs.
- `expected_cells`: for `config` in `CONFIGS`, `seed` in `SEEDS`, `scenario` in `SCENARIOS`:
  `rel = f"{config}/seed{seed}/{scenario}"`, `controllers = ("mpc",)`. Then `config = "shipped"`,
  `seed = 0`, `rel = f"shipped/{scenario}"`, `controllers = ("mpc",)`. Then `config = "reference"`,
  `seed = 0`, `rel = f"reference/{scenario}"`, `controllers = ("guided", "ppo")`.
- `checkpoint_path`: `Path(repo) / "runs/world/world.pt"` for `"shipped"`, else
  `Path(repo) / f"runs/world-matrix/{config}/seed{seed}/world.pt"`.
- `check_tree` and `load` both begin with `root = Path(root)` and `repo = Path(repo)`: callers pass
  either `str` or `Path`.
- `check_tree` raises `GuardError` (message names the cell and the rule) unless all of these hold:
  1. The set of directories `p.parent.relative_to(root).as_posix()` over `root.rglob("summary.json")`,
     leaving out any whose path **relative to `root`** has a component that starts with `_` (components
     of `root` itself are never tested), equals the 34 `rel` values exactly (a missing cell and an
     extra cell both fail).
  2. For each cell's `summary.json`: `split == "test"`, `layout_offset == LAYOUT_OFFSET`, `seed == 0`,
     `layout_seed_start == LAYOUT_START`, `env_config["scenario"] ==` the cell's scenario,
     `env_config["max_steps"] == 600`, `env_config["waypoints"] == 3`, `mpc_config == MPC_DEFAULTS`,
     `set(controllers) ==` the cell's controller set, and `controllers[name]["episodes"] == episodes`
     for each name.
  3. For each cell's `episodes.csv` (read with `open(path, newline="")` and `csv.DictReader`): the set of
     `controller` values equals the cell's controller set, and for each controller the `layout_id`
     column, in file order and as integers, equals `list(range(LAYOUT_START, LAYOUT_START + episodes))`.
  4. For each MPC cell: `world_sha256 == hashlib.sha256(checkpoint_path(repo, config, seed).read_bytes()).hexdigest()`.
     For each reference cell: `world_sha256 is None`.
  5. Within each scenario the 16 MPC `world_sha256` values are distinct.
- `load` calls `check_tree`, then returns a dict keyed `(config, seed, scenario, controller)` (36 keys;
  reference cells give two) whose values are the rows as dicts with `layout_id`, `waypoints_reached`,
  `fallbacks` as `int`; `success`, `collision`, `timeout` as `bool` (`== "True"`); `path_length_m`,
  `duration_s`, `return`, `latency_mean_ms`, `latency_p95_ms`, `deadline_miss_fraction` as `float`.
  The `controller` and `training_transitions` columns are not kept in the row dicts. The booleans must
  be real `bool` values: the CSV string `"False"` is truthy and must never be stored.

### Tests (literal)

```python
import csv
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("nav_matrix", Path(__file__).parents[1] / "scripts/nav_matrix.py")
nm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nm)

N = 6
FIELDS = ["controller", "layout_id", "success", "collision", "timeout", "waypoints_reached", "path_length_m",
          "duration_s", "return", "latency_mean_ms", "latency_p95_ms", "deadline_miss_fraction", "fallbacks",
          "training_transitions"]
CHECKPOINTS = [(config, seed) for config in nm.CONFIGS for seed in nm.SEEDS] + [("shipped", 0)]


def write_rows(directory, rows):
    with (directory / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(directory):
    with (directory / "episodes.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_cell(root, repo, cell, waypoints=lambda cell, name, k: 3):
    # waypoints(cell, controller, k): 3 is a success; lower is a collision on even k, a timeout on odd k.
    directory = root / cell["rel"]
    directory.mkdir(parents=True)
    rows = [{"controller": name, "layout_id": nm.LAYOUT_START + k, "success": waypoints(cell, name, k) == 3,
             "collision": waypoints(cell, name, k) < 3 and k % 2 == 0,
             "timeout": waypoints(cell, name, k) < 3 and k % 2 == 1,
             "waypoints_reached": waypoints(cell, name, k), "path_length_m": 7.0, "duration_s": 9.0,
             "return": 1.5, "latency_mean_ms": 12.0, "latency_p95_ms": 15.0, "deadline_miss_fraction": 0.0,
             "fallbacks": 0, "training_transitions": 200000 if name == "mpc" else ""}
            for name in cell["controllers"] for k in range(N)]
    write_rows(directory, rows)
    mpc = cell["controllers"] == ("mpc",)
    world = nm.checkpoint_path(repo, cell["config"], cell["seed"]) if mpc else None
    summary = {"env_config": {"scenario": cell["scenario"], "max_steps": 600, "waypoints": 3},
               "mpc_config": dict(nm.MPC_DEFAULTS), "split": "test", "layout_offset": 500000, "seed": 0,
               "layout_seed_start": 2500000, "world": str(world) if mpc else None,
               "world_sha256": hashlib.sha256(world.read_bytes()).hexdigest() if mpc else None,
               "controllers": {name: {"episodes": N} for name in cell["controllers"]}}
    (directory / "summary.json").write_text(json.dumps(summary))


def build(tmp_path, waypoints=lambda cell, name, k: 3):
    repo = tmp_path / "repo"
    root = repo / "runs/navigation"
    for config, seed in CHECKPOINTS:
        path = nm.checkpoint_path(repo, config, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"{config}{seed}".encode())
    for cell in nm.expected_cells():
        write_cell(root, repo, cell, waypoints)
    return root, repo


def edit_summary(root, rel, change):
    path = root / rel / "summary.json"
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def edit_rows(root, rel, change):
    write_rows(root / rel, change(read_rows(root / rel)))


def test_wilson_matches_hand_values():
    assert nm.wilson(50, 100) == pytest.approx((0.40383, 0.59617), abs=1e-5)
    assert nm.wilson(15, 100) == pytest.approx((0.09306, 0.23284), abs=1e-5)
    assert nm.wilson(0, 100) == pytest.approx((0.0, 0.036993), abs=1e-5)
    assert nm.wilson(100, 100) == pytest.approx((0.963007, 1.0), abs=1e-5)


def test_bootstrap_is_the_spec_formula():
    d = np.linspace(-1, 2, 100) ** 3
    idx = np.random.default_rng(0).integers(0, 100, size=(10000, 100))
    expected = tuple(np.percentile(d[idx].mean(axis=1), [2.5, 97.5]))
    assert nm.bootstrap_interval(d) == expected
    assert nm.bootstrap_interval(d) == expected          # a fresh generator on every call
    assert nm.bootstrap_interval(np.full(100, .25)) == (.25, .25)
    assert all(type(value) is float for value in nm.bootstrap_interval(d))


def test_bootstrap_needs_four_discordant_courses():
    # P(no discordant course in a resample) is 0.97**100 = 0.048 for three and 0.96**100 = 0.017 for four.
    assert nm.bootstrap_interval(np.r_[np.ones(3), np.zeros(97)])[0] == 0
    assert nm.bootstrap_interval(np.r_[np.ones(4), np.zeros(96)])[0] > 0


def test_spearman_uses_average_ranks():
    assert nm.spearman([1, 2, 3, 4], [10, 20, 30, 400]) == pytest.approx(1.0)
    assert nm.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # ranks [1, 2.5, 2.5, 4] against [1, 3, 2, 4]: 4.5 / sqrt(4.5 * 5)
    assert nm.spearman([1, 2, 2, 4], [1, 3, 2, 4]) == pytest.approx(0.948683, abs=1e-6)
    assert nm.spearman([2, 1, 4, 2], [2, 1, 4, 3]) == pytest.approx(0.948683, abs=1e-6)   # same pairs, reordered
    assert nm.spearman([1, 1, 1], [1, 2, 3]) is None
    assert nm.spearman([1, 2, 3], [5, 5, 5]) is None


def test_expected_cells():
    cells = nm.expected_cells()
    assert len(cells) == 34 and len({cell["rel"] for cell in cells}) == 34
    assert cells[0] == {"config": "base", "seed": 0, "scenario": "sparse", "rel": "base/seed0/sparse",
                        "controllers": ("mpc",)}
    assert {"config": "shipped", "seed": 0, "scenario": "challenge", "rel": "shipped/challenge",
            "controllers": ("mpc",)} in cells
    assert cells[-1] == {"config": "reference", "seed": 0, "scenario": "challenge",
                         "rel": "reference/challenge", "controllers": ("guided", "ppo")}


def test_good_tree_loads(tmp_path):
    root, repo = build(tmp_path)
    shutil.copytree(root / "base/seed0/sparse", root / "_latency/sparse")       # skipped by the walker
    (root / "base/seed0/sparse/trajectories.npz").write_bytes(b"x")
    (root / "pilot.json").write_text("{}")
    data = nm.load(str(root), str(repo), N)
    assert len(data) == 36
    row = data[("reference", 0, "challenge", "ppo")][5]
    expected = {"layout_id": 2_500_005, "success": True, "collision": False, "timeout": False,
                "waypoints_reached": 3, "fallbacks": 0, "path_length_m": 7.0, "duration_s": 9.0, "return": 1.5,
                "latency_mean_ms": 12.0, "latency_p95_ms": 15.0, "deadline_miss_fraction": 0.0}
    assert row == expected
    assert all(type(row[key]) is type(value) for key, value in expected.items())


def shift(rows):
    return [dict(row, layout_id=int(row["layout_id"]) - 500_000) for row in rows]


def swap_digests(root, a, b):
    digests = {rel: json.loads((root / rel / "summary.json").read_text())["world_sha256"] for rel in (a, b)}
    edit_summary(root, a, lambda s: s.update(world_sha256=digests[b]))
    edit_summary(root, b, lambda s: s.update(world_sha256=digests[a]))


def same_checkpoint(root, repo):
    path = nm.checkpoint_path(repo, "base", 1)
    path.write_bytes(nm.checkpoint_path(repo, "base", 0).read_bytes())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for scenario in nm.SCENARIOS:
        edit_summary(root, f"base/seed1/{scenario}", lambda s: s.update(world_sha256=digest))


CELL = "base/seed0/sparse"
BREAKS = {
    "G1 offset 0": lambda root, repo: edit_rows(root, CELL, shift),
    "G1 missing row": lambda root, repo: edit_rows(root, CELL, lambda rows: rows[:-1]),
    "G1 duplicated id": lambda root, repo: edit_rows(
        root, CELL, lambda rows: rows[:-1] + [dict(rows[-1], layout_id=rows[0]["layout_id"])]),
    "G1 permuted": lambda root, repo: edit_rows(root, CELL, lambda rows: [rows[1], rows[0]] + rows[2:]),
    "G1 second controller short": lambda root, repo: edit_rows(root, "reference/challenge", lambda rows: rows[:-1]),
    "G4 missing cell": lambda root, repo: shutil.rmtree(root / "mixed/seed2/challenge"),
    "G4 extra cell": lambda root, repo: shutil.copytree(root / "shipped/sparse", root / "extra/sparse"),
    "G4 horizon": lambda root, repo: edit_summary(root, CELL, lambda s: s["mpc_config"].update(horizon=12)),
    "G4 scenario": lambda root, repo: edit_summary(root, CELL, lambda s: s["env_config"].update(scenario="challenge")),
    "G4 split": lambda root, repo: edit_summary(root, CELL, lambda s: s.update(split="val")),
    "G4 offset": lambda root, repo: edit_summary(root, CELL, lambda s: s.update(layout_offset=0)),
    "G4 seed": lambda root, repo: edit_summary(root, CELL, lambda s: s.update(seed=1)),
    "G4 start": lambda root, repo: edit_summary(root, CELL, lambda s: s.update(layout_seed_start=2_000_000)),
    "G4 max_steps": lambda root, repo: edit_summary(root, CELL, lambda s: s["env_config"].update(max_steps=300)),
    "G4 waypoints": lambda root, repo: edit_summary(root, CELL, lambda s: s["env_config"].update(waypoints=2)),
    "G4 episode count": lambda root, repo: edit_summary(root, CELL, lambda s: s["controllers"]["mpc"].update(episodes=N + 1)),
    "G4 summary controllers": lambda root, repo: edit_summary(root, "reference/sparse", lambda s: s["controllers"].pop("ppo")),
    "G4 csv controllers": lambda root, repo: edit_rows(
        root, "reference/sparse", lambda rows: [dict(row, controller="hover") if row["controller"] == "guided" else row for row in rows]),
    "G4 swapped digests": lambda root, repo: swap_digests(root, "base/seed0/sparse", "base/seed1/sparse"),
    "G4 digest of another config": lambda root, repo: swap_digests(root, "mixed/seed0/challenge", "shipped/challenge"),
    "G4 identical checkpoints": same_checkpoint,
    "G4 reference with a digest": lambda root, repo: edit_summary(root, "reference/sparse", lambda s: s.update(world_sha256="0" * 64)),
}


@pytest.mark.parametrize("name", list(BREAKS))
def test_guards_reject_known_bad_trees(tmp_path, name):
    root, repo = build(tmp_path)
    nm.check_tree(root, repo, N)
    BREAKS[name](root, repo)
    with pytest.raises(nm.GuardError):
        nm.check_tree(root, repo, N)


def test_guards_reject_the_wrong_episode_count(tmp_path):
    root, repo = build(tmp_path)
    with pytest.raises(nm.GuardError):
        nm.check_tree(root, repo, N - 1)
```

### Acceptance

1. Red first, then suite green.
2. Diff adds only `scripts/nav_matrix.py`.
3. Known-bad (scratch copy), each must turn a test red: argsort ranks without tie averaging in
   `spearman`; `spearman` returning `nan` for constant input; a module-level generator reused across
   `bootstrap_interval` calls; percentiles `[5, 95]`; `wilson` without the `z*z/(4*n*n)` term; each of
   the five `check_tree` rules removed in turn; rule 3 comparing sorted ids; the `_` filter removed;
   `load` keeping `success`, `collision`, `timeout` as CSV strings; `load` without `root = Path(root)`.

Commits: `Add failing navigation-matrix guard tests`, `Add navigation-matrix statistics and guards`.

## T4 — `scripts/nav_matrix.py` part 2: statistics, predictions, `matrix.json`

Files: `scripts/nav_matrix.py`. Tests (Claude): appended to `tests/test_nav_matrix.py`.

### Interfaces

```python
OUTCOMES = ("success", "waypoints")
SKILL_TEST = {"sparse": "base", "challenge": "challenge"}
PAIRS = (("challenge", "base"), ("mixed", "base"), ("challenge", "shipped"), ("mixed", "shipped"),
         ("base-half", "base"), ("challenge-half", "challenge"))
P7_CONFIGS = ("base", "challenge", "mixed", "shipped")


def cell_stats(rows):
def course_scores(rows_by_seed, outcome):
def difference(a, b):
def predictions(scores, points, failures, ppo_challenge_success):
def main(root, output, episodes=100, repo=".", phase02="docs/phases/02-world-model-training/matrix.json"):
```

Rules:

- `cell_stats(rows)` (typed rows of one cell and controller, `n = len(rows)`) returns a dict with exactly:
  `episodes`; `success_rate`, `success_low`, `success_high`; `collision_rate`, `collision_low`,
  `collision_high`; `timeout_rate`, `timeout_low`, `timeout_high` (each rate is count / n, each interval
  `wilson(count, n)`); `mean_waypoints`; `mean_fallbacks`; `fallback_episode_fraction` (share of rows
  with `fallbacks > 0`); `mean_duration_success_s` and `mean_path_length_success_m` (over rows with
  `success`, `None` if there are none). All numbers are Python `float` or `int`.
- `course_scores(rows_by_seed, outcome)`: `rows_by_seed` is a list of row lists (one per seed). For each
  row list build `{layout_id: value}` with value `1.0 if success else 0.0` for `"success"` and
  `float(waypoints_reached)` for `"waypoints"`. Return a `float` array over the sorted layout ids of the
  first list, each entry the mean over seeds **looked up by `layout_id`**, never by row position.
- `difference(a, b)`: `d = a - b`; returns `{"estimate": float(d.mean()), "low": ..., "high": ...}` with
  `low, high = bootstrap_interval(d)`.
- `predictions(scores, points, failures, ppo_challenge_success)`:
  - `scores[(config, scenario, outcome)]` is a `course_scores` array;
  - `points[scenario]` is a list of dicts with `skill` and `mean_waypoints` (16 per scenario);
  - `failures[config]` is `{"failures": int, "collisions": int}` on challenge courses, seeds pooled;
  - returns a dict with exactly the keys `P1a, P1b, P2a, P2b, P3, P4, P5a, P5b, P6_sparse, P6_challenge,
    P7, P8`, each `{"verdict": "pass" | "fail" | "not evaluable", "detail": ...}`.
  - "a" reads outcome `success`, "b" reads `waypoints`. With `D(x, y, scenario, outcome) =
    difference(scores[(x, scenario, outcome)], scores[(y, scenario, outcome)])`:

    | ID | Reads | `fail` when | `detail` |
    |---|---|---|---|
    | P1a, P1b | `D("challenge", "base", "challenge", outcome)` | `low <= 0` | that dict |
    | P2a, P2b | `D("mixed", "base", "challenge", outcome)` | `low <= 0` | that dict |
    | P3 | `D("mixed", "base", "sparse", "success")` | `low < -0.10` | that dict |
    | P4 | `D("challenge", "base", "sparse", "success")` | `high >= 0` | that dict |
    | P5a, P5b | `D("challenge", "shipped", "challenge", outcome)` and `D("mixed", "shipped", "challenge", outcome)` | either `low <= 0` | `{"challenge": dict, "mixed": dict}` |
    | P6_sparse, P6_challenge | `r = spearman([p["skill"] ...], [p["mean_waypoints"] ...])` over `points[scenario]` | `r < 0.5`; `"not evaluable"` when `r is None` | `{"spearman": r, "n": len(points[scenario])}` |
    | P7 | for each config in `P7_CONFIGS`: evaluable when `failures >= 10` | any evaluable config has `2 * collisions < failures`; `"not evaluable"` when no config is evaluable | `{config: {"failures", "collisions", "evaluable"}}` |
    | P8 | `ppo_challenge_success` | `>= 0.10` | `{"success_rate": value}` |

    Every other case is `"pass"`.
- `main` begins with `root = Path(root)`, `output = Path(output)`, `repo = Path(repo)`,
  `phase02 = Path(phase02)`: the command line passes `str`. Then:
  1. `data = load(root, repo, episodes)`.
  2. `root / "pilot.json"` must exist with `offset == LAYOUT_OFFSET`, `split == "test"`,
     `layouts == episodes`; otherwise `GuardError`.
  3. Read `phase02` and index `cells` by `(config, seed, test, horizon)`.
  4. Build and write `output / "matrix.json"` (`json.dump(..., indent=2, allow_nan=False)`), and return
     the same dict, with exactly these keys (T6 adds one more key, `legs`, and more `correlations`
     rows; nothing else is ever added):
     - `episodes`: `episodes`.
     - `cells`: one dict per key of `data`, in `expected_cells()` order then controller order:
       `{"config", "seed", "scenario", "controller", **cell_stats(rows)}`.
     - `configs`: for each scenario in `SCENARIOS`, each outcome in `OUTCOMES`, each name in
       `CONFIGS + ("shipped", "guided", "ppo")`:
       `{"config", "scenario", "outcome", "value", "low", "high", "seed_min", "seed_max", "seeds"}` where
       the row lists are the three matrix seeds, or the single shipped cell, or the `reference` cell's
       rows for that controller; `s = course_scores(row lists, outcome)`; `value = float(s.mean())`;
       `low, high = bootstrap_interval(s)` (the course bootstrap of the per-course scores, never a Wilson
       interval on pooled episodes); `seed_min` / `seed_max` are the smallest and largest single-seed
       means; `seeds` is the number of row lists. The same `s` arrays, keyed
       `(config, scenario, outcome)`, are the `scores` passed to `predictions`.
     - `differences`: for each scenario, outcome and `(a, b)` in `PAIRS`:
       `{"a", "b", "scenario", "outcome", **difference(scores_a, scores_b)}`.
     - `skill`: for each scenario and each of the 16 checkpoints (`CONFIGS` × `SEEDS`, then
       `("shipped", 0)`): `{"scenario", "config", "seed", "skill", "mean_waypoints", "success_rate"}` with
       `skill` taken from the phase 02 cell `(config, seed, SKILL_TEST[scenario], 10)`.
     - `correlations`: for each scenario `{"scenario", "group": "all", "n": 16, "spearman": r}` (the same
       `r` as P6; `None` allowed).
     - `pilot`: `{"layouts", "success", "collision", "timeout", "success_rate", "success_low",
       "success_high", "legs"}` from `pilot.json["astar"]` (`success_rate = success / layouts`, Wilson interval).
     - `latency`: for each scenario with a `root / "_latency" / scenario / "episodes.csv"`:
       `{"scenario", "episodes", "latency_mean_ms", "latency_p95_ms", "deadline_miss_fraction"}` (mean of
       the first, maximum of the second, mean of the third over rows); an empty list when none exists.
     - `predictions`: `predictions(...)` with `points` from `skill`, `failures` pooled over the seeds of
       each `P7_CONFIGS` config on challenge (`failures` = rows without `success`, `collisions` = those
       with `collision`; a timeout is a failure that is not a collision), and `ppo_challenge_success` =
       the success rate of the rows keyed `("reference", 0, "challenge", "ppo")` — the `ppo` controller,
       the challenge scenario, never `guided` and never sparse.
  5. `if __name__ == "__main__":` parses `--root` (default `runs/navigation`), `--episodes` (int, default
     100), `--output` (default `docs/phases/03-navigation-evaluation`), `--repo` (default `.`),
     `--phase02` (default as in the signature), calls `main`, and prints the `predictions` dict as JSON.

### Tests (literal; appended)

```python
def typed(success, collision, waypoints, fallbacks=0, layout_id=0):
    return {"layout_id": layout_id, "success": success, "collision": collision,
            "timeout": not success and not collision, "waypoints_reached": waypoints, "fallbacks": fallbacks,
            "duration_s": 8.0 if success else 60.0, "path_length_m": 7.0 if success else 2.0}


def test_cell_stats_by_hand():
    rows = [typed(True, False, 3), typed(True, False, 3), typed(True, False, 3, fallbacks=5),
            typed(False, True, 1), typed(False, True, 0, fallbacks=1), typed(False, False, 2)]
    stats = nm.cell_stats(rows)
    assert stats["episodes"] == 6
    assert (stats["success_rate"], stats["collision_rate"], stats["timeout_rate"]) == pytest.approx((1 / 2, 1 / 3, 1 / 6))
    assert (stats["success_low"], stats["success_high"]) == pytest.approx(nm.wilson(3, 6))
    assert (stats["collision_low"], stats["collision_high"]) == pytest.approx(nm.wilson(2, 6))
    assert (stats["timeout_low"], stats["timeout_high"]) == pytest.approx(nm.wilson(1, 6))
    assert stats["mean_waypoints"] == pytest.approx(2.0)
    assert stats["mean_fallbacks"] == pytest.approx(1.0)
    assert stats["fallback_episode_fraction"] == pytest.approx(1 / 3)
    assert (stats["mean_duration_success_s"], stats["mean_path_length_success_m"]) == (8.0, 7.0)
    empty = nm.cell_stats(rows[3:])
    assert empty["mean_duration_success_s"] is None and empty["mean_path_length_success_m"] is None
    assert len(stats) == 15


def test_course_scores_join_on_layout_id():
    wins = {0: (10, 11, 12), 1: (10, 11), 2: (10,)}                # seed -> layouts it wins
    seeds = [[typed(layout in wins[seed], layout not in wins[seed], 3 if layout in wins[seed] else seed,
                    layout_id=layout) for layout in order]
             for seed, order in enumerate([(10, 11, 12, 13), (13, 12, 11, 10), (12, 10, 13, 11)])]
    assert nm.course_scores(seeds, "success") == pytest.approx([1, 2 / 3, 1 / 3, 0])
    assert nm.course_scores(seeds, "waypoints") == pytest.approx([3, 8 / 3, 6 / 3, 3 / 3])
    assert nm.course_scores(seeds[:1], "success") == pytest.approx([1, 1, 1, 0])


def test_difference():
    result = nm.difference(np.full(100, .75), np.full(100, .5))
    assert result == {"estimate": .25, "low": .25, "high": .25}


def few(count):
    return np.r_[np.ones(count), np.zeros(100 - count)]


def table(changes=()):
    scores = {(config, scenario, outcome): np.zeros(100) for config in ("base", "challenge", "mixed", "shipped")
              for scenario in nm.SCENARIOS for outcome in nm.OUTCOMES}
    for config in ("challenge", "mixed"):
        scores[(config, "challenge", "success")] = np.full(100, .5)
        scores[(config, "challenge", "waypoints")] = np.full(100, 2.)
    scores[("base", "sparse", "success")] = np.ones(100)
    scores[("mixed", "sparse", "success")] = np.full(100, .95)
    scores[("challenge", "sparse", "success")] = np.full(100, .5)
    scores.update(dict(changes))
    return scores


def cloud(sign=1, flat=False):
    return [{"skill": i / 100, "mean_waypoints": 1.0 if flat else sign * i / 10} for i in range(16)]


POINTS = {"sparse": cloud(), "challenge": cloud()}
FAILURES = {"base": {"failures": 50, "collisions": 30}, "challenge": {"failures": 40, "collisions": 20},
            "mixed": {"failures": 9, "collisions": 0}, "shipped": {"failures": 100, "collisions": 60}}
INTERVALS = ("P1a", "P1b", "P2a", "P2b", "P3", "P4", "P5a", "P5b")


def verdicts(changes=(), points=POINTS, failures=FAILURES, ppo=0.09):
    result = nm.predictions(table(changes), points, failures, ppo)
    assert set(result) == set(INTERVALS) | {"P6_sparse", "P6_challenge", "P7", "P8"}
    return {key: value["verdict"] for key, value in result.items()}


def failing(**kwargs):
    return {key for key, verdict in verdicts(**kwargs).items() if verdict != "pass"}


def test_predictions_all_pass():
    assert failing() == set()
    detail = nm.predictions(table(), POINTS, FAILURES, 0.09)
    assert detail["P1a"]["detail"] == {"estimate": .5, "low": .5, "high": .5}
    assert set(detail["P5b"]["detail"]) == {"challenge", "mixed"}
    assert detail["P6_sparse"]["detail"] == {"spearman": pytest.approx(1.0), "n": 16}
    assert detail["P7"]["detail"]["mixed"] == {"failures": 9, "collisions": 0, "evaluable": False}
    assert detail["P8"]["detail"] == {"success_rate": 0.09}


@pytest.mark.parametrize("changes, expected", [
    ({("challenge", "challenge", "success"): np.zeros(100)}, {"P1a", "P5a"}),
    ({("challenge", "challenge", "waypoints"): np.zeros(100)}, {"P1b", "P5b"}),
    ({("mixed", "challenge", "success"): few(3)}, {"P2a", "P5a"}),
    ({("mixed", "challenge", "success"): few(4)}, set()),
    ({("mixed", "challenge", "waypoints"): np.zeros(100)}, {"P2b", "P5b"}),
    ({("shipped", "challenge", "success"): np.full(100, .5)}, {"P5a"}),
    ({("shipped", "challenge", "waypoints"): np.full(100, 2.)}, {"P5b"}),
    ({("mixed", "sparse", "success"): np.full(100, .8)}, {"P3"}),
    ({("mixed", "sparse", "success"): np.ones(100)}, set()),
    ({("mixed", "sparse", "success"): np.full(100, .89)}, {"P3"}),
    ({("mixed", "sparse", "success"): np.full(100, .91)}, set()),
    ({("challenge", "sparse", "success"): np.ones(100)}, {"P4"}),
    ({("base", "challenge", "success"): np.full(100, .5), ("base", "sparse", "success"): np.full(100, .5)},
     {"P1a", "P2a", "P4"}),
])
def test_interval_predictions(changes, expected):
    assert failing(changes=changes) == expected


def test_p6():
    assert verdicts(points={"sparse": cloud(-1), "challenge": cloud()})["P6_sparse"] == "fail"
    assert verdicts(points={"sparse": cloud(-1), "challenge": cloud()})["P6_challenge"] == "pass"
    assert verdicts(points={"sparse": cloud(), "challenge": cloud(flat=True)})["P6_challenge"] == "not evaluable"
    # Four points: ranks [3, 1, 2, 4] give 1 - 6*6/60 = 0.4, ranks [2, 1, 4, 3] give 1 - 6*4/60 = 0.6.
    def four(waypoints):
        return [{"skill": s, "mean_waypoints": w} for s, w in zip([1, 2, 3, 4], waypoints)]
    assert nm.spearman([1, 2, 3, 4], [3, 1, 2, 4]) == pytest.approx(0.4)
    assert nm.spearman([1, 2, 3, 4], [2, 1, 4, 3]) == pytest.approx(0.6)
    assert verdicts(points={"sparse": four([3, 1, 2, 4]), "challenge": cloud()})["P6_sparse"] == "fail"
    assert verdicts(points={"sparse": four([2, 1, 4, 3]), "challenge": cloud()})["P6_sparse"] == "pass"


@pytest.mark.parametrize("change, expected", [
    ({}, "pass"),                                                           # challenge sits exactly on half
    ({"base": {"failures": 50, "collisions": 24}}, "fail"),
    ({"mixed": {"failures": 10, "collisions": 4}}, "fail"),                 # ten failures are evaluable
    ({"mixed": {"failures": 9, "collisions": 0}}, "pass"),
    ({name: {"failures": 9, "collisions": 0} for name in ("base", "challenge", "mixed", "shipped")}, "not evaluable"),
])
def test_p7(change, expected):
    assert verdicts(failures={**FAILURES, **change})["P7"] == expected


def test_p8():
    assert verdicts(ppo=0.09)["P8"] == "pass"
    assert verdicts(ppo=0.10)["P8"] == "fail"


def total(cell):
    index = CHECKPOINTS.index((cell["config"], cell["seed"]))
    return index + 1 if cell["scenario"] == "sparse" else 16 - index


def by_checkpoint(cell, name, k):
    # Waypoints summed over the six courses are 1..16 over the checkpoints on sparse, 16..1 on challenge.
    if name == "guided":
        return 3
    if name == "ppo":                                   # all six sparse courses, one challenge course
        return 3 if cell["scenario"] == "sparse" or k == 0 else 0
    return min(3, max(0, total(cell) - 3 * k))


def write_inputs(tmp_path, root):
    cells = [{"config": config, "seed": seed, "test": test, "horizon": horizon,
              "skill": ((index if test == "base" else -index) / 100) if horizon == 10 else .5}
             for index, (config, seed) in enumerate(CHECKPOINTS) for test in ("base", "challenge")
             for horizon in (1, 5, 10, 20)]
    phase02 = tmp_path / "phase02.json"
    phase02.write_text(json.dumps({"cells": cells}))
    legs = {kind: {"completed": 1, "attempted": 2, "completion": .5} for kind in ("gate", "blocker", "open")}
    pilot = {"layouts": N, "split": "test", "offset": 500000,
             "guided": {"success": 1, "collision": 0, "timeout": 5, "completion": 1 / 6, "legs": legs},
             "astar": {"success": 5, "collision": 1, "timeout": 0, "completion": 5 / 6, "legs": legs}}
    (root / "pilot.json").write_text(json.dumps(pilot))
    return phase02


def test_main_writes_the_matrix(tmp_path):
    root, repo = build(tmp_path, by_checkpoint)
    shutil.copytree(root / "base/seed0/sparse", root / "_latency/sparse")
    phase02 = write_inputs(tmp_path, root)
    output = tmp_path / "out"
    output.mkdir()
    matrix = nm.main(str(root), str(output), N, str(repo), str(phase02))
    assert json.loads((output / "matrix.json").read_text()) == matrix
    assert {"episodes", "cells", "configs", "differences", "skill", "correlations", "pilot", "latency",
            "predictions"} <= set(matrix) <= {"episodes", "cells", "configs", "differences", "skill",
                                              "correlations", "pilot", "latency", "predictions", "legs"}
    assert matrix["episodes"] == N
    assert (len(matrix["cells"]), len(matrix["configs"]), len(matrix["differences"]), len(matrix["skill"])) == (36, 32, 24, 32)

    def one(rows, **where):
        found = [row for row in rows if all(row[key] == value for key, value in where.items())]
        assert len(found) == 1
        return found[0]

    cell = one(matrix["cells"], config="shipped", scenario="challenge", controller="mpc")
    assert (cell["success_rate"], cell["collision_rate"], cell["mean_waypoints"]) == pytest.approx((0, 1 / 2, 1 / 6))
    assert cell["timeout_rate"] == pytest.approx(1 / 2)
    assert one(matrix["cells"], config="reference", scenario="sparse", controller="ppo")["success_rate"] == 1
    assert one(matrix["cells"], config="reference", scenario="challenge", controller="guided")["success_rate"] == 1
    base = one(matrix["configs"], config="base", scenario="sparse", outcome="waypoints")
    assert (base["value"], base["seed_min"], base["seed_max"], base["seeds"]) == pytest.approx((2 / 6, 1 / 6, 3 / 6, 3))
    assert (base["low"], base["high"]) == nm.bootstrap_interval([2, 0, 0, 0, 0, 0])
    assert one(matrix["configs"], config="base", scenario="sparse", outcome="success")["value"] == pytest.approx(1 / 18)
    assert one(matrix["configs"], config="ppo", scenario="challenge", outcome="success")["seeds"] == 1
    gap = one(matrix["differences"], a="challenge", b="base", scenario="challenge", outcome="waypoints")
    assert gap["estimate"] == pytest.approx(-1.0)
    point = one(matrix["skill"], scenario="challenge", config="mixed", seed=1)
    assert point["skill"] == pytest.approx(-.13) and point["mean_waypoints"] == pytest.approx(3 / 6)
    for scenario in nm.SCENARIOS:
        row = one(matrix["correlations"], scenario=scenario, group="all")
        assert row["n"] == 16 and row["spearman"] == pytest.approx(1.0)
    assert matrix["predictions"]["P8"] == {"verdict": "fail", "detail": {"success_rate": pytest.approx(1 / 6)}}
    assert matrix["predictions"]["P7"]["detail"]["shipped"] == {"failures": 6, "collisions": 3, "evaluable": False}
    assert matrix["predictions"]["P7"]["detail"]["base"] == {"failures": 4, "collisions": 1, "evaluable": False}
    assert matrix["predictions"]["P7"]["detail"]["challenge"] == {"failures": 10, "collisions": 4, "evaluable": True}
    assert matrix["predictions"]["P7"]["detail"]["mixed"] == {"failures": 16, "collisions": 7, "evaluable": True}
    assert {key: value["verdict"] for key, value in matrix["predictions"].items()} == {
        "P1a": "fail", "P1b": "fail", "P2a": "fail", "P2b": "fail", "P3": "pass", "P4": "fail", "P5a": "fail",
        "P5b": "fail", "P6_sparse": "pass", "P6_challenge": "pass", "P7": "fail", "P8": "fail"}
    assert matrix["predictions"]["P1a"]["detail"]["estimate"] == pytest.approx(-1 / 3)
    assert matrix["predictions"]["P1b"]["detail"]["estimate"] == pytest.approx(-1.0)
    assert matrix["predictions"]["P3"]["detail"]["estimate"] == pytest.approx(2 / 3)
    assert matrix["pilot"]["success"] == 5 and matrix["pilot"]["success_rate"] == pytest.approx(5 / 6)
    assert (matrix["pilot"]["success_low"], matrix["pilot"]["success_high"]) == pytest.approx(nm.wilson(5, 6))
    assert matrix["latency"] == [{"scenario": "sparse", "episodes": 6, "latency_mean_ms": 12.0,
                                  "latency_p95_ms": 15.0, "deadline_miss_fraction": 0.0}]


@pytest.mark.parametrize("change", [{"offset": 0}, {"split": "val"}, {"layouts": N + 1}, None])
def test_main_needs_the_pilot_file(tmp_path, change):
    root, repo = build(tmp_path, by_checkpoint)
    phase02 = write_inputs(tmp_path, root)
    pilot = root / "pilot.json"
    if change is None:
        pilot.unlink()
    else:
        pilot.write_text(json.dumps({**json.loads(pilot.read_text()), **change}))
    with pytest.raises(nm.GuardError):
        nm.main(root, tmp_path, N, repo, phase02)


def test_command_line(tmp_path):
    import subprocess
    import sys
    root, repo = build(tmp_path, by_checkpoint)
    phase02 = write_inputs(tmp_path, root)
    output = tmp_path / "out"
    output.mkdir()
    script = Path(__file__).parents[1] / "scripts/nav_matrix.py"
    done = subprocess.run([sys.executable, str(script), "--root", str(root), "--episodes", str(N),
                           "--output", str(output), "--repo", str(repo), "--phase02", str(phase02)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["P8"]["verdict"] == "fail"
    assert json.loads((output / "matrix.json").read_text())["episodes"] == N
```

Hand values used above. Checkpoint `i` (0–15 in `CHECKPOINTS` order) reaches `i + 1` waypoints in total
on sparse and `16 − i` on challenge, filled three per course from course 0. A failed episode is a
collision on an even course index and a timeout on an odd one. Base seeds are checkpoints
0–2: sparse totals 1, 2, 3, so course 0 scores waypoints (1+2+3)/3 = 2 and success 1/3, the rest 0.
On challenge, `challenge` totals are 10, 9, 8 and `base` 16, 15, 14, so the mean per-course gap is
(9 − 15)/6 = −1 in waypoints and (8 − 14)/18 = −1/3 in success. Failures and collisions on challenge,
seeds pooled: `base` fails courses 5 / 5 / 4, 5, one of them even (4, 1); `challenge` fails
3, 4, 5 / 3, 4, 5 / 2, 3, 4, 5, four of them even (10, 4); `mixed` (totals 4, 3, 2) fails
1–5 / 1–5 / 0–5, seven even (16, 7); shipped (total 1) fails all six, three even (6, 3). `challenge`
and `mixed` are evaluable and below half, so P7 fails. PPO succeeds on one challenge course of six.
`mixed/seed1` is checkpoint 13: challenge-test skill −0.13, challenge total 3.

Declared untested by design: P3 exactly at `-0.10` (float subtraction is not exact there; 0.89 and
0.91 pin the two sides), and mean against maximum in `latency` (the fixture is constant).

### Acceptance

1. Red first, then suite green.
2. Diff touches only `scripts/nav_matrix.py`.
3. Known-bad (scratch copy), each must turn a test red: `course_scores` joined by row position; "b"
   predictions reading `success`; P1 reading sparse scores; P3 with `low < -0.10` replaced by `low < 0`;
   P3 with threshold `-0.15`; `main` passing scores with the two outcomes swapped; with the two
   scenarios swapped; `configs` intervals from `wilson` on pooled counts; P7 `collisions` counted as
   all failures; P8 reading `guided`; P8 reading the sparse reference cell; `main` without
   `root = Path(root)`; the `__main__` block missing; P4 with `high > 0`; P5 judged on `challenge` only; P6 `None` reported as `pass`; P6 threshold 0.4;
   P6 threshold 0.65; P7 with `failures > 10`; P7 with `2 * collisions <= failures`; P7 "not evaluable"
   reported as `pass`; P8 with `>`; skill joined on the other test set; skill joined at horizon 1; the
   pilot check removed.

Commits: `Add failing navigation-matrix prediction tests`, `Add navigation-matrix predictions and output`.

## T5 — Launcher, ignore rules, dry run (Claude)

Needs T1–T4 done (the dry run uses `--layout-offset`, `pilot_eval.py --offset` and the aggregator).

1. `.gitignore` (CRLF file: edit with the Edit tool, not `sed` from WSL): after `!runs/demo-ppo/` add
   the six literal lines of spec §3.1 item 5.
2. `scripts/run_nav_matrix.sh [--resume] [--jobs N]` (bash; `wait -n -p` needs bash 5.1 or later, WSL has 5.2):
   - `ROOT=${ROOT:-runs/navigation}`, `EPISODES=${EPISODES:-100}`, `OFFSET=${OFFSET:-500000}`, jobs default 12.
   - **Environment guard, first thing after argument parsing:** print the effective `ROOT`, `EPISODES`,
     `OFFSET`. Exit 1 unless either all three equal the defaults, or `OFFSET` is not 500000 and `ROOT`
     does not start with `runs/` (and is not `runs`). So the evaluation courses can only be flown by
     the default invocation, and a rehearsal can never write under `runs/`.
   - `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/dreamnav-matplotlib`.
   - Requires the sixteen checkpoints and `runs/ppo/ppo.zip` to exist, else exit 1.
   - A target is complete iff its `summary.json` (or `$ROOT/pilot.json`) exists. Without `--resume`:
     exit 1 with "refusing to overwrite" if any target is complete. With `--resume`: skip complete targets.
   - Preflight (always), one Python call fed by a quoted heredoc (`<<'P'`) with `OFFSET` and `EPISODES`
     passed as argv: imports `matplotlib.pyplot` once (warms the font cache before twelve processes
     race for it); then for `i` in `OFFSET .. OFFSET+EPISODES-1` calls
     `challenge_layout(layout_seed("test", i))` and resets a sparse `DreamNavEnv` at the same id,
     asserting `len(env.obstacles) == 6`. Any exception exits 1 before a cell directory is created.
   - `mkdir -p "$ROOT"` and `mkdir -p "$cell"` before anything is redirected into them
     (`pilot_eval.py` does not create the parent of `--output`).
   - MPC cell: `$PY -m dreamnav evaluate --scenario $scenario --controllers mpc --world $world --split test
     --layout-offset $OFFSET --seed 0 --episodes $EPISODES --output "$cell" > "$cell/eval.log" 2>&1`;
     reference cell: `--controllers guided ppo --ppo runs/ppo/ppo.zip` instead of `--world`;
     pilot: `$PY scripts/pilot_eval.py --split test --offset $OFFSET --layouts $EPISODES --output "$ROOT/pilot.json"
     > "$ROOT/pilot.log" 2>&1`. `eval.log` and `pilot.log` are ignored by the T5 rules.
   - Job pool, this skeleton (not the fixed batches of `scripts/eval_world_matrix.sh`):
     ```bash
     declare -A label; failed=(); running=0
     reap() { local pid rc; wait -n -p pid; rc=$?; running=$((running - 1)); [ $rc -eq 0 ] || failed+=("${label[$pid]} (exit $rc)"); }
     launch() { local name=$1; shift; "$@" & label[$!]=$name; running=$((running + 1)); while [ $running -ge $JOBS ]; do reap; done; }
     # launch "$cell" run_cell ...     run_cell, run_reference, run_pilot are shell functions that redirect to the log
     while [ $running -gt 0 ]; do reap; done
     printf '%s\n' "${failed[@]}"; [ ${#failed[@]} -eq 0 ]
     ```
   - No `eval`, no `bash -c "...$var..."`, no `xargs sh -c`: the repository path contains `&`.
   - After the pool drains: for every name in `failed`, print "failed" if its `summary.json` is absent
     (`--resume` reruns it) or "complete, plots failed" if it is present (`evaluate` writes
     `summary.json` and `episodes.csv` before the two figures; such a cell is not rerun). Exit 1 if
     any target is incomplete, else 0.
3. G5, known-good and known-bad in one go: `git check-ignore -q` exits 1 for
   `runs/navigation/base/seed0/sparse/summary.json`, `.../episodes.csv`, `runs/navigation/pilot.json`, and
   exits 0 for `.../trajectories.npz`, `.../comparison.png`, `.../eval.log`, `.../first_course.json`,
   `runs/navigation/pilot.log`. Before the edit, show the first three exit 0 (the rule is what changes
   the answer).
4. Dry run, never at offset 500000: `ROOT=/tmp/nav-dry EPISODES=2 OFFSET=600000 scripts/run_nav_matrix.sh`.

Acceptance:

1. Dry run exits 0; 34 `summary.json` files and `pilot.json` under `/tmp/nav-dry`; every MPC
   `episodes.csv` has `layout_id` 2600000, 2600001; the 32 `world_sha256` values match `sha256sum` of the
   sixteen checkpoints (16 distinct); peak concurrency seen in `ps` does not exceed the job count.
2. Refusal: the same command again exits 1 with "refusing to overwrite" and changes no file (`find -newer`).
3. Resume: delete `/tmp/nav-dry/mixed/seed1/challenge`, rerun with `--resume`; only that directory has
   files newer than a marker, and its `episodes.csv` passes `compare_nav_episodes.py` against a copy
   taken before deletion.
4. Environment guard known-bad, each exits 1 before the preflight and creates nothing:
   `ROOT=/tmp/x EPISODES=2 scripts/run_nav_matrix.sh` (offset still 500000);
   `OFFSET=600000 scripts/run_nav_matrix.sh` (root still under `runs/`);
   `EPISODES=2 scripts/run_nav_matrix.sh`. Known-good is acceptance 1.
5. Failure paths:
   - preflight: `ROOT=/tmp/nav-dry2 EPISODES=2 OFFSET=999999` exits 1 with no cell directory created;
   - a failing cell: in a fresh `ROOT=/tmp/nav-dry3`, pre-create the directory
     `/tmp/nav-dry3/base/seed0/sparse/episodes.csv/` (a directory where the file must go) and run with
     `--resume EPISODES=2 OFFSET=600000`: exit 1, the output names `base/seed0/sparse` with its exit
     code as "failed", and the other 33 cells and `pilot.json` are complete.
6. Aggregator on real output, from the repo root:
   - known-bad: `$PY scripts/nav_matrix.py --root /tmp/nav-dry --episodes 2 --output /tmp/nav-dry-out`
     ends in a traceback whose exception type is `GuardError` (not `AttributeError` or `KeyError`) and
     whose message names the offset or layout rule;
   - known-good: a `$PY -c` call that loads `scripts/nav_matrix.py` with `importlib`, sets
     `nm.LAYOUT_OFFSET = 600000` and `nm.LAYOUT_START = 2600000`, and calls
     `nm.main('/tmp/nav-dry', '/tmp/nav-dry-out', 2)` returns; `matrix.json` has 36 cells, 12
     predictions, and a `pilot` block.
7. Timing (spec §8.2): from the dry-run `episodes.csv` of `base/seed0` and `challenge/seed0`, plus 5
   sequential episodes each at offset 600000, record wall seconds per episode and ms per step in this
   table's status cell. This is for the record; it changes nothing.
8. `git status --porcelain -- runs data` is empty; suite green.

Commit: `Add navigation matrix launcher and ignore rules`.

## T6 — `scripts/nav_matrix.py` part 3 (droppable): legs, clusters, figures

Files: `scripts/nav_matrix.py`. Tests (Claude): appended to `tests/test_nav_matrix.py`.

Four parts, each with its own tests. They drop from the bottom of this table upward: D first,
then C, then B, then A.

| Part | What | Tests |
|---|---|---|
| A | figures 1–3 | `test_main_writes_three_figures` |
| B | leg-kind completion, `matrix["legs"]` | `test_leg_completion_by_hand`, `test_main_adds_legs` |
| C | within-cluster correlations | `test_main_adds_cluster_correlations` |
| D | figure 4, `course.png` | `test_pick_course`, `test_main_draws_the_course` |

### Interfaces

```python
IN_DOMAIN = {"sparse": ("base", "base-half", "mixed", "shipped"),
             "challenge": ("challenge", "challenge-half", "mixed")}
KINDS = ("gate", "blocker", "open")


def leg_completion(rows, kinds_of):
def pick_course(base_rows, challenge_rows):
```

Rules:

- `leg_completion(rows, kinds_of)`: `kinds_of(layout_id)` returns the three leg kinds of a course. For each
  row, `reached = waypoints_reached`; for `leg, kind in enumerate(kinds_of(layout_id)[:reached + 1])`:
  `attempted[kind] += 1` and `completed[kind] += leg < reached`. Returns
  `{kind: {"completed", "attempted", "completion"}}` for every kind in `KINDS`, `completion` being
  `completed / attempted` or `None` when nothing was attempted. (Same rule as `scripts/pilot_eval.py::main`.)
- `pick_course`: the lowest `layout_id` at which the `base_rows` row has `success == False` and the
  `challenge_rows` row has `success == True`. The two row lists are matched by `layout_id` (build a
  dict from each), never by position: they may be in different orders. `LAYOUT_START` if there is none.
- `main` additions:
  - (B) `matrix["legs"]`: for each name in `CONFIGS + ("shipped", "guided", "ppo")`, challenge scenario, rows
    pooled over seeds: `{"config", **{kind: leg_completion(...)[kind] for kind in KINDS}}`, with
    `kinds_of = lambda layout_id: challenge_layout(layout_id)["leg_kinds"]` (import
    `from dreamnav.layouts import challenge_layout` inside `main`).
  - (C) `matrix["correlations"]` gains, after each scenario's `"all"` row, a row with `group: "in_domain"`
    (checkpoints whose config is in `IN_DOMAIN[scenario]`) and one with `group: "out_of_domain"` (the
    rest), each with its own `n` and `spearman`.
  - Figures, written to `output` with the matplotlib setup used in `scripts/world_matrix.py` (Agg
    backend, `dpi=150`), each closed after saving:
    - (A) `success.png`: two panels (sparse, challenge); per config two bars, the `configs` success
      value and the `configs` waypoints value divided by 3, **each with its own `low`/`high` as error
      bars** (the waypoints bounds divided by 3 too); `guided` and `ppo` as reference bars; on the
      challenge panel a horizontal line at the pilot `success_rate`.
    - (A) `challenge_outcomes.png`: left, stacked success / collision / timeout shares per config on
      challenge (seeds pooled); right, leg completion per kind and config (from `matrix["legs"]`).
    - (A) `skill_vs_waypoints.png`: two panels; `skill` against `mean_waypoints`, one colour per config, the
      `"all"` Spearman in the title (`n/a` when `None`).
    - (D) `course.png`: only if `trajectories.npz` exists in both `base/seed0/challenge` and
      `challenge/seed0/challenge` under `root`; otherwise skipped without error. Course
      `layout_id = pick_course(...)` of those two cells' rows; trajectory key
      `f"mpc_{layout_id - LAYOUT_START}"` in each file (columns 0 and 1 are x and y).
      `layout = challenge_layout(layout_id)` is a dict with exactly the keys `room`, `start`, `goals`,
      `boxes`, `gates`, `leg_kinds`, `paths`. Use: `room = [4, W, 3]` (axis limits `±room[0]`,
      `±room[1]`); `boxes`, a list of `(center, half_extents)` array pairs, each drawn as the rectangle
      `center[:2] ± half_extents[:2]` (gate walls are already in `boxes`); `start[:2]` as one marker;
      `goals`, a 3×3 array, rows drawn as three markers at `[:, :2]`. `gates`, `leg_kinds` and `paths`
      are not drawn. The two trajectories are two lines with a legend.

### Tests (literal; appended)

```python
def run_main(tmp_path):
    root, repo = build(tmp_path, by_checkpoint)
    phase02 = write_inputs(tmp_path, root)
    output = tmp_path / "out"
    output.mkdir()
    return root, output, lambda: nm.main(root, output, N, repo, phase02)


# Part A
def test_main_writes_three_figures(tmp_path):
    root, output, main = run_main(tmp_path)
    main()
    for name in ("success.png", "challenge_outcomes.png", "skill_vs_waypoints.png"):
        assert (output / name).stat().st_size > 1000


# Part B
def test_leg_completion_by_hand():
    kinds = {1: ["gate", "open", "blocker"], 2: ["open", "gate", "gate"], 3: ["gate", "gate", "open"]}
    rows = [{"layout_id": 1, "waypoints_reached": 0}, {"layout_id": 2, "waypoints_reached": 1},
            {"layout_id": 3, "waypoints_reached": 3}]
    assert nm.leg_completion(rows, kinds.get) == {
        "gate": {"completed": 2, "attempted": 4, "completion": .5},
        "blocker": {"completed": 0, "attempted": 0, "completion": None},
        "open": {"completed": 2, "attempted": 2, "completion": 1.0}}


def test_main_adds_legs(tmp_path):
    root, output, main = run_main(tmp_path)
    matrix = main()
    assert [row["config"] for row in matrix["legs"]] == list(nm.CONFIGS) + ["shipped", "guided", "ppo"]

    def counts(row):
        return tuple(sum(row[kind][key] for kind in nm.KINDS) for key in ("completed", "attempted"))

    assert counts(matrix["legs"][6]) == (3 * N, 3 * N)                # guided completes every leg
    assert counts(matrix["legs"][5]) == (1, N + 1)                    # shipped: one waypoint in total
    assert counts(matrix["legs"][7]) == (3, N + 2)                    # ppo: one full course, five first legs


# Part C
def test_main_adds_cluster_correlations(tmp_path):
    root, output, main = run_main(tmp_path)
    matrix = main()
    groups = [(row["scenario"], row["group"], row["n"]) for row in matrix["correlations"]]
    assert groups == [("sparse", "all", 16), ("sparse", "in_domain", 10), ("sparse", "out_of_domain", 6),
                      ("challenge", "all", 16), ("challenge", "in_domain", 9), ("challenge", "out_of_domain", 7)]
    assert all(row["spearman"] == pytest.approx(1.0) for row in matrix["correlations"])


# Part D
def test_pick_course():
    def cell(wins):
        return [typed(layout in wins, layout not in wins, 0, layout_id=layout) for layout in (2_500_003, 2_500_001, 2_500_002, 2_500_000)]
    assert nm.pick_course(cell({2_500_000, 2_500_001}), cell({2_500_000, 2_500_002, 2_500_003})) == 2_500_002
    assert nm.pick_course(cell({2_500_000}), cell(set())) == 2_500_000
    assert nm.pick_course(cell(set()), cell({2_500_001})) == 2_500_001
    B = 2_500_000

    def cell2(wins, order):                                           # the two cells in different row orders
        return [typed(B + i in wins, B + i not in wins, 0, layout_id=B + i) for i in order]
    assert nm.pick_course(cell2({B, B + 2, B + 3}, (1, 0, 2, 3)), cell2({B + 3}, (3, 0, 1, 2))) == B
    assert nm.pick_course(cell2({B + 1}, (3, 2, 1, 0)), cell2({B + 2, B + 3}, (0, 1, 2, 3))) == B + 2


def test_main_draws_the_course(tmp_path):
    root, output, main = run_main(tmp_path)
    main()
    assert not (output / "course.png").exists()
    path = np.cumsum(np.full((20, 3), .1), axis=0)
    for config in ("base", "challenge"):
        np.savez_compressed(root / f"{config}/seed0/challenge/trajectories.npz", **{f"mpc_{k}": path for k in range(N)})
    main()
    assert (output / "course.png").stat().st_size > 1000
```

### Acceptance

1. Red first, then suite green.
2. Diff touches only `scripts/nav_matrix.py`.
3. Known-bad (scratch copy): `leg_completion` with `[:reached]`; with `leg <= reached`; `pick_course`
   by row position; in-domain groups swapped between scenarios (the `n` values go red); `legs` built
   from sparse rows.
4. Before the commit Claude reads the four PNGs written from the synthetic fixture (a throwaway
   `$PY -c` that runs the `test_main_draws_the_course` set-up into `/tmp/nav-fig`), and the three or
   four written by the T5 acceptance 6 known-good call rerun on `/tmp/nav-dry`. A figure that is
   unreadable or mislabelled is a failed diff, whatever its file size.
5. Claude reads every PNG produced from the real matrix in T7 before it is committed.

Drop rule: a dropped part's tests are deleted in the same commit, and the drop is recorded in the status
table, in `results.md`, and against the pinned point at the top (B and C are spec-required). If B is
dropped, `matrix["legs"]` is absent (never an empty list) and the right panel of
`challenge_outcomes.png` is omitted. If C is dropped, `correlations` keeps only the `"all"` rows. If
the whole task is dropped, `scripts/nav_matrix.py` stays as T4 left it.

Commits: `Add failing navigation-matrix figure tests`, `Add navigation-matrix legs and figures`.

## T7 — Matrix, results, gates, merge, handoff (Claude)

In this order; each step's result goes into `results.md` as it happens. Steps 1–3 need T0–T5 only;
T6 may be finished while nothing is writing into `runs/navigation` (see Conventions), and must be
closed or dropped before step 8.

1. Suite green after the last code change. `git status --porcelain` is empty.
2. Spec §8.3: repeat T1 acceptance 3 and 4 (G2 and its known-bad) on the final code.
3. Launch: a script file that runs `scripts/run_nav_matrix.sh --jobs 12 > /tmp/nav-matrix.log 2>&1` in
   the foreground of its own `wsl -d Ubuntu -- bash <file>` call, that call being started as a
   background task from PowerShell so the `wsl.exe` session stays attached until the launcher exits
   (no `nohup`, no `&` inside the script). Exit 0 required. On a non-zero exit read the failing
   `eval.log`:
   - an infrastructure failure (out of memory, a killed process, a full disk) is rerun with `--resume`
     and recorded;
   - a fix that touches `dreamnav/` or the launcher's `evaluate` arguments is TDD'd and committed at
     once, then `runs/navigation` is deleted and the whole matrix is rerun; `results.md` records that
     the evaluation courses were flown twice and why. Cells from two code versions are never mixed.
4. G3: `git status --porcelain -- runs data ':!runs/navigation'` is empty. Known-bad: in a scratch clone,
   `echo >> runs/evaluation/summary.json` makes the same command print a line.
   G5 again on the real tree: `git status --porcelain -uall -- runs/navigation` lists 69 paths, every
   one ending in `summary.json`, `episodes.csv` or `pilot.json` (without `-uall` git prints only the
   directory).
5. Spec §8.5: `mixed/seed1` challenge alone, same arguments, `--output /tmp/nav-rerun`;
   `compare_nav_episodes.py` against the matrix copy exits 0.
6. Spec §8.6: move `runs/navigation/base-half/seed2/sparse` to `/tmp`, `--resume`, the comparator passes
   against the moved copy, and no other cell's `summary.json` changed (`find -newer` marker).
7. Spec §8.7, alone on an idle machine, one after the other: `base/seed0` on each scenario with the matrix
   arguments into `runs/navigation/_latency/<scenario>/`. `compare_nav_episodes.py` against the matrix
   cell must exit 0 (the same flights, re-timed).
8. `$PY scripts/nav_matrix.py`; G1 and G4 pass. Hand-check from `episodes.csv` with a throwaway script
   in the scratchpad: one cell's rates, P1a's per-course difference mean, P7's counts for `base`, P8.
   Read every PNG.
9. `results.md`: summary; the matrix table (per config and scenario: success and waypoints with
   intervals, per-seed range, collision / timeout / fallback shares, collisions never shown without
   timeouts and fallbacks beside them); reference rows including A*; P1–P8 table
   `ID | Result | Measured`; leg kinds; skill against navigation including within-cluster
   values; latency; smokes actually run; any T6 part that was dropped; "What the numbers do not show"
   from spec §5, including the floor or ceiling if either materialised and every difference under 10
   points called small. At most four figures.
10. Commit evidence and results: `Add phase 03 navigation matrix results` (if T6 is still to be
    delegated, the `runs/navigation` evidence is committed on its own first:
    `Add phase 03 navigation matrix evidence`).
11. Gates: suite green; `$PY -m dreamnav smoke --output /tmp/nav-smoke` exits 0; G3 again.
12. README: add `--layout-offset` to the `evaluate` section and a line on `scripts/run_nav_matrix.sh`
    and `scripts/nav_matrix.py`. `RESULTS.md`: a short phase 03 section pointing at `results.md`.
13. Merge `phase/navigation-evaluation` into local `main` (`Merge phase 03 navigation evaluation`); do not push.
14. Handoff: status table here marked done; memory `dreamnav-phase-03-navigation-evaluation` written and
    indexed; `C:\Users\Palomar\Desktop\RL&OC\Project\.claude\continuation.md` deleted; next-phase
    candidates proposed with effort estimates grounded in phases 01–03.
