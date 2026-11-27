# Phase 04, stage D — Data (plan, rev 5)

Implements `spec.md` rev 2 §4.1 (D1–D7) on branch `data/phase-04` (off `main` @ `7b323e3`). The code
baseline is `7b323e3`: every commit on the branch before T0 (spec at `3226aa9`, plan revisions since)
touches only `docs/`, and T0 checks that before it takes a golden. Stages W and E
get their own plans after this stage merges. The Status column is the phase state; update it as tasks
close (never re-derive from `git log`).

| Task | What | Executor | Status |
|---|---|---|---|
| T0 | Goldens (G1–G3), `compare_nav_episodes.py`, test-count baseline | Claude | done 2026-11-26: goldens in `~/dreamnav-golden/p04` at code `7b323e3` (tree `f6230d4`), acceptance 1–5 shown, baseline **104 passed** |
| T1 | `dreamnav data-stats` (D1) and review gate 1 | Qwen, Claude-written tests; gate on Claude | done 2026-11-26: one delegation, accepted with three Claude fixes recorded here (markdown separator had doubled bars, a missing blank line, a manifest of the wrong shape raised `KeyError`); 5 tests added beyond the literal 7 (ceiling margin, gate at path start, separator, unusable manifest ×4 as one parametrised test); **116 passed**, 14 mutants killed, six splits match their manifests; gate 1 in `results.md`: no V3 threshold flagged |
| T2 | Pilot registry, `risky`, `yaw`, `route` alias (D3, D4) | Qwen, Claude-written tests | done 2026-11-26: one delegation, accepted with one Claude fix recorded here (`choose_pilot` divided by Python's compensated `sum`, not `np.sum`; found by the adversarial review, one guard assertion added to the literal tests); **148 passed**, G1 identical both ways for both scenarios, 17 known-bads + the `sum` mutant killed. **V3: one miss** — `risky` collided fraction on sparse 0.566 < 0.6 (`results.md`); reported to the user, who accepted it as-is 2026-11-26 (no retune, threshold unchanged) |
| T3 | Schema 3 in `collect`, `save_episode`, reserved-id guard, manifest in `finally` (D2) | Qwen, Claude-written tests | done 2026-11-26: one delegation, accepted with one Claude fix recorded here (`layout_seed(split, seed)` ran inside `finally`, so an out-of-range seed left an empty directory and no manifest; now validated before `mkdir`, with a 2-case test; found by the adversarial review); **160 passed**, G1 identical golden-first for both scenarios with key difference exactly `{scenario}`, 12 mutants killed, live mixed-pilot collect shows three pilots and scenario `challenge`. Open note from the review, not fixed (outside rule 3, and older than this task): an interrupt during or just after `save_episode` can leave one episode file the manifest does not count; `check-data` flags the mismatch |
| T4 | `--val-data`, per-directory caps, training guards (D2) | Qwen, Claude-written tests | done 2026-11-26: one delegation (run 20261126T221111-f7e9), diff verbatim to the block, accepted unchanged; 179 passed; G3 `compare_training` and `compare_forecast` identical; 27 mutants killed (the 14 known-bads plus 13). One addition beyond the plan: `val_data=[]` raises "Give at least one validation directory." Adversarial review, no blockers; one should-fix left open as outside T4: a directory repeated in `--val-data` is accepted, counted twice in `val_loss` and collapses to one `val_loss_by_source` key |
| T5 | `--log-episodes`, `--log-transitions`, `--layout-offset`, `--split train`, `--allow-reserved` (D5) | Qwen, Claude-written tests | done 2026-11-26: one delegation (run 20261126T222133-b4ce), diff verbatim to the block, accepted unchanged; 190 passed; G2 `compare_nav_episodes` identical for sparse and challenge, `compare_forecast` identical; 35 mutants killed (the 14 known-bads plus 21; one survivor, the demo log dropping `--seed`, closed by one added assertion in `test_cli_evaluate_and_demo_flags`); acceptance 4 live runs in `results.md`. Open for the user (plan-level, not fixed): `demo --log-episodes` checks the directory only after the flight. |
| T6 | `merge_episodes.py`, `check_ranges.py` (G5), `prescan_layouts.py`, privileged-access test (D4) | Qwen, Claude-written tests | done 2026-11-26: one delegation (run 20261126T223156-4b2c), diff verbatim to the block (script-checked), accepted unchanged; 226 passed; 55 of 55 mutants killed; read-only review found no deviation from the interfaces (open low-severity items in `results.md`); G5 on today's data exits 0 with `--retired data/flights` and 1 without; acceptance 5 waits for T7's `planned-ranges.json` |
| T7 | Pre-scan, `seed-ranges.md`, timing runs, the D6 and D7 collections, statistics | Claude | done 2026-11-27: no pre-scan start moved; 14 sets collected in parallel, all `complete`, no top-up or merge; `check_ranges.py` exit 0; `check_split` clean; V5 282 events; T6 acceptance 5 recorded; MPC collides in 1361 of 1419 challenge episodes (in `results.md`) |
| T8 | Gates, smokes 1–4b, README, merge to `main`, handoff | Claude | done 2026-11-27: 226 passed, G1–G3, G5, G6 green, smokes 1–4b recorded in `results.md` (smoke 4 refuses on a missing split directory, not through the guard), no fix needed |
| T9 | `route-perturbed` and `train-recovery` (conditional on gate 1) | — | skipped at gate 1 (2026-11-26), numbers in `results.md` |

Order. T1 comes first although T2 is the riskiest, because T2's acceptance (V3) is measured with
`data-stats` and gate 1 has to be written before any collection. T2 is next: it rewrites the action rule
every existing dataset came from. T9 is last and is the only droppable task: it is built only if gate 1
shows low off-route or near-miss coverage in `flights-challenge`, and then it needs a plan addendum and
the user's approval, because it adds replanning (`layouts.astar`) that this plan does not specify.

## Review fold-in (rev 1 → rev 2)

One adversarial review wrote a reference implementation of T1–T6 from the Interfaces text alone in a WSL
scratch copy, ran every literal test (182 passed, none uncollectable; the pre-existing suite is 104
passed), checked every fixture fact this plan relies on (all true), and ran 104 mutations. No blocker
and no wrong fixture fact; every finding is a wrong diff that stayed green: 7 of the plan's own listed
known-bads and 27 further mutations survived. The rev 2 tests were re-run against the reference
implementation and the survivors re-run after folding (see "Rev 2 verification" at the end).

| Finding | Fix in this revision |
|---|---|
| F1 loop stop `>` for `>=` survived | T5 `test_log_transitions_stops_exactly_at_the_limit` |
| F2 unclipped / uncast logged action survived | T5 `test_logged_actions_are_clipped_float32` (stub controller through `run_episode`) |
| F3 `layout_offset` added to the controller seed survived | T5 `test_layout_offset_does_not_reach_the_controller_seed` |
| F4 `eval_only` true for `val` survived | T5 `test_log_transitions_stops_the_run` asserts `eval_only is False` |
| F5 reserved check after `env.reset` survived | T3 `test_reserved_check_comes_before_reset` |
| F6 gate rule `<=` and `off_route_fraction` `<= 0` survived | T1 `test_boundaries_room_height_and_vertical_speed` |
| F7 log manifest counters swapped / miscounted survived | T5 literal counters in the guided test (`[0, 2, 0]`) and the hover test (`[0, 0, 1]`) |
| F8 logged `goal_progress` all zeros survived | T5 guided test asserts it is positive somewhere and not constant |
| F9 guard on the first episode only, or after the cap, survived | T4 rule 1 sentence; `test_guard_reads_every_episode_before_the_cap` |
| F10 ring offset dropped, yaw-only rotation, risky draw order survived | T2 `test_excursion_uses_the_full_attitude_and_the_mid_rings` (tilted attitude; the fixture asserts it tells the rings apart), `test_segment_draw_order` |
| F11 wrapper stream not per episode / seeded from the layout survived | T2 `test_collect_gives_every_episode_its_own_wrapper_stream` |
| F12 `check_ranges` problems 1 and 4 masked by problem 3; covered ids as a set | T6 `test_range_problems_one_at_a_time`; "sorted list with repeats" in Interfaces |
| F13 merged `eval_only` constant; `requested_transitions: None`; `DST` created before refusing | T6 third merge in `test_merge_renumbers_and_sums`; refusals assert `DST` does not exist |
| F14 `--retired` by name prefix; prescan `main` exit code | T6 `test_retired_is_by_directory_not_by_name_prefix`, `test_prescan_main_fails_without_a_span` |
| F15 `collect --eval-only` could be left unwired | T3 `test_cli_eval_only_flag` |
| F16 `collect --split test` wrote `eval_only: false`, unlike `EpisodeLog` | T3 rule 3: `eval_only = bool(eval_only) or split == "test"` (mapping table changed); asserted in `test_collect_stops_at_the_reserved_block` |
| F17 `parse_pilots` accepted `nan` / `inf` weights | T2 rule 1 (`math.isfinite`); two refusal cases |
| F18 `val_loss_by_source` keyed on training-directory count; guard message without the directory | T4 two-train-one-val case; guard test asserts the directory is named |
| F19 room index, xy-only speed, yaw `>= 0.2` survived | T1 `test_boundaries_room_height_and_vertical_speed` |
| F20 empty-log manifest shape unpinned | T5 `test_reserved_layouts_need_allow_reserved` logs a refused first episode |
| F21 merge refusing differing `mix.pilots` is not in the spec | Kept (no step of T7 merges different mixes); now a row of the mapping table |

Not folded, by design: `np.savez` for `savez_compressed` in `save_episode` (unobservable in the arrays;
G1 compares content, not bytes).

## Mapping decisions made in this plan (need approval with it)

| Spec says | Plan does | Why |
|---|---|---|
| `risky` uses "the horizontal LiDAR ring" (§4.1 D3; E3 says the LiDAR has a horizontal ring) | The two **±15° rings**, ray indices 8–23 | `env.lidar_directions` has elevations −45, −15, 15, 45 only; there is no 0° ring. The ±45° rings (0–7, 24–31) are still excluded. |
| `data_sources` "gains a separate `val` list" | New sibling key `val_sources` in the checkpoint and in `training.json`, present only with `--val-data` | `data_sources` is a list of per-directory records pinned by `tests/test_train_sources.py`. |
| Manifest `mix` holds "index range" | `mix.layout_ranges`: a list of inclusive `[first_id, last_id]` pairs of full layout ids | A merged set is not one contiguous range, and G5 needs the ranges from manifests alone. |
| G5 "required to pass on today's `data/`" | `check_ranges.py --retired data/flights` | `data/flights` (schema 1, raw data deleted, manifests only) and `data/flights-local` are both sparse from index 0. Rev 4: a retired directory keeps its ranges in the overlap check (tolerated only against pre-schema-3 sets), must keep its manifests, and must hold no episode files. |
| `eval_only` on `collect` | `collect(..., eval_only=False)` and `--eval-only`; the manifest value is `eval_only or split == "test"` (rev 2; rev 1 never set it automatically) | Same rule as `EpisodeLog`, so no T7 test-split manifest says `false`. The flag is for a train- or val-split set that must never be trained or validated on. |
| "aborted run leaves a readable directory" | Every schema-3 manifest carries `complete` (bool): the run finished writing without an exception. It does **not** mean the transition target was reached; a planner-flown set that stops at its episode cap is `complete: true` and its shortfall is `requested_transitions - transitions`. `merge_episodes.py` and `train-world` refuse `complete: false` (rev 3). | So an aborted set cannot be mistaken for, merged into or trained as a finished one. |
| (nothing) | `merge_episodes.py` refuses sources whose `mix.pilots` differ | A merged manifest has one `mix.pilots`; T7 only merges workers and top-ups of the same mix. Exceeds the spec. Different mixes are combined by multi-directory training (`--data A B`, `--val-data V1 V2 V3`; one flag with several directories, since a repeated `--data` keeps only the last), never by merging. Pre-schema-3 sets (`flights-local`, `flights-challenge`: no `mix` key) are refused by merge and stay separate directories. |
| §5 lists the E1 courses (val 350000–350049, test 450000–450099) as ranges of this phase | `data/planned-ranges.json`, read by `check_ranges.py` without a flag (rev 5): a set of a listed scenario entering a planned range is problem 7 | Those ranges have no manifest until stage E, so G5 could not see them, and `test-collision` (challenge) ends at 449999 with a top-up rule. Exceeds the spec. |

## Conventions (every task)

- Everything runs in WSL Ubuntu from the repo root `/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project`
  with `PY=~/venvs/dreamnav/bin/python`. From Windows, put the commands in a `.sh` file in the session
  scratchpad and run `wsl -d Ubuntu -- bash <file>` from PowerShell (Git Bash rewrites `/mnt/...`).
- Tests run as `$PY -m pytest -q` from the root of the tree under test, never bare `pytest` (`dreamnav` is
  an editable install of the working tree). A scratch-copy run first prints
  `$PY -c "import dreamnav; print(dreamnav.__file__)"` and the path must start with the scratch root.
- Goldens live in WSL `~/dreamnav-golden/p04/` (`G` below), outside the repo.
- Every `demo`, `evaluate`, `eval-world`, `smoke`, `collect` and `train-world` call in a test or check names
  `--output` / `--data` under `/tmp` unless the task names a `data/` directory.
- Delegation (T1–T6): Claude commits the failing tests first. Before each delegation move every directory
  under `data/` except `data/flights` (manifests only), and `runs/world-matrix`, to
  `C:\Users\Palomar\Desktop\RL&OC\Project\_parked\`; restore after the diff is back. No commit while data
  is parked; after restoring, `git status --porcelain -- data runs` must be empty. The Qwen sandbox has no
  torch or pybullet: it does not run tests; Claude runs them in WSL on the returned diff.
- Qwen may edit only the files a task lists under "Files". A diff touching anything else, or any test file,
  is rejected. One re-delegation with a tighter block, then Claude takes over and records it in the table.
- After each accepted diff a separate adversarial-review agent attacks it, then Claude runs the task's
  mutation battery ("Known-bads") in a scratch copy under `/tmp`, never in the working tree.
- Commits: one line, no trailers. `Add failing <x> tests`, then `Add <x>`.
- Layout indices 900000+ (train) and 950000+ (val) are for tests, smokes and timing runs. No test or check
  in this plan flies a test-split layout except where it says so.

Shared constant, used by several test files (each defines it locally):

```python
LEGACY_KEYS = {"observations", "actions", "next_observations", "collisions", "terminated", "truncated",
               "goal_changed", "goal_progress", "sensor_validity", "layout_id", "timestep", "positions",
               "goals", "pilot", "room", "start", "obstacle_centers", "obstacle_halves", "gates"}
```

## T0 — Goldens and the navigation comparator (Claude)

At the branch HEAD, whose code must be `main` @ `7b323e3` (rev 5: rev 1–4 named `3226aa9`, the spec
commit, which differs from `7b323e3` only in `docs/`), with `W=runs/world-matrix/mixed/seed0/world.pt`.
The first three lines are the baseline check; a non-zero exit stops T0 before any golden is written:

```bash
git diff --quiet 7b323e3 HEAD -- . ':(exclude)docs' || { echo "HEAD code differs from 7b323e3"; exit 1; }
test -z "$(git status --porcelain --untracked-files=no)" || { echo "tracked files modified"; exit 1; }
G=~/dreamnav-golden/p04; mkdir -p $G
{ git rev-parse HEAD; git rev-parse 7b323e3; git rev-parse HEAD:dreamnav; git rev-parse 7b323e3:dreamnav; } > $G/BASELINE
for s in sparse challenge; do for r in a b; do
  $PY -m dreamnav collect --scenario $s --data $G/collect-$s-$r --split train --seed 900000 --transitions 3000
done; done
for s in sparse challenge; do for r in a b; do
  $PY -m dreamnav evaluate --scenario $s --controllers guided mpc --world $W --episodes 3 --output $G/nav-$s-$r
done; done
for r in a b; do
  $PY -m dreamnav train-world --data data/flights-local data/flights-challenge --train-transitions 20000 \
      --epochs 2 --output $G/train-mixed-2ep-$r
done
$PY -m dreamnav eval-world --world $W --data data/flights-local --split test --output $G/forecast-local
$PY -m pytest -q | tail -1        # record the count in this file (spec E22 says 86 functions)
```

Write `scripts/compare_nav_episodes.py GOLDEN_CSV NEW_CSV`: exit 0 only if both files have the same number
of rows and, row by row in order, equal **string** values in the columns `controller, layout_id, success,
collision, timeout, waypoints_reached, path_length_m, duration_s, return, fallbacks,
training_transitions`. Columns missing from either file are a difference. Latency columns and any other
column are ignored. Prints the first difference. Same `compare(a, b)` / `main()` shape as
`scripts/compare_episodes.py`.

Acceptance (all shown, not assumed):

1. Reproducible: `compare_episodes.py` on `collect-$s-a` vs `-b` exits 0 both ways for both scenarios;
   `compare_nav_episodes.py` on `nav-$s-a/episodes.csv` vs `-b` exits 0 for both; `compare_training.py` on
   `train-mixed-2ep-a` vs `-b` exits 0. If any differs, stop and tell the user before T1.
2. `compare_nav_episodes.py` known-bads, each exits non-zero: a copy with one `return` cell changed in the
   last digit; a copy with the last row removed; a copy with the `fallbacks` column removed. Known-good:
   a copy with every `latency_mean_ms` cell changed exits 0.
3. Known-bad for G1: in a scratch copy, change `.35` to `.36` in `data.py::collect`, rerun the sparse
   command there, `compare_episodes.py $G/collect-sparse-a <new>/train` exits non-zero.
4. `git status --porcelain -- runs data` is empty.
5. Baseline: `$G/BASELINE` lines 3 and 4 (the `dreamnav/` tree at HEAD and at `7b323e3`) are equal, and
   `git diff --stat 7b323e3 HEAD` names only files under `docs/`. Known-bad for the check: in a scratch
   clone with one character changed in `dreamnav/data.py` and committed, the first line exits 1.

Commit: `Add phase 04 navigation comparator`.

## T1 — `dreamnav data-stats` (D1)

Files (Qwen): `dreamnav/datastats.py` (new), `dreamnav/cli.py`. Tests (Claude): `tests/test_datastats.py`.

### Interfaces

```python
# dreamnav/datastats.py
def data_stats(data_dir, split, output=None) -> dict
def stats_markdown(result) -> str
```

`data_stats` reads `Path(data_dir) / split` with `data.read_episodes` and, if present,
`manifest.json` in the same directory (a missing or unreadable manifest is not an error). It returns

```python
{"data": str(data_dir), "split": split, "all": GROUP, "by_pilot": {label: GROUP}, "by_scenario": {label: GROUP}}
```

with `by_pilot` and `by_scenario` keys in sorted order. Labels, per episode:

- pilot: `str(episode["pilot"])` if the key exists, else `"legacy"`;
- scenario: `str(episode["scenario"])` if the key exists, else `manifest["env_config"]["scenario"]` if a
  manifest was read, else `"legacy"`.

`GROUP` is computed over the group's episodes, concatenating their step arrays, and holds exactly these
keys, all plain Python `int` / `float` / `list` / `None` (JSON-serialisable with `allow_nan=False`):

| Key | Definition |
|---|---|
| `episodes`, `transitions` | counts; transitions = total `len(actions)` |
| `collision_episodes` | episodes with `collisions.any()` |
| `timeout_episodes` | episodes with `truncated[-1]` |
| `success_episodes` | episodes with `terminated[-1]` and not `collisions.any()` |
| `collisions_per_10k` | `10000 * collision_episodes / transitions` |
| `floor_ceiling_collision_fraction` | among collided episodes that have `positions`: fraction with `positions[-1, 2] < 0.2` or `positions[-1, 2] > room_z - 0.2`, where `room_z = float(episode["room"][2])` if `room` exists else `3.0`. `None` if there is no such episode. |
| `near_miss_0.5`, `near_miss_0.3` | fraction of steps with `observations[:, :32].min(axis=1)` strictly below 0.5 / 0.3 |
| `action_histograms` | four lists of ten ints: `np.histogram(actions[:, i], bins=10, range=(-1, 1))[0]` |
| `yaw_rate_fraction` | fraction of steps with `abs(actions[:, 3]) > 0.2`, compared in the stored dtype (float32, no cast to float64 first: `np.float32(.2) > 0.2` is False) |
| `speed_mean`, `speed_p50`, `speed_p90`, `speed_max` | of `np.linalg.norm(observations[:, 32:35], axis=1)`; percentiles by `np.percentile` |
| `off_route_fraction` | fraction of steps with `goal_progress < 0` over the episodes that have `goal_progress`; `None` if none has it |
| `gates_total`, `gate_passages` | over episodes that have both `gates` and `positions`: number of gate rows, and number of gate rows with `positions[:, 0].min() < gate[0] < positions[:, 0].max()` (the rule of `check.py::_check_split`) |

With `output`, `config.save_json(output, result)` and write `stats_markdown(result)` to
`Path(output).with_suffix(".md")`. `stats_markdown` returns a GitHub table: this header, the separator
line, then one row for `all`, one per pilot as `pilot=<label>`, one per scenario as `scenario=<label>`.

```
| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | yaw>0.2 | speed mean | off-route | gates |
```

Floats are printed with three decimals, `None` as `—`, gates as `passages/total`.

CLI: `data-stats --data DIR (default data/flights) --split {train,val,test} (default train) [--output FILE]`,
dispatched as `result = data_stats(args.data, args.split, args.output)` in `cli.py::_main` like the other
commands (lazy import inside the branch).

### Tests (literal; Claude commits these red)

```python
import json
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pytest

from dreamnav.config import EnvConfig
from dreamnav.datastats import data_stats, stats_markdown

KEYS = {"episodes", "transitions", "collision_episodes", "timeout_episodes", "success_episodes",
        "collisions_per_10k", "floor_ceiling_collision_fraction", "near_miss_0.5", "near_miss_0.3",
        "action_histograms", "yaw_rate_fraction", "speed_mean", "speed_p50", "speed_p90", "speed_max",
        "off_route_fraction", "gates_total", "gate_passages"}


def write_episode(directory, index, length, *, pilot=None, scenario=None, collide=False, timeout=False,
                  min_range=2.0, yaw=.1, speed=0.0, progress=.1, final_z=1.2, gates=None, xs=(0, 0),
                  room=(4.0, 3.0, 3.0), vz=0.0):
    obs = np.zeros((length, 44), dtype=np.float32)
    obs[:, :32] = 5.0
    obs[:, 7] = min_range
    obs[:, 33] = speed
    obs[:, 34] = vz
    actions = np.zeros((length, 4), dtype=np.float32)
    actions[:, 3] = yaw
    last = np.zeros(length, dtype=bool)
    last[-1] = True
    positions = np.zeros((length + 1, 3))
    positions[:, 0] = np.linspace(xs[0], xs[1], length + 1)
    positions[:, 2] = 1.2
    positions[-1, 2] = final_z
    fields = dict(observations=obs, next_observations=obs, actions=actions, collisions=last & collide,
                  terminated=last & (not timeout), truncated=last & timeout,
                  goal_changed=np.zeros(length, dtype=bool), goal_progress=np.full(length, progress),
                  sensor_validity=np.ones((length, 32), dtype=bool), layout_id=np.array(index),
                  positions=positions, room=np.array(room),
                  gates=np.zeros((0, 3)) if gates is None else np.array(gates, dtype=float))
    if pilot is not None:
        fields["pilot"] = np.array(pilot)
    if scenario is not None:
        fields["scenario"] = np.array(scenario)
    np.savez(directory / f"episode-{index:06d}.npz", **fields)


@pytest.fixture
def mixed(tmp_path):
    directory = tmp_path / "set/train"
    directory.mkdir(parents=True)
    write_episode(directory, 0, 10, pilot="guided", scenario="sparse", speed=.5)
    write_episode(directory, 1, 20, pilot="risky", scenario="sparse", collide=True, min_range=.4, yaw=.5,
                  speed=1.0, progress=-.1)
    write_episode(directory, 2, 10, pilot="risky", collide=True, min_range=.2, final_z=.1,
                  gates=[[1.0, 0, .8], [5.0, 0, .8]], xs=(0, 2))
    write_episode(directory, 3, 10, scenario="sparse", timeout=True)
    (directory / "manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig(scenario="challenge"))}))
    return tmp_path / "set"


def test_overall_statistics(mixed):
    result = data_stats(mixed, "train")
    assert result["data"] == str(mixed) and result["split"] == "train"
    group = result["all"]
    assert set(group) == KEYS
    assert [group[k] for k in ("episodes", "transitions", "success_episodes", "collision_episodes",
                               "timeout_episodes")] == [4, 50, 1, 2, 1]
    assert group["collisions_per_10k"] == pytest.approx(400.0)
    assert group["floor_ceiling_collision_fraction"] == pytest.approx(.5)
    assert group["near_miss_0.5"] == pytest.approx(.6) and group["near_miss_0.3"] == pytest.approx(.2)
    assert group["yaw_rate_fraction"] == pytest.approx(.4)
    assert group["off_route_fraction"] == pytest.approx(.4)
    assert group["speed_mean"] == pytest.approx(.5) and group["speed_max"] == pytest.approx(1.0)
    assert group["speed_p50"] == pytest.approx(.5) and group["speed_p90"] == pytest.approx(1.0)
    assert group["gates_total"] == 2 and group["gate_passages"] == 1
    histograms = group["action_histograms"]
    assert len(histograms) == 4 and all(len(h) == 10 and sum(h) == 50 for h in histograms)
    assert histograms[3] == [0, 0, 0, 0, 0, 30, 0, 20, 0, 0]
    json.dumps(result, allow_nan=False)


def test_groups_by_pilot_and_scenario(mixed):
    result = data_stats(mixed, "train")
    assert list(result["by_pilot"]) == ["guided", "legacy", "risky"]
    assert list(result["by_scenario"]) == ["challenge", "sparse"]        # episode field first, then manifest
    risky = result["by_pilot"]["risky"]
    assert [risky["episodes"], risky["transitions"], risky["collision_episodes"]] == [2, 30, 2]
    assert risky["collisions_per_10k"] == pytest.approx(2 / 30 * 10000)
    assert risky["near_miss_0.5"] == pytest.approx(1.0) and risky["near_miss_0.3"] == pytest.approx(1 / 3)
    assert result["by_pilot"]["guided"]["floor_ceiling_collision_fraction"] is None
    assert result["by_pilot"]["legacy"]["timeout_episodes"] == 1
    assert result["by_scenario"]["sparse"]["transitions"] == 40
    assert result["by_scenario"]["challenge"]["gate_passages"] == 1
    assert result["by_scenario"]["sparse"]["gates_total"] == 0
    assert all(set(group) == KEYS for groups in (result["by_pilot"], result["by_scenario"])
               for group in groups.values())


def test_near_miss_thresholds_are_strict_and_ceiling_counts(tmp_path):
    directory = tmp_path / "set/val"
    directory.mkdir(parents=True)
    write_episode(directory, 0, 10, collide=True, min_range=.5, final_z=2.9)
    write_episode(directory, 1, 10, collide=True, min_range=.3, final_z=1.5)
    write_episode(directory, 2, 10, collide=True, min_range=.29, final_z=.19)
    write_episode(directory, 3, 10, collide=True, min_range=2.0, final_z=.2)
    group = data_stats(tmp_path / "set", "val")["all"]
    assert group["near_miss_0.5"] == pytest.approx(.5) and group["near_miss_0.3"] == pytest.approx(.25)
    assert group["floor_ceiling_collision_fraction"] == pytest.approx(.5)


def test_legacy_files_without_manifest_or_optional_fields(tmp_path):
    directory = tmp_path / "old/test"
    directory.mkdir(parents=True)
    length = 6
    obs = np.ones((length, 44), dtype=np.float32)
    ended = np.zeros(length, dtype=bool)
    ended[-1] = True
    np.savez(directory / "episode-000000.npz", observations=obs, next_observations=obs,
             actions=np.zeros((length, 4), dtype=np.float32), collisions=ended, terminated=ended,
             truncated=np.zeros(length, dtype=bool), goal_changed=np.zeros(length, dtype=bool),
             sensor_validity=np.ones((length, 32), dtype=bool), layout_id=np.array(2_000_000))
    result = data_stats(tmp_path / "old", "test")
    assert list(result["by_pilot"]) == ["legacy"] and list(result["by_scenario"]) == ["legacy"]
    group = result["all"]
    assert group["off_route_fraction"] is None and group["floor_ceiling_collision_fraction"] is None
    assert group["gates_total"] == 0 and group["gate_passages"] == 0 and group["collision_episodes"] == 1


def test_output_files_and_markdown(mixed, tmp_path):
    result = data_stats(mixed, "train", tmp_path / "stats/train.json")
    assert json.loads((tmp_path / "stats/train.json").read_text()) == result
    text = (tmp_path / "stats/train.md").read_text()
    assert text == stats_markdown(result)
    lines = text.strip().splitlines()
    assert len(lines) == 2 + 1 + 3 + 2
    assert lines[0].startswith("| group | episodes | transitions | success | collision | timeout |")
    assert lines[2].startswith("| all | 4 | 50 | 1 | 2 | 1 | 400.000 | 0.500 | 0.600 | 0.200 | 0.400 | 0.500 | 0.400 | 1/2 |")
    assert any(line.startswith("| pilot=risky | 2 | 30 | 0 | 2 | 0 |") for line in lines)
    assert any(line.startswith("| pilot=guided | 1 | 10 | 1 | 0 | 0 | 0.000 | — |") for line in lines)
    assert any(line.startswith("| scenario=challenge | 1 | 10 |") for line in lines)


def test_cli(mixed, tmp_path):
    done = subprocess.run([sys.executable, "-m", "dreamnav", "data-stats", "--data", str(mixed), "--split",
                           "train", "--output", str(tmp_path / "s.json")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["all"]["transitions"] == 50
    missing = subprocess.run([sys.executable, "-m", "dreamnav", "data-stats", "--data", str(mixed), "--split",
                              "val"], capture_output=True, text=True)
    assert missing.returncode == 2


def test_boundaries_room_height_and_vertical_speed(tmp_path):
    directory = tmp_path / "set/train"
    directory.mkdir(parents=True)
    write_episode(directory, 0, 10, progress=0.0, yaw=.2, gates=[[2.0, 0, .8], [1.0, 0, .8]], xs=(0, 2))
    write_episode(directory, 1, 10, collide=True, final_z=2.9, room=(6.0, 4.0, 3.0), vz=2.0)
    group = data_stats(tmp_path / "set", "train")["all"]
    assert group["gates_total"] == 2 and group["gate_passages"] == 1     # a gate at the path's end is not passed
    assert group["off_route_fraction"] == 0.0                            # zero progress is not off-route
    assert group["yaw_rate_fraction"] == 0.0                             # exactly 0.2 is not above 0.2
    assert group["floor_ceiling_collision_fraction"] == pytest.approx(1.0)   # ceiling from room[2], not room[1]
    assert group["speed_max"] == pytest.approx(2.0) and group["speed_mean"] == pytest.approx(1.0)
```

### Acceptance

1. `$PY -m pytest -q tests/test_datastats.py` passes; full suite passes with the T0 count + 7.
2. Known-bads, each turns at least one test red: `<` → `<=` in a near-miss; manifest scenario taking
   precedence over the episode field; `0.2` floor margin → `0.3`; `collisions.any()` → `terminated[-1]`
   for `collision_episodes`; gate rule using `<=`; `off_route_fraction` using `<= 0`; `room[1]` for the
   ceiling; speed from `observations[:, 32:34]`; yaw fraction using `>=`.
3. Live: `data-stats` on the six existing split directories (`data/flights-local`, `data/flights-challenge`
   × train/val/test) with `--output /tmp/p04-stats/<name>-<split>.json`; `episodes`, `transitions` and
   `collision_episodes` of `all` equal the manifest values for all six.
4. **Review gate 1** (Claude): create `results.md` with "Name mapping" (spec §3 plus the table above) and
   "Baseline datasets" (the six tables). State, with the numbers: (a) the base pilots' collided fraction,
   floor/ceiling fraction and `<0.3 m` fraction per scenario, and whether any V3 threshold is thereby
   meaningless; (b) `flights-challenge` off-route and near-miss coverage and the decision on T9. If (a)
   flags a threshold or (b) says build, stop and ask the user; otherwise continue.

Commits: `Add failing data-stats tests`, `Add data-stats`, `Record baseline dataset statistics`.

## T2 — Pilot registry, `risky`, `yaw` (D3, D4)

Files (Qwen): `dreamnav/pilots.py` (new), `dreamnav/data.py` (`collect` only), `dreamnav/cli.py`.
Tests (Claude): `tests/test_pilots.py`.

### Interfaces

```python
# dreamnav/pilots.py   (imports guided_action, PathPilot from .data; lidar_directions, heading_rotation from .env)
PILOT_NAMES = ("random", "guided", "astar", "risky", "yaw")
ALIASES = {"route": "astar"}

def default_pilots(scenario) -> list          # [("random", .35), ("astar" if scenario == "challenge" else "guided", .65)]
def parse_pilots(text, scenario) -> list      # None -> default_pilots(scenario)
def choose_pilot(spec, u) -> str
def make_pilot(name, env, config, seed, episode)

class RandomPilot:   label = "random";  action(obs, noise) -> noise
class BasePilot:     __init__(env, config, kind)        # kind "guided" or "astar"; label = kind
class RiskyPilot:    __init__(base, config, rng);  label = "risky";  attributes remaining, excursion, speed
class YawPilot:      __init__(base, config, rng);  label = "yaw";    attributes remaining, rate
```

Rules:

1. `parse_pilots(text, scenario)`: `text` is `name:weight` items separated by commas. Apply `ALIASES`,
   then raise `ValueError` for: empty text, an item without exactly one `:`, a name not in `PILOT_NAMES`,
   a weight that is not a float, is not finite (`math.isfinite`) or is `<= 0`, a name appearing twice after aliasing, or `astar` when
   `scenario != "challenge"`. Returns `[(name, float(weight)), ...]` in the order given; weights are not
   normalised.
2. `choose_pilot(spec, u)`: `thresholds = np.cumsum(weights) / np.sum(weights)`; return the first name
   whose threshold satisfies `u < threshold`; if none does, the last name.
3. Every pilot's `action(obs, noise)` returns the **unclipped** action; `collect` clips. `noise` is the
   main stream's current 4-vector. No pilot ever receives the main generator.
4. `BasePilot.action`: `(self.path.action(obs) if self.path else guided_action(obs, self.config)) + .2 * noise`,
   where `self.path = PathPilot(env) if kind == "astar" else None`. Keep this expression exactly: its
   float32 + float64 arithmetic is what today's data was made with.
5. `make_pilot`: `random` → `RandomPilot()`; `guided` / `astar` → `BasePilot(env, config, name)`; `risky` /
   `yaw` → the wrapper around `BasePilot(env, config, "astar" if config.scenario == "challenge" else "guided")`
   with `rng = np.random.default_rng([seed, episode])`, stored as `self.rng`.
6. `RiskyPilot.action(obs, noise)`, with `remaining = 0`, `excursion = False`, `speed = 0.0` initially:
   - if `self.remaining == 0`, draw in this order: `self.excursion = self.rng.random() < .3`;
     `self.remaining = int(self.rng.integers(10, 31))`; `self.speed = float(self.rng.uniform(.3, 1.0))`;
   - `self.remaining -= 1`;
   - `base = self.base.action(obs, noise)` — **always** called, so a `PathPilot` keeps tracking;
   - if not `self.excursion`, return `base`;
   - otherwise: `i = 8 + int(np.argmin(obs[8:24]))`; world direction `d = (lidar_directions() @ rotation.T)[i]`
     with `rotation` built from `obs[35:38]` exactly as `data.guided_action` builds it; set `d[2] = 0` and
     normalise; `command = heading_rotation(obs[37]).T @ d`; return
     `np.r_[self.speed * command[:2], 0, 0] + .2 * noise`.
7. `YawPilot.action(obs, noise)`, with `remaining = 0`, `rate = 0.0` initially: if `self.remaining == 0`,
   draw `self.rate = float(self.rng.uniform(-1, 1))` then `self.remaining = int(self.rng.integers(10, 21))`;
   `self.remaining -= 1`; `action = np.array(self.base.action(obs, noise), dtype=float)`;
   `action[3] = self.rate`; return it.
8. `collect(root, config, split="train", transitions=200_000, seed=0, pilots=None)`; `pilots` is the
   spec text or `None`. `spec = parse_pilots(pilots, config.scenario)` runs **before** the directory is
   created. Import from `.pilots` inside `collect`, never at module level (`pilots.py` imports `data.py`,
   and the wrapper-stream test replaces `pilots.make_pilot`, so it must be looked up at call time). Per episode, replace
   the three lines that set `exploratory`, `pilot` and `action` so that the main stream is consumed
   exactly as today:

   ```python
   noise = np.zeros(4)
   pilot = make_pilot(choose_pilot(spec, rng.random()), env, config, seed, episode)
   for step in range(config.max_steps):
       if step % 8 == 0:
           noise = rng.uniform(-1, 1, 4) * [1, 1, .65, .6]
       action = np.clip(pilot.action(obs, noise), -1, 1).astype(np.float32)
   ```

   `label = pilot.label` for the saved `pilot` field and `transitions_by_pilot`.
9. Manifest `pilot`: today's value (`"astar-privileged"` / `"guided-local"`) when
   `spec == default_pilots(config.scenario)`, else `"mix"`.
10. CLI: `collect --pilots TEXT` (default `None`), passed as `pilots=args.pilots`.

### Tests (literal; Claude commits these red)

```python
import json
import subprocess
import sys

import numpy as np
import pytest

from dreamnav.config import EnvConfig, layout_seed
from dreamnav.data import PathPilot, collect, guided_action, read_episodes
from dreamnav.env import DreamNavEnv, heading_rotation, lidar_directions
from dreamnav.pilots import (BasePilot, RandomPilot, RiskyPilot, YawPilot, choose_pilot, default_pilots,
                             make_pilot, parse_pilots)


class StubBase:
    label = "guided"

    def __init__(self):
        self.calls = 0

    def action(self, obs, noise):
        self.calls += 1
        return np.array([.1, .2, .3, .4]) + .2 * noise


def clear_obs(yaw=0.0):
    obs = np.zeros(44, np.float32)
    obs[:32] = 5.0
    obs[37] = yaw
    return obs


def test_default_and_parsed_specs():
    assert default_pilots("sparse") == [("random", .35), ("guided", .65)]
    assert default_pilots("challenge") == [("random", .35), ("astar", .65)]
    assert parse_pilots(None, "sparse") == default_pilots("sparse")
    assert parse_pilots("random:0.35,route:0.65", "challenge") == default_pilots("challenge")
    assert parse_pilots("risky:0.6,guided:0.2,yaw:0.2", "challenge") == [("risky", .6), ("guided", .2), ("yaw", .2)]
    assert parse_pilots("yaw:3", "sparse") == [("yaw", 3.0)]


@pytest.mark.parametrize("text", ["", "guided", "guided:x", "guided:0", "guided:-1", "warp:1", "guided:1:2",
                                  "guided:1,guided:1", "astar:1", "route:1", "guided:1,", "guided:nan",
                                  "guided:inf"])
def test_bad_specs_are_refused(text):
    with pytest.raises(ValueError):
        parse_pilots(text, "sparse")


def test_alias_duplicates_are_refused_on_challenge():
    with pytest.raises(ValueError):
        parse_pilots("route:1,astar:1", "challenge")


def test_choice_uses_cumulative_weights_in_the_order_given():
    spec = [("risky", .6), ("guided", .2), ("yaw", .2)]
    assert [choose_pilot(spec, u) for u in (0, .59, .6, .79, .81, .999999)] == [
        "risky", "risky", "guided", "guided", "yaw", "yaw"]
    assert choose_pilot(default_pilots("sparse"), .35) == "guided"
    assert choose_pilot(default_pilots("sparse"), np.nextafter(.35, 0)) == "random"
    assert choose_pilot([("guided", 2.0), ("yaw", 6.0)], .24) == "guided"
    assert choose_pilot([("guided", 2.0), ("yaw", 6.0)], .25) == "yaw"
    assert choose_pilot([("guided", 1.0)], 1.5) == "guided"


def test_random_and_base_pilots():
    noise = np.array([.5, -.5, .25, 1.0])
    assert RandomPilot().action(clear_obs(), noise) is noise and RandomPilot.label == "random"
    obs = clear_obs()
    obs[41:44] = [1.0, .5, 0]
    config = EnvConfig()
    pilot = BasePilot(None, config, "guided")
    assert pilot.label == "guided" and pilot.path is None
    assert np.array_equal(pilot.action(obs, noise), guided_action(obs, config) + .2 * noise)


def test_make_pilot_wraps_the_scenario_base_and_seeds_a_separate_stream():
    sparse = EnvConfig()
    assert isinstance(make_pilot("random", None, sparse, 3, 5), RandomPilot)
    assert make_pilot("guided", None, sparse, 3, 5).label == "guided"
    for name, kind in [("risky", RiskyPilot), ("yaw", YawPilot)]:
        pilot = make_pilot(name, None, sparse, 3, 5)
        assert isinstance(pilot, kind) and pilot.label == name
        assert isinstance(pilot.base, BasePilot) and pilot.base.label == "guided"
        assert pilot.rng.random() == np.random.default_rng([3, 5]).random()
    env = DreamNavEnv(EnvConfig(scenario="challenge"))
    try:
        env.reset(seed=900_000)
        pilot = make_pilot("risky", env, env.config, 0, 0)
        assert pilot.base.label == "astar" and isinstance(pilot.base.path, PathPilot)
        assert isinstance(make_pilot("astar", env, env.config, 0, 0).path, PathPilot)
    finally:
        env.close()


def test_excursion_flies_horizontally_toward_the_shortest_mid_ring_ray():
    base = StubBase()
    pilot = RiskyPilot(base, EnvConfig(), np.random.default_rng(0))
    noise = np.array([.5, -.5, 1.0, -1.0])
    for index, expected in [(8, [1, 0]), (10, [0, 1]), (20, [-1, 0]), (22, [0, -1])]:
        obs = clear_obs(yaw=np.pi / 2)
        obs[index] = .5
        obs[0] = obs[31] = .1                              # the +-45 degree rings are ignored
        pilot.remaining, pilot.excursion, pilot.speed = 5, True, .5
        action = pilot.action(obs, np.zeros(4))
        assert np.allclose(action, [.5 * expected[0], .5 * expected[1], 0, 0], atol=1e-6)
        pilot.remaining = 5
        assert np.allclose(pilot.action(obs, noise), action + .2 * noise, atol=1e-6)
    assert base.calls == 8 and pilot.remaining == 4


def test_risky_segments_last_one_to_three_seconds_and_three_in_ten_are_excursions():
    base = StubBase()
    pilot = RiskyPilot(base, EnvConfig(), np.random.default_rng(1))
    excursion, speed = [], []
    for _ in range(20_000):
        action = pilot.action(clear_obs(), np.zeros(4))
        excursion.append(pilot.excursion)
        speed.append(pilot.speed)
        if not pilot.excursion:
            assert np.array_equal(action, [.1, .2, .3, .4])
        else:
            assert action[2] == 0 and action[3] == 0
            assert np.linalg.norm(action[:2]) == pytest.approx(pilot.speed, abs=1e-6)
    assert base.calls == 20_000
    starts = np.r_[0, np.flatnonzero(np.diff(speed) != 0) + 1]        # speed is redrawn at every segment start
    lengths = np.diff(starts)
    assert lengths.min() == 10 and lengths.max() == 30
    assert min(speed) >= .3 and max(speed) <= 1.0
    fraction = np.mean([excursion[i] for i in starts])
    assert .25 < fraction < .35


def test_yaw_pilot_overwrites_only_the_yaw_channel_in_held_segments():
    base = StubBase()
    pilot = YawPilot(base, EnvConfig(), np.random.default_rng(2))
    noise = np.array([1.0, 1.0, 1.0, 1.0])
    actions = np.array([pilot.action(clear_obs(), noise) for _ in range(6000)])
    assert np.allclose(actions[:, :3], [.3, .4, .5]) and base.calls == 6000
    rates = actions[:, 3]
    assert rates.min() >= -1 and rates.max() <= 1 and .7 < (np.abs(rates) > .2).mean() < .9
    lengths = np.diff(np.r_[0, np.flatnonzero(np.diff(rates) != 0) + 1])
    assert lengths.min() == 10 and lengths.max() == 20


def legacy_collect(config, split, seed, episodes):
    """The action rule of collect() before the registry, kept verbatim as the reference."""
    env = DreamNavEnv(config)
    rng = np.random.default_rng(seed)
    result = []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=layout_seed(split, seed + episode))
            noise = np.zeros(4)
            exploratory = rng.random() < .35
            pilot = PathPilot(env) if config.scenario == "challenge" else None
            actions = []
            for step in range(config.max_steps):
                if step % 8 == 0:
                    noise = rng.uniform(-1, 1, 4) * [1, 1, .65, .6]
                action = noise if exploratory else (pilot.action(obs) if pilot else guided_action(obs, config)) + .2 * noise
                action = np.clip(action, -1, 1).astype(np.float32)
                obs, _, terminated, truncated, _ = env.step(action)
                actions.append(action)
                if terminated or truncated:
                    break
            result.append((np.asarray(actions), "random" if exploratory else ("astar" if pilot else "guided")))
    finally:
        env.close()
    return result


@pytest.mark.parametrize("scenario", ["sparse", "challenge"])
@pytest.mark.parametrize("explicit", [False, True])
def test_default_mix_reproduces_the_legacy_rule(tmp_path, scenario, explicit):
    config = EnvConfig(scenario=scenario, max_steps=60)
    text = {"sparse": "random:0.35,guided:0.65", "challenge": "random:0.35,route:0.65"}[scenario] if explicit else None
    manifest = collect(tmp_path, config, "train", transitions=500, seed=900_010, pilots=text)
    episodes = read_episodes(tmp_path / "train")
    expected = legacy_collect(config, "train", 900_010, len(episodes))
    base = "astar" if scenario == "challenge" else "guided"
    assert {label for _, label in expected} == {"random", base}
    for ep, (actions, label) in zip(episodes, expected):
        assert str(ep["pilot"]) == label and np.array_equal(ep["actions"], actions)
    assert manifest["pilot"] == {"sparse": "guided-local", "challenge": "astar-privileged"}[scenario]


def test_new_pilots_are_deterministic_and_labelled(tmp_path):
    config = EnvConfig(max_steps=40)
    first = collect(tmp_path / "a", config, "train", transitions=200, seed=900_020, pilots="risky:0.5,yaw:0.5")
    collect(tmp_path / "b", config, "train", transitions=200, seed=900_020, pilots="risky:0.5,yaw:0.5")
    a, b = read_episodes(tmp_path / "a/train"), read_episodes(tmp_path / "b/train")
    assert len(a) == len(b) and all(np.array_equal(x["actions"], y["actions"]) for x, y in zip(a, b))
    assert {str(ep["pilot"]) for ep in a} == {"risky", "yaw"}
    assert first["pilot"] == "mix" and set(first["transitions_by_pilot"]) == {"risky", "yaw"}
    assert all(np.abs(ep["actions"]).max() <= 1 and ep["actions"].dtype == np.float32 for ep in a)


def test_a_bad_spec_creates_nothing(tmp_path):
    with pytest.raises(ValueError):
        collect(tmp_path / "x", EnvConfig(), "train", transitions=10, pilots="astar:1")
    assert not (tmp_path / "x").exists()


def test_real_excursion_closes_on_the_nearest_surface():
    config = EnvConfig()
    env = DreamNavEnv(config)
    try:
        obs, _ = env.reset(seed=900_001)
        for _ in range(20):                                # yaw away from zero so the frames matter
            obs, *_ = env.step(np.array([0, 0, 0, 1], np.float32))
        assert abs(obs[37]) > .8
        pilot = make_pilot("risky", env, config, 0, 0)
        before = float(obs[8:24].min())
        collided = False
        for _ in range(8):
            pilot.remaining, pilot.excursion, pilot.speed = 5, True, 1.0
            action = np.clip(pilot.action(obs, np.zeros(4)), -1, 1).astype(np.float32)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                collided = bool(info["collision"])
                break
    finally:
        env.close()
    assert collided or float(obs[8:24].min()) < before - .25


def test_cli_pilots_flag(tmp_path):
    base = [sys.executable, "-m", "dreamnav", "collect", "--max-steps", "30", "--transitions", "60",
            "--seed", "900030", "--data"]
    done = subprocess.run(base + [str(tmp_path / "ok"), "--pilots", "yaw:1"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    manifest = json.loads((tmp_path / "ok/train/manifest.json").read_text())
    assert manifest["pilot"] == "mix" and set(manifest["transitions_by_pilot"]) == {"yaw"}
    bad = subprocess.run(base + [str(tmp_path / "bad"), "--pilots", "warp:1"], capture_output=True, text=True)
    assert bad.returncode == 2


def test_excursion_uses_the_full_attitude_and_the_mid_rings():
    import pybullet as p
    pilot = RiskyPilot(StubBase(), EnvConfig(), np.random.default_rng(0))
    for index in (9, 13, 18, 23):
        obs = clear_obs(yaw=.7)
        obs[35:37] = [.3, -.2]                             # roll and pitch: the rings no longer share azimuths
        obs[index] = .4
        rotation = np.asarray(p.getMatrixFromQuaternion(p.getQuaternionFromEuler(obs[35:38]))).reshape(3, 3)

        def command(ray, frame):
            d = (lidar_directions() @ frame.T)[ray]
            d[2] = 0
            return (heading_rotation(obs[37]).T @ (d / np.linalg.norm(d)))[:2]

        pilot.remaining, pilot.excursion, pilot.speed = 5, True, .5
        action = pilot.action(obs, np.zeros(4))
        assert np.allclose(action, np.r_[.5 * command(index, rotation), 0, 0], atol=1e-6)
        assert not np.allclose(command(index, rotation), command(index - 8, rotation), atol=1e-3)
        assert not np.allclose(command(index, rotation), command(index, heading_rotation(obs[37])), atol=1e-3)


def test_segment_draw_order():
    rng = np.random.default_rng([0, 0])
    excursion, remaining, speed = rng.random() < .3, int(rng.integers(10, 31)), float(rng.uniform(.3, 1.0))
    risky = RiskyPilot(StubBase(), EnvConfig(), np.random.default_rng([0, 0]))
    risky.action(clear_obs(), np.zeros(4))
    assert (risky.excursion, risky.remaining, risky.speed) == (excursion, remaining - 1, speed)
    rng = np.random.default_rng([0, 0])
    rate, remaining = float(rng.uniform(-1, 1)), int(rng.integers(10, 21))
    yaw = YawPilot(StubBase(), EnvConfig(), np.random.default_rng([0, 0]))
    assert yaw.action(clear_obs(), np.zeros(4))[3] == rate and (yaw.rate, yaw.remaining) == (rate, remaining - 1)


def test_collect_gives_every_episode_its_own_wrapper_stream(tmp_path, monkeypatch):
    import dreamnav.pilots as pilots_module
    real, seen = pilots_module.make_pilot, []

    def spy(name, env, config, seed, episode):
        seen.append((seed, episode))
        return real(name, env, config, seed, episode)

    monkeypatch.setattr(pilots_module, "make_pilot", spy)
    manifest = collect(tmp_path, EnvConfig(max_steps=10), "train", transitions=25, seed=900_050, pilots="yaw:1")
    assert manifest["episodes"] >= 3 and seen == [(900_050, k) for k in range(manifest["episodes"])]
```

`collect` must look `make_pilot` up at call time (`from .pilots import make_pilot, ...` inside `collect`,
or `pilots.make_pilot(...)`), which is what rule 8 already says; the last test depends on it.

The plan review must confirm, by running these against a reference implementation, the fixture-dependent
facts: both labels occur at seed 900010 for both scenarios; both `risky` and `yaw` occur at seed 900020;
`challenge_layout(900000)` generates; the real-excursion bound holds at layout 900001; the segment-length
extremes 10/30 and 10/20 are reached. Any that fails is fixed in the test (seed or bound), not in the rule.

### Acceptance

1. `tests/test_pilots.py` passes; full suite passes.
2. **G1**: `collect` rerun with the T0 commands into `/tmp`; `compare_episodes.py $G/collect-$s-a <new>/train`
   and the reverse direction exit 0 for both scenarios (no key added yet).
3. Known-bads, each red in a test or in G1: `<` → `<=` in `choose_pilot`; `RandomPilot` returning
   `.2 * noise`; base not called during an excursion; excursion using ray indices `0:32`; `heading_rotation(...)`
   without `.T`; excursion direction not projected (`d[2]` kept); `integers(10, 30)` in `RiskyPilot`;
   `YawPilot` drawing a new rate every step; wrapper generator seeded with `seed` only; drawing the pilot
   choice from the wrapper generator; the 8-step noise draw skipped for `random` episodes; `8 +` dropped
   from the ray index; rotation from yaw only; `RiskyPilot` drawing `remaining` before `excursion`;
   `make_pilot(..., seed, 0)` for every episode; `make_pilot(..., current_seed, episode)`; `nan` weight
   accepted.
4. **V3 (Claude, real runs)**: per scenario, `collect --seed 900100 --transitions 20000` into `/tmp` with
   `--pilots guided:1` (sparse) or `route:1` (challenge), then `risky:1`, then `yaw:1` at seeds 902000 and
   904000; `data-stats` on each. Record in `results.md`, base numbers first: collided fraction, coll/10k
   and its ratio to base, floor/ceiling fraction, `<0.3 m` fraction, `yaw_rate_fraction`, outcome mix.
   Criteria: `risky` collided fraction ≥ 0.6; ≤ 30% of its collisions floor/ceiling; `<0.3 m` fraction
   ≥ 2× base and ≥ 0.02; `yaw` fraction ≥ 0.3. A miss is reported to the user before T3; the thresholds
   are not adjusted and the pilot is not retuned without approval.

Commits: `Add failing pilot registry tests`, `Add pilot registry with risky and yaw pilots`,
`Record pilot statistics`.

## T3 — Schema 3 in `collect`, reserved-id guard (D2)

Files (Qwen): `dreamnav/config.py`, `dreamnav/data.py`, `dreamnav/cli.py`.
Tests (Claude): `tests/test_collect_metadata.py` (edited), `tests/test_reserved.py` (new).

### Interfaces

```python
# dreamnav/config.py
RESERVED_LAYOUT_IDS = (2_500_000, 3_000_000)          # half-open; phase 03 matrix, pilots and smokes
def check_not_reserved(layout_id) -> None             # ValueError containing "reserved" if lo <= id < hi

# dreamnav/data.py
STEP_KEYS = ["observations", "actions", "next_observations", "collisions", "terminated", "truncated",
             "goal_changed", "goal_progress", "sensor_validity"]
def save_episode(path, rows, env, layout_id, pilot) -> None
def collect(root, config, split="train", transitions=200_000, seed=0, pilots=None, eval_only=False)
```

1. `save_episode` is the body of today's `np.savez_compressed` call in `collect`, moved unchanged, plus one
   key: `scenario=np.array(env.config.scenario)`. `rows` maps each of `STEP_KEYS` to a list; arrays are
   `np.asarray(rows[key])`. `layout_id=np.array(layout_id)`, `pilot=np.array(pilot)`. `collect` calls it.
2. `collect` calls `check_not_reserved(current_seed)` immediately before `env.reset` for every episode.
3. The manifest is written in a `finally` block that runs after `env.close()`, also when the loop raised;
   the exception still propagates. It must not reference a variable that is unset when no episode
   finished (`info`, `truncated`). Fields: every field of today's manifest, with `schema_version: 3`, plus
   - `"mix": {"pilots": [[name, weight], ...], "scenario": config.scenario, "layout_ranges": R}` where
     `pilots` is the parsed spec as lists and `R = [[layout_seed(split, seed), layout_seed(split, seed) + episode - 1]]`
     for `episode >= 1` finished episodes, else `[]`;
   - `"eval_only": bool(eval_only) or split == "test"`;
   - `"complete": True` only if the loop ended without an exception (it says nothing about the target).
   `collect` returns the same dict it saved (lists, not tuples, so `returned == saved`).
4. CLI: `collect --eval-only` (`store_true`), passed as `eval_only=args.eval_only`.

### Tests (literal; Claude commits these red)

Edits to `tests/test_collect_metadata.py`: in `test_manifest_counts_match_a_recount` change
`saved["schema_version"] == 2` to `== 3`; rename `test_windows_load_schema_2_episodes` to
`test_windows_load_schema_3_episodes`; add `from dreamnav.config import layout_seed`, `import subprocess`
and `import sys` if absent, the `LEGACY_KEYS` constant, and:

```python
@pytest.mark.parametrize("name", list(CONFIGS))
def test_schema_3_fields(datasets, name):
    returned, saved, episodes = datasets[name]
    for ep in episodes:
        assert set(ep) == LEGACY_KEYS | {"scenario"}
        assert ep["scenario"].shape == () and str(ep["scenario"]) == name
    base = "astar" if name == "challenge" else "guided"
    assert saved["mix"] == {"pilots": [["random", .35], [base, .65]], "scenario": name,
                            "layout_ranges": [[0, len(episodes) - 1]]}
    assert saved["eval_only"] is False and saved["complete"] is True
    assert [int(ep["layout_id"]) for ep in episodes] == list(range(len(episodes)))


def test_mix_records_the_given_pilots_split_and_eval_only(tmp_path):
    saved = collect(tmp_path, EnvConfig(max_steps=20), "val", transitions=30, seed=950_000,
                    pilots="yaw:2,guided:1", eval_only=True)
    assert saved["mix"]["pilots"] == [["yaw", 2.0], ["guided", 1.0]]
    assert saved["mix"]["layout_ranges"] == [[1_950_000, 1_950_000 + saved["episodes"] - 1]]
    assert saved["eval_only"] is True and saved["pilot"] == "mix" and saved["schema_version"] == 3
    assert saved == json.loads((tmp_path / "val/manifest.json").read_text())


@pytest.mark.parametrize("failing, episodes, ranges", [(900_041, 1, [[900_040, 900_040]]), (900_040, 0, [])])
def test_an_aborted_run_leaves_a_manifest(tmp_path, monkeypatch, failing, episodes, ranges):
    import dreamnav.env as env_module
    real = env_module.challenge_layout

    def flaky(layout_id):
        if layout_id == failing:
            raise RuntimeError("no layout")
        return real(layout_id)

    monkeypatch.setattr(env_module, "challenge_layout", flaky)
    with pytest.raises(RuntimeError, match="no layout"):
        collect(tmp_path, EnvConfig(scenario="challenge", max_steps=20), "train", transitions=10_000, seed=900_040)
    saved = json.loads((tmp_path / "train/manifest.json").read_text())
    assert saved["complete"] is False and saved["episodes"] == episodes
    assert saved["mix"]["layout_ranges"] == ranges
    assert len(list((tmp_path / "train").glob("episode-*.npz"))) == episodes
    assert saved["transitions"] == (len(read_episodes(tmp_path / "train")[0]["actions"]) if episodes else 0)


def test_cli_eval_only_flag(tmp_path):
    base = [sys.executable, "-m", "dreamnav", "collect", "--max-steps", "20", "--transitions", "30", "--split",
            "val", "--seed", "950200", "--data"]
    for extra, expected in [([], False), (["--eval-only"], True)]:
        root = tmp_path / f"set{len(extra)}"
        done = subprocess.run(base + [str(root)] + extra, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        assert json.loads((root / "val/manifest.json").read_text())["eval_only"] is expected
```

New `tests/test_reserved.py`:

```python
import json

import pytest

from dreamnav.config import EnvConfig, check_not_reserved
from dreamnav.data import collect
from dreamnav.env import DreamNavEnv


def test_reserved_block_is_half_open():
    for layout_id in (0, 1_999_999, 2_000_000, 2_499_999):
        check_not_reserved(layout_id)
    for layout_id in (2_500_000, 2_500_099, 2_600_000, 2_999_999):
        with pytest.raises(ValueError, match="reserved"):
            check_not_reserved(layout_id)


def test_collect_refuses_reserved_layouts(tmp_path):
    with pytest.raises(ValueError, match="reserved"):
        collect(tmp_path, EnvConfig(max_steps=5), "test", transitions=5, seed=500_000)
    assert not list((tmp_path / "test").glob("episode-*.npz"))


def test_collect_stops_at_the_reserved_block(tmp_path):
    with pytest.raises(ValueError, match="reserved"):
        collect(tmp_path, EnvConfig(max_steps=5), "test", transitions=1000, seed=499_998)
    assert len(list((tmp_path / "test").glob("episode-*.npz"))) == 2
    saved = json.loads((tmp_path / "test/manifest.json").read_text())
    assert [saved["eval_only"], saved["complete"], saved["episodes"]] == [True, False, 2]   # test split, no flag
    assert saved["mix"]["layout_ranges"] == [[2_499_998, 2_499_999]]


def test_reserved_check_comes_before_reset(tmp_path, monkeypatch):
    def no_reset(self, *args, **kwargs):
        raise AssertionError("reset before the reserved check")

    monkeypatch.setattr(DreamNavEnv, "reset", no_reset)
    with pytest.raises(ValueError, match="reserved"):
        collect(tmp_path, EnvConfig(max_steps=5), "test", transitions=5, seed=500_000)
```

### Acceptance

1. Both test files pass; full suite passes.
2. **V1 / G1**: T0 collect commands rerun into `/tmp`; `compare_episodes.py $G/collect-$s-a <new>/train`
   exits 0 for both scenarios (golden first), and a one-off check prints, for every episode file, that
   the new key set minus the golden key set is exactly `{"scenario"}`.
3. Known-bads: manifest write left outside `finally`; `complete` always true; `layout_ranges` end off by
   one; reserved check after `env.reset`; reserved upper bound inclusive of nothing below 3 000 000
   (`<= 2_999_998`); `scenario` saved from a constant; `--eval-only` parsed but not passed on;
   `eval_only` from the flag alone.
4. Live: `$PY -m dreamnav collect --scenario challenge --data /tmp/p04-t3 --split val --seed 950100
   --transitions 2000 --pilots risky:0.6,route:0.2,yaw:0.2`, then `data-stats --data /tmp/p04-t3 --split val`
   shows three pilots and scenario `challenge`.

Commits: `Add failing schema 3 tests`, `Add schema 3 manifests and the reserved-layout guard`.

## T4 — `--val-data`, per-directory caps, training guards (D2)

Files (Qwen): `dreamnav/train.py` (`train_world` and one new helper), `dreamnav/cli.py`.
Tests (Claude): `tests/test_train_sources.py` (edited).

### Interfaces

```python
def check_training_input(directory, manifest, episodes) -> None
def train_world(data_dir, output, epochs=30, batch_size=64, length=32, seed=0, device="cpu",
                rollout_steps=5, train_transitions=None, val_data=None)
```

1. `check_training_input` raises `ValueError` naming `directory` and containing: `"test-split"` if
   `manifest.get("split") == "test"`; `"eval_only"` if `manifest.get("eval_only")` is true;
   `"incomplete"` if `manifest.get("complete") is False` (a manifest without the key is a pre-schema-3
   set and is accepted), checked in this order;
   `"test layout"` if any episode has `int(layout_id) >= 2_000_000`. It is called for every split
   directory `train_world` reads (each `DIR/train`, and each validation directory actually used), right
   after its episodes are read and before any overlap check. It receives the **uncapped** episode list:
   the guard runs before `cap_episodes`, and looks at every episode, not the first.
2. `train_transitions`: `None`, an int, or a list of ints. A list must have length 1 or
   `len(directories)`, else `ValueError("Give one cap or one per data directory.")`. A single value
   applies to every directory. `0` means no cap and is recorded as `None`; a negative value still raises
   through `cap_episodes`. `train_transitions_cap` in each source record is that directory's cap.
3. `val_data`: `None`, a path, or a list of paths.
   - `None`: behaviour, checkpoint keys and `training.json` keys exactly as today (no `val_sources`).
   - given: `DIR/val` of the `--data` directories is neither required nor read. Validation episodes are
     the concatenation of `V/val` over the `val_data` directories in order. Every `V/val` manifest must
     match the training `env_config` ignoring `scenario` (same error text as today's "beyond scenario").
     Each `--data` source record keeps all its keys with `val_episodes = val_transitions = val_layouts = 0`
     and `val_layout_ids = []`. New `val_sources`: one record per validation directory,
     `{"directory", "scenario", "val_episodes", "val_transitions", "val_layouts", "val_layout_ids"}`;
     the checkpoint stores it whole under `"val_sources"`, `training.json` without `val_layout_ids`.
     Checkpoint `val_layout_ids` is the sorted union over `val_sources`. `val_loss_by_source` is written
     only when there are two or more validation directories and is keyed by `str(V)` in order.
4. The train/validation layout-overlap check, statistics, seeding order and loaders are otherwise
   unchanged: with `val_data=None` and an int or `None` cap, G3 must hold bit for bit.
5. CLI: `--train-transitions` becomes `nargs="+"`, `type=int`, default `None`; add
   `--val-data` (`nargs="+"`, default `None`), passed as `val_data=args.val_data`.

### Tests (literal; Claude commits these red)

In `tests/test_train_sources.py`, change the helper's signature and manifest line to

```python
def write_split(root, split, lengths, scenario="sparse", first_id=0, collide=False, manifest=None, **override):
    ...
    (directory / "manifest.json").write_text(json.dumps({"env_config": config} | (manifest or {})))
```

add `from dreamnav.train import check_training_input` and append:

```python
def test_caps_per_directory_and_zero_means_no_cap(tmp_path):
    a = dataset(tmp_path / "a")
    b = dataset(tmp_path / "b", "challenge", train=(20, 20, 20, 20))
    sizes = lambda result: [[s["train_transitions"], s["train_transitions_cap"]] for s in result["data_sources"]]
    assert sizes(train_world([a, b], tmp_path / "o1", train_transitions=[50, 0], **SMALL)) == [[60, 50], [80, None]]
    assert sizes(train_world([a, b], tmp_path / "o2", train_transitions=[0, 30], **SMALL)) == [[120, None], [40, 30]]
    assert sizes(train_world([a, b], tmp_path / "o3", train_transitions=[50], **SMALL)) == [[60, 50], [60, 50]]
    assert sizes(train_world([a, b], tmp_path / "o4", train_transitions=0, **SMALL)) == [[120, None], [80, None]]
    with pytest.raises(ValueError, match="one cap or one per data directory"):
        train_world([a, b], tmp_path / "o5", train_transitions=[50, 50, 50], **SMALL)
    with pytest.raises(ValueError, match="train_transitions must be positive"):
        train_world([a, b], tmp_path / "o6", train_transitions=[50, -1], **SMALL)


def test_val_data_replaces_per_directory_validation(tmp_path):
    a = tmp_path / "a"
    write_split(a, "train", (30, 30, 30))                                    # no val/ at all
    b = dataset(tmp_path / "b", "challenge", train=(20, 20), val=(30,))
    poisoned = dict(np.load(b / "val/episode-000000.npz"))                   # b/val must never be read
    poisoned["observations"] = np.full_like(poisoned["observations"], np.nan)
    np.savez(b / "val/episode-000000.npz", **poisoned)
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    write_split(v1, "val", (30, 30), first_id=1_000_100)
    write_split(v2, "val", (30,), "challenge", first_id=1_000_200, collide=True)
    result = train_world([a, b], tmp_path / "out", val_data=[v1, v2], **SMALL)
    assert result["train_transitions"] == 130 and result["validation_transitions"] == 90
    row = result["history"][0]
    assert np.isfinite(row["val_loss"]) and list(row["val_loss_by_source"]) == [str(v1), str(v2)]
    assert all(set(source) == RECORD for source in result["data_sources"])
    assert [[s[k] for k in ("val_episodes", "val_transitions", "val_layouts")] for s in result["data_sources"]] == [
        [0, 0, 0], [0, 0, 0]]
    assert result["val_sources"] == [
        {"directory": str(v1), "scenario": "sparse", "val_episodes": 2, "val_transitions": 60, "val_layouts": 2},
        {"directory": str(v2), "scenario": "challenge", "val_episodes": 1, "val_transitions": 30, "val_layouts": 1}]
    checkpoint = torch.load(tmp_path / "out/world.pt", weights_only=True)
    assert checkpoint["val_layout_ids"] == [1_000_100, 1_000_101, 1_000_200]
    assert [s["val_layout_ids"] for s in checkpoint["data_sources"]] == [[], []]
    assert [s["val_layout_ids"] for s in checkpoint["val_sources"]] == [[1_000_100, 1_000_101], [1_000_200]]
    assert [s["directory"] for s in checkpoint["val_sources"]] == [str(v1), str(v2)]
    model, _ = load_world_model(tmp_path / "out/world.pt")
    weight = torch.tensor(result["positive_weight"])
    for directory in (v1, v2):
        loader = DataLoader(EpisodeWindows(read_episodes(directory / "val"), 8), batch_size=4)
        with torch.inference_mode():
            expected = np.mean([batch_loss(model, batch, weight, 5).item() for batch in loader])
        assert row["val_loss_by_source"][str(directory)] == pytest.approx(expected, abs=1e-6)


def test_one_val_directory_and_no_val_data(tmp_path):
    a = tmp_path / "a"
    write_split(a, "train", (30, 30))
    v = tmp_path / "v"
    write_split(v, "val", (30,), first_id=1_000_100)
    result = train_world(a, tmp_path / "out", val_data=str(v), **SMALL)
    assert set(result["history"][0]) == {"epoch", "train_loss", "val_loss"}
    assert [s["directory"] for s in result["val_sources"]] == [str(v)]
    b = tmp_path / "b"
    write_split(b, "train", (30, 30), "challenge", first_id=100)
    two = train_world([a, b], tmp_path / "two", val_data=[v], **SMALL)       # two train dirs, one val dir
    assert set(two["history"][0]) == {"epoch", "train_loss", "val_loss"}
    plain = train_world(dataset(tmp_path / "p"), tmp_path / "plain", **SMALL)
    assert "val_sources" not in plain
    assert "val_sources" not in torch.load(tmp_path / "plain/world.pt", weights_only=True)
    with pytest.raises(FileNotFoundError):
        train_world(a, tmp_path / "missing", **SMALL)                        # no val/ and no val_data


def test_val_data_must_match_the_training_configuration_and_not_overlap(tmp_path):
    a = tmp_path / "a"
    write_split(a, "train", (30, 30))
    write_split(tmp_path / "v", "val", (30,), first_id=1_000_100, max_speed_xy=0.5)
    with pytest.raises(ValueError, match="beyond scenario"):
        train_world(a, tmp_path / "o1", val_data=[tmp_path / "v"], **SMALL)
    write_split(tmp_path / "w", "val", (30,), first_id=1)
    with pytest.raises(ValueError, match="overlap"):
        train_world(a, tmp_path / "o2", val_data=[tmp_path / "w"], **SMALL)


BAD_INPUTS = [({"manifest": {"split": "test"}}, "test-split"), ({"manifest": {"eval_only": True}}, "eval_only"),
              ({"manifest": {"complete": False}}, "incomplete"), ({"first_id": 2_000_000}, "test layout")]


@pytest.mark.parametrize("bad, message", BAD_INPUTS)
@pytest.mark.parametrize("where", ["train", "own_val", "val_data"])
def test_guards_refuse_test_and_eval_only_inputs(tmp_path, where, bad, message):
    good = dataset(tmp_path / "good")
    bad_root = tmp_path / "bad"
    if where == "train":
        write_split(bad_root, "train", (30, 30), **({"first_id": 10} | bad))
        write_split(bad_root, "val", (30,), first_id=1_000_500)
        arguments = dict(data_dir=[good, bad_root])
    elif where == "own_val":
        write_split(bad_root, "train", (30, 30), first_id=10)
        write_split(bad_root, "val", (30,), **({"first_id": 1_000_500} | bad))
        arguments = dict(data_dir=[good, bad_root])
    else:
        write_split(bad_root, "val", (30,), **({"first_id": 1_000_500} | bad))
        arguments = dict(data_dir=good, val_data=[bad_root])
    with pytest.raises(ValueError, match=message) as error:
        train_world(output=tmp_path / "out", **arguments, **SMALL)
    assert str(bad_root) in str(error.value)


def test_guard_reads_every_episode_before_the_cap(tmp_path):
    a = tmp_path / "a"
    write_split(a, "train", (30, 30, 30), first_id=10)
    write_split(a, "val", (30,), first_id=1_000_500)
    last = dict(np.load(a / "train/episode-000002.npz"))                     # beyond a cap of 50
    last["layout_id"] = np.array(2_000_001)
    np.savez(a / "train/episode-000002.npz", **last)
    with pytest.raises(ValueError, match="test layout"):
        train_world(a, tmp_path / "out", train_transitions=50, **SMALL)


def test_guards_accept_schema_3_training_inputs(tmp_path):
    root = tmp_path / "a"
    write_split(root, "train", (30, 30), first_id=999_998, manifest={"split": "train", "eval_only": False, "complete": True})
    write_split(root, "val", (30,), first_id=1_999_999, manifest={"split": "val", "eval_only": False, "complete": True})
    train_world(root, tmp_path / "out", **SMALL)
    check_training_input(root / "train", {"split": "train"}, [{"layout_id": np.array(1_999_999)}])
    for manifest, episodes, message in [({"split": "test"}, [], "test-split"), ({"eval_only": True}, [], "eval_only"),
                                        ({"complete": False}, [], "incomplete"),
                                        ({}, [{"layout_id": np.array(2_000_000)}], "test layout")]:
        with pytest.raises(ValueError, match=message):
            check_training_input(root / "train", manifest, episodes)


def test_cli_accepts_caps_per_directory_and_val_data(tmp_path):
    a = dataset(tmp_path / "a")
    b = tmp_path / "b"
    write_split(b, "train", (20, 20, 20, 20), "challenge")
    v = tmp_path / "v"
    write_split(v, "val", (30,), first_id=1_000_100)
    out = tmp_path / "out"
    done = subprocess.run([sys.executable, "-m", "dreamnav", "train-world", "--data", str(a), str(b),
                           "--train-transitions", "50", "0", "--val-data", str(v), "--epochs", "1",
                           "--batch-size", "4", "--sequence-length", "8", "--output", str(out)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    saved = json.loads((out / "training.json").read_text())
    assert saved["train_transitions"] == 140 and saved["validation_transitions"] == 30
```

### Acceptance

1. `tests/test_train_sources.py` passes (the seven existing tests unedited apart from the helper); full
   suite passes.
2. **G3**: the T0 `train-world` command rerun into `/tmp`; `compare_training.py $G/train-mixed-2ep-a <new>`
   exits 0. `eval-world` rerun; `compare_forecast.py $G/forecast-local/forecast.json <new>/forecast.json`
   exits 0.
3. Known-bads: guard skipped for `val_data` directories; guard skipped for a directory's own `val/`;
   `>= 2_000_000` → `> 2_000_000`; `DIR/val` still read when `val_data` is given; cap list applied in
   reverse; `0` treated as a cap of zero; `val_loss_by_source` keyed by training directories; checkpoint
   `val_layout_ids` left as the (empty) union over `data_sources`; guard on `episodes[0]` only; guard
   called after `cap_episodes`; `val_loss_by_source` written whenever there are two training directories;
   guard message without the directory; `complete` guard dropped; a missing `complete` key refused
   (`not manifest.get("complete")`).

Commits: `Add failing training input tests`, `Add validation directories, per-directory caps and training guards`.

## T5 — Logging planner-flown episodes (D5)

Files (Qwen): `dreamnav/evaluate.py` (`run_episode`, `evaluate`, new `EpisodeLog`), `dreamnav/cli.py`.
Tests (Claude): `tests/test_evaluate_logging.py`.

### Interfaces

```python
class EpisodeLog:
    def __init__(self, root, split, config, pilot, seed=0, layout_offset=0, requested_transitions=None)
    transitions: int                                   # logged so far
    def add(self, env, steps, row) -> None
    def close(self, complete) -> dict                  # writes and returns the manifest

def run_episode(env, controller, seed, video=None, realtime=False, steps=None)
def evaluate(config, output, controllers, world=None, ppo=None, mpc_config=None, episodes=30, seed=0,
             split="test", layout_offset=0, log_episodes=None, log_transitions=None, allow_reserved=False)
```

1. `run_episode`: when `steps` is a dict, it is filled with one list per `data.STEP_KEYS` entry, appended
   once per environment step with, in order: the observation the controller acted on; the action as
   `np.clip(np.asarray(action, dtype=np.float32), -1, 1)`; `info["model_next_observation"]`;
   `info["collision"]`; `terminated`; `truncated`; `info["goal_changed"]`; `info["goal_progress"]`;
   `info["sensor_validity"]`. The action passed to `env.step` is unchanged. With `steps=None` nothing
   else in `run_episode` changes; the return value is unchanged in both cases.
2. `EpisodeLog.__init__`: `directory = Path(root) / split`, created with parents; raises the same
   `ValueError` as `collect` if it already holds `episode-*.npz`. Starts a timer.
3. `EpisodeLog.add`: `data.save_episode(directory / f"episode-{n:06d}.npz", steps, env, row["layout_id"], pilot)`
   with `n` counting from 0, then updates the counts from `row` (`collision`, `success`, `timeout`) and
   `len(steps["actions"])`, and remembers the first and last `layout_id`.
4. `EpisodeLog.close(complete)`: writes `manifest.json` with exactly these keys: `schema_version: 3`,
   `split`, `env_config`, `seed`, `layout_offset`, `pilot`, `transitions`, `requested_transitions`,
   `episodes`, `collision_episodes`, `success_episodes`, `timeout_episodes`,
   `transitions_by_pilot: {pilot: transitions}` (`{}` when no episode was logged), `seconds`,
   `mix: {"pilots": [[pilot, 1.0]], "scenario": config.scenario, "layout_ranges": [[first, last]] or []}`,
   `eval_only: split == "test"`, `complete: bool(complete)`, `note`.
5. `evaluate`:
   - episode `k` flies `layout_seed(split, layout_offset + seed + k)`; `Controller` still receives `seed`;
     `summary.json["layout_seed_start"]` is `layout_seed(split, layout_offset + seed)`.
   - unless `allow_reserved`, `config.check_not_reserved(layout_id)` is called before each `run_episode`;
     its `ValueError` is caught there and re-raised (`from None`) as a `ValueError` whose text is the
     original text followed by ` Pass --allow-reserved (allow_reserved=True) to fly it on purpose.`
     (rev 5), so the CLI's exit 2 names the flag. `config.check_not_reserved` itself and `collect`'s
     message are unchanged: `collect` has no such flag.
   - before the environment is created: `ValueError` if `log_episodes` is set with more than one
     controller, or if `log_transitions` is set without `log_episodes`, or if `log_transitions < 1`.
   - with `log_episodes`: one `EpisodeLog(log_episodes, split, config, controllers[0], seed, layout_offset, log_transitions)`;
     each episode is flown with a fresh `steps = {}` and added right after it is flown; the episode loop
     stops once `log.transitions >= log_transitions` (when given); `log.close(complete)` runs in a
     `finally`, with `complete` true only if no exception was raised.
   - without `log_episodes`, outputs are as today.
6. CLI `evaluate`: `--split` choices become `["train", "val", "test"]` (default stays `test`);
   `--layout-offset` (int, 0); `--log-episodes DIR`; `--log-transitions N` (int, default `None`);
   `--allow-reserved`. CLI `demo`: `--log-episodes DIR`; the demo passes `steps = {}` to `run_episode`
   when it is set, then `log = EpisodeLog(DIR, "test", config, args.controller, args.seed)`,
   `log.add(env, steps, result)`, `log.close(True)`.

### Tests (literal; Claude commits these red)

```python
import csv
import json
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch

from dreamnav.check import check_split
from dreamnav.config import EnvConfig, MPCConfig
import dreamnav.evaluate as evaluate_module
from dreamnav.data import STEP_KEYS, read_episodes
from dreamnav.env import DreamNavEnv
from dreamnav.evaluate import evaluate, run_episode
from dreamnav.model import GRUWorldModel
from dreamnav.train import check_training_input

LEGACY_KEYS = {"observations", "actions", "next_observations", "collisions", "terminated", "truncated",
               "goal_changed", "goal_progress", "sensor_validity", "layout_id", "timestep", "positions",
               "goals", "pilot", "room", "start", "obstacle_centers", "obstacle_halves", "gates"}
MANIFEST_KEYS = {"schema_version", "split", "env_config", "seed", "layout_offset", "pilot", "transitions",
                 "requested_transitions", "episodes", "collision_episodes", "success_episodes",
                 "timeout_episodes", "transitions_by_pilot", "seconds", "mix", "eval_only", "complete", "note"}


def csv_rows(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def test_logged_episodes_match_the_collect_schema(tmp_path):
    result = evaluate(EnvConfig(max_steps=150), tmp_path / "out", ["guided"], episodes=2, seed=3,
                      split="train", layout_offset=900_000, log_episodes=tmp_path / "log")
    directory = tmp_path / "log/train"
    episodes = read_episodes(directory)
    assert [int(ep["layout_id"]) for ep in episodes] == [900_003, 900_004]
    for ep in episodes:
        assert set(ep) == LEGACY_KEYS | {"scenario"}
        assert str(ep["pilot"]) == "guided" and str(ep["scenario"]) == "sparse"
        assert ep["actions"].dtype == np.float32 and ep["observations"].dtype == np.float32
        assert len(ep["positions"]) == len(ep["actions"]) + 1
    failures, _ = check_split(directory, "train")
    assert failures == []
    switched = [(ep, int(i)) for ep in episodes for i in np.flatnonzero(ep["goal_changed"])]
    assert switched                                              # a waypoint was reached
    for ep, i in switched:                                       # stored target keeps the old goal
        assert not np.allclose(ep["next_observations"][i, 41:], ep["observations"][i + 1, 41:])
    manifest = json.loads((directory / "manifest.json").read_text())
    assert set(manifest) == MANIFEST_KEYS
    assert [manifest[k] for k in ("schema_version", "split", "eval_only", "pilot", "seed", "layout_offset",
                                  "complete", "episodes", "requested_transitions")] == [
        3, "train", False, "guided", 3, 900_000, True, 2, None]
    assert manifest["mix"] == {"pilots": [["guided", 1.0]], "scenario": "sparse",
                               "layout_ranges": [[900_003, 900_004]]}
    total = sum(len(ep["actions"]) for ep in episodes)
    assert manifest["transitions"] == total and manifest["transitions_by_pilot"] == {"guided": total}
    assert manifest["collision_episodes"] == sum(bool(ep["collisions"][-1]) for ep in episodes)
    assert manifest["timeout_episodes"] == sum(bool(ep["truncated"][-1]) for ep in episodes)
    assert [manifest[k] for k in ("collision_episodes", "success_episodes", "timeout_episodes")] == [0, 2, 0]
    rows = csv_rows(tmp_path / "out/episodes.csv")
    assert [sum(row[k] == "True" for row in rows) for k in ("collision", "success", "timeout")] == [0, 2, 0]
    for ep in episodes:                                          # progress is the environment's, not a placeholder
        assert ep["goal_progress"].max() > 0 and len(np.unique(ep["goal_progress"])) > 1
    assert [int(row["layout_id"]) for row in rows] == [900_003, 900_004]
    assert result["layout_seed_start"] == 900_003 and result["split"] == "train"
    check_training_input(directory, manifest, episodes)


def test_test_split_logs_are_eval_only_and_refused_for_training(tmp_path):
    evaluate(EnvConfig(max_steps=5), tmp_path / "out", ["hover"], episodes=1, seed=7, log_episodes=tmp_path / "log")
    directory = tmp_path / "log/test"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["eval_only"] is True and manifest["mix"]["layout_ranges"] == [[2_000_007, 2_000_007]]
    assert [manifest[k] for k in ("collision_episodes", "success_episodes", "timeout_episodes")] == [0, 0, 1]
    with pytest.raises(ValueError, match="test-split"):
        check_training_input(directory, manifest, read_episodes(directory))


def test_log_transitions_stops_the_run(tmp_path):
    evaluate(EnvConfig(max_steps=20), tmp_path / "out", ["hover"], episodes=5, split="val",
             layout_offset=950_000, log_episodes=tmp_path / "log", log_transitions=25)
    manifest = json.loads((tmp_path / "log/val/manifest.json").read_text())
    assert [manifest["episodes"], manifest["transitions"], manifest["requested_transitions"]] == [2, 40, 25]
    assert manifest["eval_only"] is False                        # only the test split is eval-only
    assert len(csv_rows(tmp_path / "out/episodes.csv")) == 2
    evaluate(EnvConfig(max_steps=5), tmp_path / "out2", ["hover"], episodes=1, split="val",
             layout_offset=950_000, log_episodes=tmp_path / "short", log_transitions=25)
    short = json.loads((tmp_path / "short/val/manifest.json").read_text())      # episode cap before the target
    assert [short[k] for k in ("episodes", "transitions", "requested_transitions", "complete")] == [1, 5, 25, True]


def test_log_transitions_stops_exactly_at_the_limit(tmp_path):
    evaluate(EnvConfig(max_steps=20), tmp_path / "out", ["hover"], episodes=3, split="val",
             layout_offset=950_000, log_episodes=tmp_path / "log", log_transitions=20)
    manifest = json.loads((tmp_path / "log/val/manifest.json").read_text())
    assert [manifest["episodes"], manifest["transitions"]] == [1, 20]


class WildController:
    name, planner, training_transitions = "hover", None, None

    def reset(self):
        pass

    def act(self, obs):
        return np.array([2.0, -3.0, .5, 9.0])

    def update(self, obs, action, info):
        pass


def test_logged_actions_are_clipped_float32():
    env = DreamNavEnv(EnvConfig(max_steps=3))
    steps = {}
    try:
        run_episode(env, WildController(), 1_950_000, steps=steps)
    finally:
        env.close()
    assert set(steps) == set(STEP_KEYS) and len({len(values) for values in steps.values()}) == 1
    assert steps["actions"] and all(action.dtype == np.float32 for action in steps["actions"])
    assert all(np.array_equal(action, np.float32([1, -1, .5, 1])) for action in steps["actions"])


def test_layout_offset_does_not_reach_the_controller_seed(tmp_path, monkeypatch):
    real, seen = evaluate_module.Controller.__init__, []

    def spy(self, name, config, checkpoint=None, mpc_config=None, seed=0):
        seen.append(seed)
        real(self, name, config, checkpoint, mpc_config, seed)

    monkeypatch.setattr(evaluate_module.Controller, "__init__", spy)
    evaluate(EnvConfig(max_steps=3), tmp_path / "out", ["hover", "guided"], episodes=1, seed=4, split="val",
             layout_offset=950_000)
    assert seen and set(seen) == {4}


def test_logging_argument_errors(tmp_path):
    config = EnvConfig(max_steps=5)
    with pytest.raises(ValueError, match="one controller"):
        evaluate(config, tmp_path / "o1", ["guided", "hover"], episodes=1, split="val", log_episodes=tmp_path / "l1")
    assert not (tmp_path / "l1").exists()
    with pytest.raises(ValueError, match="log_episodes"):
        evaluate(config, tmp_path / "o2", ["hover"], episodes=1, split="val", log_transitions=5)
    with pytest.raises(ValueError, match="positive"):
        evaluate(config, tmp_path / "o3", ["hover"], episodes=1, split="val", log_episodes=tmp_path / "l3",
                 log_transitions=0)
    evaluate(config, tmp_path / "o4", ["hover"], episodes=1, split="val", log_episodes=tmp_path / "l4")
    with pytest.raises(ValueError, match="already contains episodes"):
        evaluate(config, tmp_path / "o5", ["hover"], episodes=1, split="val", log_episodes=tmp_path / "l4")


def test_layout_offset_without_logging(tmp_path):
    result = evaluate(EnvConfig(max_steps=5), tmp_path / "out", ["hover", "guided"], episodes=2, seed=2,
                      split="val", layout_offset=950_000)
    assert [int(row["layout_id"]) for row in csv_rows(tmp_path / "out/episodes.csv")] == [
        1_950_002, 1_950_003, 1_950_002, 1_950_003]
    assert result["layout_seed_start"] == 1_950_002
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "comparison.png", "episodes.csv", "first_course.json", "summary.json", "trajectories.npz", "trajectories.png"]


def test_reserved_layouts_need_allow_reserved(tmp_path):
    config = EnvConfig(max_steps=3)
    with pytest.raises(ValueError, match=r"reserved.*--allow-reserved \(allow_reserved=True\)"):
        evaluate(config, tmp_path / "o1", ["hover"], episodes=1, layout_offset=500_000)
    with pytest.raises(ValueError, match="reserved"):
        evaluate(config, tmp_path / "o2", ["hover"], episodes=3, seed=499_998, log_episodes=tmp_path / "log")
    manifest = json.loads((tmp_path / "log/test/manifest.json").read_text())
    assert manifest["complete"] is False and manifest["episodes"] == 2
    evaluate(config, tmp_path / "o3", ["hover"], episodes=1, layout_offset=500_000, allow_reserved=True)
    assert int(csv_rows(tmp_path / "o3/episodes.csv")[0]["layout_id"]) == 2_500_000
    with pytest.raises(ValueError, match="reserved"):            # refused before anything was logged
        evaluate(config, tmp_path / "o4", ["hover"], episodes=1, layout_offset=500_000, log_episodes=tmp_path / "empty")
    empty = json.loads((tmp_path / "empty/test/manifest.json").read_text())
    assert set(empty) == MANIFEST_KEYS
    assert [empty[k] for k in ("episodes", "transitions", "transitions_by_pilot", "complete")] == [0, 0, {}, False]
    assert empty["mix"]["layout_ranges"] == []


def test_mpc_episodes_are_logged(tmp_path):
    torch.manual_seed(0)
    checkpoint = tmp_path / "world.pt"
    torch.save({"model": GRUWorldModel().state_dict(), "env_config": asdict(EnvConfig()),
                "train_transitions": 0}, checkpoint)
    evaluate(EnvConfig(max_steps=12), tmp_path / "out", ["mpc"], world=checkpoint,
             mpc_config=MPCConfig(horizon=2, candidates=4, elites=2, iterations=1), episodes=2, split="val",
             layout_offset=950_010, log_episodes=tmp_path / "log", log_transitions=1)
    directory = tmp_path / "log/val"
    episodes = read_episodes(directory)
    assert len(episodes) == 1 and str(episodes[0]["pilot"]) == "mpc"
    assert np.abs(episodes[0]["actions"]).max() <= 1
    assert check_split(directory, "val")[0] == []


def test_cli_evaluate_and_demo_flags(tmp_path):
    done = subprocess.run([sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "guided",
                           "--episodes", "3", "--max-steps", "5", "--split", "train", "--layout-offset", "900000",
                           "--log-episodes", str(tmp_path / "log"), "--log-transitions", "8",
                           "--output", str(tmp_path / "out")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "log/train/manifest.json").read_text())["episodes"] == 2
    refused = subprocess.run([sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "hover",
                              "--episodes", "1", "--max-steps", "5", "--layout-offset", "500000",
                              "--output", str(tmp_path / "out2")], capture_output=True, text=True)
    assert refused.returncode == 2
    assert "reserved" in refused.stderr and "--allow-reserved" in refused.stderr
    allowed = subprocess.run([sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "hover",
                              "--episodes", "1", "--max-steps", "5", "--layout-offset", "500000",
                              "--allow-reserved", "--output", str(tmp_path / "out3")], capture_output=True, text=True)
    assert allowed.returncode == 0, allowed.stderr
    demo = subprocess.run([sys.executable, "-m", "dreamnav", "demo", "--controller", "guided", "--max-steps", "5",
                           "--seed", "1", "--output", str(tmp_path / "demo"),
                           "--log-episodes", str(tmp_path / "demolog")], capture_output=True, text=True)
    assert demo.returncode == 0, demo.stderr
    manifest = json.loads((tmp_path / "demolog/test/manifest.json").read_text())
    assert manifest["eval_only"] is True and manifest["mix"]["layout_ranges"] == [[2_000_001, 2_000_001]]
    assert len(read_episodes(tmp_path / "demolog/test")) == 1
```

The plan review must confirm against a reference implementation: a waypoint is reached within 150 steps
on layout 900003 or 900004 by `guided`; hover survives 20 steps on 1950000–1950001 and 5 steps on the
other layouts used; the demo renders headless in WSL.

### Acceptance

1. `tests/test_evaluate_logging.py` passes; full suite passes.
2. **V2 / G2**: T0 `evaluate` commands rerun into `/tmp`; `compare_nav_episodes.py $G/nav-$s-a/episodes.csv <new>/episodes.csv`
   exits 0 for both scenarios. `compare_forecast.py` on a rerun `eval-world` exits 0 (same file was edited).
3. Known-bads: `next_observations` taken from the environment's returned observation; logged action not
   clipped; `layout_offset` also added to the controller seed; `eval_only` true for `val`; manifest
   written outside `finally`; loop stop using `>` instead of `>=`; reserved check skipped when logging;
   `steps` shared across episodes; logged action not cast to float32; collision and timeout counters
   swapped; a timeout counted as a success; `goal_progress` logged as zeros; an empty log writing
   `{pilot: 0}` or `[[None, None]]`; the `--allow-reserved` hint dropped from the refusal.
4. Live (state ordering, run here, not deferred): per scenario,
   `$PY -m dreamnav evaluate --scenario $s --controllers mpc --world $W --split train --layout-offset 900200
   --episodes 2 --log-episodes /tmp/p04-t5-$s --output /tmp/p04-t5-out-$s`, then
   `data-stats --data /tmp/p04-t5-$s --split train`, then a 1-epoch
   `train-world --data data/flights-local /tmp/p04-t5-$s --val-data data/flights-local --train-transitions 5000 0 --output /tmp/p04-t5-train-$s`
   (exit 0, `train_transitions` = capped local + logged). Record MPC seconds per episode and per step
   (never measured before, spec E23) in `results.md`.

Commits: `Add failing episode logging tests`, `Add episode logging and layout offsets to evaluate and demo`.

## T6 — Dataset scripts and the privileged-access test (D2, D4, G5)

Files (Qwen): `scripts/merge_episodes.py`, `scripts/check_ranges.py`, `scripts/prescan_layouts.py` (all new).
Tests (Claude): `tests/test_dataset_scripts.py`, `tests/test_no_privileged_access.py` (the latter needs no
implementation and is committed green by Claude).

### Interfaces

Each script has `main(argv=None) -> int` and `if __name__ == "__main__": sys.exit(main())`, and imports
nothing from `dreamnav` except where stated.

**`merge_episodes.py SRC... --output DST`** — `merge(sources, output) -> dict`. Each `SRC` and `DST` is a
split directory (it holds `episode-*.npz` and `manifest.json`). Raises `ValueError` if: `DST` already
holds `episode-*.npz`; a source has no manifest, no episodes, or no `mix` key; the sources' `split`
differ; their `env_config` differ (this covers scenario); their `mix["pilots"]` differ; a source's `complete` is not `True`; any `layout_id`
occurs twice across all sources. Every check runs before `DST` is created: when it raises, nothing is
written and a `DST` that did not exist still does not exist. Otherwise copies the files
(`shutil.copyfile`) in source order then name order to `DST/episode-{n:06d}.npz`, `n` from 0, and writes
`DST/manifest.json`: `schema_version: 3`; `split`, `env_config`, `pilot` from the first source;
`seed: None`; sums of `transitions`, `requested_transitions` (treating `None` as 0), `episodes`,
`collision_episodes`, `success_episodes`, `timeout_episodes`, `seconds`; `transitions_by_pilot` summed
per key; `mix: {"pilots": <common>, "scenario": <common>, "layout_ranges": <concatenation in source order>}`;
`eval_only`: any source's; `complete: True`; `merged_from: [str(SRC), ...]`; `note`. Returns it.
`main` prints the manifest as JSON; a `ValueError` prints `error: <text>` and returns 1.

**`check_ranges.py [ROOT=data] [--retired DIR ...]`** — `collect_entries(root, retired=()) -> list`,
`collect_planned(root) -> list` and `find_problems(entries, planned=()) -> list[str]`.

`collect_planned` (rev 5) reads `ROOT/planned-ranges.json`: ranges that are promised to a later stage and
have no manifest yet, so that nothing else can be collected on them in the meantime. No flag selects the
file; a missing file means `[]`. The file is a JSON list of objects with exactly the keys `name` (str),
`first`, `last` (ints, full layout ids, inclusive) and `scenarios` (non-empty list of str). It returns the
parsed list unchanged, and raises `ValueError` containing `planned-ranges.json` when the content is not a
list, a row is not an object with exactly those four keys, `first` or `last` is not an `int` (a `bool`
is not an int here), `first > last`, or `scenarios` is not a non-empty list of strings. A row is removed
from the file by the commit that adds the manifest of the set collected there; from then on the manifest
protects the range.

`collect_entries` finds every `manifest.json` under `root`
(`rglob`, sorted) and returns one dict per manifest: `{"path": str(manifest's directory), "split",
"scenario": env_config["scenario"], "ranges", "retired": bool, "legacy": bool, "file_ids"}` where `legacy` is
`"mix" not in manifest` (a pre-schema-3 set) and `ranges` is
`mix["layout_ranges"]` if the manifest has `mix`, else `[[SPLIT_OFFSET[split] + seed, SPLIT_OFFSET[split] + seed + episodes - 1]]`
(`[]` when `episodes` is 0), with `SPLIT_OFFSET` imported from `dreamnav.config`; `retired` is true when
the manifest's directory is one of the `retired` directories or below one (compare resolved paths with
`Path.is_relative_to`, never string prefixes: `data/flights` does not retire `data/flights-local`;
resolve only for this comparison, `path` itself is stored unresolved). `collect_entries` raises
`ValueError` containing `"retired"` and the directory when a `retired` directory retires no entry (it is
missing, holds no manifest, or lies outside `root`): a retired set keeps its manifests so that its
ranges stay checked;
`file_ids` is the sorted list of
`int(layout_id)` of the `episode-*.npz` files next to the manifest, or `None` when there are none.
`find_problems` returns one string per problem, each naming the path(s):
1. a range with `first > last`, or not inside its split's block `[offset, offset + 1_000_000)`;
2. a range intersecting `dreamnav.config.RESERVED_LAYOUT_IDS`;
3. `file_ids` not `None` and not equal to the sorted ids covered by `ranges` (a sorted list **with
   repeats**: an id covered by two ranges appears twice, so it is never a set comparison);
4. two ranges of the same entry intersecting;
5. two entries with the same `scenario` whose ranges intersect, one line per pair naming both paths,
   **except** when both are retired, or one is retired and the other is `legacy` (the single tolerated
   case: `data/flights` and `data/flights-local` were both collected from index 0 before this phase).
   A retired entry against a schema-3 entry is a problem whether or not the retired files exist: its
   layouts were used to train and test earlier models;
6. a retired entry with `file_ids` not `None`. The line contains the path and the text
   `retired directory still holds episode files; keep only its manifest.json here and move the episode
   files outside the data root (do not delete them: they may not be reproducible from their seeds), or
   stop passing --retired for it`;
7. (rev 5) a range of an entry intersecting a planned row's `[first, last]` when the entry's `scenario` is
   in the row's `scenarios`: one line per (entry, row) pair, containing the entry's path, the word
   `planned` and the row's `name`. Retired and `legacy` entries are **not** exempt.
Retired entries are exempt from 3 and 4 only. `main` calls `collect_entries(root, retired)` and
`collect_planned(root)`, prints one line per entry (`path split scenario ranges`), one line per planned
row (`planned name scenarios [first, last]`), then the problems of `find_problems(entries, planned)`;
returns 1 if there are any, else 0; a `ValueError` from `collect_entries` or `collect_planned` prints
`error: <text>` and returns 1.

**`prescan_layouts.py --split S --start I --count N [--search 10000]`** —
`first_generable_span(split, start, count, search, generate=None) -> (int | None, list[int])`.
`generate=None` means `dreamnav.layouts.challenge_layout`, looked up at call time (`from dreamnav import
layouts` at module level, `generate = generate or layouts.challenge_layout` in the function); a layout "fails" when `generate(layout_seed(split, index))`
raises `RuntimeError`. Scan indices upward from `start`, keeping the start of the current failure-free
run; return `(run_start, failed)` as soon as the run holds `count` indices; return `(None, failed)` as
soon as `run_start > start + search`. `failed` is the sorted list of failing **indices** seen. `main`
prints `{"split", "start", "count", "span_start", "failed"}` as JSON and returns 1 when `span_start` is `None`.

### Tests (literal)

`tests/test_dataset_scripts.py` (red until the scripts exist):

```python
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from dreamnav.config import EnvConfig


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


merge_episodes, check_ranges, prescan = load("merge_episodes"), load("check_ranges"), load("prescan_layouts")


def make_set(directory, ids, split="train", scenario="sparse", files=True, **manifest):
    directory.mkdir(parents=True)
    if files:
        for n, layout_id in enumerate(ids):
            np.savez(directory / f"episode-{n:06d}.npz", actions=np.zeros((5, 4), dtype=np.float32),
                     layout_id=np.array(layout_id))
    base = {"schema_version": 3, "split": split, "env_config": asdict(EnvConfig(scenario=scenario)), "seed": 0,
            "pilot": "mix", "transitions": 5 * len(ids), "requested_transitions": 5, "episodes": len(ids),
            "collision_episodes": 1, "success_episodes": len(ids) - 1, "timeout_episodes": 0,
            "transitions_by_pilot": {"risky": 5 * len(ids)}, "seconds": 1.5,
            "mix": {"pilots": [["risky", 1.0]], "scenario": scenario, "layout_ranges": [[ids[0], ids[-1]]]},
            "eval_only": False, "complete": True}
    (directory / "manifest.json").write_text(json.dumps(base | manifest))
    return directory


def test_merge_renumbers_and_sums(tmp_path):
    a = make_set(tmp_path / "a/train", [100, 101, 102])
    b = make_set(tmp_path / "b/train", [200, 201], transitions_by_pilot={"risky": 4, "yaw": 6})
    manifest = merge_episodes.merge([b, a], tmp_path / "m/train")
    files = sorted((tmp_path / "m/train").glob("episode-*.npz"))
    assert [f.name for f in files] == [f"episode-{n:06d}.npz" for n in range(5)]
    assert [int(np.load(f)["layout_id"]) for f in files] == [200, 201, 100, 101, 102]
    assert manifest == json.loads((tmp_path / "m/train/manifest.json").read_text())
    assert [manifest[k] for k in ("schema_version", "split", "seed", "transitions", "requested_transitions",
                                  "episodes", "collision_episodes", "success_episodes", "timeout_episodes",
                                  "seconds", "eval_only", "complete")] == [3, "train", None, 25, 10, 5, 2, 3, 0, 3.0, False, True]
    assert manifest["transitions_by_pilot"] == {"risky": 19, "yaw": 6}
    assert manifest["mix"] == {"pilots": [["risky", 1.0]], "scenario": "sparse",
                               "layout_ranges": [[200, 201], [100, 102]]}
    assert manifest["merged_from"] == [str(b), str(a)]
    assert manifest["env_config"] == asdict(EnvConfig()) and manifest["pilot"] == "mix"
    assert merge_episodes.main([str(a), str(b), "--output", str(tmp_path / "m2/train")]) == 0
    c = make_set(tmp_path / "c/train", [300], eval_only=True, requested_transitions=None)
    third = merge_episodes.merge([a, c], tmp_path / "m3/train")
    assert [third["eval_only"], third["complete"], third["requested_transitions"]] == [True, True, 5]


def test_merge_refusals(tmp_path):
    a = make_set(tmp_path / "a/train", [100, 101])
    cases = {
        "duplicate": make_set(tmp_path / "dup/train", [101, 102]),
        "split": make_set(tmp_path / "val/val", [1_000_100], split="val"),
        "scenario": make_set(tmp_path / "ch/train", [300], scenario="challenge"),
        "pilots": make_set(tmp_path / "p/train", [400], mix={"pilots": [["yaw", 1.0]], "scenario": "sparse",
                                                             "layout_ranges": [[400, 400]]}),
        "empty": make_set(tmp_path / "e/train", [500], files=False),
        "incomplete": make_set(tmp_path / "i/train", [700], complete=False),
    }
    for name, other in cases.items():
        with pytest.raises(ValueError):
            merge_episodes.merge([a, other], tmp_path / f"out-{name}/train")
        assert not (tmp_path / f"out-{name}").exists(), name
    old = make_set(tmp_path / "old/train", [600])
    legacy = json.loads((old / "manifest.json").read_text())
    del legacy["mix"]
    (old / "manifest.json").write_text(json.dumps(legacy))
    with pytest.raises(ValueError):
        merge_episodes.merge([a, old], tmp_path / "out-old/train")
    (tmp_path / "nomanifest/train").mkdir(parents=True)
    with pytest.raises(ValueError):
        merge_episodes.merge([a, tmp_path / "nomanifest/train"], tmp_path / "out-nm/train")
    merge_episodes.merge([a], tmp_path / "full/train")
    with pytest.raises(ValueError):
        merge_episodes.merge([a], tmp_path / "full/train")
    assert merge_episodes.main([str(a), str(cases["duplicate"]), "--output", str(tmp_path / "out-main/train")]) == 1


def problems(root, retired=()):
    return check_ranges.find_problems(check_ranges.collect_entries(root, retired), check_ranges.collect_planned(root))


def test_ranges_clean_cases(tmp_path):
    root = tmp_path / "data"
    make_set(root / "a/train", [100, 101, 102])
    make_set(root / "b/train", [100, 101, 102], scenario="challenge")            # same ids, other scenario
    make_set(root / "c/train", [103, 104])
    make_set(root / "v/val", [1_000_100], split="val")
    old = make_set(root / "old/test", [2_000_000, 2_000_001, 2_000_002], split="test", files=False)
    legacy = json.loads((old / "manifest.json").read_text())
    del legacy["mix"]                                                             # schema <= 2: seed + episodes
    (old / "manifest.json").write_text(json.dumps(legacy))
    entries = check_ranges.collect_entries(root)
    assert [e["path"] for e in entries] == [str(root / p) for p in ("a/train", "b/train", "c/train", "old/test", "v/val")]
    by_path = {e["path"]: e for e in entries}
    assert by_path[str(root / "old/test")]["ranges"] == [[2_000_000, 2_000_002]]
    assert by_path[str(root / "old/test")]["file_ids"] is None
    assert [by_path[str(root / p)]["legacy"] for p in ("old/test", "a/train")] == [True, False]
    assert by_path[str(root / "a/train")]["file_ids"] == [100, 101, 102]
    assert by_path[str(root / "b/train")]["scenario"] == "challenge" and not by_path[str(root / "a/train")]["retired"]
    assert check_ranges.find_problems(entries) == []
    assert check_ranges.main([str(root)]) == 0


@pytest.mark.parametrize("build, words", [
    (lambda r: (make_set(r / "a/train", [100, 101, 102]), make_set(r / "b/train", [102, 103])), ["a/train", "b/train"]),
    (lambda r: make_set(r / "x/test", [2_499_999, 2_500_000], split="test"), ["x/test", "reserved"]),
    (lambda r: make_set(r / "y/val", [999_999, 1_000_000], split="val"), ["y/val"]),
    (lambda r: make_set(r / "z/train", [100, 101, 103]), ["z/train"]),               # files disagree with the range
    (lambda r: make_set(r / "w/train", [100, 101], mix={"pilots": [], "scenario": "sparse",
                                                        "layout_ranges": [[100, 101], [101, 101]]}), ["w/train"]),
    (lambda r: make_set(r / "q/train", [100, 101], mix={"pilots": [], "scenario": "sparse",
                                                        "layout_ranges": [[101, 100]]}), ["q/train"]),
])
def test_ranges_problems(tmp_path, build, words):
    root = tmp_path / "data"
    build(root)
    found = problems(root)
    assert found and all(any(word in line.replace("\\", "/") for line in found) for word in words)
    assert check_ranges.main([str(root)]) == 1


def legacy_set(directory, ids, **manifest):                  # schema <= 2: no mix, range from seed + episodes
    make_set(directory, ids, seed=ids[0], **manifest)
    saved = json.loads((directory / "manifest.json").read_text())
    del saved["mix"]
    (directory / "manifest.json").write_text(json.dumps(saved))
    return directory


def norm(lines):
    return [line.replace("\\", "/") for line in lines]


def test_retired_ranges_stay_in_the_overlap_check(tmp_path):
    root = tmp_path / "data"
    legacy_set(root / "local/train", [100, 101])
    legacy_set(root / "gone/train", [100, 101, 102], files=False)             # retired: manifest only
    assert problems(root)                                                     # two live sets on the same layouts
    assert problems(root, [root / "gone"]) == []                              # retired against a pre-schema-3 set
    assert check_ranges.main([str(root), "--retired", str(root / "gone")]) == 0
    make_set(root / "gone2/train", [100, 101], files=False)                   # schema 3: only "both retired"
    make_set(root / "gone3/train", [100, 101], files=False)                   # can excuse this pair
    retired = [root / "gone", root / "gone2", root / "gone3"]
    assert problems(root, retired) == []
    make_set(root / "new/train", [102, 103])                                  # a new set on a retired layout
    found = norm(problems(root, retired))
    assert len(found) == 1 and "gone/train" in found[0] and "new/train" in found[0]
    assert check_ranges.main([str(root), "--retired", *map(str, retired)]) == 1
    make_set(root / "gone/test", [2_500_000], split="test", files=False)
    assert len(problems(root, retired)) == 2          # retired sets answer for the reservation


def test_retired_directories_hold_no_episode_files(tmp_path):
    root = tmp_path / "data"
    make_set(root / "kept/train", [500, 501])
    assert problems(root) == []
    found = norm(problems(root, [root / "kept"]))
    assert len(found) == 1 and "kept/train" in found[0] and "retired" in found[0] and "episode files" in found[0]


def test_a_retired_directory_must_still_have_its_manifests(tmp_path, capsys):
    root = tmp_path / "data"
    make_set(root / "a/train", [100])
    (root / "emptied").mkdir()
    for missing in (root / "nowhere", root / "emptied", tmp_path / "outside"):
        with pytest.raises(ValueError, match="retired"):
            check_ranges.collect_entries(root, [missing])
    assert check_ranges.main([str(root), "--retired", str(root / "nowhere")]) == 1
    assert "error:" in capsys.readouterr().out


def test_retired_is_by_directory_not_by_name_prefix(tmp_path):
    root = tmp_path / "data"
    legacy_set(root / "flights/train", [100, 101], files=False)
    legacy_set(root / "flights-local/train", [100, 101])
    make_set(root / "other/train", [101, 102])
    entries = check_ranges.collect_entries(root, [root / "flights"])
    assert [e["path"] for e in entries] == [str(root / p) for p in ("flights/train", "flights-local/train", "other/train")]
    assert [e["retired"] for e in entries] == [True, False, False]
    assert [e["legacy"] for e in entries] == [True, True, False]
    assert len(check_ranges.find_problems(entries)) == 2                          # other against each of the two


def entry(ranges, file_ids=None, split="train"):
    return {"path": "data/x/" + split, "split": split, "scenario": "sparse", "ranges": ranges, "retired": False,
            "legacy": False, "file_ids": file_ids}


@pytest.mark.parametrize("ranges, file_ids, count", [
    ([[10, 20], [20, 30]], None, 1),                       # problem 4 alone: shared endpoint
    ([[5, 4]], None, 1),                                   # problem 1 alone: first > last
    ([[999_999, 1_000_000]], None, 1),                     # problem 1 alone: leaves the train block
    ([[10, 11], [11, 12]], [10, 11, 12], 2),               # problems 3 and 4: covered ids are [10, 11, 11, 12]
    ([[10, 12]], [10, 11, 12], 0),
])
def test_range_problems_one_at_a_time(ranges, file_ids, count):
    found = check_ranges.find_problems([entry(ranges, file_ids)])
    assert len(found) == count and all("data/x/train" in line for line in found)


FINAL = {"name": "E1 final courses", "first": 2_450_000, "last": 2_450_099, "scenarios": ["sparse", "challenge"]}


def write_planned(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    (root / "planned-ranges.json").write_text(json.dumps(rows))


def test_ranges_promised_to_a_later_stage_are_protected(tmp_path):    # name without "planned": tmp_path would match
    root = tmp_path / "data"
    make_set(root / "tc/test", [2_449_998, 2_449_999], split="test", scenario="challenge")
    make_set(root / "after/test", [2_450_100], split="test", scenario="challenge")
    assert check_ranges.collect_planned(root) == []                           # no file: nothing is planned
    write_planned(root, [FINAL])
    assert check_ranges.collect_planned(root) == [FINAL]
    assert problems(root) == [] and check_ranges.main([str(root)]) == 0       # both neighbours touch, neither enters
    make_set(root / "top/test", [2_450_000], split="test", scenario="challenge")   # a top-up's "next free index"
    found = norm(problems(root))
    assert len(found) == 1 and "top/test" in found[0] and "planned" in found[0] and "E1 final courses" in found[0]
    assert check_ranges.main([str(root)]) == 1
    assert check_ranges.find_problems(check_ranges.collect_entries(root)) == []    # the list is what protects it
    make_set(root / "end/test", [2_450_099], split="test")                    # last planned id, other listed scenario
    assert len(problems(root)) == 2
    write_planned(root, [dict(FINAL, scenarios=["challenge"])])
    found = norm(problems(root))
    assert len(found) == 1 and "top/test" in found[0]                         # sparse is not planned there now
    write_planned(root, [dict(FINAL, scenarios=["challenge"]), dict(FINAL, name="second", first=2_449_999)])
    found = norm(problems(root))                                              # one line per (entry, row) pair
    assert len(found) == 4 and sum("second" in line for line in found) == 3 and sum("tc/test" in line for line in found) == 1


def test_retired_and_legacy_sets_answer_for_planned_ranges(tmp_path):
    root = tmp_path / "data"
    write_planned(root, [FINAL])
    old = make_set(root / "old/test", [2_450_050], split="test", seed=450_050)   # schema <= 2: offset + seed
    saved = json.loads((old / "manifest.json").read_text())
    del saved["mix"]
    (old / "manifest.json").write_text(json.dumps(saved))
    make_set(root / "gone/test", [2_450_060], split="test", files=False)
    found = norm(problems(root, [root / "gone"]))
    assert len(found) == 2 and all("planned" in line for line in found)
    assert "gone/test" in found[0] and "old/test" in found[1]


@pytest.mark.parametrize("content", [
    {"name": "x", "first": 1, "last": 2, "scenarios": ["sparse"]},                      # not a list
    ["x"],                                                                               # row is not an object
    [{"name": "x", "first": 1, "last": 2}],                                              # a key is missing
    [{"name": "x", "first": 1, "last": 2, "scenarios": ["sparse"], "split": "val"}],     # an extra key
    [{"name": "x", "first": 3, "last": 2, "scenarios": ["sparse"]}],                     # first > last
    [{"name": "x", "first": "1", "last": 2, "scenarios": ["sparse"]}],
    [{"name": "x", "first": 1, "last": True, "scenarios": ["sparse"]}],
    [{"name": "x", "first": 1, "last": 2, "scenarios": []}],
    [{"name": "x", "first": 1, "last": 2, "scenarios": "sparse"}],
    [{"name": 5, "first": 1, "last": 2, "scenarios": ["sparse"]}],
])
def test_a_malformed_planned_file_is_an_error(tmp_path, capsys, content):
    root = tmp_path / "data"
    make_set(root / "a/train", [100])
    write_planned(root, content)
    with pytest.raises(ValueError, match="planned-ranges.json"):
        check_ranges.collect_planned(root)
    assert check_ranges.main([str(root)]) == 1
    assert "error:" in capsys.readouterr().out


def test_a_single_id_planned_range_is_valid(tmp_path):
    root = tmp_path / "data"
    row = {"name": "one", "first": 100, "last": 100, "scenarios": ["sparse"]}
    write_planned(root, [row])
    make_set(root / "a/train", [99, 100])
    assert check_ranges.collect_planned(root) == [row] and len(problems(root)) == 1


def test_prescan_main_fails_without_a_span(monkeypatch, capsys):
    import dreamnav.layouts as layouts_module

    def never(layout_id):
        raise RuntimeError("no layout")

    monkeypatch.setattr(layouts_module, "challenge_layout", never)
    assert prescan.main(["--split", "train", "--start", "900000", "--count", "3", "--search", "0"]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["span_start"] is None and printed["failed"] == [900_000]


def test_prescan_finds_the_first_failure_free_span():
    def generate(layout_id):
        if layout_id in (1_000_105, 1_000_130):
            raise RuntimeError("no layout")

    assert prescan.first_generable_span("val", 100, 5, 1000, generate) == (100, [])
    assert prescan.first_generable_span("val", 100, 6, 1000, generate) == (106, [105])
    assert prescan.first_generable_span("val", 100, 24, 1000, generate) == (106, [105])
    assert prescan.first_generable_span("val", 100, 25, 1000, generate) == (131, [105, 130])
    assert prescan.first_generable_span("val", 100, 6, 5, generate) == (None, [105])
    assert prescan.first_generable_span("val", 100, 6, 6, generate) == (106, [105])
    assert prescan.first_generable_span("train", 100, 50, 10, generate) == (100, [])


def test_prescan_main_on_real_layouts(capsys):
    assert prescan.main(["--split", "train", "--start", "900000", "--count", "3"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["span_start"] is not None and printed["count"] == 3 and printed["split"] == "train"
```

`tests/test_no_privileged_access.py` (Claude, green on commit; AST, not regex):

```python
import ast
from pathlib import Path

FORBIDDEN = {"obstacles", "paths", "gates", "_boxes"}
ROOT = Path(__file__).parents[1] / "dreamnav"


def forbidden_attributes(source, class_name):
    tree = ast.parse(source)
    classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == class_name]
    assert len(classes) == 1
    return sorted({node.attr for node in ast.walk(classes[0]) if isinstance(node, ast.Attribute)} & FORBIDDEN)


def test_the_scan_catches_a_known_bad_class_and_passes_a_known_good_one():
    bad = "class Controller:\n    def act(self, obs):\n        return len(self.env.obstacles) + len(env.paths)\n"
    good = "class Controller:\n    def act(self, obs):\n        return obs\n\ndef plot(env):\n    return env.obstacles\n"
    assert forbidden_attributes(bad, "Controller") == ["obstacles", "paths"]
    assert forbidden_attributes(good, "Controller") == []


def test_controller_and_planner_never_read_the_map():
    assert forbidden_attributes((ROOT / "evaluate.py").read_text(), "Controller") == []
    assert forbidden_attributes((ROOT / "planner.py").read_text(), "CEMPlanner") == []
```

### Acceptance

1. Both test files pass; full suite passes.
2. **G5 on today's data**: `$PY scripts/check_ranges.py data --retired data/flights` exits 0 and lists nine
   entries; without `--retired` it exits 1 naming `data/flights` and `data/flights-local`.
3. Known-bads: merge copying in name order across sources; duplicate check per source only; `layout_ranges`
   sorted instead of concatenated; range intersection test missing the shared-endpoint case; scenario
   ignored in problem 5; retired entries exempt from problem 2; prescan returning the first non-failing
   index instead of the start of a full span; prescan's search bound off by one; problem 4 dropped;
   `first > last` check dropped; upper block bound dropped; covered ids compared as a set; merged
   `eval_only` constant `False`; `None + int` in `requested_transitions`; `DST.mkdir` before the checks; an incomplete source merged;
   `--retired` matched by string prefix; retired entries left out of problem 5 (rev 2 rule);
   retired against `legacy` reported; two retired entries reported; `legacy` alone exempting a pair;
   problem 6 dropped; a `--retired` directory without manifests accepted; prescan `main` returning 0 with `span_start` `None`;
   (rev 5) `main` not passing the planned rows to `find_problems`; a missing `planned-ranges.json` raising;
   problem 7 missing each shared endpoint (first, last); problem 7 ignoring `scenarios`; retired entries
   exempt from problem 7; `legacy` entries exempt from problem 7; `first > last` accepted in the file;
   extra keys accepted; `bool` accepted as an id; one line per entry instead of per (entry, row) pair.
5. (rev 5) With the T7 `data/planned-ranges.json` in place, a scratch copy of `data/` given a challenge test
   manifest whose `layout_ranges` is `[[2449990, 2450000]]` makes `check_ranges.py` exit 1 naming the
   stage E row; `[[2449990, 2449999]]` exits 0.
4. **D4 `route`**: `tests/test_pilot.py::test_pilot_completes_real_layouts` still passes, and the T2 V3 run
   with `route:1` reports its success fraction next to phase 01's 97/100 in `results.md`.

Commits: `Add privileged-access test`, `Add failing dataset script tests`, `Add merge, range-check and pre-scan scripts`.

## T7 — Ranges and collections (Claude; D6, D7)

Directories are one scenario each: `data/<set>-<scenario>/<split>/`, with `<set>` and index starts from
spec §5. `W` is the baseline checkpoint; planner settings are the defaults.

1. **Pre-scan** (challenge starts only): `prescan_layouts.py --split <s> --start <start> --count <n>` with
   `n` = 3000 for `train-collision`, `val-challenge-v2`, `test-challenge-v2`; 5000 for `mpc-train`; 1000
   for `val-mpc`, `test-mpc`; 4999 for `test-collision` (445000–449999); 50 for 350000 and 100 for 450000
   (stage E courses, reserved now). A start that moves is recorded; `span_start = None` stops the phase.
   A `test-collision` challenge start that moves shrinks its block (its end stays 449999); a stage E
   start that moves is what step 2 writes into the planned file.
2. **`data/planned-ranges.json`** (rev 5), written and committed before any collection of this task, with
   `!data/planned-ranges.json` added to `.gitignore` (`git check-ignore data/planned-ranges.json` exits 1).
   Two rows, both with `"scenarios": ["sparse", "challenge"]`: `E1 selection courses (stage E)`
   1350000–1350049 and `E1 final courses (stage E)` 2450000–2450099 (or the spans the pre-scan moved them
   to, same lengths). `seed-ranges.md` alone protected nothing: `check_ranges.py` reads manifests, and
   these two ranges have none until stage E. Stage E deletes a row in the commit that adds the manifest
   collected there. Commit: `Reserve stage E layout ranges`.
   **`seed-ranges.md`**: reserved ranges first (2500000–2599999, 2600000–2999999; the phase 03 files give
   no upper end, so the whole block is reserved), then used ranges, one row per directory and never
   dropped when a directory is retired: `data/flights` (sparse, **retired**, raw data deleted) train 0–1533,
   val 1000000–1000147, test 2000000–2000157; `data/flights-local` (sparse) train 0–1528, val
   1000000–1000155, test 2000000–2000136; `data/flights-challenge` train 0–1325, val 1000000–1000132,
   test 2000000–2000126; no new range of either scenario may enter train 0–1533, val 1000000–1000155 or
   test 2000000–2000157. Then every range of this plan with purpose (train / val / eval-only) and, after
   each collection, its exact end. Smoke and timing ranges (900000+, 950000+) are listed as such.
3. **Timing runs** before any planner-flown collection: 5 episodes per scenario with
   `evaluate --controllers mpc --world $W --split train --layout-offset 900300 --log-episodes /tmp/...`.
   Write transitions/s and the estimate for 140k planner-flown transitions to `results.md`. `nproc` decides
   the worker count. If a single set would exceed one hour, it is split into workers of disjoint index
   blocks (`--layout-offset` = start + 1000·w − w, `--seed w`, `--episodes` ≤ 1000) and merged with
   `merge_episodes.py`.
4. **Scripted sets** (`collect --seed <start>`; base = `guided` on sparse, `route` on challenge):

   | Set | Split | Pilots | Transitions per scenario |
   |---|---|---|---|
   | `val-sparse-v2`, `val-challenge-v2` | val | default | 20000 |
   | `test-sparse-v2`, `test-challenge-v2` | test | default | 20000 |
   | `test-collision` | test | `risky:1` | sized from T2's measured collided fraction for ≥ 150 events each; if the total is under 300, topped up from the set's next unused index **inside its own block** (sparse 440000–444999, challenge 445000–449999; `--seed <next>` with `--transitions` sized so that, at the shortest episode seen so far, the run cannot pass the block's last index) and merged. A block that runs out ends the top-up: the shortfall is reported in `results.md`, and no index at or above 450000 is ever used (rev 5) |
   | `train-collision` | train | `risky:0.6,<base>:0.2,yaw:0.2` | 50000 |

5. **Planner-flown sets** (`evaluate --controllers mpc --world $W --split <s> --layout-offset <start>
   --log-episodes data/<set>-<scenario> --log-transitions <N> --episodes <cap> --output /tmp/...`):
   `val-mpc` and `test-mpc` N = 10000, cap 1000; `mpc-train` N = 50000, cap 5000. A set that hits its cap
   is kept and its count reported.
6. After each set: `data-stats` (tables to `results.md`, "New datasets", next to the baseline rows),
   `check_ranges.py data --retired data/flights` exits 0, `git check-ignore` confirms the `.npz` files are
   ignored, and the manifest is committed.
7. **V5**: collision events over `val-sparse-v2` + `val-challenge-v2` + `val-mpc-*` ≥ 100. If short,
   extend `val-mpc` (its next unused index inside its own block, sparse 320000–329999 or challenge
   330000–339999, merged), never with `risky` data. Every top-up, here and in step 4, is followed by
   step 6's `check_ranges.py` before its manifest is committed; a problem 7 line means the set is
   deleted and recollected, not that the planned row is edited.
8. `check-data` cannot run on these single-split directories (it requires all three splits); instead
   `check.check_split` is run on each new split directory from a one-off script and must return no failures.

Commits: one per set (`Add <set> manifests`), then `Record new dataset statistics and seed ranges`.

## T8 — Gates, smokes, docs, merge, handoff (Claude)

1. Gates after the last code change: full `$PY -m pytest -q`; `dreamnav smoke --output /tmp/p04-smoke`;
   G1 (both scenarios), G2 (both), G3 (training and forecast), G5, G6 (`git check-ignore` on one new
   `.npz`; `git status --porcelain -- data` shows manifests only).
2. Smokes, spec §10 stage D, real WSL runs, each recorded in `results.md` with what was actually seen:
   (1) `collect` 2k train transitions with `risky:1`, `yaw:1` and default on both scenarios at 900400+,
   `data-stats` on each; (2) the T5 live run repeated at merge-candidate HEAD; (3) 1-epoch `train-world`
   on `data/flights-local` plus the train-only `data/train-collision-sparse` with `--val-data data/val-sparse-v2`;
   (4) `train-world --data data/flights-local --val-data data/test-sparse-v2` and `--data data/test-mpc-sparse`
   must refuse; (4b) `collect --split test --seed 500000` and `evaluate --layout-offset 500000` must refuse.
   A fix found here is TDD'd, committed at once and the smoke rerun.
3. README: `data-stats`, `--pilots`, `--eval-only`, `--val-data`, per-directory `--train-transitions`,
   `--log-episodes`, `--log-transitions`, `--layout-offset`, `--allow-reserved`, the three scripts,
   `data/planned-ranges.json`. Rev 5, its own README paragraph next to the `evaluate` commands, in these
   words or closer to the final behaviour: "`evaluate` and `collect` refuse layout ids 2500000–2999999
   (reserved for the phase 03 navigation matrix, its pilots and smokes). `evaluate` exits 2 with
   `... reserved ... Pass --allow-reserved`; that is the guard, not a bug. Every phase 03 command that
   flies those layouts (`--layout-offset 500000` and up on the test split, or `allow_reserved=True` from
   Python) needs `--allow-reserved` from this phase on." The same note is at the top of the phase 03 plan
   and spec on `phase/navigation-evaluation` (added with rev 5); when phase 03's plan is revised after
   this phase, its runner script, T1 smoke and tests take the flag.
4. Merge `data/phase-04` into local `main` (no push). Update the phase memory and the continuation note.
   Stage W's plan is written next and needs its own approval.

## T9 — `route-perturbed` and `train-recovery` (conditional)

Skipped unless gate 1 (T1 acceptance 4) decides otherwise. If skipped, `results.md` records the
`flights-challenge` off-route and near-miss numbers that justify it. If built, a plan addendum with its own
interfaces, tests and approval comes first; index start 140000.

## Rev 2 verification

Run on 2026-11-26 in a WSL scratch copy (`/tmp/p04-review`, import path checked on every run), with the
literal test blocks extracted from this file and the reviewer's reference implementation updated for
the rev 2 rules (`math.isfinite` on weights, `eval_only = flag or split == "test"`, resolved-path
`retired`, call-time `challenge_layout`):

- Reference implementation: 201 passed, 0 failed (rev 1: 182; pre-existing suite: 104). No test needed
  correcting; the fixture-dependent values asked about (float32 yaw boundary, excursion asserts at rings
  9/13/18/23, three episodes at seed 900050, guided counters on 900003/900004, hover `[0, 0, 1]`) hold.
- 108 mutants (the 67 caught in rev 1, the 7 surviving plan known-bads, the 27 other survivors, the new
  rev 2 known-bads): 107 killed, 1 survived — `np.savez` for `savez_compressed`, not folded by design.
- Gates on the updated reference: G1 sparse and challenge identical to golden; G3 training compare
  identical; G5 with `--retired data/flights` rc 0 (nine entries), without it rc 1.
- Three tests depended on choices the Interfaces text left open; the text is now explicit (no test
  changed): `yaw_rate_fraction` compares in float32; `make_pilot` is imported inside `collect`; `path`
  is stored unresolved.
- Thin margin, accepted: T2 excursion ring 13 differs from the yaw-only rotation by 0.0025 against
  atol 1e-3.
- Not run here: G2 and the forecast half of G3 (untouched by the rev 2 rules); G1 in the reverse
  direction; the rev 1 fixture-fact battery beyond the items above; other numpy versions for the
  float32 boundary.

## Rev 3 (2026-11-26, user decisions 4, 6, 7)

- Decision 4: `data/flights` holds manifests only (0 episode files); phase 02's base data is
  `data/flights-local` (`runs/world-matrix/*/seed0/training.json` `data_sources`), so W5's "all existing
  sparse" is unaffected by retiring it. T7 step 2 keeps its ranges in `seed-ranges.md` by name.
- Decision 6: `complete` means "finished writing without an exception". `check_training_input` and
  `merge` now refuse `complete: false`; a missing key (pre-schema-3) is accepted for training.
- Decision 7: unchanged; merge already refuses sources without `mix` (`test_merge_refusals`, `old`).

Verified the same day on the reference (`/tmp/p04-rev3`, import path checked): the rev 3 tests are red on
the rev 2 reference (5 failures: the three `incomplete` guard cases, the schema-3 accept test, merge
refusals), 204 passed with the two guards added (201 + the three new parametrised cases); mutants
"missing `complete` key refused" (24 failures) and "incomplete source merged" (1 failure) are killed.
The episode-cap shortfall assert (`[1, 5, 25, True]`) passed on the unchanged reference `evaluate.py`.

## Rev 4 (2026-11-26, user decision 4 follow-up)

`check_ranges.py`: a retired directory's ranges stay in the overlap check (tolerated only against another
retired entry or a pre-schema-3 entry), a retired directory must hold no episode files (problem 6), and a
`--retired` directory without manifests is an error. `data/flights` stays retired: it has no episode
files, and phase 02's base data is `data/flights-local`, so nothing W5 needs is affected. It cannot be
promised reproducible from the README commands (`flights-local`, collected from the same seeds in
phase 01, has 1529 train episodes against its 1534), so the problem 6 text says "move", not "regenerate".
No archive path was added: files moved outside the data root are simply not scanned.

Verified the same day on the reference (`/tmp/p04-rev4`, import path checked): the rev 4 tests are red on
the rev 3 reference (5 failures), 206 passed with the rev 4 `check_ranges.py`; eight mutants killed
(retired left out of problem 5; retired against legacy reported; two retired reported; `legacy` alone
exempting; two legacy sets exempt; problem 6 dropped; missing retired directory accepted; retired by
prefix). G5 on the real `data/`: rc 0 with `--retired data/flights`, rc 1 without.

## Rev 5 (2026-11-26, user fixes at plan approval)

The plan was approved with three fixes, all folded in before T0:

1. **Baseline commit.** The header said `main` @ `7b323e3`, T0 said `3226aa9`. They are the same code:
   `git diff --stat 3226aa9 7b323e3` names only `docs/phases/04-data-and-world-model/spec.md`, and
   `HEAD:dreamnav` and `7b323e3:dreamnav` are the same tree (`f6230d4`). T0 now names `7b323e3`, refuses
   to start if anything outside `docs/` differs from it, and records both commits and both trees in
   `$G/BASELINE`.
2. **Stage E ranges.** `check_ranges.py` reads `ROOT/planned-ranges.json` (T6, problem 7); T7 writes the
   two E1 rows before any collection; the `test-collision` and `val-mpc` top-ups stay inside their own
   blocks. Both halves of the suggested fix were taken: the list is what fails a gate, the cap is what
   keeps the gate from firing.
3. **`--allow-reserved`.** The README paragraph is specified in T8 step 3; the note is at the top of the
   phase 03 plan and spec on `phase/navigation-evaluation`. Beyond what was asked: `evaluate`'s refusal
   now names the flag itself (T5 item 5), so exit 2 explains the rerun without the README.

Verified the same day on the reference (`/tmp/p04-rev5`, import path checked): the rev 5 tests are red on
the rev 4 reference (23 failures: the 13 new cases, the two `--allow-reserved` hint tests, and the eight
existing tests that go through the `problems` helper, which now calls `collect_planned`); 219 passed with
the rev 5 `check_ranges.py` and `evaluate.py` (206 + 13). Fifteen mutants killed: `main` ignoring the
planned rows; a missing file raising; each shared endpoint of problem 7; `scenarios` ignored; retired
exempt; `legacy` exempt; `first > last` accepted; extra keys accepted; `bool` accepted as an id; one row
only per entry; empty `scenarios` accepted; `name` unchecked; hint dropped; hint without the Python
argument name. On copies of the real manifests with the two E1 rows: rc 0 with `--retired data/flights`;
a challenge test manifest ending at 2449999 keeps rc 0, one ending at 2450000 gives rc 1 naming
`E1 final courses (stage E)`. The T0 baseline lines were run in WSL git as written (rc 0, equal trees).
