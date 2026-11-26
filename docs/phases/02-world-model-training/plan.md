# Phase 02 — World-model training (plan, rev 2)

Implements `spec.md` rev 2 on branch `phase/world-model-training`. Status column is the phase state;
update it as tasks close (never re-derive from `git log`).

| Task | What | Executor | Status |
|---|---|---|---|
| T0 | Goldens and compare scripts (G1, G2) | Claude | done 2026-11-26 (acceptance 1–5 shown) |
| T1 | `cap_episodes` + multi-directory `train_world` + CLI | Qwen, Claude-written tests | done 2026-11-26 (first Qwen diff accepted; 82 passed, G1 exit 0, mixed smoke, 9/9 known-bads killed) |
| T2 | Physical-unit errors and base-rate Brier in `evaluate_world` | Qwen, Claude-written tests | done 2026-11-26 (first Qwen diff accepted; G2 exit 0 on both, 3/3 known-bads killed) |
| T3 | `scripts/world_matrix.py` (table, predictions, figures) | Qwen, Claude-written tests | done 2026-11-26 (first Qwen diff accepted; 104 passed, 10/10 known-bads killed) |
| T4 | Run scripts, `.gitignore`, the fifteen training runs, extension decision | Claude | done 2026-11-26 (extension fired: `base-half/seed0` best epoch 30, all fifteen rerun at 60; determinism rerun identical at 30 and 60) |
| T5 | The 32 evaluations, matrix, results | Claude | done 2026-11-26 (32 forecasts, shipped rows identical to goldens, 128 cells; Q1–Q4b and Q6 pass, Q5 fails; `val_loss.png` widened) |
| T6 | Gates, smokes, docs, merge, handoff | Claude | done 2026-11-26 (104 passed, smoke, G1, G2, G4 + known-bad, §8.5 and §8.6 recorded in `results.md`; merged to local `main`, not pushed) |

Riskiest first: T1 changes the training path every later task depends on. Droppable, in this order if
time runs out: figure 1 (validation-loss panels), then figures 2–3. `matrix.json`, the tables and
every prediction verdict are not droppable.

Two deviations from spec rev 2, both approved by the user with this plan on 2026-11-26:

- §3.1.3: per-directory layout-ID lists go in the checkpoint only, not in `training.json` (fifteen
  committed files would each carry ~3,000 lines of IDs). `training.json` records layout **counts**
  (`train_layouts`, `val_layouts`) instead, which is what §3.2 needs.
- Committed size: per-run `forecast.png` / `forecast_example.png` under `runs/world-matrix/` are
  git-ignored (the three matrix figures replace them). With them the commit would be about 11.7 MB
  against the spec's "about 6 MB"; without them about 6.5 MB.

## Review fold-in (rev 1 → rev 2)

Two independent adversarial reviews ran the rev 1 tests against a reference implementation written
from the Interfaces text (all green, no arithmetic error) and then ran mutation batteries. Every
blocker was a wrong diff that stayed green. Reports: `..\.claude\plan-review-p02.md` and
`..\.claude\plan-review-p02-first.md` (outside the repo). The rev 2 tests in this file were re-run
against the reference implementation after folding (see "Rev 2 verification" at the end).

| Finding | Fix in this revision |
|---|---|
| "Cap also applied to val" could not go red | T1 two-directory test uses three val episodes (90 > cap 50) |
| Capped-out episodes could still feed windows / `pos_weight` | T1 test poisons the dropped episode with NaN and collisions; pins positives and weight |
| By-source losses could be attached to the wrong directory | T1 test recomputes each directory's loss from the saved checkpoint |
| Single-directory RNG rule stated nowhere | T1 step 5 sentence; G1 known-bad added to T1 acceptance 7 |
| Negative cap accepted; ID lists could leak into `training.json`; overlap check unpinned | T1 tests: `(0, -5)` loop, exact source-record key sets, overlap test |
| T2 could not tell model from persistence, or physical from normalised units | T2 fixture uses `std = 2` and a bias drift on all three groups |
| "Horizon 1 instead of 10" could not go red; Q1 at one horizon survived | T3 `cells()` gives horizons other than 10 a different skill; `test_q1_reads_every_horizon` |
| Q1/Q5 over out-of-domain rows survived | T3 out-of-domain collision rows in the fixture; three negative out-of-domain skill cases |
| Q2 on the seed mean, Q6 skipping the base test set, Q6 threshold drift survived | T3 `GOOD` base/base reordered; cases `[.155]`, `challenge-half`/`base`, `.0525` |
| `shipped/` read path never exercised | T3 collect test writes a `shipped/` tree |
| T3 Interfaces left bool type, ordering, `best_val_loss`, histories, missing inputs open | T3 "Rules" list |
| Bare `pytest` in a scratch copy tests the working tree (editable install) | Conventions: `$PY -m pytest`, import-path check |
| G1 golden never shown reproducible | T0 acceptance 2 |
| `smoke` not rerun after T2; pytest count unstated | T6.1 |
| Run script hid failures, blocked reruns; `train.log` / `_epochs30` commit rules | T4.1–T4.5 |
| Stale acceptance after a 60-epoch extension; best-epoch-60 rule | T4.3–T4.5 |
| `state_normalized_rmse`, `val_loss_by_source`, layout counts had no home | T3 cell key, T5.4, T1 source record |
| Parked data shows tracked manifests as deleted | Conventions |
| Thin hand check in T5 | T5.4 names Q2 and Q5 and the row counts |

Declared untested by design: the exact boundaries of Q2, Q3, Q4 (`>=` against `>` on a table sitting
exactly on the threshold; float subtraction makes such a fixture unreliable).

## Conventions (every task)

- Everything runs in WSL Ubuntu from the repo root `/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project`
  with `PY=~/venvs/dreamnav/bin/python`. From Windows, put the commands in a `.sh` file and run
  `wsl -d Ubuntu -- bash <file>` (from PowerShell; Git Bash rewrites the `/mnt/...` path).
- Tests are always run as `$PY -m pytest -q` from the root of the tree under test, never bare `pytest`:
  `dreamnav` is an editable install of the working tree, so bare `pytest` and the `dreamnav` console
  script import the working tree from anywhere. Every scratch-copy run first prints
  `$PY -c "import dreamnav; print(dreamnav.__file__)"` from the scratch root, and the path must start
  with the scratch root. In a scratch copy use `$PY -m dreamnav`. A scratch copy has no `data/`: pass
  the working tree's absolute data path, quoted (`&` in the path), and `--output` under `/tmp`.
- Goldens live in WSL `~/dreamnav-golden/p02/`, outside the repo.
- Every `demo`, `evaluate`, `eval-world`, `smoke` and scratch `train-world` call names `--output`
  (and `--video`) under `/tmp` unless the task says `runs/world-matrix/`.
- Delegation (T1–T3): Claude commits the failing tests first. Before delegating, move
  `data/flights-local` and `data/flights-challenge` to `C:\Users\Palomar\Desktop\RL&OC\Project\_parked\`
  and `runs/world-matrix` (if present) with them; restore after the diff is back. Tracked manifests
  show as deleted while parked: no commit while data is parked, and after restoring
  `git status --porcelain -- data runs` must be empty before anything else. The Qwen sandbox has
  no torch or pybullet: it does not run tests; Claude runs the tests in WSL on the returned diff.
- Qwen may edit only the files a task lists under "Files". A diff touching anything else, or any test
  file, is rejected. One re-delegation with a tighter block, then Claude takes over and records it here.
- Commits: one line, no trailers. `Add failing <x> tests`, then `Add <x>`.

## T0 — Goldens and compare scripts (Claude)

At `7a0a373` code (no `dreamnav/` change yet):

```bash
G=~/dreamnav-golden/p02; mkdir -p $G
$PY -m dreamnav train-world --data data/flights-local --epochs 2 --output $G/train-base-2ep
$PY -m dreamnav train-world --data data/flights-local --epochs 2 --output $G/train-base-2ep-b
for t in local challenge; do
  $PY -m dreamnav eval-world --world runs/world/world.pt --data data/flights-$t --split test \
      --max-windows 100000 --output $G/shipped-forecast-$t
done
$PY -m dreamnav eval-world --world runs/world/world.pt --data data/flights-local --split test \
    --max-windows 100000 --output $G/shipped-forecast-local-b
```

Write two scripts:

- `scripts/compare_training.py GOLDEN_DIR NEW_DIR` — exit 0 only if `training.json["history"]` rows are
  equal on `epoch`, `train_loss`, `val_loss` (exact float equality) and every tensor in
  `world.pt["model"]` is bit-equal (`torch.equal`). Prints the first difference.
- `scripts/compare_forecast.py GOLDEN_JSON NEW_JSON` — exit 0 only if every key present in the golden,
  recursively, exists in the new file with an equal value. Extra keys in the new file are allowed.

Acceptance (all must be shown, not assumed):

1. `compare_training.py $G/train-base-2ep $G/train-base-2ep` exits 0.
2. The goldens are reproducible: `compare_training.py $G/train-base-2ep $G/train-base-2ep-b` exits 0 and
   `compare_forecast.py` of `shipped-forecast-local` against `shipped-forecast-local-b` exits 0, both ways.
   If either differs, stop: G1/G2 as specified cannot be used and the user is told before T1.
3. Known-bad for G1: in a scratch copy of the repo under `/tmp`, change `shuffle=True` to
   `shuffle=False` in `train.py::train_world`'s `train_loader`, rerun the 2-epoch command there, and
   `compare_training.py` exits non-zero.
4. `compare_forecast.py` exits 0 on a file against itself and against a copy with one added key;
   exits non-zero on a copy with `horizons["10"]["lidar_rmse"]` changed by 1e-9 and on a copy with
   that key removed.
5. `git status --porcelain -- runs data` is empty.

Commit: `Add phase 02 golden compare scripts`.

## T1 — Capped, multi-directory training

Files: `dreamnav/data.py`, `dreamnav/train.py`, `dreamnav/cli.py`. Tests (Claude): `tests/test_train_sources.py`.

### Interfaces

`dreamnav/data.py`, new function placed directly above `segments`:

```python
def cap_episodes(episodes, limit=None):
    """Leading episodes, whole, until their transition count reaches limit (None keeps all)."""
```

- `limit is None` → return `episodes` unchanged.
- `limit < 1` (zero and every negative number) → `ValueError("train_transitions must be positive")`.
- Otherwise walk in order, append each episode, add `len(episode["actions"])`, stop as soon as the
  running count is `>= limit`. Returns a new list holding the same episode objects.

`dreamnav/train.py::train_world`, new signature (one parameter appended, nothing reordered):

```python
def train_world(data_dir, output, epochs=30, batch_size=64, length=32, seed=0, device="cpu",
                rollout_steps=5, train_transitions=None):
```

Behaviour, in this order (the order is what keeps single-directory runs bit-identical):

1. Existing argument check, `seed_everything(seed)`, output directory creation — unchanged.
2. `directories = [Path(data_dir)]` if `data_dir` is a `str` or `os.PathLike`, else
   `[Path(d) for d in data_dir]`. Empty list → `ValueError("Give at least one data directory.")`.
3. For each directory, in the order given:
   - read `train/manifest.json` and `val/manifest.json`; if their `env_config` differ raise the
     existing `ValueError("Training and validation environment configurations differ.")`;
   - compare the train `env_config` without its `"scenario"` key to the first directory's; if different
     raise `ValueError("Data directories differ in environment configuration beyond scenario.")`;
   - `train = cap_episodes(read_episodes(directory / "train"), train_transitions)`,
     `val = read_episodes(directory / "val")` (never capped). Episodes dropped by the cap are used
     for nothing: not for windows, statistics, `positives`, `total` or layout IDs;
   - build one source record of plain Python types only (`str`, `int`, `list`, `None` — no NumPy
     scalars, no `Path`; the checkpoint is loaded with `weights_only=True`), with exactly these keys:
     `{"directory": str(directory), "scenario": <train env_config scenario>, "train_transitions_cap": train_transitions,
     "train_episodes": int, "train_transitions": int, "val_episodes": int, "val_transitions": int,
     "train_layouts": int, "val_layouts": int,
     "train_layout_ids": sorted list of int, "val_layout_ids": sorted list of int}`.
     `train_layouts` / `val_layouts` are the lengths of the two ID lists (distinct layout IDs).
4. `training` = all capped train episodes concatenated in directory order; `validation` likewise.
   Everything downstream (the existing train/val layout-overlap check and its message,
   `training_statistics`, model, optimizer, loaders, `positives`, `pos_weight`, `total`) uses these
   exactly as today.
5. Epoch loop unchanged, except: when there is more than one directory, after computing `val_loss`
   also compute, per directory, the mean of `batch_loss` over
   `DataLoader(EpisodeWindows(that_directory_val, length), batch_size=batch_size)` under the same
   `inference_mode` block, and add `"val_loss_by_source": {source["directory"]: float, ...}` (directory
   order, each directory's own loss) to the row. With one directory the row has exactly `epoch`,
   `train_loss`, `val_loss`, and the per-directory loaders are **never iterated** (best: never built):
   iterating any `DataLoader` draws from the global torch RNG and changes the next epoch's shuffle,
   which breaks bit-identity from epoch 2. Build the per-directory loaders once, before the epoch
   loop and after `val_loader`.
6. Checkpoint dict: existing keys with `"env_config"` = first directory's train `env_config`,
   `"train_layout_ids"` / `"val_layout_ids"` = sorted unions, `"train_transitions"` = `total`,
   `"schema_version": 2`, plus `"data_sources"`: the source records.
7. `training.json` result: existing keys plus `"data_sources"`: the source records **without** the two
   `*_layout_ids` keys (nine keys each).

`dreamnav/cli.py`: `train.add_argument("--data", nargs="+", default=["data/flights"])`; new
`train.add_argument("--train-transitions", type=int, default=None)`; pass `args.train_transitions` as
the last argument of the `train_world(...)` call. `eval-world`, `collect`, `check-data` keep their own
single-valued `--data`. `smoke_run` is not edited.

### Tests (literal; Claude commits these red)

```python
import json
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from dreamnav.config import EnvConfig
from dreamnav.data import EpisodeWindows, cap_episodes, read_episodes, training_statistics
from dreamnav.model import load_world_model
from dreamnav.train import batch_loss, train_world

RECORD = {"directory", "scenario", "train_transitions_cap", "train_episodes", "train_transitions",
          "val_episodes", "val_transitions", "train_layouts", "val_layouts"}


def write_split(root, split, lengths, scenario="sparse", first_id=0, collide=False, **override):
    directory = root / split
    directory.mkdir(parents=True)
    rng = np.random.default_rng([first_id, len(scenario)])
    for index, length in enumerate(lengths):
        obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
        ended = np.zeros(length, dtype=bool)
        ended[-1] = True
        collisions = np.zeros(length, dtype=bool)
        collisions[-1] = collide
        np.savez(directory / f"episode-{index:06d}.npz", observations=obs[:-1], next_observations=obs[1:],
                 actions=rng.uniform(-1, 1, (length, 4)).astype(np.float32),
                 collisions=collisions, goal_changed=np.zeros(length, dtype=bool),
                 terminated=ended, truncated=np.zeros(length, dtype=bool),
                 sensor_validity=np.ones((length, 32), dtype=bool), layout_id=np.array(first_id + index))
    config = asdict(EnvConfig(scenario=scenario)) | override
    (directory / "manifest.json").write_text(json.dumps({"env_config": config}))


def dataset(root, scenario="sparse", train=(30, 30, 30, 30), val=(30, 30), collide=False, **override):
    write_split(root, "train", train, scenario, 0, collide, **override)
    write_split(root, "val", val, scenario, 1_000_000, **override)
    return root


SMALL = dict(epochs=1, batch_size=4, length=8)


def test_cap_takes_whole_episodes_in_order_until_the_limit_is_reached():
    episodes = [{"actions": np.zeros((30, 4))} for _ in range(4)]
    for limit, expected in [(1, 1), (30, 1), (31, 2), (50, 2), (60, 2), (61, 3), (120, 4), (1000, 4)]:
        kept = cap_episodes(episodes, limit)
        assert len(kept) == expected
        assert all(a is b for a, b in zip(kept, episodes))
    assert len(cap_episodes(episodes, None)) == 4
    for limit in (0, -5):
        with pytest.raises(ValueError, match="train_transitions must be positive"):
            cap_episodes(episodes, limit)


def test_single_directory_accepts_path_string_and_list(tmp_path):
    data = dataset(tmp_path / "a")
    results = [train_world(argument, tmp_path / f"out{i}", **SMALL)
               for i, argument in enumerate([data, str(data), [data]])]
    assert results[0]["history"] == results[1]["history"] == results[2]["history"]
    assert set(results[0]["history"][0]) == {"epoch", "train_loss", "val_loss"}
    first, last = (torch.load(tmp_path / f"out{i}/world.pt", weights_only=True) for i in (0, 2))
    for key, value in first["model"].items():
        assert torch.equal(value, last["model"][key])
    assert first["schema_version"] == 2
    assert [source["scenario"] for source in first["data_sources"]] == ["sparse"]
    assert results[0]["data_sources"][0]["train_transitions_cap"] is None
    assert set(results[0]["data_sources"][0]) == RECORD
    assert set(first["data_sources"][0]) == RECORD | {"train_layout_ids", "val_layout_ids"}


def test_two_directories_are_combined_capped_and_recorded(tmp_path):
    a = dataset(tmp_path / "a", "sparse", train=(30, 30, 30, 30), val=(30, 30, 30))
    b = dataset(tmp_path / "b", "challenge", train=(20, 20, 20, 20), val=(30, 30, 30), collide=True)
    dropped = dict(np.load(a / "train/episode-000003.npz"))  # beyond the cap: must never be used
    dropped["observations"] = np.full_like(dropped["observations"], np.nan)
    dropped["collisions"] = np.ones_like(dropped["collisions"])
    np.savez(a / "train/episode-000003.npz", **dropped)
    result = train_world([a, b], tmp_path / "out", train_transitions=50, **SMALL)
    assert result["train_transitions"] == 120
    assert result["validation_transitions"] == 180
    assert result["collision_positive_transitions"] == 3
    assert result["positive_weight"] == 20.0
    fields = ["directory", "scenario", "train_episodes", "train_transitions", "val_episodes",
              "val_transitions", "train_transitions_cap", "train_layouts", "val_layouts"]
    assert [[source[f] for f in fields] for source in result["data_sources"]] == [
        [str(a), "sparse", 2, 60, 3, 90, 50, 2, 3], [str(b), "challenge", 3, 60, 3, 90, 50, 3, 3]]
    assert all(set(source) == RECORD for source in result["data_sources"])
    row = result["history"][0]
    assert set(row) == {"epoch", "train_loss", "val_loss", "val_loss_by_source"}
    by_source = row["val_loss_by_source"]
    assert list(by_source) == [str(a), str(b)]
    assert all(np.isfinite(value) for value in by_source.values())
    assert by_source[str(a)] != by_source[str(b)]
    assert row["val_loss"] == pytest.approx(np.mean(list(by_source.values())), abs=1e-6)
    model, _ = load_world_model(tmp_path / "out/world.pt")  # one epoch, so this is the model that was scored
    weight = torch.tensor(result["positive_weight"])
    for directory in (a, b):
        loader = DataLoader(EpisodeWindows(read_episodes(directory / "val"), 8), batch_size=4)
        with torch.inference_mode():
            expected = np.mean([batch_loss(model, batch, weight, 5).item() for batch in loader])
        assert by_source[str(directory)] == pytest.approx(expected, abs=1e-6)
    checkpoint = torch.load(tmp_path / "out/world.pt", weights_only=True)
    assert checkpoint["env_config"]["scenario"] == "sparse"
    assert checkpoint["train_transitions"] == 120
    assert checkpoint["train_layout_ids"] == [0, 1, 2]
    assert checkpoint["val_layout_ids"] == [1_000_000, 1_000_001, 1_000_002]
    assert [source["train_layout_ids"] for source in checkpoint["data_sources"]] == [[0, 1], [0, 1, 2]]
    assert all(set(source) == RECORD | {"train_layout_ids", "val_layout_ids"} for source in checkpoint["data_sources"])
    used = cap_episodes(read_episodes(a / "train"), 50) + cap_episodes(read_episodes(b / "train"), 50)
    mean, std = training_statistics(used)
    np.testing.assert_allclose(checkpoint["model"]["mean"].numpy(), mean)
    np.testing.assert_allclose(checkpoint["model"]["std"].numpy(), std)


def test_directories_must_agree_beyond_scenario(tmp_path):
    a = dataset(tmp_path / "a")
    b = dataset(tmp_path / "b", "challenge", max_speed_xy=0.5)
    with pytest.raises(ValueError, match="beyond scenario"):
        train_world([a, b], tmp_path / "out", **SMALL)


def test_train_and_val_must_share_a_configuration(tmp_path):
    write_split(tmp_path / "a", "train", (30, 30))
    write_split(tmp_path / "a", "val", (30,), first_id=1_000_000, max_speed_xy=0.5)
    with pytest.raises(ValueError, match="Training and validation environment configurations differ"):
        train_world(tmp_path / "a", tmp_path / "out", **SMALL)


def test_train_and_val_layouts_must_not_overlap(tmp_path):
    write_split(tmp_path / "a", "train", (30, 30))
    write_split(tmp_path / "a", "val", (30,))
    with pytest.raises(ValueError, match="overlap"):
        train_world(tmp_path / "a", tmp_path / "out", **SMALL)


def test_cli_accepts_several_directories_and_a_cap(tmp_path):
    a = dataset(tmp_path / "a")
    b = dataset(tmp_path / "b", "challenge", train=(20, 20, 20, 20))
    out = tmp_path / "out"
    done = subprocess.run([sys.executable, "-m", "dreamnav", "train-world", "--data", str(a), str(b),
                           "--train-transitions", "50", "--epochs", "1", "--batch-size", "4",
                           "--sequence-length", "8", "--output", str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads((out / "training.json").read_text())["train_transitions"] == 120
```

(The validation sets in the two-directory test have 24 windows each and batch size 4, so the union's
batch-mean equals the mean of the two per-directory means; that is what the first `approx` line relies on.)

### Acceptance

1. Red first: the seven tests fail at the commit that adds them. All seven are red through the
   `cap_episodes` import error; the two `must_share` / `must_not_overlap` tests are regression pins
   that current behaviour already satisfies.
2. After the diff: `$PY -m pytest -q` green, all pre-existing tests included (75 + 7 = 82 passed).
3. Diff touches only the three listed files.
4. **G1 (live, in this task):** `train-world --data data/flights-local --epochs 2 --output /tmp/p02/g1`
   then `scripts/compare_training.py ~/dreamnav-golden/p02/train-base-2ep /tmp/p02/g1` exits 0.
5. **Live mixed smoke:** `train-world --data data/flights-local data/flights-challenge --train-transitions 100000 --epochs 1 --output /tmp/p02/mixed1`
   exits 0; `training.json` shows two sources, each with `train_transitions` in [100000, 100600], and a
   `val_loss_by_source` with two finite values. `load_world_model` loads the checkpoint.
6. `dreamnav smoke --output /tmp/p02/smoke` exits 0 (single-`Path` call still works).
7. G3 known-bad (Claude, scratch copy under `/tmp`, never the working tree, import path printed first).
   Each must turn at least one test red: `>=` → `>` in `cap_episodes`; `limit < 1` → `limit == 0`; the
   scenario key not removed before comparing; `cap_episodes` also applied to `val`; `train_loader`
   built from the uncapped episodes; `positives` summed over the uncapped episodes;
   `val_loss_by_source` filled with the union loss; the per-directory loaders zipped in reverse order.
   And one must fail **G1** rather than a test: per-directory loaders iterated every epoch even with
   one directory (key merely omitted) → the 2-epoch `compare_training.py` exits non-zero.

Commits: `Add failing multi-directory training tests`, `Add capped multi-directory world-model training`.

## T2 — Physical-unit forecast errors and base-rate Brier

Files: `dreamnav/evaluate.py` (function `evaluate_world` only). Test (Claude): appended to `tests/test_learning.py`.

### Interfaces

Inside the `if k + 1 in records:` block, the appended record gains six keys computed from the same
`error` and `persistence` tensors (already angle-wrapped by `prediction_difference`). They are in
physical units: **not** divided by `model.std` (the neighbouring `state_normalized_mse` lines divide;
these do not). Model keys read `error`, `persistence_` keys read `persistence`.

| Record key | Value |
|---|---|
| `velocity_mse`, `persistence_velocity_mse` | `float(error[32:35].square().mean())`, same on `persistence` |
| `attitude_mse`, `persistence_attitude_mse` | slice `[35:38]` |
| `goal_offset_mse`, `persistence_goal_offset_mse` | slice `[41:44]` |

The summary loop's key list gains those six names, so each horizon gains `velocity_rmse`,
`persistence_velocity_rmse`, `attitude_rmse`, `persistence_attitude_rmse`, `goal_offset_rmse`,
`persistence_goal_offset_rmse`. `diagnostics` gains
`"base_rate_brier_score": float(labels.mean() * (1 - labels.mean()))`. No existing key, sampling
order, or figure changes.

### Test (literal)

```python
def test_forecasts_report_physical_unit_errors_and_base_rate_brier(tmp_path):
    import json
    from dataclasses import asdict
    from dreamnav.evaluate import evaluate_world

    directory = tmp_path / "data/test"
    directory.mkdir(parents=True)
    length = 45
    obs = np.ones((length, 44), dtype=np.float32)
    target = obs.copy()
    target[:, 32:35] += .1
    target[:, 35:38] += .2
    target[:, 41:44] += .3
    ended = np.zeros(length, dtype=bool)
    ended[-1] = True
    np.savez(directory / "episode-000000.npz", observations=obs, next_observations=target,
             actions=np.zeros((length, 4), dtype=np.float32), collisions=ended,
             goal_changed=np.zeros(length, dtype=bool), terminated=ended,
             truncated=np.zeros(length, dtype=bool), sensor_validity=np.ones((length, 32), dtype=bool),
             layout_id=2_000_000)
    cfg = asdict(EnvConfig())
    (directory / "manifest.json").write_text(json.dumps({"env_config": cfg}))
    model = GRUWorldModel(np.zeros(44, dtype=np.float32), np.full(44, 2., dtype=np.float32))
    with torch.no_grad():
        model.delta.weight.zero_()  # Each step then adds bias * std: a known drift, unlike persistence.
        model.delta.bias[32:35] = .005
        model.delta.bias[35:38] = .01
        model.delta.bias[41:44] = .01
    checkpoint = tmp_path / "world.pt"
    torch.save({"model": model.state_dict(), "env_config": cfg,
                "train_layout_ids": [0], "val_layout_ids": [1_000_000]}, checkpoint)
    evaluate_world(checkpoint, tmp_path / "data", tmp_path / "results", max_windows=100)
    metrics = json.loads((tmp_path / "results/forecast.json").read_text())
    assert set(metrics["horizons"]) == {"1", "5", "10", "20"}
    for steps, horizon in metrics["horizons"].items():
        for name, value, drift in [("velocity", .1, .01), ("attitude", .2, .02), ("goal_offset", .3, .02)]:
            assert horizon[f"persistence_{name}_rmse"] == pytest.approx(value, abs=1e-4)
            assert horizon[f"{name}_rmse"] == pytest.approx(abs(drift * int(steps) - value), abs=1e-4)
    block = metrics["one_step_collision_all_transitions"]
    assert block["base_rate_brier_score"] == pytest.approx((1 / 45) * (44 / 45))
```

### Acceptance

1. Red first, then `$PY -m pytest -q` green (83 passed).
2. Diff touches only `dreamnav/evaluate.py`, only inside `evaluate_world`.
3. **G2 (live, in this task):** rerun both T0 `eval-world` commands with `--output /tmp/p02/g2-<t>`;
   `scripts/compare_forecast.py ~/dreamnav-golden/p02/shipped-forecast-<t>/forecast.json /tmp/p02/g2-<t>/forecast.json`
   exits 0 for both, and both new files contain `goal_offset_rmse` under horizon `"10"`.
4. Known-bad (Claude, scratch copy), each must turn the test red: swapping the `[32:35]` and `[41:44]`
   slices; dividing one new key by `model.std`; computing one model key from `persistence`.

Commits: `Add failing forecast unit-error test`, `Add physical-unit forecast errors`.

## T3 — `scripts/world_matrix.py`

Files: `scripts/world_matrix.py` (new). Tests (Claude): `tests/test_world_matrix.py`, which loads the
script with `importlib.util.spec_from_file_location`. NumPy, json, pathlib, matplotlib (Agg) only — no torch.

### Interfaces

Layout read: `ROOT/<config>/seed<k>/training.json`, `ROOT/<config>/seed<k>/forecast-<test>/forecast.json`
with `<test>` in `("base", "challenge")`, and `ROOT/shipped/forecast-<test>/forecast.json` (no
`seed<k>` level, no `training.json`). Directories whose name starts with `_` are ignored.

```python
HORIZONS = (1, 5, 10, 20)
TESTS = ("base", "challenge")
IN_DOMAIN = {"base": ("base",), "base-half": ("base",), "challenge": ("challenge",),
             "challenge-half": ("challenge",), "mixed": ("base", "challenge")}
SPECIALISTS = {"base": ("base", "base-half"), "challenge": ("challenge", "challenge-half")}  # test -> (full, half)

def skill(model_rmse, persistence_rmse): ...   # 1 - model/persistence; None if either is None or persistence == 0
def collect(root): ...                         # -> {"cells": [...], "collision": [...], "training": [...]}
def summarise(cells): ...                      # -> [{"config","test","horizon","seeds","skill_mean","skill_min","skill_max"}]
def predictions(cells, collision): ...         # -> {"Q1": {"pass": bool, "detail": ...}, ..., "Q6": {...}}
def main(root, output): ...                    # writes output/matrix.json + three PNGs; CLI: world_matrix.py ROOT OUTPUT
```

- A cell: `{"config", "seed", "test", "horizon", "lidar_rmse", "persistence_lidar_rmse", "skill",
  "goal_offset_rmse", "velocity_rmse", "attitude_rmse", "state_normalized_rmse"}`. The shipped model is
  config `"shipped"`, seed `0`.
- A collision row: `{"config", "seed", "test", "recall", "precision", "brier", "base_rate_brier"}` from
  `one_step_collision_all_transitions` (`recall_at_0.5`, `precision_at_0.5`, `brier_score`, `base_rate_brier_score`).
- A training row: `{"config", "seed", "epochs", "best_epoch", "best_val_loss", "seconds", "train_transitions"}`;
  `epochs` is `len(history)`, `best_val_loss` is the lowest `val_loss` in the history (computed, not
  read from a key), `best_epoch` is the `epoch` of the first history row with that `val_loss`.
- `summarise` skips cells whose skill is `None`; `"shipped"` is summarised like any config.
- `predictions`, with `S(config, test)` = mean over seeds of horizon-10 skill:
  - Q1 passes iff for every config in `IN_DOMAIN` present, each of **its in-domain tests only** and each
    of the four horizons, the seed-mean skill is `> 0`. Out-of-domain pairs and `shipped` are not judged.
  - Q2 passes iff `abs(skill of (base, seed 0, base, 10) − skill of (shipped, seed 0, base, 10)) <= 0.05`
    (seed 0 only, not the seed mean).
  - Q3 passes iff `S("challenge", "challenge") − S("base", "challenge") >= 0.05`.
  - Q4a passes iff for both tests `S("mixed", test) >= S(half specialist, test) − 0.03`.
  - Q4b passes iff for both tests `S("mixed", test) >= S(full specialist, test) − 0.05`.
  - Q5 passes iff every **in-domain** collision row (`row["test"] in IN_DOMAIN[row["config"]]`; rows of
    `shipped` and out-of-domain rows are ignored) has `recall >= 0.70`, `precision >= 0.25` and
    `brier < base_rate_brier`; a `None` in any of them fails Q5.
  - Q6 passes iff for every non-shipped config and **both** tests, max − min of horizon-10 skill over
    seeds is `<= 0.04`.
  - `detail` holds the numbers each verdict used.

Rules:

- `pass` is a Python `bool` or `None`, never `numpy.bool_` (wrap comparisons in `bool()`); every number
  written is a Python `float`/`int` (the tests use `is False` and `json.dumps`).
- Missing inputs give `"pass": None`, never an exception: Q2–Q4 are `None` if any skill or `S` they
  need has no non-`None` horizon-10 value; Q1 is `None` if no `IN_DOMAIN` config is present; Q5 is
  `None` if there is no in-domain collision row; Q6 covers (config, test) pairs with at least two
  seeds and is `None` if there are none. Cells whose `skill` is `None` are skipped in every mean.
- A horizon or key missing from a `forecast.json` gives `None` in the cell or row, not `KeyError`.
- Order in all three `collect` lists: configs sorted by name, seeds by integer, tests in `TESTS`
  order, horizons in `HORIZONS` order. `shipped` contributes cells and collision rows, no training row.
- `main` gets the per-epoch histories for `val_loss.png` by re-reading each `training.json` through a
  private helper `_histories(root) -> {config: {seed: [val_loss, ...]}}`; nothing is added to
  `collect`'s output, and `matrix.json` has exactly the five keys the test names.
- Figures: `val_loss.png` (one panel per config, seed min–max band, title notes the panels are not
  comparable), `skill_base.png` and `skill_challenge.png` (skill against horizon, one line per config
  with a seed min–max band, shipped dashed, a zero line labelled "persistence").

### Tests (literal)

```python
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("world_matrix", Path(__file__).parents[1] / "scripts/world_matrix.py")
wm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wm)

GOOD = {("base", "base"): [.21, .20, .19], ("base", "challenge"): [.05, .06, .04],
        ("challenge", "challenge"): [.20, .21, .19], ("challenge", "base"): [.05, .05, .05],
        ("base-half", "base"): [.17, .18, .16], ("base-half", "challenge"): [.03, .03, .03],
        ("challenge-half", "challenge"): [.17, .18, .16], ("challenge-half", "base"): [.03, .03, .03],
        ("mixed", "base"): [.17, .17, .17], ("mixed", "challenge"): [.17, .17, .17],
        ("shipped", "base"): [.19], ("shipped", "challenge"): [.04]}
ALL_PASS = {"Q1": True, "Q2": True, "Q3": True, "Q4a": True, "Q4b": True, "Q5": True, "Q6": True}


def cells(table):
    # Only horizon 10 carries the table's value, so reading another horizon for a horizon-10 rule shows.
    return [{"config": config, "seed": seed, "test": test, "horizon": horizon,
             "lidar_rmse": 1 - (value if horizon == 10 else .5), "persistence_lidar_rmse": 1.0,
             "skill": value if horizon == 10 else .5, "goal_offset_rmse": .1, "velocity_rmse": .1,
             "attitude_rmse": .1, "state_normalized_rmse": .1}
            for (config, test), values in table.items() for seed, value in enumerate(values)
            for horizon in wm.HORIZONS]


def collision(recall=.9, precision=.4, brier=.001, base=.002):
    rows = [{"config": config, "seed": seed, "test": test, "recall": recall, "precision": precision,
             "brier": brier, "base_rate_brier": base}
            for config, tests in wm.IN_DOMAIN.items() for test in tests for seed in range(3)]
    # Out-of-domain and shipped rows are bad on purpose: Q5 must not read them.
    return rows + [{"config": config, "seed": 0, "test": test, "recall": 0., "precision": None, "brier": .9,
                    "base_rate_brier": .002}
                   for config, test in [("base", "challenge"), ("challenge-half", "base"),
                                        ("shipped", "base"), ("shipped", "challenge")]]


def verdicts(table=GOOD, **collision_arguments):
    return {key: value["pass"] for key, value in wm.predictions(cells(table), collision(**collision_arguments)).items()}


def test_skill():
    assert wm.skill(.5, 1.) == pytest.approx(.5)
    assert wm.skill(None, 1.) is None and wm.skill(.5, None) is None and wm.skill(.5, 0.) is None


def test_all_predictions_pass_on_the_good_table():
    assert verdicts() == ALL_PASS


@pytest.mark.parametrize("change,failed", [
    ({("mixed", "base"): [-.02, 0., .01]}, {"Q1", "Q4a", "Q4b"}),
    ({("shipped", "base"): [.27]}, {"Q2"}),
    ({("shipped", "base"): [.155]}, {"Q2"}),  # seed 0 is .055 away; the seed mean is only .045 away
    ({("base", "challenge"): [.16, .16, .16]}, {"Q3"}),
    ({("mixed", "challenge"): [.135, .135, .135]}, {"Q4a", "Q4b"}),
    ({("mixed", "challenge"): [.145, .145, .145]}, {"Q4b"}),
    ({("base-half", "challenge"): [.01, .03, .06]}, {"Q6"}),
    ({("challenge-half", "base"): [.01, .03, .06]}, {"Q6"}),
    ({("base-half", "challenge"): [.01, .03, .0525]}, {"Q6"}),
    ({("base-half", "challenge"): [-.02, -.02, -.02]}, set()),  # out of domain: Q1 does not judge it
    ({("challenge", "base"): [-.05, -.05, -.05]}, set()),
    ({("shipped", "challenge"): [-.5]}, set()),
])
def test_each_prediction_can_fail(change, failed):
    result = verdicts(GOOD | change)
    assert {key for key, value in result.items() if value is False} == failed
    assert all(value is True for key, value in result.items() if key not in failed)


def test_q1_reads_every_horizon():
    rows = cells(GOOD)
    for row in rows:
        if (row["config"], row["test"], row["horizon"]) == ("mixed", "base", 20):
            row["skill"] = -.1
    result = {key: value["pass"] for key, value in wm.predictions(rows, collision()).items()}
    assert result == ALL_PASS | {"Q1": False}


@pytest.mark.parametrize("arguments", [dict(recall=.69), dict(precision=.24), dict(brier=.002), dict(recall=None)])
def test_collision_prediction_needs_all_three(arguments):
    assert verdicts(**arguments)["Q5"] is False


def test_missing_inputs_give_none():
    table = {key: value for key, value in GOOD.items() if key[0] != "shipped"}
    assert verdicts(table)["Q2"] is None


def write_run(root, config, seed, rmse):
    run = root / config / f"seed{seed}"
    for test in wm.TESTS:
        (run / f"forecast-{test}").mkdir(parents=True)
        horizons = {str(h): {"lidar_rmse": rmse if h != 20 else None, "persistence_lidar_rmse": 1.0,
                             "goal_offset_rmse": .1, "velocity_rmse": .2, "attitude_rmse": .3,
                             "state_normalized_rmse": .4} for h in wm.HORIZONS}
        block = {"recall_at_0.5": .9, "precision_at_0.5": .4, "brier_score": .001, "base_rate_brier_score": .002}
        (run / f"forecast-{test}/forecast.json").write_text(
            json.dumps({"horizons": horizons, "one_step_collision_all_transitions": block}))
    history = [{"epoch": 1, "train_loss": 1., "val_loss": .5}, {"epoch": 2, "train_loss": .9, "val_loss": .3},
               {"epoch": 3, "train_loss": .8, "val_loss": .3}]
    (run / "training.json").write_text(json.dumps({"history": history, "seconds": 1.5, "train_transitions": 7}))


def test_collect_and_main_read_the_run_tree(tmp_path):
    root = tmp_path / "runs"
    for seed in (2, 0, 1):
        write_run(root, "base", seed, .8)
    write_run(root, "_epochs30", 0, .1)
    for test in wm.TESTS:  # the shipped model: no seed level, no training.json
        (root / f"shipped/forecast-{test}").mkdir(parents=True)
        (root / f"shipped/forecast-{test}/forecast.json").write_text(
            (root / f"base/seed0/forecast-{test}/forecast.json").read_text().replace("0.8", "0.9"))
    data = wm.collect(root)
    assert {cell["config"] for cell in data["cells"]} == {"base", "shipped"}
    base = [cell for cell in data["cells"] if cell["config"] == "base"]
    assert len(base) == 3 * 2 * 4
    assert [(cell["seed"], cell["test"], cell["horizon"]) for cell in base[:5]] == [
        (0, "base", 1), (0, "base", 5), (0, "base", 10), (0, "base", 20), (0, "challenge", 1)]
    ten = [cell for cell in base if cell["horizon"] == 10]
    assert all(cell["skill"] == pytest.approx(.2) and cell["velocity_rmse"] == .2
               and cell["state_normalized_rmse"] == .4 for cell in ten)
    assert all(cell["skill"] is None for cell in data["cells"] if cell["horizon"] == 20)
    shipped = [cell for cell in data["cells"] if cell["config"] == "shipped"]
    assert len(shipped) == 2 * 4 and {cell["seed"] for cell in shipped} == {0}
    assert all(cell["skill"] == pytest.approx(.1) for cell in shipped if cell["horizon"] == 10)
    assert [(row["config"], row["seed"]) for row in data["training"]] == [("base", 0), ("base", 1), ("base", 2)]
    assert data["training"][0] == {"config": "base", "seed": 0, "epochs": 3, "best_epoch": 2,
                                   "best_val_loss": .3, "seconds": 1.5, "train_transitions": 7}
    assert len(data["collision"]) == 8 and data["collision"][0]["base_rate_brier"] == .002
    rows = [row for row in wm.summarise(data["cells"]) if row["config"] == "base"]
    assert {row["horizon"] for row in rows} == {1, 5, 10}
    assert all(row["seeds"] == 3 and row["skill_mean"] == pytest.approx(.2) for row in rows)
    wm.main(root, tmp_path / "out")
    written = json.loads((tmp_path / "out/matrix.json").read_text())
    assert set(written) == {"cells", "collision", "training", "summary", "predictions"}
    assert written["predictions"]["Q2"]["pass"] is False  # |0.2 - 0.1| > 0.05, read through shipped/
    assert written["predictions"]["Q3"]["pass"] is None
    for name in ["val_loss.png", "skill_base.png", "skill_challenge.png"]:
        assert (tmp_path / "out" / name).stat().st_size > 0
```

### Acceptance

1. Red first, then `$PY -m pytest -q` green (83 + 21 = 104 passed).
2. Diff adds only `scripts/world_matrix.py`.
3. Known-bad (Claude, scratch copy), each must turn a test red: flipping the sign of `skill`; horizon 1
   instead of 10 in `S`; Q1 judged at horizon 10 only; Q1 over all config × test pairs; Q2 on the seed
   mean; dropping the precision clause of Q5; Q5 over all collision rows; Q6 on the challenge test
   only; Q6 threshold `0.045`; the `shipped/` branch of `collect` removed.
4. Claude reads the three PNGs produced from the real matrix in T5 before they are committed.

Commits: `Add failing world-matrix tests`, `Add world-matrix aggregation script`.

## T4 — Training runs (Claude)

1. `.gitignore` (CRLF file: edit with the Edit tool, not `sed` from WSL): after `!runs/world/` add
   `!runs/world-matrix/`, then `runs/world-matrix/**/train.log` and `runs/world-matrix/**/forecast*.png`.
   Show on a scratch file tree that `git status -uall` lists `world.pt`, `training.json`, `loss.png`,
   `forecast.json` and does not list `train.log` or `forecast.png`. Commit `Track runs/world-matrix`.
2. `scripts/run_world_matrix.sh EPOCHS` (one positional argument, no environment variable): for seed in
   0 1 2, launch the five configs of spec §3.2 in parallel (one process each; `torch.set_num_threads(1)`
   is set by `seed_everything`), next seed after all five finish. Each target is
   `runs/world-matrix/<config>/seed<k>/`, created with `mkdir -p` before its stdout is redirected to
   `train.log` there. Per target: has `training.json` → skip; has `world.pt` without `training.json`
   (a run that died) → print it and exit non-zero before launching anything. Collect the PIDs and
   `wait $pid || failed=1` for each; exit non-zero if any run failed.
3. Run with `EPOCHS=30`. Acceptance: script exit 0; fifteen `training.json`, each with `EPOCHS` history
   rows and finite losses; `data_sources` shows 200,068 transitions and no cap for `base/seed0`,
   200,196 and no cap for `challenge/seed0`; every capped source is in [100000, 100600].
4. Determinism spot check: rerun `base/seed0` to `/tmp/p02/base-seed0` with the same `EPOCHS`;
   `compare_training.py` against `runs/world-matrix/base/seed0` exits 0 (parallel runs did not change the result).
5. **Extension decision (spec §5), before any test evaluation:** print best epoch for the five seed-0
   runs. If any equals 30: move every `runs/world-matrix/<config>/seed<k>` to
   `runs/world-matrix/_epochs30/<config>/seed<k>`, delete the `world.pt` files there (so nothing under
   `_epochs30` can be evaluated; its `training.json` and `loss.png` are committed), rerun the script
   with `EPOCHS=60`, and repeat steps 3 and 4 on the 60-epoch runs. A best epoch of 60 is recorded and
   not extended further. Record the five best epochs and the decision in `results.md` and commit before T5.

Commit: `Add phase 02 world-model training runs` (checkpoints, `training.json`, `loss.png`).

## T5 — Evaluations, matrix, results (Claude)

1. `scripts/eval_world_matrix.sh EPOCHS`: first require exactly fifteen
   `runs/world-matrix/<config>/seed<k>/training.json` outside `_epochs30`, each with `EPOCHS` history
   rows and a `world.pt` beside it; otherwise exit non-zero before reading any test split. Then for
   each of those checkpoints, and for `runs/world/world.pt` → `runs/world-matrix/shipped/`, run
   `eval-world --split test --max-windows 100000` on `data/flights-local` (→ `forecast-base`) and
   `data/flights-challenge` (→ `forecast-challenge`). Refuses to overwrite an existing `forecast.json`;
   exits non-zero if any evaluation fails. Run once.
2. Acceptance: 32 `forecast.json`; each has `windows` 871 (base) or 860 (challenge);
   `compare_forecast.py` of the two shipped files against the T0 goldens exits 0.
3. `$PY scripts/world_matrix.py runs/world-matrix docs/phases/02-world-model-training`. `matrix.json`
   has 128 cells and 32 collision rows. Inspect the PNGs.
4. Write `results.md`: the training table (with per-directory episode, transition and layout counts
   from `data_sources`, and for the mixed runs the best-epoch `val_loss_by_source`), the skill table
   (config × test × horizon, seed mean and range), `state_normalized_rmse` shown within each config
   only (spec §3.3), the collision table, Q1–Q6 with the measured numbers and pass/fail exactly as
   `matrix.json` reports them, the extension decision, the half-data decomposition, and what the
   numbers do not show (spec §5). Hand-check Q2 (seed-0 base against shipped) and Q5 (in-domain rows
   only) against the raw `forecast.json` files.

Commit: `Add phase 02 evaluations and results`.

## T6 — Gates, smokes, docs, merge, handoff (Claude)

1. Gates after the last code change: `$PY -m pytest -q` (104 passed, plus any test added by a smoke
   fix); `$PY -m dreamnav smoke --output /tmp/p02/smoke-final` exits 0 (T2 edited `evaluate_world`,
   which `smoke_run` calls); G1 and G2 compares again; **G4**
   `git status --porcelain -- runs data` lists nothing outside `runs/world-matrix/` (known-bad shown
   once on a scratch copy: `demo` without `--output` dirties `runs/demo`).
2. Spec §8.5: `demo --controller mpc --world runs/world-matrix/mixed/seed0/world.pt --scenario challenge --video /tmp/p02/mixed.mp4 --output /tmp/p02/demo`;
   decode the video (frame count) and record `result.json` as a consumption check.
3. Spec §8.6: `evaluate --controllers mpc --world runs/world-matrix/base/seed0/world.pt --episodes 5 --split val --output /tmp/p02/eval`;
   record the summary the same way. A fix needed by either smoke is TDD'd, committed at once, and the smoke rerun.
4. `RESULTS.md`: a "World-model training (phase 02)" paragraph linking `results.md`; README: one line on
   `--data` taking several directories and `--train-transitions`. The shipped-model sections stay as they are.
5. Merge `phase/world-model-training` into local `main` (no push). Update the plan's status table,
   the phase memory, and propose next-phase candidates with effort grounded in phases 01–02.

## Rev 2 verification

Run on 2026-11-26 in a WSL scratch copy (`/tmp/p02-fold`, import path checked), with the three test
blocks extracted from this file and the reviewers' reference implementation extended by the two rev 2
interface additions (`train_layouts` / `val_layouts`, the `state_normalized_rmse` cell key):

- Reference implementation: 104 passed (75 existing + 7 + 1 + 21).
- 29 mutants, one per known-bad named in T1 acceptance 7, T2 acceptance 4 and T3 acceptance 3 plus
  the fold-in table's other pins (ID lists leaking into `training.json`, layout counts missing,
  overlap check removed, seed order, missing `state_normalized_rmse`): 29 killed, 0 survived.
- Not run here: the G1 known-bad of T1 acceptance 7 (needs the real data and the T0 golden); the
  reviewers showed it on real D-base train/val data (epoch 1 equal, epoch 2 differs).
