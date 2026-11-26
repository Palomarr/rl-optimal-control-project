# Phase 02 — World-model training (plan, rev 1 DRAFT)

Implements `spec.md` rev 2 on branch `phase/world-model-training`. Status column is the phase state;
update it as tasks close (never re-derive from `git log`).

| Task | What | Executor | Status |
|---|---|---|---|
| T0 | Goldens and compare scripts (G1, G2) | Claude | todo |
| T1 | `cap_episodes` + multi-directory `train_world` + CLI | Qwen, Claude-written tests | todo |
| T2 | Physical-unit errors and base-rate Brier in `evaluate_world` | Qwen, Claude-written tests | todo |
| T3 | `scripts/world_matrix.py` (table, predictions, figures) | Qwen, Claude-written tests | todo |
| T4 | Run scripts, `.gitignore`, the fifteen training runs, extension decision | Claude | todo |
| T5 | The 32 evaluations, matrix, results | Claude | todo |
| T6 | Gates, smokes, docs, merge, handoff | Claude | todo |

Riskiest first: T1 changes the training path every later task depends on. Droppable, in this order if
time runs out: figure 1 (validation-loss panels), then figures 2–3. `matrix.json`, the tables and
every prediction verdict are not droppable.

One narrowing of spec §3.1.3: per-directory layout-ID lists go in the checkpoint only, not in
`training.json` (fifteen committed files would each carry ~3,000 lines of IDs).

## Conventions (every task)

- Everything runs in WSL Ubuntu from the repo root `/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project`
  with `PY=~/venvs/dreamnav/bin/python`. From Windows, put the commands in a `.sh` file and run
  `wsl -d Ubuntu -- bash <file>`.
- Goldens live in WSL `~/dreamnav-golden/p02/`, outside the repo.
- Every `demo`, `evaluate`, `eval-world`, `smoke` and scratch `train-world` call names `--output`
  (and `--video`) under `/tmp` unless the task says `runs/world-matrix/`.
- Delegation (T1–T3): Claude commits the failing tests first. Before delegating, move
  `data/flights-local` and `data/flights-challenge` to `C:\Users\Palomar\Desktop\RL&OC\Project\_parked\`
  and `runs/world-matrix` (if present) with them; restore after the diff is back. The Qwen sandbox has
  no torch or pybullet: it does not run tests; Claude runs `pytest` in WSL on the returned diff.
- Qwen may edit only the files a task lists under "Files". A diff touching anything else, or any test
  file, is rejected. One re-delegation with a tighter block, then Claude takes over and records it here.
- Commits: one line, no trailers. `Add failing <x> tests`, then `Add <x>`.

## T0 — Goldens and compare scripts (Claude)

At `7a0a373` code (no `dreamnav/` change yet):

```bash
G=~/dreamnav-golden/p02; mkdir -p $G
$PY -m dreamnav train-world --data data/flights-local --epochs 2 --output $G/train-base-2ep
for t in local challenge; do
  $PY -m dreamnav eval-world --world runs/world/world.pt --data data/flights-$t --split test \
      --max-windows 100000 --output $G/shipped-forecast-$t
done
```

Write two scripts:

- `scripts/compare_training.py GOLDEN_DIR NEW_DIR` — exit 0 only if `training.json["history"]` rows are
  equal on `epoch`, `train_loss`, `val_loss` (exact float equality) and every tensor in
  `world.pt["model"]` is bit-equal (`torch.equal`). Prints the first difference.
- `scripts/compare_forecast.py GOLDEN_JSON NEW_JSON` — exit 0 only if every key present in the golden,
  recursively, exists in the new file with an equal value. Extra keys in the new file are allowed.

Acceptance (all must be shown, not assumed):

1. `compare_training.py $G/train-base-2ep $G/train-base-2ep` exits 0.
2. Known-bad for G1: in a scratch copy of the repo under `/tmp`, change `shuffle=True` to
   `shuffle=False` in `train.py::train_world`'s `train_loader`, rerun the 2-epoch command, and
   `compare_training.py` exits non-zero.
3. `compare_forecast.py` exits 0 on a file against itself and against a copy with one added key;
   exits non-zero on a copy with `horizons["10"]["lidar_rmse"]` changed by 1e-9 and on a copy with
   that key removed.
4. `git status --porcelain -- runs data` is empty.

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
- `limit < 1` → `ValueError("train_transitions must be positive")`.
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
     `val = read_episodes(directory / "val")` (never capped);
   - build one source record of plain Python types only (`str`, `int`, `list`, `None` — no NumPy
     scalars, no `Path`; the checkpoint is loaded with `weights_only=True`):
     `{"directory": str(directory), "scenario": <train env_config scenario>, "train_transitions_cap": train_transitions,
     "train_episodes": int, "train_transitions": int, "val_episodes": int, "val_transitions": int,
     "train_layout_ids": sorted list of int, "val_layout_ids": sorted list of int}`.
4. `training` = all capped train episodes concatenated in directory order; `validation` likewise.
   Everything downstream (overlap check, `training_statistics`, model, optimizer, loaders,
   `pos_weight`, `total`) uses these exactly as today.
5. Epoch loop unchanged, except: when there is more than one directory, after computing `val_loss`
   also compute, per directory, the mean of `batch_loss` over
   `DataLoader(EpisodeWindows(that_directory_val, length), batch_size=batch_size)` under the same
   `inference_mode` block, and add `"val_loss_by_source": {source["directory"]: float, ...}` (directory
   order) to the row. With one directory the row has exactly `epoch`, `train_loss`, `val_loss`. Build
   the per-directory loaders once, before the epoch loop and after `val_loader`.
6. Checkpoint dict: existing keys with `"env_config"` = first directory's train `env_config`,
   `"train_layout_ids"` / `"val_layout_ids"` = sorted unions, `"train_transitions"` = `total`,
   `"schema_version": 2`, plus `"data_sources"`: the source records.
7. `training.json` result: existing keys plus `"data_sources"`: the source records **without** the two
   `*_layout_ids` keys.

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

from dreamnav.config import EnvConfig
from dreamnav.data import cap_episodes, read_episodes, training_statistics
from dreamnav.train import train_world


def write_split(root, split, lengths, scenario="sparse", first_id=0, **override):
    directory = root / split
    directory.mkdir(parents=True)
    rng = np.random.default_rng([first_id, len(scenario)])
    for index, length in enumerate(lengths):
        obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
        ended = np.zeros(length, dtype=bool)
        ended[-1] = True
        np.savez(directory / f"episode-{index:06d}.npz", observations=obs[:-1], next_observations=obs[1:],
                 actions=rng.uniform(-1, 1, (length, 4)).astype(np.float32),
                 collisions=np.zeros(length, dtype=bool), goal_changed=np.zeros(length, dtype=bool),
                 terminated=ended, truncated=np.zeros(length, dtype=bool),
                 sensor_validity=np.ones((length, 32), dtype=bool), layout_id=np.array(first_id + index))
    config = asdict(EnvConfig(scenario=scenario)) | override
    (directory / "manifest.json").write_text(json.dumps({"env_config": config}))


def dataset(root, scenario="sparse", train=(30, 30, 30, 30), val=(30, 30), **override):
    write_split(root, "train", train, scenario, 0, **override)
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
    with pytest.raises(ValueError):
        cap_episodes(episodes, 0)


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


def test_two_directories_are_combined_capped_and_recorded(tmp_path):
    a = dataset(tmp_path / "a", "sparse", train=(30, 30, 30, 30))
    b = dataset(tmp_path / "b", "challenge", train=(20, 20, 20, 20))
    result = train_world([a, b], tmp_path / "out", train_transitions=50, **SMALL)
    assert result["train_transitions"] == 120
    assert result["validation_transitions"] == 120
    fields = ["directory", "scenario", "train_episodes", "train_transitions", "val_episodes",
              "val_transitions", "train_transitions_cap"]
    assert [[source[f] for f in fields] for source in result["data_sources"]] == [
        [str(a), "sparse", 2, 60, 2, 60, 50], [str(b), "challenge", 3, 60, 2, 60, 50]]
    assert "train_layout_ids" not in result["data_sources"][0]
    row = result["history"][0]
    assert set(row) == {"epoch", "train_loss", "val_loss", "val_loss_by_source"}
    by_source = row["val_loss_by_source"]
    assert list(by_source) == [str(a), str(b)]
    assert all(np.isfinite(value) for value in by_source.values())
    assert by_source[str(a)] != by_source[str(b)]
    assert row["val_loss"] == pytest.approx(np.mean(list(by_source.values())), abs=1e-6)
    checkpoint = torch.load(tmp_path / "out/world.pt", weights_only=True)
    assert checkpoint["env_config"]["scenario"] == "sparse"
    assert checkpoint["train_transitions"] == 120
    assert checkpoint["train_layout_ids"] == [0, 1, 2]
    assert checkpoint["val_layout_ids"] == [1_000_000, 1_000_001]
    assert [source["train_layout_ids"] for source in checkpoint["data_sources"]] == [[0, 1], [0, 1, 2]]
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

(The validation sets here have 16 windows each and batch size 4, so the union's batch-mean equals the
mean of the two per-directory means; that is what the `approx` line relies on.)

### Acceptance

1. Red first: the six tests fail at the commit that adds them (import error counts).
2. After the diff: `pytest -q` green, all pre-existing tests included.
3. Diff touches only the three listed files.
4. **G1 (live, in this task):** `train-world --data data/flights-local --epochs 2 --output /tmp/p02/g1`
   then `scripts/compare_training.py ~/dreamnav-golden/p02/train-base-2ep /tmp/p02/g1` exits 0.
5. **Live mixed smoke:** `train-world --data data/flights-local data/flights-challenge --train-transitions 100000 --epochs 1 --output /tmp/p02/mixed1`
   exits 0; `training.json` shows two sources, each with `train_transitions` in [100000, 100600], and a
   `val_loss_by_source` with two finite values. `load_world_model` loads the checkpoint.
6. `dreamnav smoke --output /tmp/p02/smoke` exits 0 (single-`Path` call still works).
7. G3 known-bad (Claude, scratch copy under `/tmp`, never the working tree), each must turn at least one
   test red: `>=` → `>` in `cap_episodes`; the scenario key not removed before comparing; `cap_episodes`
   also applied to `val`; `val_loss_by_source` filled with the union loss.

Commits: `Add failing multi-directory training tests`, `Add capped multi-directory world-model training`.

## T2 — Physical-unit forecast errors and base-rate Brier

Files: `dreamnav/evaluate.py` (function `evaluate_world` only). Test (Claude): appended to `tests/test_learning.py`.

### Interfaces

Inside the `if k + 1 in records:` block, the appended record gains six keys computed from the same
`error` and `persistence` tensors (already angle-wrapped by `prediction_difference`), unnormalised:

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
    model = GRUWorldModel()
    with torch.no_grad():
        model.delta.weight.zero_()  # The model then predicts "no change", exactly like persistence.
    checkpoint = tmp_path / "world.pt"
    torch.save({"model": model.state_dict(), "env_config": cfg,
                "train_layout_ids": [0], "val_layout_ids": [1_000_000]}, checkpoint)
    evaluate_world(checkpoint, tmp_path / "data", tmp_path / "results", max_windows=100)
    metrics = json.loads((tmp_path / "results/forecast.json").read_text())
    assert set(metrics["horizons"]) == {"1", "5", "10", "20"}
    for horizon in metrics["horizons"].values():
        for name, value in [("velocity", .1), ("attitude", .2), ("goal_offset", .3)]:
            assert horizon[f"persistence_{name}_rmse"] == pytest.approx(value, abs=1e-5)
            assert horizon[f"{name}_rmse"] == pytest.approx(value, abs=1e-5)
    block = metrics["one_step_collision_all_transitions"]
    assert block["base_rate_brier_score"] == pytest.approx((1 / 45) * (44 / 45))
```

### Acceptance

1. Red first, then `pytest -q` green.
2. Diff touches only `dreamnav/evaluate.py`, only inside `evaluate_world`.
3. **G2 (live, in this task):** rerun both T0 `eval-world` commands with `--output /tmp/p02/g2-<t>`;
   `scripts/compare_forecast.py ~/dreamnav-golden/p02/shipped-forecast-<t>/forecast.json /tmp/p02/g2-<t>/forecast.json`
   exits 0 for both, and both new files contain `goal_offset_rmse` under horizon `"10"`.
4. Known-bad (Claude, scratch copy): swapping the `[32:35]` and `[41:44]` slices turns the test red.

Commits: `Add failing forecast unit-error test`, `Add physical-unit forecast errors`.

## T3 — `scripts/world_matrix.py`

Files: `scripts/world_matrix.py` (new). Tests (Claude): `tests/test_world_matrix.py`, which loads the
script with `importlib.util.spec_from_file_location`. NumPy, json, pathlib, matplotlib (Agg) only — no torch.

### Interfaces

Layout read: `ROOT/<config>/seed<k>/training.json`, `ROOT/<config>/seed<k>/forecast-<test>/forecast.json`
with `<test>` in `("base", "challenge")`, and `ROOT/shipped/forecast-<test>/forecast.json`. Directories
whose name starts with `_` are ignored.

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
  "goal_offset_rmse", "velocity_rmse", "attitude_rmse"}`. The shipped model is config `"shipped"`, seed `0`.
- A collision row: `{"config", "seed", "test", "recall", "precision", "brier", "base_rate_brier"}` from
  `one_step_collision_all_transitions` (`recall_at_0.5`, `precision_at_0.5`, `brier_score`, `base_rate_brier_score`).
- A training row: `{"config", "seed", "epochs", "best_epoch", "best_val_loss", "seconds", "train_transitions"}`;
  `best_epoch` is the `epoch` of the first history row with the lowest `val_loss`.
- `summarise` skips cells whose skill is `None`; `"shipped"` is summarised like any config.
- `predictions`, with `S(config, test)` = mean over seeds of horizon-10 skill:
  - Q1 passes iff for every config in `IN_DOMAIN` present, each of its tests and each horizon, the seed-mean skill is `> 0`.
  - Q2 passes iff `abs(skill of (base, seed 0, base, 10) − skill of (shipped, seed 0, base, 10)) <= 0.05`.
  - Q3 passes iff `S("challenge", "challenge") − S("base", "challenge") >= 0.05`.
  - Q4a passes iff for both tests `S("mixed", test) >= S(half specialist, test) − 0.03`.
  - Q4b passes iff for both tests `S("mixed", test) >= S(full specialist, test) − 0.05`.
  - Q5 passes iff every in-domain collision row has `recall >= 0.70`, `precision >= 0.25` and
    `brier < base_rate_brier`; a `None` in any of them fails Q5.
  - Q6 passes iff for every non-shipped config and test, max − min of horizon-10 skill over seeds is `<= 0.04`.
  - `detail` holds the numbers each verdict used. A prediction whose inputs are missing has `"pass": None`.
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

GOOD = {("base", "base"): [.20, .21, .19], ("base", "challenge"): [.05, .06, .04],
        ("challenge", "challenge"): [.20, .21, .19], ("challenge", "base"): [.05, .05, .05],
        ("base-half", "base"): [.17, .18, .16], ("base-half", "challenge"): [.03, .03, .03],
        ("challenge-half", "challenge"): [.17, .18, .16], ("challenge-half", "base"): [.03, .03, .03],
        ("mixed", "base"): [.17, .17, .17], ("mixed", "challenge"): [.17, .17, .17],
        ("shipped", "base"): [.19], ("shipped", "challenge"): [.04]}


def cells(table):
    return [{"config": config, "seed": seed, "test": test, "horizon": horizon, "lidar_rmse": 1 - value,
             "persistence_lidar_rmse": 1.0, "skill": value, "goal_offset_rmse": .1, "velocity_rmse": .1,
             "attitude_rmse": .1}
            for (config, test), values in table.items() for seed, value in enumerate(values)
            for horizon in wm.HORIZONS]


def collision(recall=.9, precision=.4, brier=.001, base=.002):
    return [{"config": config, "seed": seed, "test": test, "recall": recall, "precision": precision,
             "brier": brier, "base_rate_brier": base}
            for config, tests in wm.IN_DOMAIN.items() for test in tests for seed in range(3)]


def verdicts(table=GOOD, **collision_arguments):
    return {key: value["pass"] for key, value in wm.predictions(cells(table), collision(**collision_arguments)).items()}


def test_skill():
    assert wm.skill(.5, 1.) == pytest.approx(.5)
    assert wm.skill(None, 1.) is None and wm.skill(.5, None) is None and wm.skill(.5, 0.) is None


def test_all_predictions_pass_on_the_good_table():
    assert verdicts() == {"Q1": True, "Q2": True, "Q3": True, "Q4a": True, "Q4b": True, "Q5": True, "Q6": True}


@pytest.mark.parametrize("change,failed", [
    ({("mixed", "base"): [-.01, 0., .01]}, {"Q1", "Q4a", "Q4b"}),
    ({("shipped", "base"): [.26]}, {"Q2"}),
    ({("base", "challenge"): [.16, .16, .16]}, {"Q3"}),
    ({("mixed", "challenge"): [.135, .135, .135]}, {"Q4a", "Q4b"}),
    ({("mixed", "challenge"): [.145, .145, .145]}, {"Q4b"}),
    ({("base-half", "challenge"): [.01, .03, .06]}, {"Q6"}),
])
def test_each_prediction_can_fail(change, failed):
    result = verdicts(GOOD | change)
    assert {key for key, value in result.items() if value is False} == failed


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
                             "goal_offset_rmse": .1, "velocity_rmse": .2, "attitude_rmse": .3} for h in wm.HORIZONS}
        block = {"recall_at_0.5": .9, "precision_at_0.5": .4, "brier_score": .001, "base_rate_brier_score": .002}
        (run / f"forecast-{test}/forecast.json").write_text(
            json.dumps({"horizons": horizons, "one_step_collision_all_transitions": block}))
    history = [{"epoch": 1, "train_loss": 1., "val_loss": .5}, {"epoch": 2, "train_loss": .9, "val_loss": .3},
               {"epoch": 3, "train_loss": .8, "val_loss": .3}]
    (run / "training.json").write_text(json.dumps({"history": history, "seconds": 1.5, "train_transitions": 7}))


def test_collect_and_main_read_the_run_tree(tmp_path):
    root = tmp_path / "runs"
    for seed in range(3):
        write_run(root, "base", seed, .8)
    write_run(root, "_epochs30", 0, .1)
    data = wm.collect(root)
    assert {cell["config"] for cell in data["cells"]} == {"base"}
    assert len(data["cells"]) == 3 * 2 * 4
    ten = [cell for cell in data["cells"] if cell["horizon"] == 10]
    assert all(cell["skill"] == pytest.approx(.2) and cell["velocity_rmse"] == .2 for cell in ten)
    assert all(cell["skill"] is None for cell in data["cells"] if cell["horizon"] == 20)
    assert data["training"][0] == {"config": "base", "seed": 0, "epochs": 3, "best_epoch": 2,
                                   "best_val_loss": .3, "seconds": 1.5, "train_transitions": 7}
    assert len(data["collision"]) == 6 and data["collision"][0]["base_rate_brier"] == .002
    rows = wm.summarise(data["cells"])
    assert {row["horizon"] for row in rows} == {1, 5, 10}
    assert all(row["seeds"] == 3 and row["skill_mean"] == pytest.approx(.2) for row in rows)
    wm.main(root, tmp_path / "out")
    written = json.loads((tmp_path / "out/matrix.json").read_text())
    assert set(written) == {"cells", "collision", "training", "summary", "predictions"}
    for name in ["val_loss.png", "skill_base.png", "skill_challenge.png"]:
        assert (tmp_path / "out" / name).stat().st_size > 0
```

### Acceptance

1. Red first, then `pytest -q` green.
2. Diff adds only `scripts/world_matrix.py`.
3. Known-bad (Claude, scratch copy): `>=` flipped to `>` in Q3 with a table sitting exactly on 0.05 is
   noted as untested by design; flipping the sign of `skill`, using horizon 1 instead of 10 in `S`, and
   dropping the precision clause of Q5 must each turn a test red.
4. Claude reads the three PNGs produced from the real matrix in T5 before they are committed.

Commits: `Add failing world-matrix tests`, `Add world-matrix aggregation script`.

## T4 — Training runs (Claude)

1. `.gitignore`: add `!runs/world-matrix/` after `!runs/world/`. Commit `Track runs/world-matrix`.
2. `scripts/run_world_matrix.sh EPOCHS`: for seed in 0 1 2, launch the five configs of spec §3.2 in
   parallel (one process each, `torch.set_num_threads(1)` is already set by the CLI), `wait`, next seed.
   Each writes to `runs/world-matrix/<config>/seed<k>/` and its stdout to `train.log` there. The script
   refuses to start if a target `world.pt` exists.
3. Run with `EPOCHS=30`. Acceptance: fifteen `training.json`, each with 30 history rows and finite losses;
   `base/seed0` `data_sources` shows 200,068 transitions and no cap; capped sources are in [100000, 100600].
4. Determinism spot check: rerun `base/seed0` to `/tmp/p02/base-seed0`; `compare_training.py` against
   `runs/world-matrix/base/seed0` exits 0 (parallel runs did not change the result).
5. **Extension decision (spec §5), before any test evaluation:** print best epoch for the five seed-0
   runs. If any equals 30: move every `runs/world-matrix/<config>/seed<k>` to
   `runs/world-matrix/_epochs30/<config>/seed<k>`, delete the `world.pt` files there, rerun the script
   with `EPOCHS=60`. Record the five best epochs and the decision in `results.md` and commit before T5.

Commit: `Add phase 02 world-model training runs` (checkpoints, `training.json`, `loss.png`; not `train.log`).

## T5 — Evaluations, matrix, results (Claude)

1. `scripts/eval_world_matrix.sh`: for every `runs/world-matrix/<config>/seed<k>/world.pt` not under
   `_epochs30`, and for `runs/world/world.pt` → `runs/world-matrix/shipped/`, run
   `eval-world --split test --max-windows 100000` on `data/flights-local` (→ `forecast-base`) and
   `data/flights-challenge` (→ `forecast-challenge`). Refuses to overwrite an existing `forecast.json`. Run once.
2. Acceptance: 32 `forecast.json`; each has `windows` 871 (base) or 860 (challenge);
   `compare_forecast.py` of the two shipped files against the T0 goldens exits 0.
3. `$PY scripts/world_matrix.py runs/world-matrix docs/phases/02-world-model-training`. Inspect the PNGs.
4. Write `results.md`: the training table, the skill table (config × test × horizon, seed mean and
   range), the collision table, Q1–Q6 with the measured numbers and pass/fail exactly as
   `matrix.json` reports them, the extension decision, the half-data decomposition, and what the
   numbers do not show (spec §5). Hand-check two Q verdicts against the raw `forecast.json` files.

Commit: `Add phase 02 evaluations and results`.

## T6 — Gates, smokes, docs, merge, handoff (Claude)

1. Gates after the last code change: `pytest -q`; G1 and G2 compares again; **G4**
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
