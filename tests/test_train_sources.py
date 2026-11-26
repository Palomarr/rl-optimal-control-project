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
