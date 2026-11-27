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
from dreamnav.train import check_training_input

RECORD = {"directory", "scenario", "train_transitions_cap", "train_episodes", "train_transitions",
          "val_episodes", "val_transitions", "train_layouts", "val_layouts"}


def write_split(root, split, lengths, scenario="sparse", first_id=0, collide=False, manifest=None, **override):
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
    (directory / "manifest.json").write_text(json.dumps({"env_config": config} | (manifest or {})))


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
