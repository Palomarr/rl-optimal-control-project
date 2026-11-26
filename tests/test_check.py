import json
import shutil
import sys

import numpy as np
import pytest

from dreamnav.check import check_data, check_split
from dreamnav.config import EnvConfig
from dreamnav.data import collect, read_episodes

SPLITS = ["train", "val", "test"]
NEW_EPISODE_KEYS = ["pilot", "room", "start", "obstacle_centers", "obstacle_halves", "gates"]
NEW_MANIFEST_KEYS = ["pilot", "success_episodes", "timeout_episodes", "transitions_by_pilot"]
STAT_KEYS = {"episodes", "transitions", "success_episodes", "collision_episodes", "timeout_episodes",
             "transitions_by_pilot", "p10_min_range_piloted", "gate_episodes_piloted", "gate_crossing_piloted"}


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    root = tmp_path_factory.mktemp("good")
    for split in SPLITS:
        collect(root, EnvConfig(max_steps=60), split=split, transitions=200, seed=0)
    return root


@pytest.fixture
def data(good, tmp_path):
    return shutil.copytree(good, tmp_path / "data")


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def first(data, split="val"):
    path = sorted((data / split).glob("episode-*.npz"))[0]
    episode = load(path)
    assert len(episode["actions"]) >= 2
    return path, episode


def edit_manifest(data, split, change):
    path = data / split / "manifest.json"
    manifest = json.loads(path.read_text())
    change(manifest)
    path.write_text(json.dumps(manifest))


def failed(data, word):
    result = check_data(data)
    assert result["ok"] is False and result["failures"]
    assert any(word in failure for failure in result["failures"]), result["failures"]
    return result


def test_good_dataset_passes_and_writes_check_json(data):
    result = check_data(data)
    assert result["ok"] is True and result["failures"] == []
    assert set(result["splits"]) == set(SPLITS)
    assert json.loads((data / "check.json").read_text()) == result


def test_stats_match_a_recount(data):
    result = check_data(data)
    for split in SPLITS:
        stats, episodes = result["splits"][split], read_episodes(data / split)
        assert set(stats) == STAT_KEYS
        collided = sum(bool(ep["collisions"][-1]) for ep in episodes)
        timed_out = sum(bool(ep["truncated"][-1]) for ep in episodes)
        assert stats["episodes"] == len(episodes)
        assert stats["transitions"] == sum(len(ep["actions"]) for ep in episodes)
        assert stats["collision_episodes"] == collided and stats["timeout_episodes"] == timed_out
        assert stats["success_episodes"] == len(episodes) - collided - timed_out
        by_pilot = {}
        for ep in episodes:
            by_pilot[str(ep["pilot"])] = by_pilot.get(str(ep["pilot"]), 0) + len(ep["actions"])
        assert stats["transitions_by_pilot"] == by_pilot
        piloted = [ep["observations"][:, :32].min(1) for ep in episodes if str(ep["pilot"]) != "random"]
        assert piloted
        assert stats["p10_min_range_piloted"] == pytest.approx(float(np.percentile(np.concatenate(piloted), 10)))
        assert stats["gate_episodes_piloted"] == 0 and stats["gate_crossing_piloted"] == 0


def test_check_split_returns_failures_and_stats(data):
    failures, stats = check_split(data / "val", "val")
    assert failures == [] and set(stats) == STAT_KEYS
    failures, _ = check_split(data / "val", "test")
    assert any("layout_id" in failure for failure in failures)


def test_gate_stats_on_challenge_data(tmp_path):
    collect(tmp_path, EnvConfig(scenario="challenge"), split="train", transitions=1500, seed=0)
    failures, stats = check_split(tmp_path / "train", "train")
    assert failures == []
    with_gates = crossing = 0
    for ep in read_episodes(tmp_path / "train"):
        if str(ep["pilot"]) == "random" or len(ep["gates"]) == 0:
            continue
        with_gates += 1
        x = ep["positions"][:, 0]
        crossing += any(x.min() < gate[0] < x.max() for gate in ep["gates"])
    assert with_gates > 0
    assert stats["gate_episodes_piloted"] == with_gates and stats["gate_crossing_piloted"] == crossing


def test_nan_observation_fails(data):
    path, episode = first(data)
    episode["observations"][0, 35] = np.nan
    np.savez_compressed(path, **episode)
    result = failed(data, "finite")
    assert any(path.name in failure for failure in result["failures"])


def test_range_above_lidar_range_fails(data):
    path, episode = first(data)
    episode["observations"][0, 3] = 5.5
    np.savez_compressed(path, **episode)
    failed(data, "range")


def test_range_below_minimum_fails(data):
    path, episode = first(data)
    episode["next_observations"][-1, 3] = .05
    np.savez_compressed(path, **episode)
    failed(data, "range")


def test_action_outside_unit_box_fails(data):
    path, episode = first(data)
    episode["actions"][0, 2] = 1.5
    np.savez_compressed(path, **episode)
    failed(data, "action")


def test_early_collision_fails(data):
    path, episode = first(data)
    episode["collisions"][0] = True
    np.savez_compressed(path, **episode)
    failed(data, "collision")


def test_broken_state_continuity_fails(data):
    path, episode = first(data)
    episode["next_observations"][0, 33] += 1
    np.savez_compressed(path, **episode)
    failed(data, "continuity")


def test_broken_goal_continuity_fails(data):
    path, episode = first(data)
    assert not episode["goal_changed"][0]
    episode["next_observations"][0, 42] += 1
    np.savez_compressed(path, **episode)
    failed(data, "continuity")


def test_goal_columns_may_jump_where_the_goal_changed(data):
    path, episode = first(data)
    episode["goal_changed"][0] = True
    episode["observations"][1, 41:] += 1
    np.savez_compressed(path, **episode)
    assert check_data(data)["ok"] is True


def test_unfinished_episode_fails(data):
    path, episode = first(data)
    episode["terminated"][-1] = False
    episode["truncated"][-1] = False
    np.savez_compressed(path, **episode)
    failed(data, "termination")


def test_early_termination_flag_fails(data):
    path, episode = first(data)
    episode["truncated"][0] = True
    np.savez_compressed(path, **episode)
    failed(data, "termination")


def test_unequal_lengths_fail(data):
    path, episode = first(data)
    episode["goal_progress"] = episode["goal_progress"][:-1]
    np.savez_compressed(path, **episode)
    failed(data, "length")


def test_missing_key_fails(data):
    path, episode = first(data)
    del episode["sensor_validity"]
    np.savez_compressed(path, **episode)
    failed(data, "sensor_validity")


@pytest.mark.parametrize("layout_id", [999_999, 2_000_000])
def test_layout_id_outside_the_split_block_fails(data, layout_id):
    path, episode = first(data)
    episode["layout_id"] = np.array(layout_id)
    np.savez_compressed(path, **episode)
    failed(data, "layout_id")


def test_train_episode_copied_into_val_fails(data):
    source = sorted((data / "train").glob("episode-*.npz"))[0]
    shutil.copy(source, data / "val" / "episode-900000.npz")
    extra = len(load(source)["actions"])

    def bump(manifest):
        manifest["episodes"] += 1
        manifest["transitions"] += extra
    edit_manifest(data, "val", bump)
    result = failed(data, "disjoint")
    assert any("layout_id" in failure for failure in result["failures"])


def test_duplicate_layout_in_one_split_fails_only_uniqueness(data):
    path, episode = first(data)
    shutil.copy(path, data / "val" / "episode-900000.npz")

    def bump(manifest):
        manifest["episodes"] += 1
        manifest["transitions"] += len(episode["actions"])
    edit_manifest(data, "val", bump)
    result = failed(data, "unique")
    assert all("unique" in failure for failure in result["failures"])


def test_manifest_transition_count_mismatch_fails(data):
    def bump(manifest):
        manifest["transitions"] += 1
    edit_manifest(data, "test", bump)
    failed(data, "manifest")


def test_manifest_episode_count_mismatch_fails(data):
    def bump(manifest):
        manifest["episodes"] += 1
    edit_manifest(data, "test", bump)
    failed(data, "manifest")


def test_missing_split_fails(data):
    shutil.rmtree(data / "test")
    result = failed(data, "missing")
    assert set(result["splits"]) == {"train", "val"}


def test_no_piloted_transitions_gives_none_not_nan(data):
    for path in (data / "val").glob("episode-*.npz"):
        episode = load(path)
        episode["pilot"] = np.array("random")
        np.savez_compressed(path, **episode)
    result = check_data(data)
    assert result["ok"] is True and result["splits"]["val"]["p10_min_range_piloted"] is None
    assert "NaN" not in (data / "check.json").read_text()


def test_schema_1_dataset_passes(data):
    for split in SPLITS:
        for path in (data / split).glob("episode-*.npz"):
            episode = load(path)
            np.savez_compressed(path, **{key: value for key, value in episode.items() if key not in NEW_EPISODE_KEYS})

        def downgrade(manifest):
            manifest["schema_version"] = 1
            for key in NEW_MANIFEST_KEYS:
                del manifest[key]
        edit_manifest(data, split, downgrade)
    result = check_data(data)
    assert result["ok"] is True
    for split in SPLITS:
        stats, episodes = result["splits"][split], read_episodes(data / split)
        ranges = np.concatenate([ep["observations"][:, :32].min(1) for ep in episodes])
        assert stats["p10_min_range_piloted"] == pytest.approx(float(np.percentile(ranges, 10)))
        assert stats["transitions_by_pilot"] == {"unknown": stats["transitions"]}
        assert stats["gate_episodes_piloted"] == 0


def test_cli_exit_codes(data, monkeypatch, capsys):
    from dreamnav.cli import main
    monkeypatch.setattr(sys, "argv", ["dreamnav", "check-data", "--data", str(data)])
    assert not main()
    assert json.loads(capsys.readouterr().out)["ok"] is True

    def bump(manifest):
        manifest["transitions"] += 1
    edit_manifest(data, "train", bump)
    assert main() == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
