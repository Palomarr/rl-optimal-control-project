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


def test_ceiling_margin_gate_at_path_start_and_separator(tmp_path):
    directory = tmp_path / "set/train"
    directory.mkdir(parents=True)
    write_episode(directory, 0, 10, collide=True, final_z=2.75, gates=[[0.0, 0, .8]], xs=(0, 2))
    result = data_stats(tmp_path / "set", "train")
    assert result["all"]["floor_ceiling_collision_fraction"] == 0.0      # 2.75 is not above 3.0 - 0.2
    assert result["all"]["gates_total"] == 1 and result["all"]["gate_passages"] == 0   # a gate at the start is not passed
    assert stats_markdown(result).splitlines()[1] == "|" + "---|" * 14


@pytest.mark.parametrize("text", ["{not json", "[1, 2]", '{"schema_version": 1}', '{"env_config": {}}'])
def test_unusable_manifest_is_not_an_error(tmp_path, text):
    directory = tmp_path / "set/train"
    directory.mkdir(parents=True)
    write_episode(directory, 0, 10)
    write_episode(directory, 1, 10, scenario="sparse")
    (directory / "manifest.json").write_text(text)
    assert list(data_stats(tmp_path / "set", "train")["by_scenario"]) == ["legacy", "sparse"]
