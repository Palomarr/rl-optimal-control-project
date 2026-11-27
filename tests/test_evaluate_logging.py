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
    assert [manifest["seed"], manifest["pilot"], manifest["complete"]] == [1, "guided", True]
    assert len(read_episodes(tmp_path / "demolog/test")) == 1
