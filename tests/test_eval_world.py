import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

import dreamnav
from dreamnav.calibrate import one_step_logits
from dreamnav.config import EnvConfig
from dreamnav.data import read_episodes
from dreamnav.evaluate import ece, evaluate_world, reliability
from dreamnav.model import GRUWorldModel, load_world_model

OLD_HORIZON = {"samples", "collision_positives", "collision_brier_score", "collision_recall_at_0.5",
               "state_normalized_rmse", "lidar_rmse", "persistence_state_normalized_rmse", "persistence_lidar_rmse",
               "velocity_rmse", "persistence_velocity_rmse", "attitude_rmse", "persistence_attitude_rmse",
               "goal_offset_rmse", "persistence_goal_offset_rmse"}
OLD_ONE_STEP = {"transitions", "positive_transitions", "brier_score", "recall_at_0.5", "precision_at_0.5",
                "base_rate_brier_score"}
FLAGS = {0: [0, 9, 24, 39]}                                          # h1 and h10 of window 0, h5 and h20 of window 20


def write_data(root, lengths=(45, 7), flags=FLAGS, first_id=2_000_000, split="test"):
    directory = root / split
    directory.mkdir(parents=True)
    rng = np.random.default_rng(first_id)
    for index, length in enumerate(lengths):
        obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
        collisions = np.zeros(length, dtype=bool)
        collisions[flags.get(index, [])] = True
        ended = np.zeros(length, dtype=bool)
        ended[-1] = True
        np.savez(directory / f"episode-{index:06d}.npz", observations=obs[:-1], next_observations=obs[1:],
                 actions=rng.uniform(-1, 1, (length, 4)).astype(np.float32), collisions=collisions,
                 goal_changed=np.zeros(length, dtype=bool), terminated=ended, truncated=np.zeros(length, dtype=bool),
                 sensor_validity=np.ones((length, 32), dtype=bool), layout_id=np.array(first_id + index))
    (directory / "manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig())}))
    return root


def save_world(path, **extra):
    torch.manual_seed(0)
    model = GRUWorldModel()
    with torch.no_grad():
        model.collision.weight.mul_(8)
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_layout_ids": [0],
                "val_layout_ids": [1_000_000]} | extra, path)
    return path


def forecast(world, data, output, **arguments):
    evaluate_world(world, data, output, **arguments)
    return json.loads((output / "forecast.json").read_text())


def test_ece_and_reliability_literal():
    assert ece(np.array([.05, .05, .95, .95]), np.array([0, 0, 1, 0])) == pytest.approx(0.25)
    assert ece(np.array([1.0, 1.0]), np.array([1, 1])) == 0.0        # p = 1 falls in the last bin
    assert ece(np.array([.05, .05, .05, .95]), np.array([0, 0, 0, 0])) == pytest.approx(0.275)
    assert ece(np.array([1.0, 1.0]), np.array([0, 0])) == pytest.approx(1.0)
    assert ece(np.array([0.1]), np.array([1])) == pytest.approx(0.9)
    assert ece(np.array([.2, .4]), np.array([1, 0]), bins=2) == pytest.approx(0.2)   # one bin: |.3 - .5|
    assert type(ece(np.array([.5]), np.array([True]))) is float
    table = reliability(np.array([.05, .05, .95, 1.0]), np.array([0, 0, 1, 0]))
    assert len(table) == 10 and [row["bin"] for row in table] == list(range(10))
    assert [row["count"] for row in table] == [2, 0, 0, 0, 0, 0, 0, 0, 0, 2]
    assert table[0] == {"bin": 0, "count": 2, "mean_probability": pytest.approx(.05), "positive_fraction": 0.0}
    assert table[9]["mean_probability"] == pytest.approx(.975) and table[9]["positive_fraction"] == 0.5
    assert table[4] == {"bin": 4, "count": 0, "mean_probability": None, "positive_fraction": None}


def test_old_keys_keep_their_values_and_the_calibrated_block_is_always_there(tmp_path):
    data = write_data(tmp_path / "data")
    plain = forecast(save_world(tmp_path / "plain.pt"), data, tmp_path / "plain", max_windows=0)
    shifted = forecast(save_world(tmp_path / "up.pt", collision_a=1.0, collision_b=20.0), data, tmp_path / "up",
                       max_windows=0)
    assert plain["windows"] == shifted["windows"] == 2 and plain["data"] == [str(data)]
    assert set(plain["horizons"]) == {"1", "5", "10", "20"}
    for horizon in plain["horizons"]:
        old, new = plain["horizons"][horizon], shifted["horizons"][horizon]
        assert set(old) == OLD_HORIZON | {"collision_precision_at_0.5", "calibrated_collision_brier_score",
                                          "calibrated_collision_recall_at_0.5", "calibrated_collision_precision_at_0.5"}
        assert {key: old[key] for key in OLD_HORIZON} == {key: new[key] for key in OLD_HORIZON}
        assert old["samples"] == 2 and old["collision_positives"] == 1
        assert old["calibrated_collision_brier_score"] == old["collision_brier_score"]       # identity
        assert old["calibrated_collision_recall_at_0.5"] == old["collision_recall_at_0.5"]
        assert old["calibrated_collision_precision_at_0.5"] == old["collision_precision_at_0.5"]
        assert new["calibrated_collision_brier_score"] == pytest.approx(0.5, abs=1e-4)       # p = 1 everywhere
        assert new["calibrated_collision_recall_at_0.5"] == 1.0
        assert new["calibrated_collision_precision_at_0.5"] == 0.5
    block, same = plain["one_step_collision_all_transitions"], shifted["one_step_collision_all_transitions"]
    assert set(block) == OLD_ONE_STEP | {"ece"} and block == same
    assert block["transitions"] == 52 and block["positive_transitions"] == 4
    model, _ = load_world_model(tmp_path / "plain.pt")
    logits, labels = one_step_logits(model, read_episodes(data / "test"))
    probs = torch.sigmoid(logits).numpy().astype(float)
    assert block["ece"] == pytest.approx(ece(probs, labels), abs=1e-6)
    assert block["brier_score"] == pytest.approx(float(np.mean((probs - labels) ** 2)), abs=1e-6)
    identity = plain["calibrated"]
    assert set(identity) == {"present", "collision_a", "collision_b", "risk_threshold", "one_step_collision_all_transitions"}
    assert [identity[k] for k in ("present", "collision_a", "collision_b")] == [False, 1.0, 0.0]
    inner = identity["one_step_collision_all_transitions"]
    shared = {"brier_score", "recall_at_0.5", "precision_at_0.5", "ece", "base_rate_brier_score"}
    assert set(inner) == shared | {"recall_at_risk_threshold", "precision_at_risk_threshold"}
    assert {key: inner[key] for key in shared} == {key: block[key] for key in shared}
    up = shifted["calibrated"]
    assert [up[k] for k in ("present", "collision_a", "collision_b")] == [True, 1.0, 20.0]
    inner = up["one_step_collision_all_transitions"]
    assert inner["brier_score"] == pytest.approx(48 / 52, abs=1e-4) and inner["ece"] == pytest.approx(48 / 52, abs=1e-4)
    assert inner["recall_at_0.5"] == 1.0 and inner["precision_at_0.5"] == pytest.approx(4 / 52)
    assert inner["base_rate_brier_score"] == block["base_rate_brier_score"]
    for name in ("uncalibrated", "calibrated"):
        assert sum(row["count"] for row in shifted["reliability"][name]) == 52
    assert shifted["reliability"]["calibrated"][9]["count"] == 52
    assert shifted["reliability"]["uncalibrated"] == plain["reliability"]["uncalibrated"]
    assert (tmp_path / "up/reliability.png").stat().st_size > 0 and (tmp_path / "up/forecast.png").exists()


def test_a_fitted_map_is_used_and_low_probabilities_give_no_predicted_positive(tmp_path):
    data = write_data(tmp_path / "data")
    down = forecast(save_world(tmp_path / "down.pt", collision_a=2.0, collision_b=-20.0), data, tmp_path / "down",
                    max_windows=0)
    for horizon in down["horizons"].values():
        assert horizon["calibrated_collision_brier_score"] == pytest.approx(0.5, abs=1e-4)   # one positive of two
        assert horizon["calibrated_collision_recall_at_0.5"] == 0.0
        assert horizon["calibrated_collision_precision_at_0.5"] is None
    inner = down["calibrated"]["one_step_collision_all_transitions"]
    assert inner["precision_at_0.5"] is None and inner["recall_at_0.5"] == 0.0
    fitted = forecast(save_world(tmp_path / "fit.pt", collision_a=2.0, collision_b=1.0), data, tmp_path / "fit")
    model, _ = load_world_model(tmp_path / "fit.pt")
    logits, labels = one_step_logits(model, read_episodes(data / "test"))
    probs = torch.sigmoid(2 * logits + 1).numpy().astype(float)
    inner = fitted["calibrated"]["one_step_collision_all_transitions"]
    assert inner["brier_score"] == pytest.approx(float(np.mean((probs - labels) ** 2)), abs=1e-6)
    assert inner["ece"] == pytest.approx(ece(probs, labels), abs=1e-6)


def test_several_directories_and_window_limits(tmp_path):
    first = write_data(tmp_path / "a")
    second = write_data(tmp_path / "b", lengths=(65,), flags={}, first_id=2_000_100)
    world = save_world(tmp_path / "world.pt")
    one = forecast(world, first, tmp_path / "one")
    as_list = forecast(world, [str(first)], tmp_path / "list")
    assert one == as_list
    both = forecast(world, [first, second], tmp_path / "both", max_windows=0)
    assert both["data"] == [str(first), str(second)] and both["windows"] == 5        # 2 + 3
    assert both["one_step_collision_all_transitions"]["transitions"] == 117
    assert forecast(world, [first, second], tmp_path / "cap", max_windows=4)["windows"] == 4
    assert forecast(world, [first, second], tmp_path / "default")["windows"] == 5
    with pytest.raises(ValueError, match="max_windows"):
        evaluate_world(world, first, tmp_path / "neg", max_windows=-1)
    overlapping = write_data(tmp_path / "c", first_id=0)
    with pytest.raises(ValueError, match="overlap"):
        evaluate_world(world, [first, overlapping], tmp_path / "overlap")
    other = write_data(tmp_path / "d", first_id=2_000_200)
    manifest = other / "test/manifest.json"
    manifest.write_text(json.dumps({"env_config": asdict(EnvConfig()) | {"lidar_range": 4.0}}))
    with pytest.raises(ValueError, match="mismatch"):
        evaluate_world(world, [first, other], tmp_path / "config")


def test_cli_eval_world_takes_several_directories(tmp_path):
    first = write_data(tmp_path / "a")
    second = write_data(tmp_path / "b", lengths=(65,), flags={}, first_id=2_000_100)
    world = save_world(tmp_path / "world.pt")
    done = subprocess.run([sys.executable, "-m", "dreamnav", "eval-world", "--world", str(world), "--data", str(first),
                           str(second), "--max-windows", "0", "--output", str(tmp_path / "out")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "out/forecast.json").read_text())["windows"] == 5


def test_exactly_half_is_a_predicted_positive(tmp_path):
    data = write_data(tmp_path / "data")
    torch.manual_seed(0)
    model = GRUWorldModel()
    with torch.no_grad():
        model.collision.weight.zero_()
        model.collision.bias.zero_()
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_layout_ids": [0],
                "val_layout_ids": [1_000_000]}, tmp_path / "half.pt")
    half = forecast(tmp_path / "half.pt", data, tmp_path / "half", max_windows=0)
    for horizon in half["horizons"].values():
        assert horizon["collision_recall_at_0.5"] == 1.0 and horizon["collision_precision_at_0.5"] == 0.5
        assert horizon["calibrated_collision_recall_at_0.5"] == 1.0
        assert horizon["calibrated_collision_precision_at_0.5"] == 0.5
    block = half["one_step_collision_all_transitions"]
    assert block["recall_at_0.5"] == 1.0 and block["precision_at_0.5"] == pytest.approx(4 / 52)
    assert half["reliability"]["uncalibrated"][5]["count"] == 52


def test_per_horizon_calibrated_metrics_use_a(tmp_path):
    data = write_data(tmp_path / "data")
    flat = forecast(save_world(tmp_path / "flat.pt", collision_a=0.0, collision_b=0.0), data, tmp_path / "flat",
                    max_windows=0)                                             # p = 0.5 exactly, whatever the logit
    for horizon in flat["horizons"].values():
        assert horizon["calibrated_collision_brier_score"] == 0.25
        assert horizon["calibrated_collision_recall_at_0.5"] == 1.0
        assert horizon["calibrated_collision_precision_at_0.5"] == 0.5         # 0.5 counts as predicted positive
    inner = flat["calibrated"]["one_step_collision_all_transitions"]
    assert inner["brier_score"] == 0.25 and inner["precision_at_0.5"] == pytest.approx(4 / 52)


def test_uncalibrated_precision_ignores_the_map(tmp_path):
    data = write_data(tmp_path / "data")
    plain = forecast(save_world(tmp_path / "plain.pt"), data, tmp_path / "plain", max_windows=0)
    up = forecast(save_world(tmp_path / "up.pt", collision_a=1.0, collision_b=20.0), data, tmp_path / "up",
                  max_windows=0)
    for horizon in plain["horizons"]:
        assert up["horizons"][horizon]["collision_precision_at_0.5"] == plain["horizons"][horizon]["collision_precision_at_0.5"]


def test_two_directories_equal_one_merged_directory(tmp_path):
    first = write_data(tmp_path / "a")
    second = write_data(tmp_path / "b", lengths=(65, 50), flags={0: [3, 44], 1: [10]}, first_id=2_000_100)
    merged = tmp_path / "m"
    (merged / "test").mkdir(parents=True)
    shutil.copy(first / "test/manifest.json", merged / "test/manifest.json")
    files = sorted((first / "test").glob("episode-*.npz")) + sorted((second / "test").glob("episode-*.npz"))
    for index, path in enumerate(files):
        shutil.copy(path, merged / "test" / f"episode-{index:06d}.npz")
    world = save_world(tmp_path / "world.pt")
    for cap in (3, 0):
        one = forecast(world, merged, tmp_path / f"one{cap}", max_windows=cap)
        two = forecast(world, [first, second], tmp_path / f"two{cap}", max_windows=cap)
        assert one["windows"] == two["windows"] == (3 if cap else 7)
        assert {k: v for k, v in one.items() if k != "data"} == {k: v for k, v in two.items() if k != "data"}


def test_test_data_may_not_overlap_validation_layouts(tmp_path):
    first = write_data(tmp_path / "a")
    second = write_data(tmp_path / "v", first_id=1_000_000)
    with pytest.raises(ValueError, match="validation layouts"):
        evaluate_world(save_world(tmp_path / "world.pt"), [first, second], tmp_path / "out")


def test_recall_and_precision_at_the_remapped_threshold(tmp_path):
    data = write_data(tmp_path / "data")
    plain = forecast(save_world(tmp_path / "plain.pt"), data, tmp_path / "plain", max_windows=0)
    inner = plain["calibrated"]["one_step_collision_all_transitions"]
    assert plain["calibrated"]["risk_threshold"] is None             # no threshold in the checkpoint: nothing to report
    assert inner["recall_at_risk_threshold"] is None and inner["precision_at_risk_threshold"] is None
    model, _ = load_world_model(tmp_path / "plain.pt")
    logits, labels = one_step_logits(model, read_episodes(data / "test"))
    probs = torch.sigmoid(0.5 * logits.double() - 1.0).numpy()
    ordered = np.sort(probs[labels])
    threshold = float((ordered[1] + ordered[2]) / 2)                 # about 0.082: two of the four positives are above it
    assert int((probs > threshold).sum()) == 32 and np.abs(probs - threshold).min() > 1e-5
    mapped = forecast(save_world(tmp_path / "map.pt", collision_a=0.5, collision_b=-1.0, risk_threshold=threshold),
                      data, tmp_path / "map", max_windows=0)
    assert mapped["calibrated"]["risk_threshold"] == threshold
    inner = mapped["calibrated"]["one_step_collision_all_transitions"]
    assert inner["recall_at_risk_threshold"] == 0.5 and inner["precision_at_risk_threshold"] == pytest.approx(2 / 32)
    assert inner["recall_at_0.5"] == 0.0 and inner["precision_at_0.5"] is None    # the map lowers every probability
    assert "recall_at_risk_threshold" not in mapped["one_step_collision_all_transitions"]
    flat = forecast(save_world(tmp_path / "flat.pt", collision_a=0.0, collision_b=0.0, risk_threshold=0.5), data,
                    tmp_path / "flat", max_windows=0)["calibrated"]["one_step_collision_all_transitions"]
    assert flat["recall_at_risk_threshold"] == 0.0 and flat["precision_at_risk_threshold"] is None   # strictly above
    low = forecast(save_world(tmp_path / "low.pt", collision_a=0.0, collision_b=0.0, risk_threshold=0.25), data,
                   tmp_path / "low", max_windows=0)["calibrated"]["one_step_collision_all_transitions"]
    assert low["recall_at_risk_threshold"] == 1.0 and low["precision_at_risk_threshold"] == pytest.approx(4 / 52)


def test_ece_and_reliability_bin_edges():
    assert ece(np.array([0.0, .08]), np.array([1, 0])) == pytest.approx(0.46)        # p = 0 shares bin 0: |.04 - .5|
    assert ece(np.array([.85, .95]), np.array([1, 0])) == pytest.approx(0.55)        # bins 8 and 9 stay apart
    assert ece(np.array([.95]), np.array([0]), bins=20) == pytest.approx(0.95)       # bin 19 of 20
    table = reliability(np.array([.06, .17]), np.array([0, 1]))
    assert [row["count"] for row in table] == [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]         # floor, not round
    assert table[0]["mean_probability"] == pytest.approx(.06) and table[0]["positive_fraction"] == 0.0
    assert table[1]["mean_probability"] == pytest.approx(.17) and table[1]["positive_fraction"] == 1.0
    four = reliability(np.array([.1, .6, 1.0]), np.array([0, 1, 1]), bins=4)
    assert [row["bin"] for row in four] == [0, 1, 2, 3] and [row["count"] for row in four] == [1, 0, 1, 1]


def test_every_directory_is_checked_whatever_its_position(tmp_path):
    first = write_data(tmp_path / "a")
    world = save_world(tmp_path / "world.pt")
    with pytest.raises(ValueError, match="overlap"):
        evaluate_world(world, [write_data(tmp_path / "c", first_id=0), first], tmp_path / "train")
    with pytest.raises(ValueError, match="validation layouts"):
        evaluate_world(world, [write_data(tmp_path / "v", first_id=1_000_000), first], tmp_path / "val")
    other = write_data(tmp_path / "d", first_id=2_000_200)
    (other / "test/manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig()) | {"lidar_range": 4.0}}))
    with pytest.raises(ValueError, match="mismatch"):
        evaluate_world(world, [other, first], tmp_path / "config")


def test_per_horizon_precision_is_true_positives_over_predicted_positives(tmp_path):
    # Six windows (starts 0, 20, ..., 100). The bias shift puts the 0.5 cut inside the model's own spread, so the
    # predicted positives are windows {0, 40, 80} at h1, {0, 40, 60} at h5, {0, 40} at h10 and {0, 60} at h20.
    flags = {0: [0, 20, 4, 24, 9, 49, 19, 79]}                       # h1: w0 w20; h5: w0 w20; h10: w0 w40; h20: w0 w60
    data = write_data(tmp_path / "data", lengths=(125,), flags=flags)
    torch.manual_seed(0)
    model = GRUWorldModel()
    with torch.no_grad():
        model.collision.weight.mul_(8)
        model.collision.bias.add_(2.8343)                            # logit of 1 - 0.0555
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_layout_ids": [0],
                "val_layout_ids": [1_000_000]}, tmp_path / "cut.pt")
    cut = forecast(tmp_path / "cut.pt", data, tmp_path / "cut", max_windows=0)
    assert cut["windows"] == 6
    expected = {"1": (1 / 3, 0.5), "5": (1 / 3, 0.5), "10": (1.0, 1.0), "20": (1.0, 1.0)}
    for horizon, (precision, recall) in expected.items():
        values = cut["horizons"][horizon]
        assert values["samples"] == 6 and values["collision_positives"] == 2
        assert values["collision_precision_at_0.5"] == pytest.approx(precision)
        assert values["collision_recall_at_0.5"] == pytest.approx(recall)
        assert values["calibrated_collision_precision_at_0.5"] == pytest.approx(precision)
        assert values["calibrated_collision_recall_at_0.5"] == pytest.approx(recall)


def test_recalls_are_none_without_positives(tmp_path):
    data = write_data(tmp_path / "data", flags={})
    flat = forecast(save_world(tmp_path / "flat.pt", collision_a=0.0, collision_b=0.0, risk_threshold=0.25), data,
                    tmp_path / "flat", max_windows=0)                # p = 0.5 everywhere: all predicted positive
    for horizon in flat["horizons"].values():
        assert horizon["collision_positives"] == 0 and horizon["collision_recall_at_0.5"] is None
        assert horizon["calibrated_collision_recall_at_0.5"] is None
        assert horizon["calibrated_collision_precision_at_0.5"] == 0.0
    assert flat["one_step_collision_all_transitions"]["recall_at_0.5"] is None
    inner = flat["calibrated"]["one_step_collision_all_transitions"]
    assert inner["recall_at_0.5"] is None and inner["precision_at_0.5"] == 0.0
    assert inner["recall_at_risk_threshold"] is None and inner["precision_at_risk_threshold"] == 0.0


def test_the_block_reports_the_checkpoint_map_and_threshold_as_stored(tmp_path):
    data = write_data(tmp_path / "data")
    same = forecast(save_world(tmp_path / "same.pt", collision_a=1.0, collision_b=0.0, risk_threshold=0.0), data,
                    tmp_path / "same")["calibrated"]
    assert same["present"] is True                                   # a fitted map that equals the identity is still present
    assert same["risk_threshold"] == 0.0 and same["risk_threshold"] is not None      # zero is a threshold, not "absent"
    inner = same["one_step_collision_all_transitions"]
    assert inner["recall_at_risk_threshold"] == 1.0 and inner["precision_at_risk_threshold"] == pytest.approx(4 / 52)
    only_a = forecast(save_world(tmp_path / "a.pt", collision_a=2.0, risk_threshold=1), data, tmp_path / "a")["calibrated"]
    assert [only_a[k] for k in ("present", "collision_a", "collision_b")] == [True, 2.0, 0.0]
    assert type(only_a["risk_threshold"]) is float and only_a["risk_threshold"] == 1.0
    inner = only_a["one_step_collision_all_transitions"]
    assert inner["recall_at_risk_threshold"] == 0.0 and inner["precision_at_risk_threshold"] is None


def test_cli_eval_world_one_directory_and_the_default(tmp_path):
    data = write_data(tmp_path / "data/flights")
    world = save_world(tmp_path / "world.pt")
    root = str(Path(dreamnav.__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")])))
    command = [sys.executable, "-m", "dreamnav", "eval-world", "--world", str(world), "--max-windows", "0"]
    one = subprocess.run(command + ["--data", str(data), "--output", str(tmp_path / "one")], capture_output=True,
                         text=True, cwd=tmp_path, env=env)
    assert one.returncode == 0, one.stderr
    written = json.loads((tmp_path / "one/forecast.json").read_text())
    assert written["data"] == [str(data)] and written["windows"] == 2
    default = subprocess.run(command + ["--output", str(tmp_path / "default")], capture_output=True, text=True,
                             cwd=tmp_path, env=env)
    assert default.returncode == 0, default.stderr
    written = json.loads((tmp_path / "default/forecast.json").read_text())
    assert written["data"] == ["data/flights"] and written["windows"] == 2
