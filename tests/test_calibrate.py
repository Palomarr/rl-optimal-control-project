import json
import math
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch

from dreamnav.calibrate import calibrate, ensemble_threshold, fit_platt, one_step_logits, quantile_threshold
from dreamnav.config import EnvConfig
from dreamnav.data import read_episodes, segments
from dreamnav.model import GRUWorldModel, checkpoint_calibration, collision_probability, load_world_model


def s(x):
    return 1 / (1 + math.exp(-x))


def save_world(path, seed=0, **extra):
    torch.manual_seed(seed)
    model = GRUWorldModel()
    with torch.no_grad():
        model.collision.weight.mul_(8)                           # spread the logits of an untrained model
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_layout_ids": [0, 1],
                "val_layout_ids": [1_000_000], "train_transitions": 100, "seed": seed} | extra, path)
    return path


def write_val(root, world=None, slope=3.0, lengths=(80,) * 6, first_id=1_000_100, manifest=None, **override):
    """Flags are drawn from sigmoid(slope * (z - median z)) of the world's own logits; none without a world."""
    directory = root / "val"
    directory.mkdir(parents=True)
    rng = np.random.default_rng(first_id)
    episodes = []
    for length in lengths:
        obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
        ended = np.zeros(length, dtype=bool)
        ended[-1] = True
        changed = np.zeros(length, dtype=bool)
        changed[length // 2] = True
        episodes.append({"observations": obs[:-1], "next_observations": obs[1:],
                         "actions": rng.uniform(-1, 1, (length, 4)).astype(np.float32),
                         "collisions": np.zeros(length, dtype=bool), "goal_changed": changed,
                         "terminated": ended, "truncated": np.zeros(length, dtype=bool),
                         "sensor_validity": np.ones((length, 32), dtype=bool)})
    if world is not None:
        z = one_step_logits(load_world_model(world)[0], episodes)[0].double().numpy()
        flags = rng.random(len(z)) < 1 / (1 + np.exp(-slope * (z - np.median(z))))
        offset = 0
        for ep in episodes:
            ep["collisions"] = flags[offset:offset + len(ep["actions"])]
            offset += len(ep["actions"])
    for index, ep in enumerate(episodes):
        np.savez(directory / f"episode-{index:06d}.npz", layout_id=np.array(first_id + index), **ep)
    config = asdict(EnvConfig()) | override
    (directory / "manifest.json").write_text(json.dumps({"env_config": config, "split": "val"} | (manifest or {})))
    return root


def nll(z, y, a, b):
    p = 1 / (1 + np.exp(-(a * z + b)))
    return float(-np.mean(np.where(y, np.log(p), np.log1p(-p))))


def test_probability_helper_and_checkpoint_keys():
    z = torch.tensor([-2.0, 0.0, 3.0])
    assert torch.equal(collision_probability(z), torch.sigmoid(z))
    torch.testing.assert_close(collision_probability(z, 2.0, -1.0), torch.sigmoid(2 * z - 1))
    assert checkpoint_calibration({}) == (1.0, 0.0, None)
    full = {"collision_a": 2.0, "collision_b": -1.0, "risk_threshold": 0.4}
    assert checkpoint_calibration(full) == (2.0, -1.0, 0.4)
    assert checkpoint_calibration(full, uncalibrated=True) == (1.0, 0.0, None)
    assert checkpoint_calibration({"collision_b": -1.0}) == (1.0, -1.0, None)
    assert checkpoint_calibration({"risk_threshold": 0.4}) == (1.0, 0.0, 0.4)


def test_one_step_logits_match_a_step_by_step_loop(tmp_path):
    world = save_world(tmp_path / "world.pt")
    data = write_val(tmp_path / "v", world, lengths=(300, 40))       # segments of 151 and 149: two chunks each
    model, _ = load_world_model(world)
    episodes = read_episodes(data / "val")
    logits, labels = one_step_logits(model, episodes)
    slow = []
    with torch.inference_mode():
        for ep in episodes:
            for begin, end in segments(ep):
                hidden = None
                for t in range(begin, end):
                    _, logit, hidden = model.step(torch.tensor(ep["observations"][t:t + 1]),
                                                  torch.tensor(ep["actions"][t:t + 1]), hidden)
                    slow.append(float(logit[0]))
    assert logits.dtype == torch.float32 and logits.shape == (340,)
    torch.testing.assert_close(logits, torch.tensor(slow), rtol=0, atol=1e-5)
    assert labels.dtype == bool
    assert np.array_equal(labels, np.concatenate([ep["collisions"] for ep in episodes]))
    assert float(logits.std()) > 0.05                              # the fixture's logits do vary


def test_fit_recovers_known_parameters_and_is_the_optimum():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 200_000)
    y = rng.random(200_000) < 1 / (1 + np.exp(-(0.5 * z - 2)))
    a, b = fit_platt(z, y)
    assert type(a) is float and type(b) is float
    assert a == pytest.approx(0.5, abs=0.03) and b == pytest.approx(-2, abs=0.05)
    for da, db in [(1e-3, 0), (-1e-3, 0), (0, 1e-3), (0, -1e-3)]:
        assert nll(z, y, a, b) <= nll(z, y, a + da, b + db)
    a32, b32 = fit_platt(torch.tensor(z, dtype=torch.float32), torch.tensor(y))
    assert a32 == pytest.approx(a, abs=1e-4) and b32 == pytest.approx(b, abs=1e-4)
    for labels in (np.zeros(100, dtype=bool), np.ones(100, dtype=bool)):
        with pytest.raises(ValueError, match="both classes"):
            fit_platt(z[:100], labels)


def test_calibrate_writes_a_loadable_checkpoint(tmp_path):
    world = save_world(tmp_path / "world.pt")
    data = write_val(tmp_path / "v", world)
    before = torch.load(world, weights_only=True)
    result = calibrate(world, data, tmp_path / "cal.pt")
    model, checkpoint = load_world_model(tmp_path / "cal.pt")       # weights_only=True inside
    a, b, threshold = (checkpoint[key] for key in ("collision_a", "collision_b", "risk_threshold"))
    assert all(type(value) is float for value in (a, b, threshold)) and a > 0
    assert threshold == pytest.approx(s(a * math.log(0.85 / 0.15) + b), abs=1e-12)
    assert checkpoint_calibration(checkpoint) == (a, b, threshold)
    assert set(checkpoint) == set(before) | {"collision_a", "collision_b", "risk_threshold", "calibration"}
    for key, value in before.items():
        if key == "model":
            assert all(torch.equal(tensor, checkpoint["model"][name]) for name, tensor in value.items())
        else:
            assert checkpoint[key] == value
    logits, labels = one_step_logits(model, read_episodes(data / "val"))
    z = logits.double().numpy()
    info = checkpoint["calibration"]
    assert set(info) == {"data", "transitions", "positives", "nll_before", "nll_after", "uncalibrated_threshold"}
    assert info["data"] == [str(data)] and info["transitions"] == 480 and info["positives"] == int(labels.sum())
    assert type(info["transitions"]) is int and type(info["positives"]) is int
    assert 100 < info["positives"] < 380                             # the fixture has both classes
    assert info["nll_before"] == pytest.approx(nll(z, labels, 1, 0), abs=1e-6)
    assert info["nll_after"] == pytest.approx(nll(z, labels, a, b), abs=1e-6)
    assert info["nll_after"] < info["nll_before"] and info["uncalibrated_threshold"] == 0.85
    for da, db in [(1e-3, 0), (-1e-3, 0), (0, 1e-3), (0, -1e-3)]:
        assert nll(z, labels, a, b) <= nll(z, labels, a + da, b + db)
    assert result == {"collision_a": a, "collision_b": b, "risk_threshold": threshold} | info
    assert set(torch.load(world, weights_only=True)) == set(before)  # the source is untouched


def test_calibrate_threshold_argument_and_two_directories(tmp_path):
    world = save_world(tmp_path / "world.pt")
    first = write_val(tmp_path / "v1", world)
    second = write_val(tmp_path / "v2", world, lengths=(40, 40), first_id=1_000_200)
    result = calibrate(world, [first, str(second)], tmp_path / "cal.pt", uncalibrated_threshold=0.5)
    assert result["data"] == [str(first), str(second)] and result["transitions"] == 560
    assert result["uncalibrated_threshold"] == 0.5
    assert result["risk_threshold"] == pytest.approx(s(result["collision_b"]), abs=1e-12)   # logit(0.5) = 0
    model, _ = load_world_model(world)
    z1, y1 = one_step_logits(model, read_episodes(first / "val"))
    z2, y2 = one_step_logits(model, read_episodes(second / "val"))
    a, b = fit_platt(torch.cat([z1, z2]), np.concatenate([y1, y2]))
    assert result["collision_a"] == pytest.approx(a, abs=1e-6) and result["collision_b"] == pytest.approx(b, abs=1e-6)


def test_calibrate_refusals_write_nothing(tmp_path):
    world = save_world(tmp_path / "world.pt")
    good = write_val(tmp_path / "good", world)
    mix = {"mix": {"pilots": [["risky", 0.6], ["guided", 0.4]]}}
    cases = [(write_val(tmp_path / "risky", world, first_id=1_000_200, manifest=mix), "risky"),
             (write_val(tmp_path / "test", world, first_id=1_000_300, manifest={"split": "test"}), "test-split"),
             (write_val(tmp_path / "evalonly", world, first_id=1_000_400, manifest={"eval_only": True}), "eval_only"),
             (write_val(tmp_path / "overlap", world, first_id=0), "overlap"),
             (write_val(tmp_path / "negative", world, slope=-3.0, first_id=1_000_500), "not positive"),
             (write_val(tmp_path / "noflags", None, first_id=1_000_600), "both classes"),
             (write_val(tmp_path / "config", world, first_id=1_000_700, lidar_range=4.0), "mismatch")]
    for directory, message in cases:
        output = tmp_path / f"{directory.name}.pt"
        with pytest.raises(ValueError, match=message):
            calibrate(world, directory, output)
        assert not output.exists()
    for directory, message in cases[:2]:                             # a later directory is checked too
        with pytest.raises(ValueError, match=message) as error:
            calibrate(world, [good, directory], tmp_path / "second.pt")
        assert str(directory) in str(error.value) and not (tmp_path / "second.pt").exists()
    calibrate(world, good, tmp_path / "cal.pt")
    for source, output, message in [(world, tmp_path / "cal.pt", "already exists"), (world, world, "already exists"),
                                    (tmp_path / "cal.pt", tmp_path / "twice.pt", "already calibrated")]:
        with pytest.raises(ValueError, match=message):
            calibrate(source, good, output)
    assert not (tmp_path / "twice.pt").exists()
    assert "collision_a" not in torch.load(world, weights_only=True)


def test_quantile_threshold_literal():
    calibrations, thresholds = [(1.0, -1.0), (2.0, 0.0)], [0.3, 0.5]
    first = np.array([3, 3, 2] + [0] * 7, dtype=float)               # sigmoid(3) = .953, sigmoid(2) = .881
    second = np.array([3] + [0] * 9, dtype=float)
    result = quantile_threshold([first, second], calibrations, thresholds)
    assert set(result) == {"risk_threshold", "rule", "target_fraction", "achieved_fraction", "transitions", "member_count"}
    assert result["rule"] == "quantile" and result["transitions"] == 10 and result["member_count"] == 2
    assert type(result["risk_threshold"]) is float and type(result["transitions"]) is int
    assert result["target_fraction"] == pytest.approx(0.2)           # mean of .3 and .1
    assert result["risk_threshold"] == pytest.approx(((s(2) + 0.5) / 2 + (s(1) + 0.5) / 2) / 2, abs=1e-9)
    assert result["achieved_fraction"] == pytest.approx(0.2)
    tied = quantile_threshold([np.array([3, 3, 3] + [0] * 7, dtype=float), second], calibrations, thresholds)
    assert tied["target_fraction"] == pytest.approx(0.2)             # mean of .3 and .1: count 2
    assert tied["risk_threshold"] == pytest.approx((s(2) + 0.5) / 2, abs=1e-9)   # 2nd and 3rd are tied
    assert tied["achieved_fraction"] == pytest.approx(0.1)           # strict >
    other = quantile_threshold([first, np.array([3, 3] + [0] * 8, dtype=float)], calibrations, thresholds,
                               uncalibrated_threshold=0.9)           # sigmoid(2) is now below t
    assert other["target_fraction"] == pytest.approx(0.2)
    assert other["risk_threshold"] == pytest.approx(((s(2) + s(6)) / 2 + (s(1) + 0.5) / 2) / 2, abs=1e-9)
    none = quantile_threshold([np.zeros(10), np.zeros(10)], calibrations, thresholds)
    assert none["rule"] == "member_mean" and none["risk_threshold"] == pytest.approx(0.4)
    assert none["target_fraction"] == 0.0 and none["achieved_fraction"] == 0.0
    every = quantile_threshold([np.full(4, 3.0), np.full(4, 3.0)], calibrations, thresholds)
    assert every["target_fraction"] == 1.0 and every["achieved_fraction"] == 1.0
    assert every["risk_threshold"] == pytest.approx((s(2) + s(6)) / 4, abs=1e-9)   # midpoint with 0.0


def test_ensemble_threshold_file_and_refusals(tmp_path):
    members = [save_world(tmp_path / f"c{i}.pt", seed=i, collision_a=1.5, collision_b=-0.5 - i,
                          risk_threshold=0.3 + 0.1 * i) for i in range(2)]
    data = write_val(tmp_path / "v", members[0])
    output = tmp_path / "ensemble.json"
    result = ensemble_threshold(members, data, output, uncalibrated_threshold=0.05)
    assert json.loads(output.read_text()) == result
    logits = [one_step_logits(load_world_model(m)[0], read_episodes(data / "val"))[0].double().numpy() for m in members]
    expected = quantile_threshold(logits, [(1.5, -0.5), (1.5, -1.5)], [0.3, 0.4], uncalibrated_threshold=0.05)
    assert expected["rule"] == "quantile"                            # the fixture exercises the quantile branch
    assert set(result) == set(expected) | {"members", "data", "uncalibrated_threshold"}
    assert result["members"] == [str(m) for m in members] and result["data"] == [str(data)]
    assert result["uncalibrated_threshold"] == 0.05 and result["rule"] == "quantile"
    assert result["transitions"] == 480 and result["member_count"] == 2
    for key in ("risk_threshold", "target_fraction", "achieved_fraction"):
        assert result[key] == pytest.approx(expected[key], abs=1e-6)
    default = ensemble_threshold(members, data, tmp_path / "default.json")
    assert default["uncalibrated_threshold"] == 0.85
    plain = save_world(tmp_path / "plain.pt", seed=5)
    risky = write_val(tmp_path / "risky", members[0], first_id=1_000_200, manifest={"mix": {"pilots": [["risky", 1.0]]}})
    for worlds, directory, target, message in [(members[:1], data, "one.json", "at least two"),
                                               ([members[0], plain], data, "plain.json", "not calibrated"),
                                               (members, risky, "risky.json", "risky"),
                                               (members, data, "ensemble.json", "already exists")]:
        with pytest.raises(ValueError, match=message):
            ensemble_threshold(worlds, directory, tmp_path / target)
    assert not any((tmp_path / name).exists() for name in ("one.json", "plain.json", "risky.json"))


def test_cli_calibrate(tmp_path):
    world = save_world(tmp_path / "world.pt")
    data = write_val(tmp_path / "v", world)
    run = lambda *arguments: subprocess.run([sys.executable, "-m", "dreamnav", "calibrate", *arguments],
                                            capture_output=True, text=True)
    done = run("--world", str(world), "--data", str(data), "--output", str(tmp_path / "cal.pt"))
    assert done.returncode == 0, done.stderr
    assert "collision_a" in load_world_model(tmp_path / "cal.pt")[1]
    again = run("--world", str(world), "--data", str(data), "--output", str(tmp_path / "cal.pt"))
    assert again.returncode == 2 and "already exists" in again.stderr
    members = [str(save_world(tmp_path / f"c{i}.pt", seed=i, collision_a=1.5, collision_b=-0.5, risk_threshold=0.3))
               for i in range(2)]
    done = run("--ensemble", *members, "--data", str(data), "--output", str(tmp_path / "e.json"))
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "e.json").read_text())["members"] == members
    both = run("--world", str(world), "--ensemble", *members, "--data", str(data), "--output", str(tmp_path / "x"))
    assert both.returncode == 2 and not (tmp_path / "x").exists()


def test_a_zero_is_refused(tmp_path, monkeypatch):
    import dreamnav.calibrate as module
    world = save_world(tmp_path / "world.pt")
    data = write_val(tmp_path / "v", world)
    monkeypatch.setattr(module, "fit_platt", lambda logits, labels: (0.0, 0.5))
    with pytest.raises(ValueError, match="not positive"):
        module.calibrate(world, data, tmp_path / "zero.pt")
    assert not (tmp_path / "zero.pt").exists()


def test_uncalibrated_count_is_strict():
    result = quantile_threshold([np.zeros(10), np.zeros(10)], [(1.0, -1.0), (2.0, 0.0)], [0.3, 0.5],
                                uncalibrated_threshold=0.5)                       # sigmoid(0) == 0.5 exactly
    assert result["rule"] == "member_mean" and result["target_fraction"] == 0.0


def test_count_rounds_to_nearest_not_up():
    logits = [np.array([3, 3] + [0] * 8, dtype=float), np.array([3] + [0] * 9, dtype=float),
              np.array([3] + [0] * 9, dtype=float)]                               # f * n = 4/3 -> count 1
    result = quantile_threshold(logits, [(1.0, 0.0)] * 3, [0.5] * 3)
    assert result["target_fraction"] == pytest.approx(4 / 30) and result["member_count"] == 3
    assert result["risk_threshold"] == pytest.approx((s(3) + (s(3) + 1) / 3) / 2, abs=1e-9)


def test_count_rounds_half_up():
    logits = [np.array([3, 3, 3] + [0] * 7, dtype=float), np.array([3, 3] + [0] * 8, dtype=float)]   # f * n = 2.5 -> 3
    result = quantile_threshold(logits, [(1.0, 0.0)] * 2, [0.5] * 2)
    assert result["target_fraction"] == pytest.approx(0.25)
    assert result["risk_threshold"] == pytest.approx(((s(3) + 0.5) / 2 + 0.5) / 2, abs=1e-9)


def test_ensemble_checks_every_member(tmp_path):
    members = [save_world(tmp_path / "c0.pt", seed=0, collision_a=1.5, collision_b=-0.5, risk_threshold=0.3),
               save_world(tmp_path / "c1.pt", seed=1, collision_a=1.5, collision_b=-0.5, risk_threshold=0.3,
                          train_layout_ids=[1_000_100])]
    data = write_val(tmp_path / "v", members[0])
    with pytest.raises(ValueError, match="overlap"):
        ensemble_threshold(members, data, tmp_path / "e.json")
    assert not (tmp_path / "e.json").exists()


def test_cli_passes_every_data_directory(tmp_path):
    world = save_world(tmp_path / "world.pt")
    first = write_val(tmp_path / "v1", world)
    second = write_val(tmp_path / "v2", world, lengths=(40, 40), first_id=1_000_200)
    done = subprocess.run([sys.executable, "-m", "dreamnav", "calibrate", "--world", str(world), "--data", str(first),
                           str(second), "--output", str(tmp_path / "cal.pt")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert load_world_model(tmp_path / "cal.pt")[1]["calibration"]["data"] == [str(first), str(second)]


def test_refusal_messages_name_the_directory_as_passed(tmp_path):
    world = save_world(tmp_path / "world.pt")
    risky = write_val(tmp_path / "risky", world, manifest={"mix": {"pilots": [["risky", 1.0]]}})
    overlap = write_val(tmp_path / "overlap", world, first_id=0)
    for directory, message in [(risky, "risky"), (overlap, "overlap")]:
        with pytest.raises(ValueError, match=message) as error:
            calibrate(world, directory, tmp_path / "out.pt")
        assert str(directory) in str(error.value) and str(directory / "val") not in str(error.value)


def test_cli_ensemble_passes_every_data_directory(tmp_path):
    members = [str(save_world(tmp_path / f"c{i}.pt", seed=i, collision_a=1.5, collision_b=-0.5, risk_threshold=0.3))
               for i in range(2)]
    first = write_val(tmp_path / "v1", members[0])
    second = write_val(tmp_path / "v2", members[0], lengths=(40, 40), first_id=1_000_200)
    done = subprocess.run([sys.executable, "-m", "dreamnav", "calibrate", "--ensemble", *members, "--data", str(first),
                           str(second), "--output", str(tmp_path / "e.json")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    result = json.loads((tmp_path / "e.json").read_text())
    assert result["data"] == [str(first), str(second)] and result["transitions"] == 560
