import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

import dreamnav.calibrate as calibrate_module
import dreamnav.cli
from dreamnav.calibrate import calibrate_lead, one_step_logits
from dreamnav.config import EnvConfig
from dreamnav.data import lead_labels, read_episodes, segments
from dreamnav.model import GRUWorldModel, load_world_model


def save_world(path, seed=0, lead_steps=5, **extra):
    torch.manual_seed(seed)
    model = GRUWorldModel(lead_steps=lead_steps)
    with torch.no_grad():
        model.collision.weight.mul_(8)
        if lead_steps is not None:
            model.lead.weight.mul_(8)
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_layout_ids": [0, 1],
                "val_layout_ids": [1_000_000], "train_transitions": 100, "seed": seed, "lead_steps": lead_steps}
               | extra, path)
    return path


def write_val(root, world=None, slope=3.0, lengths=(80,) * 6, first_id=1_000_100, manifest=None, **override):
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


def calibrated(tmp_path, lead_steps=5):
    path = tmp_path / "world-cal.pt"
    save_world(path, 0, lead_steps=lead_steps, collision_a=1.0, collision_b=0.0, risk_threshold=0.5)
    return path


def test_refusals(tmp_path):
    data = write_val(tmp_path / "val", calibrated(tmp_path), 1.0, [30, 30])
    save_world(tmp_path / "raw.pt", 0, lead_steps=5)
    with pytest.raises(ValueError, match="calibrate"):
        calibrate_lead(tmp_path / "raw.pt", [data], tmp_path / "o1.pt")
    (tmp_path / "n").mkdir()
    no_head = calibrated(tmp_path / "n", lead_steps=None)
    with pytest.raises(ValueError, match="lead"):
        calibrate_lead(no_head, [data], tmp_path / "o2.pt")
    existing = tmp_path / "exists.pt"
    existing.write_text("x")
    with pytest.raises(FileExistsError):
        calibrate_lead(calibrated(tmp_path), [data], existing)


def test_writes_lead_keys_and_keeps_collision_keys(tmp_path, monkeypatch):
    world = calibrated(tmp_path)
    data = write_val(tmp_path / "val", world, 1.0, [30, 30])
    captured = {}

    def fake_fit(logits, labels):
        captured["logits"] = torch.as_tensor(logits).flatten()
        captured["labels"] = np.asarray(labels)
        return 2.0, -1.0
    monkeypatch.setattr(calibrate_module, "fit_platt", fake_fit)
    calibrate_lead(world, [data], tmp_path / "out.pt")
    saved = torch.load(tmp_path / "out.pt", weights_only=False)
    original = torch.load(world, weights_only=False)
    assert (saved["lead_a"], saved["lead_b"]) == (2.0, -1.0)
    assert saved["collision_a"] == original["collision_a"] and saved["risk_threshold"] == original["risk_threshold"]
    assert saved["collision_b"] == original["collision_b"]
    assert all(torch.equal(saved["model"][k], original["model"][k]) for k in original["model"])
    episodes = read_episodes(Path(data) / "val")
    expected = sum(int(lead_labels(ep["collisions"], 5)[b:e].sum()) for ep in episodes for b, e in segments(ep))
    assert int(captured["labels"].sum()) == expected == saved["lead_calibration"]["positives"]
    model = load_world_model(world)[0]
    with torch.inference_mode():
        reference = torch.cat([model(torch.tensor(ep["observations"][None, b:e]), torch.tensor(ep["actions"][None, b:e]),
                                     return_lead=True)[3].flatten() for ep in episodes for b, e in segments(ep)])
    torch.testing.assert_close(captured["logits"].float(), reference.float())
    with pytest.raises(ValueError, match="lead_a"):
        calibrate_lead(tmp_path / "out.pt", [data], tmp_path / "again.pt")


def test_negative_slope_refused(tmp_path, monkeypatch):
    world = calibrated(tmp_path)
    data = write_val(tmp_path / "val", world, 1.0, [30, 30])
    monkeypatch.setattr(calibrate_module, "fit_platt", lambda logits, labels: (-1.0, 0.0))
    with pytest.raises(ValueError, match="slope"):
        calibrate_lead(world, [data], tmp_path / "out.pt")


def test_cli_lead_dispatch_and_ensemble_refusal(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(calibrate_module, "calibrate_lead", lambda world, data, output: calls.append((world, data, output)) or {})
    monkeypatch.setattr(sys, "argv", ["dreamnav", "calibrate", "--lead", "--world", "w.pt", "--data", "d1", "d2",
                                      "--output", "o.pt"])
    dreamnav.cli.main()
    assert calls == [("w.pt", ["d1", "d2"], "o.pt")]
    monkeypatch.setattr(sys, "argv", ["dreamnav", "calibrate", "--lead", "--ensemble", "a.pt", "b.pt", "--data", "d",
                                      "--output", "o.pt"])
    with pytest.raises(SystemExit) as stop:
        dreamnav.cli.main()
    assert stop.value.code == 2 and len(calls) == 1


# Claude's extras (not in the plan's literal block)
def hand_episode(length=300, change=150, collisions=(152,)):
    rng = np.random.default_rng(7)
    obs = rng.normal(size=(length, 44)).astype(np.float32)
    flags = np.zeros(length, dtype=bool)
    flags[list(collisions)] = True
    changed = np.zeros(length, dtype=bool)
    changed[change] = True
    ended = np.zeros(length, dtype=bool)
    ended[-1] = True
    return {"observations": obs, "actions": rng.uniform(-1, 1, (length, 4)).astype(np.float32),
            "collisions": flags, "goal_changed": changed, "terminated": ended,
            "truncated": np.zeros(length, dtype=bool)}


def test_one_step_lead_logits_chunks_carry_hidden_and_labels_reach_back_across_segments(tmp_path):
    model = load_world_model(save_world(tmp_path / "w.pt", 3))[0]
    episodes = [hand_episode(), hand_episode(length=40, change=10, collisions=(0, 39))]
    assert [list(segments(ep)) for ep in episodes] == [[(0, 151), (151, 300)], [(0, 11), (11, 40)]]
    logits, labels = calibrate_module.one_step_lead_logits(model, episodes)
    expected = np.zeros(340, dtype=bool)
    expected[148:153] = True
    expected[300] = True
    expected[335:340] = True
    assert isinstance(labels, np.ndarray) and labels.dtype == bool
    np.testing.assert_array_equal(labels, expected)
    with torch.inference_mode():
        outputs = [model(torch.tensor(ep["observations"][None, b:e]), torch.tensor(ep["actions"][None, b:e]),
                         return_lead=True) for ep in episodes for b, e in segments(ep)]
    reference = torch.cat([out[3].flatten() for out in outputs])
    collision = torch.cat([out[1].flatten() for out in outputs])
    assert logits.shape == (340,) and logits.dtype == torch.float32
    torch.testing.assert_close(logits, reference)
    assert not torch.allclose(logits, collision)


def test_result_metadata_and_untouched_source(tmp_path, monkeypatch):
    world = calibrated(tmp_path)
    data = write_val(tmp_path / "val", world, 1.0, [30, 30])
    monkeypatch.setattr(calibrate_module, "fit_platt", lambda logits, labels: (1.5, -0.5))
    before = world.read_bytes()
    result = calibrate_lead(world, [data], tmp_path / "out.pt")
    assert world.read_bytes() == before
    saved = torch.load(tmp_path / "out.pt", weights_only=False)
    original = torch.load(world, weights_only=False)
    assert set(saved) == set(original) | {"lead_a", "lead_b", "lead_calibration"}
    assert all(saved[k] == original[k] for k in original if k != "model")
    assert (saved["lead_a"], saved["lead_b"]) == (1.5, -0.5)
    episodes = read_episodes(Path(data) / "val")
    positives = sum(int(lead_labels(ep["collisions"], 5).sum()) for ep in episodes)
    assert saved["lead_calibration"] == {"data": [str(data)], "windows": 60, "positives": positives, "lead_steps": 5}
    assert result == {"lead_a": saved["lead_a"], "lead_b": saved["lead_b"]} | saved["lead_calibration"]
    json.dumps(result)


@pytest.mark.parametrize("slope", [0.0, -1.0])
def test_non_positive_slope_writes_nothing(tmp_path, monkeypatch, slope):
    world = calibrated(tmp_path)
    data = write_val(tmp_path / "val", world, 1.0, [30, 30])
    monkeypatch.setattr(calibrate_module, "fit_platt", lambda logits, labels: (slope, 0.0))
    with pytest.raises(ValueError, match="slope"):
        calibrate_lead(world, [data], tmp_path / "out.pt")
    assert not (tmp_path / "out.pt").exists()


def test_existing_output_is_left_alone(tmp_path):
    world = calibrated(tmp_path)
    data = write_val(tmp_path / "val", world, 1.0, [30, 30])
    existing = tmp_path / "exists.pt"
    existing.write_text("x")
    with pytest.raises(FileExistsError):
        calibrate_lead(world, [data], existing)
    assert existing.read_text() == "x"


def test_cli_without_lead_still_runs_the_collision_calibration(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(calibrate_module, "calibrate_lead", lambda world, data, output: calls.append("lead") or {})
    monkeypatch.setattr(calibrate_module, "calibrate", lambda world, data, output: calls.append("collision") or {})
    monkeypatch.setattr(sys, "argv", ["dreamnav", "calibrate", "--world", "w.pt", "--data", "d", "--output", "o.pt"])
    dreamnav.cli.main()
    assert calls == ["collision"]
