import json
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig
from dreamnav.model import GRUWorldModel, TransformerWorldModel, load_world_model
from dreamnav.train import train_world

SMALL = dict(epochs=1, batch_size=4, length=8)
TINY = dict(d_model=16, layers=1, heads=2, feedforward=32, context=8)
GRU_KEYS = {"model", "epoch", "val_loss", "env_config", "train_transitions", "train_layout_ids",
            "val_layout_ids", "seed", "architecture", "schema_version", "data_sources"}


def write_split(root, split, lengths, first_id=0):
    directory = root / split
    directory.mkdir(parents=True)
    rng = np.random.default_rng(first_id)
    for index, length in enumerate(lengths):
        obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
        ended = np.zeros(length, dtype=bool)
        ended[-1] = True
        collisions = np.zeros(length, dtype=bool)
        collisions[-1] = True
        np.savez(directory / f"episode-{index:06d}.npz", observations=obs[:-1], next_observations=obs[1:],
                 actions=rng.uniform(-1, 1, (length, 4)).astype(np.float32), collisions=collisions,
                 goal_changed=np.zeros(length, dtype=bool), terminated=ended, truncated=np.zeros(length, dtype=bool),
                 sensor_validity=np.ones((length, 32), dtype=bool), layout_id=np.array(first_id + index))
    (directory / "manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig())}))


def dataset(root):
    write_split(root, "train", (30, 30, 30, 30), 0)
    write_split(root, "val", (30, 30), 1_000_000)
    return root


def count(model):
    return sum(p.numel() for p in model.parameters())


def test_training_a_transformer(tmp_path):
    result = train_world(dataset(tmp_path / "a"), tmp_path / "out", lead_steps=3, architecture="transformer",
                         model_config=TINY, **SMALL)
    checkpoint = torch.load(tmp_path / "out/world.pt", weights_only=True)
    assert checkpoint["architecture"] == "transformer" and checkpoint["model_config"] == TINY
    assert set(checkpoint) == GRU_KEYS | {"model_config", "lead_steps"}
    model, _ = load_world_model(tmp_path / "out/world.pt")
    assert isinstance(model, TransformerWorldModel) and model.lead_steps == 3
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert saved["architecture"] == "transformer" and saved["model_config"] == TINY
    assert saved["parameters"] == count(model) == result["parameters"]
    assert np.isfinite(saved["best_val_loss"])


def test_transformer_defaults_and_partial_configs(tmp_path):
    train_world(dataset(tmp_path / "a"), tmp_path / "out", architecture="transformer",
                model_config={"context": 16}, **SMALL)
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert saved["model_config"] == dict(d_model=64, layers=2, heads=4, feedforward=128, context=16)
    assert saved["parameters"] == count(TransformerWorldModel(context=16))
    checkpoint = torch.load(tmp_path / "out/world.pt", weights_only=True)
    assert checkpoint["model_config"] == saved["model_config"]
    train_world(tmp_path / "a", tmp_path / "none", architecture="transformer", **SMALL)
    model, checkpoint = load_world_model(tmp_path / "none/world.pt")
    assert isinstance(model, TransformerWorldModel)
    assert checkpoint["model_config"] == dict(d_model=64, layers=2, heads=4, feedforward=128, context=32)


def test_the_default_is_still_the_gru(tmp_path):
    train_world(dataset(tmp_path / "a"), tmp_path / "out", **SMALL)
    checkpoint = torch.load(tmp_path / "out/world.pt", weights_only=True)
    assert set(checkpoint) == GRU_KEYS and checkpoint["architecture"] == "gru"
    assert isinstance(load_world_model(tmp_path / "out/world.pt")[0], GRUWorldModel)
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert saved["architecture"] == "gru" and saved["model_config"] is None and saved["parameters"] == 95_853
    train_world(tmp_path / "a", tmp_path / "again", architecture="gru", **SMALL)
    again = torch.load(tmp_path / "again/world.pt", weights_only=True)
    assert all(torch.equal(value, again["model"][key]) for key, value in checkpoint["model"].items())


def test_refusals_come_before_any_work(tmp_path):
    missing = tmp_path / "no-such-data"
    with pytest.raises(ValueError, match="context"):
        train_world(missing, tmp_path / "o1", epochs=1, batch_size=4, length=16, architecture="transformer",
                    model_config=TINY)
    with pytest.raises(ValueError, match="architecture"):
        train_world(missing, tmp_path / "o2", architecture="lstm", **SMALL)
    with pytest.raises(ValueError, match="model_config"):
        train_world(missing, tmp_path / "o3", model_config=TINY, **SMALL)
    assert not any((tmp_path / name).exists() for name in ("o1", "o2", "o3"))


def run_cli(tmp_path, *flags):
    return subprocess.run([sys.executable, "-m", "dreamnav", "train-world", "--data", str(tmp_path / "a"),
                           "--epochs", "1", "--batch-size", "4", "--sequence-length", "8", *flags],
                          capture_output=True, text=True)


def test_cli_flags(tmp_path):
    dataset(tmp_path / "a")
    done = run_cli(tmp_path, "--architecture", "transformer", "--d-model", "16", "--layers", "1", "--heads", "2",
                   "--feedforward", "32", "--context", "8", "--lead-steps", "3", "--output", str(tmp_path / "tf"))
    assert done.returncode == 0, done.stderr
    saved = json.loads((tmp_path / "tf/training.json").read_text())
    assert saved["architecture"] == "transformer" and saved["model_config"] == TINY and saved["lead_steps"] == 3
    done = run_cli(tmp_path, "--output", str(tmp_path / "gru"))
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "gru/training.json").read_text())["architecture"] == "gru"
    done = run_cli(tmp_path, "--architecture", "transformer", "--context", "4", "--output", str(tmp_path / "bad"))
    assert done.returncode != 0 and "context" in done.stderr
    done = run_cli(tmp_path, "--architecture", "lstm", "--output", str(tmp_path / "bad2"))
    assert done.returncode != 0
