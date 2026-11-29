import inspect
import json
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dreamnav.config import EnvConfig
from dreamnav.data import EpisodeWindows, lead_labels, read_episodes
from dreamnav.model import GRUWorldModel, load_world_model
import dreamnav.train as train_module
from dreamnav.train import batch_loss, train_world

SMALL = dict(epochs=1, batch_size=4, length=8)


def write_split(root, split, lengths, first_id=0, collide=False):
    directory = root / split
    directory.mkdir(parents=True)
    rng = np.random.default_rng(first_id)
    for index, length in enumerate(lengths):
        obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
        ended = np.zeros(length, dtype=bool)
        ended[-1] = True
        collisions = np.zeros(length, dtype=bool)
        collisions[-1] = collide
        np.savez(directory / f"episode-{index:06d}.npz", observations=obs[:-1], next_observations=obs[1:],
                 actions=rng.uniform(-1, 1, (length, 4)).astype(np.float32), collisions=collisions,
                 goal_changed=np.zeros(length, dtype=bool), terminated=ended, truncated=np.zeros(length, dtype=bool),
                 sensor_validity=np.ones((length, 32), dtype=bool), layout_id=np.array(first_id + index))
    (directory / "manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig())}))


def dataset(root, collide=True):
    write_split(root, "train", (30, 30, 30, 30), 0, collide)
    write_split(root, "val", (30, 30), 1_000_000, collide)
    return root


def episode():
    n = 12                                                           # goal switch at 5, crash at 11
    obs = np.random.default_rng(0).normal(size=(n, 44)).astype(np.float32)
    collisions = np.zeros(n, dtype=bool)
    collisions[-1] = True
    return {"observations": obs, "actions": np.zeros((n, 4), dtype=np.float32), "next_observations": obs + .01,
            "collisions": collisions, "goal_changed": np.array([False] * 5 + [True] + [False] * 6),
            "terminated": np.array([False] * 11 + [True]), "truncated": np.zeros(n, dtype=bool),
            "sensor_validity": np.ones((n, 32), dtype=bool)}


def flags(*indices, n=8):
    out = np.zeros(n, dtype=bool)
    out[list(indices)] = True
    return out


def test_lead_labels_literal():
    assert lead_labels(flags(6), 3).tolist() == [False, False, False, False, True, True, True, False]
    assert lead_labels(flags(6), 1).tolist() == flags(6).tolist()
    assert lead_labels(flags(6), 10).tolist() == [True] * 7 + [False]
    assert lead_labels(flags(1), 5).tolist() == [True, True] + [False] * 6
    assert lead_labels(flags(), 5).tolist() == [False] * 8
    assert lead_labels(flags(1, 7), 2).tolist() == [True, True, False, False, False, False, True, True]
    assert lead_labels(flags(6), 3).dtype == bool


def test_windows_carry_labels_computed_on_the_whole_episode():
    windows = EpisodeWindows([episode()], 8, lead_steps=8)           # labels true for steps 4..11
    assert [w["mask"].sum().item() for w in windows] == [6, 2, 6, 2]
    assert windows[0]["lead"].tolist() == [0, 0, 0, 0, 1, 1, 0, 0]   # positives before the goal switch; padded
    assert windows[2]["lead"].tolist() == [1, 1, 1, 1, 1, 1, 0, 0]
    assert windows[0]["lead"].dtype == torch.float32
    assert windows[0]["collisions"].sum() == 0 and windows[2]["collisions"].sum() == 1
    plain = EpisodeWindows([episode()], 8)[0]
    assert set(plain) == {"observations", "actions", "next_observations", "collisions", "sensor_validity", "mask"}
    assert set(windows[0]) == set(plain) | {"lead"}


def test_lead_head_leaves_the_default_model_unchanged():
    torch.manual_seed(3)
    plain = GRUWorldModel()
    torch.manual_seed(3)
    lead = GRUWorldModel(lead_steps=5)
    keys = set(plain.state_dict())
    assert keys == {"mean", "std", "encoder.0.weight", "encoder.0.bias", "encoder.2.weight", "encoder.2.bias",
                    "gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0", "delta.weight",
                    "delta.bias", "collision.weight", "collision.bias"}
    assert set(lead.state_dict()) == keys | {"lead.weight", "lead.bias"}
    assert all(torch.equal(plain.state_dict()[key], lead.state_dict()[key]) for key in keys)
    assert lead.lead.bias.item() == -3 and lead.lead_steps == 5 and plain.lead_steps is None
    assert not hasattr(plain, "lead")
    obs, actions = torch.randn(2, 6, 44), torch.randn(2, 6, 4)
    prediction, collision, hidden, lead_logits = lead(obs, actions, return_lead=True)
    assert lead_logits.shape == collision.shape == (2, 6)
    assert not torch.equal(lead_logits, collision)
    three = lead(obs, actions)
    assert len(three) == 3 and torch.equal(three[0], prediction) and torch.equal(three[1], collision)
    step = lead.step(obs[:, 0], actions[:, 0], None, return_lead=True)
    assert len(step) == 4 and step[3].shape == (2,)
    torch.testing.assert_close(step[3], lead_logits[:, 0])
    assert len(lead.step(obs[:, 0], actions[:, 0])) == 3
    with pytest.raises(ValueError, match="lead head"):
        plain(obs, actions, return_lead=True)


def test_lead_term_of_the_loss():
    torch.manual_seed(2)
    model = GRUWorldModel(lead_steps=3)
    sample = {k: v[None] for k, v in EpisodeWindows([episode()], 8, lead_steps=3)[2].items()}
    assert sample["lead"].sum() == 3 and sample["mask"].sum() == 6
    plain = batch_loss(model, sample, torch.tensor(1.), 5)
    with_lead = batch_loss(model, sample, torch.tensor(1.), 5, lead_weight=torch.tensor(4.))
    lead_logits = model(sample["observations"], sample["actions"], return_lead=True)[3]
    bce = F.binary_cross_entropy_with_logits(lead_logits, sample["lead"], reduction="none", pos_weight=torch.tensor(4.))
    expected = 0.2 * (bce * sample["mask"]).sum() / sample["mask"].sum()
    assert expected > 0.05
    torch.testing.assert_close(with_lead - plain, expected, rtol=0, atol=1e-6)
    changed = {k: v.clone() for k, v in sample.items()}
    changed["lead"][:, 6:] = 1                                       # padding does not count
    torch.testing.assert_close(with_lead, batch_loss(model, changed, torch.tensor(1.), 5, lead_weight=torch.tensor(4.)))
    torch.testing.assert_close(plain, batch_loss(GRUWorldModel_like(model), sample, torch.tensor(1.), 5))
    total, base, lead = batch_loss(model, sample, torch.tensor(1.), 5, lead_weight=torch.tensor(4.), return_parts=True)
    torch.testing.assert_close(total, with_lead, rtol=0, atol=1e-7)
    torch.testing.assert_close(lead, expected, rtol=0, atol=1e-6)    # the term as it enters the total, 0.2 included
    torch.testing.assert_close(base, plain, rtol=0, atol=1e-5)
    assert total.shape == base.shape == lead.shape == ()
    total, base, lead = batch_loss(model, sample, torch.tensor(1.), 5, return_parts=True)
    assert lead.item() == 0.0
    torch.testing.assert_close(total, plain, rtol=0, atol=1e-7)
    torch.testing.assert_close(base, plain, rtol=0, atol=1e-7)


def GRUWorldModel_like(model):
    """A default model with the same shared weights: its loss is the lead model's loss without the term."""
    plain = GRUWorldModel()
    plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("lead.")})
    return plain


def test_training_with_a_lead_head(tmp_path):
    data = dataset(tmp_path / "a")
    result = train_world(data, tmp_path / "out", lead_steps=3, **SMALL)
    assert result["lead_steps"] == 3 and result["lead_positive_transitions"] == 12   # 4 episodes x 3 steps
    assert type(result["lead_positive_transitions"]) is int
    assert result["lead_positive_weight"] == 9.0                     # (120 - 12) / 12
    assert result["collision_positive_transitions"] == 4 and result["positive_weight"] == 20.0
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert [saved[k] for k in ("lead_steps", "lead_positive_transitions", "lead_positive_weight")] == [3, 12, 9.0]
    model, checkpoint = load_world_model(tmp_path / "out/world.pt")
    assert checkpoint["lead_steps"] == 3 and type(checkpoint["lead_steps"]) is int and model.lead_steps == 3
    loader = DataLoader(EpisodeWindows(read_episodes(data / "val"), 8, lead_steps=3), batch_size=4)
    with torch.inference_mode():
        expected = np.mean([batch_loss(model, batch, torch.tensor(20.), 5, lead_weight=torch.tensor(9.)).item()
                            for batch in loader])
        without = np.mean([batch_loss(model, batch, torch.tensor(20.), 5).item() for batch in loader])
    assert result["history"][0]["val_loss"] == pytest.approx(expected, abs=1e-6)
    assert expected - without > 0.01                                 # the lead term is in the validation loss
    row = result["history"][0]
    assert set(row) == {"epoch", "train_loss", "val_loss", "train_base_loss", "train_lead_loss", "val_base_loss",
                        "val_lead_loss"}
    assert row["val_base_loss"] == pytest.approx(without, abs=1e-5)  # the two parts are logged separately
    assert row["val_lead_loss"] == pytest.approx(expected - without, abs=1e-5)
    assert row["val_base_loss"] + row["val_lead_loss"] == pytest.approx(row["val_loss"], abs=1e-5)
    assert row["train_lead_loss"] > 0.01 and row["train_base_loss"] > 0.01
    assert row["train_base_loss"] + row["train_lead_loss"] == pytest.approx(row["train_loss"], abs=1e-5)
    assert result["best_val_loss"] == row["val_loss"]
    assert result["best_val_base_loss"] == row["val_base_loss"] and result["best_val_lead_loss"] == row["val_lead_loss"]
    assert [saved[k] for k in ("best_val_base_loss", "best_val_lead_loss")] == [row["val_base_loss"], row["val_lead_loss"]]
    assert saved["history"][0] == row
    plain = train_world(data, tmp_path / "plain", **SMALL)
    assert not {"lead_steps", "lead_positive_transitions", "lead_positive_weight", "patience", "best_epoch",
                "stopped_epoch", "best_val_base_loss", "best_val_lead_loss"} & set(plain)
    assert set(plain["history"][0]) == {"epoch", "train_loss", "val_loss"}
    plain_model, plain_checkpoint = load_world_model(tmp_path / "plain/world.pt")
    assert "lead_steps" not in plain_checkpoint and plain_model.lead_steps is None
    for bad in (0, -1):
        with pytest.raises(ValueError):
            train_world(data, tmp_path / "bad", lead_steps=bad, **SMALL)


SCRIPTS = [([5, 4, 4.5, 4.2, 4.1, 3], 2, 6, 4, 2), ([5, 4, 4.5, 4.2, 4.1, 3], 3, 6, 5, 2),
           ([5, 4, 4.5, 4.2, 4.1, 3], 4, 6, 6, 6), ([5, 5, 5, 1], 2, 4, 3, 1), ([5, 4, 3], 1, 3, 3, 3),
           ([5, 6, 4, 6, 6, 1], 2, 6, 5, 3)]


@pytest.mark.parametrize("script, patience, cap, stopped, best", SCRIPTS)
def test_patience_counts_consecutive_epochs_without_strict_improvement(tmp_path, monkeypatch, script, patience,
                                                                       cap, stopped, best):
    data = dataset(tmp_path / "a", collide=False)
    batches = len(DataLoader(EpisodeWindows(read_episodes(data / "val"), 8), batch_size=4))
    real, calls = train_module.batch_loss, []

    # The fake's call count assumes one validation directory (per-source loaders exist only with several).
    def fake(model, batch, *args, **kwargs):
        if model.training:
            return real(model, batch, *args, **kwargs)
        calls.append(1)
        return torch.tensor(float(script[(len(calls) - 1) // batches]), dtype=torch.float64)

    monkeypatch.setattr(train_module, "batch_loss", fake)
    result = train_world(data, tmp_path / "out", epochs=cap, batch_size=4, length=8, patience=patience)
    assert [row["val_loss"] for row in result["history"]] == [float(v) for v in script[:stopped]]
    assert [result[k] for k in ("patience", "stopped_epoch", "best_epoch")] == [patience, stopped, best]
    assert result["best_val_loss"] == float(script[best - 1])
    assert torch.load(tmp_path / "out/world.pt", weights_only=True)["epoch"] == best
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert [saved[k] for k in ("patience", "stopped_epoch", "best_epoch")] == [patience, stopped, best]


def test_no_patience_runs_every_epoch_and_bad_values_are_refused(tmp_path, monkeypatch):
    data = dataset(tmp_path / "a", collide=False)
    result = train_world(data, tmp_path / "out", epochs=3, batch_size=4, length=8)
    assert len(result["history"]) == 3 and "patience" not in result and "stopped_epoch" not in result
    for bad in (0, -2):
        with pytest.raises(ValueError):
            train_world(data, tmp_path / "bad", patience=bad, **SMALL)


def test_cli_patience_and_lead_steps(tmp_path):
    data = dataset(tmp_path / "a")
    done = subprocess.run([sys.executable, "-m", "dreamnav", "train-world", "--data", str(data), "--epochs", "2",
                           "--batch-size", "4", "--sequence-length", "8", "--patience", "1", "--lead-steps", "3",
                           "--output", str(tmp_path / "out")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert saved["patience"] == 1 and saved["lead_steps"] == 3 and saved["stopped_epoch"] in (1, 2)


def test_every_loss_call_has_the_lead_term_and_per_source_validation_too(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, first in ((a, 0), (b, 100)):
        write_split(root, "train", (30, 30, 30, 30), first, True)
        write_split(root, "val", (30, 30), 1_000_000 + first, True)
    real, seen = train_module.batch_loss, []

    def spy(model, batch, *args, **kwargs):
        bound = inspect.signature(real).bind(model, batch, *args, **kwargs).arguments
        seen.append((model.training, "lead" in batch, bound.get("lead_weight"), kwargs.get("return_parts")))
        return real(model, batch, *args, **kwargs)

    monkeypatch.setattr(train_module, "batch_loss", spy)
    result = train_world([a, b], tmp_path / "out", lead_steps=3, **SMALL)
    monkeypatch.undo()
    assert result["lead_positive_weight"] == 9.0
    assert {training for training, _, _, _ in seen} == {True, False}    # the training loss carries the term too
    assert all(has and weight is not None and float(weight) == 9.0 and parts is True for _, has, weight, parts in seen)
    model, _ = load_world_model(tmp_path / "out/world.pt")
    by_source = result["history"][0]["val_loss_by_source"]
    for directory in (a, b):
        loader = DataLoader(EpisodeWindows(read_episodes(directory / "val"), 8, lead_steps=3), batch_size=4)
        with torch.inference_mode():
            expected = np.mean([batch_loss(model, batch, torch.tensor(result["positive_weight"]), 5,
                                           lead_weight=torch.tensor(9.)).item() for batch in loader])
            without = np.mean([batch_loss(model, batch, torch.tensor(result["positive_weight"]), 5).item() for batch in loader])
        assert by_source[str(directory)] == pytest.approx(expected, abs=1e-6) and expected - without > 0.01


def test_lead_positive_weight_is_clamped(tmp_path):
    data = dataset(tmp_path / "a")
    assert train_world(data, tmp_path / "one", lead_steps=1, **SMALL)["lead_positive_weight"] == 20.0    # 116 / 4 = 29
    assert train_world(data, tmp_path / "all", lead_steps=30, **SMALL)["lead_positive_weight"] == 1.0    # 0 / 120
    none = train_world(dataset(tmp_path / "b", collide=False), tmp_path / "none", lead_steps=3, **SMALL)
    assert none["lead_positive_transitions"] == 0 and none["lead_positive_weight"] == 20.0


PARTS = [(5.0, 4.0, 1.0), (3.0, 2.75, 0.25), (4.0, 1.0, 3.0)]        # (total, base, lead) per epoch; the base is lowest in epoch 3


def test_the_best_epoch_is_chosen_on_the_total_and_its_two_parts_are_recorded(tmp_path, monkeypatch):
    data = dataset(tmp_path / "a")
    batches = len(DataLoader(EpisodeWindows(read_episodes(data / "val"), 8, lead_steps=3), batch_size=4))
    real, calls = train_module.batch_loss, []

    def fake(model, batch, *args, **kwargs):
        if model.training:
            return real(model, batch, *args, **kwargs)
        assert kwargs.get("return_parts") is True
        calls.append(1)
        return tuple(torch.tensor(value, dtype=torch.float64) for value in PARTS[(len(calls) - 1) // batches])

    monkeypatch.setattr(train_module, "batch_loss", fake)
    result = train_world(data, tmp_path / "out", epochs=3, batch_size=4, length=8, lead_steps=3, patience=5)
    assert [(row["val_loss"], row["val_base_loss"], row["val_lead_loss"]) for row in result["history"]] == PARTS
    assert result["best_epoch"] == 2 and result["best_val_loss"] == 3.0      # within the run, the total decides
    assert result["best_val_base_loss"] == 2.75 and result["best_val_lead_loss"] == 0.25
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert [saved[k] for k in ("best_val_loss", "best_val_base_loss", "best_val_lead_loss")] == [3.0, 2.75, 0.25]
    assert torch.load(tmp_path / "out/world.pt", weights_only=True)["epoch"] == 2


def test_each_window_takes_the_labels_of_its_own_episode():
    quiet = episode()
    quiet["collisions"] = np.zeros(12, dtype=bool)
    windows = EpisodeWindows([episode(), quiet], 8, lead_steps=3)    # crash episode: labels true for steps 9..11
    assert [w["lead"].sum().item() for w in windows] == [0, 0, 3, 2, 0, 0, 0, 0]
    windows = EpisodeWindows([quiet, episode()], 8, lead_steps=3)
    assert [w["lead"].sum().item() for w in windows] == [0, 0, 0, 0, 0, 0, 3, 2]


def test_training_steps_on_the_total_with_the_training_labels_and_logs_its_parts(tmp_path, monkeypatch):
    data = dataset(tmp_path / "a")
    real, positives, parts = train_module.batch_loss, [], []

    def spy(model, batch, *args, **kwargs):
        out = real(model, batch, *args, **kwargs)
        if model.training:
            positives.append(batch["lead"].sum().item())
            parts.append([part.item() for part in out])
        return out

    monkeypatch.setattr(train_module, "batch_loss", spy)
    result = train_world(data, tmp_path / "out", lead_steps=3, **SMALL)
    monkeypatch.undo()
    windows = EpisodeWindows(read_episodes(data / "train"), 8, lead_steps=3)
    assert sum(positives) == sum(w["lead"].sum().item() for w in windows) == 24    # 4 episodes x (1 + 3 + 2)
    assert sum(w["lead"].sum().item() for w in EpisodeWindows(read_episodes(data / "train"), 8, lead_steps=1)) == 8
    total, base, lead = np.mean(parts, axis=0)
    assert base - lead > 0.01                                        # the two parts cannot be mistaken for each other
    row = result["history"][0]
    assert [row[k] for k in ("train_loss", "train_base_loss", "train_lead_loss")] == pytest.approx([total, base, lead], abs=1e-9)
    model, _ = load_world_model(tmp_path / "out/world.pt")
    torch.manual_seed(0)
    initial = GRUWorldModel(lead_steps=3)
    assert torch.equal(initial.lead.bias, torch.tensor([-3.]))
    assert model.lead.bias.item() != -3                              # the optimiser stepped on the lead term
    assert not torch.equal(model.lead.weight, initial.lead.weight)


def test_a_run_without_the_head_calls_batch_loss_as_before(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, first in ((a, 0), (b, 100)):
        write_split(root, "train", (30, 30, 30, 30), first, True)
        write_split(root, "val", (30, 30), 1_000_000 + first, True)
    real, seen = train_module.batch_loss, []

    def spy(model, batch, *args, **kwargs):
        bound = inspect.signature(real).bind(model, batch, *args, **kwargs).arguments
        seen.append((model.training, set(bound), "lead" in batch))
        return real(model, batch, *args, **kwargs)

    monkeypatch.setattr(train_module, "batch_loss", spy)
    train_world([a, b], tmp_path / "out", patience=2, **SMALL)
    monkeypatch.undo()
    assert {training for training, _, _ in seen} == {True, False} and len(seen) > 16
    assert all(bound == {"model", "batch", "positive_weight", "rollout_steps"} and not has for _, bound, has in seen)


def test_cli_defaults_leave_patience_and_lead_steps_off(tmp_path):
    data = dataset(tmp_path / "a")
    done = subprocess.run([sys.executable, "-m", "dreamnav", "train-world", "--data", str(data), "--epochs", "1",
                           "--batch-size", "4", "--sequence-length", "8", "--output", str(tmp_path / "out")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert not {"patience", "best_epoch", "stopped_epoch", "lead_steps", "lead_positive_transitions",
                "lead_positive_weight", "best_val_base_loss", "best_val_lead_loss"} & set(saved)
    assert "lead_steps" not in torch.load(tmp_path / "out/world.pt", weights_only=True)
