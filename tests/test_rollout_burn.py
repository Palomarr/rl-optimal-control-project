import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from dreamnav.model import GRUWorldModel, TransformerWorldModel, prediction_difference
from dreamnav.train import batch_loss, train_world

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("ttt", ROOT / "tests/test_transformer_training.py")
ttt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ttt)


def batch(length=32, valid=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(4, length)
    mask[:, :valid] = 1
    return {"observations": torch.randn(4, length, 44, generator=g), "actions": torch.rand(4, length, 4, generator=g) * 2 - 1,
            "next_observations": torch.randn(4, length, 44, generator=g), "mask": mask,
            "collisions": (torch.rand(4, length, generator=g) < .1).float(), "sensor_validity": torch.ones(4, length, 32)}


def model():
    torch.manual_seed(0)
    return TransformerWorldModel(mean=torch.zeros(44), std=torch.ones(44) * 1.5, d_model=16, layers=1, heads=2,
                                 feedforward=32, context=32)


def expected(m, b, burn, steps):
    base = batch_loss(m, b, torch.tensor(1.))
    obs, actions, target, mask = b["observations"], b["actions"], b["next_observations"], b["mask"]
    _, _, hidden = m(obs[:, :burn], actions[:, :burn])
    current, total = obs[:, burn], torch.zeros(())
    for k in range(steps):
        t = burn + k
        current, _, hidden = m.step(current, actions[:, t], hidden)
        err = prediction_difference(current, target[:, t]) / m.std
        valid = torch.cat([b["sensor_validity"][:, t], torch.ones_like(err[:, 32:])], -1) * mask[:, t, None]
        total = total + (err.square() * valid).sum() / valid.sum().clamp_min(1)
    return base + .2 * total / steps


def test_lead_path_with_default_burn_is_todays_code():
    legacy = importlib.util.module_from_spec(spec := importlib.util.spec_from_file_location("legacy", ROOT / "tests/legacy_batch_loss.py"))
    spec.loader.exec_module(legacy)
    torch.manual_seed(1)
    m = TransformerWorldModel(mean=torch.zeros(44), std=torch.ones(44) * 1.5, lead_steps=5, d_model=16, layers=1,
                              heads=2, feedforward=32, context=32)
    b = batch() | {"lead": (torch.rand(4, 32, generator=torch.Generator().manual_seed(2)) < .2).float()}
    for steps in (0, 5):
        new = batch_loss(m, b, torch.tensor(1.), steps, lead_weight=torch.tensor(3.), return_parts=True)
        old = legacy.batch_loss(m, b, torch.tensor(1.), steps, lead_weight=torch.tensor(3.), return_parts=True)
        assert all(torch.equal(x, y) for x, y in zip(new, old))
    short = batch(length=8, valid=8)
    for steps in (0, 5, 7):                                    # no-lead default path, length 8
        assert torch.equal(batch_loss(m, short, torch.tensor(1.), steps),
                           legacy.batch_loss(m, short, torch.tensor(1.), steps))


def test_default_is_todays_burn_five():
    m, b = model(), batch()
    assert batch_loss(m, b, torch.tensor(1.), 5) == batch_loss(m, b, torch.tensor(1.), 5, rollout_burn=None)
    assert torch.allclose(batch_loss(m, b, torch.tensor(1.), 5), expected(m, b, 5, 5), atol=1e-6)


def test_short_windows_keep_todays_clamping():
    m, b = model(), batch(length=8, valid=8)
    assert torch.allclose(batch_loss(m, b, torch.tensor(1.), 5), expected(m, b, 5, 3), atol=1e-6)
    m, b = model(), batch(length=4, valid=4)
    assert torch.allclose(batch_loss(m, b, torch.tensor(1.), 5), expected(m, b, 3, 1), atol=1e-6)


@pytest.mark.parametrize("valid", [32, 20])
def test_burn_22_steps_10(valid):
    m, b = model(), batch(valid=valid)
    got = batch_loss(m, b, torch.tensor(1.), 10, rollout_burn=22)
    assert torch.allclose(got, expected(m, b, 22, 10), atol=1e-6)


def test_imagined_positions_are_22_to_31(monkeypatch):
    m, b = model(), batch()
    seen = []
    original = TransformerWorldModel.step

    def spy(self, observation, action, hidden=None, return_lead=False):
        seen.append(int(hidden[0].shape[1]))
        return original(self, observation, action, hidden, return_lead)

    monkeypatch.setattr(TransformerWorldModel, "step", spy)
    batch_loss(m, b, torch.tensor(1.), 10, rollout_burn=22)
    assert seen == list(range(22, 32))
    seen.clear()
    batch_loss(m, b, torch.tensor(1.), 5)
    assert seen == list(range(5, 10))


def test_train_world_checks_and_records(tmp_path):
    data = ttt.dataset(tmp_path / "a")
    with pytest.raises(ValueError, match="rollout_burn"):
        train_world(data, tmp_path / "x", epochs=1, batch_size=4, length=8, rollout_burn=5, rollout_steps=5)
    with pytest.raises(ValueError, match="rollout_burn"):
        train_world(data, tmp_path / "y", epochs=1, batch_size=4, length=8, rollout_burn=0)
    with pytest.raises(ValueError, match="rollout_burn"):
        train_world(data, tmp_path / "z", epochs=1, batch_size=4, length=8, rollout_burn=3, rollout_steps=0)
    assert not any((tmp_path / n).exists() for n in ("x", "y", "z"))
    train_world(data, tmp_path / "d", epochs=1, batch_size=4, length=8)                   # defaults still train
    assert json.loads((tmp_path / "d/training.json").read_text())["rollout_burn"] is None
    assert "rollout_burn" not in torch.load(tmp_path / "d/world.pt", weights_only=True)
    train_world(data, tmp_path / "e", epochs=1, batch_size=4, length=16, rollout_burn=6, rollout_steps=10,
                architecture="transformer", model_config=ttt.TINY | {"context": 16})
    assert json.loads((tmp_path / "e/training.json").read_text())["rollout_burn"] == 6
    assert torch.load(tmp_path / "e/world.pt", weights_only=True)["rollout_burn"] == 6


@pytest.mark.parametrize("lead_steps", [None, 5])
def test_every_call_site_uses_the_burn(tmp_path, monkeypatch, lead_steps):
    import dreamnav.train as train
    calls = []
    original = train.batch_loss

    def spy(model, batch, *args, **kwargs):
        calls.append((torch.is_grad_enabled(), kwargs.get("rollout_burn", "missing")))
        return original(model, batch, *args, **kwargs)

    monkeypatch.setattr(train, "batch_loss", spy)
    data = ttt.dataset(tmp_path / "a")
    other = tmp_path / "b"                      # a second val directory: per-source loaders exist only for >= 2
    ttt.write_split(other, "val", (30, 30), 1_500_000)
    train_world(data, tmp_path / "o", epochs=1, batch_size=4, length=16, rollout_burn=6, rollout_steps=10,
                val_data=[data, other], lead_steps=lead_steps)
    assert json.loads((tmp_path / "o/training.json").read_text())["val_sources"] is not None
    assert {burn for _, burn in calls} == {6}
    assert any(grad for grad, _ in calls) and any(not grad for grad, _ in calls)   # training AND validation
    validation = sum(1 for grad, _ in calls if not grad)
    batches = len(calls) - validation
    assert validation >= 2 and batches >= 1        # val_loader and per-source loader both called


def test_cli_flag(tmp_path):
    data = ttt.dataset(tmp_path / "a")
    run = subprocess.run([sys.executable, "-m", "dreamnav", "train-world", "--data", str(data), "--epochs", "1",
                          "--batch-size", "4", "--sequence-length", "16", "--rollout-burn", "6",
                          "--rollout-steps", "10", "--output", str(tmp_path / "o")],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr[-2000:]
    assert json.loads((tmp_path / "o/training.json").read_text())["rollout_burn"] == 6
