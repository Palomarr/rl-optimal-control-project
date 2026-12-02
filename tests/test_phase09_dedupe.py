import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import dreamnav.calibrate as cal
from dreamnav import planner_regime as pr
from dreamnav.calibrate import calibrate, fit_platt

ROOT = Path(__file__).parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fx = load("tpr9", "tests/test_planner_regime.py")
cr = load("tcr9", "tests/test_calibrate_regime.py")


def test_imagined_logits_keys():
    model = fx.tf()
    eps = [fx.episode(), fx.episode((25, 30), seed=4)]
    plain = pr.imagined_logits(model, eps, "subgoal", fx.CFG)
    assert len(plain) == 2 and len(pr.imagined_logits(model, eps, "subgoal", fx.CFG, keys=False)) == 2
    logits, labels, keys = pr.imagined_logits(model, eps, "subgoal", fx.CFG, keys=True)
    np.testing.assert_allclose(logits.numpy(), plain[0].numpy(), atol=1e-6)
    np.testing.assert_array_equal(labels, plain[1])
    expected = [(i, r["t"] + k, r["t"], int(r["regular"]))
                for i, ep in enumerate(eps) for r in pr.replay(model, ep, "subgoal", 1., 0., fx.CFG)
                for k in range(len(r["logits"]))]
    assert keys.dtype == np.int64 and keys.shape == (len(labels), 4)
    assert [tuple(row) for row in keys.tolist()] == expected
    assert any(row[3] == 0 for row in expected) and any(row[3] == 1 for row in expected)
    for (i, transition, _, _), label in zip(expected, labels):
        assert label == bool(eps[i]["collisions"][transition])


def test_fit_platt_weight_none_is_unchanged_and_ones_match():
    z, y = cr.overlapping(400)
    assert fit_platt(z, y) == fit_platt(z, y, weight=None)
    np.testing.assert_allclose(fit_platt(z, y, weight=np.ones(400)), fit_platt(z, y), atol=1e-9)


def test_fit_platt_integer_weights_equal_duplicated_rows():
    z, y = cr.overlapping(300, seed=1)
    w = np.random.default_rng(2).integers(1, 4, size=300)
    dz, dy = torch.as_tensor(np.repeat(z.numpy(), w)), np.repeat(y, w)
    np.testing.assert_allclose(fit_platt(z, y, weight=w), fit_platt(dz, dy), atol=1e-6)
    np.testing.assert_allclose(fit_platt(z, y, weight=7.0 * w), fit_platt(z, y, weight=w), atol=1e-9)
    assert not np.allclose(fit_platt(z, y, weight=w), fit_platt(z, y), atol=1e-4)


@pytest.mark.parametrize("bad", [np.ones(49), np.r_[np.ones(49), 0.], np.r_[np.ones(49), -1.], np.r_[np.ones(49), np.nan]])
def test_fit_platt_weight_refusals(bad):
    z, y = cr.overlapping(50)
    with pytest.raises(ValueError, match="weight"):
        fit_platt(z, y, weight=bad)


def crafted():
    """200 rows: rows 2j, 2j+1 (j < 50) share transition (0, j); rows 100.. are unique (1, row - 100),
    reusing episode 0's transition numbers; the anchor column differs from the transition column.
    Row 3 is NaN, so transition (0, 1) survives once."""
    z, y = cr.overlapping(200, seed=5)
    y = y.copy()
    y[1:100:2] = y[0:100:2]
    y[0], y[1] = True, True                       # a shared positive transition
    z = z.clone()
    z[3] = float("nan")
    keys = np.zeros((200, 4), dtype=np.int64)
    keys[:100, 0], keys[:100, 1] = 0, np.arange(100) // 2
    keys[100:, 0], keys[100:, 1] = 1, np.arange(100)
    keys[:, 2], keys[:, 3] = keys[:, 1] - (np.arange(200) % 2), 1
    return z, y, keys


def test_calibrate_dedupe_weights_after_the_mask(tmp_path, monkeypatch):
    z, y, keys = crafted()
    calls = []

    def fake(model, episodes, mode="subgoal", env_config=None, keys=False):
        calls.append(keys)
        return (z, y, crafted()[2]) if keys else (z, y)

    monkeypatch.setattr(cal, "imagined_logits", fake)
    w = cr.world(tmp_path)
    data = cr.ev.write_val(tmp_path / "d", cr.EPISODES(), fx.LAYOUT)
    result = calibrate(w, data, tmp_path / "r.pt", regime="planner", dedupe=True)
    keep = ~torch.isnan(z).numpy()
    mult = np.ones(200)
    mult[:100] = 2.0
    mult[2] = 1.0                                   # its partner row 3 was masked
    weight = (1.0 / mult)[keep]
    a, b = fit_platt(z[torch.as_tensor(keep)], y[keep], weight=weight)
    assert (result["collision_a"], result["collision_b"]) == (a, b)
    record = torch.load(tmp_path / "r.pt", weights_only=True)["calibration"]
    assert record["dedupe"] is True and record["regime"] == "planner" and record["nan_masked"] == 1
    assert record["weighted_transitions"] == pytest.approx(150.0)
    assert record["weighted_positives"] == pytest.approx(float(weight[y[keep]].sum()))
    assert record["transitions"] == 199 and record["positives"] == int(y[keep].sum())
    plain = calibrate(w, data, tmp_path / "p.pt", regime="planner")
    assert calls == [True, False]
    assert not {"dedupe", "weighted_positives", "weighted_transitions"} & set(
        torch.load(tmp_path / "p.pt", weights_only=True)["calibration"])
    assert (plain["collision_a"], plain["collision_b"]) == fit_platt(z[torch.as_tensor(keep)], y[keep])


def test_dedupe_needs_the_planner_regime(tmp_path):
    w = cr.world(tmp_path)
    data = cr.ev.write_val(tmp_path / "d", cr.EPISODES(), fx.LAYOUT)
    with pytest.raises(ValueError, match="dedupe needs regime 'planner'"):
        calibrate(w, data, tmp_path / "t.pt", dedupe=True)
    assert not (tmp_path / "t.pt").exists()


def test_cli_dedupe(tmp_path):
    w = cr.world(tmp_path)
    data = cr.ev.write_val(tmp_path / "d", cr.EPISODES(), fx.LAYOUT)
    base = [sys.executable, "-m", "dreamnav", "calibrate", "--data", str(data)]
    run = subprocess.run(base + ["--world", str(w), "--regime", "planner", "--dedupe", "--output", str(tmp_path / "c.pt")],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode in (0, 2), run.stderr[-2000:]
    if run.returncode == 0:
        assert torch.load(tmp_path / "c.pt", weights_only=True)["calibration"]["dedupe"] is True
    else:
        assert "not positive" in run.stderr + run.stdout
    bad = subprocess.run(base + ["--ensemble", str(w), str(w), "--dedupe", "--output", str(tmp_path / "e.pt")],
                         capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode == 2 and "--dedupe applies to --world only" in bad.stderr
    teacher = subprocess.run(base + ["--world", str(w), "--dedupe", "--output", str(tmp_path / "t.pt")],
                             capture_output=True, text=True, cwd=ROOT)
    assert teacher.returncode == 2 and "dedupe needs regime 'planner'" in teacher.stderr
    assert not (tmp_path / "e.pt").exists() and not (tmp_path / "t.pt").exists()
