import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav import planner_regime as pr
from dreamnav.calibrate import calibrate, fit_platt
from dreamnav.config import EnvConfig
from dreamnav.layouts import challenge_layout

ROOT = Path(__file__).parents[1]
_s = importlib.util.spec_from_file_location("tpr", ROOT / "tests/test_planner_regime.py")
fx = importlib.util.module_from_spec(_s)
_s.loader.exec_module(fx)
_e = importlib.util.spec_from_file_location("tpre", ROOT / "tests/test_planner_regime_eval.py")
ev = importlib.util.module_from_spec(_e)
_e.loader.exec_module(ev)


def world(tmp_path, make=fx.tf, env=None):
    model = make()
    path = tmp_path / "world.pt"
    extra = {"architecture": "transformer", "model_config": model.model_config} if make is fx.tf else {}
    env = EnvConfig(scenario="challenge") if env is None else env
    torch.save({"model": model.state_dict(), "env_config": asdict(env),
                "train_layout_ids": [0], "val_layout_ids": [fx.LAYOUT], "lead_steps": 5} | extra, path)
    return path


EPISODES = lambda: [fx.episode(), fx.episode((25, 30), seed=4), fx.episode((50,), seed=5)]


def overlapping(n, seed=0):
    """Correlated but not separable logits, so the Platt fit is finite and positive."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n, bool)
    y[rng.choice(n, max(2, n // 10), replace=False)] = True
    return torch.as_tensor(2. * y - 1. + rng.normal(scale=1.5, size=n), dtype=torch.float32), y


def test_teacher_is_the_default_and_unchanged(tmp_path, monkeypatch):
    import dreamnav.calibrate as cal
    monkeypatch.setattr(cal, "one_step_logits", lambda model, episodes: overlapping(sum(len(e["actions"]) for e in episodes)))
    w = world(tmp_path, fx.gru)
    data = ev.write_val(tmp_path / "d", EPISODES(), fx.LAYOUT)
    calibrate(w, data, tmp_path / "a.pt")
    calibrate(w, data, tmp_path / "b.pt", regime="teacher")
    a, b = torch.load(tmp_path / "a.pt", weights_only=True), torch.load(tmp_path / "b.pt", weights_only=True)
    assert set(a) == set(b) and "regime" not in a["calibration"]
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    assert {k: a[k] for k in a if k != "model"} == {k: b[k] for k in b if k != "model"}


_pe = importlib.util.spec_from_file_location("planner_regime_eval", ROOT / "scripts/planner_regime_eval.py")
pre = importlib.util.module_from_spec(_pe)
_pe.loader.exec_module(pre)


def negated(monkeypatch, seen):
    """The fixture models' real imagined logits fit a negative slope; negating them keeps the real replay
    (T8 review SHOULD-FIX 1) while giving a positive slope, so the success path runs end to end."""
    import dreamnav.calibrate as cal
    real = cal.imagined_logits

    def wrapped(*args, **kwargs):
        z, y = real(*args, **kwargs)
        seen.append((-z, y))
        return -z, y

    monkeypatch.setattr(cal, "imagined_logits", wrapped)


@pytest.mark.parametrize("make", [fx.gru, fx.tf])
def test_planner_regime_fits_the_imagined_logits(tmp_path, make, monkeypatch):
    w = world(tmp_path, make)
    data = ev.write_val(tmp_path / "d", EPISODES(), fx.LAYOUT)
    seen = []
    negated(monkeypatch, seen)
    result = calibrate(w, data, tmp_path / "p.pt", regime="planner")
    (z, y), = seen
    from dreamnav.model import load_world_model
    model, _ = load_world_model(w)
    real_z, real_y = pr.imagined_logits(model, EPISODES(), "subgoal", EnvConfig(scenario="challenge"))
    assert torch.equal(z, -real_z) and np.array_equal(y, real_y)
    expected = pre.platt_report(z, y, z, y, 1., 0.)["planner"]
    saved = torch.load(tmp_path / "p.pt", weights_only=True)
    assert expected["a"] > 0
    assert (saved["collision_a"], saved["collision_b"]) == (expected["a"], expected["b"])
    assert saved["calibration"]["regime"] == "planner" and saved["calibration"]["transitions"] == len(y)
    assert saved["calibration"]["positives"] == int(y.sum()) == 30     # three colliding episodes x 10 anchors
    assert result["collision_a"] == saved["collision_a"]


def test_planner_regime_uses_the_regime_logits(tmp_path, monkeypatch):
    import dreamnav.calibrate as cal
    w = world(tmp_path)
    data = ev.write_val(tmp_path / "d", EPISODES(), fx.LAYOUT)
    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    y = rng.random(500) < 1 / (1 + np.exp(-(1.7 * z - 2)))
    monkeypatch.setattr(cal, "imagined_logits", lambda *args, **kwargs: (torch.as_tensor(z, dtype=torch.float32), y))
    calibrate(w, data, tmp_path / "p.pt", regime="planner")
    a, b = fit_platt(torch.as_tensor(z, dtype=torch.float32), y)
    saved = torch.load(tmp_path / "p.pt", weights_only=True)
    assert (saved["collision_a"], saved["collision_b"]) == pytest.approx((a, b), abs=1e-12)


def test_planner_regime_refusals_write_nothing(tmp_path):
    w = world(tmp_path)
    bad = EPISODES()
    bad[1]["goals"] = challenge_layout(fx.LAYOUT)["goals"] + 1e-3
    cases = [(ev.write_val(tmp_path / "bad", bad, fx.LAYOUT), "layout", "planner"),
             (ev.write_val(tmp_path / "nohit", [fx.episode(collide=False)], fx.LAYOUT), "both classes", "planner"),
             (ev.write_val(tmp_path / "ok", EPISODES(), fx.LAYOUT), "regime", "student")]
    for directory, message, regime in cases:
        out = tmp_path / f"{directory.name}.pt"
        with pytest.raises(ValueError, match=message):
            calibrate(w, directory, out, regime=regime)
        assert not out.exists()


def test_planner_regime_refuses_constant_logits_and_calibrated_input(tmp_path, monkeypatch):
    import dreamnav.calibrate as cal
    w = world(tmp_path)
    data = ev.write_val(tmp_path / "d", EPISODES(), fx.LAYOUT)
    y = np.zeros(400, bool)
    y[:40] = True
    monkeypatch.setattr(cal, "imagined_logits", lambda *args, **kwargs: (torch.full((400,), .7), y))
    with pytest.raises(ValueError, match="constant"):
        calibrate(w, data, tmp_path / "c.pt", regime="planner")
    assert not (tmp_path / "c.pt").exists()
    monkeypatch.setattr(cal, "imagined_logits", lambda *args, **kwargs: overlapping(400))
    calibrate(w, data, tmp_path / "p.pt", regime="planner")
    with pytest.raises(ValueError, match="already calibrated"):
        calibrate(tmp_path / "p.pt", data, tmp_path / "pp.pt", regime="planner")
    assert not (tmp_path / "pp.pt").exists()


def test_cli_regime(tmp_path):
    w = world(tmp_path)
    data = ev.write_val(tmp_path / "d", EPISODES(), fx.LAYOUT)
    run = subprocess.run([sys.executable, "-m", "dreamnav", "calibrate", "--world", str(w), "--data", str(data),
                          "--regime", "planner", "--output", str(tmp_path / "c.pt")], capture_output=True, text=True, cwd=ROOT)
    assert run.returncode in (0, 2), run.stderr[-2000:]     # cli._main maps ValueError -> parser.error -> exit 2
    if run.returncode == 0:
        assert torch.load(tmp_path / "c.pt", weights_only=True)["calibration"]["regime"] == "planner"
    else:
        assert "not positive" in run.stderr + run.stdout
    bad = subprocess.run([sys.executable, "-m", "dreamnav", "calibrate", "--ensemble", str(w), str(w), "--data",
                          str(data), "--regime", "planner", "--output", str(tmp_path / "e.pt")],
                         capture_output=True, text=True, cwd=ROOT)
    # "regime" alone is not enough: pytest's tmp_path holds "test_cli_regime0", so every stderr naming a path matches
    assert bad.returncode == 2 and "--regime planner applies to --world only" in bad.stderr
    assert not (tmp_path / "e.pt").exists()


def test_planner_regime_masks_nan_logits(tmp_path, monkeypatch):
    import dreamnav.calibrate as cal
    w = world(tmp_path)
    data = ev.write_val(tmp_path / "d", EPISODES(), fx.LAYOUT)
    z, y = overlapping(400, seed=1)
    with_nan = z.clone()
    with_nan[3] = float("nan")
    monkeypatch.setattr(cal, "imagined_logits", lambda *args, **kwargs: (with_nan, y))
    calibrate(w, data, tmp_path / "p.pt", regime="planner")
    keep = np.ones(400, bool)
    keep[3] = False
    a, b = fit_platt(z[torch.as_tensor(keep)], y[keep])
    saved = torch.load(tmp_path / "p.pt", weights_only=True)
    assert (saved["collision_a"], saved["collision_b"]) == pytest.approx((a, b), abs=1e-12)
    assert saved["calibration"]["nan_masked"] == 1 and saved["calibration"]["transitions"] == 399
    assert saved["calibration"]["positives"] == int(y[keep].sum())


def test_unknown_regime_is_refused_before_file_access(tmp_path):
    with pytest.raises(ValueError, match="regime"):
        calibrate(tmp_path / "missing.pt", tmp_path / "missing", tmp_path / "out.pt", regime="student")
    assert not (tmp_path / "out.pt").exists()


def test_planner_regime_passes_subgoal_and_checks_layouts_itself(tmp_path, monkeypatch):
    import dreamnav.calibrate as cal
    calls = []

    def spy(model, episodes, mode, env_config):
        calls.append((mode, env_config))
        return overlapping(400)

    monkeypatch.setattr(cal, "imagined_logits", spy)
    # max_steps is exempt from validate_config, so a non-default value shows the checkpoint's config is passed
    env = EnvConfig(scenario="challenge", max_steps=601)
    w = world(tmp_path, env=env)
    calibrate(w, ev.write_val(tmp_path / "d", EPISODES(), fx.LAYOUT), tmp_path / "p.pt", regime="planner")
    assert calls == [("subgoal", env)]
    bad = EPISODES()
    bad[2]["goals"] = challenge_layout(fx.LAYOUT)["goals"] + 1e-3
    with pytest.raises(ValueError, match="layout"):
        calibrate(w, ev.write_val(tmp_path / "bad", bad, fx.LAYOUT), tmp_path / "b.pt", regime="planner")
    assert len(calls) == 1 and not (tmp_path / "b.pt").exists()


def test_cli_passes_the_regime_through(tmp_path):
    w = world(tmp_path)
    bad = EPISODES()
    bad[1]["goals"] = challenge_layout(fx.LAYOUT)["goals"] + 1e-3
    data = ev.write_val(tmp_path / "bad", bad, fx.LAYOUT)
    run = subprocess.run([sys.executable, "-m", "dreamnav", "calibrate", "--world", str(w), "--data", str(data),
                          "--regime", "planner", "--output", str(tmp_path / "c.pt")], capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 2 and "does not match its challenge layout" in run.stderr, run.stderr[-2000:]
