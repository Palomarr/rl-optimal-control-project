import importlib.util
import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav import planner_regime as pr
from dreamnav.calibrate import fit_platt, one_step_logits
from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.model import GRUWorldModel

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("planner_regime_eval", ROOT / "scripts/planner_regime_eval.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)
_spec2 = importlib.util.spec_from_file_location("test_planner_regime", ROOT / "tests/test_planner_regime.py")
fx = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(fx)


def record(h, steps, regular, value, lidar, risks, labels, plausible, valid_rows=None):
    target = np.zeros((steps, 44), np.float32)
    target[:, 32:35] = value
    target[:, 38:44] = value                              # attitude 35:38 stays 0 (no angle wrap)
    target[:, :32] = lidar
    validity = np.ones((steps, 32), bool)
    for row in valid_rows or []:
        validity[row] = False
    return {"t": 0, "h": h, "steps": steps, "regular": regular, "collision_end": not regular,
            "predictions": np.zeros((steps, 44), np.float32), "targets": target, "validity": validity,
            "risks": np.asarray(risks, np.float32), "labels": np.asarray(labels, bool),
            "plausible": np.asarray(plausible, bool), "logits": np.zeros(steps, np.float32)}


STD = np.full(44, 2.)
A = record(10, 2, True, 2., 1., [.2, .5], [0, 1], [True, False])
B = record(30, 2, True, 4., 3., [.1, .9], [0, 1], [True, True], valid_rows=[0])
C = record(30, 1, False, 6., 0., [.8], [1], [True])


def test_step_metrics_literal():
    m = ev.step_metrics([A, B, C], STD, 1)
    assert m["n"] == 3
    assert m["state_mse"] == pytest.approx((.75 + 3. + 6.75) / 3)
    assert m["state_mse_no_goal"] == pytest.approx((6 / 9 * 1 + 6 / 9 * 4 + 6 / 9 * 9) / 3)
    assert m["lidar_mse"] == pytest.approx((1. + 0.) / 2)                  # B's row 0 has no valid ray
    assert m["positives"] == 1
    assert m["collision_brier"] == pytest.approx((.04 + .01 + .04) / 3)
    assert m["collision_nll"] == pytest.approx(-(math.log(.8) + math.log(.9) + math.log(.8)) / 3)
    assert m["implausible_rate"] == 0.
    m2 = ev.step_metrics([A, B, C], STD, 2)
    assert m2["n"] == 2 and m2["positives"] == 2 and m2["implausible_rate"] == .5
    assert m2["lidar_mse"] == pytest.approx((1. + 9.) / 2)
    assert m2["collision_brier"] == pytest.approx((.25 + .01) / 2)
    assert ev.step_metrics([A, B, C], STD, 3) is None


def test_summarize_strata_and_rollout_mse():
    s = ev.summarize([A, B, C], STD)
    assert s["strata"]["all"]["regular"]["1"]["state_mse"] == pytest.approx((.75 + 3.) / 2)
    assert s["strata"]["all"]["all"]["1"]["state_mse"] == pytest.approx(3.5)
    assert s["strata"]["h_le_22"]["regular"]["1"]["state_mse"] == pytest.approx(.75)
    assert s["strata"]["h_gt_22"]["all"]["1"]["n"] == 2
    assert s["strata"]["h_gt_22"]["regular"]["2"]["n"] == 1
    assert s["strata"]["all"]["regular"]["3"] is None
    assert set(s["strata"]["all"]["regular"]) == {str(k) for k in range(1, 11)}
    assert s["rollout_mse"]["all"]["state"] == pytest.approx((.75 + 3.) / 2)
    assert s["rollout_mse"]["all"]["state_no_goal"] == pytest.approx((6 / 9 + 6 / 9 * 4) / 2)
    assert s["rollout_mse"]["all"]["lidar"] == pytest.approx((1. + 9.) / 2)     # B's mean is over its row 1 only
    assert s["rollout_mse"]["h_le_22"]["state"] == pytest.approx(.75)
    assert s["rollout_mse"]["h_gt_22"]["lidar"] == pytest.approx(9.)
    pooled = s["pooled"]["all"]
    assert pooled["n_steps"] == 5 and pooled["positives"] == 3
    assert pooled["collision_brier"] == pytest.approx((.04 + .25 + .01 + .01 + .04) / 5)
    assert pooled["collision_nll"] == pytest.approx(-(math.log(.8) + math.log(.5) + 2 * math.log(.9) + math.log(.8)) / 5)
    assert pooled["implausible_rate"] == pytest.approx(1 / 5)
    assert s["pooled"]["h_gt_22"]["n_steps"] == 3
    assert (s["anchors"], s["anchors_regular"], s["anchors_collision_end"]) == (3, 2, 1)
    assert s["h_share_gt_22"] == .5


def test_angle_error_is_wrapped():
    d = record(10, 1, True, 0., 0., [.5], [0], [True])
    d["predictions"][0, 35], d["targets"][0, 35] = 3.1, -3.1
    wrapped = 2 * float(np.float32(3.1)) - 2 * math.pi
    assert ev.step_metrics([d], STD, 1)["state_mse"] == pytest.approx((wrapped / 2) ** 2 / 12, rel=1e-4)


def test_h_22_is_in_the_low_stratum():
    e = record(22, 1, True, 2., 1., [.5], [0], [True])
    assert ev.in_stratum(e, "h_le_22") and not ev.in_stratum(e, "h_gt_22")
    s = ev.summarize([e], STD)
    assert s["strata"]["h_gt_22"]["all"]["1"] is None and s["h_share_gt_22"] == 0.


def test_threshold_and_platt_report():
    r = MPCConfig().risk_threshold
    assert ev.threshold(1., 0.) == pytest.approx(r)
    assert ev.threshold(.7, -2.) == pytest.approx(1 / (1 + math.exp(-(.7 * math.log(r / (1 - r)) - 2.))))
    rng = np.random.default_rng(0)
    z = rng.normal(size=400)
    y = rng.random(400) < 1 / (1 + np.exp(-(2 * z - 1)))
    tz = rng.normal(size=300)
    ty = rng.random(300) < 1 / (1 + np.exp(-(.5 * tz)))
    rep = ev.platt_report(torch.as_tensor(z, dtype=torch.float32), y, torch.as_tensor(tz, dtype=torch.float32), ty, .9, -.1)
    a, b = fit_platt(torch.as_tensor(z, dtype=torch.float32), y)
    ta, tb = fit_platt(torch.as_tensor(tz, dtype=torch.float32), ty)
    assert (rep["planner"]["a"], rep["planner"]["b"]) == pytest.approx((a, b))
    assert (rep["teacher_refit"]["a"], rep["teacher_refit"]["b"]) == pytest.approx((ta, tb))
    assert rep["teacher_refit"]["threshold"] == pytest.approx(ev.threshold(ta, tb))
    assert rep["own"] == {"a": .9, "b": -.1} and rep["positives"] == int(y.sum()) and rep["n"] == 400
    z32 = z.astype(np.float32).astype(np.float64)
    expected = float(np.mean(np.log1p(np.exp(-(2 * y - 1) * (.9 * z32 - .1)))))
    assert rep["imagined_nll"]["own"] == pytest.approx(expected, rel=1e-6)
    assert rep["imagined_nll"]["planner"] <= rep["imagined_nll"]["own"] + 1e-9
    # spec §3.2 O4 / §4: every calibration's NLL is on the imagined steps (z, y), not on the teacher steps
    t_expected = float(np.mean(np.log1p(np.exp(-(2 * y - 1) * (ta * z32 + tb)))))
    assert rep["imagined_nll"]["teacher_refit"] == pytest.approx(t_expected, rel=1e-6)
    assert rep["imagined_nll"]["planner"] <= rep["imagined_nll"]["teacher_refit"] + 1e-9
    ty32 = tz.astype(np.float32).astype(np.float64)
    assert rep["teacher_nll_on_teacher_steps"] == pytest.approx(
        float(np.mean(np.log1p(np.exp(-(2 * ty - 1) * (ta * ty32 + tb))))), rel=1e-6)


def write_val(root, episodes, first_id):
    directory = root / "val"
    directory.mkdir(parents=True)
    for index, ep in enumerate(episodes):
        np.savez(directory / f"episode-{index:06d}.npz", **ep)
    (directory / "manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig(scenario="challenge")),
                                                         "split": "val"}))
    return root


def test_cli_end_to_end(tmp_path):
    model = fx.gru()
    world = tmp_path / "world.pt"
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig(scenario="challenge")),
                "train_layout_ids": [0], "val_layout_ids": [fx.LAYOUT], "lead_steps": 5,
                "collision_a": 1.2, "collision_b": -.3}, world)
    data = write_val(tmp_path / "d", [fx.episode(), fx.episode((25, 30), seed=4)], fx.LAYOUT)
    out = tmp_path / "o.json"
    run = subprocess.run([sys.executable, str(ROOT / "scripts/planner_regime_eval.py"), "--world", str(world),
                          "--data", str(data), "--mode", "subgoal", "--fit-platt", "--output", str(out)],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    got = json.loads(out.read_text())
    assert got["episodes"] == 2 and got["distinct_collisions"] == 2 and got["mode"] == "subgoal"
    eps = [fx.episode(), fx.episode((25, 30), seed=4)]
    assert got["anchors"] == sum(len(pr.anchors(ep)) for ep in eps)
    loaded, _ = __import__("dreamnav.model", fromlist=["load_world_model"]).load_world_model(world)
    records = [r for ep in eps for r in pr.replay(loaded, ep, "subgoal", 1.2, -.3, EnvConfig(scenario="challenge"))]
    expected = ev.summarize(records, loaded.std.numpy())
    assert got["rollout_mse"]["all"] == pytest.approx(expected["rollout_mse"]["all"])
    assert got["pooled"]["all"]["collision_nll"] == pytest.approx(expected["pooled"]["all"]["collision_nll"])
    raw = [r for ep in eps for r in pr.replay(loaded, ep, "subgoal", 1., 0., EnvConfig(scenario="challenge"))]
    assert got["pooled"]["all"]["collision_nll"] != pytest.approx(ev.summarize(raw, loaded.std.numpy())["pooled"]["all"]["collision_nll"])
    assert got["platt"]["n"] == sum(r["steps"] for r in records) and got["platt"]["positives"] == 20
    pa, pb = fit_platt(*pr.imagined_logits(loaded, eps, "subgoal", EnvConfig(scenario="challenge")))
    ta, tb = fit_platt(*one_step_logits(loaded, eps))
    assert (got["platt"]["planner"]["a"], got["platt"]["planner"]["b"]) == pytest.approx((pa, pb), abs=1e-9)
    # abs 1e-6, not 1e-9: the batched teacher forward differs at float32 rounding when the in-process thread
    # count (other tests set 1) differs from the subprocess's (measured gap ~2e-7)
    assert (got["platt"]["teacher_refit"]["a"], got["platt"]["teacher_refit"]["b"]) == pytest.approx((ta, tb), abs=1e-6)
    assert got["platt"]["own"] == {"a": 1.2, "b": -.3}
    again = subprocess.run([sys.executable, str(ROOT / "scripts/planner_regime_eval.py"), "--world", str(world),
                            "--data", str(data), "--mode", "subgoal", "--output", str(out)],
                           capture_output=True, text=True, cwd=ROOT)
    assert again.returncode == 2 and "exists" in (again.stderr + again.stdout)


def test_platt_report_masks_nan_logits():                     # T2 review NIT 2
    rng = np.random.default_rng(1)
    z = rng.normal(size=200)
    y = rng.random(200) < 1 / (1 + np.exp(-2 * z))
    tz = rng.normal(size=150)
    ty = rng.random(150) < 1 / (1 + np.exp(-tz))
    zn = z.copy()
    zn[7] = np.nan
    rep = ev.platt_report(torch.as_tensor(zn, dtype=torch.float32), y, torch.as_tensor(tz, dtype=torch.float32), ty, 1., 0.)
    keep = np.arange(200) != 7
    a, b = fit_platt(torch.as_tensor(z[keep], dtype=torch.float32), y[keep])
    assert rep["nan_masked"] == 1 and rep["teacher_nan_masked"] == 0
    assert (rep["planner"]["a"], rep["planner"]["b"]) == pytest.approx((a, b))
    assert rep["n"] == 199 and rep["positives"] == int(y[keep].sum())
    assert all(math.isfinite(v) for v in rep["imagined_nll"].values())


def test_nll_clips_certain_risks():                            # known-bad 4 survived the block above
    d = record(10, 1, True, 0., 0., [1.], [0], [True])
    assert ev.step_metrics([d], STD, 1)["collision_nll"] == pytest.approx(-math.log(1e-7), rel=1e-9)  # float64 clip


def test_brier_uses_the_raw_risk():                            # T4 review NIT 2
    d = record(10, 1, True, 0., 0., [1.], [0], [True])
    assert ev.step_metrics([d], STD, 1)["collision_brier"] == 1.0


def _world_and_data(tmp_path):
    world = tmp_path / "world.pt"
    torch.save({"model": fx.gru().state_dict(), "env_config": asdict(EnvConfig(scenario="challenge")),
                "train_layout_ids": [0], "val_layout_ids": [fx.LAYOUT], "lead_steps": 5,
                "collision_a": 1.2, "collision_b": -.3}, world)
    return world, write_val(tmp_path / "d", [fx.episode(), fx.episode((25, 30), seed=4)], fx.LAYOUT)


def test_cli_truncate_reaches_replay(tmp_path):                # T4 review SHOULD-FIX 1
    world, data = _world_and_data(tmp_path)
    out = tmp_path / "t.json"
    assert ev.main(["--world", str(world), "--data", str(data), "--mode", "waypoint", "--truncate", "3",
                    "--output", str(out)]) == 0
    got = json.loads(out.read_text())
    loaded, _ = __import__("dreamnav.model", fromlist=["load_world_model"]).load_world_model(world)
    eps = [fx.episode(), fx.episode((25, 30), seed=4)]
    records = [r for ep in eps
               for r in pr.replay(loaded, ep, "waypoint", 1.2, -.3, EnvConfig(scenario="challenge"), truncate=3)]
    full = [r for ep in eps for r in pr.replay(loaded, ep, "waypoint", 1.2, -.3, EnvConfig(scenario="challenge"))]
    expected = ev.summarize(records, loaded.std.numpy())["rollout_mse"]["all"]
    assert got["truncate"] == 3 and got["keep"] is None
    assert got["rollout_mse"]["all"] == pytest.approx(expected)
    assert got["rollout_mse"]["all"]["state"] != pytest.approx(
        ev.summarize(full, loaded.std.numpy())["rollout_mse"]["all"]["state"])


def test_cli_keep_on_a_gru_is_refused(tmp_path):                # T4 review SHOULD-FIX 1
    world, data = _world_and_data(tmp_path)
    run = subprocess.run([sys.executable, str(ROOT / "scripts/planner_regime_eval.py"), "--world", str(world),
                          "--data", str(data), "--mode", "waypoint", "--keep", "5", "--output", str(tmp_path / "k.json")],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode != 0 and "keep" in run.stderr
    assert not (tmp_path / "k.json").exists()


def test_cli_records_std_sha_and_dirty(tmp_path):              # T4 review NITs 5, 6
    import hashlib
    world, data = _world_and_data(tmp_path)
    out = tmp_path / "s.json"
    assert ev.main(["--world", str(world), "--data", str(data), "--mode", "waypoint", "--output", str(out)]) == 0
    got = json.loads(out.read_text())
    loaded, _ = __import__("dreamnav.model", fromlist=["load_world_model"]).load_world_model(world)
    assert got["std_sha"] == hashlib.sha256(np.asarray(loaded.std, dtype=np.float32).tobytes()).hexdigest()
    assert isinstance(got["dirty"], bool)


def test_cli_keeps_metrics_when_the_fit_fails(tmp_path, monkeypatch):   # T4 review NIT 4
    world, data = _world_and_data(tmp_path)

    def boom(*args, **kwargs):
        raise ValueError("no positive labels")
    monkeypatch.setattr(ev, "platt_report", boom)
    out = tmp_path / "f.json"
    assert ev.main(["--world", str(world), "--data", str(data), "--mode", "waypoint", "--fit-platt",
                    "--output", str(out)]) == 0
    got = json.loads(out.read_text())
    assert got["platt"] == {"error": "no positive labels"}
    assert got["rollout_mse"]["all"]["state"] is not None
