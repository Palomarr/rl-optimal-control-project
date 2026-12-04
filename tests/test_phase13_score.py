import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("phase13_score", Path(__file__).parents[1] / "scripts/phase13_score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def put_c(r12, run, ckpt, wall, gps, controllers=("ppo",)):
    d = r12 / "c" / run / ckpt
    d.mkdir(parents=True)
    body = {c: {"mean_gp": sum(gps) / len(gps), "episodes": len(gps), "gp": gps, "layout_ids": list(range(len(gps)))}
            for c in controllers}
    (d / "goal_progress.json").write_text(json.dumps(body))
    t = r12 / "train" / run / ckpt
    t.mkdir(parents=True)
    (t / "training.json").write_text(json.dumps({"wall_seconds": wall}))


@pytest.fixture
def r12(tmp_path):
    put_c(tmp_path, "bwm-s0", "ckpt-t001", 10.0, [0.2, 0.4])
    put_c(tmp_path, "bwm-s0", "ckpt-t002", 20.0, [0.8, 0.9])
    put_c(tmp_path, "bwm-s0", "ckpt-t003", 30.0, [0.8, 1.0])
    put_c(tmp_path, "bwm-s0", "ckpt-final", 90.0, [0.0, 0.2])
    put_c(tmp_path, "psim-s1", "ckpt-n0200000", 5.0, [1.0, 1.0])
    put_c(tmp_path, "psim-s1", "ckpt-t002", 20.0, [0.6, 0.8])
    put_c(tmp_path, "psim-s1", "ckpt-final", 80.0, [0.8, 1.0])
    put_c(tmp_path, "s0", "ckpt-final", 1.0, [1.0, 1.0])
    return tmp_path


def test_load_c_curves(r12):
    curves = score.load_c_curves(r12)
    assert sorted(curves) == ["bwm-s0", "psim-s1"]
    assert [p["ckpt"] for p in curves["psim-s1"]] == ["ckpt-n0200000", "ckpt-t002", "ckpt-final"]
    p = curves["bwm-s0"][2]
    assert (p["ckpt"], p["wall_seconds"], p["n"]) == ("ckpt-t003", 30.0, 2)
    assert p["gp"] == pytest.approx(0.9) and p["se"] == pytest.approx(0.1)


def test_load_refuses_two_controllers(tmp_path):
    put_c(tmp_path, "pwm-s2", "ckpt-final", 1.0, [0.5, 0.5], controllers=("ppo", "mpc"))
    with pytest.raises(ValueError):
        score.load_c_curves(tmp_path)


def test_build_selection(r12):
    got = score.build_selection(score.load_c_curves(r12))
    b = got["runs"]["bwm-s0"]
    assert (b["ckpt"], b["fresh_flight"], b["wall_seconds"]) == ("ckpt-t003", "fresh/bwm-s0-sel", 30.0)
    assert b["c_gp"] == pytest.approx(0.9)
    assert (b["near_best"]["ckpt"], b["near_best"]["wall_seconds"]) == ("ckpt-t002", 20.0)
    p = got["runs"]["psim-s1"]
    assert (p["ckpt"], p["fresh_flight"]) == ("ckpt-final", None)
    assert p["near_best"]["ckpt"] == "ckpt-final"
    assert got["rule"] == score.RULE


def test_selection_cli_refuses_overwrite(r12, tmp_path):
    out = tmp_path / "sel.json"
    assert score.main(["selection", "--r12", str(r12), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["runs"]["bwm-s0"]["ckpt"] == "ckpt-t003"
    assert score.main(["selection", "--r12", str(r12), "--out", str(out)]) == 3
