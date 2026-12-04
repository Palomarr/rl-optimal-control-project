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


ROW = {"S": ("True", "False", "False", 1.0), "C": ("False", "True", "False", 0.3), "T": ("False", "False", "True", 0.5)}
PATTERNS = {"fresh/gru-B": "SSS", "fresh/psim-s0-sel": "SSC", "fresh/bwm-s0-sel": "SCC",
            "fresh/bwm-s1-sel": "SSC", "fresh/bwm-s2-sel": "CCC"}
for _k in range(3):
    PATTERNS.update({f"fresh/psim-s{_k}": "SSS", f"fresh/pwm-s{_k}": "SCT", f"fresh/bwm-s{_k}": "CCT",
                     f"fresh/pwm-s{_k}-sel": "SST"})


def put_fresh(r12, name, pattern, lids=None, ctrl="ppo"):
    d = r12 / name
    d.mkdir(parents=True)
    lids = lids or [1420000 + i for i in range(len(pattern))]
    lines = ["controller,layout_id,success,collision,timeout"]
    gps = []
    for lid, k in zip(lids, pattern):
        s, c, t, g = ROW[k]
        lines.append(f"{ctrl},{lid},{s},{c},{t}")
        gps.append(g)
    (d / "episodes.csv").write_text("\n".join(lines) + "\n")
    (d / "goal_progress.json").write_text(json.dumps(
        {ctrl: {"mean_gp": sum(gps) / len(gps), "episodes": len(gps), "gp": gps, "layout_ids": lids}}))


def selection():
    runs = {}
    for k in range(3):
        runs[f"psim-s{k}"] = {"ckpt": "ckpt-t015" if k == 0 else "ckpt-final", "c_gp": 0.9, "wall_seconds": 100.0,
                              "fresh_flight": "fresh/psim-s0-sel" if k == 0 else None,
                              "near_best": {"ckpt": "ckpt-t010", "c_gp": 0.88, "wall_seconds": 80.0}}
        runs[f"pwm-s{k}"] = {"ckpt": "ckpt-t010", "c_gp": 0.7, "wall_seconds": 300.0, "fresh_flight": f"fresh/pwm-s{k}-sel",
                             "near_best": {"ckpt": "ckpt-t007", "c_gp": 0.69, "wall_seconds": 250.0}}
        runs[f"bwm-s{k}"] = {"ckpt": "ckpt-t003", "c_gp": 0.6, "wall_seconds": 50.0, "fresh_flight": f"fresh/bwm-s{k}-sel",
                             "near_best": {"ckpt": "ckpt-t002", "c_gp": 0.59, "wall_seconds": 40.0}}
    return {"rule": "x", "runs": runs}


def tree(root, skip=(), odd=None):
    for name, pattern in PATTERNS.items():
        if name not in skip:
            put_fresh(root, name, pattern, lids=[1420000, 1420001, 1420003] if name == odd else None)
    sel_path = root / "sel.json"
    sel_path.write_text(json.dumps(selection()))
    return ["score", "--r12", str(root), "--selection", str(sel_path), "--overhead-seconds", "100", "--out",
            str(root / "out" / "s13.json")]


def test_score_fresh_known_good(tmp_path):
    tree(tmp_path)
    got = score.score_fresh(tmp_path, selection(), 100.0)
    assert got["table"]["fresh/gru-A"] is None
    b0 = got["table"]["fresh/bwm-s0-sel"]
    assert (b0["S"], b0["C"], b0["T"], b0["n"]) == (0.333333333, 0.666666667, 0.0, 3)
    assert b0["gp"] == pytest.approx(1.6 / 3, abs=1e-9)
    assert got["sel_dir"]["psim-s1"] == "fresh/psim-s1" and got["sel_dir"]["bwm-s2"] == "fresh/bwm-s2-sel"
    assert got["arms"]["sel"]["bwm"]["S"] == pytest.approx(1 / 3, abs=1e-9)
    assert got["arms"]["sel"]["bwm"]["spread_S"] == [0.0, 0.666666667]
    assert got["arms"]["final"]["pwm"]["C"] == pytest.approx(1 / 3, abs=1e-9)
    vs = got["paired"]["sel"]["bwm"]["vs_psim"]
    assert (vs["mean"], vs["losses"]) == (-0.555555556, 3)
    assert "vs_psim" not in got["paired"]["sel"]["psim"]
    assert got["P8"] == {"value": -0.066666667, "verdict": "holds"}
    assert got["P9"]["mean"] == 0.666666667 and got["P9"]["verdict"] == "holds"
    assert got["P10"] == {"bwm": 0.666666667, "psim": 0.111111111, "verdict": "holds"}
    assert got["near_best"]["psim-s0"]["total_seconds"] == 80.0
    assert got["near_best"]["bwm-s0"] == {"ckpt": "ckpt-t002", "marginal_seconds": 40.0, "total_seconds": 140.0}


def test_score_cli_writes_then_refuses_overwrite(tmp_path):
    args = tree(tmp_path)
    assert score.main(args) == 0
    assert json.loads((tmp_path / "out" / "s13.json").read_text())["P10"]["verdict"] == "holds"
    assert score.main(args) == 3


def test_score_cli_refuses_mismatched_courses(tmp_path):
    args = tree(tmp_path, odd="fresh/pwm-s1-sel")
    assert score.main(args) == 2 and not (tmp_path / "out" / "s13.json").exists()


def test_score_cli_refuses_missing_gru_b(tmp_path):
    args = tree(tmp_path, skip=("fresh/gru-B",))
    assert score.main(args) == 2
