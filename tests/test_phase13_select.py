import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("phase13_select", Path(__file__).parents[1] / "scripts/phase13_select.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)


def pt(ckpt, wall, gp):
    return {"ckpt": ckpt, "wall_seconds": wall, "gp": gp}


def test_label_key_and_in_curve():
    assert sel.label_key("ckpt-t015") == 15.0 and sel.label_key("ckpt-final") == float("inf")
    with pytest.raises(ValueError):
        sel.label_key("ckpt-n0200000")
    assert sel.in_curve("ckpt-t001") and sel.in_curve("ckpt-final")
    assert not sel.in_curve("ckpt-n0200000") and not sel.in_curve("ckpt-t01")


def test_select_max_gp():
    curve = [pt("ckpt-t001", 10, 0.2), pt("ckpt-t003", 30, 0.9), pt("ckpt-final", 99, 0.5)]
    assert sel.select_checkpoint(curve)["ckpt"] == "ckpt-t003"


def test_select_tie_smallest_wall_then_label():
    curve = [pt("ckpt-t007", 50, 0.8), pt("ckpt-t005", 40, 0.8), pt("ckpt-t002", 60, 0.8)]
    assert sel.select_checkpoint(curve)["ckpt"] == "ckpt-t005"
    same_wall = [pt("ckpt-t010", 40, 0.8), pt("ckpt-t003", 40, 0.8), pt("ckpt-final", 40, 0.8)]
    assert sel.select_checkpoint(same_wall)["ckpt"] == "ckpt-t003"


def test_select_excludes_n_checkpoints_and_final_can_win():
    curve = [pt("ckpt-n2000000", 1, 0.99), pt("ckpt-t010", 50, 0.7), pt("ckpt-final", 90, 0.8)]
    assert sel.select_checkpoint(curve)["ckpt"] == "ckpt-final"
    with pytest.raises(ValueError):
        sel.select_checkpoint([pt("ckpt-n0200000", 1, 0.5)])


def test_course_se():
    assert sel.course_se([0.0, 1.0, 0.0, 1.0]) == pytest.approx(0.5773502691896258 / 2)
    with pytest.raises(ValueError):
        sel.course_se([0.3])
    with pytest.raises(ValueError):
        sel.paired_compare({1: 1.0}, {1: 0.0})
    with pytest.raises(ValueError):
        sel.arm_course_means({})


def test_near_best_plateau_and_inclusive_boundary():
    curve = [pt("ckpt-t001", 100, 0.5), pt("ckpt-t002", 200, 0.80), pt("ckpt-t003", 300, 0.84),
             pt("ckpt-t005", 400, 0.85), pt("ckpt-final", 500, 0.83), pt("ckpt-n0200000", 50, 0.99)]
    assert sel.near_best(curve, 0.02)["ckpt"] == "ckpt-t003"
    assert sel.near_best(curve, 0.05)["ckpt"] == "ckpt-t002"
    assert sel.near_best(curve, 0.0)["ckpt"] == "ckpt-t005"


def test_arm_course_means_uses_all_seeds():
    got = sel.arm_course_means({"a-s0": {1: 1.0, 2: 0.0}, "a-s1": {1: 0.0, 2: 0.0}, "a-s2": {1: 1.0, 2: 1.0}})
    assert got == {1: pytest.approx(2 / 3), 2: pytest.approx(1 / 3)}
    with pytest.raises(ValueError):
        sel.arm_course_means({"a-s0": {1: 1.0}, "a-s1": {2: 1.0}})


def test_paired_compare_hand_fixture():
    a = {1: 1.0, 2: 1.0, 3: 0.0, 4: 0.5}
    b = {1: 0.0, 2: 1.0, 3: 1.0, 4: 0.0}
    got = sel.paired_compare(a, b)
    assert (got["n"], got["wins"], got["losses"], got["ties"]) == (4, 2, 1, 1)
    assert got["mean"] == pytest.approx(0.125)
    assert got["se"] == pytest.approx(round(sel.course_se([1.0, 0.0, -1.0, 0.5]), 9))
    with pytest.raises(ValueError):
        sel.paired_compare({1: 1.0, 2: 0.0}, {1: 1.0, 3: 0.0})


def test_p8_boundary():
    assert sel.p8([(0.7, 0.8), (0.9, 0.8), (0.0, 0.9)]) == {"value": -0.1, "verdict": "holds"}
    assert sel.p8([(0.6999, 0.8), (0.9, 0.8), (0.0, 0.9)])["verdict"] == "falsified"


def test_p9_strict():
    assert sel.p9({1: 1.0, 2: 0.0}, {1: 0.0, 2: 1.0})["verdict"] == "falsified"
    assert sel.p9({1: 1.0, 2: 1.0}, {1: 0.0, 2: 1.0})["verdict"] == "holds"


def test_p10_direction_and_equality():
    assert sel.p10({1: 1.0, 2: 0.0}, {1: 0.0, 2: 1.0})["verdict"] == "holds"
    assert sel.p10({1: 0.4, 2: 0.4}, {1: 0.6, 2: 0.6})["verdict"] == "falsified"
    assert sel.p10({1: 0.8, 2: 0.6}, {1: 0.6, 2: 0.6}) == {"bwm": 0.7, "psim": 0.6, "verdict": "holds"}
