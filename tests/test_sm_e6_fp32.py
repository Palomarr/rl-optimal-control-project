import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "e6_fp32", Path(__file__).resolve().parents[1] / "scripts" / "p12r" / "diag" / "e6_fp32.py")
e6 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e6)


def test_tolerance_is_a11_formula_rounded_up():
    assert e6.tolerance([1e-4, 3.21e-4, 2e-4]) == pytest.approx(0.0133)  # 0.01 + 10 * 3.21e-4 = 0.01321 -> 0.0133
    assert e6.tolerance([0.0]) == pytest.approx(0.01)


def test_first_over_reports_step_gap_and_gap_before():
    a = np.zeros((6, 3))
    b = np.zeros((6, 3))
    b[3:, 0] = [0.004, 0.02, 0.5]
    assert e6.first_over(a, b) == (4, pytest.approx(0.02), pytest.approx(0.004))
    assert e6.first_over(a, a) is None
    assert e6.first_over(a, b[:4]) is None  # only the common steps are compared


def test_verdict_three_cases_and_stop_wins():
    assert e6.verdict([0.012, 0.02], 0.03) == "PASS"
    assert e6.verdict([], 0.03) == "PASS"
    assert e6.verdict([0.012, 0.04], 0.03) == "USER"
    assert e6.verdict([0.012], 0.2) == "USER"  # tolerance itself at or above the stop line
    assert e6.verdict([0.012, 0.10], 0.03) == "STOP"
    assert e6.verdict([0.3], 0.5) == "STOP"


def test_gp_split_separates_flip_courses():
    s = e6.gp_split([1.0, 0.5, 0.6, 0.2], [1.0, 0.5, 1.0, 0.25], ["success", "timeout", "collision", "timeout"],
                    ["success", "timeout", "success", "timeout"])
    assert s["mean_diff"] == pytest.approx((-0.4 - 0.05) / 4)
    assert s["from_flips"] == pytest.approx(-0.1)
    assert s["from_rest"] == pytest.approx(-0.0125)
    assert (s["n_flips"], s["n_abs_over_0p01"]) == (1, 2)


def test_fly_attaches_one_trajectory_per_course_and_restores():
    import dreamnav.goal_progress as gpm

    orig = gpm.goal_progress

    def fake(ids):
        from dreamnav.goal_progress import goal_progress
        out = []
        for i in ids:
            traj = np.zeros((i + 2, 3))
            goal_progress(np.zeros(3), np.ones((1, 3)), traj)
            out.append({"gp": 0.0})
        return out

    rows = e6.fly(fake, [0, 1, 2])
    assert [len(r["traj"]) for r in rows] == [2, 3, 4]
    assert gpm.goal_progress is orig
