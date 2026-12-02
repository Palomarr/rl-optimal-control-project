import importlib.util
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = load("pcal_mechanism")


def step(layout, *raw):
    return {"layout_id": str(layout), "raw_a0": str(raw[0]), "raw_a1": str(raw[1]),
            "raw_a2": str(raw[2]), "raw_a3": str(raw[3])}


def ep(layout, success, timeout, fallbacks_risk=0, duration=10.0):
    return {"layout_id": str(layout), "success": str(success), "timeout": str(timeout),
            "collision": str(not success and not timeout), "fallbacks_risk": str(fallbacks_risk),
            "duration_s": str(duration)}


def test_shares_only_for_timeouts():
    steps = ([step(1, 0, 0, 0, 0)] * 4 + [step(1, 0.5, 0, 0, 0)] * 6
             + [step(2, 0.01, -0.04, 0.0, 0.049)] * 5 + [step(3, 1, 1, 1, 1)] * 3)
    eps = [ep(2, False, True, fallbacks_risk=0), ep(1, False, True, fallbacks_risk=2), ep(3, True, False)]
    out = M.timeout_course_shares(steps, eps)
    assert out == [{"layout_id": 1, "rows": 10, "fallback_share": 0.2, "near_zero_share": 0.4},
                   {"layout_id": 2, "rows": 5, "fallback_share": 0.0, "near_zero_share": 1.0}]


def test_near_zero_threshold_is_strict_and_absolute():
    steps = [step(1, -0.05, 0, 0, 0), step(1, 0, 0, 0, -0.0499)]
    assert M.timeout_course_shares(steps, [ep(1, False, True)])[0]["near_zero_share"] == 0.5
    assert M.timeout_course_shares(steps, [ep(1, False, True)], zero_eps=0.1)[0]["near_zero_share"] == 1.0


def test_timeout_without_steps_is_an_error():
    with pytest.raises(ValueError):
        M.timeout_course_shares([step(2, 0, 0, 0, 0)], [ep(1, False, True)])


def test_shares_use_raw_not_applied_actions():
    row = step(1, 0, 0, 0, 0) | {"a0": "0.9", "a1": "0.9", "a2": "0.9", "a3": "0.9"}
    assert M.timeout_course_shares([row], [ep(1, False, True)])[0]["near_zero_share"] == 1.0


def test_durations_both_success():
    base = [ep(1, True, False, duration=10.0), ep(2, True, False, duration=12.0), ep(3, False, True)]
    arm = [ep(3, True, False, duration=9.0), ep(1, True, False, duration=15.0), ep(2, False, False)]
    assert M.durations_both_success(base, arm) == [(1, 10.0, 15.0)]
    base2 = [ep(5, True, False, duration=5.0), ep(4, True, False, duration=4.0)]
    arm2 = [ep(4, True, False, duration=8.0), ep(5, True, False, duration=6.0)]
    assert M.durations_both_success(base2, arm2) == [(4, 4.0, 8.0), (5, 5.0, 6.0)]
    with pytest.raises(ValueError):
        M.durations_both_success(base, arm[:2])


def test_read_csv(tmp_path):
    (tmp_path / "e.csv").write_text("layout_id,timeout\n7,True\n")
    assert M.read_csv(tmp_path / "e.csv") == [{"layout_id": "7", "timeout": "True"}]


# T6 mutant-battery addition (2026-12-01): layout ids are compared as int, not as strings.

def test_layout_ids_compared_as_int():
    steps = [step(7, 0, 0, 0, 0), step(7, 1, 1, 1, 1)]
    out = M.timeout_course_shares(steps, [ep(7, False, True) | {"layout_id": "07"}])
    assert out == [{"layout_id": 7, "rows": 2, "fallback_share": 0.0, "near_zero_share": 0.5}]


# T6 review additions (2026-12-01): surviving mutants and duplicate layouts.

def test_timeouts_selected_by_timeout_column_not_failure():
    eps = [ep(1, False, False), ep(2, False, True)]
    out = M.timeout_course_shares([step(1, 0, 0, 0, 0), step(2, 0, 0, 0, 0)], eps)
    assert [r["layout_id"] for r in out] == [2]


def test_fallback_share_reads_fallbacks_risk_only():
    e = ep(1, False, True, fallbacks_risk=1) | {"fallbacks": "4", "fallbacks_no_valid": "1",
                                                 "fallbacks_non_finite": "2"}
    assert M.timeout_course_shares([step(1, 0, 0, 0, 0)] * 4, [e])[0]["fallback_share"] == 0.25


def test_near_zero_reads_all_four_raw_columns():
    steps = [step(1, 0.9, 0, 0, 0), step(1, 0, 0.9, 0, 0), step(1, 0, 0, 0.9, 0), step(1, 0, 0, 0, 0.9),
             step(1, 0, 0, 0, 0)]
    assert M.timeout_course_shares(steps, [ep(1, False, True)])[0]["near_zero_share"] == 0.2


def test_fractional_durations():
    assert M.durations_both_success([ep(1, True, False, duration=10.5)],
                                    [ep(1, True, False, duration=9.25)]) == [(1, 10.5, 9.25)]


def test_extra_arm_layout_rejected():
    with pytest.raises(ValueError):
        M.durations_both_success([ep(1, True, False)], [ep(1, True, False), ep(2, True, False)])


def test_sorted_numerically():
    base = [ep(10, True, False), ep(9, True, False)]
    assert [d[0] for d in M.durations_both_success(base, base[::-1])] == [9, 10]
    out = M.timeout_course_shares([step(10, 0, 0, 0, 0), step(9, 0, 0, 0, 0)],
                                  [ep(10, False, True), ep(9, False, True)])
    assert [r["layout_id"] for r in out] == [9, 10]


def test_durations_duplicate_layout_rejected():
    with pytest.raises(ValueError):
        M.durations_both_success([ep(1, True, False), ep(1, False, True)], [ep(1, True, False)])
    with pytest.raises(ValueError):
        M.durations_both_success([ep(1, True, False)], [ep(1, True, False), ep(1, True, False)])


def test_shares_duplicate_layout_rejected():
    with pytest.raises(ValueError):
        M.timeout_course_shares([step(1, 0, 0, 0, 0)], [ep(1, False, True), ep(1, False, True)])
    with pytest.raises(ValueError):
        M.timeout_course_shares([step(1, 0, 0, 0, 0)], [ep(1, False, True), ep(1, True, False)])
