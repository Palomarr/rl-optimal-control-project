import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("phase12_rules", Path(__file__).parents[1] / "scripts/phase12_rules.py")
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)


def test_s0_gate_boundary():
    assert rules.s0_pass(0.35) and not rules.s0_pass(0.3499)


def test_target_median_of_last_three_and_floor():
    got = rules.target({0: [0.5, 0.6, 0.7], 1: [0.4, 0.4, 0.4], 2: [0.9, 0.9, 0.9]}, sparse=False)
    assert got == {"T": pytest.approx(0.8 * 0.6), "applicable": True}
    assert rules.target({0: [0.4] * 3, 1: [0.4] * 3, 2: [0.4] * 3}, sparse=False) == {"T": pytest.approx(0.32), "applicable": False}


def test_target_cap_only_under_sparse():
    high = {0: [1.0] * 3, 1: [1.0] * 3, 2: [1.0] * 3}
    assert rules.target(high, sparse=True)["T"] == pytest.approx(0.8)
    over = {0: [1.2] * 3, 1: [1.2] * 3, 2: [1.2] * 3}
    assert rules.target(over, sparse=True)["T"] == pytest.approx(0.92)
    assert rules.target(over, sparse=False)["T"] == pytest.approx(0.96)


def test_crossing_needs_two_consecutive_points():
    curve = [(1, 0.1), (2, 0.5), (3, 0.2), (5, 0.5), (7, 0.6), (10, 0.1)]
    assert rules.crossing(curve, 0.5) == 5
    assert rules.crossing([(1, 0.6)], 0.5) is None
    assert rules.crossing([(1, 0.1), (2, 0.6), (2.5, 0.6)], 0.5) == 2


def test_p2_counts_over_budget_as_budget():
    assert rules.p2([10, 10, None], [60, 60, 60], 90) == {"ratio": pytest.approx(10 / 60), "over_budget": 1, "holds": True}
    assert rules.p2([10, None, None], [60, 60, 60], 90)["holds"] is False
    assert rules.p2([30, 30, 30], [60, 60, 60], 90)["holds"] is False
    # ratio 15/60 passes; only the over_budget clause (2 seeds) fails it
    assert rules.p2([10, None, None], [60, 60, 60], 15) == {"ratio": pytest.approx(0.25), "over_budget": 2, "holds": False}
    with pytest.raises(ValueError):
        rules.p2([10, 10, 10], [60, None, 60], 90)


def test_p7_and_ratio_verdict():
    assert rules.p7([1e5, 2e5, 3e5], [3e6, 2e6, 4e6])["holds"] is True
    assert rules.p7([1e6, 2e6, 3e6], [3e6, 2e6, 4e6])["holds"] is False
    assert rules.ratio_verdict(0.5, 0.5, ">=") == "holds" and rules.ratio_verdict(0.49, 0.5, ">=") == "falsified"
