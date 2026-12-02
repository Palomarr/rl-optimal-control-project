import importlib.util
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = load("phase08_rules")


def sig(base_only, arm_only):
    return {"base_only": base_only, "arm_only": arm_only, "p": 0.01}


def ns(base_only, arm_only):
    return {"base_only": base_only, "arm_only": arm_only, "p": 0.5}


def success_map(n_true, n=150, first=1380000):
    return {first + i: i < n_true for i in range(n)}


def test_need_for():
    assert [R.need_for(k) for k in (2, 3, 6)] == [2, 2, 4]


def test_v2_improvement_needs_margin_count_and_no_reversal():
    assert R.rule_v2([100] * 3, [120] * 3, [sig(1, 21)] * 2 + [ns(3, 5)])["verdict"] == "improvement"
    assert R.rule_v2([100] * 3, [115] * 3, [sig(1, 21)] * 3)["verdict"] == "no difference shown"
    assert R.rule_v2([100] * 3, [120] * 3, [sig(1, 21)] + [ns(3, 5)] * 2)["verdict"] == "no difference shown"
    assert R.rule_v2([100] * 3, [120] * 3, [sig(1, 21)] * 2 + [sig(21, 1)])["verdict"] == "seed-dependent"


def test_v2_margin_is_inclusive():
    assert R.rule_v2([100] * 3, [116] * 3, [sig(1, 17)] * 3)["verdict"] == "improvement"


def test_v2_worse_mirror_and_reversal():
    assert R.rule_v2([120] * 3, [100] * 3, [sig(21, 1)] * 2 + [ns(5, 3)])["verdict"] == "worse"
    assert R.rule_v2([120] * 3, [100] * 3, [sig(21, 1)] * 2 + [sig(1, 21)])["verdict"] == "seed-dependent"


def test_v2_six_seeds_need_four():
    assert R.rule_v2([100] * 6, [120] * 6, [sig(1, 21)] * 3 + [ns(3, 5)] * 3)["verdict"] == "no difference shown"
    out = R.rule_v2([100] * 6, [120] * 6, [sig(1, 21)] * 4 + [ns(3, 5)] * 2)
    assert out["verdict"] == "improvement" and out["need"] == 4 and out["significant_for_arm"] == 4


def test_v2_seed_dependent_without_margin():
    assert R.rule_v2([100] * 3, [101] * 3, [sig(1, 21), sig(21, 1), ns(3, 3)])["verdict"] == "seed-dependent"


def test_p_exactly_005_is_not_significant():
    edge = {"base_only": 1, "arm_only": 21, "p": 0.05}
    assert R.rule_v2([100] * 3, [120] * 3, [edge] * 3)["verdict"] == "no difference shown"


def test_v1_ignores_reversals():
    rows = [sig(1, 21)] * 2 + [sig(21, 1)]
    assert R.rule_v1([100] * 3, [120] * 3, rows)["verdict"] == "improvement"
    assert R.rule_v1([100] * 3, [115] * 3, rows)["verdict"] == "no difference shown"
    assert R.rule_v1([120] * 3, [100] * 3, [sig(21, 1)] * 2 + [sig(1, 21)])["verdict"] == "worse"


def test_rule_outputs():
    out = R.rule_v2([100, 110, 90], [120, 130, 110], [sig(1, 21)] * 3)
    assert out["base_mean"] == 100 and out["arm_mean"] == 120 and out["failures_below"] == 20
    assert out["significant_for_arm"] == 3 and out["significant_against_arm"] == 0 and out["need"] == 2


def test_rule_rejects_length_mismatch():
    with pytest.raises(ValueError):
        R.rule_v2([100] * 3, [120] * 2, [sig(1, 21)] * 3)
    with pytest.raises(ValueError):
        R.rule_v1([100] * 3, [120] * 3, [sig(1, 21)] * 2)


def test_cross_pairings_counts_every_pair():
    base = {0: success_map(140), 1: success_map(140)}
    arm = {0: success_map(100), 1: success_map(100), 2: success_map(100)}
    out = R.cross_pairings(base, arm)
    assert [(p["base_seed"], p["arm_seed"]) for p in out["pairings"]] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    assert all(p["base_only"] == 40 and p["arm_only"] == 0 for p in out["pairings"])
    assert out["significant_against_arm"] == 6 and out["verdict"] == "worse" and out["gap"] == -40


def test_cross_pairings_one_reverse_pair_blocks_verdict():
    out = R.cross_pairings({0: success_map(140), 1: success_map(100)}, {0: success_map(120)})
    assert out["significant_for_arm"] == 1 and out["significant_against_arm"] == 1
    assert out["verdict"] == "no difference shown"


def test_cross_pairings_better():
    out = R.cross_pairings({0: success_map(100)}, {0: success_map(120), 1: success_map(118)})
    assert out["verdict"] == "better" and out["gap"] == 19


def test_cross_pairings_p_uses_nav_compare():
    nav = load("nav_compare")
    out = R.cross_pairings({0: success_map(130)}, {0: success_map(120)})
    assert out["pairings"][0]["p"] == nav.mcnemar_exact(10, 0)


def test_rule_rejects_empty_lists():
    with pytest.raises(ValueError):
        R.rule_v2([], [], [])


def test_cross_pairings_mixed_base_seeds_no_difference():
    out = R.cross_pairings({0: success_map(140), 1: success_map(100)},
                           {0: success_map(100), 1: success_map(100), 2: success_map(100)})
    assert out["significant_against_arm"] == 3 and out["significant_for_arm"] == 0
    assert out["verdict"] == "no difference shown"


def test_cross_pairings_one_bad_arm_seed_no_difference():
    out = R.cross_pairings({0: success_map(100)}, {0: success_map(140), 1: success_map(140), 2: success_map(80)})
    assert out["significant_for_arm"] == 2 and out["significant_against_arm"] == 1
    assert out["verdict"] == "no difference shown"


def test_cross_pairings_rejects_different_layouts():
    with pytest.raises(ValueError):
        R.cross_pairings({0: success_map(10)}, {0: success_map(10, first=1370000)})


# T4 review additions (2026-12-01)

def test_v2_margin_exact_with_nonint_means():
    b = [106, 75, 121, 99, 145, 142]
    assert R.rule_v2(b, [x + 16 for x in b], [sig(1, 30)] * 6)["verdict"] == "improvement"
    assert R.rule_v2([x + 16 for x in b], b, [sig(30, 1)] * 6)["verdict"] == "worse"


def test_v1_margin_exact_with_nonint_means():
    b = [106, 75, 121, 99, 145, 142]
    assert R.rule_v1(b, [x + 16 for x in b], [sig(1, 30)] * 6)["verdict"] == "improvement"
    assert R.rule_v1([x + 16 for x in b], b, [sig(30, 1)] * 6)["verdict"] == "worse"


def test_rule_failures_below_is_reported_as_float():
    b = [106, 75, 121, 99, 145, 142]
    out = R.rule_v2(b, [x + 16 for x in b], [sig(1, 30)] * 6)
    assert type(out["failures_below"]) is float and out["failures_below"] == 16.0
    assert type(out["base_mean"]) is float and type(out["arm_mean"]) is float


def test_cross_pairings_margin_exact_with_nonint_means():
    base = {s: success_map(n) for s, n in enumerate([113, 115, 116])}
    arm = {s: success_map(n) for s, n in enumerate([129, 131, 132])}
    out = R.cross_pairings(base, arm)
    assert out["significant_for_arm"] == 9 and out["significant_against_arm"] == 0
    assert out["verdict"] == "better" and type(out["gap"]) is float and out["gap"] == 16.0
    back = R.cross_pairings(arm, base)
    assert back["verdict"] == "worse" and back["gap"] == -16.0


def test_worse_margin_is_inclusive():
    assert R.rule_v2([116] * 3, [100] * 3, [sig(17, 1)] * 3)["verdict"] == "worse"
    assert R.rule_v1([116] * 3, [100] * 3, [sig(17, 1)] * 3)["verdict"] == "worse"


def test_cross_pairings_margin_is_inclusive_both_ways():
    assert R.cross_pairings({0: success_map(100)}, {0: success_map(116)})["verdict"] == "better"
    assert R.cross_pairings({0: success_map(116)}, {0: success_map(100)})["verdict"] == "worse"


def test_cross_pairings_worse_blocked_by_a_for_pairing():
    out = R.cross_pairings({0: success_map(140), 1: success_map(140), 2: success_map(80)}, {0: success_map(100)})
    assert out["significant_against_arm"] == 2 and out["significant_for_arm"] == 1
    assert out["verdict"] == "no difference shown"


def test_cross_pairings_p_exactly_005_is_not_significant(monkeypatch):
    monkeypatch.setattr(R, "mcnemar_exact", lambda b, c: 0.05)
    out = R.cross_pairings({0: success_map(100)}, {0: success_map(140)})
    assert out["significant_for_arm"] == 0 and out["significant_against_arm"] == 0
    assert out["verdict"] == "no difference shown"


def test_cross_pairings_rejects_empty():
    with pytest.raises(ValueError):
        R.cross_pairings({}, {0: success_map(10)})
    with pytest.raises(ValueError):
        R.cross_pairings({0: success_map(10)}, {})


def test_cross_pairings_reports_need():
    out = R.cross_pairings({0: success_map(140), 1: success_map(100)},
                           {0: success_map(100), 1: success_map(100), 2: success_map(100)})
    assert out["need"] == 4
