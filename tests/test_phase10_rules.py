import importlib.util
from fractions import Fraction
from pathlib import Path

import pytest


def load():
    spec = importlib.util.spec_from_file_location("phase10_rules", Path(__file__).parents[1] / "scripts/phase10_rules.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LAYOUTS = range(1400000, 1400150)


def smap(ok):
    ok = {1400000 + i for i in ok}
    return {layout: layout in ok for layout in LAYOUTS}


GRU = {0: smap(range(100)), 1: smap(range(100)), 2: smap(range(100))}


def test_gap_is_gru_minus_arm_in_successes():
    rules = load()
    assert rules.gap_successes(GRU, {0: smap(range(90))}) == Fraction(10)
    assert rules.gap_successes(GRU, {0: smap(range(90)), 1: smap(range(91))}) == Fraction(19, 2)
    assert rules.gap_successes(GRU, {0: smap(range(110))}) == Fraction(-10)
    result = rules.gap_closed(GRU, {0: smap(range(90))})
    assert result["gap"] == 10.0 and result["closed"] is False


def test_gap_closed_at_exactly_8_without_significance():
    rules = load()
    arm = {0: smap(range(12, 104))}                     # 92: base_only 12, arm_only 4, p = 0.077
    assert rules.gap_closed(GRU, arm) == {"gap": 8.0, "k": 1, "pairings": 3, "against": 0, "closed": True}


def test_gap_of_9_is_not_closed():
    rules = load()
    arm = {0: smap(range(20, 111))}                     # 91: base_only 20, arm_only 11, p = 0.15
    result = rules.gap_closed(GRU, arm)
    assert result["gap"] == 9.0 and result["against"] == 0 and result["closed"] is False


def test_a_small_gap_with_too_many_significant_pairings_is_not_closed():
    rules = load()
    arm = {0: smap(range(7, 100))}                      # 93: base_only 7, arm_only 0, p = 0.016 in all 3
    result = rules.gap_closed(GRU, arm)
    assert result["gap"] == 7.0 and result["against"] == 3 and result["closed"] is False


def test_at_most_k_pairings_against():
    rules = load()
    arm = {0: smap(range(7, 107))}
    base_one = {0: smap(range(107)), 1: smap(range(7, 107)), 2: smap(range(7, 107))}
    base_two = {0: smap(range(107)), 1: smap(range(107)), 2: smap(range(7, 107))}
    one, two = rules.gap_closed(base_one, arm), rules.gap_closed(base_two, arm)
    assert one["against"] == 1 and one["closed"] is True and one["gap"] == pytest.approx(7 / 3)
    assert two["against"] == 2 and two["closed"] is False and two["gap"] == pytest.approx(14 / 3)


def test_k_scales_with_the_arm_seeds():
    rules = load()
    arm = {6: smap(range(7, 100)), 7: smap(range(100)), 8: smap(range(100))}
    result = rules.gap_closed(GRU, arm)
    assert (result["k"], result["pairings"], result["against"], result["closed"]) == (3, 9, 3, True)
    worse = {6: smap(range(7, 100)), 7: smap(range(7, 100)), 8: smap(range(100))}
    result = rules.gap_closed(GRU, worse)
    assert (result["against"], result["closed"]) == (6, False)


def test_t0_needs_a_gap_of_16():
    rules = load()
    assert rules.t0(GRU, {0: smap(range(84))})["holds"] is True
    assert rules.t0(GRU, {0: smap(range(85))})["holds"] is False
    assert rules.t0(GRU, {0: smap(range(84)), 1: smap(range(85))})["holds"] is False


def test_t1_margin_is_exact():
    rules = load()
    singles = {0: smap(range(60)), 1: smap(range(60)), 2: smap(range(100))}      # mean 220/3
    assert rules.t1(smap(range(90)), singles)["holds"] is True                    # 90 >= 89.33
    assert rules.t1(smap(range(89)), singles)["holds"] is False                   # 89 < 89.33
    whole = {0: smap(range(60)), 1: smap(range(60)), 2: smap(range(99))}         # mean 73
    assert rules.t1(smap(range(89)), whole)["holds"] is True                      # 89 >= 89 exactly


def test_t1_needs_wins_for_e_a_against_s0_and_s1_only():
    rules = load()
    no_s1 = {0: smap(range(50)), 1: smap(range(100)), 2: smap(range(10))}        # vs s1: 5 to 0, p = 0.0625
    result = rules.t1(smap(range(105)), no_s1)
    assert result["holds"] is False and result["pairs"][0]["win"] is True and result["pairs"][1]["win"] is False
    no_s2 = {0: smap(range(50)), 1: smap(range(50)), 2: smap(range(105))}        # s2 tied: not required
    assert rules.t1(smap(range(105)), no_s2)["holds"] is True
    against = {0: smap(range(150)), 1: smap([]), 2: smap([])}                    # significant, but for s0
    assert rules.t1(smap(range(100)), against)["holds"] is False


def test_t2_needs_e_a_and_e_c_each_closed():
    rules = load()
    closed, behind = smap(range(12, 104)), smap(range(90))
    assert rules.t2(GRU, closed, closed)["holds"] is True
    assert rules.t2(GRU, closed, behind)["holds"] is False
    assert rules.t2(GRU, behind, closed)["holds"] is False


def test_t3_ensemble_range_at_most_half_the_null_range():
    rules = load()
    means = {"E-a": Fraction(70), "E-b": Fraction(110), "E-c": Fraction(90)}
    assert rules.t3({"E-a": 100, "E-b": 110, "E-c": 120}, means)["holds"] is True     # 20 <= 40 / 2
    assert rules.t3({"E-a": 100, "E-b": 110, "E-c": 121}, means)["holds"] is False    # 21 > 20
    thirds = {"E-a": Fraction(211, 3), "E-b": Fraction(110), "E-c": Fraction(90)}     # null range 119/3
    assert rules.t3({"E-a": 100, "E-b": 110, "E-c": 120}, thirds)["holds"] is False   # 20 > 119/6
    with pytest.raises(ValueError):
        rules.t3({"E-a": 100, "E-b": 110}, means)


def test_spearman_uses_average_ranks():
    rules = load()
    assert rules.spearman([1, 2, 3, 4, 5, 6], [2, 1, 3, 4, 5, 6]) == pytest.approx(1 - 6 * 2 / 210)
    assert rules.spearman([1, 2, 3, 4, 5, 6], [3, 1, 2, 4, 5, 6]) == pytest.approx(1 - 6 * 6 / 210)
    assert rules.spearman([1, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]) == pytest.approx(0.9856107606091623, abs=1e-12)
    assert rules.spearman([6, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 6]) == pytest.approx(-1)
    with pytest.raises(ValueError):
        rules.spearman([1, 2, 3], [1, 2])


def test_screen_selection_breaks_ties_by_collisions_then_seed():
    rules = load()
    by_collisions = {6: (50, 10), 7: (50, 8), 8: (60, 0), 9: (60, 20), 10: (30, 0), 11: (20, 0)}
    assert rules.s_select(by_collisions) == ([7, 8, 9], [6, 10, 11])
    by_seed = {6: (50, 5), 7: (40, 3), 8: (40, 3), 9: (60, 1), 10: (10, 0), 11: (20, 0)}
    assert rules.s_select(by_seed) == ([6, 7, 9], [8, 10, 11])


def test_s0_needs_a_screen_span_of_10():
    rules = load()
    assert rules.s0({6: 40, 7: 50, 8: 45, 9: 41, 10: 42, 11: 43})["holds"] is True     # span 10
    assert rules.s0({6: 41, 7: 50, 8: 45, 9: 41, 10: 42, 11: 43})["holds"] is False    # span 9


def test_t4_threshold_and_not_testable():
    rules = load()
    screen = {6: 1, 7: 2, 8: 3, 9: 4, 10: 5, 11: 6}
    assert rules.t4(screen, {6: 2, 7: 1, 8: 3, 9: 4, 10: 5, 11: 6}, s0_holds=True)["holds"] is True
    edge = rules.t4(screen, {6: 3, 7: 1, 8: 2, 9: 4, 10: 5, 11: 6}, s0_holds=True)
    assert edge["holds"] is True and edge["rho"] == pytest.approx(29 / 35)            # exactly the critical value
    tied = {6: 1, 7: 1, 8: 1, 9: 2, 10: 2, 11: 3}
    low = rules.t4(tied, {6: 1, 7: 1, 8: 1, 9: 3, 10: 3, 11: 2}, s0_holds=True)
    assert low["holds"] is False and low["rho"] == pytest.approx(0.8)                  # tied ranks, 0.8 < 29/35
    skipped = rules.t4(screen, {6: 2, 7: 1, 8: 3, 9: 4, 10: 5, 11: 6}, s0_holds=False)
    assert skipped["holds"] is None and skipped["rho"] == pytest.approx(1 - 12 / 210)
    with pytest.raises(ValueError):
        rules.t4(screen, {6: 1, 7: 2}, s0_holds=True)


def test_t5_needs_s_sel_closed_and_16_above_s_rest():
    rules = load()
    sel = {6: smap(range(100)), 7: smap(range(100)), 8: smap(range(100))}
    rest = {9: smap(range(84)), 10: smap(range(84)), 11: smap(range(84))}
    assert rules.t5(GRU, sel, rest)["holds"] is True                                    # 100 >= 84 + 16
    near = {9: smap(range(84)), 10: smap(range(84)), 11: smap(range(85))}
    assert rules.t5(GRU, sel, near)["holds"] is False                                   # 100 < 84.33 + 16
    behind = {6: smap(range(90)), 7: smap(range(90)), 8: smap(range(90))}
    low = {9: smap(range(10)), 10: smap(range(10)), 11: smap(range(10))}
    assert rules.t5(GRU, behind, low)["holds"] is False                                 # gap 10: not closed


def test_compound_is_three_valued():
    rules = load()
    assert rules.compound(t0=True, gate=True, parts=[True, True]) == "true"
    assert rules.compound(t0=True, gate=True, parts=[True, False]) == "false"
    assert rules.compound(t0=False, gate=True, parts=[True, True]) == "not testable"
    assert rules.compound(t0=True, gate=False, parts=[True, True]) == "not testable"
    with pytest.raises(ValueError):
        rules.compound(t0=True, gate=True, parts=[True, None])


def test_exact_boundaries_where_floats_disagree():
    rules = load()
    singles = {0: smap(range(48)), 1: smap(range(50)), 2: smap(range(34))}       # mean 44, but 48/3 + 50/3 + 34/3 == 44.00000000000001
    assert rules.t1(smap(range(60)), singles)["holds"] is True                    # 60 >= 44 + 16 exactly
    sel = {6: smap(range(26)), 7: smap(range(26)), 8: smap(range(27))}          # 79/3
    rest = {9: smap(range(10)), 10: smap(range(10)), 11: smap(range(11))}        # 31/3: 79/3 >= 31/3 + 16 exactly
    base = {0: sel[6], 1: sel[7], 2: sel[8]}                                     # gap 0, nothing significant
    assert rules.t5(base, sel, rest)["holds"] is True                             # in floats 79/3 < 31/3 + 16, either summation


def test_differing_layout_sets_are_refused():
    rules = load()
    shifted = {layout + 1: ok for layout, ok in smap(range(90)).items()}
    with pytest.raises(ValueError):
        rules.gap_closed(GRU, {0: shifted})
    with pytest.raises(ValueError):
        rules.t1(shifted, {0: smap(range(60)), 1: smap(range(60)), 2: smap(range(60))})


def test_t4_a_negative_rho_never_holds():
    rules = load()
    screen = {6: 1, 7: 2, 8: 3, 9: 4, 10: 5, 11: 6}
    result = rules.t4(screen, {6: 6, 7: 5, 8: 4, 9: 3, 10: 2, 11: 1}, s0_holds=True)
    assert result["holds"] is False and result["rho"] == pytest.approx(-1)


def test_t4_an_all_equal_vector_has_no_rho():
    rules = load()
    screen = {6: 1, 7: 2, 8: 3, 9: 4, 10: 5, 11: 6}
    flat = {seed: 5 for seed in screen}
    assert rules.t4(screen, flat, s0_holds=True) == {"rho": None, "holds": False}
    assert rules.t4(screen, flat, s0_holds=False) == {"rho": None, "holds": None}


def test_t4_needs_six_seeds():
    rules = load()
    five = {6: 1, 7: 2, 8: 3, 9: 4, 10: 5}
    with pytest.raises(ValueError):
        rules.t4(five, {6: 2, 7: 1, 8: 3, 9: 4, 10: 5}, s0_holds=True)


def test_compound_refuses_parts_that_are_not_bools():
    import numpy
    rules = load()
    with pytest.raises(ValueError):
        rules.compound(t0=True, gate=True, parts=[True, numpy.bool_(True)])
    with pytest.raises(ValueError):
        rules.compound(t0=True, gate=True, parts=[True, {"holds": True}])


def test_t1_needs_singles_0_1_2():
    rules = load()
    with pytest.raises(ValueError):
        rules.t1(smap(range(100)), {0: smap(range(60)), 1: smap(range(60)), 3: smap(range(60))})


def test_t5_needs_three_disjoint_seeds_each_on_the_same_layouts():
    rules = load()
    sel = {6: smap(range(100)), 7: smap(range(100)), 8: smap(range(100))}
    rest = {9: smap(range(84)), 10: smap(range(84)), 11: smap(range(84))}
    with pytest.raises(ValueError):
        rules.t5(GRU, {6: sel[6], 7: sel[7]}, rest)
    with pytest.raises(ValueError):
        rules.t5(GRU, sel, {9: rest[9], 10: rest[10]})
    with pytest.raises(ValueError):
        rules.t5(GRU, sel, {8: rest[9], 10: rest[10], 11: rest[11]})
    shifted = {layout + 1: ok for layout, ok in rest[9].items()}
    with pytest.raises(ValueError):
        rules.t5(GRU, sel, {9: shifted, 10: rest[10], 11: rest[11]})
