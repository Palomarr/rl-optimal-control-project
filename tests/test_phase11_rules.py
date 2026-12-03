import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase11_rules as r  # noqa: E402


def fl(S, C, T, no_valid=0, smap=None):
    return {"S": S, "C": C, "T": T, "no_valid": no_valid, "map": smap if smap is not None else {}}


def smap(wins, n=150, start=0):
    """{layout: success} over layouts start..start+n-1; wins = the successful layouts."""
    wins = set(wins)
    return {start + k: (start + k) in wins for k in range(n)}


def row(layout, success="False", collision="False", timeout="False", no_valid="0"):
    return {"layout_id": str(layout), "success": success, "collision": collision, "timeout": timeout,
            "fallbacks_no_valid": no_valid}


def full(rows):
    """Pad to 150 rows with timeout rows at layouts 1000+."""
    return rows + [row(1000 + k, timeout="True") for k in range(150 - len(rows))]


def test_flight_counts_rows():
    rows = full([row(5, success="True", no_valid="2"), row(6, collision="True"), row(7, timeout="True", no_valid="240")])
    out = r.flight(rows)
    assert (out["S"], out["C"], out["T"], out["no_valid"]) == (1, 1, 148, 242)
    assert out["map"][5] is True and out["map"][6] is False and out["map"][7] is False and len(out["map"]) == 150
    with pytest.raises(ValueError, match="not a bool"):
        r.flight(full([row(5, success="true")]))
    with pytest.raises(ValueError, match="duplicate"):
        r.flight(full([row(5, success="True"), row(5, success="True")]))


def test_flight_needs_150_rows_and_one_outcome():   # T4 review fix 5
    ok = full([row(5, success="True")])
    assert r.flight(ok)["T"] == 149
    with pytest.raises(ValueError, match="150 rows"):
        r.flight(ok[:149])
    with pytest.raises(ValueError, match="150 rows"):
        r.flight(ok + [row(2000, timeout="True")])
    with pytest.raises(ValueError, match="exactly one"):
        r.flight(full([row(5)]))
    with pytest.raises(ValueError, match="exactly one"):
        r.flight(full([row(5, success="True", timeout="True")]))


def test_paired_needs_150_layouts():                # T4 review fix 5
    a = fl(10, 0, 140, smap=smap(range(10)))
    assert r.paired(a, a)["ksel_only"] == 0 and r.paired(a, a)["and_ahead"] is False
    for n in (149, 151):
        bad = fl(10, 0, n - 10, smap=smap(range(10), n=n))
        with pytest.raises(ValueError, match="150 layouts"):
            r.paired(bad, bad)
        with pytest.raises(ValueError, match="150 layouts"):
            r.paired(a, bad)


def test_names_must_match():
    with pytest.raises(ValueError):
        r.f1({"E-a": fl(0, 0, 4)}, {"E-c": fl(0, 0, 1)})
    with pytest.raises(ValueError):
        r.f1({}, {})


def test_f0_floor_is_eight():
    assert r.f0({"E-a": fl(0, 0, 5), "E-c": fl(0, 0, 3)}) == {"and_timeouts": 8, "testable": True}
    assert r.f0({"E-a": fl(0, 0, 4), "E-c": fl(0, 0, 3)})["testable"] is False


def test_f1_boundaries():
    and_arm = {"E-a": fl(0, 0, 10, 5778), "E-c": fl(0, 0, 10, 5778)}
    good = {"E-a": fl(0, 0, 2, 1444), "E-c": fl(0, 0, 2, 1445)}      # 4*4 <= 20 timeouts, 4*2889 <= 11556
    assert r.f1(and_arm, good)["holds"] is True
    edge = r.f1(and_arm, {"E-a": fl(0, 0, 2, 1444), "E-c": fl(0, 0, 3, 1445)})     # 4*5 <= 20, but E-c 3 > 2
    assert edge["sum_timeouts"] is True and edge["each_timeouts"] is False and edge["holds"] is False
    assert r.f1(and_arm, {"E-a": fl(0, 0, 3, 1444), "E-c": fl(0, 0, 3, 1445)})["sum_timeouts"] is False   # 4*6 > 20
    many = {"E-a": fl(0, 0, 10, 5778), "E-c": fl(0, 0, 10, 5778), "G-E": fl(0, 0, 0, 0)}
    split = {"E-a": fl(0, 0, 0, 0), "E-c": fl(0, 0, 3, 0), "G-E": fl(0, 0, 0, 0)}   # sum 3 ok, E-c 3 > 2
    assert r.f1(many, split)["each_timeouts"] is False and r.f1(many, split)["sum_timeouts"] is True
    nv = r.f1(and_arm, {"E-a": fl(0, 0, 2, 1444), "E-c": fl(0, 0, 2, 1446)})     # 4*2890 > 11556
    assert nv["sum_no_valid"] is False and nv["holds"] is False


def test_f2_sum_clause_boundary_and_mcnemar_direction():
    base = smap(range(100))
    and_arm = {"E-a": fl(100, 30, 20, smap=base)}
    gain7 = {"E-a": fl(107, 37, 6, smap=smap(range(107)))}            # gain 7, removed 14: 2*7 >= 14
    assert r.f2(and_arm, gain7)["sum_clause"] is True and r.f2(and_arm, gain7)["holds"] is True
    gain6 = {"E-a": fl(106, 38, 6, smap=smap(range(106)))}            # 12 < 14
    assert r.f2(and_arm, gain6)["sum_clause"] is False
    behind = {"E-a": fl(100, 30, 20, smap=smap(range(10, 100)) | {k: True for k in range(140, 150)})}
    assert r.f2(and_arm, behind)["pairs"]["E-a"]["and_ahead"] is False   # 10/10: not significant
    lost = {"E-a": fl(90, 40, 20, smap=smap(range(10, 100)))}         # 0 ksel-only / 10 and-only, p ~ 0.002
    out = r.f2({"E-a": fl(90, 30, 20, smap=base)}, lost)
    assert out["sum_clause"] is True and out["pairs"]["E-a"]["and_ahead"] is True and out["holds"] is False
    won = {"E-a": fl(110, 20, 20, smap=smap(range(110)))}             # ksel ahead is never "and_ahead"
    assert r.f2({"E-a": fl(110, 20, 20, smap=base)}, won)["pairs"]["E-a"]["and_ahead"] is False
    with pytest.raises(ValueError):
        r.f2(and_arm, {"E-a": fl(100, 30, 20, smap=smap(range(100), n=149))})


def test_f3_targets_only_the_open_gaps():
    gru = {0: smap(range(120)), 1: smap(range(120)), 2: smap(range(120))}
    and_maps = {"E-a": smap(range(110)), "E-c": smap(range(115))}   # gaps 10 (open) and 5 (closed)
    out = r.f3(gru, and_maps, {"E-a": smap(range(10, 123)), "E-c": smap(range(100))})
    assert out["targets"] == ["E-a"] and out["holds"] is True       # E-c's Ksel is not judged
    assert r.f3(gru, and_maps, {"E-a": smap(range(10, 121)), "E-c": smap(range(115))})["holds"] is False   # gap 9
    closed = {"E-a": smap(range(118)), "E-c": smap(range(115))}
    assert r.f3(gru, closed, closed)["holds"] is None
    with pytest.raises(ValueError, match="E-a and E-c"):            # T4 review fix 3
        r.f3(gru, {"G-E": smap(range(110))}, {"G-E": smap(range(110))})
    with pytest.raises(ValueError, match="E-a and E-c"):
        r.f3(gru, and_maps | {"E-b": smap(range(110))}, closed | {"E-b": smap(range(110))})


def vrows(nonempty, total):
    return [{"n_any": "3" if k < nonempty else "0"} for k in range(total)]


def test_f4_and_d0b_thresholds():
    assert r.nonempty_fraction(vrows(79, 100)) == Fraction(79, 100)
    assert r.nonempty_fraction([]) is None
    assert r.nonempty_fraction([{"n_any": "1"}, {"n_any": "0"}]) == Fraction(1, 2)   # T4 review fix 1
    assert r.d0b([{"n_any": "1"}, {"n_any": "0"}])["passes"] is True
    assert r.f4(vrows(80, 100), vrows(4, 5))["holds"] is True
    assert r.f4(vrows(79, 100), vrows(4, 5))["holds"] is False
    assert r.f4(vrows(80, 100), vrows(3, 5))["holds"] is False
    with pytest.raises(ValueError):
        r.f4([], vrows(4, 5))
    assert r.d0b(vrows(50, 100))["passes"] is True
    assert r.d0b(vrows(49, 100))["passes"] is False
    with pytest.raises(ValueError):
        r.d0b([])


def test_k_select_order():
    k2 = {"E-a": fl(100, 20, 30), "E-c": fl(90, 30, 30)}
    assert r.k_select(k2, {"E-a": fl(101, 50, 0), "E-c": fl(90, 60, 0)}) == 1     # more successes wins
    assert r.k_select(k2, {"E-a": fl(99, 0, 0), "E-c": fl(90, 0, 0)}) == 2
    assert r.k_select(k2, {"E-a": fl(100, 19, 0), "E-c": fl(90, 30, 0)}) == 1     # tie: fewer collisions
    assert r.k_select(k2, {"E-a": fl(100, 20, 0), "E-c": fl(90, 30, 0)}) == 2     # full tie: K2


def test_f6_read_labels():
    and_arm = {"E-a": fl(0, 0, 12), "E-c": fl(0, 0, 8)}
    def read(k_t, fb_t):
        return r.f6_read(and_arm, {"E-a": fl(0, 0, fb_t), "E-c": fl(0, 0, 0)},
                         {"E-a": fl(0, 0, k_t), "E-c": fl(0, 0, 0)})["read"]
    assert read(0, 0) == "movement suffices"          # removed_k 20, removed_fb 20
    assert read(0, 1) == "inconclusive"               # 20 vs 19
    assert read(0, 10) == "favours aggregation"       # 20 vs 10
    assert read(0, 9) == "inconclusive"               # 20 vs 11
    assert read(12, 0) == "movement suffices"         # removed_k 8, removed_fb 20
    assert read(20, 0) == "inconclusive"              # removed_k 0
    out = r.f6_read(and_arm, {"E-a": fl(0, 0, 2), "E-c": fl(0, 0, 0)})
    assert out == {"removed_k": None, "removed_fb": 18, "read": "fb only"}
