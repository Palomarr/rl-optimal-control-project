import importlib.util
import json
from pathlib import Path

import pytest

P12R = Path(__file__).resolve().parents[1] / "scripts" / "p12r"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, P12R / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fp = _module("final_part2")
LIDS = list(range(1450000, 1450150))
NEW = ("S-gru-nosucc", "S-mlp-nosucc-clu")
PICKED = (*NEW, "S-mlp-nosucc")
FIN = {"S-gru-nosucc": {0: 140, 1: 141, 2: 142}, "S-mlp-nosucc-clu": {1: 145, 2: 146},
       "S-mlp-nosucc": {0: 147, 1: 146, 2: 147}, "S-mlp": {0: 3, 1: 3, 2: 3}, "S-gru": {0: 5, 1: 5, 2: 5},
       "P-gpu": {0: 138, 1: 139, 2: 139}, "P-sim": {0: 139, 1: 139, 2: 139}}


def row(arm, seed, pick, k, sim="pybullet", lids=LIDS):
    n = len(lids)
    return {"arm": arm, "seed": seed, "pick": pick, "sim": sim, "label": f"{pick}-save", "lids": list(lids),
            "outcomes": ["success"] * k + ["collision"] * (n - k), "gps": [1.0] * k + [0.2] * (n - k),
            "gp": (k + 0.2 * (n - k)) / n}


def table(fin=None, best=None, gpusim=True):
    """FINAL rows of the whole test. fin/best = {arm: {seed: successes}} overrides; best defaults to final."""
    fin = {**FIN, **(fin or {})}
    rows = []
    for arm, per in fin.items():
        for seed, k in per.items():
            rows.append(row(arm, seed, "final", k))
            if arm in PICKED:
                rows.append(row(arm, seed, "best_on_c", (best or {}).get(arm, per)[seed]))
                rows.append(row(arm, seed, "median_of_last3", k))
            if gpusim:
                rows.append(row(arm, seed, "final", k, sim="gpusim"))
    return rows


def test_constants():
    assert fp.REPLICATION_IDS == tuple(range(1450000, 1450150))
    assert fp.SPANS == {"final": fp.FINAL_IDS, "followup": fp.FOLLOWUP_IDS, "replication": fp.REPLICATION_IDS}
    assert fp.G == {"arm": "S-gru-nosucc", "seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100,
                    "f3_margin": 45}
    assert fp.M == {"arm": "S-mlp-nosucc-clu", "seeds": (1, 2), "f1_need": 2, "f2_total": 240, "f2_seed": 100,
                    "f3_margin": 30}
    assert fp.R == {"arm": "S-mlp-nosucc", "seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100,
                    "f3_margin": 45}
    assert fp.M4_DIFF == 15 and fp.PAIR_BANDS == (30, 150) and fp.PGPU_MEDIAN_090 == 2_461_696
    assert fp.WHY_FAIL == ("stopped", "late") and fp.WHY_SKIP == ("node", "provider", "queue", "budget")
    assert fp.THREE["f2_total"] == 360 and fp.TWO["seeds"] == (1, 2)      # the follow-up rules are untouched


@pytest.mark.parametrize("fin, f2", [({0: 120, 1: 120, 2: 120}, True), ({0: 120, 1: 120, 2: 119}, False),
                                     ({0: 150, 1: 150, 2: 99}, False), ({0: 150, 1: 110, 2: 100}, True)])
def test_g2_is_360_of_450_and_each_seed_100(fin, f2):
    v = fp.verdicts(table({"S-gru-nosucc": fin}), fp.G, "S-gru-nosucc")
    assert v["f2"]["pass"] is f2 and v["final"] == [fin[0], fin[1], fin[2]]


@pytest.mark.parametrize("pgpu, f3", [({0: 135, 1: 135, 2: 135}, True), ({0: 136, 1: 135, 2: 135}, False)])
def test_g3_margin_is_45(pgpu, f3):
    v = fp.verdicts(table({"S-gru-nosucc": {0: 120, 1: 120, 2: 120}, "P-gpu": pgpu}), fp.G, "S-gru-nosucc")
    assert v["f3"]["pass"] is f3 and v["f3"]["diff"] == 360 - sum(pgpu.values())


@pytest.mark.parametrize("best, f1", [({0: 150, 1: 150, 2: 142}, False), ({0: 150, 1: 141, 2: 142}, True)])
def test_g1_needs_two_of_three_within_15(best, f1):
    # drops of 16 fail, 7 and 0 pass: one of three is a FAIL, two of three a PASS
    fin = {0: 134, 1: 134, 2: 142}
    v = fp.verdicts(table({"S-gru-nosucc": fin}, best={"S-gru-nosucc": best}), fp.G, "S-gru-nosucc")
    assert v["f1"]["ok"] == [fin[s] >= best[s] - 15 for s in (0, 1, 2)] and v["f1"]["pass"] is f1


@pytest.mark.parametrize("fin, pgpu0, f2, f3", [
    ({1: 120, 2: 120}, 150, True, True),       # 240 vs P-gpu s1+s2 = 270: margin 30 exactly
    ({1: 120, 2: 119}, 0, False, False),
    ({1: 141, 2: 99}, 0, False, True),
])
def test_m2_m3_use_seeds_1_and_2_only(fin, pgpu0, f2, f3):
    rows = table({"S-mlp-nosucc-clu": fin, "P-gpu": {0: pgpu0, 1: 135, 2: 135}})
    v = fp.verdicts(rows, fp.M, "S-mlp-nosucc-clu")
    assert (v["f2"]["pass"], v["f3"]["pass"]) == (f2, f3) and v["pgpu"] == [135, 135] and v["seeds"] == [1, 2]


def test_m1_needs_both_runs():
    rows = table({"S-mlp-nosucc-clu": {1: 130, 2: 130}}, best={"S-mlp-nosucc-clu": {1: 145, 2: 146}})
    v = fp.verdicts(rows, fp.M, "S-mlp-nosucc-clu")
    assert v["f1"]["ok"] == [True, False] and v["f1"]["pass"] is False


def test_verdicts_default_arm_is_the_followup_arm():
    assert fp.verdicts(table(), fp.THREE)["final"] == [147, 146, 147]


def test_m4_is_at_most_15_per_seed():
    assert fp.m4([145, 146], [130, 147]) == {"diffs": [15, -1], "pass": True}
    assert fp.m4([145, 146], [129, 147]) == {"diffs": [16, -1], "pass": False}
    assert fp.m4([130, 146], [146, 147])["pass"] is False


@pytest.mark.parametrize("total, word", [(0, "collapse repeated"), (30, "collapse repeated"),
                                         (31, "collapse partly repeated"), (150, "collapse partly repeated"),
                                         (151, "not interpretable")])
def test_pair_reading_bands(total, word):
    assert fp.pair_reading(total) == word


def test_w1_is_strictly_below_the_pgpu_median():
    hit = {"crossed": True, "index": 3, "transitions": 2_461_695, "wall_s": 1.0}
    assert fp.w1([hit, hit]) == {"ok": [True, True], "pass": True}
    assert fp.w1([hit, {**hit, "transitions": 2_461_696}]) == {"ok": [True, False], "pass": False}
    assert fp.w1([hit, {**hit, "crossed": False, "transitions": 100}])["pass"] is False


@pytest.mark.parametrize("present, absent, want", [
    ({0, 1, 2}, [], "evaluated"),
    ({0, 1}, [{"seed": 2, "why": "stopped"}], "fail"),
    ({0, 1}, [{"seed": 2, "why": "late"}], "fail"),
    ({0, 1}, [{"seed": 2, "why": "node"}], "not evaluated"),
    ({0}, [{"seed": 1, "why": "provider"}, {"seed": 2, "why": "queue"}], "not evaluated"),
    ({0}, [{"seed": 1, "why": "budget"}, {"seed": 2, "why": "stopped"}], "fail"),
])
def test_arm_state(present, absent, want):
    assert fp.arm_state((0, 1, 2), present, absent) == want


@pytest.mark.parametrize("present, absent", [
    ({0, 1}, []),                                    # a run is missing and nothing says why
    ({0, 1, 2}, [{"seed": 2, "why": "node"}]),       # listed absent but flown
    ({0, 1}, [{"seed": 2, "why": "bored"}]),         # unknown reason
    ({0, 1}, [{"seed": 3, "why": "node"}]),          # not a seed of the arm
])
def test_arm_state_refuses_an_unexplained_set(present, absent):
    with pytest.raises(ValueError, match="absent"):
        fp.arm_state((0, 1, 2), present, absent)
