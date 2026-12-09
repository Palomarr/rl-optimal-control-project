import importlib.util
import json
from pathlib import Path

import pytest

P12R = Path(__file__).resolve().parents[1] / "scripts" / "p12r"
_spec = importlib.util.spec_from_file_location("final_part2", P12R / "final_part2.py")
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)

IDS = list(range(1440000, 1440150))


def row(arm, seed, pick, sim="pybullet", success=0, parked=0, collision=0, label=None, lids=IDS):
    """A FINAL row: `success` successes first, then parked timeouts, collisions, and plain timeouts."""
    n = len(lids)
    outcomes = (["success"] * success + ["timeout"] * parked + ["collision"] * collision
                + ["timeout"] * (n - success - parked - collision))
    gps = [1.0] * success + [0.95] * parked + [0.3] * collision + [0.5] * (n - success - parked - collision)
    return {"arm": arm, "seed": seed, "pick": pick, "sim": sim, "label": label or f"L-{pick}",
            "gp": sum(gps) / n, "lids": list(lids), "gps": gps, "outcomes": outcomes}


def test_constants():
    assert fp.PARKED_GP == 0.90 and fp.F1_DROP == 15 and fp.CONTROL_BANDS == (45, 225)
    assert fp.THREE == {"seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100, "f3_margin": 45}
    assert fp.TWO == {"seeds": (1, 2), "f1_need": 2, "f2_total": 240, "f2_seed": 100, "f3_margin": 30}


def test_tally_splits_the_timeouts_at_0_90():
    r = row("S-mlp", 0, "final", success=10, parked=120, collision=5)
    assert fp.tally(r) == {"n": 150, "success": 10, "parked": 120, "collision": 5, "other_timeout": 15,
                           "gp": r["gp"]}
    r["gps"][10], r["gps"][11], r["gps"][12] = 0.90, 0.8999, 0.99
    assert fp.tally(r)["parked"] == 119 and fp.tally(r)["other_timeout"] == 16
    r["outcomes"][0], r["gps"][0] = "collision", 0.99          # a collision with high gp is not parked
    assert fp.tally(r)["collision"] == 6 and fp.tally(r)["parked"] == 119 and fp.tally(r)["success"] == 9


def test_tally_refuses_a_broken_row():
    r = row("S-mlp", 0, "final", success=10)
    r["outcomes"][3] = "parked"
    with pytest.raises(ValueError, match="has outcome parked"):
        fp.tally(r)
    r = row("S-mlp", 0, "final", success=10)
    r["gps"] = r["gps"][:-1]
    with pytest.raises(ValueError, match="has 149 gps for 150 outcomes"):
        fp.tally(r)


def test_f1_is_on_successes_with_a_drop_of_15():
    assert fp.f1([135, 100, 150], [150, 116, 150], 2) == {"ok": [True, False, True], "pass": True}
    assert fp.f1([134, 100, 150], [150, 116, 150], 2) == {"ok": [False, False, True], "pass": False}
    assert fp.f1([135, 100], [150, 115], 2) == {"ok": [True, True], "pass": True}
    assert fp.f1([135, 99], [150, 115], 2)["pass"] is False
    assert fp.f1([150, 150, 150], [10, 10, 10], 2)["pass"] is True      # final above best passes


def test_f2_needs_the_total_and_every_seed():
    assert fp.f2([120, 120, 120], 360, 100) == {"total": 360, "pass": True}
    assert fp.f2([120, 120, 119], 360, 100) == {"total": 359, "pass": False}
    assert fp.f2([150, 150, 99], 360, 100) == {"total": 399, "pass": False}
    assert fp.f2([150, 150, 100], 360, 100)["pass"] is True
    assert fp.f2([120, 120], 240, 100) == {"total": 240, "pass": True}
    assert fp.f2([140, 99], 240, 100)["pass"] is False


def test_f3_is_a_one_sided_margin():
    assert fp.f3(361, 406, 45) == {"diff": -45, "pass": True}
    assert fp.f3(360, 406, 45) == {"diff": -46, "pass": False}
    assert fp.f3(450, 406, 45) == {"diff": 44, "pass": True}
    assert fp.f3(240, 270, 30)["pass"] is True and fp.f3(239, 270, 30)["pass"] is False


def test_control_reading_bands():
    assert [fp.control_reading(t) for t in (0, 45, 46, 225, 226, 450)] == [
        "collapse repeated", "collapse repeated", "collapse partly repeated", "collapse partly repeated",
        "collapse did not repeat", "collapse did not repeat"]


def test_wilson_interval():
    lo, hi = fp.wilson(406, 450)
    assert lo == pytest.approx(0.8713, abs=5e-4) and hi == pytest.approx(0.9264, abs=5e-4)
    assert fp.wilson(0, 450)[0] == pytest.approx(0.0, abs=1e-12)
    assert fp.wilson(450, 450)[1] == pytest.approx(1.0, abs=1e-12)


def test_paired_diff_is_per_course():
    lids = [1440000, 1440001, 1440002, 1440003]
    v = [row("S-mlp-nosucc", s, "final", success=k, lids=lids) for s, k in enumerate((4, 4, 2))]
    p = [row("P-gpu", s, "final", success=k, lids=lids) for s, k in enumerate((4, 2, 2))]
    # per course: variant 3,3,2,2  P-gpu 3,3,1,1  -> d = 0,0,1,1
    got = fp.paired_diff(v, p)
    assert got["diff"] == 2
    half = 1.96 * (1 / 3) ** 0.5 * 2
    assert got["lo"] == pytest.approx(2 - half) and got["hi"] == pytest.approx(2 + half)
    p[1]["lids"] = lids[::-1]
    with pytest.raises(ValueError, match="paired rows are on different courses"):
        fp.paired_diff(v, p)
