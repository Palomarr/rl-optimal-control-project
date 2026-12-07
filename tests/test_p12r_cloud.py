import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _lib():
    spec = importlib.util.spec_from_file_location("cloud_lib", ROOT / "scripts/p12r/cloud/cloud_lib.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ledger_sums_highest_per_start():
    lines = ["1000 60", "1000 3600", "1000 1800", "5000 7200", "garbage", "5000 ", "", "5000 72"]
    assert _lib().ledger_hours(lines) == pytest.approx(3.0)       # (3600 + 7200) / 3600
    assert _lib().ledger_hours([]) == 0.0


def test_wall_limit_margin_and_floor():
    lib = _lib()
    assert lib.cost_so_far(10.0, 3.45, 34.5) == pytest.approx(69.0)
    assert lib.wall_limit_s(297.5625, 3.45, 0.0, 0.0) == 306000   # 86.25 h paid, less 75 min
    assert lib.wall_limit_s(297.5625, 3.45, 10.0, 34.5) == 234000
    assert lib.wall_limit_s(2.8, 2.0, 0.0, 0.0) == 540
    assert lib.wall_limit_s(2.84, 2.0, 0.0, 0.0) == 612
    assert lib.wall_limit_s(1.0, 2.0, 1.0, 0.0) < 0               # cap already passed
    assert [lib.wall_ok(x) for x in (-1, 0, 540, 599, 600, 612)] == [False, False, False, False, True, True]


def test_next_action_table():
    na = _lib().next_action
    assert na(0, 75000, 1, 0, 75000) == "done"
    assert na(1, 75000, 1, 0, 75000) == "done"
    assert na(0, 5001, 1, 0, 75000) == "cap_stop"                 # exit 0 before N is never restarted
    assert na(1, 1001, 1, 0, 75000) == "restart"
    assert na(137, 1001, 1001, 1, 75000) == "stopped"             # no progress since the previous start
    assert na(1, 0, 0, 0, 75000) == "stopped"
    assert na(1, 9001, 8001, 7, 75000) == "restart"
    assert na(1, 9001, 8001, 8, 75000) == "stopped"               # at most 8 restarts


def _run(first_it, last_it, clock0, start_no, warm=0):
    # one sample per 50 iterations, 60 s apart (1.2 s per iteration); `warm` extra seconds per sample
    # during the first 100 iterations after the start
    out, clock = [], clock0
    for it in range(first_it, last_it + 1, 50):
        out.append((clock, it, start_no))
        clock += 60 + (warm if it < first_it + 100 else 0)
    return out


def test_speed_skips_warmup_and_gaps():
    lib = _lib()
    assert lib.speed_s_per_it(_run(0, 1500, 0, 0, warm=340)) == pytest.approx(1.2)
    assert lib.speed_s_per_it(_run(0, 250, 0, 0, warm=340)) is None       # 150 iterations of samples
    assert lib.speed_s_per_it(_run(0, 300, 0, 0, warm=340)) == pytest.approx(1.2)
    two = _run(0, 1400, 0, 0, warm=340) + _run(1001, 1601, 99999, 1, warm=340)   # restart, clock gap
    assert lib.speed_s_per_it(two) == pytest.approx(1.2)
    assert lib.speed_s_per_it([]) is None


def test_projected_cost():
    lib = _lib()
    assert lib.projected_cost(10.0, 3.45, 1.2, 1000, 75000, 75000) == pytest.approx(181.35)
    assert lib.projected_cost(10.0, 3.45, 1.2, 75000, 75000, 0) == pytest.approx(10.0)
