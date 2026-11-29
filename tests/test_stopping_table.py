import importlib.util
import json
import math
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_measure(direction, speed):
    return {"steady_speed": round(speed * 0.99, 6), "stopping_distance_m": round(speed * 0.2, 6)}


def test_commanded_speeds():
    module = load("stopping_table")
    assert module.commanded_speeds("forward") == [0.2, 0.4, 0.6, 0.8]
    assert module.commanded_speeds("sideways") == [0.2, 0.4, 0.6, 0.8]
    assert module.commanded_speeds("diagonal") == pytest.approx([s * math.sqrt(2) for s in (0.2, 0.4, 0.6, 0.8)])


def test_build_table_pairs_steady_speed_with_distance():
    table = load("stopping_table").build_table(fake_measure)
    assert table["forward"] == [[0.198, 0.04], [0.396, 0.08], [0.594, 0.12], [0.792, 0.16]]
    assert table["diagonal"][-1] == pytest.approx([0.8 * math.sqrt(2) * 0.99, 0.8 * math.sqrt(2) * 0.2], abs=1e-6)
    assert table["source"] == "scripts/braking.py:measure"
    assert set(table["commanded"]) == {"forward", "sideways", "diagonal"}


def test_build_table_propagates_unsteady_flight():
    def failing(direction, speed):
        raise RuntimeError("no steady speed")
    with pytest.raises(RuntimeError, match="steady"):
        load("stopping_table").build_table(failing)


def test_main_refuses_existing_output(tmp_path):
    output = tmp_path / "table.json"
    output.write_text("{}")
    with pytest.raises(ValueError, match="exists"):
        load("stopping_table").main(["--output", str(output)])


def test_blind_zone_control_distance_reads_the_wall():
    result = load("blind_zone").facing_ranges(0.12)
    assert not result["collision"]
    assert result["ranges"][1] == pytest.approx(0.12 / math.cos(math.radians(15)), abs=0.01)
    assert result["ranges"][2] == pytest.approx(0.12 / math.cos(math.radians(15)), abs=0.01)
