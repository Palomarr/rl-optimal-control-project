import importlib.util
from pathlib import Path


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phase07_courses_are_planned_and_overlap_nothing():
    rows = load("check_ranges").collect_planned(Path(__file__).parents[1] / "data")
    by_range = {(row["first"], row["last"]): row for row in rows}
    assert by_range[(1370000, 1370074)] == {"name": "phase 07 transformer diagnosis courses",
                                            "first": 1370000, "last": 1370074, "scenarios": ["challenge"]}
    others = [row for row in rows if (row["first"], row["last"]) != (1370000, 1370074)]
    assert all(row["last"] < 1370000 or row["first"] > 1370074 for row in others)


def test_the_phase04_probe_span_is_planned():
    rows = load("check_ranges").collect_planned(Path(__file__).parents[1] / "data")
    assert any(row["first"] == 1340000 and row["last"] == 1340049 for row in rows)
