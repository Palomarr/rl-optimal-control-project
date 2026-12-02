import importlib.util
from pathlib import Path


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phase08_courses_are_planned_and_overlap_nothing():
    rows = load("check_ranges").collect_planned(Path(__file__).parents[1] / "data")
    by_range = {(row["first"], row["last"]): row for row in rows}
    assert by_range[(1380000, 1380149)] == {"name": "phase 08 replication courses",
                                            "first": 1380000, "last": 1380149, "scenarios": ["challenge"]}
    others = [row for row in rows if (row["first"], row["last"]) != (1380000, 1380149)]
    assert all(row["last"] < 1380000 or row["first"] > 1380149 for row in others)
