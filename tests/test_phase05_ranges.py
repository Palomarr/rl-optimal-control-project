import importlib.util
from pathlib import Path


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phase05_courses_are_planned():
    rows = load("check_ranges").collect_planned(Path(__file__).parents[1] / "data")
    by_range = {(row["first"], row["last"]): row for row in rows}
    assert by_range[(1350050, 1350074)] == {"name": "phase 05 fix-arm courses", "first": 1350050,
                                            "last": 1350074, "scenarios": ["challenge"]}
    assert by_range[(1350000, 1350049)]["name"].startswith("phase 05 fix-arm courses")
    assert by_range[(1350000, 1350049)]["scenarios"] == ["sparse", "challenge"]
    assert (2450000, 2450099) in by_range
