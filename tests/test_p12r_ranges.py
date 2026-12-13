import importlib.util
from pathlib import Path

P12R_ROWS = [
    {"name": "phase 12 dream-speed courses", "first": 1420000, "last": 1420149, "scenarios": ["challenge"]},
    {"name": "phase 12r layout pool", "first": 600000, "last": 619999, "scenarios": ["challenge"]},
    {"name": "phase 12r gate reference", "first": 700000, "last": 700199, "scenarios": ["challenge"]},
    {"name": "phase 12r E3 pilot", "first": 700200, "last": 700299, "scenarios": ["challenge"]},
    {"name": "phase 12r fixtures", "first": 700500, "last": 700510, "scenarios": ["challenge"]},
    {"name": "phase 12r route golden", "first": 900501, "last": 900501, "scenarios": ["challenge"]},
    {"name": "phase 12r final test", "first": 1430000, "last": 1430149, "scenarios": ["challenge"]},
    {"name": "phase 12r follow-up final test", "first": 1440000, "last": 1440149, "scenarios": ["challenge"]},
    {"name": "phase 12r replication final test", "first": 1450000, "last": 1450149, "scenarios": ["challenge"]},
]


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_p12r_rows_are_planned_and_overlap_nothing():
    rows = load("check_ranges").collect_planned(Path(__file__).parents[1] / "data")
    for want in P12R_ROWS:
        assert want in rows
    for want in P12R_ROWS:
        others = [row for row in rows if row != want]
        assert all(row["last"] < want["first"] or row["first"] > want["last"] for row in others), want["name"]
