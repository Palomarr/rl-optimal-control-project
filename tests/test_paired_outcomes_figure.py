import importlib.util
import json
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def block(cells):
    return {"cells": cells}


COMPARISON = {"pairs": [
    {"first": "A", "second": "C", "success": block([11, 1, 9, 54]), "collision": block([47, 15, 2, 11]),
     "timeout": block([0, 1, 6, 68])},
    {"first": "B", "second": "C", "success": block([18, 49, 2, 6]), "collision": block([5, 3, 44, 23]),
     "timeout": block([0, 0, 6, 69])},
]}


def test_panels_counts_lost_and_gained():
    module = load("paired_outcomes_figure")
    assert module.panels(COMPARISON, "A") == [("C", {"success": 12, "collision": 62, "timeout": 1},
                                               {"success": 20, "collision": 49, "timeout": 6}, 1, 9)]
    with pytest.raises(ValueError, match="No pair"):
        module.panels(COMPARISON, "D")


def test_main_writes_once(tmp_path):
    module = load("paired_outcomes_figure")
    (tmp_path / "compare.json").write_text(json.dumps(COMPARISON))
    arguments = ["--compare", str(tmp_path / "compare.json"), "--output", str(tmp_path / "figure.png")]
    assert module.main(arguments) == 0
    assert (tmp_path / "figure.png").stat().st_size > 1000
    assert module.main(arguments) == 2
