import csv
import importlib.util
import json
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(successes, collisions, name, timeouts=None):
    timeouts = timeouts or [False] * len(successes)
    return [{"controller": name, "layout_id": str(1350000 + i), "success": str(s), "collision": str(c),
             "timeout": str(t)} for i, (s, c, t) in enumerate(zip(successes, collisions, timeouts))]


def test_wilson_reference():
    assert load("nav_compare").wilson(8, 10) == pytest.approx((0.4901624715366418, 0.9433178485456248))


def test_mcnemar_exact():
    module = load("nav_compare")
    assert module.mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)
    assert module.mcnemar_exact(5, 5) == 1.0
    assert module.mcnemar_exact(0, 0) == 1.0


def test_newcombe_reference():
    module = load("nav_compare")
    assert module.newcombe(50, 3, 12, 10) == pytest.approx((0.12, 0.021637932042192554, 0.2188227409021189))
    assert module.newcombe(30, 0, 0, 45) == pytest.approx((0.0, -0.009744768496561196, 0.009744768496561196))


def test_compare_cells_lost_and_prevented():
    module = load("nav_compare")
    first = rows([True, True, False, False], [False, False, True, True], "mpc")
    second = rows([True, False, True, False], [False, True, False, False], "mpc+veto",
                  [False, False, False, True])[::-1]          # reversed: pairing by row order fails
    result = module.compare(first, second, "A", "C")
    assert result["success"]["cells"] == [1, 1, 1, 1]
    assert result["lost"] == [1350001] and result["prevented"] == [1350002, 1350003]
    assert result["collision"]["cells"] == [0, 2, 1, 1]
    assert result["timeout"]["cells"] == [0, 0, 1, 3]
    assert result["timeout"]["first_rate"] == 0.0 and result["timeout"]["second_rate"] == 0.25
    with pytest.raises(ValueError, match="layout"):
        module.compare(first, second[:3], "A", "C")


def test_main_writes_all_pairs(tmp_path):
    for name, values in {"A": [True, False], "B": [True, True], "C": [False, False]}.items():
        (tmp_path / name).mkdir()
        with (tmp_path / name / "episodes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["controller", "layout_id", "success", "collision", "timeout"])
            writer.writeheader()
            writer.writerows(rows(values, [not v for v in values], name))
    output = tmp_path / "compare.json"
    load("nav_compare").main(["--runs"] + [f"{n}={tmp_path / n}" for n in "ABC"] + ["--output", str(output)])
    pairs = json.loads(output.read_text())["pairs"]
    assert [(p["first"], p["second"]) for p in pairs] == [("A", "B"), ("A", "C"), ("B", "C")]


def test_newcombe_concordant_tables_do_not_raise():
    module = load("nav_compare")
    for k in (1, 2, 13, 22, 41, 88):                          # radicand rounds below zero at a == d, b == c == 0
        difference, lower, upper = module.newcombe(k, 0, 0, k)
        assert difference == 0.0 and lower <= 0.0 <= upper


def test_compare_block_orientation_and_statistics():
    module = load("nav_compare")
    first = rows([True, True, False, False], [False, False, True, True], "mpc")
    second = rows([True, False, True, False], [False, True, False, False], "mpc+veto")
    block = module.compare(first, second, "A", "C")["collision"]
    assert block["cells"] == [0, 2, 1, 1]
    assert block["difference"] == pytest.approx(-0.25)        # second rate minus first rate
    assert block["newcombe"] == pytest.approx([-0.7468505803871266, 0.4613235336281478])
    assert block["first_wilson"] == pytest.approx([0.15003898915214947, 0.8499610108478506])
    assert block["second_wilson"] == pytest.approx([0.04558726080970055, 0.6993581574175981])
    assert block["mcnemar_p"] == 1.0


def test_compare_rejects_repeated_and_empty_layouts():
    module = load("nav_compare")
    first = rows([True, False], [False, True], "mpc")
    with pytest.raises(ValueError, match="layout"):
        module.compare(first + first[:1], first, "A", "C")
    with pytest.raises(ValueError, match="layout"):
        module.compare([], [], "A", "C")
