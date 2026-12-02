import importlib.util
from pathlib import Path

import numpy as np
import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = load("phase09_rules")


def k(pairs):
    return np.array([[e, t, t, 1] for e, t in pairs], dtype=np.int64)


def test_multiplicity():
    keys = np.array([[0, 5, 5, 1], [0, 5, 0, 1], [0, 6, 5, 1], [1, 5, 5, 1]], dtype=np.int64)
    assert R.multiplicity(keys).tolist() == [2, 2, 1, 1]


def test_oversampling_ratio():
    keys = k([(0, 1), (0, 2), (0, 2), (0, 9), (0, 9), (0, 9), (0, 9), (1, 9), (1, 9)])
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=bool)
    assert R.oversampling_ratio(keys, labels) == pytest.approx(2.0)      # (6/2) / (3/2)
    with pytest.raises(ValueError, match="label"):
        R.oversampling_ratio(k([(0, 1), (0, 1), (0, 2)]), np.array([0, 1, 1], dtype=bool))
    with pytest.raises(ValueError, match="class"):
        R.oversampling_ratio(k([(0, 1), (0, 2)]), np.array([0, 0], dtype=bool))


def test_slope_median():
    s = 1 / (1 + np.exp(-20.0))
    got = R.slope_median(np.array([0.0, 10.0, 0.0]), np.array([0, 0, 1], dtype=bool), 2.0, 0.0)
    assert got == pytest.approx(np.median([2 * 0.25, 2 * s * (1 - s)]))
    assert R.slope_median(np.array([0.0, 5.0]), np.array([0, 1], dtype=bool), 1.0, -1.0) == pytest.approx(
        np.exp(-1) / (1 + np.exp(-1)) ** 2)
    with pytest.raises(ValueError):
        R.slope_median(np.array([1.0]), np.array([1], dtype=bool), 1.0, 0.0)


def test_r0_gate():
    assert R.r0_gate(1.0, 3.0) is True and R.r0_gate(1.0000001, 3.0) is False and R.r0_gate(0.0, 1e-9) is True
    with pytest.raises(ValueError):
        R.r0_gate(0.1, 0.0)


def test_auc_and_per_step_table():
    assert R.auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1], dtype=bool)) == pytest.approx(0.75)
    assert R.auc(np.array([0.5, 0.5]), np.array([0, 1], dtype=bool)) == pytest.approx(0.5)
    assert R.auc(np.array([0.5, 0.7]), np.array([0, 0], dtype=bool)) is None
    keys = np.array([[0, 10, 10, 1], [0, 11, 10, 1], [0, 12, 11, 0], [0, 12, 10, 1], [1, 4, 4, 1]], dtype=np.int64)
    logits = np.array([0.1, 0.9, 0.2, 0.3, 0.6])
    labels = np.array([0, 1, 1, 1, 1], dtype=bool)
    assert R.per_step_table(logits, labels, keys) == [
        {"k": 0, "n": 2, "positives": 1, "auc": pytest.approx(1.0)},
        {"k": 1, "n": 2, "positives": 2, "auc": None},
        {"k": 2, "n": 1, "positives": 1, "auc": None}]


def test_w0_select():
    pcal = {"collisions": 30, "timeouts": 39}
    assert R.w0_select({10: {"collisions": 30, "timeouts": 20}, 5: {"collisions": 40, "timeouts": 5},
                        2.5: {"collisions": 60, "timeouts": 1}}, pcal) == 5
    assert R.w0_select({10: {"collisions": 30, "timeouts": 5}, 5: {"collisions": 40, "timeouts": 5}}, pcal) == 10
    assert R.w0_select({2.5: {"collisions": 45, "timeouts": 9}}, pcal) == 2.5
    assert R.w0_select({2.5: {"collisions": 46, "timeouts": 0}, 5: {"collisions": 90, "timeouts": 0}}, pcal) is None


PCAL_T = [26, 5, 35, 3, 3, 17]          # sum 89


@pytest.mark.parametrize("x, held", [([2, 1, 3, 0, 0, 6], True), ([6, 6, 1, 1, 1, 1], False),
                                     ([0, 0, 0, 0, 0, 44], True), ([0, 0, 0, 0, 0, 45], False)])
def test_p1(x, held):
    got = R.p1(x, PCAL_T)
    assert got["testable"] is True and got["held"] is held and got["pcal_total"] == 89


def test_p1_not_testable_and_length():
    got = R.p1([0] * 6, [26, 5, 9, 3, 3, 17])
    assert got["testable"] is False and got["held"] is None
    with pytest.raises(ValueError):
        R.p1([0] * 5, [26, 5, 35, 3, 3])


def test_p2():
    tf, pcal = [73, 101, 33, 14, 8, 27], [23, 9, 18, 5, 4, 4]                 # pcal sum 63
    assert R.p2([10, 5, 9, 2, 3, 4], tf, pcal)["held"] is True
    assert R.p2([73, 101, 9, 2, 3, 4], tf, pcal)["below_tf"] == 4
    assert R.p2([73, 101, 9, 2, 3, 4], tf, pcal)["held"] is False
    assert R.p2([73, 5, 9, 2, 3, 0], tf, pcal)["held"] is True               # exactly 5 below; 2 * 92 <= 189
    assert R.p2([29, 30, 30, 4, 1, 0], tf, pcal)["held"] is True             # 2 * 94 = 188 <= 189
    assert R.p2([30, 30, 30, 4, 1, 0], tf, pcal)["held"] is False            # 2 * 95 = 190 > 189


def test_p3():
    ok = [{"pcal_only": 5, "x_only": 5, "p": 1.0}] * 6
    assert R.p3(ok, [10] * 6, [10] * 6)["held"] is True
    assert R.p3(ok, [15] * 6, [10] * 6)["held"] is True                       # sum 90 <= 60 + 30
    assert R.p3(ok, [15, 15, 15, 15, 15, 16], [10] * 6)["held"] is False
    against = ok[:5] + [{"pcal_only": 20, "x_only": 5, "p": 0.01}]
    assert R.p3(against, [10] * 6, [10] * 6)["against"] == 1 and R.p3(against, [10] * 6, [10] * 6)["held"] is False
    edge = ok[:5] + [{"pcal_only": 20, "x_only": 5, "p": 0.05}]
    assert R.p3(edge, [10] * 6, [10] * 6)["held"] is True
    favour = ok[:5] + [{"pcal_only": 5, "x_only": 20, "p": 0.01}]
    assert R.p3(favour, [10] * 6, [10] * 6)["held"] is True
    three = [{"pcal_only": 5, "x_only": 5, "p": 1.0}] * 3
    assert R.p3(three, [8, 8, 7], [3, 3, 2])["held"] is True                  # 23 <= 8 + 15 exactly; floats say no
    with pytest.raises(ValueError):
        R.p3(ok[:5], [10] * 6, [10] * 6)


def test_fixes():
    yes = {"held": True}
    assert R.fixes(yes, yes, yes) is True
    assert R.fixes({"held": None}, yes, yes) is False and R.fixes(yes, {"held": False}, yes) is False


def test_int_labels_and_list_logits():
    assert R.auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1], dtype=np.uint8)) == pytest.approx(0.75)
    keys = np.array([[0, 10, 10, 1], [0, 11, 10, 1], [0, 12, 11, 0], [0, 12, 10, 1], [1, 4, 4, 1]], dtype=np.int64)
    got = R.per_step_table([0.1, 0.9, 0.2, 0.3, 0.6], np.array([0, 1, 1, 1, 1], dtype=np.int64), keys)
    assert got == [{"k": 0, "n": 2, "positives": 1, "auc": pytest.approx(1.0)},
                   {"k": 1, "n": 2, "positives": 2, "auc": None},
                   {"k": 2, "n": 1, "positives": 1, "auc": None}]
