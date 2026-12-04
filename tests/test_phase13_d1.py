import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("phase13_d1", Path(__file__).parents[1] / "scripts/phase13_d1.py")
d1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d1)


def test_fit_reference_hand():
    mu, inv = d1.fit_reference(np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]]))
    assert mu == pytest.approx([1.0, 1.0])
    assert inv == pytest.approx(np.diag([1 / (4 / 3 + 1e-4)] * 2))


def test_mahalanobis_hand():
    got = d1.mahalanobis(np.array([[2.0, 1.0], [0.0, 0.0]]), np.zeros(2), np.diag([0.25, 1.0]))
    assert got == pytest.approx([np.sqrt(2.0), 0.0])


def test_nn_distances():
    assert d1.nn_distance(np.array([[1.0, 0.0], [3.0, 4.0]]), np.array([[0.0, 0.0], [3.0, 0.0]]), chunk=1) == pytest.approx([1.0, 4.0])
    assert d1.nn_self_distance(np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]]), chunk=2) == pytest.approx([1.0, 1.0, 4.0])


def test_normalised_nn():
    ref = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])
    assert d1.normalised_nn(np.array([[0.0, 2.0], [1.0, 3.0]]), ref) == pytest.approx(2.5)


def test_known_good_and_bad_on_gaussian():
    rng = np.random.default_rng(0)
    fit, held = rng.normal(size=(2000, 8)), rng.normal(size=(2000, 8))
    mu, inv = d1.fit_reference(fit)
    good = d1.summarise(held[:500], mu, inv, held[500:])
    bad = d1.summarise(held[:500] + rng.normal(scale=2.0, size=(500, 8)), mu, inv, held[500:])
    assert 2.0 < good["maha_median"] < 3.5 and bad["maha_median"] > good["maha_median"] * 1.5
    assert bad["nn_norm_median"] > good["nn_norm_median"]


def test_d1_reading():
    up = {"final": 3.0, "sel": 1.0, "curve": [(1.0, 0.9), (2.0, 0.5), (3.0, 0.1)]}
    flat = {"final": 1.0, "sel": 1.0, "curve": [(1.0, 0.9), (1.0, 0.5), (1.0, 0.1)]}
    assert d1.d1_reading({"0": up, "1": up, "2": flat}) == {"supporting": ["0", "1"], "reading": "support"}
    assert d1.d1_reading({"0": up, "1": flat, "2": flat})["reading"] == "weakened"
    tie = {"final": 1.0, "sel": 1.0, "curve": [(1.0, 0.9), (2.0, 0.5), (3.0, 0.1)]}
    assert d1.d1_reading({"0": up, "1": tie, "2": flat}) == {"supporting": ["0"], "reading": "weakened"}
