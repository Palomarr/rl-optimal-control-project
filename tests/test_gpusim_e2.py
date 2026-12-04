"""E2: one gpusim physics step against one PyBullet step (phase 12r T4).

Pre-registered choice: the STRICT E2 bounds, because the fit reached them
(docs/phases/12r-supermimic/part1-results.md §E2-fit). The known-bad case (gyro off) must break them.
"""
import importlib.util
import pathlib

import numpy as np
import pytest

from dreamnav.gpusim.dynamics import Conventions

pytest.importorskip("pybullet")

_spec = importlib.util.spec_from_file_location(
    "e2_fit", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "p12r" / "e2_fit.py")
e2_fit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e2_fit)


@pytest.fixture(scope="module")
def fit_sample():
    states = e2_fit.sample_states(500, np.random.default_rng(11))
    return states, e2_fit.bullet_targets(*states)


def _worst(fit_sample, conv):
    states, want = fit_sample
    return [x.max() for x in e2_fit.errors(*states, want, conv)]


def test_e2_single_step_against_bullet(fit_sample):
    worst = _worst(fit_sample, Conventions())
    assert all(v <= b for v, b in zip(worst, e2_fit.STRICT)), worst


def test_e2_known_bad_gyro_off_breaks_the_bound(fit_sample):
    worst = _worst(fit_sample, Conventions(gyro=False))
    assert not all(v <= b for v, b in zip(worst, e2_fit.STRICT)), worst
