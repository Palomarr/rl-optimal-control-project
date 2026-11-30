import importlib.util
from pathlib import Path

import numpy as np
import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_keep_out_adds_contact_stop_step_and_margin():
    module = load("veto_gate_check")
    assert module.keep_out(0.794, module.stop_linear, 0.057) == pytest.approx(0.062 + 0.150 + 0.0794 + 0.057)
    assert module.keep_out(0.397, module.stop_squared, 0.0) == pytest.approx(0.062 + 0.0375 + 0.0397)
    assert module.keep_out(0.0, module.stop_linear, 0.0) == pytest.approx(0.062)


def test_check_path_refuses_test_data():
    module = load("veto_gate_check")
    with pytest.raises(ValueError, match="test"):
        module.check_path("data/mpc-challenge", "test")
    with pytest.raises(ValueError, match="test"):
        module.check_path("data/test-challenge", "val")
    module.check_path("data/mpc-challenge", "val")


def test_box_distances_outside_inside_and_direction():
    module = load("veto_gate_check")
    centers, halves = np.array([[0.0, 0.0, 0.0]]), np.array([[1.0, 1.0, 1.0]])
    distance, direction = module.box_distances(np.array([[3.0, 0.0, 0.0], [0.5, 0.0, 0.0], [2.0, 2.0, 1.0]]), centers, halves)
    assert distance[:, 0] == pytest.approx([2.0, 0.0, np.sqrt(2.0)])
    assert direction[0, 0] == pytest.approx([-1.0, 0.0, 0.0])


def test_gate_crossings_inside_the_opening_only():
    module = load("veto_gate_check")
    positions = np.array([[-0.2, 0.1, 1.0], [0.2, 0.1, 1.0], [-0.2, 1.0, 1.0], [0.2, 1.0, 1.0]])
    episode = {"positions": positions, "gates": np.array([[0.0, 0.0, 0.6]])}
    assert module.gate_crossings(episode) == [0]


def test_ray_firing_uses_keep_out_of_closing_speed():
    module = load("veto_gate_check")
    table = {"validity": np.ones((2, 32), dtype=bool), "ranges": np.full((2, 32), 5.0),
             "closing": np.zeros((2, 32))}
    table["ranges"][0, 0] = 0.30
    table["closing"][0, 0] = 0.794       # keep-out 0.3484 > 0.30: fires
    table["ranges"][1, 0] = 0.30         # closing 0: keep-out 0.119 < 0.30: silent
    assert module.ray_firing(table, module.stop_linear, 0.057).tolist() == [True, False]
    table["validity"][0, 0] = False
    assert module.ray_firing(table, module.stop_linear, 0.057).tolist() == [False, False]


def test_gap_statistics_counts_only_near_steps():
    module = load("veto_gate_check")
    table = {"true": np.array([0.2, 0.4, 2.0]), "lidar": np.array([0.25, 0.35, 5.0]),
             "vertical_nearest": np.array([False, True, False])}
    stats = module.gap_statistics([table], 0.5)
    assert stats["n"] == 2
    assert stats["under_read_fraction"] == pytest.approx(0.5)
    assert stats["floor_ceiling_nearest"] == 1
    assert module.gap_statistics([table], 0.4)["n"] == 1     # a step exactly at the limit is not near
    assert module.gap_statistics([table], 0.1) == {"n": 0}
