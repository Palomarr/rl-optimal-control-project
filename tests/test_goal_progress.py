"""Phase 12 T3: gp, validated on known-good and known-bad trajectories (decision 2026-12-03)."""
import csv
import json
from dataclasses import asdict

import numpy as np
import pytest

from dreamnav.config import EnvConfig
from dreamnav.goal_progress import flight_gp, goal_progress

START = np.array([0.0, 0.0, 1.0])
GOALS = np.array([[2.0, 0.0, 1.0], [2.0, 3.0, 1.0], [-1.0, 3.0, 1.0]])
TOTAL = 2.0 + 3.0 + 3.0


def line(a, b, n=20):
    return np.linspace(a, b, n)


def test_hover_scores_zero():
    assert goal_progress(START, GOALS, np.repeat(START[None], 50, axis=0)) == 0.0


def test_full_success_scores_one():
    path = np.concatenate([line(START, GOALS[0]), line(GOALS[0], GOALS[1]), line(GOALS[1], GOALS[2])])
    assert goal_progress(START, GOALS, path) == pytest.approx(1.0, abs=1e-12)


def test_mid_leg_crash_counts_finished_legs_in_full_plus_the_fraction():
    half = GOALS[0] + 0.5 * (GOALS[1] - GOALS[0])
    path = np.array([START, GOALS[0], half])  # switches exactly at GOALS[0]; leg 1 starts 3.0 from its goal
    assert goal_progress(START, GOALS, path) == pytest.approx((2.0 + 1.5) / TOTAL, abs=1e-12)


def test_moving_away_never_scores_negative_and_nan_rows_are_dropped():
    away = line(START, START - [2.0, 0.0, 0.0])
    assert goal_progress(START, GOALS, away) == 0.0
    path = line(START, START + [1.0, 0.0, 0.0])
    path[5] = np.nan
    assert goal_progress(START, GOALS, path) == pytest.approx(1.0 / TOTAL, abs=1e-12)


def test_one_goal_per_point_and_the_radius_is_strict():
    near = GOALS[0] - [0.3, 0.0, 0.0]
    assert goal_progress(START, GOALS, np.array([START, near])) == pytest.approx(1.7 / TOTAL, abs=1e-12)
    inside = GOALS[0] - [0.29, 0.0, 0.0]
    assert goal_progress(START, GOALS, np.array([START, inside])) == pytest.approx(2.0 / TOTAL, abs=1e-12)
    # dyadic case: the point is exactly 0.5 from the goal in floating point, so "<=" and "<" disagree
    edge = GOALS[0] - [0.5, 0.0, 0.0]
    assert goal_progress(START, GOALS, np.array([START, edge]), radius=0.5) == pytest.approx(1.5 / TOTAL, abs=1e-12)


def test_a_point_inside_two_goal_radii_switches_only_once():
    goals = np.array([[2.0, 0.0, 1.0], [2.1, 0.0, 1.0], [4.0, 0.0, 1.0]])
    # if: leg 0 done (2.0), leg 1 measured from goals[0]: d0 = 0.1, closest 0.1 -> 0; total 2.0 + 0.1 + 1.9
    assert goal_progress(START, goals, np.array([START, goals[0]])) == pytest.approx(2.0 / 4.0, abs=1e-12)


def test_flight_gp_reads_a_flight_directory(tmp_path):
    config = EnvConfig(scenario="challenge")
    from dreamnav.env import DreamNavEnv
    env = DreamNavEnv(config)
    try:
        env.reset(seed=900_500)
        start = env.start.copy()
    finally:
        env.close()
    (tmp_path / "summary.json").write_text(json.dumps({"env_config": asdict(config)}))
    with (tmp_path / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["controller", "layout_id"])
        writer.writeheader()
        writer.writerows([{"controller": "hover", "layout_id": 900_500}, {"controller": "hover", "layout_id": 900_500}])
    np.savez_compressed(tmp_path / "trajectories.npz", hover_0=np.repeat(start[None], 3, axis=0),
                        hover_1=np.repeat(start[None], 4, axis=0))
    result = flight_gp(tmp_path)
    assert result == {"hover": {"mean_gp": 0.0, "episodes": 2, "gp": [0.0, 0.0], "layout_ids": [900_500, 900_500]}}
    assert json.loads((tmp_path / "goal_progress.json").read_text()) == result
