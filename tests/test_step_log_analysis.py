import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from dreamnav.layouts import challenge_layout


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(episode, step, firing=0, changed=False, applied=False, x=0.0, y=0.0, layout=900500, z=1.0):
    return {"episode": str(episode), "layout_id": str(layout), "step": str(step), "firing": str(firing),
            "changed": str(changed), "applied": str(applied), "x": str(x), "y": str(y), "z": str(z)}


def flown(episode, layout, speeds, axis="x"):
    """Rows whose step t moves at speeds[t] m/s along one axis; the last row's own move is not logged."""
    along = np.concatenate([[0.0], np.cumsum(np.asarray(speeds) * 0.1)])
    return [row(episode, s, layout=layout, **{axis: float(d) + (1.0 if axis == "z" else 0.0)})
            for s, d in enumerate(along)]


def test_true_clearance_against_the_side_wall():
    module = load("step_log_analysis")
    width = float(challenge_layout(900_500)["room"][1])
    clearance = module.true_clearance(np.array([[0.0, width - 0.06 - 0.5, 1.5]]), 900_500)
    assert clearance[0] <= 0.5 - 0.062 + 1e-9


def test_summarise_separates_firing_shadow_and_applied(monkeypatch):
    module = load("step_log_analysis")
    monkeypatch.setattr(module, "true_clearance", lambda points, layout_id: np.array([0.1, 0.9, 2.0, 3.0][:len(points)]))
    monkeypatch.setattr(module, "layout_episode", lambda layout_id: {"gates": np.zeros((0, 3))})
    steps = [row(0, 0, 2, True, True), row(0, 1, 1, True, True), row(0, 2, 0, True, False), row(0, 3)]
    result = module.summarise(steps)
    assert result["steps"] == 4
    assert result["firing_fraction"] == 0.5 and result["episode_median_firing_fraction"] == 0.5
    assert result["shadow_changed"] == 3 and result["applied"] == 2 and result["applied_fraction"] == 0.5
    assert result["nuisance_fraction"] == 0.5          # all steps / all steps would give 0.75
    assert result["gate_crossings"] == 0


def test_episode_median_differs_from_pooled(monkeypatch):
    module = load("step_log_analysis")
    monkeypatch.setattr(module, "true_clearance", lambda points, layout_id: np.full(len(points), 1.0))
    monkeypatch.setattr(module, "layout_episode", lambda layout_id: {"gates": np.zeros((0, 3))})
    steps = [row(0, 0, 1)] + [row(1, s, int(s == 0)) for s in range(4)] + [row(2, s) for s in range(4)]
    result = module.summarise(steps)
    assert result["firing_fraction"] == pytest.approx(2 / 9)
    assert result["episode_median_firing_fraction"] == pytest.approx(0.25)


def test_cross_run_gate_vetoes(monkeypatch):
    module = load("step_log_analysis")
    monkeypatch.setattr(module, "layout_episode", lambda layout_id: {"gates": np.array([[0.0, 0.0, 0.6]])})
    xs = np.linspace(-1.0, 1.0, 21)                    # crosses x = 0 between steps 9 and 10 (x[10] = 0 exactly)
    xs[10] = 0.05
    a_steps = [row(0, s, x=float(x)) for s, x in enumerate(xs)]
    c_steps = [row(0, s, applied=s in (19, 20, 25)) for s in range(26)]   # 19: |19 - 9| = 10; 20: 11
    result = module.cross_run_gate_vetoes(a_steps, c_steps, window=10)
    assert result[900500]["a_crossings"] == [9]
    assert result[900500]["c_applied_near"] == [19]


def test_summarise_clearance_is_taken_at_the_applied_rows_own_position(monkeypatch):
    module = load("step_log_analysis")
    monkeypatch.setattr(module, "true_clearance", lambda points, layout_id: np.asarray(points)[:, 0])
    monkeypatch.setattr(module, "layout_episode", lambda layout_id: {"gates": np.zeros((0, 3))})
    steps = [row(0, 0, x=0.1), row(0, 1, applied=True, x=0.2), row(0, 2, x=0.7),
             row(0, 3, applied=True, x=0.6), row(0, 4, x=0.9)]
    result = module.summarise(steps)
    assert result["applied_clearance"]["median"] == pytest.approx(0.4)   # rows 1 and 3, not the rows after them
    assert result["applied_clearance"]["p10"] == pytest.approx(0.24)
    assert result["applied_clearance"]["p90"] == pytest.approx(0.56)
    assert result["nuisance_fraction"] == 0.5


def test_summarise_without_applied_rows(monkeypatch):
    module = load("step_log_analysis")
    monkeypatch.setattr(module, "true_clearance", lambda points, layout_id: np.full(len(points), 1.0))
    monkeypatch.setattr(module, "layout_episode", lambda layout_id: {"gates": np.zeros((0, 3))})
    result = module.summarise([row(0, 0), row(0, 1)])
    assert result["applied"] == 0 and result["applied_fraction"] == 0.0
    assert result["applied_clearance"] == {"median": None, "p10": None, "p90": None}
    assert result["nuisance_fraction"] is None


def test_step_speeds_reads_positions_as_before_the_step():
    module = load("step_log_analysis")
    speeds = module.step_speeds(flown(0, 900500, [0.5, 1.0, 2.0]))
    assert speeds == pytest.approx([0.5, 1.0, 2.0])     # 4 rows -> 3 speeds; the last row's move is not logged


def test_crash_speeds_peak_over_the_last_five_logged_moves():
    module = load("step_log_analysis")
    steps = (flown(0, 900500, [2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5, 1.2])            # window of 6 would give 2.0
             + flown(1, 900501, [0.2, 0.2, 1.3, 0.2, 0.2, 0.2, 0.2], axis="y")     # window of 4 would give 0.2
             + flown(2, 900502, [1.0] * 6, axis="z")                               # 3D speed; below the limit
             + flown(3, 900503, [3.0] * 6))                                        # did not crash
    result = module.crash_speeds(steps, {900500, 900501, 900502})
    assert result["crashes"] == 3
    assert set(result["peaks"]) == {900500, 900501, 900502}
    assert result["peaks"][900500] == pytest.approx(1.2)    # dropping the last move would give 0.5
    assert result["peaks"][900501] == pytest.approx(1.3)
    assert result["peaks"][900502] == pytest.approx(1.0)
    assert result["overspeed"] == 2
    assert result["overspeed_share"] == pytest.approx(2 / 3)


def test_crash_speeds_below_the_limit_and_short_episodes_are_kept():
    module = load("step_log_analysis")
    assert module.OVERSPEED == 1.116 and module.PRE_IMPACT == 5
    steps = [row(0, 0, layout=900500), row(0, 1, x=0.111, layout=900500)] + [row(1, 0, layout=900501)]
    result = module.crash_speeds(steps, {900500, 900501})
    assert result["peaks"][900500] == pytest.approx(1.11) and result["peaks"][900501] == 0.0
    assert result["crashes"] == 2 and result["overspeed"] == 0 and result["overspeed_share"] == 0.0
    assert module.crash_speeds(steps, set()) == {"crashes": 0, "peaks": {}, "overspeed": 0, "overspeed_share": None}


def test_crashed_layouts_parses_the_collision_column():
    module = load("step_log_analysis")
    rows = [{"layout_id": "900500", "collision": "True"}, {"layout_id": "900501", "collision": "False"}]
    assert module.crashed_layouts(rows) == {900500}


def write_run(directory, steps, collisions):
    directory.mkdir()
    with (directory / "steps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(steps[0]))
        writer.writeheader()
        writer.writerows(steps)
    with (directory / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["layout_id", "collision"])
        writer.writeheader()
        writer.writerows({"layout_id": str(layout), "collision": str(hit)} for layout, hit in collisions.items())


def test_main_writes_runs_crash_speeds_and_gate_vetoes(tmp_path, monkeypatch):
    module = load("step_log_analysis")
    monkeypatch.setattr(module, "layout_episode", lambda layout_id: {"gates": np.array([[0.05, 0.0, 0.6]])})
    monkeypatch.setattr(module, "true_clearance", lambda points, layout_id: np.full(len(points), 1.0))
    a_steps = flown(0, 900500, [1.0, 1.0, 1.5])                       # x: 0, 0.1, 0.2, 0.35; passes x = 0.05 in step 0
    c_steps = [row(0, s, applied=s == 2, layout=900500) for s in range(4)]
    write_run(tmp_path / "a", a_steps, {900500: True})
    write_run(tmp_path / "c", c_steps, {900500: False})
    output = tmp_path / "out" / "analysis.json"
    assert module.main(["--run", f"A={tmp_path / 'a'}", f"C={tmp_path / 'c'}", "--gate-pair", "A", "C",
                        "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["runs"]["A"]["steps"] == 4 and report["runs"]["A"]["gate_crossings"] == 1
    assert report["runs"]["C"]["applied"] == 1 and report["runs"]["C"]["nuisance_fraction"] == 1.0
    assert report["crash_speeds"]["A"] == {"crashes": 1, "peaks": {"900500": pytest.approx(1.5)},
                                           "overspeed": 1, "overspeed_share": 1.0}
    assert report["crash_speeds"]["C"]["crashes"] == 0 and report["crash_speeds"]["C"]["overspeed_share"] is None
    assert report["gate_vetoes"] == {"900500": {"a_crossings": [0], "c_applied_near": [2]}}
    plain = tmp_path / "plain.json"
    assert module.main(["--run", f"A={tmp_path / 'a'}", "--output", str(plain)]) == 0
    assert "gate_vetoes" not in json.loads(plain.read_text())


def test_true_clearance_exact_in_an_empty_room(monkeypatch):
    module = load("step_log_analysis")
    empty = np.zeros((0, 3))
    monkeypatch.setattr(module, "layout_episode", lambda layout_id: {
        "room": np.array([4.0, 3.0, 3.0]), "obstacle_centers": empty, "obstacle_halves": empty, "gates": empty})
    clearance = module.true_clearance(np.array([[0.0, 3.0 - 0.06 - 0.5, 1.5]]), 900_500)
    assert clearance[0] == pytest.approx(0.5 - 0.062)


def test_layout_episode_carries_the_layouts_own_boxes():
    module = load("step_log_analysis")
    layout = challenge_layout(900_500)
    episode = module.layout_episode("900500")
    assert len(layout["boxes"]) > 0 and episode["obstacle_centers"].shape == (len(layout["boxes"]), 3)
    np.testing.assert_array_equal(episode["obstacle_centers"], np.array([c for c, _ in layout["boxes"]]))
    np.testing.assert_array_equal(episode["obstacle_halves"], np.array([h for _, h in layout["boxes"]]))
    np.testing.assert_array_equal(episode["gates"], layout["gates"])
    np.testing.assert_array_equal(episode["room"], layout["room"])


def test_gate_window_reaches_back_before_the_crossing(monkeypatch):
    module = load("step_log_analysis")
    monkeypatch.setattr(module, "layout_episode", lambda layout_id: {"gates": np.array([[0.0, 0.0, 0.6]])})
    a_steps = [row(0, s, x=-1.25 + 0.1 * s) for s in range(26)]          # passes x = 0 in step 12
    c_steps = [row(0, s, applied=s in (1, 2, 22, 23)) for s in range(26)]
    result = module.cross_run_gate_vetoes(a_steps, c_steps, window=10)
    assert result[900500] == {"a_crossings": [12], "c_applied_near": [2, 22]}


def test_a_log_with_two_controllers_is_refused(monkeypatch):
    module = load("step_log_analysis")
    monkeypatch.setattr(module, "layout_episode", lambda layout_id: {"gates": np.zeros((0, 3))})
    steps = [dict(row(0, s), controller=name) for name in ("mpc", "mpc+veto") for s in range(3)]
    with pytest.raises(ValueError, match="controller"):
        module.summarise(steps)
    with pytest.raises(ValueError, match="controller"):
        module.crash_speeds(steps, {900500})
    assert module.summarise([dict(row(0, s), controller="mpc") for s in range(3)])["steps"] == 3


def test_crash_speeds_refuses_missing_and_repeated_crashed_layouts():
    module = load("step_log_analysis")
    steps = flown(0, 900500, [1.0, 1.0])
    with pytest.raises(ValueError, match="900501"):
        module.crash_speeds(steps, {900500, 900501})          # a crash with no logged steps
    with pytest.raises(ValueError, match="900500"):
        module.crash_speeds(steps + flown(1, 900500, [1.0]), {900500})
