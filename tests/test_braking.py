import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

import dreamnav.env as env_module


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


braking = load("braking")
DIAGONAL = 0.8 * math.sqrt(2)                                        # the largest diagonal speed, m/s


def line(*xs):
    return np.array([[x, 0.0, 1.0] for x in xs])


def test_typical_speed_literal():
    first = line(0, .1, .3, .6, 1.0, 1.5, 2.1)                       # speeds 1..6
    second = np.array([[0, 0, 0], [0, .7, 0], [0, .7, .8], [.9, .7, .8], [.9, 1.7, .8], [.9, 1.7, 1.9]])   # 7..11
    assert braking.typical_speed([first, second]) == pytest.approx(10.0)
    assert braking.typical_speed([first]) == pytest.approx(5.5)
    assert braking.typical_speed([first], hz=20) == pytest.approx(11.0)
    third = np.array([[0, 0, 0], [0, 0, 1.2], [0, 0, 2.5], [0, 0, 3.9]])     # vertical: 12, 13, 14
    assert braking.typical_speed([first, third]) == pytest.approx(13.2)      # pooled, all three axes
    assert braking.typical_speed([first, second[:2]]) == pytest.approx(6.4)  # not the mean of 5.5 and 7


def test_steady_step_literal():
    ramp = [0.1 * i for i in range(0, 8)]                            # 8 steps, 0.0 … 0.7
    assert braking.steady_step(ramp + [0.8] * 5) == 13               # five equal speeds end at step 13
    assert braking.steady_step(ramp + [0.8] * 4) is None
    assert braking.steady_step([0.5] * 9) is None and braking.steady_step([0.5] * 10) == 10
    assert braking.steady_step(ramp + [0.80, 0.805, 0.809, 0.80, 0.80]) == 13
    assert braking.steady_step(ramp + [0.80, 0.81, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80]) == 15   # 0.01 is not < 0.01
    # 0.01 - 0 is exactly 0.01 in floating point (0.81 - 0.80 is not): the window ending at step 10 is not steady.
    assert braking.steady_step([0.5] * 5 + [0.01, 0, 0, 0, 0, 0]) == 11
    assert braking.steady_step([0.5] * 10 + [0.9] * 3) == 10         # the first steady step, not the latest window


def test_braking_count_and_gated_lead_literal():
    assert braking.braking_count(line(0, .3, .5, .6, .65, .68, .69, .69, .69)) == 4
    assert braking.braking_count(line(0, .3, .5, .6, .64, .68, .69, .69)) == 4       # 0.05 away counts
    assert braking.braking_count(line(0, .3, .5, .6, .65, .68, .69), tolerance=0.1) == 3
    assert braking.braking_count(line(1, 1, 1)) == 0
    sideways = np.array([[0, y, 1.0] for y in (0, .3, .5, .6, .65, .69, .69)])
    assert braking.braking_count(sideways) == 4
    # dyadic values: 1.0 - 0.875 is exactly 0.125, so "<=" and "<" differ.
    assert braking.braking_count(line(0, .5, .75, .875, 1.0), tolerance=0.125) == 3
    # the rest position is the LAST entry, not the one before it.
    assert braking.braking_count(line(0, .5, .75, .875, 1.0, 1.0625), tolerance=0.125) == 4
    # the first step inside the tolerance counts, even if the drone leaves it again (overshoot).
    assert braking.braking_count(line(0, 1.0, 1.25, 1.0), tolerance=0.125) == 1
    table = {0: 3, 2: 3, 3: 5, 4: 5, 5: 10, 9: 10, 10: None, 15: None}
    for count, gated in table.items():
        assert braking.gated_lead(count) == {"B": count, "required_lead": count + 1, "gated_lead": gated}


@pytest.mark.parametrize("direction", ["forward", "sideways", "diagonal"])
def test_measure_in_the_simulator(direction):
    result = braking.measure(direction, 0.5)
    assert set(result) == {"direction", "commanded_speed", "steady_speed", "steps_to_steady", "braking_count",
                           "stopping_distance_m"}
    assert result["direction"] == direction and result["commanded_speed"] == 0.5
    assert 10 <= result["steps_to_steady"] <= 40
    assert abs(result["steady_speed"] - 0.5) < 0.05                  # the commanded speed is reached
    assert type(result["braking_count"]) is int and 0 <= result["braking_count"] <= 40
    assert 0.01 < result["stopping_distance_m"] < 2.0
    assert braking.measure(direction, 0.5) == result                 # deterministic


def test_measure_refuses_a_speed_above_the_axis_limit():
    for direction, speed in (("forward", 0.9), ("sideways", 0.9), ("diagonal", 1.2)):
        with pytest.raises(ValueError, match="max_speed"):
            braking.measure(direction, speed)
    assert braking.measure("forward", 0.8)["commanded_speed"] == 0.8             # the limit itself is allowed
    top = braking.measure("diagonal", DIAGONAL)                                  # above 0.8: both axes at full command
    assert top["commanded_speed"] == DIAGONAL and abs(top["steady_speed"] - DIAGONAL) < 0.05


ACTIONS = [("forward", [0.625, 0, 0, 0]), ("sideways", [0, 0.625, 0, 0]),
           ("diagonal", [0.5 / DIAGONAL, 0.5 / DIAGONAL, 0, 0])]


@pytest.mark.parametrize("direction, expected", ACTIONS)
def test_measure_actions_and_numbers(direction, expected, monkeypatch):
    log = []
    real_step, real_reset = env_module.DreamNavEnv.step, env_module.DreamNavEnv.reset

    def step(self, action):
        out = real_step(self, action)
        log.append((np.array(action, dtype=float), out[4]["position"].copy()))
        return out

    def reset(self, *args, **kwargs):
        out = real_reset(self, *args, **kwargs)
        log.append((None, out[1]["position"].copy()))
        return out

    monkeypatch.setattr(env_module.DreamNavEnv, "step", step)
    monkeypatch.setattr(env_module.DreamNavEnv, "reset", reset)
    result = braking.measure(direction, 0.5)
    assert log[0][0] is None and all(a is not None for a, _ in log[1:])      # one reset, first
    actions = [a for a, _ in log[1:]]
    positions = np.array([p for _, p in log])
    k = result["steps_to_steady"]
    assert len(actions) > k and all(np.allclose(a, expected) for a in actions[:k])
    assert all(not a.any() for a in actions[k:])
    speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) * 10
    assert result["steady_speed"] == pytest.approx(speeds[k - 1])
    assert (speeds[-5:] < 0.01).all() and speeds[-6] >= 0.01                 # stops at the first 5 slow steps
    assert result["stopping_distance_m"] == pytest.approx(np.linalg.norm(positions[-1] - positions[k]))
    assert result["stopping_distance_m"] < speeds[k:].sum() / 10 - 1e-4      # a distance, not the path length
    assert result["braking_count"] == braking.braking_count(positions[k:])


def test_main_writes_the_report(tmp_path):
    directory = tmp_path / "set/train"
    directory.mkdir(parents=True)
    np.savez(directory / "episode-000000.npz", positions=line(*np.arange(0, 1.05, 0.05)))   # 0.5 m/s throughout
    assert braking.main(["--data", str(directory), "--output", str(tmp_path / "braking.json")]) == 0
    report = json.loads((tmp_path / "braking.json").read_text())
    assert set(report) == {"v90", "data", "forward", "sideways", "diagonal", "B", "required_lead", "gated_lead"}
    assert report["v90"] == pytest.approx(0.5) and report["data"] == [str(directory)]
    assert report["B"] == max(report[name]["braking_count"] for name in ("forward", "sideways", "diagonal"))
    assert report["required_lead"] == report["B"] + 1
    for name in ("forward", "sideways", "diagonal"):
        assert report[name] == pytest.approx(braking.measure(name, report["v90"]))


def fake_measure(calls, counts):
    def fake(direction, speed, *args, **kwargs):
        calls.append((direction, speed))
        return {"direction": direction, "commanded_speed": speed, "steady_speed": speed, "steps_to_steady": 12,
                "braking_count": counts[direction], "stopping_distance_m": 0.1}
    return fake


def test_main_pools_every_directory_and_takes_the_largest_count(tmp_path, monkeypatch):
    slow, fast = tmp_path / "slow/train", tmp_path / "fast/train"
    for directory, step in ((slow, 0.05), (fast, 0.07)):
        directory.mkdir(parents=True)
        np.savez(directory / "episode-000000.npz", positions=line(*(step * np.arange(21))))
    cases = [({"forward": 2, "sideways": 4, "diagonal": 1}, 5), ({"forward": 4, "sideways": 2, "diagonal": 3}, 5),
             ({"forward": 1, "sideways": 2, "diagonal": 5}, 10), ({"forward": 1, "sideways": 2, "diagonal": 1}, 3)]
    for index, (counts, gated) in enumerate(cases):
        calls = []
        monkeypatch.setattr(braking, "measure", fake_measure(calls, counts))
        out = tmp_path / f"braking{index}.json"
        assert braking.main(["--data", str(slow), str(fast), "--output", str(out)]) == 0
        report = json.loads(out.read_text())
        assert report["v90"] == pytest.approx(0.7) and report["data"] == [str(slow), str(fast)]
        assert len(calls) == 3 and dict(calls) == {name: pytest.approx(0.7) for name in ("forward", "sideways", "diagonal")}
        assert report["B"] == max(counts.values()) and report["gated_lead"] == gated
        assert [report[name]["braking_count"] for name in ("forward", "sideways", "diagonal")] == list(counts.values())


@pytest.mark.parametrize("step, diagonal", [(0.1, 1.0), (0.12, DIAGONAL)])
def test_main_caps_the_commanded_speeds_at_the_axis_limit(tmp_path, monkeypatch, step, diagonal):
    directory = tmp_path / "set/train"
    directory.mkdir(parents=True)
    np.savez(directory / "episode-000000.npz", positions=line(*(step * np.arange(21))))   # v90 = 10 * step, above 0.8
    calls = []
    monkeypatch.setattr(braking, "measure", fake_measure(calls, {"forward": 2, "sideways": 2, "diagonal": 2}))
    assert braking.main(["--data", str(directory), "--output", str(tmp_path / "braking.json")]) == 0
    report = json.loads((tmp_path / "braking.json").read_text())
    assert report["v90"] == pytest.approx(10 * step)                 # the report keeps the logged speed
    assert len(calls) == 3 and dict(calls) == {"forward": pytest.approx(0.8), "sideways": pytest.approx(0.8),
                                               "diagonal": pytest.approx(diagonal)}
    assert report["forward"]["commanded_speed"] == pytest.approx(0.8)
