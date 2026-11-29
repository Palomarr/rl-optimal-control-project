import csv
import time
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.env import DreamNavEnv
from dreamnav.evaluate import STEP_COLUMNS, Controller, evaluate, run_episode, step_row
from dreamnav.layouts import challenge_layout
from dreamnav.model import GRUWorldModel

SMALL = dict(horizon=2, candidates=4, elites=2, iterations=1)
FORWARD = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
TABLE = {"forward": [[0.4, 0.05], [0.8, 0.15]], "sideways": [[0.4, 0.06], [0.8, 0.14]], "diagonal": [[1.0, 0.16]]}


def world(tmp_path, lead_steps=None, **extra):
    torch.manual_seed(0)
    checkpoint = tmp_path / "world.pt"
    torch.save({"model": GRUWorldModel(lead_steps=lead_steps).state_dict(), "env_config": asdict(EnvConfig()),
                "train_transitions": 0, "lead_steps": lead_steps, **extra}, checkpoint)
    return checkpoint


def table(tmp_path):
    path = tmp_path / "stop.json"
    path.write_text(json.dumps(TABLE))
    return path


def wall_obs():
    obs = np.zeros(44, dtype=np.float32)
    obs[:32] = 5.0
    obs[[0, 8, 16, 24]] = 0.2
    return obs


def spied(controller, action=FORWARD, alarm=None):
    def act(obs):
        if alarm is not None:
            controller.planner.last_lead_alarm = alarm
        return action.copy()
    controller.planner.act = act
    return controller


def test_veto_arms_need_a_stop_table(tmp_path):
    with pytest.raises(ValueError, match="--stop-table"):
        Controller("mpc+veto", EnvConfig(), world(tmp_path), MPCConfig(**SMALL))
    with pytest.raises(ValueError, match="RouteSubgoalController"):
        Controller("mpc+subgoal", EnvConfig(), world(tmp_path), MPCConfig(**SMALL))
    with pytest.raises(ValueError, match="Unknown controller"):
        Controller("mpc+bogus", EnvConfig(), world(tmp_path), MPCConfig(**SMALL))


def test_veto_arm_applies_and_counts(tmp_path):
    controller = spied(Controller("mpc+veto", EnvConfig(), world(tmp_path), MPCConfig(**SMALL), stop_table=table(tmp_path)))
    controller.reset()
    action = controller.act(wall_obs())
    assert action == pytest.approx([0, 0, 0, 0], abs=1e-6)
    assert controller.last_record["raw_action"].tolist() == FORWARD.tolist()
    assert controller.last_record["changed"] and controller.vetoed_steps == 1
    controller.reset()
    assert controller.vetoed_steps == 0 and controller.last_record is None


def test_plain_mpc_records_shadow_veto_without_applying(tmp_path):
    controller = spied(Controller("mpc", EnvConfig(), world(tmp_path), MPCConfig(**SMALL), stop_table=table(tmp_path)))
    controller.reset()
    assert controller.act(wall_obs()).tolist() == FORWARD.tolist()
    assert controller.last_record["changed"] and controller.last_record["firing"] == 4
    assert controller.vetoed_steps == 0
    bare = spied(Controller("mpc", EnvConfig(), world(tmp_path), MPCConfig(**SMALL)))
    bare.reset()
    assert bare.act(wall_obs()).tolist() == FORWARD.tolist()
    assert bare.last_record["firing"] == -1 and not bare.last_record["changed"]


def test_lead_veto_arm_needs_threshold_and_lead_keys(tmp_path):
    with pytest.raises(ValueError, match="--lead-threshold"):
        Controller("mpc+lead-veto", EnvConfig(), world(tmp_path, 5, lead_a=1.0, lead_b=0.0), MPCConfig(**SMALL),
                   stop_table=table(tmp_path))
    with pytest.raises(ValueError, match="calibrate --lead"):
        Controller("mpc+lead-veto", EnvConfig(), world(tmp_path, 5), MPCConfig(**SMALL),
                   stop_table=table(tmp_path), lead_threshold=0.5)


def test_step_row_separates_applied_from_shadow(tmp_path):
    shadow = spied(Controller("mpc", EnvConfig(), world(tmp_path), MPCConfig(**SMALL), stop_table=table(tmp_path)))
    shadow.reset()
    shadow.act(wall_obs())
    row = step_row(shadow, 0, 900_500, 0, wall_obs(), np.array([1.0, 2.0, 3.0]))
    assert row["changed"] and not row["applied"]
    assert [row["raw_a0"], row["a0"]] == [1.0, 1.0] and [row["x"], row["y"], row["z"]] == [1.0, 2.0, 3.0]
    assert row["min_range"] == pytest.approx(0.2) and list(row) == STEP_COLUMNS
    applied = spied(Controller("mpc+veto", EnvConfig(), world(tmp_path), MPCConfig(**SMALL), stop_table=table(tmp_path)))
    applied.reset()
    applied.act(wall_obs())
    row = step_row(applied, 0, 900_500, 0, wall_obs(), np.zeros(3))
    assert row["changed"] and row["applied"] and row["a0"] == pytest.approx(0.0, abs=1e-6)


def test_rule_hover_replaces_the_record(tmp_path):
    controller = spied(Controller("mpc+rule", EnvConfig(), world(tmp_path), MPCConfig(**SMALL),
                                  rule_lead=3, rule_clearance=0.3, stop_table=table(tmp_path)))
    controller.reset()
    far = wall_obs()
    far[:32] = 5.0
    controller.act(far)
    assert controller.last_record["action"].tolist() == FORWARD.tolist()
    near = wall_obs()
    near[0] = 0.1
    assert controller.act(near).tolist() == [0.0, 0.0, 0.0, 0.0]
    assert controller.last_record["action"].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert controller.last_record["raw_action"].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert not controller.last_record["applied"]


class OrderStub:
    name, planner, training_transitions, last_record = "guided", None, None, None

    def __init__(self):
        self.calls = []

    def reset(self):
        pass

    def set_context(self, env, info):
        self.calls.append(("set_context", info["waypoints_reached"], env.goal_index))

    def act(self, obs):
        self.calls.append(("act",))
        return np.zeros(4, dtype=np.float32)

    def update(self, obs, action, info):
        pass


def test_set_context_runs_before_act_every_step():
    env = DreamNavEnv(EnvConfig(scenario="challenge", max_steps=3))
    stub = OrderStub()
    try:
        run_episode(env, stub, 900_500)
    finally:
        env.close()
    assert [call[0] for call in stub.calls] == ["set_context", "act"] * 3
    assert all(call[1] == call[2] for call in stub.calls if call[0] == "set_context")


def test_step_log_rows_and_new_columns(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=3)
    controller = Controller("mpc", config, world(tmp_path), MPCConfig(**SMALL), stop_table=table(tmp_path))
    env = DreamNavEnv(config)
    rows = []
    try:
        row, _ = run_episode(env, controller, 900_500, step_rows=rows, episode=7)
        assert env.controller_label == "Learned GRU + MPC"
    finally:
        env.close()
    assert row["vetoed_steps"] == 0
    assert len(rows) == 3 and list(rows[0]) == STEP_COLUMNS
    assert [r["step"] for r in rows] == [0, 1, 2] and {r["episode"] for r in rows} == {7}
    assert np.isnan(rows[0]["subgoal_x"]) and rows[0]["layout_id"] == 900_500
    start = challenge_layout(900_500)["start"]
    assert [rows[0]["x"], rows[0]["y"], rows[0]["z"]] == pytest.approx(start.tolist(), abs=1e-3)


def test_evaluate_summary_and_steps_csv(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=3)
    checkpoint = world(tmp_path)
    with pytest.raises(ValueError, match="step_log needs stop_table"):
        evaluate(config, tmp_path / "x", ["mpc"], checkpoint, mpc_config=MPCConfig(**SMALL), episodes=1,
                 split="train", layout_offset=900_500, step_log=True)
    result = evaluate(config, tmp_path / "out", ["mpc+veto"], checkpoint, mpc_config=MPCConfig(**SMALL),
                      episodes=1, split="train", layout_offset=900_500, stop_table=table(tmp_path), step_log=True)
    assert result["arm"] == "mpc+veto" and result["privileged"] == [] and result["lead"] is None
    assert set(result["checkpoint_sha256"]) == {str(checkpoint)}
    assert result["veto"]["margin"] == 0.057 and len(result["veto"]["stop_table_sha256"]) == 64
    with (tmp_path / "out" / "steps.csv").open() as stream:
        assert next(csv.reader(stream)) == STEP_COLUMNS


def test_lead_gate_applies_at_threshold_and_never_on_nan(tmp_path):
    controller = Controller("mpc+veto", EnvConfig(), world(tmp_path), MPCConfig(**SMALL), stop_table=table(tmp_path))
    controller.name, controller.lead_threshold = "mpc+lead-veto", 0.5
    for alarm, applied in [(0.5, True), (0.4, False), (float("nan"), False)]:
        spied(controller, alarm=alarm).reset()
        action = controller.act(wall_obs())
        assert controller.last_record["applied"] is applied and controller.last_record["changed"]
        assert action == pytest.approx([0.0, 0.0, 0.0, 0.0] if applied else FORWARD.tolist(), abs=1e-6)


class SlowContextStub(OrderStub):
    def set_context(self, env, info):
        time.sleep(0.05)


def test_set_context_is_inside_the_latency_window():
    env = DreamNavEnv(EnvConfig(scenario="challenge", max_steps=2))
    try:
        row, _ = run_episode(env, SlowContextStub(), 900_500)
    finally:
        env.close()
    assert row["latency_mean_ms"] >= 45


def test_step_rows_hold_the_position_before_each_step(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=3)
    controller = spied(Controller("mpc", config, world(tmp_path), MPCConfig(**SMALL), stop_table=table(tmp_path)))
    env = DreamNavEnv(config)
    rows = []
    try:
        _, path = run_episode(env, controller, 900_500, step_rows=rows)
    finally:
        env.close()
    assert not np.allclose(path[1], path[0])
    assert np.allclose([[r["x"], r["y"], r["z"]] for r in rows], path[:3], rtol=0, atol=1e-9)


def test_summary_privileged_comes_from_the_controller(tmp_path, monkeypatch):
    import dreamnav.evaluate as evaluate_module

    class Privileged(Controller):
        privileged = ("route",)

    monkeypatch.setattr(evaluate_module, "Controller", Privileged)
    result = evaluate(EnvConfig(scenario="challenge", max_steps=2), tmp_path / "out", ["mpc"], world(tmp_path),
                      mpc_config=MPCConfig(**SMALL), episodes=1, split="train", layout_offset=900_500)
    assert result["privileged"] == ["route"]
