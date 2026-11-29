import csv
import importlib.util
import inspect
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav import rule
from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.data import read_episodes
from dreamnav.env import DreamNavEnv, lidar_directions
from dreamnav.evaluate import Controller, evaluate, run_episode
from dreamnav.model import GRUWorldModel

SMALL = dict(horizon=2, candidates=4, elites=2, iterations=1)
SENTINEL = np.full(4, .5, dtype=np.float32)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def world(tmp_path):
    torch.manual_seed(0)
    checkpoint = tmp_path / "world.pt"
    torch.save({"model": GRUWorldModel().state_dict(), "env_config": asdict(EnvConfig()),
                "train_transitions": 0}, checkpoint)
    return checkpoint


def observation(nearest=5.0, speed=0.0):
    # Level attitude; ray 0 reads `nearest`, the others 5 m; flying along ray 0 at `speed` m/s.
    obs = np.zeros(44, dtype=np.float32)
    obs[:32] = 5.0
    obs[0] = nearest
    obs[32:35] = speed * lidar_directions()[0]
    return obs


def spied(tmp_path, name="mpc+rule", **arguments):
    controller = Controller(name, EnvConfig(), world(tmp_path), MPCConfig(**SMALL), **arguments)
    calls = []

    def act(obs):
        calls.append(obs)
        return SENTINEL

    controller.planner.act = act
    return controller, calls


def csv_rows(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def test_the_rule_is_a_verbatim_copy_of_the_frozen_script():
    lead_time = load_script("lead_time")
    assert inspect.getsource(rule.predicted_clearance) == inspect.getsource(lead_time.predicted_clearance)
    rng = np.random.default_rng(0)
    for _ in range(100):
        obs = rng.normal(size=44)
        obs[:32] = rng.uniform(0.09, 5.0, size=32)
        validity = rng.random(32) < 0.8
        validity[int(rng.integers(32))] = True
        for lead in (1, 3, 5, 10):
            assert rule.predicted_clearance(obs, validity, lead) == lead_time.predicted_clearance(obs, validity, lead)


def test_the_planner_flies_while_the_predicted_clearance_is_large(tmp_path):
    controller, calls = spied(tmp_path, rule_lead=3, rule_clearance=0.063)
    assert controller.rule == (3, 0.063) and controller.rule_hovers == 0
    action = controller.act(observation())
    assert action is SENTINEL and len(calls) == 1 and controller.rule_hovers == 0


def test_the_rule_hovers_without_asking_the_planner(tmp_path):
    controller, calls = spied(tmp_path, rule_lead=3, rule_clearance=0.063)
    controller.planner.mean.fill_(1.0)
    controller.planner.last_predictions = "stale"
    action = controller.act(observation(nearest=0.2, speed=0.8))       # 0.2 - 0.8 * 0.3 = -0.04
    assert action.dtype == np.float32 and np.array_equal(action, np.zeros(4))
    assert calls == [] and controller.rule_hovers == 1
    assert float(controller.planner.mean.abs().sum()) == 0 and controller.planner.last_predictions is None
    assert controller.planner.fallbacks == 0                           # a rule hover is not a planner fallback
    controller.act(observation(nearest=0.2, speed=0.8))
    assert controller.rule_hovers == 2
    controller.reset()
    assert controller.rule_hovers == 0


def test_the_rule_hovers_after_the_planner_has_flown(tmp_path):
    # The planner plans under inference mode, so its warm start is an inference tensor by then.
    controller = Controller("mpc+rule", EnvConfig(), world(tmp_path), MPCConfig(**SMALL), rule_lead=3, rule_clearance=0.063)
    controller.reset()
    controller.act(observation())
    assert controller.planner.mean.is_inference()
    with torch.inference_mode():
        controller.planner.mean.fill_(1.0)
    action = controller.act(observation(nearest=0.2, speed=0.8))
    assert np.array_equal(action, np.zeros(4)) and controller.rule_hovers == 1
    assert float(controller.planner.mean.abs().sum()) == 0
    controller.act(observation())                                      # and the planner flies again afterwards


def test_the_comparison_is_strict_and_uses_the_given_level(tmp_path):
    standing = observation(nearest=0.25)                               # clearance exactly 0.25 at any lead
    exact = rule.predicted_clearance(standing, np.ones(32, dtype=bool), 3)
    controller, calls = spied(tmp_path, rule_lead=3, rule_clearance=exact)
    assert controller.act(standing) is SENTINEL and controller.rule_hovers == 0
    controller, calls = spied(tmp_path, rule_lead=3, rule_clearance=float(np.nextafter(exact, 1.0)))
    assert np.array_equal(controller.act(standing), np.zeros(4)) and controller.rule_hovers == 1 and calls == []


def test_the_lead_is_the_given_one(tmp_path):
    closing = observation(nearest=0.2, speed=0.3)                      # lead 3: 0.11; lead 5: 0.05
    controller, calls = spied(tmp_path, rule_lead=3, rule_clearance=0.063)
    assert controller.act(closing) is SENTINEL and controller.rule_hovers == 0
    controller, calls = spied(tmp_path, rule_lead=5, rule_clearance=0.063)
    assert np.array_equal(controller.act(closing), np.zeros(4)) and controller.rule_hovers == 1


def test_a_non_finite_observation_goes_to_the_planner(tmp_path):
    controller, calls = spied(tmp_path, rule_lead=3, rule_clearance=10.0)
    for bad in (np.nan, np.inf):
        obs = observation(nearest=0.2, speed=0.8)
        obs[40] = bad
        assert controller.act(obs) is SENTINEL
    assert len(calls) == 2 and controller.rule_hovers == 0


def test_plain_mpc_has_no_rule(tmp_path):
    controller, calls = spied(tmp_path, name="mpc", rule_lead=3, rule_clearance=10.0)
    assert controller.rule is None
    assert controller.act(observation(nearest=0.2, speed=0.8)) is SENTINEL
    assert len(calls) == 1 and controller.rule_hovers == 0
    assert "rule" not in controller.mpc_planner
    assert Controller("hover", EnvConfig()).rule is None and Controller("hover", EnvConfig()).rule_hovers == 0


def test_rule_arguments_are_checked(tmp_path):
    checkpoint = world(tmp_path)
    for arguments in ({}, {"rule_lead": 3}, {"rule_clearance": 0.063}):
        with pytest.raises(ValueError, match="--rule-lead and --rule-clearance"):
            Controller("mpc+rule", EnvConfig(), checkpoint, MPCConfig(**SMALL), **arguments)
    with pytest.raises(ValueError, match="rule_lead must be positive"):
        Controller("mpc+rule", EnvConfig(), checkpoint, MPCConfig(**SMALL), rule_lead=0, rule_clearance=0.063)
    with pytest.raises(ValueError, match="MPC requires"):
        Controller("mpc+rule", EnvConfig(), None, MPCConfig(**SMALL), rule_lead=3, rule_clearance=0.063)
    controller = Controller("mpc+rule", EnvConfig(), checkpoint, MPCConfig(**SMALL), rule_lead=3, rule_clearance=0.063)
    assert controller.planner is not None and controller.mpc_planner["members"] == [str(checkpoint)]
    assert controller.training_transitions == 0


def test_run_episode_reports_rule_hovers_last():
    class Stub:
        name, planner, training_transitions, rule_hovers = "hover", None, None, 7

        def reset(self):
            pass

        def act(self, obs):
            return np.zeros(4, dtype=np.float32)

        def update(self, obs, action, info):
            pass

    env = DreamNavEnv(EnvConfig(max_steps=3))
    try:
        row, _ = run_episode(env, Stub(), 1_950_000)
        assert list(row)[-3:] == ["training_transitions", "rule_hovers", "vetoed_steps"] and row["rule_hovers"] == 7
    finally:
        env.close()


def test_run_episode_accepts_a_controller_without_the_counter():
    class Bare:
        name, planner, training_transitions = "hover", None, None

        def reset(self):
            pass

        def act(self, obs):
            return np.zeros(4, dtype=np.float32)

        def update(self, obs, action, info):
            pass

    env = DreamNavEnv(EnvConfig(max_steps=3))
    try:
        row, _ = run_episode(env, Bare(), 1_950_000)
    finally:
        env.close()
    assert row["rule_hovers"] == 0


def test_evaluate_flies_both_arms_on_the_same_courses(tmp_path):
    checkpoint = world(tmp_path)
    result = evaluate(EnvConfig(max_steps=12), tmp_path / "out", ["mpc", "mpc+rule"], world=checkpoint,
                      mpc_config=MPCConfig(**SMALL), episodes=2, split="val", layout_offset=950_020,
                      rule_lead=3, rule_clearance=10.0)                # 10 m: the rule fires at every step
    rows = csv_rows(tmp_path / "out/episodes.csv")
    assert [(row["controller"], int(row["layout_id"])) for row in rows] == [
        ("mpc", 1_950_020), ("mpc", 1_950_021), ("mpc+rule", 1_950_020), ("mpc+rule", 1_950_021)]
    assert list(rows[0])[-2:] == ["rule_hovers", "vetoed_steps"]
    assert [row["rule_hovers"] for row in rows] == ["0", "0", "12", "12"]
    assert [row["fallbacks"] for row in rows[2:]] == ["0", "0"] and [row["timeout"] for row in rows[2:]] == ["True", "True"]
    assert result["rule"] == {"lead": 3, "clearance": 10.0}
    assert json.loads((tmp_path / "out/summary.json").read_text())["rule"] == {"lead": 3, "clearance": 10.0}
    assert set(result["controllers"]) == {"mpc", "mpc+rule"}
    assert "rule" not in result["mpc_planner"] and result["mpc_planner"]["members"] == [str(checkpoint)]
    plain = evaluate(EnvConfig(max_steps=3), tmp_path / "plain", ["mpc", "hover"], world=checkpoint,
                     mpc_config=MPCConfig(**SMALL), episodes=1, split="val", layout_offset=950_020,
                     rule_lead=3, rule_clearance=10.0)
    assert plain["rule"] is None
    assert [row["rule_hovers"] for row in csv_rows(tmp_path / "plain/episodes.csv")] == ["0", "0"]
    with pytest.raises(ValueError, match="--rule-lead and --rule-clearance"):
        evaluate(EnvConfig(max_steps=3), tmp_path / "bad", ["mpc+rule"], world=checkpoint,
                 mpc_config=MPCConfig(**SMALL), episodes=1, split="val", layout_offset=950_020)


def test_rule_hover_episodes_are_logged_as_hover_actions(tmp_path):
    evaluate(EnvConfig(max_steps=6), tmp_path / "out", ["mpc+rule"], world=world(tmp_path),
             mpc_config=MPCConfig(**SMALL), episodes=1, split="val", layout_offset=950_020,
             log_episodes=tmp_path / "log", rule_lead=3, rule_clearance=10.0)
    episodes = read_episodes(tmp_path / "log/val")
    assert len(episodes) == 1 and str(episodes[0]["pilot"]) == "mpc+rule"
    assert episodes[0]["actions"].shape == (6, 4) and not episodes[0]["actions"].any()


def test_cli_takes_the_rule_options(tmp_path):
    base = [sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc+rule", "--max-steps", "5",
            "--episodes", "1", "--split", "val", "--layout-offset", "950020", "--horizon", "2", "--candidates", "4",
            "--elites", "2", "--iterations", "1", "--world", str(world(tmp_path))]
    done = subprocess.run(base + ["--rule-lead", "3", "--rule-clearance", "10", "--output", str(tmp_path / "out")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert csv_rows(tmp_path / "out/episodes.csv")[0]["rule_hovers"] == "5"
    assert json.loads((tmp_path / "out/summary.json").read_text())["rule"] == {"lead": 3, "clearance": 10.0}
    quiet = subprocess.run(base + ["--rule-lead", "3", "--rule-clearance", "-10", "--output", str(tmp_path / "quiet")],
                           capture_output=True, text=True)
    assert quiet.returncode == 0, quiet.stderr
    assert csv_rows(tmp_path / "quiet/episodes.csv")[0]["rule_hovers"] == "0"
    refused = subprocess.run(base + ["--output", str(tmp_path / "no")], capture_output=True, text=True)
    assert refused.returncode == 2 and "--rule-lead and --rule-clearance" in refused.stderr
