import importlib.util
import json
import time
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

import dreamnav.planner
from dreamnav.config import EnvConfig
from dreamnav.model import GRUWorldModel, TransformerWorldModel

TINY = dict(d_model=16, layers=1, heads=2, feedforward=32, context=16)   # context must exceed MPCConfig().horizon (10)


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worlds(tmp_path):
    torch.manual_seed(0)
    base = {"env_config": asdict(EnvConfig()), "train_layout_ids": [0], "val_layout_ids": [1_000_000]}
    torch.save(base | {"model": GRUWorldModel().state_dict()}, tmp_path / "gru.pt")
    torch.save(base | {"model": TransformerWorldModel(**TINY).state_dict(), "architecture": "transformer",
                       "model_config": TINY, "collision_a": 1.5, "collision_b": -.2, "risk_threshold": .7},
               tmp_path / "tf.pt")
    return tmp_path / "gru.pt", tmp_path / "tf.pt"


def test_bench_counts_times_and_keys(tmp_path, monkeypatch):
    module = load("bench_planner")
    gru, tf = worlds(tmp_path)
    calls = {"act": 0, "observe": 0, "changed": 0, "threshold": None}
    act, observe = dreamnav.planner.CEMPlanner.act, dreamnav.planner.CEMPlanner.observe_transition

    def counted_act(self, observation):
        calls["act"] += 1
        calls["threshold"] = self.risk_threshold
        if calls["act"] in (3, 7):
            time.sleep(.11)                                     # two of ten steps miss the 100 ms deadline
        return act(self, observation)

    def counted_observe(self, observation, action, goal_changed=False):
        calls["observe"] += 1
        calls["changed"] += bool(goal_changed)
        return observe(self, observation, action, goal_changed)

    monkeypatch.setattr(dreamnav.planner.CEMPlanner, "act", counted_act)
    monkeypatch.setattr(dreamnav.planner.CEMPlanner, "observe_transition", counted_observe)
    torch.set_num_threads(2)                                    # bench must set it back to 1 itself
    result = module.bench(tf, warmup=3, steps=10)
    assert calls == {"act": 10, "observe": 13, "changed": 0, "threshold": .7}
    assert tuple(result) == module.KEYS and set(result) == set(module.KEYS)
    assert result["world"] == str(tf)
    assert result["architecture"] == "transformer" and result["warmup"] == 3 and result["steps"] == 10
    assert result["parameters"] == sum(p.numel() for p in TransformerWorldModel(**TINY).parameters())
    assert result["deadline_ms"] == 100.0 and 0 < result["mean_ms"] <= result["max_ms"]
    assert result["mean_ms"] + 20 < result["p95_ms"] <= result["max_ms"]   # p95 is not the mean
    assert result["act_mean_ms"] > result["observe_mean_ms"] > 0
    assert result["mean_ms"] == pytest.approx(result["act_mean_ms"] + result["observe_mean_ms"])
    assert result["over_deadline_fraction"] == pytest.approx(.2)
    assert torch.get_num_threads() == 1
    assert module.bench(gru, warmup=1, steps=2)["architecture"] == "gru"


def test_main_writes_one_record_per_world(tmp_path, capsys):
    module = load("bench_planner")
    gru, tf = worlds(tmp_path)
    assert module.main(["--world", str(gru), str(tf), "--warmup", "1", "--steps", "2",
                        "--output", str(tmp_path / "bench.json")]) == 0
    saved = json.loads((tmp_path / "bench.json").read_text())
    assert [row["architecture"] for row in saved] == ["gru", "transformer"]
    assert [row["world"] for row in saved] == [str(gru), str(tf)]
    assert len(capsys.readouterr().out.strip().splitlines()) == 2


def test_deadline_counts_the_whole_step_not_act_alone(tmp_path, monkeypatch):
    module = load("bench_planner")
    _, tf = worlds(tmp_path)
    calls = {"observe": 0}
    observe = dreamnav.planner.CEMPlanner.observe_transition

    def slow_observe(self, observation, action, goal_changed=False):
        calls["observe"] += 1
        if calls["observe"] == 4:                               # warm-up is calls 1-2: the second timed step
            time.sleep(.11)
        return observe(self, observation, action, goal_changed)

    monkeypatch.setattr(dreamnav.planner.CEMPlanner, "observe_transition", slow_observe)
    result = module.bench(tf, warmup=2, steps=5)
    assert result["over_deadline_fraction"] == pytest.approx(.2)
    assert result["max_ms"] > 100 and result["observe_mean_ms"] > 20


def test_bench_plans_with_the_checkpoint_calibration(tmp_path, monkeypatch):
    module = load("bench_planner")
    gru, tf = worlds(tmp_path)
    seen = []
    act = dreamnav.planner.CEMPlanner.act

    def recording_act(self, observation):
        seen.append(self.calibration)
        return act(self, observation)

    monkeypatch.setattr(dreamnav.planner.CEMPlanner, "act", recording_act)
    module.bench(tf, warmup=1, steps=1)
    module.bench(gru, warmup=1, steps=1)
    assert seen == [[(1.5, -.2)], [(1.0, 0.0)]]


def test_main_passes_warmup_and_steps(tmp_path):
    module = load("bench_planner")
    _, tf = worlds(tmp_path)
    assert module.main(["--world", str(tf), "--warmup", "2", "--steps", "3",
                        "--output", str(tmp_path / "bench.json")]) == 0
    saved = json.loads((tmp_path / "bench.json").read_text())
    assert [(row["warmup"], row["steps"]) for row in saved] == [(2, 3)]
