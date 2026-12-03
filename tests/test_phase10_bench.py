import importlib.util
import json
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
    for name, a, b, threshold in (("tf1", 1.5, -.2, .7), ("tf2", .5, .3, .6)):
        torch.save(base | {"model": TransformerWorldModel(**TINY).state_dict(), "architecture": "transformer",
                           "model_config": TINY, "collision_a": a, "collision_b": b, "risk_threshold": threshold},
                   tmp_path / f"{name}.pt")
    return tmp_path / "gru.pt", tmp_path / "tf1.pt", tmp_path / "tf2.pt"


def ensemble(tmp_path, members, threshold=.42):
    path = tmp_path / "ensemble.json"
    path.write_text(json.dumps({"members": [str(m) for m in members], "risk_threshold": threshold}))
    return path


def recording(monkeypatch):
    seen = {"act": [], "observe": 0}
    act, observe = dreamnav.planner.CEMPlanner.act, dreamnav.planner.CEMPlanner.observe_transition

    def recording_act(self, observation):
        seen["act"].append((len(self.models), list(self.calibration), self.risk_threshold))
        return act(self, observation)

    def counting_observe(self, observation, action, goal_changed=False):
        seen["observe"] += 1
        return observe(self, observation, action, goal_changed)

    monkeypatch.setattr(dreamnav.planner.CEMPlanner, "act", recording_act)
    monkeypatch.setattr(dreamnav.planner.CEMPlanner, "observe_transition", counting_observe)
    return seen


def test_bench_ensemble_plans_once_over_every_member(tmp_path, monkeypatch):
    module = load("bench_planner")
    _, tf1, tf2 = worlds(tmp_path)
    config = ensemble(tmp_path, [tf1, tf2])
    seen = recording(monkeypatch)
    torch.set_num_threads(2)                                     # bench_ensemble must set it back to 1 itself
    result = module.bench_ensemble([tf1, tf2], config, warmup=2, steps=3)
    assert seen["act"] == [(2, [(1.5, -.2), (.5, .3)], .42)] * 3
    assert seen["observe"] == 5
    assert module.ENSEMBLE_KEYS == module.KEYS + ("members", "ensemble_config", "risk_threshold")
    assert tuple(result) == module.ENSEMBLE_KEYS
    assert result["world"] == str(config) and result["ensemble_config"] == str(config)
    assert result["members"] == [str(tf1), str(tf2)] and result["risk_threshold"] == .42
    assert result["architecture"] == "transformer" and result["warmup"] == 2 and result["steps"] == 3
    assert result["parameters"] == 2 * sum(p.numel() for p in TransformerWorldModel(**TINY).parameters())
    assert result["deadline_ms"] == 100.0 and 0 < result["mean_ms"] <= result["max_ms"]
    assert result["p95_ms"] <= result["max_ms"]
    assert result["mean_ms"] == pytest.approx(result["act_mean_ms"] + result["observe_mean_ms"])
    assert torch.get_num_threads() == 1


def test_bench_ensemble_names_a_mixed_architecture(tmp_path):
    module = load("bench_planner")
    gru, tf1, _ = worlds(tmp_path)
    result = module.bench_ensemble([gru, tf1], ensemble(tmp_path, [gru, tf1]), warmup=1, steps=1)
    assert result["architecture"] == "mixed"
    assert result["parameters"] == (sum(p.numel() for p in GRUWorldModel().parameters())
                                    + sum(p.numel() for p in TransformerWorldModel(**TINY).parameters()))


def test_bench_ensemble_refuses_one_member_and_a_member_count_mismatch(tmp_path):
    module = load("bench_planner")
    _, tf1, tf2 = worlds(tmp_path)
    with pytest.raises(ValueError, match="at least 2"):
        module.bench_ensemble([tf1], ensemble(tmp_path, [tf1]), warmup=1, steps=1)
    with pytest.raises(ValueError, match="lists 3 members but 2 worlds"):
        module.bench_ensemble([tf1, tf2], ensemble(tmp_path, [tf1, tf2, tf1]), warmup=1, steps=1)


def test_bench_ensemble_refuses_worlds_that_are_not_the_config_members(tmp_path):
    module = load("bench_planner")
    gru, tf1, tf2 = worlds(tmp_path)
    with pytest.raises(ValueError, match="differ"):
        module.bench_ensemble([tf1, tf2], ensemble(tmp_path, [tf2, tf1]), warmup=1, steps=1)
    with pytest.raises(ValueError, match="differ"):
        module.bench_ensemble([tf1, tf2], ensemble(tmp_path, [gru, tf2]), warmup=1, steps=1)
    missing = tmp_path / "missing.pt"                            # checked before any checkpoint is loaded
    with pytest.raises(ValueError, match="differ"):
        module.bench_ensemble([tf1, missing], ensemble(tmp_path, [missing, tf1]), warmup=1, steps=1)


def recording_seed(monkeypatch):
    seeds = []
    init = dreamnav.planner.CEMPlanner.__init__

    def seed_recording_init(self, model, env_config, config=None, seed=0, **kwargs):
        seeds.append(seed)
        return init(self, model, env_config, config, seed, **kwargs)

    monkeypatch.setattr(dreamnav.planner.CEMPlanner, "__init__", seed_recording_init)
    return seeds


def test_bench_ensemble_forwards_the_seed(tmp_path, monkeypatch):
    module = load("bench_planner")
    _, tf1, tf2 = worlds(tmp_path)
    config = ensemble(tmp_path, [tf1, tf2])
    seeds = recording_seed(monkeypatch)
    module.bench_ensemble([tf1, tf2], config, warmup=1, steps=1, seed=7)
    assert seeds == [7]
    assert module.main(["--world", str(tf1), str(tf2), "--ensemble-config", str(config), "--warmup", "1",
                        "--steps", "1", "--seed", "7", "--output", str(tmp_path / "bench.json")]) == 0
    assert seeds == [7, 7]


def test_main_with_an_ensemble_config_writes_one_row(tmp_path, capsys):
    module = load("bench_planner")
    _, tf1, tf2 = worlds(tmp_path)
    config = ensemble(tmp_path, [tf1, tf2])
    assert module.main(["--world", str(tf1), str(tf2), "--ensemble-config", str(config), "--warmup", "1",
                        "--steps", "2", "--output", str(tmp_path / "bench.json")]) == 0
    saved = json.loads((tmp_path / "bench.json").read_text())
    assert len(saved) == 1 and tuple(saved[0]) == module.ENSEMBLE_KEYS
    assert saved[0]["members"] == [str(tf1), str(tf2)] and (saved[0]["warmup"], saved[0]["steps"]) == (1, 2)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith(f"{config}: ensemble of 2 transformer mean")


def test_main_refuses_an_ensemble_config_with_one_world(tmp_path):
    module = load("bench_planner")
    _, tf1, _ = worlds(tmp_path)
    with pytest.raises(SystemExit) as raised:
        module.main(["--world", str(tf1), "--ensemble-config", str(ensemble(tmp_path, [tf1])),
                     "--output", str(tmp_path / "bench.json")])
    assert raised.value.code != 0
    assert not (tmp_path / "bench.json").exists()


def test_main_without_the_flag_keeps_one_plain_row_per_world(tmp_path):
    module = load("bench_planner")
    gru, tf1, tf2 = worlds(tmp_path)
    assert module.main(["--world", str(gru), str(tf1), str(tf2), "--warmup", "1", "--steps", "1",
                        "--output", str(tmp_path / "bench.json")]) == 0
    saved = json.loads((tmp_path / "bench.json").read_text())
    assert [tuple(row) for row in saved] == [module.KEYS] * 3
    assert [row["world"] for row in saved] == [str(gru), str(tf1), str(tf2)]
