import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.evaluate import evaluate_world
from dreamnav.model import GRUWorldModel, TransformerWorldModel, load_world_model
from dreamnav.planner import CEMPlanner


def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).parent
ref = load_path("reference_transformer", HERE / "reference_transformer.py")
TINY = dict(d_model=16, layers=2, heads=2, feedforward=32, context=8)
SMALL = dict(horizon=4, candidates=16, elites=4, iterations=2)


def make(seed=0):
    torch.manual_seed(seed)
    model = TransformerWorldModel(mean=np.linspace(-.5, .5, 44), std=np.linspace(.5, 2., 44), lead_steps=5, **TINY)
    with torch.no_grad():
        model.delta.weight.normal_(std=.3)
        model.collision.weight.mul_(8)
        model.lead.weight.mul_(8)
    return model.eval()


def save(path, model, **extra):
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_layout_ids": [0],
                "val_layout_ids": [1_000_000], "lead_steps": 5} | extra, path)
    return path


def history(steps=12, seed=7):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(steps, 44)).astype(np.float32),
            rng.uniform(-1, 1, (steps, 4)).astype(np.float32))


def test_loader_dispatches_on_architecture(tmp_path):
    model = make()
    loaded, checkpoint = load_world_model(save(tmp_path / "tf.pt", model, architecture="transformer",
                                               model_config=TINY))
    assert isinstance(loaded, TransformerWorldModel) and not loaded.training
    assert loaded.model_config == TINY and loaded.lead_steps == 5 and checkpoint["architecture"] == "transformer"
    assert all(torch.equal(value, loaded.state_dict()[key]) for key, value in model.state_dict().items())
    torch.manual_seed(0)
    gru = GRUWorldModel(lead_steps=5)
    assert isinstance(load_world_model(save(tmp_path / "old.pt", gru))[0], GRUWorldModel)          # no key
    assert isinstance(load_world_model(save(tmp_path / "gru.pt", gru, architecture="gru"))[0], GRUWorldModel)
    with pytest.raises(ValueError, match="architecture"):
        load_world_model(save(tmp_path / "bad.pt", gru, architecture="lstm"))
    with pytest.raises(ValueError, match="model_config"):
        load_world_model(save(tmp_path / "bare.pt", model, architecture="transformer"))


@pytest.mark.parametrize("horizon", [2, 4])
def test_planner_rollouts_use_the_trimmed_window_for_the_horizon_they_are_given(horizon):
    model = make()
    planner = CEMPlanner(model, EnvConfig(), MPCConfig(**SMALL), seed=0)
    past_obs, past_act = history()
    for obs, act in zip(past_obs, past_act):
        planner.observe_transition(obs, act)
    n = 6
    generator = torch.Generator().manual_seed(3)
    current = torch.randn(44, generator=generator)
    actions = torch.rand(n, horizon, 4, generator=generator) * 2 - 1
    _, predictions, _ = planner._rollout(current, actions)
    assert predictions.shape == (n, horizon, 44)
    keep = 8 - horizon
    kept_obs = torch.as_tensor(past_obs[12 - keep:])[None].expand(n, -1, -1)
    kept_act = torch.as_tensor(past_act[12 - keep:])[None].expand(n, -1, -1)
    with torch.inference_mode():
        fed = [current[None].expand(n, -1)]
        for j in range(horizon):
            want = ref.reference_outputs(model, torch.cat([kept_obs, torch.stack(fed, 1)], 1),
                                         torch.cat([kept_act, actions[:, :j + 1]], 1))[0]
            assert torch.allclose(predictions[:, j], want, atol=1e-5, rtol=1e-5)
            fed.append(predictions[:, j])


def test_planning_leaves_the_real_history_alone_and_goal_changes_reset_it():
    model = make()
    planner = CEMPlanner(model, EnvConfig(), MPCConfig(**SMALL), seed=0)
    past_obs, past_act = history()
    for obs, act in zip(past_obs, past_act):
        action = planner.act(obs)
        assert action.shape == (4,) and np.isfinite(action).all()
        planner.observe_transition(obs, act)
    generator = torch.Generator().manual_seed(3)
    current = torch.randn(44, generator=generator)
    actions = torch.rand(16, 4, 4, generator=generator) * 2 - 1
    first = planner._rollout(current, actions)
    second = planner._rollout(current, actions)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    with torch.inference_mode():
        fresh = None
        for obs, act in zip(past_obs, past_act):
            _, _, fresh = model.step(torch.as_tensor(obs)[None], torch.as_tensor(act)[None], fresh)
        probe = torch.as_tensor(past_act[0])[None]
        assert torch.equal(model.step(current[None], probe, planner.hidden)[0],
                           model.step(current[None], probe, fresh)[0])
    planner.observe_transition(past_obs[0], past_act[0], goal_changed=True)
    assert planner.hidden is None and planner.hiddens == [None]
    assert np.isfinite(planner.act(past_obs[0])).all()


def test_the_planner_asks_the_model_to_expand_its_state(monkeypatch):
    torch.manual_seed(0)
    model = GRUWorldModel()
    original, calls = model.expand_hidden, []

    def spy(hidden, n, steps):
        calls.append((hidden is None, n, steps))
        return original(hidden, n, steps)

    monkeypatch.setattr(model, "expand_hidden", spy)
    planner = CEMPlanner(model, EnvConfig(), MPCConfig(**SMALL), seed=0)
    past_obs, past_act = history(2)
    planner.act(past_obs[0])
    planner.observe_transition(past_obs[0], past_act[0])
    planner.act(past_obs[1])
    assert calls == [(True, 16, 4)] * 2 + [(False, 16, 4)] * 2


def test_open_loop_evaluation_and_lead_time_run_with_a_transformer(tmp_path):
    eval_world_tests = load_path("eval_world_tests", HERE / "test_eval_world.py")
    world = save(tmp_path / "tf.pt", make(), architecture="transformer", model_config=TINY)
    data = eval_world_tests.write_data(tmp_path / "data")
    evaluate_world(world, data, tmp_path / "out")
    assert isinstance(json.loads((tmp_path / "out" / "forecast.json").read_text()), dict)
    lead_time = load_path("lead_time", HERE.parent / "scripts" / "lead_time.py")
    past_obs, past_act = history(40)
    episode = {"observations": past_obs, "actions": past_act, "goal_changed": np.zeros(40, dtype=bool)}
    lead_time.model_scores(load_world_model(world)[0], episode, [20, 30], 5)
