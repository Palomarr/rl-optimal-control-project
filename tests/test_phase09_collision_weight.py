import importlib.util
import inspect
import math
import sys
from pathlib import Path

import pytest
import torch

import dreamnav.cli
import dreamnav.evaluate
from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.evaluate import Controller
from dreamnav.planner import CEMPlanner

ROOT = Path(__file__).parents[1]
_s = importlib.util.spec_from_file_location("te9", ROOT / "tests/test_ensemble.py")
te = importlib.util.module_from_spec(_s)
_s.loader.exec_module(te)


def test_default_and_refusals():
    assert MPCConfig().collision_weight is None and MPCConfig(collision_weight=0.0).collision_weight == 0.0
    for bad in (-1.0, math.nan):
        with pytest.raises(ValueError, match="collision_weight"):
            MPCConfig(collision_weight=bad)


def test_planner_weight_equals_env_weight_in_the_penalty_only():
    torch.set_num_threads(1)
    a = CEMPlanner(te.make_model(7), EnvConfig(), MPCConfig(collision_weight=5.0, **te.SMALL), seed=3)
    b = CEMPlanner(te.make_model(7), EnvConfig(collision_weight=5.0), MPCConfig(**te.SMALL), seed=3)
    te.same(te.fly(a), te.fly(b))
    c = CEMPlanner(te.make_model(7), EnvConfig(), MPCConfig(**te.SMALL), seed=3)
    d = CEMPlanner(te.make_model(7), EnvConfig(), MPCConfig(collision_weight=20.0, **te.SMALL), seed=3)
    te.same(te.fly(c), te.fly(d))


def test_the_weight_changes_the_score_monotonically():
    torch.set_num_threads(1)
    obs = torch.as_tensor(te.observation(0), dtype=torch.float32)
    actions = torch.rand(16, 4, 4, generator=torch.Generator().manual_seed(0)) * 2 - 1
    scores, risks = {}, {}
    for w in (None, 5.0, 0.0):
        p = CEMPlanner(te.make_model(7), EnvConfig(), MPCConfig(collision_weight=w, **te.SMALL), seed=3)
        score, _, _, risk = p._member_rollout(p.model, None, 1.0, 0.0, obs, actions, 16, 4)
        scores[w], risks[w] = score, torch.stack(risk)
    assert torch.equal(risks[None], risks[5.0]) and torch.equal(risks[5.0], risks[0.0])
    assert not torch.allclose(scores[None], scores[5.0]) and not torch.allclose(scores[5.0], scores[0.0])
    assert (scores[0.0] >= scores[5.0]).all() and (scores[5.0] >= scores[None]).all()
    # survival unchanged -> the score is linear in the weight: (20 - 5) = 3 * (5 - 0)
    assert torch.allclose(3 * (scores[0.0] - scores[5.0]), scores[5.0] - scores[None], atol=1e-5)


def test_the_callers_env_config_is_not_mutated():
    torch.set_num_threads(1)
    env = EnvConfig()
    te.fly(CEMPlanner(te.make_model(7), env, MPCConfig(collision_weight=5.0, **te.SMALL), seed=3))
    assert env == EnvConfig()


def test_cli_hands_the_weight_to_the_controller(tmp_path, monkeypatch):
    calls = []

    def recorder(*args, **kwargs):
        calls.append(inspect.signature(Controller).bind(*args, **kwargs).arguments)
        raise ValueError("recorded")

    monkeypatch.setattr(dreamnav.evaluate, "Controller", recorder)
    base = ["dreamnav", "demo", "--controller", "mpc", "--world", "a.pt", "--output", str(tmp_path / "demo")]
    for extra in (["--collision-weight", "5"], []):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit):
            dreamnav.cli.main()
    assert [call["mpc_config"].collision_weight for call in calls] == [5.0, None]
