import importlib.util
from pathlib import Path

import pytest
import torch
from sm_fixtures import two_route_pool

from dreamnav.config import EnvConfig
from dreamnav.supermimic import policy_learner, wm_learner

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "p12r" / "compile_tolerance.py"


def load():
    spec = importlib.util.spec_from_file_location("compile_tolerance", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_compile_matches_eager_cpu_tiny(monkeypatch):
    ct = load()
    compiled = []
    real_compile = torch.compile

    def spy(fn, *a, **kw):
        compiled.append(fn)
        return real_compile(fn, *a, **kw)

    monkeypatch.setattr(torch, "compile", spy)
    steps = wm_learner.optimize_step, policy_learner.optimize_step
    out = ct.run("mlp", "cpu", two_route_pool(), n_envs=8, iterations=16, n_batches=2,
                 env_config=EnvConfig(scenario="challenge", max_steps=12), buffer_size=32, wm_batch=16,
                 policy_batch=16, horizon=4, dyn_hidden=(16, 16, 16), actor_hidden=(16, 16, 16),
                 critic_hidden=(16, 16, 16))
    assert len(compiled) == 4                                   # rollout, loss, actor, critic
    assert (wm_learner.optimize_step, policy_learner.optimize_step) == steps      # the recorder is removed
    assert set(out) == {"wm", "actor", "critic"}
    assert out["wm"]["n"] == 2 and out["actor"]["n"] == 2 and out["critic"]["n"] == 2 * 20
    for name, worst in out.items():
        assert worst["finite"], name
        assert worst["rel_loss"] <= 1e-5, (name, worst)
        assert worst["cosine"] >= 0.999 and worst["rel_norm"] <= 1e-2, (name, worst)
        assert worst["pass"], name


def test_compare_flags_a_different_gradient():
    ct = load()
    g = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    same = ct.summarise({"wm": [ct.compare((1.0, g), (1.0, g.clone()))]})["wm"]
    assert same["pass"] and same["rel_loss"] == 0.0 and abs(same["cosine"] - 1.0) < 1e-12
    for bad in ((1.01, g), (1.0, g * 1.05), (1.0, torch.tensor([3.0, 2.0, 1.0], dtype=torch.float64)),
                (1.0, torch.tensor([1.0, float("nan"), 3.0], dtype=torch.float64))):
        assert not ct.summarise({"wm": [ct.compare((1.0, g), bad)]})["wm"]["pass"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuDNN GRU backward needs CUDA")
def test_gru_policy_update_backward_on_cuda():
    # the actor loss backpropagates through GruDynamics while the policy learner holds the dynamics in eval mode;
    # cuDNN refuses an RNN backward in eval mode, so the GRU itself must stay in training mode
    ct = load()
    out = ct.run("gru", "cuda", two_route_pool(), n_envs=8, iterations=16, n_batches=1,
                 env_config=EnvConfig(scenario="challenge", max_steps=12), buffer_size=32, wm_batch=16,
                 policy_batch=16, horizon=4, dyn_hidden=(16, 16, 16), actor_hidden=(16, 16, 16),
                 critic_hidden=(16, 16, 16))
    assert all(w["finite"] for w in out.values())


def test_policy_learner_compiles_the_critic_only(monkeypatch):
    # T13: the compiled actor fails the gradient tolerance on CUDA, so compile=True leaves the actor eager
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda fn, *a, **kw: compiled.append(fn) or fn)
    actor, critic = torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)
    learner = policy_learner.PolicyLearner(actor, critic, env=None, dynamics=torch.nn.Linear(2, 2), compile=True)
    assert compiled == [learner.critic]
    assert learner.act is learner.actor
