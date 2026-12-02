import numpy as np
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.model import TransformerWorldModel
from dreamnav.planner import CEMPlanner

TINY = dict(d_model=16, layers=2, heads=2, feedforward=32, context=8)
SMALL = dict(horizon=4, candidates=16, elites=4, iterations=2)
STEPS = 40                                                       # > 32 and > context: the window has rolled


def make(seed):
    torch.manual_seed(seed)
    model = TransformerWorldModel(mean=np.linspace(-.5, .5, 44), std=np.linspace(.5, 2., 44), lead_steps=5, **TINY)
    with torch.no_grad():
        model.delta.weight.normal_(std=.02)
        model.collision.weight.mul_(8)
        model.lead.weight.mul_(8)
    return model.eval()


def history(steps=STEPS, seed=7):
    rng = np.random.default_rng(seed)
    observations = rng.normal(size=(steps, 44)).astype(np.float32)
    observations[:, :32] = rng.uniform(1, 4, (steps, 32))         # plausible ranges: candidates stay valid
    return observations, rng.uniform(-1, 1, (steps, 4)).astype(np.float32)


def observed(models, calibration=None):
    planner = CEMPlanner(models, EnvConfig(), MPCConfig(**SMALL), seed=0, calibration=calibration)
    for obs, act in zip(*history()):
        planner.observe_transition(obs, act)
    return planner


def same_state(hidden, reference):
    tokens, caches = hidden
    ref_tokens, ref_caches = reference
    return torch.equal(tokens, ref_tokens) and len(caches) == len(ref_caches) and all(
        torch.equal(k, rk) and torch.equal(v, rv) for (k, v), (rk, rv) in zip(caches, ref_caches))


def candidates():
    return torch.randn((16, SMALL["horizon"], 4), generator=torch.Generator().manual_seed(1)).clamp(-1, 1)


def last_observation():
    return torch.as_tensor(history()[0][-1])


def test_member_states_stay_separate_past_the_context():
    torch.set_num_threads(1)
    first, second = make(1), make(2)
    both = observed([first, second])
    alone_first, alone_second = observed(first), observed(second)
    assert both.hiddens[0][0].shape[1] == TINY["context"]       # the window is full and has rolled
    assert same_state(both.hiddens[0], alone_first.hiddens[0])
    assert same_state(both.hiddens[1], alone_second.hiddens[0])
    assert not torch.equal(both.hiddens[0][0], both.hiddens[1][0])


def test_two_member_scores_are_the_mean_of_each_member_alone():
    torch.set_num_threads(1)
    first, second = make(1), make(2)
    obs, actions = last_observation(), candidates()
    with torch.inference_mode():
        s1, p1, r1 = observed(first)._rollout(obs, actions)
        s2, p2, r2 = observed(second)._rollout(obs, actions)
        score, predictions, risks = observed([first, second])._rollout(obs, actions)
    finite = torch.isfinite(s1) & torch.isfinite(s2)
    assert finite.sum() >= 4                                     # fixture check: enough candidates valid under both
    assert not torch.allclose(score[finite], s1[finite]) and not torch.allclose(score[finite], s2[finite])
    assert torch.allclose(score[finite], (s1[finite] + s2[finite]) / 2, rtol=0, atol=1e-6)
    assert torch.isneginf(score[~finite]).all()                  # valid only if valid under every member
    assert torch.allclose(risks, (r1 + r2) / 2, rtol=0, atol=1e-6)
    assert torch.equal(predictions, p1)                          # member 0's forecasts are the ones returned


def test_each_member_is_scored_with_its_own_calibration():
    torch.set_num_threads(1)
    first, second = make(1), make(2)
    obs, actions = last_observation(), candidates()
    with torch.inference_mode():
        _, _, r1 = observed(first, [(1.5, -.2)])._rollout(obs, actions)
        _, _, r2 = observed(second, [(.5, .3)])._rollout(obs, actions)
        _, _, risks = observed([first, second], [(1.5, -.2), (.5, .3)])._rollout(obs, actions)
        _, _, swapped = observed([first, second], [(.5, .3), (1.5, -.2)])._rollout(obs, actions)
    assert torch.allclose(risks, (r1 + r2) / 2, rtol=0, atol=1e-6)
    assert not torch.allclose(swapped, risks)
