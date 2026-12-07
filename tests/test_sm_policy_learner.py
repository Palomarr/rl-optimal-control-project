import pytest
import torch
from torch import nn

from dreamnav.supermimic import policy_learner
from dreamnav.supermimic.nets import Dynamics, MultiEncoderAE
from dreamnav.supermimic.policy_learner import V_MAX, PolicyLearner, gae_returns


class FakeEnv:
    """Scripted rewards and termination probabilities; observation k is the one seen before step k.

    policy obs [B, 44]: feature 0 is 1, the rest 0.  goal [B, 3]: 0.1.
    critic obs [B, 53]: feature 0 = sum of the last action (0 after reset), feature 1 = 100 * k + env index
    (a row marker that does not depend on the action), feature 2 = vfeat[k].
    reward_t = rewards[t] + gain * action[:, 0];  term_prob_t = probs[t] + 0 * action[:, 0].
    An entry of rewards or probs is a float (all envs) or a list with one value per env.
    """

    def __init__(self, rewards, probs, B, gain=0.0, vfeat=None, watch=()):
        self.rewards, self.probs, self.B, self.gain = rewards, probs, B, gain
        self.vfeat = vfeat if vfeat is not None else [0.0] * (len(rewards) + 1)
        self.watch = watch
        self.seen = []
        self.reset_args = None
        self.k = 0

    def _obs(self, action):
        cols = torch.zeros(self.B, 53)
        cols[:, 1] = 100.0 * self.k + torch.arange(self.B)
        cols[:, 2] = self.vfeat[self.k]
        first = torch.zeros(self.B, 53)
        first[:, 0] = 1.0
        s = 0.0 if action is None else action.sum(-1)
        policy = torch.zeros(self.B, 44)
        policy[:, 0] = 1.0
        return {"policy": policy, "goal": torch.full((self.B, 3), 0.1), "critic": cols + first * (s * first[:, 0])[:, None]}

    def reset(self, start, history=None, pad=None):
        self.reset_args = (start, history, pad)
        self.k = 0
        return self._obs(None)

    def step(self, action):
        self.seen.append([(m.training, [p.requires_grad for p in m.parameters()]) for m in self.watch])
        t = self.k
        reward = torch.as_tensor(self.rewards[t], dtype=torch.float32).expand(self.B) + self.gain * action[:, 0]
        prob = torch.as_tensor(self.probs[t], dtype=torch.float32).expand(self.B) + 0.0 * action[:, 0]
        self.k += 1
        return self._obs(action), reward, prob


class SpyCritic(nn.Module):
    """value = weight . obs + bias, with every call recorded as (input, grad enabled, output)."""

    def __init__(self, bias=0.0, w0=0.0, w1=0.0, w2=0.0, events=None):
        super().__init__()
        self.lin = nn.Linear(53, 1)
        with torch.no_grad():
            self.lin.weight.zero_()
            self.lin.weight[0, 0] = w0
            self.lin.weight[0, 1] = w1
            self.lin.weight[0, 2] = w2
            self.lin.bias.fill_(bias)
        self.calls = []
        self.events = events if events is not None else []

    def forward(self, x):
        out = self.lin(x)
        self.calls.append((x.detach().clone(), torch.is_grad_enabled(), out.detach().clone()))
        self.events.append("critic_grad" if torch.is_grad_enabled() else "critic_nograd")
        return out


def make(rewards, probs, B=2, critic=None, seed=0, gain=0.0, vfeat=None, actor=None, torch_seed=0):
    torch.manual_seed(torch_seed)
    actor = actor if actor is not None else MultiEncoderAE(hidden=(8,))
    critic = critic if critic is not None else SpyCritic()
    dynamics = Dynamics(hidden=(8,))
    env = FakeEnv(rewards, probs, B, gain=gain, vfeat=vfeat, watch=(actor, dynamics, critic))
    learner = PolicyLearner(actor, critic, env, dynamics, horizon=len(rewards), seed=seed)
    return learner, env, actor, critic, dynamics


def spy_steps(monkeypatch, events=None):
    """Replace optimize_step by a recording wrapper around the real one."""
    real = policy_learner.optimize_step
    calls = []

    def spy(optimizers, loss, params, **kw):
        params = list(params)
        if events is not None:
            events.append("step")
        calls.append({"optimizers": optimizers, "loss": loss.detach().clone(), "params": params, "kw": kw})
        return real(optimizers, loss, params, **kw)

    monkeypatch.setattr(policy_learner, "optimize_step", spy)
    return calls


def fit_rows(critic):
    """Row markers (feature 1) of every critic call made with gradients on a [n, 53] batch, minus the bootstrap."""
    grad_calls = [c for c in critic.calls if c[1]]
    return [c[0][:, 1].tolist() for c in grad_calls[1:]], grad_calls[1:]


def test_gae_literal():
    values = torch.tensor([[[1.0], [0.0]], [[2.0], [0.0]]])
    last = torch.tensor([[3.0], [0.0]])
    rewards = torch.tensor([[1.0, 2.0], [1.0, 4.0]])
    dones = torch.tensor([[0.0, 0.0], [0.5, 0.0]])
    returns = gae_returns(values, last, rewards, dones, gamma=0.99, lam=0.95)
    assert returns.shape == (2, 2, 1)
    expected = torch.tensor([[[3.4361425], [5.762]], [[2.485], [4.0]]])
    assert torch.allclose(returns, expected, atol=1e-6)


def test_gae_defaults_are_099_095():
    values = torch.tensor([[[1.0]], [[2.0]]])
    returns = gae_returns(values, torch.tensor([[3.0]]), torch.tensor([[1.0], [1.0]]), torch.tensor([[0.0], [0.5]]))
    assert torch.allclose(returns, torch.tensor([[[3.4361425]], [[2.485]]]), atol=1e-6)


def test_critic_fit_target_shape(monkeypatch):
    critic = SpyCritic(bias=0.5)
    learner, *_ = make([1.0, 2.0, 3.0, 4.0], [0.0, 0.1, 0.2, 0.0], B=3, critic=critic)
    got = {}
    real = policy_learner.gae_returns

    def gae_spy(values, last_value, rewards, dones, *a, **kw):
        out = real(values, last_value, rewards, dones, *a, **kw)
        got.update(values=values.shape, last=last_value.shape, rewards=rewards.shape, dones=dones.shape,
                   out=out.clone())
        return out

    monkeypatch.setattr(policy_learner, "gae_returns", gae_spy)
    calls = spy_steps(monkeypatch)
    learner.update({})
    assert got["values"] == (4, 3, 1) and got["last"] == (3, 1)
    assert got["rewards"] == (4, 3) and got["dones"] == (4, 3) and got["out"].shape == (4, 3, 1)
    _, grad_calls = fit_rows(critic)
    assert len(grad_calls) == 20
    target = got["out"].clamp(max=V_MAX).reshape(12, 1)
    for call, step in zip(grad_calls, calls[1:]):
        x, _, out = call
        assert x.shape == (3, 53) and out.shape == (3, 1)
        idx = [int(m // 100) * 3 + int(m % 100) for m in x[:, 1].tolist()]
        assert torch.allclose(step["loss"], ((target[idx] - out) ** 2).mean(), atol=1e-6)


def test_return_literal_two_steps():
    learner, *_ = make([1.0, 1.0], [0.5, 0.0], critic=SpyCritic(bias=10.0))
    out = learner.update({})
    assert out["Policy/return"] == pytest.approx(6.3955, abs=1e-5)
    assert out["Policy/term_prob"] == pytest.approx(0.25, abs=1e-6)
    assert all(isinstance(v, float) for v in out.values())
    assert set(out) == {"Policy/return", "Policy/grad_norm", "Policy/value_loss", "Policy/term_prob"}


def test_return_discount_literal_three_steps():
    learner, *_ = make([1.0, 2.0, 4.0], [0.0, 0.0, 0.0], critic=SpyCritic(bias=10.0))
    out = learner.update({})
    assert out["Policy/return"] == pytest.approx(1 + 0.99 * 2 + 0.99 ** 2 * 4 + 0.99 ** 3 * 10, abs=1e-4)


def test_bootstrap_clamp_max_only():
    high, *_ = make([0.0], [0.0], critic=SpyCritic(bias=1000.0))
    assert high.update({})["Policy/return"] == pytest.approx(0.99 * 560.0, abs=1e-3)
    low, *_ = make([0.0], [0.0], critic=SpyCritic(bias=-1000.0))
    assert low.update({})["Policy/return"] == pytest.approx(-990.0, abs=1e-3)


def test_bootstrap_is_per_env():
    # value at the final obs = its row marker = [100, 101]; env 1 terminates for sure, env 0 survives:
    # ret = 0.99 * [100 * 1, 101 * 0] -> mean 49.5 (49.7475 if value [B, 1] were broadcast against survival [B]).
    learner, *_ = make([0.0], [[0.0, 1.0]], critic=SpyCritic(w1=1.0))
    assert learner.update({})["Policy/return"] == pytest.approx(49.5, abs=1e-4)


def test_bootstrap_grad_reaches_actor(monkeypatch):
    critic = SpyCritic(w0=1.0)
    learner, _, actor, *_ = make([0.0, 0.0], [0.0, 0.0], critic=critic)
    real = policy_learner.optimize_step
    seen = []

    def spy(optimizers, loss, params, **kw):
        out = real(optimizers, loss, params, **kw)
        if not seen:
            seen.append(([p.grad for p in critic.parameters()], actor.decoder[-1].weight.grad.clone()))
        return out

    monkeypatch.setattr(policy_learner, "optimize_step", spy)
    learner.update({})
    critic_grads, actor_grad = seen[0]
    assert all(g is None for g in critic_grads)
    assert actor_grad.abs().max() > 0


def test_actor_step_freezes_dynamics_and_restores():
    learner, env, _, critic, dynamics = make([1.0, 1.0], [0.0, 0.0], gain=1.0)
    learner.update({})
    assert len(env.seen) == 2
    for (_, actor_flags), (_, dyn_flags), (_, critic_flags) in env.seen:
        assert all(actor_flags) and not any(dyn_flags) and not any(critic_flags)
    assert all(p.requires_grad for p in dynamics.parameters())
    assert all(p.requires_grad for p in critic.parameters())
    assert all(p.grad is None for p in dynamics.parameters())


def test_actor_loss_is_minus_mean_return(monkeypatch):
    learner, _, actor, *_ = make([1.0, 3.0], [0.5, 0.0], B=3, critic=SpyCritic(bias=10.0), gain=1.0)
    calls = spy_steps(monkeypatch)
    out = learner.update({})
    first = calls[0]
    assert first["kw"] == {"max_norm": 1.0, "clip_value": 0.1}
    assert first["optimizers"] is learner.actor_optimizers
    assert [id(p) for p in first["params"]] == [id(p) for p in actor.parameters()]
    assert first["loss"].ndim == 0 and float(first["loss"]) == pytest.approx(-out["Policy/return"], abs=1e-6)
    assert abs(out["Policy/return"]) > 1.0
    assert out["Policy/grad_norm"] > 0


def test_critic_fit_one_permutation_20_steps(monkeypatch):
    critic = SpyCritic(bias=0.5)
    learner, *_ = make([1.0, 2.0, 3.0], [0.0, 0.1, 0.0], B=3, critic=critic, seed=0)
    calls = spy_steps(monkeypatch)
    out = learner.update({})
    assert len(calls) == 21
    for step in calls[1:]:
        assert step["optimizers"] is learner.critic_optimizers
        assert step["kw"].get("max_norm") == 1.0 and step["kw"].get("clip_value", 0.0) == 0.0
        assert [id(p) for p in step["params"]] == [id(p) for p in critic.parameters()]
    rows, _ = fit_rows(critic)
    assert len(rows) == 20 and all(len(r) == 2 for r in rows)
    for epoch in range(1, 5):
        assert rows[4 * epoch:4 * epoch + 4] == rows[0:4]
    flat = [m for r in rows[0:4] for m in r]
    assert len(set(flat)) == 8
    assert out["Policy/value_loss"] == pytest.approx(float(torch.stack([s["loss"] for s in calls[1:]]).mean()),
                                                     abs=1e-6)

    def partition(seed, torch_seed):
        c = SpyCritic(bias=0.5)
        lr, *_ = make([1.0, 2.0, 3.0], [0.0, 0.1, 0.0], B=3, critic=c, seed=seed, torch_seed=torch_seed)
        lr.update({})
        return fit_rows(c)[0][0:4]

    assert partition(0, 123) == rows[0:4]
    assert any(partition(s, 0) != rows[0:4] for s in (1, 2, 3))
    assert rows[0:4] != [[0.0, 1.0], [2.0, 100.0], [101.0, 102.0], [200.0, 201.0]]


def test_critic_targets_fixed_and_clamped(monkeypatch):
    events = []
    critic = SpyCritic(bias=0.5, events=events)
    learner, *_ = make([1e6, 1e6], [0.0, 0.0], critic=critic)
    calls = spy_steps(monkeypatch, events)
    learner.update({})
    assert events.count("critic_nograd") == 2
    second_step = [i for i, e in enumerate(events) if e == "step"][1]
    assert events[:second_step].count("critic_nograd") == 2
    assert events[0:3] == ["critic_grad", "step", "critic_nograd"]
    _, grad_calls = fit_rows(critic)
    for call, step in zip(grad_calls, calls[1:]):
        assert torch.allclose(step["loss"], ((V_MAX - call[2]) ** 2).mean(), rtol=1e-6)


def test_critic_targets_literal_values_not_clamped(monkeypatch):
    # values [0, 1000] from the pre-step obs, last value 0, rewards 0, no termination:
    # ret_1 = 0, ret_0 = 0.99 * 1000 + 0.99 * 0.95 * (-1000) = 49.5 (27.72 if the values were clamped at 560).
    critic = SpyCritic(w2=1.0)
    learner, *_ = make([0.0, 0.0], [0.0, 0.0], critic=critic, vfeat=[0.0, 1000.0, 0.0])
    calls = spy_steps(monkeypatch)
    learner.update({})
    _, grad_calls = fit_rows(critic)
    assert len(grad_calls) == 20
    for call, step in zip(grad_calls, calls[1:]):
        x, _, out = call
        target = torch.where(x[:, 1:2] < 100, torch.full_like(out, 49.5), torch.zeros_like(out))
        assert torch.allclose(step["loss"], ((target - out) ** 2).mean(), rtol=1e-5, atol=1e-4)


def test_critic_obs_is_pre_step():
    critic = SpyCritic(bias=0.5)
    learner, *_ = make([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], critic=critic, gain=1.0)
    learner.update({})
    rows, grad_calls = fit_rows(critic)
    assert {m for r in rows for m in r} == {100.0 * k + b for k in range(4) for b in range(2)}
    assert all(not c[0].requires_grad for c in grad_calls)
    nograd = [c for c in critic.calls if not c[1]]
    assert nograd[0][0].shape == (4, 2, 53) and nograd[0][0][:, :, 1].tolist() == [[100.0 * k, 100.0 * k + 1]
                                                                                 for k in range(4)]
    assert nograd[1][0][:, 1].tolist() == [400.0, 401.0]
    # the reset obs has no action in it; the later ones carry the action that produced them
    assert torch.all(nograd[0][0][0, :, 0] == 0) and torch.all(nograd[0][0][1:, :, 0] != 0)


def test_actor_runs_in_train_mode_dynamics_in_eval():
    learner, env, actor, _, dynamics = make([1.0, 1.0], [0.0, 0.0])
    actor.eval()
    dynamics.train()
    start, history, pad = {"a": 1}, {"h": 2}, object()
    learner.update(start, history, pad)
    assert env.reset_args[0] is start and env.reset_args[1] is history and env.reset_args[2] is pad
    assert len(env.seen) == 2
    for (actor_training, _), (dyn_training, _), _ in env.seen:
        assert actor_training and not dyn_training


class OneLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(44, 4)

    def forward(self, obs, goal):
        return self.lin(obs)


def test_actor_value_clip_applied_with_generator_params():
    learner, *_ = make([0.0, 0.0], [0.0, 0.0], gain=1000.0, actor=OneLinear())
    grads = []
    for opt in learner.actor_optimizers:
        opt.register_step_pre_hook(
            lambda o, a, k: grads.extend(p.grad.clone() for g in o.param_groups for p in g["params"]))
    learner.update({})
    assert len(grads) == 2
    top = max(float(g.abs().max()) for g in grads)
    assert top == pytest.approx(0.1, abs=1e-7)
    # without the value clip the norm clip alone would leave the two live entries near 0.7
    assert sum(int((g.abs() > 0.05).sum()) for g in grads) == 2


def test_optimizer_betas_and_lr():
    learner, *_ = make([0.0], [0.0])
    assert learner.actor_optimizers[0].defaults["betas"] == (0.9, 0.95)
    assert learner.critic_optimizers[0].defaults["betas"] == (0.9, 0.999)
    assert learner.actor_optimizers[0].defaults["lr"] == 2e-4 and learner.critic_optimizers[0].defaults["lr"] == 2e-4
    assert learner.horizon == 1 and learner.gamma == 0.99 and learner.lam == 0.95


def test_log_keys_without_switch_and_imag_keys_with_it():
    # spec section 12 additions 3 and 4: a switch-off update logs the four old keys only.
    base = {"Policy/return", "Policy/grad_norm", "Policy/value_loss", "Policy/term_prob"}
    learner, env, *_ = make([1.0, 2.0], [0.0, 0.0])
    assert set(learner.update({})) == base
    learner, env, *_ = make([1.0, 2.0], [0.0, 0.0])
    env.no_success_term = False
    env.final_goal_stats = lambda: {"Imag/final_reached": 0.25, "Imag/final_dist_after": 0.5}
    assert set(learner.update({})) == base
    learner, env, *_ = make([1.0, 2.0], [0.0, 0.0])
    env.no_success_term = True
    env.final_goal_stats = lambda: {"Imag/final_reached": 0.25, "Imag/final_dist_after": 0.5}
    log = learner.update({})
    assert set(log) == base | {"Imag/final_reached", "Imag/final_dist_after"}
    assert (log["Imag/final_reached"], log["Imag/final_dist_after"]) == (0.25, 0.5)
