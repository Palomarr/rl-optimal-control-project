"""Phase 12r Part 2 T5: networks. Written by Claude; delegates never edit this file."""

import torch
from torch import nn

from dreamnav.supermimic.nets import (
    Dynamics,
    GruDynamics,
    MultiEncoderAE,
    build_critic,
    build_mlp,
)
from dreamnav.supermimic.rep import apply_prediction

B = 5


def _state(b=B, seed=0):
    """rep [b, 15], raw action [b, 4] (not in [-1, 1]), aux [b, 8] with a unit quaternion and yaw target in [0, 1)."""
    g = torch.Generator().manual_seed(seed)
    rep = torch.randn(b, 15, generator=g)
    q = torch.randn(b, 4, generator=g)
    q = q / q.norm(dim=-1, keepdim=True)
    aux = torch.cat([torch.randn(b, 3, generator=g), q, torch.rand(b, 1, generator=g)], dim=-1)
    action = 2.0 * torch.randn(b, 4, generator=g)
    return rep, action, aux


def _set_stats(norm, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        norm.mean.copy_(torch.randn(norm.mean.shape, generator=g))
        norm.var.copy_(0.5 + torch.rand(norm.var.shape, generator=g))


def test_build_mlp_layout():
    mlp = build_mlp(5, (16, 16), 2)
    assert isinstance(mlp, nn.Sequential)
    assert [type(m) for m in mlp] == [nn.Linear, nn.LayerNorm, nn.GELU, nn.Linear, nn.LayerNorm, nn.GELU, nn.Linear]
    assert (mlp[0].in_features, mlp[0].out_features) == (5, 16)
    assert (mlp[3].in_features, mlp[3].out_features) == (16, 16)
    assert (mlp[6].in_features, mlp[6].out_features) == (16, 2)
    assert mlp[1].normalized_shape == (16,)
    assert [m.out_features for m in Dynamics().mlp if isinstance(m, nn.Linear)] == [2048, 2048, 2048, 10]


def test_dynamics_returns_aux_first():
    torch.manual_seed(0)
    dyn = Dynamics(hidden=(16, 16, 16))
    rep, action, aux = _state()
    out = dyn(rep, action, aux)
    assert len(out) == 3
    assert out[0].shape == (B, 8)
    assert out[1].shape == (B, 15)
    assert out[2] is None
    assert out[0].dtype == torch.float32 and out[1].dtype == torch.float32


def test_dynamics_input_is_raw_action():
    torch.manual_seed(0)
    dyn = Dynamics(hidden=(16, 16, 16))
    _set_stats(dyn.state_norm, 1)
    _set_stats(dyn.action_norm, 2)
    assert torch.equal(dyn.action_scale, torch.tensor([0.8, 0.8, 0.4, 0.6]))
    assert "action_scale" in dict(dyn.named_buffers())
    rep, _, aux = _state()
    action = torch.tensor([2.0, 0.0, 0.0, 5.0]).expand(B, 4).clone()
    seen = []
    dyn.mlp.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0].detach().clone()))
    next_aux, _, _ = dyn(rep, action, aux)
    assert len(seen) == 1 and seen[0].shape == (B, 19)
    want = dyn.action_norm(torch.tensor([1.6, 0.0, 0.0, 3.0])).expand(B, 4)
    assert torch.allclose(seen[0][:, 15:19], want, atol=1e-6)
    assert torch.allclose(seen[0][:, 0:15], dyn.state_norm(rep), atol=1e-6)
    # yaw target advances 6 x 0.01 x clip(a3) = 0.06 for a3 = 5 (0.30 if a3 were not clipped)
    assert torch.allclose(next_aux[:, 7], aux[:, 7] + 0.06, atol=1e-6)


def test_dynamics_zero_head_is_constant_velocity():
    torch.manual_seed(0)
    dyn = Dynamics(hidden=(16, 16, 16))
    with torch.no_grad():
        dyn.mlp[-1].weight.zero_()
        dyn.mlp[-1].bias.zero_()
    rep, action, aux = _state()
    next_aux, next_rep, _ = dyn(rep, action, aux)
    want_aux, want_rep = apply_prediction(aux, rep, torch.zeros(B, 10), action[:, 3].clamp(-1, 1))
    assert torch.allclose(next_aux, want_aux, atol=1e-6)
    assert torch.allclose(next_rep, want_rep, atol=1e-6)


def test_gru_hidden_threads():
    torch.manual_seed(0)
    dyn = GruDynamics()
    rep, action, aux = _state()
    aux1, rep1, h1 = dyn(rep, action, aux)
    with_h = dyn(rep1, action, aux1, h1)
    without = dyn(rep1, action, aux1, None)
    assert not torch.allclose(with_h[1], without[1], atol=1e-6)
    assert not torch.allclose(with_h[2], without[2], atol=1e-6)
    zeros = dyn(rep1, action, aux1, torch.zeros(1, B, 128))
    assert torch.allclose(zeros[1], without[1], atol=1e-6)


def test_gru_layout():
    dyn = GruDynamics()
    assert dyn.gru.input_size == 68
    assert dyn.gru.hidden_size == 128
    assert dyn.gru.batch_first is True
    assert dyn.gru.num_layers == 1
    assert [type(m) for m in dyn.encoder] == [nn.Linear, nn.SiLU, nn.Linear, nn.SiLU]
    assert (dyn.encoder[0].in_features, dyn.encoder[0].out_features) == (15, 128)
    assert (dyn.encoder[2].in_features, dyn.encoder[2].out_features) == (128, 64)
    assert type(dyn.head) is nn.Linear
    assert (dyn.head.in_features, dyn.head.out_features) == (128, 10)
    assert torch.equal(dyn.action_scale, torch.tensor([0.8, 0.8, 0.4, 0.6]))


def test_actor_forward_literal():
    torch.manual_seed(0)
    actor = MultiEncoderAE(hidden=(16, 16, 16, 16))
    _set_stats(actor.obs_norm, 3)
    _set_stats(actor.goal_norm, 4)
    assert actor.encoder[0].in_features == 3 and actor.encoder[-1].out_features == 32
    assert actor.decoder[0].in_features == 76 and actor.decoder[-1].out_features == 4
    g = torch.Generator().manual_seed(5)
    obs, goal = torch.randn(B, 44, generator=g), torch.randn(B, 3, generator=g)
    out = actor(obs, goal)
    z = torch.tanh(actor.encoder(actor.goal_norm(goal)))
    want = actor.decoder(torch.cat([z, actor.obs_norm(obs)], dim=-1))
    assert out.shape == (B, 4)
    assert torch.allclose(out, want, atol=1e-6)
    with torch.no_grad():
        actor.decoder[-1].weight.mul_(100.0)
        actor.decoder[-1].bias.mul_(100.0)
    assert actor(obs, goal).abs().max() > 1.0
    default = MultiEncoderAE()
    assert [m.out_features for m in default.encoder if isinstance(m, nn.Linear)] == [2048, 1024, 512, 256, 32]
    assert [m.out_features for m in default.decoder if isinstance(m, nn.Linear)] == [2048, 1024, 512, 256, 4]


def test_critic_width():
    critic = build_critic()
    linears = [m for m in critic if isinstance(m, nn.Linear)]
    assert isinstance(critic, nn.Sequential)
    assert linears[0].in_features == 53
    assert [m.out_features for m in linears] == [256, 128, 1]
    assert build_critic((16, 8))(torch.zeros(B, 53)).shape == (B, 1)


def test_gru_dynamics_returns_aux_first_and_zero_head():
    torch.manual_seed(0)
    dyn = GruDynamics()
    rep, action, aux = _state()
    out = dyn(rep, action, aux)
    assert len(out) == 3
    assert out[0].shape == (B, 8)
    assert out[1].shape == (B, 15)
    assert out[2].shape == (1, B, 128)
    _set_stats(dyn.state_norm, 1)
    _set_stats(dyn.action_norm, 2)
    seen = []
    dyn.gru.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0].detach().clone()))
    with torch.no_grad():
        dyn.head.weight.zero_()
        dyn.head.bias.zero_()
    next_aux, next_rep, _ = dyn(rep, action, aux)
    want_aux, want_rep = apply_prediction(aux, rep, torch.zeros(B, 10), action[:, 3].clamp(-1, 1))
    assert torch.allclose(next_aux, want_aux, atol=1e-6)
    assert torch.allclose(next_rep, want_rep, atol=1e-6)
    assert len(seen) == 1 and seen[0].shape == (B, 1, 68)
    assert (action.abs() > 1).any(dim=0).all()                                # the raw action leaves [-1, 1]
    want = dyn.action_norm(action * torch.tensor([0.8, 0.8, 0.4, 0.6]))
    assert torch.allclose(seen[0][:, 0, 64:68], want, atol=1e-6)
    assert torch.allclose(seen[0][:, 0, 0:64], dyn.encoder(dyn.state_norm(rep)), atol=1e-6)
