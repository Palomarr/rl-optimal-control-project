"""Phase 12r Part 2 T5: optimisers. Written by Claude; delegates never edit this file."""

import pytest
import torch
from torch import nn

from dreamnav.supermimic.nets import Dynamics, GruDynamics, MultiEncoderAE, build_critic
from dreamnav.supermimic.optim import build_optimizers, optimize_step


def _ids(optimizer):
    return [id(p) for group in optimizer.param_groups for p in group["params"]]


def _middle(seq):
    return [m.weight for m in seq if isinstance(m, nn.Linear)][1:-1]


def _check_split(modules, want_muon):
    opts = build_optimizers(modules)
    trainable = [p for m in modules for p in m.parameters() if p.requires_grad]
    assert type(opts[0]) is torch.optim.Adam
    if not want_muon:
        assert len(opts) == 1
        assert sorted(_ids(opts[0])) == sorted(id(p) for p in trainable)
        return opts
    assert len(opts) == 2
    assert type(opts[1]) is torch.optim.Muon
    adam, muon = _ids(opts[0]), _ids(opts[1])
    assert muon == [id(p) for p in want_muon]
    assert len(set(adam)) == len(adam) and not set(adam) & set(muon)
    assert sorted(adam + muon) == sorted(id(p) for p in trainable)
    return opts


def test_optimizer_split_literal():
    dyn = Dynamics(hidden=(16, 16, 16))
    linears = [m for m in dyn.mlp if isinstance(m, nn.Linear)]
    assert len(linears) == 4
    opts = _check_split([dyn], [linears[1].weight, linears[2].weight])
    assert opts[0].defaults["lr"] == 2e-4 and opts[0].defaults["betas"] == (0.9, 0.999)
    assert opts[0].defaults["weight_decay"] == 0
    assert not opts[0].defaults["fused"] and not opts[0].defaults["capturable"]
    assert opts[1].defaults["lr"] == 2e-4
    assert opts[1].defaults["weight_decay"] == 0.1
    assert opts[1].defaults["momentum"] == 0.95
    assert opts[1].defaults["nesterov"] is True
    assert opts[1].defaults["adjust_lr_fn"] == "match_rms_adamw"

    actor = MultiEncoderAE(hidden=(16, 16, 16, 16))
    want = _middle(actor.encoder) + _middle(actor.decoder)
    assert len(_middle(actor.encoder)) == 3 and len(_middle(actor.decoder)) == 3
    _check_split([actor], want)

    critic = build_critic((16, 8))
    assert len(_middle(critic)) == 1
    _check_split([critic], _middle(critic))

    _check_split([GruDynamics()], [])

    both = _check_split([dyn, critic], [linears[1].weight, linears[2].weight] + _middle(critic))
    assert build_optimizers([dyn], lr=1e-3)[1].defaults["lr"] == 1e-3 and len(both) == 2


def test_actor_adam_betas():
    actor = MultiEncoderAE(hidden=(16, 16, 16, 16))
    assert build_optimizers([actor], betas=(0.9, 0.95))[0].defaults["betas"] == (0.9, 0.95)
    assert build_optimizers([actor])[0].defaults["betas"] == (0.9, 0.999)


def test_actor_clip_order():
    w = torch.zeros(2, requires_grad=True)
    opt = torch.optim.SGD([w], lr=1.0)
    w.grad = torch.tensor([7.0, 7.0])                       # stale gradient: must be cleared, not added to
    loss = (w * torch.tensor([30.0, 0.05])).sum()
    norm = optimize_step([opt], loss, (p for p in [w]), max_norm=1.0, clip_value=0.1)
    assert w.grad.tolist() == pytest.approx([0.1, 0.0016667], abs=1e-6)
    assert w.detach().tolist() == pytest.approx([-0.1, -0.0016667], abs=1e-6)
    assert float(norm) == pytest.approx(30.0000417, abs=1e-4)


def test_optimize_step_no_value_clip_by_default():
    w = torch.zeros(2, requires_grad=True)
    a, b = torch.optim.SGD([w], lr=1.0), torch.optim.SGD([w], lr=0.5)
    loss = (w * torch.tensor([30.0, 40.0])).sum()
    norm = optimize_step([a, b], loss, [w])
    assert w.grad.tolist() == pytest.approx([0.6, 0.8], abs=1e-6)
    assert w.detach().tolist() == pytest.approx([-0.9, -1.2], abs=1e-6)       # both optimisers stepped
    assert float(norm) == pytest.approx(50.0, abs=1e-4)
