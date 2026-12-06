import torch

from dreamnav.supermimic.nets import Dynamics, GruDynamics
from dreamnav.supermimic.rep import extract_aux, represent
from dreamnav.supermimic.wm_learner import WorldModelLearner


def make_full(B=4, L=8, seed=0, dtype=torch.float32):
    """Random windows [B, L, 20] with unit quaternions near level."""
    g = torch.Generator().manual_seed(seed)
    full = 0.3 * torch.randn(B, L, 20, generator=g, dtype=torch.float64)
    q = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64) + 0.2 * torch.randn(B, L, 4, generator=g,
                                                                                   dtype=torch.float64)
    full[..., 3:7] = q / q.norm(dim=-1, keepdim=True)
    return full.to(dtype)


def make_action(B=4, L=8, seed=1):
    return 0.5 * torch.randn(B, L, 4, generator=torch.Generator().manual_seed(seed))


def live_learner(seed=0, hidden=(8,), lr=2e-4):
    torch.manual_seed(seed)
    return WorldModelLearner(Dynamics(hidden=hidden), lr=lr)


def zero_learner():
    """Dynamics whose last Linear is zero: the prediction is 0 (constant body velocity, no rotation change)."""
    dyn = Dynamics(hidden=(8,))
    torch.nn.init.zeros_(dyn.mlp[-1].weight)
    torch.nn.init.zeros_(dyn.mlp[-1].bias)
    return WorldModelLearner(dyn)


def test_wm_rollout_uses_actions_0_to_6():
    learner, full, action = live_learner(), make_full(), make_action()
    aux, rep = learner.rollout(full, action)
    assert aux.shape == (4, 7, 8) and rep.shape == (4, 7, 15)
    a7 = action.clone()
    a7[:, 7] += 1.0
    aux7, rep7 = learner.rollout(full, a7)
    assert torch.equal(aux7, aux) and torch.equal(rep7, rep)
    a6 = action.clone()
    a6[:, 6] += 1.0
    aux6, rep6 = learner.rollout(full, a6)
    assert torch.equal(aux6[:, :6], aux[:, :6]) and torch.equal(rep6[:, :6], rep[:, :6])
    assert (aux6[:, 6] - aux[:, 6]).abs().max() > 1e-4
    assert (rep6[:, 6] - rep[:, 6]).abs().max() > 1e-4


def test_wm_rollout_grad_reaches_step0_through_step6():
    learner, full, action = live_learner(), make_full(), make_action()
    for pick in (lambda aux, rep: aux[:, 6, 0:3].sum(),        # the plan's assert
                 lambda aux, rep: rep[:, 6, 11].sum()):        # int_yaw: reaches step 0 only through rep
        probe = torch.zeros(4, 4, requires_grad=True)
        a = action.clone()
        a[:, 0] = action[:, 0] + probe
        pick(*learner.rollout(full, a)).backward()
        assert torch.isfinite(probe.grad).all()
        assert probe.grad.abs().sum() > 1e-8


def test_wm_rollout_starts_from_frame0_only():
    learner, full, action = live_learner(), make_full(), make_action()
    aux, rep = learner.rollout(full, action)
    other = make_full(seed=5)
    f3 = full.clone()
    f3[:, 1:] = other[:, 1:]
    aux3, rep3 = learner.rollout(f3, action)
    assert torch.equal(aux3, aux) and torch.equal(rep3, rep)
    f0 = full.clone()
    f0[:, 0] = other[:, 0]
    aux0, _ = learner.rollout(f0, action)
    assert (aux0 - aux).abs().max() > 1e-3


def test_wm_loss_value_literal():
    learner = live_learner()
    assert learner.weights.keys() == {"root_pos", "root_ori", "int_yaw", "drpy"}
    for name, want in (("root_pos", 1e4), ("root_ori", 2500.0), ("int_yaw", 1.0), ("drpy", 1e4)):
        assert abs(learner.weights[name] - want) < 1e-6 * want
    full = make_full(dtype=torch.float64)
    gt_aux, gt_rep = extract_aux(full[:, 1:]), represent(full[:, 1:])
    pred_aux, pred_rep = gt_aux.clone(), gt_rep.clone()
    pred_aux[..., 0:3] += 0.01
    pred_rep[..., 11] += 1.0
    loss, mse = learner.loss(pred_aux, pred_rep, full)
    assert abs(float(loss) - 0.25) < 1e-5              # (1*3 + 0*9 + 1*1 + 0*3) / 16; 0.5 without the widths
    assert abs(float(mse["root_pos"]) - 1e-4) < 1e-9 and abs(float(mse["int_yaw"]) - 1.0) < 1e-9
    assert float(mse["root_ori"]) < 1e-12 and float(mse["drpy"]) < 1e-12
    pred_aux, pred_rep = gt_aux.clone(), gt_rep.clone()
    pred_rep[..., 12:15] += 0.01
    loss, _ = learner.loss(pred_aux, pred_rep, full)
    assert abs(float(loss) - 3 / 16) < 1e-5


def test_wm_loss_is_on_absolute_state():
    learner = zero_learner()
    B = 3
    v = torch.tensor([[0.5, -0.2, 0.1], [0.0, 0.3, 0.0], [-0.4, 0.1, -0.1]])
    full = torch.zeros(B, 8, 20)
    full[..., 6] = 1.0
    full[..., 7:10] = v[:, None]
    full[..., 0:3] = torch.tensor([0.3, -0.2, 1.0]) + v[:, None] * 0.1 * torch.arange(8.0)[None, :, None]
    aux, rep = learner.rollout(full, torch.zeros(B, 8, 4))
    loss, mse = learner.loss(aux, rep, full)
    assert float(loss) < 1e-8
    assert all(float(m) < 1e-10 for m in mse.values())


def test_wm_update_ten_steps():
    learner = live_learner(hidden=(8, 8), lr=3e-3)
    assert len(learner.optimizers) == 2
    counts = [0, 0]
    for i, opt in enumerate(learner.optimizers):
        def step(*a, _orig=opt.step, _i=i, **k):
            counts[_i] += 1
            return _orig(*a, **k)
        opt.step = step
    batch = {"full": make_full(B=16), "action": make_action(B=16)}
    first = learner.update([batch] * 10)
    assert counts == [10, 10]
    assert first.keys() == {"Loss/state", "Loss/root_pos", "Loss/root_ori", "Loss/int_yaw", "Loss/drpy",
                            "WM/grad_norm"}
    assert all(isinstance(x, float) for x in first.values())
    assert first["WM/grad_norm"] > 0
    for _ in range(19):
        last = learner.update([batch] * 10)
    assert counts == [200, 200]
    assert last["Loss/state"] < first["Loss/state"]
    with torch.no_grad():
        loss, mse = learner.loss(*learner.rollout(batch["full"], batch["action"]), batch["full"])
    one = learner.update([batch])
    assert abs(one["Loss/state"] - float(loss)) < 1e-5 * max(1.0, float(loss))
    assert abs(one["Loss/root_pos"] - float(mse["root_pos"])) < 1e-5 * max(1.0, float(mse["root_pos"]))


def test_gru_wm_window_zero_hidden():
    torch.manual_seed(0)
    dyn = GruDynamics()
    learner = WorldModelLearner(dyn)
    given, returned = [], []
    orig = dyn.forward

    def spy(rep, action, aux, hidden=None):
        given.append(hidden)
        out = orig(rep, action, aux, hidden)
        returned.append(out[2])
        return out

    dyn.forward = spy
    learner.rollout(make_full(), make_action())
    assert len(given) == 7
    assert given[0] is None
    for k in range(1, 7):
        assert given[k] is returned[k - 1]
    assert returned[0].shape == (1, 4, 128)


def test_wm_update_does_not_touch_normalisers():
    learner = live_learner()
    dyn = learner.dynamics
    dyn.state_norm.update(torch.randn(32, 15))
    dyn.action_norm.update(torch.randn(32, 4))
    dyn.eval()
    before = {k: v.clone() for k, v in dyn.state_dict().items() if "norm." in k}
    assert len(before) == 6
    batch = {"full": make_full(), "action": make_action()}
    learner.update([batch] * 10)
    assert dyn.training
    after = dyn.state_dict()
    for k, v in before.items():
        assert torch.equal(after[k], v), k
    assert float(dyn.state_norm.count) == 32.0


def test_wm_update_passes_max_norm_one(monkeypatch):
    from dreamnav.supermimic import wm_learner

    learner = live_learner()
    seen = []

    def spy(optimizers, loss, params, **kw):
        seen.append((optimizers, [id(p) for p in params], dict(kw)))
        return wm_learner_optimize_step(optimizers, loss, params, **kw)

    wm_learner_optimize_step = wm_learner.optimize_step
    monkeypatch.setattr(wm_learner, "optimize_step", spy)
    learner.update([{"full": make_full(), "action": make_action()}] * 10)
    assert len(seen) == 10
    want = [id(p) for p in learner.dynamics.parameters()]
    for optimizers, ids, kw in seen:
        assert optimizers is learner.optimizers
        assert ids == want
        assert kw == {"max_norm": 1.0}
