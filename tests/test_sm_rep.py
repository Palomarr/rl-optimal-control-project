import math

import torch
from dreamnav.supermimic.rep import (
    AUX,
    C_SUB,
    DT_NAV,
    FULL,
    LOSS_GROUPS,
    PRED,
    REP,
    YAW_STEP,
    apply_prediction,
    extract_aux,
    full_from_sim,
    loss_blocks,
    quat_integrate,
    represent,
    world_velocities,
)
from sm_fixtures import tiny_pool

from dreamnav.gpusim.rotations import bullet_euler_from_quat
from dreamnav.gpusim.sim import GpuSim

IDENT = (0.0, 0.0, 0.0, 1.0)


def yaw_quat(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def make_full(pos=(0.0, 0.0, 1.0), quat=IDENT, vel=(0.0, 0.0, 0.0), ang=(0.0, 0.0, 0.0),
              last_rpy=(0.0, 0.0, 0.0), integ=(0.0, 0.0, 0.0), yaw_target=0.0):
    return torch.tensor([[*pos, *quat, *vel, *ang, *last_rpy, *integ, yaw_target]], dtype=torch.float32)


def t(*values):
    return torch.tensor([list(values)], dtype=torch.float32)


def test_represent_identity_pose():
    assert (FULL, AUX, REP, PRED) == (20, 8, 15, 10)
    assert (DT_NAV, C_SUB, YAW_STEP) == (0.1, 25 / 48, 0.6 / 60)
    full = make_full(pos=(1.0, 2.0, 0.5), vel=(0.3, 0.0, 0.0), ang=(0.0, 0.0, 0.2),
                     last_rpy=(0.0, 0.0, -0.01), integ=(0.0, 0.0, 0.07), yaw_target=0.4)
    rep = represent(full)
    assert rep.shape == (1, 15) and rep.dtype == torch.float32
    expected = t(0.5, 0, 0, -1, 0.3, 0, 0, 0, 0, 0.2, 0.4, 0.07, 0, 0, 0.01)
    assert torch.allclose(rep, expected, atol=1e-6)
    aux = extract_aux(full)
    assert aux.shape == (1, 8)
    assert torch.equal(aux, t(1.0, 2.0, 0.5, 0, 0, 0, 1, 0.4))


def test_represent_yaw_90():
    full = make_full(quat=yaw_quat(math.pi / 2), vel=(0.0, 1.0, 0.0), ang=(1.0, 0.0, 0.0))
    rep = represent(full)
    assert torch.allclose(rep[0, 4:7], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)     # v_b = Rm^T vel
    assert torch.allclose(rep[0, 7:10], torch.tensor([0.0, -1.0, 0.0]), atol=1e-6)   # w_b = Rm^T ang_vel
    assert torch.allclose(rep[0, 1:4], torch.tensor([0.0, 0.0, -1.0]), atol=1e-6)


def test_yaw_err_wraps_drpy_does_not():
    full = make_full(quat=yaw_quat(3.1), last_rpy=(0.0, 0.0, -3.1), yaw_target=-3.1)
    rep = represent(full)
    assert abs(rep[0, 10].item() - (2 * math.pi - 6.2)) < 1e-5      # 0.0831853
    assert abs(rep[0, 14].item() - 6.2) < 1e-5
    assert torch.allclose(rep[0, 12:14], torch.zeros(2), atol=1e-6)


def test_quat_integrate_yaw():
    q = t(*IDENT)
    out = quat_integrate(q, t(0.0, 0.0, 1.0), 0.1)
    assert out.shape == (1, 4)
    assert torch.allclose(bullet_euler_from_quat(out), t(0.0, 0.0, 0.1), atol=1e-6)
    assert abs(out.norm().item() - 1.0) < 1e-6
    w = torch.zeros(1, 3, requires_grad=True)
    still = quat_integrate(q, w, 0.1)
    assert torch.allclose(still, q, atol=1e-7)
    still.sum().backward()
    assert torch.isfinite(w.grad).all()


def test_quat_integrate_is_world_frame_left_multiply():
    q = t(0.7071068, 0.0, 0.0, 0.7071068)       # roll +90 deg
    out = quat_integrate(q, t(0.0, 0.0, 1.0), 0.1)
    assert torch.allclose(out, t(0.706223, 0.035341, 0.035341, 0.706223), atol=1e-5)


def test_apply_prediction_zero_delta_is_constant_velocity():
    full = make_full(pos=(1.0, 2.0, 1.0), vel=(0.5, 0.0, 0.0), last_rpy=(-0.01, 0.02, -0.03),
                     integ=(0.0, 0.0, 0.07))
    aux, rep = extract_aux(full), represent(full)
    next_aux, next_rep = apply_prediction(aux, rep, torch.zeros(1, 10), torch.zeros(1))
    assert torch.allclose(next_aux[0, 0:3], torch.tensor([1.05, 2.0, 1.0]), atol=1e-6)
    assert torch.allclose(next_aux[0, 3:7], torch.tensor(IDENT), atol=1e-6)
    assert next_aux[0, 7].item() == 0.0
    assert abs(next_rep[0, 0].item() - 1.0) < 1e-6
    assert torch.allclose(next_rep[0, 4:7], torch.tensor([0.5, 0.0, 0.0]), atol=1e-6)
    assert abs(next_rep[0, 11].item() - 0.07) < 1e-7
    assert torch.allclose(next_rep[0, 12:15], torch.tensor([0.01, -0.02, 0.03]), atol=1e-7)


def test_apply_prediction_c_only_on_pose():
    full = make_full(pos=(1.0, 2.0, 1.0))
    aux, rep = extract_aux(full), represent(full)
    pred = torch.zeros(1, 10)
    pred[0, 0] = 0.48
    next_aux, next_rep = apply_prediction(aux, rep, pred, torch.zeros(1))
    assert abs((next_aux[0, 0] - aux[0, 0]).item() - 0.025) < 1e-6      # 25/48 * 0.48 * 0.1
    assert abs(next_rep[0, 4].item() - 0.48) < 1e-6                     # full delta on the velocity


def test_apply_prediction_yaw_target_six_steps():
    full = make_full(yaw_target=3.13)
    aux, rep = extract_aux(full), represent(full)
    next_aux, next_rep = apply_prediction(aux, rep, torch.zeros(1, 10), torch.ones(1))
    assert abs(next_aux[0, 7].item() - (-3.0931853)) < 5e-6            # wrap(3.13 + 6 * 0.01)
    assert abs(next_rep[0, 10].item() - (-3.0931853)) < 5e-6           # yaw stays 0
    half = apply_prediction(aux, rep, torch.zeros(1, 10), torch.full((1,), -0.5))[0]
    assert abs(half[0, 7].item() - 3.10) < 5e-6


def test_apply_prediction_reexpresses_velocity():
    full = make_full(pos=(1.0, 2.0, 1.0), vel=(1.0, 0.0, 0.0), ang=(0.0, 0.0, (math.pi / 2) / 0.1))
    aux, rep = extract_aux(full), represent(full)
    next_aux, next_rep = apply_prediction(aux, rep, torch.zeros(1, 10), torch.zeros(1))
    assert torch.allclose(bullet_euler_from_quat(next_aux[:, 3:7]), t(0.0, 0.0, math.pi / 2), atol=1e-5)
    assert torch.allclose(next_aux[0, 0:3], torch.tensor([1.1, 2.0, 1.0]), atol=1e-6)
    assert torch.allclose(next_rep[0, 4:7], torch.tensor([0.0, -1.0, 0.0]), atol=1e-5)
    assert torch.allclose(next_rep[0, 7:10], torch.tensor([0.0, 0.0, (math.pi / 2) / 0.1]), atol=1e-4)
    assert abs(next_rep[0, 10].item() - (-math.pi / 2)) < 1e-5        # yaw_err' = wrap(0 - pi/2)


def test_apply_prediction_returns_aux_first():
    full = make_full().repeat(3, 1)
    out = apply_prediction(extract_aux(full), represent(full), torch.zeros(3, 10), torch.zeros(3))
    assert isinstance(out, tuple) and len(out) == 2
    assert out[0].shape == (3, 8) and out[1].shape == (3, 15)


def test_loss_blocks_groups_and_weights():
    assert LOSS_GROUPS == (("root_pos", 3, 0.01), ("root_ori", 9, 0.02), ("int_yaw", 1, 1.0), ("drpy", 3, 0.01))
    full = torch.cat([make_full(), make_full(pos=(1.0, 2.0, 0.5), quat=yaw_quat(0.1), last_rpy=(0.01, 0.02, 0.03),
                                             integ=(0.0, 0.0, 0.07))])
    aux, rep = extract_aux(full), represent(full)
    blocks = loss_blocks(rep, aux)
    assert list(blocks) == [g[0] for g in LOSS_GROUPS]
    assert [blocks[g[0]].shape for g in LOSS_GROUPS] == [(2, g[1]) for g in LOSS_GROUPS]
    assert torch.equal(blocks["root_pos"], aux[:, 0:3])
    assert torch.equal(blocks["int_yaw"], rep[:, 11:12])
    assert torch.equal(blocks["drpy"], rep[:, 12:15])
    gap = ((blocks["root_ori"][1] - blocks["root_ori"][0]) ** 2).sum().item()
    assert abs(gap - 2 * (1 - math.cos(0.1))) < 1e-6


def test_roundtrip_represent_world_velocities():
    g = torch.Generator().manual_seed(0)
    full = torch.randn(64, 20, generator=g)
    full[:, 3:7] = full[:, 3:7] / full[:, 3:7].norm(dim=-1, keepdim=True)
    vel, ang = world_velocities(extract_aux(full), represent(full))
    assert torch.allclose(vel, full[:, 7:10], atol=1e-5)
    assert torch.allclose(ang, full[:, 10:13], atol=1e-5)


def test_full_from_sim_layout():
    sim = GpuSim(tiny_pool(), 2, "cpu", dtype=torch.float64)
    sim.reset()
    action = torch.tensor([[0.5, -0.3, 0.2, 1.0]] * 2, dtype=torch.float32)
    for _ in range(3):
        sim.step(action)
    assert sim.pid.last_rpy.abs().max() > 1e-4
    assert sim.pid.integral_rpy_e.abs().max() > 1e-4
    assert not torch.allclose(sim.pid.last_rpy, sim.pid.integral_rpy_e, atol=1e-4)
    full = full_from_sim(sim)
    assert full.shape == (2, 20) and full.dtype == torch.float32 and not full.requires_grad
    assert torch.equal(full[:, 0:3], sim.rigid.pos.float())
    assert torch.equal(full[:, 3:7], sim.rigid.quat.float())
    assert torch.equal(full[:, 7:10], sim.rigid.vel.float())
    assert torch.equal(full[:, 10:13], sim.rigid.ang_vel.float())
    assert torch.equal(full[:, 13:16], sim.pid.last_rpy.float())
    assert torch.equal(full[:, 16:19], sim.pid.integral_rpy_e.float())
    assert torch.equal(full[:, 19], sim.yaw_target.float())


def test_grad_through_apply_prediction():
    # Plan erratum: pos' does not depend on dw_b (Rm is the old attitude), so the dw_b gradient is taken on q'.
    full = make_full(quat=yaw_quat(0.3), vel=(0.4, -0.2, 0.1), ang=(0.1, 0.2, -0.3)).repeat(2, 1)
    aux, rep = extract_aux(full), represent(full)
    pred = torch.zeros(2, 10, requires_grad=True)
    next_aux, next_rep = apply_prediction(aux, rep, pred, torch.zeros(2))
    g_pos = torch.autograd.grad(next_aux[:, 0:3].sum(), pred, retain_graph=True)[0]
    g_quat = torch.autograd.grad(next_aux[:, 3:7].sum(), pred, retain_graph=True)[0]
    g_rep = torch.autograd.grad(next_rep.sum(), pred)[0]
    assert (g_pos[:, 0:3].abs() > 1e-4).any(dim=1).all()
    assert (g_quat[:, 3:6].abs() > 1e-4).any(dim=1).all()
    assert torch.isfinite(g_pos).all() and torch.isfinite(g_quat).all() and torch.isfinite(g_rep).all()
    assert (g_rep[:, 6:10] == 1.0).all()        # d_int_yaw and d_drpy enter additively, without c
