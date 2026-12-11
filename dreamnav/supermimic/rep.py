"""State representation and one-step integrator for the SuperMimic reproduction (phase 12r Part 2 T2)."""

import math

import torch

from dreamnav.gpusim.rotations import (
    bullet_euler_from_quat,
    quat_mul,
    quat_normalize,
    quat_to_matrix,
)

FULL, AUX, REP, PRED = 20, 8, 15, 10
DT_NAV, C_SUB, YAW_STEP = 0.1, 25 / 48, 0.6 / 60
LOSS_GROUPS = (("root_pos", 3, 0.01), ("root_ori", 9, 0.02), ("int_yaw", 1, 1.0), ("drpy", 3, 0.01))


def wrap(x):
    return torch.remainder(x + math.pi, 2 * math.pi) - math.pi


def _to_body(Rm, v):
    return (Rm.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)


def _to_world(Rm, v):
    return (Rm @ v.unsqueeze(-1)).squeeze(-1)


def _gravity_body(Rm):
    return -Rm[..., 2, :]


def full_from_sim(sim):
    """[n, 20] float32, detached: pos, quat (xyzw), vel, ang_vel (world), last_rpy, integral_rpy_e, yaw_target."""
    parts = [sim.rigid.pos, sim.rigid.quat, sim.rigid.vel, sim.rigid.ang_vel, sim.pid.last_rpy,
             sim.pid.integral_rpy_e, sim.yaw_target.unsqueeze(-1)]
    return torch.cat([p.detach().to(torch.float32) for p in parts], dim=-1)


def represent(full):
    """[..., 20] -> [..., 15]: z, g_b, v_b, w_b, yaw_err, int_yaw, drpy."""
    q = full[..., 3:7]
    Rm = quat_to_matrix(q)
    e = bullet_euler_from_quat(q)
    return torch.cat([
        full[..., 2:3],
        _gravity_body(Rm),
        _to_body(Rm, full[..., 7:10]),
        _to_body(Rm, full[..., 10:13]),
        wrap(full[..., 19:20] - e[..., 2:3]),
        full[..., 18:19],
        e - full[..., 13:16],
    ], dim=-1)


def extract_aux(full):
    """[..., 20] -> [..., 8]: pos, quat, yaw_target."""
    return torch.cat([full[..., 0:7], full[..., 19:20]], dim=-1)


def quat_integrate(q, w_world, dt):
    om = w_world * dt
    n = torch.sqrt((om ** 2).sum(-1, keepdim=True) + 1e-8)
    dq = torch.cat([torch.sin(n / 2) * om / n, torch.cos(n / 2)], dim=-1)
    return quat_normalize(quat_mul(dq, q))


def apply_prediction(aux, rep, pred, clipped_a3):
    """aux [..., 8], rep [..., 15], pred [..., 10], clipped_a3 [...] -> (next_aux, next_rep)."""
    pos, q, yt = aux[..., 0:3], aux[..., 3:7], aux[..., 7]
    v_b, w_b = rep[..., 4:7], rep[..., 7:10]
    dv_b, dw_b = pred[..., 0:3], pred[..., 3:6]
    Rm = quat_to_matrix(q)
    v_w = _to_world(Rm, v_b + dv_b)
    w_w = _to_world(Rm, w_b + dw_b)
    pos_n = pos + _to_world(Rm, v_b + C_SUB * dv_b) * DT_NAV
    q_n = quat_integrate(q, _to_world(Rm, w_b + C_SUB * dw_b), DT_NAV)
    for _ in range(6):
        yt = wrap(yt + clipped_a3 * YAW_STEP)
    Rn = quat_to_matrix(q_n)
    yaw_n = bullet_euler_from_quat(q_n)[..., 2]
    next_aux = torch.cat([pos_n, q_n, yt.unsqueeze(-1)], dim=-1)
    next_rep = torch.cat([
        pos_n[..., 2:3],
        _gravity_body(Rn),
        _to_body(Rn, v_w),
        _to_body(Rn, w_w),
        wrap(yt - yaw_n).unsqueeze(-1),
        rep[..., 11:12] + pred[..., 6:7],
        rep[..., 12:15] + pred[..., 7:10],
    ], dim=-1)
    return next_aux, next_rep


def loss_blocks(rep, aux):
    return {
        "root_pos": aux[..., 0:3],
        "root_ori": quat_to_matrix(aux[..., 3:7]).flatten(-2) * math.sqrt(0.5),
        "int_yaw": rep[..., 11:12],
        "drpy": rep[..., 12:15],
    }


def world_velocities(aux, rep):
    Rm = quat_to_matrix(aux[..., 3:7])
    return _to_world(Rm, rep[..., 4:7]), _to_world(Rm, rep[..., 7:10])
