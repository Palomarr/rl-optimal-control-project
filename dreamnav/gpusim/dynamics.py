"""Batched rigid-body dynamics step for the gpusim quadrotor (phase 12r T3)."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim.rotations import quat_mul, quat_normalize, quat_to_matrix


@dataclass
class RigidState:
    pos: torch.Tensor      # [N,3] world
    quat: torch.Tensor     # [N,4] xyzw, body->world
    vel: torch.Tensor      # [N,3] world
    ang_vel: torch.Tensor  # [N,3] world

    def clone(self) -> RigidState:
        return RigidState(self.pos.clone(), self.quat.clone(), self.vel.clone(), self.ang_vel.clone())

    def where(self, mask, other) -> RigidState:
        # rows from self where mask (Tensor[N] bool), else from other
        m = mask[:, None]
        return RigidState(torch.where(m, self.pos, other.pos), torch.where(m, self.quat, other.quat),
                          torch.where(m, self.vel, other.vel), torch.where(m, self.ang_vel, other.ang_vel))


# Defaults frozen by T4: the only variant inside the strict E2 bound (part1-results.md §E2-fit).
@dataclass(frozen=True)
class Conventions:
    damping_norm: str = "vector"           # "vector" | "component"
    damping_frame: str = "body"            # "body" | "world"
    gyro: bool = True
    quat_update: str = "bullet_expmap"     # "bullet_expmap" | "first_order"
    position_uses: str = "new_vel"         # "new_vel" | "old_vel"


def motor_wrench(quat, rpm, force_quat=None):
    """Return (force_world [N,3], torque_body [N,3]) from propeller RPMs [N,4].

    force_quat (phase 12r T11): the orientation PyBullet uses to turn the LINK_FRAME prop forces and yaw torque
    into the world frame, i.e. the links' cached world transform, which is the pose at the START of the previous
    physics substep (it equals quat right after a reset or resetBasePositionAndOrientation). None means quat.
    """
    x = quat
    rpm = rpm.clamp(0, C.MAX_RPM)
    f = C.KF * rpm ** 2  # [N,4] thrust per prop, along body +z
    fz = f.sum(-1)
    if force_quat is not None:
        R = quat_to_matrix(quat)
        R_force = quat_to_matrix(force_quat)
        M = R.transpose(-1, -2) @ R_force  # force frame expressed in the current body frame
        d = M[..., :, 2]  # body-frame direction of the prop forces, [N,3]
        P = torch.tensor(C.PROP_POS, dtype=x.dtype, device=x.device)  # [4,3]
        tz = (torch.tensor(C.YAW_TORQUE_SIGN, dtype=x.dtype, device=x.device) * C.KM * rpm ** 2).sum(-1)
        force_world = R_force[..., :, 2] * fz[..., None]
        torque_body = torch.cross(f @ P, d, dim=-1) + d * tz[..., None]
        return force_world, torque_body
    force_body = torch.stack([torch.zeros_like(fz), torch.zeros_like(fz), fz], dim=-1)
    R = quat_to_matrix(quat)
    force_world = (R @ force_body[..., None])[..., 0]
    P = torch.tensor(C.PROP_POS, dtype=x.dtype, device=x.device)  # [4,3]
    # torque of each prop force (0,0,f_i) applied at P_i: P_i x (0,0,f_i) = (P_i.y*f_i, -P_i.x*f_i, 0)
    tx = (P[:, 1] * f).sum(-1)
    ty = (-P[:, 0] * f).sum(-1)
    tz = (torch.tensor(C.YAW_TORQUE_SIGN, dtype=x.dtype, device=x.device) * C.KM * rpm ** 2).sum(-1)
    torque_body = torch.stack([tx, ty, tz], dim=-1)
    return force_world, torque_body


def _damping(u, k1, k2, conv, R):
    """Damping term for a [N,3] world-frame velocity u, returned in the world frame."""
    if conv.damping_frame == "body":
        x = (R.transpose(-1, -2) @ u[..., None])[..., 0]
    else:
        x = u
    if conv.damping_norm == "vector":
        d = x * (k1 + k2 * x.norm(dim=-1, keepdim=True))
    else:  # "component"
        d = x * (k1 + k2 * x.abs())
    if conv.damping_frame == "body":
        d = (R @ d[..., None])[..., 0]  # back to world
    return d


def physics_step(s: RigidState, rpm, conv: Conventions = Conventions(), force_quat=None) -> RigidState:  # noqa: B008
    """Advance the rigid state by one fixed physics step (C.PHYS_DT). force_quat: see motor_wrench."""
    dt = C.PHYS_DT
    x = s.pos
    R = quat_to_matrix(s.quat)
    J = torch.tensor(C.J, dtype=x.dtype, device=x.device)  # diagonal inertia, [3]

    force_world, torque_body = motor_wrench(s.quat, rpm, force_quat)

    # linear (world frame)
    a = (force_world / C.M
         + torch.tensor([0.0, 0.0, -C.GRAVITY_ACC], dtype=x.dtype, device=x.device)
         - _damping(s.vel, C.DAMP_LIN_K1, C.DAMP_LIN_K2, conv, R))
    v_new = s.vel + a * dt

    # angular: compute in the BODY frame
    w_b = (R.transpose(-1, -2) @ s.ang_vel[..., None])[..., 0]  # [N,3]
    gyro_term = torch.cross(w_b, J * w_b, dim=-1)  # w x (J w); J diagonal so J w = J * w
    if not conv.gyro:
        gyro_term = torch.zeros_like(gyro_term)
    alpha_b = (torque_body - gyro_term) / J
    alpha_w = (R @ alpha_b[..., None])[..., 0] - _damping(s.ang_vel, C.DAMP_ANG_K1, C.DAMP_ANG_K2, conv, R)
    w_new = s.ang_vel + alpha_w * dt  # world frame

    # position
    pos_new = s.pos + (v_new if conv.position_uses == "new_vel" else s.vel) * dt

    # orientation, using the NEW angular velocity, expressed in the body frame of the OLD orientation
    wb = (R.transpose(-1, -2) @ w_new[..., None])[..., 0]  # [N,3]
    if conv.quat_update == "bullet_expmap":
        ang = wb.norm(dim=-1, keepdim=True)  # [N,1]
        taylor = wb * (0.5 * dt - (dt ** 3) * 0.020833333333 * ang * ang)
        safe = torch.where(ang < 0.001, torch.ones_like(ang), ang)  # avoid 0/0 in the unselected lane
        exact = wb * (torch.sin(0.5 * ang * dt) / safe)
        axis = torch.where(ang < 0.001, taylor, exact)  # [N,3]; condition is [N,1], broadcasts over 3
        dq = torch.cat([axis, torch.cos(0.5 * ang * dt)], dim=-1)  # [N,4] xyzw
        q_new = quat_normalize(quat_mul(s.quat, dq))
    else:  # "first_order"
        dq = torch.cat([wb, torch.zeros_like(wb[..., :1])], dim=-1)  # pure quaternion (wb, 0)
        q_new = quat_normalize(s.quat + 0.5 * quat_mul(s.quat, dq) * dt)

    return RigidState(pos_new, q_new, v_new, w_new)


@contextlib.contextmanager
def gpusim_precision():
    saved = (torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    try:
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision = saved
