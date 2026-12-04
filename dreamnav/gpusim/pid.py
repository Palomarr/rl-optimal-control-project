"""Batched port of DSLPIDControl (dreamnav.gpusim.pid)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim.rotations import (bullet_euler_from_quat, quat_normalize, quat_to_matrix,
                                       scipy_euler_xyz_from_matrix, scipy_quat_from_euler_xyz)


@dataclass
class PIDState:
    last_rpy: torch.Tensor        # [N,3]
    integral_rpy_e: torch.Tensor  # [N,3]
    integral_pos_e: torch.Tensor  # [N,3]

    @classmethod
    def zeros(cls, n, dtype=torch.float32, device="cpu") -> PIDState:
        z = lambda: torch.zeros(n, 3, dtype=dtype, device=device)  # noqa: E731
        return cls(z(), z(), z())

    def clone(self) -> PIDState:
        return PIDState(self.last_rpy.clone(), self.integral_rpy_e.clone(),
                        self.integral_pos_e.clone())

    def where(self, mask, other) -> PIDState:
        m = mask[:, None]
        return PIDState(
            torch.where(m, self.last_rpy, other.last_rpy),
            torch.where(m, self.integral_rpy_e, other.integral_rpy_e),
            torch.where(m, self.integral_pos_e, other.integral_pos_e),
        )


def compute_control(pid, pos, quat, vel, target_vel, target_yaw, target_yaw_rate):
    dt = C.CTRL_DT
    t = lambda v: torch.tensor(v, dtype=pos.dtype, device=pos.device)  # noqa: E731
    P_FOR, I_FOR, D_FOR = t(C.P_COEFF_FOR), t(C.I_COEFF_FOR), t(C.D_COEFF_FOR)
    P_TOR, I_TOR, D_TOR = t(C.P_COEFF_TOR), t(C.I_COEFF_TOR), t(C.D_COEFF_TOR)
    MIX = t(C.MIXER_MATRIX)                                   # [4,3]

    # ---- _dslPIDPositionControl ----
    cur_rotation = quat_to_matrix(quat)                       # [N,3,3]
    target_pos = pos
    pos_e = target_pos - pos
    vel_e = target_vel - vel
    integral_pos_e = pid.integral_pos_e + pos_e * dt
    integral_pos_e = torch.clamp(integral_pos_e, -2., 2.)
    integral_pos_e = torch.cat([
        integral_pos_e[..., :2],
        torch.clamp(integral_pos_e[..., 2:], -0.15, 0.15),
    ], dim=-1)
    target_thrust = (P_FOR * pos_e + I_FOR * integral_pos_e + D_FOR * vel_e
                     + t((0, 0, C.GRAVITY)))
    scalar_thrust = torch.clamp(
        (target_thrust * cur_rotation[..., :, 2]).sum(dim=-1), min=0.)
    thrust = (torch.sqrt(scalar_thrust / (4 * C.KF)) - C.PWM2RPM_CONST) / C.PWM2RPM_SCALE  # [N]
    target_z_ax = target_thrust / target_thrust.norm(dim=-1, keepdim=True)
    target_rpy = torch.stack([torch.zeros_like(target_yaw), torch.zeros_like(target_yaw),
                              target_yaw], dim=-1)
    target_rpy_rates = torch.stack([torch.zeros_like(target_yaw_rate),
                                    torch.zeros_like(target_yaw_rate),
                                    target_yaw_rate], dim=-1)
    target_x_c = torch.stack([torch.cos(target_rpy[..., 2]),
                              torch.sin(target_rpy[..., 2]),
                              torch.zeros_like(target_rpy[..., 2])], dim=-1)
    cross_zx = torch.cross(target_z_ax, target_x_c, dim=-1)
    target_y_ax = cross_zx / cross_zx.norm(dim=-1, keepdim=True)
    target_x_ax = torch.cross(target_y_ax, target_z_ax, dim=-1)
    target_rotation = torch.stack([target_x_ax, target_y_ax, target_z_ax], dim=-1)
    target_euler = scipy_euler_xyz_from_matrix(target_rotation)  # [N,3]

    # ---- _dslPIDAttitudeControl(thrust, quat, target_euler, target_rpy_rates) ----
    cur_rotation = quat_to_matrix(quat)
    cur_rpy = bullet_euler_from_quat(quat)
    target_quat = scipy_quat_from_euler_xyz(target_euler)
    w, x, y, z = target_quat.unbind(-1)
    target_rotation = quat_to_matrix(quat_normalize(torch.stack([w, x, y, z], dim=-1)))
    rot_matrix_e = (target_rotation.transpose(-1, -2) @ cur_rotation
                    - cur_rotation.transpose(-1, -2) @ target_rotation)
    rot_e = torch.stack([rot_matrix_e[..., 2, 1], rot_matrix_e[..., 0, 2],
                         rot_matrix_e[..., 1, 0]], dim=-1)
    rpy_rates_e = target_rpy_rates - (cur_rpy - pid.last_rpy) / dt
    last_rpy = cur_rpy
    integral_rpy_e = pid.integral_rpy_e - rot_e * dt
    integral_rpy_e = torch.clamp(integral_rpy_e, -1500., 1500.)
    integral_rpy_e = torch.cat([
        torch.clamp(integral_rpy_e[..., :2], -1., 1.),
        integral_rpy_e[..., 2:],
    ], dim=-1)
    target_torques = -P_TOR * rot_e + D_TOR * rpy_rates_e + I_TOR * integral_rpy_e
    target_torques = torch.clamp(target_torques, -3200, 3200)
    pwm = thrust[:, None] + (MIX @ target_torques[..., None])[..., 0]   # [N,4]
    pwm = torch.clamp(pwm, C.MIN_PWM, C.MAX_PWM)
    rpm = C.PWM2RPM_SCALE * pwm + C.PWM2RPM_CONST
    return rpm, PIDState(last_rpy, integral_rpy_e, integral_pos_e)
