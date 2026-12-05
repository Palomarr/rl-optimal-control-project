"""Batched torch ports of Bullet and scipy rotation helpers (quaternions are xyzw, scalar last)."""

from __future__ import annotations

import math

import torch


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Port of Bullet ``btMatrix3x3::setRotation`` (xyzw, row-major)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    d = x * x + y * y + z * z + w * w
    s = 2.0 / d
    xs, ys, zs = x * s, y * s, z * s
    wx, wy, wz = w * xs, w * ys, w * zs
    xx, xy, xz = x * xs, x * ys, x * zs
    yy, yz, zz = y * ys, y * zs, z * zs
    r00 = 1.0 - (yy + zz)
    r01 = xy - wz
    r02 = xz + wy
    r10 = xy + wz
    r11 = 1.0 - (xx + zz)
    r12 = yz - wx
    r20 = xz - wy
    r21 = yz + wx
    r22 = 1.0 - (xx + yy)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def bullet_euler_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Port of PyBullet ``getEulerFromQuaternion``; returns (roll, pitch, yaw)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sarg = -2.0 * (x * z - w * y)
    half_pi = math.pi / 2.0
    low = torch.stack(
        [
            torch.zeros_like(x),
            torch.full_like(x, -half_pi),
            2.0 * torch.atan2(x, -y),
        ],
        dim=-1,
    )
    high = torch.stack(
        [
            torch.zeros_like(x),
            torch.full_like(x, half_pi),
            2.0 * torch.atan2(-x, y),
        ],
        dim=-1,
    )
    roll = torch.atan2(2.0 * (y * z + w * x), w * w - x * x - y * y + z * z)
    pitch = torch.asin(sarg.clamp(-1.0, 1.0))
    yaw = torch.atan2(2.0 * (x * y + w * z), w * w + x * x - y * y - z * z)
    regular = torch.stack([roll, pitch, yaw], dim=-1)
    out = torch.where((sarg <= -0.99999)[..., None], low, regular)
    return torch.where((sarg >= 0.99999)[..., None], high, out)


def _scipy_quat_from_matrix(R: torch.Tensor) -> torch.Tensor:
    """Port of scipy 1.18.1 ``Rotation._from_matrix_orthogonal`` (xyzw)."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    decision = torch.stack(
        [R[..., 0, 0], R[..., 1, 1], R[..., 2, 2], trace], dim=-1
    )
    choice = torch.argmax(decision, dim=-1, keepdim=True)
    case0 = torch.stack(
        [
            1.0 - trace + 2.0 * R[..., 0, 0],
            R[..., 1, 0] + R[..., 0, 1],
            R[..., 2, 0] + R[..., 0, 2],
            R[..., 2, 1] - R[..., 1, 2],
        ],
        dim=-1,
    )
    case1 = torch.stack(
        [
            R[..., 1, 0] + R[..., 0, 1],
            1.0 - trace + 2.0 * R[..., 1, 1],
            R[..., 2, 1] + R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
        ],
        dim=-1,
    )
    case2 = torch.stack(
        [
            R[..., 2, 0] + R[..., 0, 2],
            R[..., 2, 1] + R[..., 1, 2],
            1.0 - trace + 2.0 * R[..., 2, 2],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    )
    case3 = torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
            1.0 + trace,
        ],
        dim=-1,
    )
    quat = torch.where(
        choice == 0, case0, torch.where(choice == 1, case1, torch.where(choice == 2, case2, case3))
    )
    return quat / quat.norm(dim=-1, keepdim=True)


def _scipy_euler_xyz_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Port of scipy 1.18.1 ``as_euler('XYZ')`` + ``_get_angles`` (intrinsic XYZ)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    a = w - y
    b = z - x
    c = y + w
    d = -x - z
    eps = 1e-7
    half_sum = torch.atan2(b, a)
    half_diff = torch.atan2(d, c)
    angle_second = 2.0 * torch.atan2(torch.hypot(c, d), torch.hypot(a, b))
    case1 = angle_second.abs() <= eps
    case2 = (angle_second - math.pi).abs() <= eps
    case0 = ~(case1 | case2)
    # angles[0] is first set (gimbal value), then read back into a3 for non-case0 lanes.
    angle_first = torch.where(case1, 2.0 * half_sum, 2.0 * half_diff)
    angle_third = torch.where(case0, half_sum - half_diff, torch.zeros_like(x))
    a3 = torch.where(case0, half_sum + half_diff, angle_first)
    a3 = a3 * -1.0
    angle_second = angle_second - math.pi / 2.0
    angles = torch.stack([a3, angle_second, angle_third], dim=-1)
    return torch.remainder(angles + math.pi, 2.0 * math.pi) - math.pi


def scipy_euler_xyz_from_matrix(R: torch.Tensor) -> torch.Tensor:
    """Equals scipy 1.18.1 ``Rotation.from_matrix(R).as_euler('XYZ')`` (intrinsic XYZ)."""
    return _scipy_euler_xyz_from_quat(_scipy_quat_from_matrix(R))


def _elementary_quat(angle: torch.Tensor, axis: int) -> torch.Tensor:
    q = angle.new_zeros(angle.shape + (4,))
    q[..., 3] = torch.cos(angle / 2.0)
    q[..., axis] = torch.sin(angle / 2.0)
    return q


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product a⊗b in xyzw (identical to scipy ``compose_quat``)."""
    p0, p1, p2, p3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    q0, q1, q2, q3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    cx = p1 * q2 - p2 * q1
    cy = p2 * q0 - p0 * q2
    cz = p0 * q1 - p1 * q0
    return torch.stack(
        [
            p3 * q0 + q3 * p0 + cx,
            p3 * q1 + q3 * p1 + cy,
            p3 * q2 + q3 * p2 + cz,
            p3 * q3 - p0 * q0 - p1 * q1 - p2 * q2,
        ],
        dim=-1,
    )


def scipy_quat_from_euler_xyz(e: torch.Tensor) -> torch.Tensor:
    """Equals scipy 1.18.1 ``Rotation.from_euler('XYZ', e).as_quat()`` (xyzw, no canonical sign)."""
    q = _elementary_quat(e[..., 0], 0)
    q = quat_mul(q, _elementary_quat(e[..., 1], 1))
    q = quat_mul(q, _elementary_quat(e[..., 2], 2))
    return q


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True)


def rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """World vector after applying R(q): ``(quat_to_matrix(q) @ v)[..., :]``."""
    return (quat_to_matrix(q) @ v[..., None])[..., 0]
