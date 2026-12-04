"""Phase 12r T4: fit the gpusim rigid-body conventions against single PyBullet steps (E2).

Usage (WSL): $PY scripts/p12r/e2_fit.py [--n 2000] [--seed 0]
Prints one row per distinct Conventions variant: max |dpos|, |dv|, |dw| and the max quaternion angle.
"""
import argparse
import itertools

import numpy as np
import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim.dynamics import Conventions, RigidState, physics_step
from dreamnav.gpusim.oracle import BulletOracle

STRICT = (1e-9, 1e-8, 1e-7, 1e-8)
FALLBACK = (1e-7, 1e-6, 1e-5, 1e-7)


def _quat_axis_angle(axis, angle):
    return np.concatenate([axis * np.sin(angle / 2)[:, None], np.cos(angle / 2)[:, None]], axis=1)


def _qmul(a, b):
    ax, ay, az, aw = a.T
    bx, by, bz, bw = b.T
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=1)


def sample_states(n, rng):
    """E2 fit distribution: 1 m cube at z=1.5, tilt <= 60 deg, |v| <= 2 m/s, |w| <= 10 rad/s; RPM 90/10 split."""
    pos = rng.uniform(-0.5, 0.5, (n, 3)) + np.array([0.0, 0.0, 1.5])
    yaw = rng.uniform(-np.pi, np.pi, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    tilt = rng.uniform(0, np.deg2rad(60), n)
    q_yaw = _quat_axis_angle(np.tile([0.0, 0.0, 1.0], (n, 1)), yaw)
    q_tilt = _quat_axis_angle(np.stack([np.cos(phi), np.sin(phi), np.zeros(n)], axis=1), tilt)
    quat = _qmul(q_yaw, q_tilt)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)

    def ball(r):
        d = rng.normal(size=(n, 3))
        return d / np.linalg.norm(d, axis=1, keepdims=True) * (r * rng.uniform(0, 1, n) ** (1 / 3))[:, None]

    vel, ang = ball(2.0), ball(10.0)
    rpm = rng.uniform(9440, 21666, (n, 4))
    tail = rng.uniform(0, 1, n) < 0.10
    lo = rng.uniform(0, 1, (n, 4)) < 9440 / (9440 + (C.MAX_RPM - 21666))  # rest of [0, MAX_RPM], by length
    rest = np.where(lo, rng.uniform(0, 9440, (n, 4)), rng.uniform(21666, C.MAX_RPM, (n, 4)))
    rpm[tail] = rest[tail]
    return pos, quat, vel, ang, rpm


def bullet_targets(pos, quat, vel, ang, rpm):
    o = BulletOracle()
    out = {k: np.empty((len(pos), d)) for k, d in [("pos", 3), ("quat", 4), ("vel", 3), ("ang_vel", 3)]}
    for i in range(len(pos)):
        o.set_body(pos[i], quat[i], vel[i], ang[i])
        r = o.physics_step(rpm[i])
        for k in out:
            out[k][i] = r[k]
    o.close()
    return out


def quat_angle(a, b):
    """Rotation angle between unit quaternions (xyzw), sign-insensitive, accurate near zero."""
    rel = _qmul(np.concatenate([-a[:, :3], a[:, 3:]], axis=1), b)
    return 2 * np.arctan2(np.linalg.norm(rel[:, :3], axis=1), np.abs(rel[:, 3]))


def errors(pos, quat, vel, ang, rpm, want, conv):
    t = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    s = physics_step(RigidState(t(pos), t(quat), t(vel), t(ang)), t(rpm), conv)
    return (np.abs(s.pos.numpy() - want["pos"]).max(axis=1), np.abs(s.vel.numpy() - want["vel"]).max(axis=1),
            np.abs(s.ang_vel.numpy() - want["ang_vel"]).max(axis=1), quat_angle(s.quat.numpy(), want["quat"]))


def variants():
    for norm, frame, gyro, qu, pu in itertools.product(["vector", "component"], ["body", "world"], [True, False],
                                                       ["bullet_expmap", "first_order"], ["new_vel", "old_vel"]):
        if norm == "vector" and frame == "world":
            continue  # vector-norm damping is rotation-equivariant: same as body
        yield Conventions(norm, frame, gyro, qu, pu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    states = sample_states(a.n, rng)
    want = bullet_targets(*states)
    rows = []
    for conv in variants():
        e = [x.max() for x in errors(*states, want, conv)]
        rows.append((conv, e))
    rows.sort(key=lambda r: tuple(v / b for v, b in zip(r[1], STRICT))[::-1])
    print("| norm | frame | gyro | quat_update | position_uses | max dpos m | max dv m/s | max dw rad/s | max dq rad | bound |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for conv, e in rows:
        bound = "strict" if all(v <= b for v, b in zip(e, STRICT)) else (
            "fallback" if all(v <= b for v, b in zip(e, FALLBACK)) else "-")
        print(f"| {conv.damping_norm} | {conv.damping_frame} | {conv.gyro} | {conv.quat_update} | {conv.position_uses} | "
              + " | ".join(f"{v:.2e}" for v in e) + f" | {bound} |")


if __name__ == "__main__":
    main()
