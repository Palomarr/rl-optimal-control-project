"""Stratified synthetic input samplers for the gpusim equivalence tests (phase 12r; T5 owns pid_strata)."""
import numpy as np
from scipy.spatial.transform import Rotation


def pid_strata(stratum, n, seed):
    """E1 PID inputs: stratum in {"nominal", "clips", "yaw_cross", "tilt"}.

    Returns (pos, quat, vel, last_rpy, integral_rpy_e, target_vel, target_yaw, target_yaw_rate) as numpy arrays.
    """
    rng = np.random.default_rng(seed)
    e = np.column_stack([rng.uniform(-.3, .3, n), rng.uniform(-.3, .3, n), rng.uniform(-np.pi, np.pi, n)])
    last = e + rng.normal(0, .01, (n, 3))
    irpy = np.column_stack([rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.uniform(-50, 50, n)])
    tv = rng.uniform(-1, 1, (n, 3)) * [.8, .8, .4]
    yaw_t, rate = rng.uniform(-np.pi, np.pi, n), rng.uniform(-.6, .6, n)
    vel = rng.uniform(-1.2, 1.2, (n, 3))
    if stratum == "clips":       # torque and PWM clips and integral clips active
        last = e + rng.choice([-1, 1], (n, 3)) * rng.uniform(.2, .5, (n, 3))
        irpy = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-3, 3, n), rng.uniform(-3000, 3000, n)])
        tv = rng.uniform(-6, 6, (n, 3))
    elif stratum == "yaw_cross":  # yaw crossing +-pi between last_rpy and cur
        e[:, 2] = np.pi - rng.uniform(0, .02, n); last[:, 2] = -np.pi + rng.uniform(0, .02, n)
        flip = rng.random(n) < .5; e[flip, 2] *= -1; last[flip, 2] *= -1
    elif stratum == "tilt":
        e[:, :2] = rng.choice([-1, 1], (n, 2)) * rng.uniform(np.deg2rad(30), np.deg2rad(80), (n, 2))
    quat = Rotation.from_euler("xyz", e).as_quat()
    pos = rng.uniform(-3, 3, (n, 3)); pos[:, 2] = rng.uniform(.3, 2.7, n)
    return pos, quat, vel, last, irpy, tv, yaw_t, rate
