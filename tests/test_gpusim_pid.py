import numpy as np
import pytest
import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim.oracle import BulletOracle
from dreamnav.gpusim.pid import PIDState, compute_control
from dreamnav.gpusim.strata import pid_strata as sample

TOL = 1e-6 * C.MAX_RPM


@pytest.mark.parametrize("stratum", ["nominal", "clips", "yaw_cross", "tilt"])
def test_e1_pid_matches_dslpid(stratum):
    o = BulletOracle()
    pos, quat, vel, last, irpy, tv, yaw_t, rate = sample(stratum, 500, {"nominal": 1, "clips": 2, "yaw_cross": 3, "tilt": 4}[stratum])
    want = np.array([o.pid(pos[i], quat[i], vel[i], np.zeros(3), last[i], irpy[i], np.zeros(3), tv[i], yaw_t[i], rate[i])[0]
                     for i in range(len(pos))])
    t = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    rpm, new = compute_control(PIDState(t(last), t(irpy), torch.zeros(len(pos), 3, dtype=torch.float64)),
                               t(pos), t(quat), t(vel), t(tv), t(yaw_t), t(rate))
    assert np.abs(rpm.numpy() - want).max() <= TOL
    o.close()


def test_pid_state_update_matches_dslpid():
    o = BulletOracle()
    pos, quat, vel, last, irpy, tv, yaw_t, rate = sample("clips", 200, 5)
    t = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    _, new = compute_control(PIDState(t(last), t(irpy), torch.zeros(200, 3, dtype=torch.float64)),
                             t(pos), t(quat), t(vel), t(tv), t(yaw_t), t(rate))
    for i in range(200):
        _, l2, ir2, ip2 = o.pid(pos[i], quat[i], vel[i], np.zeros(3), last[i], irpy[i], np.zeros(3), tv[i], yaw_t[i], rate[i])
        assert np.allclose(new.last_rpy[i].numpy(), l2, atol=1e-12)
        assert np.allclose(new.integral_rpy_e[i].numpy(), ir2, atol=1e-9)
        assert np.allclose(new.integral_pos_e[i].numpy(), ip2, atol=1e-12)
    o.close()


def test_clip_stratum_actually_hits_clips():
    pos, quat, vel, last, irpy, tv, yaw_t, rate = sample("clips", 500, 2)
    o = BulletOracle()
    rpms = np.array([o.pid(pos[i], quat[i], vel[i], np.zeros(3), last[i], irpy[i], np.zeros(3), tv[i], yaw_t[i], rate[i])[0]
                     for i in range(500)])
    lo, hi = C.PWM2RPM_SCALE * C.MIN_PWM + C.PWM2RPM_CONST, C.PWM2RPM_SCALE * C.MAX_PWM + C.PWM2RPM_CONST
    assert (np.isclose(rpms, lo)).any() and (np.isclose(rpms, hi)).any()
    o.close()
