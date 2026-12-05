import math

import numpy as np
import pytest
import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim.dynamics import (
    Conventions,
    RigidState,
    gpusim_precision,
    motor_wrench,
    physics_step,
)

f64 = torch.float64


def state(pos, quat, vel, ang):
    t = lambda x: torch.tensor([x], dtype=f64)
    return RigidState(t(pos), t(quat), t(vel), t(ang))


def test_free_fall_with_zero_rpm():
    s = physics_step(state([0, 0, 2], [0, 0, 0, 1], [0, 0, 0], [0, 0, 0]), torch.zeros(1, 4, dtype=f64))
    assert s.vel[0, 2].item() == pytest.approx(-9.8 / 240, rel=1e-12)


def test_hover_rpm_balances_gravity_without_damping_drift():
    hover = math.sqrt(C.M * 9.8 / (4 * C.KF))
    s = physics_step(state([0, 0, 2], [0, 0, 0, 1], [0, 0, 0], [0, 0, 0]), torch.full((1, 4), hover, dtype=f64))
    assert abs(s.vel[0, 2].item()) < 1e-12


def test_quadratic_damping_law_matches_measurement():
    s = state([0, 0, 2], [0, 0, 0, 1], [1.5, 0, 0], [0, 0, 0])
    hover = torch.full((1, 4), math.sqrt(C.M * 9.8 / (4 * C.KF)), dtype=f64)
    n = physics_step(s, hover)
    assert (n.vel[0, 0].item() - 1.5) * 240 == pytest.approx(-1.5 * (0.04 + 0.04 * 1.5), rel=1e-9)


def test_gyroscopic_coupling_matches_bullet_measurement():
    s = state([0, 0, 2], [0, 0, 0, 1], [0, 0, 0], [0.5, 0.0, 5.0])
    hover = torch.full((1, 4), math.sqrt(C.M * 9.8 / (4 * C.KF)), dtype=f64)
    for _ in range(24):  # 0.1 s
        s = physics_step(s, hover)
    assert np.allclose(s.ang_vel[0].numpy(), [0.4416, 0.1210, 4.8850], atol=5e-4)


def test_wrench_matches_hand_computation():
    rpm = torch.tensor([[10000.0, 12000.0, 14000.0, 16000.0]], dtype=f64)
    force, torque = motor_wrench(torch.tensor([[0, 0, 0, 1.0]], dtype=f64), rpm)
    f = C.KF * rpm[0] ** 2
    assert force[0, 2].item() == pytest.approx(f.sum().item(), rel=1e-14)
    tz = sum(sg * C.KM * w ** 2 for sg, w in zip(C.YAW_TORQUE_SIGN, rpm[0].tolist()))
    tx = sum(C.PROP_POS[i][1] * f[i].item() for i in range(4))
    assert torque[0, 2].item() == pytest.approx(tz, rel=1e-12) and torque[0, 0].item() == pytest.approx(tx, rel=1e-12)


def test_rpm_is_clipped_to_max():
    s = state([0, 0, 2], [0, 0, 0, 1], [0, 0, 0], [0, 0, 0])
    a = physics_step(s, torch.full((1, 4), C.MAX_RPM, dtype=f64))
    b = physics_step(s, torch.full((1, 4), C.MAX_RPM * 1.5, dtype=f64))
    assert torch.equal(a.vel, b.vel)


# damping_frame only matters with component-wise damping: vector-norm damping is rotation-equivariant
@pytest.mark.parametrize("base_kw,other_kw", [
    ({}, {"damping_norm": "component"}),
    ({"damping_norm": "component"}, {"damping_norm": "component", "damping_frame": "world"}),
    ({}, {"gyro": False}),
    ({}, {"quat_update": "first_order"}),
    ({}, {"position_uses": "old_vel"}),
])
def test_each_variant_switch_changes_the_result(base_kw, other_kw):
    s = state([0.1, 0.2, 2], [0.1, 0.2, 0.3, 0.927], [1.0, -0.7, 0.3], [2.0, -1.0, 5.0])
    s.quat = s.quat / s.quat.norm()
    rpm = torch.tensor([[12000.0, 15000.0, 13000.0, 16000.0]], dtype=f64)
    base = physics_step(s, rpm, Conventions(**base_kw))
    other = physics_step(s, rpm, Conventions(**other_kw))
    assert not (torch.equal(base.vel, other.vel) and torch.equal(base.ang_vel, other.ang_vel)
                and torch.equal(base.pos, other.pos) and torch.equal(base.quat, other.quat))


def test_precision_context_restores_flags():
    before = (torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision)
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    torch.backends.cudnn.conv.fp32_precision = "tf32"
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with gpusim_precision():
                assert torch.backends.cuda.matmul.fp32_precision == "ieee"
                assert torch.backends.cudnn.conv.fp32_precision == "ieee"
                assert not torch.is_autocast_enabled("cpu")
            assert torch.is_autocast_enabled("cpu")
        assert torch.backends.cuda.matmul.fp32_precision == "tf32"
        assert torch.backends.cudnn.conv.fp32_precision == "tf32"
    finally:
        torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision = before
