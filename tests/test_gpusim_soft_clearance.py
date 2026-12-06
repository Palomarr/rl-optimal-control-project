"""Phase 12r Part 2 T6: differentiable clearance. Written by Claude; delegates never edit this file."""

import hashlib
import inspect

import pytest
import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim import geometry

# sha256 of the Part 1 functions' source as committed before T6 (T6 only adds to geometry.py).
PART1_SOURCE = {
    "_with_plane": "64bc78cc05c6636799f227ab9743ca8cce5019f6edac43b4205a3af0b40a4931",
    "lidar_ranges": "0a569b5cf084364809b187d94359059b1036d830b163be28b6f164ef2ab82862",
    "_proj_cylinder": "327467344a0ef85c6f82be4f55fbb653ea6fbb184f656f04b1ad0a3894e69854",
    "_window": "dd9893e3e7d9343f0aaad8e09ab06ff713b1aa750df1b8cc7cfdde093e8b80b5",
    "_cylinder_points": "11d5ce06374d39b941c07f0650687e5fd3cab3e2cf9603afa944232f4c9ab6c5",
    "clearance": "e7ad400390bcb775696f0f8e84940db903b060f5d7a92b3e4f5df54ff1136e14",
    "contact": "c87f6ae6b0240bc2f75e802c04801e65fd1df25a9d263a1ddadc0341e49bd569",
}


def _scene(n, dtype, seed=0):
    """n poses in a 8 x 4 x 3 m room (6 room boxes) with 2 obstacles and 1 masked-out slot; any attitude."""
    g = torch.Generator().manual_seed(seed)
    rc, rh = geometry.room_boxes(torch.full((n,), 2.0, dtype=torch.float64))
    oc = torch.tensor([[0.0, 0.5, 1.0], [-1.5, -0.8, 0.5], [0.0, 0.0, 0.0]], dtype=torch.float64).expand(n, 3, 3)
    oh = torch.tensor([[0.3, 0.3, 1.0], [0.4, 0.2, 0.5], [0.0, 0.0, 0.0]], dtype=torch.float64).expand(n, 3, 3)
    mask = torch.ones(n, 9, dtype=torch.bool)
    mask[:, 8] = False
    pos = (torch.rand(n, 3, generator=g, dtype=torch.float64) - 0.5) * torch.tensor([7.9, 3.9, 3.0])
    pos[:, 2] += 1.5
    quat = torch.randn(n, 4, generator=g, dtype=torch.float64)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    quat[: n // 4] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)       # a quarter exactly level
    return (pos.to(dtype), quat.to(dtype), torch.cat([rc, oc], 1).to(dtype), torch.cat([rh, oh], 1).to(dtype), mask)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shrink", [0.0, geometry.CONTACT_SHRINK])
def test_soft_clearance_matches_clearance(dtype, shrink):
    args = _scene(256, dtype)
    want = geometry.clearance(*args, shrink=shrink)
    got = geometry.soft_clearance(*args, shrink=shrink)
    assert got.shape == (256,) and got.dtype == dtype
    assert (want < 0).sum() >= 5 and ((want > 0) & (want < 0.3)).sum() >= 20       # penetrating and near poses
    assert (got - want).abs().max() <= 1e-5
    pos, quat = args[0].clone().requires_grad_(True), args[1].clone().requires_grad_(True)
    geometry.soft_clearance(pos, quat, *args[2:], shrink=shrink).sum().backward()
    assert torch.isfinite(pos.grad).all() and torch.isfinite(quat.grad).all()


def test_soft_clearance_grad_points_away_from_box():
    pos = torch.tensor([[0.8, 0.0, 1.0]], dtype=torch.float64, requires_grad=True)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64, requires_grad=True)
    box_c = torch.tensor([[[2.0, 0.0, 1.0]]], dtype=torch.float64)                # one box, x from 1 to 3
    box_h = torch.tensor([[[1.0, 1.0, 1.0]]], dtype=torch.float64)
    mask = torch.ones(1, 1, dtype=torch.bool)
    cl = geometry.soft_clearance(pos, quat, box_c, box_h, mask)
    assert float(cl.detach()) == pytest.approx(0.2 - C.CYL_RADIUS, abs=1e-9)
    cl.sum().backward()
    assert float(pos.grad[0, 0]) == pytest.approx(-1.0, abs=1e-6)
    assert float(pos.grad[0, 0]) < 0
    assert abs(float(pos.grad[0, 1])) < 1e-3 and abs(float(pos.grad[0, 2])) < 1e-3
    assert torch.isfinite(quat.grad).all()


def test_soft_clearance_plane_grad_finite_at_level():
    pos = torch.tensor([[0.0, 0.0, 0.1]], dtype=torch.float32, requires_grad=True)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, requires_grad=True)
    box_c, box_h = torch.zeros(1, 1, 3), torch.zeros(1, 1, 3)
    cl = geometry.soft_clearance(pos, quat, box_c, box_h, torch.zeros(1, 1, dtype=torch.bool))
    assert float(cl.detach()) == pytest.approx(0.1 - C.CYL_HALF_LEN, abs=1e-6)
    cl.sum().backward()
    assert pos.grad.tolist() == [[0.0, 0.0, 1.0]]
    assert torch.isfinite(quat.grad).all()


def test_soft_clearance_plane_grad_fp32_near_level():
    """Tilted 2e-4 rad: float32 rounds 1 - a_z^2 to 0, the plane gradient must still match float64."""
    grads = {}
    for dtype in (torch.float32, torch.float64):
        pos = torch.tensor([[0.0, 0.0, 0.1]], dtype=dtype)
        quat = torch.tensor([[1e-4, 0.0, 0.0, 1.0]], dtype=dtype, requires_grad=True)
        box_c, box_h = torch.zeros(1, 1, 3, dtype=dtype), torch.zeros(1, 1, 3, dtype=dtype)
        geometry.soft_clearance(pos, quat, box_c, box_h, torch.zeros(1, 1, dtype=torch.bool)).sum().backward()
        grads[dtype] = quat.grad[0].double()
    assert float(grads[torch.float64][0]) == pytest.approx(-2.0 * C.CYL_RADIUS, rel=1e-3)
    assert (grads[torch.float32] - grads[torch.float64]).abs().max() < 1e-4


def test_clearance_golden_unchanged():
    for name, want in PART1_SOURCE.items():
        src = inspect.getsource(getattr(geometry, name)).replace("\r\n", "\n").encode()
        assert hashlib.sha256(src).hexdigest() == want, name


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lidar_ranges_grad_matches_lidar_ranges(dtype):
    args = _scene(256, dtype)                                                     # 64 poses exactly level
    want = geometry.lidar_ranges(*args)
    got = geometry.lidar_ranges_grad(*args)
    assert got.shape == (256, 32) and got.dtype == dtype
    assert (want < C.LIDAR_RANGE).sum() >= 1000                                   # most rays hit something
    assert (got - want).abs().max() <= 1e-6


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("reduce", ["amin", "sum"])
def test_lidar_grad_finite_at_identity(dtype, reduce):
    args = _scene(256, dtype)
    assert (args[1][:64] == torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=dtype)).all()

    def grads(fn):
        pos, quat = args[0][:64].clone().requires_grad_(True), args[1][:64].clone().requires_grad_(True)
        getattr(fn(pos, quat, *(a[:64] for a in args[2:])), reduce)(-1).sum().backward()
        return pos.grad, quat.grad

    gp, gq = grads(geometry.lidar_ranges)                                         # known-bad: the unguarded division
    assert not (torch.isfinite(gp).all() and torch.isfinite(gq).all())
    gp, gq = grads(geometry.lidar_ranges_grad)
    assert torch.isfinite(gp).all() and torch.isfinite(gq).all()
    assert (gp.abs().sum(-1) > 0).sum() >= 32                                     # and it is not a zero gradient


def test_lidar_ranges_grad_matches_finite_differences():
    args = _scene(256, torch.float64)                                             # 64 poses exactly level
    fn = lambda p: geometry.lidar_ranges_grad(p, *args[1:]).amin(-1)
    pos = args[0].clone().requires_grad_(True)
    fn(pos).sum().backward()
    h, fd = 1e-6, torch.zeros(256, 3, dtype=torch.float64)
    for k in range(3):
        e = torch.zeros(3, dtype=torch.float64)
        e[k] = h
        fd[:, k] = (fn(args[0] + e) - fn(args[0] - e)) / (2 * h)
    err = (pos.grad - fd).norm(dim=-1)
    assert (fd.norm(dim=-1) > 0.5).sum() >= 200                                   # the min ray moves with the pose
    assert (err < 1e-4).sum() >= 250                                              # the rest sit on a kink of the min
    assert (err[:64] < 1e-4).sum() >= 60
