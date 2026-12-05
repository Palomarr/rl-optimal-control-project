import contextlib
import warnings

import numpy as np
import pybullet as p
import pytest
import torch
from scipy.spatial.transform import Rotation

from dreamnav.gpusim import rotations as r


def random_quats(n, seed):
    q = np.random.default_rng(seed).normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q


def near_gimbal_quats(n, seed):
    rng = np.random.default_rng(seed)
    pitch = np.pi / 2 + rng.uniform(-1e-6, 1e-6, n) * rng.choice([-1, 1], n)
    e = np.column_stack([rng.uniform(-np.pi, np.pi, n), pitch, rng.uniform(-np.pi, np.pi, n)])
    return Rotation.from_euler("xyz", e).as_quat()


def near_threshold_quats(n, seed):
    # pitch offsets 1e-3..4e-3 rad from +-pi/2 straddle Bullet's 0.99999 branch (offset 4.47e-3) and a 0.999999 mutant (1.41e-3)
    rng = np.random.default_rng(seed)
    pitch = rng.choice([-1, 1], n) * (np.pi / 2 - rng.uniform(1e-3, 4e-3, n))
    e = np.column_stack([rng.uniform(-np.pi, np.pi, n), pitch, rng.uniform(-np.pi, np.pi, n)])
    return Rotation.from_euler("xyz", e).as_quat()


def exact_gimbal_quats(n, seed):
    # intrinsic XYZ middle angle within 1e-8 of +-pi/2: scipy's XYZ gimbal (eps 1e-7); the extrinsic "xyz" strata never reach it
    rng = np.random.default_rng(seed)
    pitch = rng.choice([-1, 1], n) * (np.pi / 2 + rng.uniform(-1e-8, 1e-8, n))
    e = np.column_stack([rng.uniform(-np.pi, np.pi, n), pitch, rng.uniform(-np.pi, np.pi, n)])
    return Rotation.from_euler("XYZ", e).as_quat()


@pytest.mark.parametrize("make", [random_quats, near_gimbal_quats, near_threshold_quats, exact_gimbal_quats])
def test_quat_to_matrix_matches_bullet(make):
    q = make(2000, 1)
    want = np.array([np.reshape(p.getMatrixFromQuaternion(x), (3, 3)) for x in q])
    got = r.quat_to_matrix(torch.tensor(q, dtype=torch.float64)).numpy()
    assert np.abs(got - want).max() <= 1e-12


@pytest.mark.parametrize("make", [random_quats, near_gimbal_quats, near_threshold_quats, exact_gimbal_quats])
def test_bullet_euler_matches_bullet(make):
    q = make(2000, 2)
    want = np.array([p.getEulerFromQuaternion(x) for x in q])
    got = r.bullet_euler_from_quat(torch.tensor(q, dtype=torch.float64)).numpy()
    assert np.abs(got - want).max() <= 1e-9


@pytest.mark.parametrize("make", [random_quats, near_gimbal_quats, near_threshold_quats, exact_gimbal_quats])
def test_scipy_euler_xyz_matches_scipy(make):
    R = Rotation.from_quat(make(2000, 3)).as_matrix()
    with _nowarn():
        want = Rotation.from_matrix(R).as_euler("XYZ")
    got = r.scipy_euler_xyz_from_matrix(torch.tensor(R, dtype=torch.float64)).numpy()
    assert np.abs(got - want).max() <= 1e-9


def test_scipy_quat_from_euler_matches_scipy():
    e = np.random.default_rng(4).uniform(-np.pi, np.pi, (5000, 3))
    want = Rotation.from_euler("XYZ", e).as_quat()
    got = r.scipy_quat_from_euler_xyz(torch.tensor(e, dtype=torch.float64)).numpy()
    assert np.abs(got - want).max() <= 1e-12


def test_rotate_and_mul_agree_with_matrix():
    q = torch.tensor(random_quats(500, 5))
    v = torch.randn(500, 3, dtype=torch.float64)
    assert torch.allclose(r.rotate(q, v), (r.quat_to_matrix(q) @ v[..., None])[..., 0], atol=1e-13)
    a, b = torch.tensor(random_quats(500, 6)), torch.tensor(random_quats(500, 7))
    assert torch.allclose(r.quat_to_matrix(r.quat_mul(a, b)), r.quat_to_matrix(a) @ r.quat_to_matrix(b), atol=1e-13)


def test_dtype_is_preserved():
    q = torch.tensor(random_quats(4, 8), dtype=torch.float32)
    assert r.quat_to_matrix(q).dtype == torch.float32
    assert r.bullet_euler_from_quat(q).dtype == torch.float32


@contextlib.contextmanager
def _nowarn():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
