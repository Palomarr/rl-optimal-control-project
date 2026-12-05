"""T8: the replica contact flag vs Bullet (WSL: needs pybullet). E4 per spec amendment 2026-12-04: >= 99.0 % agreement
and every disagreement within 0.5 mm of DELTA on the shrunk-box clearance."""
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from dreamnav.gpusim import constants as C
from dreamnav.gpusim import geometry
from dreamnav.layouts import challenge_layout

pytest.importorskip("pybullet")
from dreamnav.gpusim.oracle import BulletOracle


def _boxes(layout_id):
    lay = challenge_layout(layout_id)
    rc, rh = geometry.room_boxes(torch.tensor([float(lay["room"][1])], dtype=torch.float64))
    return [(rc[0, i].numpy(), rh[0, i].numpy()) for i in range(6)] + \
        [(np.asarray(b[0], float), np.asarray(b[1], float)) for b in lay["boxes"]]


def _near_feature_poses(boxes, n, rng):
    L, r = C.CYL_HALF_LEN, C.CYL_RADIUS
    pos, quat = [], []
    for k in range(n):
        c, h = boxes[rng.integers(len(boxes))]
        nnz = 1 + k % 3  # face, edge, corner
        s = np.zeros(3)
        s[rng.choice(3, nnz, replace=False)] = rng.choice([-1.0, 1.0], nnz)
        pnt = c + np.where(s != 0, s * h, rng.uniform(-.8, .8, 3) * h)
        nv = s / np.linalg.norm(s)
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        q = (Rotation.from_rotvec(ax * np.deg2rad(rng.uniform(0, 60)))
             * Rotation.from_euler("z", rng.uniform(-np.pi, np.pi))).as_quat()
        an = abs(Rotation.from_quat(q).as_matrix()[:, 2] @ nv)
        sup = L * an + r * np.sqrt(max(0.0, 1 - an * an))
        pos.append(pnt + nv * (sup + rng.uniform(-0.002, 0.008)))
        quat.append(q)
    return np.array(pos), np.array(quat)


@pytest.fixture(scope="module")
def sweep():
    rng = np.random.default_rng(21)
    boxes = _boxes(700500)
    o = BulletOracle()
    o.add_boxes(boxes)
    pos, quat = _near_feature_poses(boxes, 300, rng)
    bul = np.array([o.contact(pos[i], quat[i]) for i in range(len(pos))])
    o.close()
    N = len(pos)
    bc = torch.tensor(np.array([b[0] for b in boxes]))[None].expand(N, -1, -1)
    bh = torch.tensor(np.array([b[1] for b in boxes]))[None].expand(N, -1, -1)
    args = (torch.tensor(pos), torch.tensor(quat), bc, bh, torch.ones(N, len(boxes), dtype=torch.bool))
    return args, bul


def test_delta_is_calibrated(sweep):
    args, bul = sweep
    assert 0.2 < bul.mean() < 0.8  # both outcomes are exercised
    flag = geometry.contact(*args).numpy()
    assert (flag == bul).mean() >= 0.99
    g = geometry.clearance(*args, shrink=geometry.CONTACT_SHRINK).numpy()
    assert np.abs(g[flag != bul] - geometry.DELTA).max(initial=0.0) <= 5e-4
    # known-bad: delta + 2 mm falls below the bar
    assert (geometry.contact(*args, delta=geometry.DELTA + 0.002).numpy() == bul).mean() < 0.99


def test_contact_shrink_moves_face_gap_by_shrink():
    ident = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    bc = torch.tensor([[[1.0, 0.0, 1.0]]], dtype=torch.float64)
    bh = torch.tensor([[[0.06, 1.0, 1.0]]], dtype=torch.float64)
    bm = torch.ones(1, 1, dtype=torch.bool)
    pos = torch.tensor([[1.0 - 0.06 - C.CYL_RADIUS - 0.003, 0.0, 1.0]], dtype=torch.float64)
    g0 = float(geometry.clearance(pos, ident, bc, bh, bm)[0])
    g1 = float(geometry.clearance(pos, ident, bc, bh, bm, shrink=0.0012)[0])
    assert abs(g1 - g0 - 0.0012) <= 1e-9
    floor = torch.tensor([[0.0, 0.0, C.CYL_HALF_LEN + 0.003]], dtype=torch.float64)  # plane only (box far away)
    p0 = float(geometry.clearance(floor, ident, bc, bh, bm)[0])
    p1 = float(geometry.clearance(floor, ident, bc, bh, bm, shrink=0.0012)[0])
    assert abs(p1 - p0 - 0.0012) <= 1e-12
