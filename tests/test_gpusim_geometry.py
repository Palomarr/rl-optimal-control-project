"""Phase 12r T7: gpusim lidar and clearance (tests written by Claude; plan-part1.md T7)."""
import math

import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from dreamnav.env import lidar_directions
from dreamnav.gpusim import constants as C
from dreamnav.gpusim import geometry
from dreamnav.layouts import challenge_layout

F64 = torch.float64
PLANE_C = np.array([0.0, 0.0, -5.0])
PLANE_H = np.array([100.0, 100.0, 5.0])


def t64(x):
    return torch.tensor(np.asarray(x), dtype=F64)


def room_boxes_np(W):
    return [(np.array([0, -W, 1.5]), np.array([4, .06, 1.5])), (np.array([0, W, 1.5]), np.array([4, .06, 1.5])),
            (np.array([-4, 0, 1.5]), np.array([.06, W, 1.5])), (np.array([4, 0, 1.5]), np.array([.06, W, 1.5])),
            (np.array([0, 0, 3]), np.array([4, W, .06])), (np.array([0, 0, -.035]), np.array([4, W, .03]))]


def ref_ranges(pos, quat, boxes, mode="ignore"):
    """float64 numpy slab reference; boxes = list of (c, h); the plane box is added here."""
    R = Rotation.from_quat(quat).as_matrix()
    dirs = lidar_directions() @ R.T
    seg = C.LIDAR_RANGE - C.LIDAR_START
    out = np.full(32, C.LIDAR_RANGE)
    for k in range(32):
        d = dirs[k]
        o = pos + d * C.LIDAR_START
        for c, h in list(boxes) + [(PLANE_C, PLANE_H)]:
            with np.errstate(divide="ignore"):  # zero direction components give IEEE +-inf
                t1 = (c - h - o) / d
                t2 = (c + h - o) / d
            t_enter = np.minimum(t1, t2).max()
            t_exit = np.maximum(t1, t2).min()
            if t_enter > t_exit or t_exit < 0:
                continue
            if t_enter < 0:
                if mode == "ignore":
                    continue
                t = t_exit if mode == "exit_hit" else 0.0
            else:
                t = t_enter
            if t <= seg:
                out[k] = min(out[k], C.LIDAR_START + t)
    return out


def pack(box_lists):
    """list (per row) of lists of (c, h) -> box_c[N,B,3], box_h[N,B,3], box_mask[N,B]."""
    B = max(len(b) for b in box_lists)
    N = len(box_lists)
    bc = np.zeros((N, B, 3))
    bh = np.zeros((N, B, 3))
    bm = np.zeros((N, B), dtype=bool)
    for i, boxes in enumerate(box_lists):
        for j, (c, h) in enumerate(boxes):
            bc[i, j], bh[i, j], bm[i, j] = c, h, True
    return t64(bc), t64(bh), torch.tensor(bm)


def test_lidar_directions_table_matches_env():
    assert np.array_equal(np.array(geometry.LIDAR_DIRECTIONS, dtype=np.float64), lidar_directions())
    W = 2.75
    c, h = geometry.room_boxes(t64([W]))
    assert c.shape == (1, 6, 3) and h.shape == (1, 6, 3)
    want = room_boxes_np(W)
    assert np.array_equal(c[0].numpy(), np.array([b[0] for b in want], dtype=float))
    assert np.array_equal(h[0].numpy(), np.array([b[1] for b in want], dtype=float))


def test_lidar_matches_exact_numpy_slab():
    rng = np.random.default_rng(7)
    layouts = [challenge_layout(700500 + i) for i in range(11)]
    n = 2000
    pos, quat, rows = [], [], []
    for k in range(n):
        lay = layouts[k % 11]
        W = float(lay["room"][1])
        boxes = room_boxes_np(W) + [(np.asarray(c, float), np.asarray(h, float)) for c, h in lay["boxes"]]
        pos.append([rng.uniform(-3.9, 3.9), rng.uniform(-W + .1, W - .1), rng.uniform(.1, 2.9)])
        q = rng.normal(size=4)
        quat.append(q / np.linalg.norm(q))
        rows.append(boxes)
    pos, quat = np.array(pos), np.array(quat)
    bc, bh, bm = pack(rows)
    got = geometry.lidar_ranges(t64(pos), t64(quat), bc, bh, bm).numpy()
    want = np.stack([ref_ranges(pos[i], quat[i], rows[i]) for i in range(n)])
    assert got.shape == (n, 32)
    assert np.abs(got - want).max() <= 1e-12
    assert (want < C.LIDAR_RANGE).mean() > 0.9  # the reference sees hits; not a vacuous comparison


def test_lidar_hits_plane():
    # a masked-out box under the drone (top at z = 0.6): it must not be hit
    bc, bh = t64([[[0.0, 0.0, 0.5]]]), t64([[[1.0, 1.0, 0.1]]])
    bm = torch.zeros(1, 1, dtype=torch.bool)
    r = geometry.lidar_ranges(t64([[0.0, 0.0, 1.0]]), t64([[0.0, 0.0, 0.0, 1.0]]), bc, bh, bm)
    assert r.dtype == F64
    assert np.abs(r[0, :8].numpy() - 1 / math.sin(math.pi / 4)).max() <= 1e-12


def _tilted_quat(rng, max_tilt_deg):
    axis = np.array([*rng.normal(size=2), 0.0])
    axis /= np.linalg.norm(axis)
    tilt = np.deg2rad(rng.uniform(0, max_tilt_deg))
    rot = Rotation.from_rotvec(axis * tilt) * Rotation.from_euler("z", rng.uniform(-np.pi, np.pi))
    return rot.as_quat()


def _ref_distance(pos, a, c, h, rng):
    L, r = C.CYL_HALF_LEN, C.CYL_RADIUS
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < .9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    m = 2000
    s = rng.uniform(-L, L, m)
    rad = r * np.sqrt(rng.uniform(0, 1, m))
    ang = rng.uniform(0, 2 * np.pi, m)
    x0 = pos + s[:, None] * a + (rad * np.cos(ang))[:, None] * e1 + (rad * np.sin(ang))[:, None] * e2
    y0 = np.clip(x0, c - h, c + h)
    d0 = np.linalg.norm(x0 - y0, axis=1)

    def f(z):
        return float(np.sum((z[:3] - z[3:]) ** 2))

    def jac(z):
        g = 2 * (z[:3] - z[3:])
        return np.concatenate([g, -g])

    def g_len(z):
        sv = (z[:3] - pos) @ a
        return L * L - sv * sv

    def g_rad(z):
        dv = z[:3] - pos
        w = dv - (dv @ a) * a
        return r * r - w @ w

    best = d0.min()
    for j in np.argsort(d0)[:10]:  # multi-start: one SLSQP start can stall on edge/corner poses
        res = minimize(f, np.concatenate([x0[j], y0[j]]), jac=jac, method="SLSQP", tol=1e-14,
                       bounds=[(None, None)] * 3 + list(zip(c - h, c + h)),
                       constraints=[{"type": "ineq", "fun": g_len}, {"type": "ineq", "fun": g_rad}],
                       options={"maxiter": 500})
        if res.success and g_len(res.x) >= -1e-14 and g_rad(res.x) >= -1e-14:
            best = min(best, math.sqrt(max(res.fun, 0.0)))
    return best


def test_clearance_matches_refined_optimiser():
    rng = np.random.default_rng(11)
    c, h = np.array([0.2, -0.1, 1.5]), np.array([0.3, 0.4, 0.5])
    L, r = C.CYL_HALF_LEN, C.CYL_RADIUS
    pos, quat = [], []
    for k in range(300):
        nnz = 1 + k % 3  # face, edge, corner
        s = np.zeros(3)
        axes = rng.choice(3, nnz, replace=False)
        s[axes] = rng.choice([-1.0, 1.0], nnz)
        p = c + np.where(s != 0, s * h, rng.uniform(-.8, .8, 3) * h)
        n = s / np.linalg.norm(s)
        q = _tilted_quat(rng, 60)
        a = Rotation.from_quat(q).as_matrix()[:, 2]
        an = abs(a @ n)
        sup = L * an + r * math.sqrt(max(0.0, 1 - an * an))
        pos.append(p + n * (rng.uniform(-0.005, 0.02) + sup))
        quat.append(q)
    pos, quat = np.array(pos), np.array(quat)
    bc, bh, bm = pack([[(c, h)]] * 300)
    got = geometry.clearance(t64(pos), t64(quat), bc, bh, bm).numpy()
    ref = np.array([_ref_distance(pos[i], Rotation.from_quat(quat[i]).as_matrix()[:, 2], c, h, rng)
                    for i in range(300)])
    sep = ref > 1e-6
    pen = ref <= 1e-9
    assert sep.sum() > 100 and pen.sum() >= 20  # both regimes are exercised (seed 11: 262 and 29)
    assert np.abs(got[sep] - ref[sep]).max() <= 1e-5
    assert (got[pen] <= 0).all()


def test_clearance_level_drone_face_contact():
    ident = t64([[0.0, 0.0, 0.0, 1.0]])
    wall_c, wall_h = np.array([1.0, 0.0, 1.0]), np.array([0.06, 1.0, 1.0])
    bc, bh, bm = pack([[(wall_c, wall_h)]])
    side = geometry.clearance(t64([[1.0 - 0.06 - C.CYL_RADIUS - 0.001, 0.0, 1.0]]), ident, bc, bh, bm)
    assert abs(float(side[0]) - 0.001) <= 1e-9
    top_c, top_h = np.array([0.0, 0.0, 0.5]), np.array([1.0, 1.0, 0.5])
    bc, bh, bm = pack([[(top_c, top_h)]])
    cap = geometry.clearance(t64([[0.0, 0.0, 1.0 + C.CYL_HALF_LEN + 0.001]]), ident, bc, bh, bm)
    assert abs(float(cap[0]) - 0.001) <= 1e-12


def test_clearance_plane_tilted_drone():
    rng = np.random.default_rng(5)
    L, r = C.CYL_HALF_LEN, C.CYL_RADIUS
    quats = np.array([[0.0, 0.0, 0.0, 1.0]] + [_tilted_quat(rng, 80) for _ in range(49)])
    z = rng.uniform(0.2, 0.5, 50)
    pos = np.stack([rng.uniform(-1, 1, 50), rng.uniform(-1, 1, 50), z], axis=1)
    far = (np.array([50.0, 50.0, 1.0]), np.array([0.1, 0.1, 0.1]))  # box never the nearest object
    bc, bh, bm = pack([[far]] * 50)
    got = geometry.clearance(t64(pos), t64(quats), bc, bh, bm).numpy()
    Rm = Rotation.from_quat(quats).as_matrix()  # body x, y, z axes are columns; the cylinder axis is body z
    ang = np.linspace(0, 2 * np.pi, 20000, endpoint=False)
    rim = r * (np.cos(ang)[None, :, None] * Rm[:, None, :, 0] + np.sin(ang)[None, :, None] * Rm[:, None, :, 1])
    ends = np.stack([rim + sgn * L * Rm[:, None, :, 2] for sgn in (-1.0, 1.0)], axis=1)  # [50,2,M,3]
    lowest_z = pos[:, 2] + ends[..., 2].reshape(50, -1).min(axis=1)  # the lowest point lies on a cap rim
    assert np.abs(got - lowest_z).max() <= 1e-8
    assert abs(got[0] - (z[0] - L)) <= 1e-12  # level drone: the bottom cap is lowest


@pytest.mark.parametrize("mode", ["ignore", "exit_hit", "zero"])
def test_lidar_inside_origin_convention(mode, monkeypatch):
    monkeypatch.setattr(geometry, "INSIDE_ORIGIN", mode)
    pos = np.array([0.0, 0.0, 1.0])
    d = lidar_directions()[8]  # elevation -15 deg, azimuth 0
    a_c, a_h = pos + d * C.LIDAR_START, np.array([0.05, 0.05, 0.05])  # box A contains the ray origin
    b_c, b_h = pos + d * 1.0 + np.array([0.1, 0.0, 0.0]), np.array([0.1, 0.5, 0.5])  # entered at range 1.0
    bc, bh, bm = pack([[(a_c, a_h), (b_c, b_h)]])
    r = float(geometry.lidar_ranges(t64([pos]), t64([[0.0, 0.0, 0.0, 1.0]]), bc, bh, bm)[0, 8])
    want = {"ignore": 1.0, "exit_hit": C.LIDAR_START + 0.05 / d[0], "zero": C.LIDAR_START}[mode]
    assert abs(r - want) <= 1e-12
    assert abs(r - ref_ranges(pos, np.array([0.0, 0.0, 0.0, 1.0]), [(a_c, a_h), (b_c, b_h)], mode)[8]) <= 1e-12
