"""T8 delta calibration (Claude): replica clearance vs BulletOracle.contact per feature (face, edge, corner).

Usage: $PY scripts/p12r/delta_cal.py [n_per_feature] [seed]
"""
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from dreamnav.gpusim import constants as C
from dreamnav.gpusim import geometry
from dreamnav.gpusim.oracle import BulletOracle
from dreamnav.layouts import challenge_layout


def boxes_for(layout_id):
    lay = challenge_layout(layout_id)
    rc, rh = geometry.room_boxes(torch.tensor([float(lay["room"][1])], dtype=torch.float64))
    room = [(rc[0, i].numpy(), rh[0, i].numpy()) for i in range(6)]
    lb = [(np.asarray(b[0], float), np.asarray(b[1], float)) for b in lay["boxes"]]
    return room, lb


def sample(boxes, feature, n, rng):
    """Poses with the cylinder's support point at a target gap g from a face/edge/corner of a random box."""
    L, r = C.CYL_HALF_LEN, C.CYL_RADIUS
    nnz = {"face": 1, "edge": 2, "corner": 3}[feature]
    pos, quat, which = [], [], []
    for _ in range(n):
        bi = rng.integers(len(boxes))
        c, h = boxes[bi]
        s = np.zeros(3)
        s[rng.choice(3, nnz, replace=False)] = rng.choice([-1.0, 1.0], nnz)
        pnt = c + np.where(s != 0, s * h, rng.uniform(-.8, .8, 3) * h)
        nv = s / np.linalg.norm(s)
        tilt = np.deg2rad(rng.uniform(0, 30) if rng.random() < .5 else rng.uniform(30, 60))
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
        q = (Rotation.from_rotvec(ax * tilt) * Rotation.from_euler("z", rng.uniform(-np.pi, np.pi))).as_quat()
        a = Rotation.from_quat(q).as_matrix()[:, 2]
        an = abs(a @ nv)
        sup = L * an + r * np.sqrt(max(0.0, 1 - an * an))
        pos.append(pnt + nv * (sup + rng.uniform(-0.006, 0.011)))
        quat.append(q); which.append(nv)
    return np.array(pos), np.array(quat), np.array(which)


def collect(n, seed):
    """Per layout: poses near face/edge/corner features with Bullet's contact flag. Returns a list of dicts."""
    rng = np.random.default_rng(seed)
    o = BulletOracle()
    rows = []
    for lid in (700500, 700503, 700507):
        room, lb = boxes_for(lid)
        boxes = room + lb
        o.clear_boxes(); o.add_boxes(boxes)  # 6 room boxes (incl. the floor box) + layout boxes; plane.urdf is the aviary plane
        for feat in ("face", "edge", "corner"):
            pos, quat, nrm = sample(boxes, feat, n // 3 + 1, rng)
            bul = np.array([o.contact(pos[i], quat[i]) for i in range(len(pos))])
            cd = np.array([o.closest_distance(pos[i], quat[i]) for i in range(len(pos))])
            rows.append({"feat": feat, "pos": pos, "quat": quat, "bul": bul, "cd": cd, "nrm": nrm, "bc": np.array([b[0] for b in boxes]),
                             "bh": np.array([b[1] for b in boxes])})
    o.close()
    return rows


def gaps(rows, shrink, dev):
    out = []
    for r in rows:
        N = len(r["pos"])
        t = lambda a: torch.tensor(a, dtype=torch.float64, device=dev)
        g = geometry.clearance(t(r["pos"]), t(r["quat"]), t(r["bc"])[None].expand(N, -1, -1),
                               t(r["bh"])[None].expand(N, -1, -1), torch.ones(N, len(r["bc"]), dtype=torch.bool, device=dev),
                               shrink=shrink)
        out.append(g.cpu().numpy())
    return out


def fit(rows, shrink, dev, window=(-0.005, 0.010)):
    """Best single delta on clearance(shrink) over all features; samples kept by their UNshrunk gap in window."""
    g0 = gaps(rows, 0.0, dev)
    gs = gaps(rows, shrink, dev) if shrink else g0
    keep = [(a >= window[0]) & (a <= window[1]) for a in g0]
    G = np.concatenate([a[k] for a, k in zip(gs, keep)])
    B = np.concatenate([r["bul"][k] for r, k in zip(rows, keep)])
    F = np.concatenate([np.full(k.sum(), r["feat"]) for r, k in zip(rows, keep)])
    grid = np.arange(-0.002, 0.008, 5e-5)
    agree = np.array([((G < d) == B).mean() for d in grid])
    d = float(grid[agree == agree.max()].mean())
    dis = (G < d) != B
    res = {"shrink": shrink, "delta": d, "agree": float(((G < d) == B).mean()),
           "max_dis_dist": float(np.abs(G[dis] - d).max()) if dis.any() else 0.0}
    for f in ("face", "edge", "corner"):
        k = F == f
        res[f] = (int(k.sum()), float(((G[k] < d) == B[k]).mean()))
    return res


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    shrinks = [float(x) * 1e-3 for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = collect(n, seed)
    for m in shrinks:
        r = fit(rows, m, dev)
        print(f"shrink {m*1e3:.2f} mm: delta {r['delta']*1e3:.2f} mm agree {r['agree']:.4f} max|dis-delta| "
              f"{r['max_dis_dist']*1e3:.3f} mm | face {r['face']} edge {r['edge']} corner {r['corner']}")


if __name__ == "__main__":
    main()
