"""T8 probes (Claude): ray origin inside a box, ray inside A with B behind, contact timing per substep."""
import math

import numpy as np
import pybullet as p
import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim import geometry
from dreamnav.gpusim.oracle import BulletOracle

o = BulletOracle()
A = (np.array([0.0, 0.0, 1.5]), np.array([0.3, 0.3, 0.3]))
o.add_boxes([A])
dirs = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1.0]])
print("== inside-origin: origin inside A, 5 depths x 6 directions (ray length 2 m)")
for depth in (0.01, 0.05, 0.1, 0.2, 0.29):
    org = A[0] + dirs * (0.3 - depth)  # depth below the face along each direction
    frac, obj = o.rays(org, org + 2.0 * dirs)
    print(f"depth {depth:.2f}: obj {obj.tolist()} frac {np.round(frac, 4).tolist()}")

print("== multi-box: origin inside A, box B 0.5 m beyond A's +x face")
B = (np.array([1.0, 0.0, 1.5]), np.array([0.1, 0.3, 0.3]))
o.add_boxes([B])
for depth in (0.01, 0.1, 0.29):
    org = np.array([[0.3 - depth, 0.0, 1.5]])
    frac, obj = o.rays(org, org + np.array([[2.0, 0, 0]]))
    exp_b = (0.9 - (0.3 - depth)) / 2.0
    print(f"depth {depth:.2f}: obj {obj.tolist()} frac {frac[0]:.6f} (B face would be {exp_b:.6f}; A exit {depth/2:.6f})")
# also: origin inside B with A behind? and inside both? skip; and ray origin exactly on a face
o.clear_boxes()

print("== contact timing: level / tilted drone into a wall, per physics substep")
hover = math.sqrt(C.GRAVITY / (4 * C.KF))
wall = (np.array([1.0, 0.0, 1.5]), np.array([0.06, 1.0, 1.0]))
o.add_boxes([wall])
bc = torch.tensor([[wall[0]]], dtype=torch.float64); bh = torch.tensor([[wall[1]]], dtype=torch.float64)
bm = torch.ones(1, 1, dtype=torch.bool)
for name, speed, tilt in (("level 0.5", 0.5, 0.0), ("level 1.5", 1.5, 0.0), ("tilt45 1.0", 1.0, 45.0)):
    q = p.getQuaternionFromEuler([0.0, math.radians(tilt), 0.0])
    x0 = 1.0 - 0.06 - 0.10
    o.set_body([x0, 0.0, 1.5], q, [speed, 0.0, 0.0], [0.0, 0.0, 0.0])
    rows = []
    prev_gap = None
    for k in range(200):
        s = o.physics_step([hover] * 4)
        gap = float(geometry.clearance(torch.tensor([s["pos"]]), torch.tensor([s["quat"]]), bc, bh, bm)[0])
        nc = len(p.getContactPoints(bodyA=o.drone, physicsClientId=o.client))
        rows.append((k, prev_gap, gap, nc))
        prev_gap = gap
        if nc and k > 3 and rows[-4][3]:
            break
    first = next(r for r in rows if r[3])
    print(f"{name}: first contact at substep {first[0]}: gap before step {first[1]*1e3:.3f} mm, after {first[2]*1e3:.3f} mm")
    for r in rows[max(0, first[0] - 3):first[0] + 2]:
        pg = "None" if r[1] is None else f"{r[1]*1e3:8.3f}"
        print(f"   k {r[0]:3d} gap_pre {pg} gap_post {r[2]*1e3:8.3f} mm contacts {r[3]}")
o.close()
