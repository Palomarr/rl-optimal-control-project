"""Stratified synthetic input samplers for the gpusim equivalence tests (phase 12r; T5 owns pid_strata)."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from dreamnav.gpusim import constants as C
from dreamnav.gpusim import geometry
from dreamnav.gpusim.layout_pool import LayoutPool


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


PID_KINDS = ("nominal", "clips", "yaw_cross", "tilt")
PID_KEYS = ("pos", "quat", "vel", "last_rpy", "integral_rpy_e", "target_vel", "target_yaw", "target_yaw_rate")
NEAR_GAP = (-0.005, 0.010)  # E4: clearance window to the nearest surface (m)
COLLISION_GAP = (0.03, 0.15)  # E5 collision steps: pre-step clearance window (m)
GAP_TOL = 2e-4  # a kept sample's clearance lies within this of its drawn target gap (m)
FIX_ITERS = 4  # placement corrections along the feature normal
# inward face normal of each room box, in geometry.room_boxes order (-y wall, +y wall, -x wall, +x wall, ceiling,
# floor box); the floor box's top lies under the plane z = 0, so the clearance of that face is to the plane
ROOM_NORMALS = np.array([[0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, -1], [0, 0, 1]], dtype=np.float64)


def strata_states(kind: str, n: int, seed: int, pool: LayoutPool) -> dict:
    """Stratified gate samples as a dict of numpy arrays with n rows.

    "nominal", "clips", "yaw_cross", "tilt": pid_strata(kind, n, seed) under the names PID_KEYS (E1).
    "near_surface": poses near a box face, edge or corner (E4). "collision_steps": pre-step env states (E5).
    """
    if kind in PID_KINDS:
        return dict(zip(PID_KEYS, pid_strata(kind, n, seed)))
    if kind == "near_surface":
        return _near_surface(n, seed, pool)
    if kind == "collision_steps":
        return _collision_steps(n, seed, pool)
    raise ValueError(f"unknown stratum {kind!r}")


def _clearance(pool, index, pos, quat):
    """geometry.clearance (shrink 0) of poses pos[m,3], quat[m,4] in the pool rows index[m]: numpy [m]."""
    idx = torch.as_tensor(index, dtype=torch.int64)
    return geometry.clearance(torch.as_tensor(pos, dtype=torch.float64), torch.as_tensor(quat, dtype=torch.float64),
                              pool.box_c.cpu()[idx].double(), pool.box_h.cpu()[idx].double(),
                              pool.box_mask.cpu()[idx]).numpy()


def _support(nv, quat):
    """Support distance of the drone cylinder along the unit vectors nv[m,3]."""
    a = Rotation.from_quat(quat).as_matrix()[:, :, 2]
    an = np.abs((a * nv).sum(-1))
    return C.CYL_HALF_LEN * an + C.CYL_RADIUS * np.sqrt(np.clip(1.0 - an * an, 0.0, None))


def _tilted(rng, m, max_tilt_deg):
    """Quaternions xyzw: a uniform yaw, then a tilt uniform in [0, max_tilt_deg] about a random horizontal axis."""
    phi = rng.uniform(-np.pi, np.pi, m)
    axis = np.column_stack([np.cos(phi), np.sin(phi), np.zeros(m)])
    tilt = np.deg2rad(rng.uniform(0.0, max_tilt_deg, m))
    yaw = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi, (m, 1)))
    return (Rotation.from_rotvec(axis * tilt[:, None]) * yaw).as_quat()


def _random_boxes(rng, pool, m):
    """m random pool rows and, per row, a uniformly drawn valid (masked-in) box index."""
    li = rng.integers(len(pool.ids), size=m)
    mask = pool.box_mask.cpu().numpy()[li]
    keys = rng.random(mask.shape)
    keys[~mask] = -1.0
    return li, keys.argmax(1)


def _place(rng, pool, li, bi, s, quat, target):
    """Put the cylinder at clearance `target` from the feature c + s*h of box bi (s in {-1, 0, 1}^3), moving along
    the feature normal s/|s|; FIX_ITERS corrections with the measured clearance. Returns (pos, clearance, nv)."""
    c = pool.box_c.cpu().numpy()[li, bi]
    h = pool.box_h.cpu().numpy()[li, bi]
    m = len(li)
    pnt = c + np.where(s != 0, s * h, rng.uniform(-0.8, 0.8, (m, 3)) * h)
    nv = s / np.linalg.norm(s, axis=1, keepdims=True)
    pos = pnt + nv * (_support(nv, quat) + target)[:, None]
    g = _clearance(pool, li, pos, quat)
    for _ in range(FIX_ITERS):
        pos = pos + nv * (target - g)[:, None]
        g = _clearance(pool, li, pos, quat)
    return pos, g, nv


def _near_surface(n, seed, pool):
    """Poses at clearance uniform in NEAR_GAP to a face, edge or corner of a random box (wall, ceiling, floor box or
    layout box), tilt up to 60 deg, centre inside the room (inner faces, 10 mm slack). A draw is kept only if its
    geometry.clearance lands within GAP_TOL of its target (another surface may be nearer than the drawn feature)."""
    rng = np.random.default_rng(seed)
    keep = {k: [] for k in ("layout_index", "pos", "quat", "gap", "target_gap", "feature", "box")}
    have = 0
    while have < n:
        m = 2 * (n - have) + 16
        li, bi = _random_boxes(rng, pool, m)
        feature = rng.integers(1, 4, m)  # active axes: 1 face, 2 edge, 3 corner
        rank = rng.random((m, 3)).argsort(1).argsort(1)
        s = np.where(rank < feature[:, None], rng.choice([-1.0, 1.0], (m, 3)), 0.0)
        quat = _tilted(rng, m, 60.0)
        target = rng.uniform(NEAR_GAP[0], NEAR_GAP[1], m)
        pos, g, _ = _place(rng, pool, li, bi, s, quat, target)
        W = pool.W.cpu().numpy()[li]
        room = (np.abs(pos[:, 0]) <= 3.95) & (np.abs(pos[:, 1]) <= W - 0.05) & (pos[:, 2] <= 2.95)
        ok = (np.abs(g - target) <= GAP_TOL) & (g >= NEAR_GAP[0]) & (g <= NEAR_GAP[1]) & room
        for k, v in (("layout_index", li), ("pos", pos), ("quat", quat), ("gap", g), ("target_gap", target),
                     ("feature", feature), ("box", bi)):
            keep[k].append(v[ok])
        have += int(ok.sum())
    out = {k: np.concatenate(v)[:n] for k, v in keep.items()}
    out["layout_id"] = pool.ids.cpu().numpy()[out["layout_index"]].astype(np.int64)
    return out


def _collision_steps(n, seed, pool):
    """Pre-step env states at clearance uniform in COLLISION_GAP from a box face (room boxes: their inward face),
    tilt up to 10 deg, moving at 0.3-1.5 m/s into the face, with an action whose velocity target points into it.

    Keys: the DreamNavEnv.get_sim_state() keys (without done), force_quat (= quat: set_sim_state leaves the link
    cache at quat), tracker_leg (-1), tracker_arc (0), action, gap, normal, box, layout_index. A draw is kept only if
    its clearance lands within GAP_TOL of its target and its centre passes the env's bounds rule."""
    rng = np.random.default_rng(seed)
    keys = ("layout_index", "pos", "quat", "vel", "ang_vel", "last_rpy", "integral_rpy_e", "yaw_target", "steps",
            "previous_action", "action", "gap", "normal", "box")
    keep = {k: [] for k in keys}
    have = 0
    while have < n:
        m = 2 * (n - have) + 16
        li, bi = _random_boxes(rng, pool, m)
        axis = rng.integers(0, 3, m)
        s = np.zeros((m, 3))
        s[np.arange(m), axis] = rng.choice([-1.0, 1.0], m)
        room = bi < 6
        s[room] = ROOM_NORMALS[bi[room]]
        quat = _tilted(rng, m, 10.0)
        target = rng.uniform(COLLISION_GAP[0], COLLISION_GAP[1], m)
        pos, g, nv = _place(rng, pool, li, bi, s, quat, target)
        W = pool.W.cpu().numpy()[li]
        bounds = ((np.abs(pos[:, 0]) <= 3.96) & (np.abs(pos[:, 1]) <= W - 0.04) & (pos[:, 2] >= 0.08)
                  & (pos[:, 2] <= 2.96))
        ok = (np.abs(g - target) <= GAP_TOL) & (g >= COLLISION_GAP[0]) & (g <= COLLISION_GAP[1]) & bounds
        rpy = Rotation.from_quat(quat).as_euler("xyz")
        yaw = rpy[:, 2]
        speed = rng.uniform(0.3, 1.5, m)
        vel = -nv * speed[:, None] + np.where(nv == 0, rng.normal(0.0, 0.1, (m, 3)), 0.0)
        # -nv in the heading frame; the env's velocity target is heading_rotation(yaw) @ (a[:3] * [.8, .8, .4])
        cy, sy = np.cos(yaw), np.sin(yaw)
        d = np.column_stack([-cy * nv[:, 0] - sy * nv[:, 1], sy * nv[:, 0] - cy * nv[:, 1], -nv[:, 2]])
        d = d / np.array([0.8, 0.8, 0.4])
        d = d / np.abs(d).max(1, keepdims=True)
        action = np.column_stack([d, rng.uniform(-0.3, 0.3, m)]).astype(np.float32)
        yaw_target = np.remainder(yaw + rng.normal(0.0, 0.02, m) + np.pi, 2 * np.pi) - np.pi
        rows = {"layout_index": li, "pos": pos, "quat": quat, "vel": vel, "ang_vel": rng.normal(0.0, 0.2, (m, 3)),
                "last_rpy": rpy + rng.normal(0.0, 0.005, (m, 3)), "integral_rpy_e": rng.uniform(-0.05, 0.05, (m, 3)),
                "yaw_target": yaw_target, "steps": rng.integers(0, 500, m),
                "previous_action": rng.uniform(-1.0, 1.0, (m, 4)).astype(np.float32), "action": action, "gap": g,
                "normal": nv, "box": bi}
        for k in keys:
            keep[k].append(rows[k][ok])
        have += int(ok.sum())
    out = {k: np.concatenate(v)[:n] for k, v in keep.items()}
    out["layout_id"] = pool.ids.cpu().numpy()[out["layout_index"]].astype(np.int64)
    out["force_quat"] = out["quat"].copy()
    out["integral_pos_e"] = np.zeros((n, 3))
    out["goal_index"] = np.zeros(n, dtype=np.int64)
    out["tracker_leg"] = np.full(n, -1, dtype=np.int64)
    out["tracker_arc"] = np.zeros(n)
    return out
