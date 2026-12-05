"""Phase 12r equivalence gate E1-E6, Gates 2-3 and the throughput probe (plan-part1.md T13, spec §P1.3).

Every gate returns {"metrics", "thresholds", "checks", "pass"}; metrics, thresholds and checks share their keys, and
main prints one line per key: `<gate>.<key> <value> <threshold> PASS|FAIL`.
PyBullet code (oracle, reference, env, data) is imported inside the functions that need it, so this module imports
without pybullet (test_gpusim_imports_without_pybullet).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from dreamnav.config import EnvConfig
from dreamnav.gpusim import constants as C
from dreamnav.gpusim import geometry
from dreamnav.gpusim.dynamics import (
    Conventions,
    RigidState,
    gpusim_precision,
    physics_step,
)
from dreamnav.gpusim.geometry import (
    LIDAR_DIRECTIONS,
    PLANE_CENTER,
    PLANE_HALF,
    lidar_ranges,
)
from dreamnav.gpusim.layout_pool import _one, build_pool
from dreamnav.gpusim.pid import PIDState, compute_control
from dreamnav.gpusim.rotations import bullet_euler_from_quat, quat_to_matrix
from dreamnav.gpusim.sim import GpuSim
from dreamnav.gpusim.spans import GATE3_SPAN, POOL_SPAN
from dreamnav.gpusim.strata import PID_KINDS, strata_states

# Frozen by T8 (plan-part1.md "Frozen E3 thresholds", 2026-12-05): (|drange| bound m, required ray fraction) per tier;
# gross: (bound m, max ray fraction); a gross ray passes only if tangent (miss <= tangent_miss, graze <= tangent_graze).
E3_TIERS = {"tier1": (1e-4, 0.99), "tier2": (0.05, 0.999), "gross": (0.1, 5e-4), "tangent_miss": 1.0e-3,
            "tangent_graze": 2.0e-4}
THRESHOLDS = {
    "E1": {"rpm_abs": 1e-6 * C.MAX_RPM},
    "E2": {"strict": {"pos": 1e-9, "vel": 1e-8, "ang_vel": 1e-7, "quat_angle": 1e-8},
           "fallback": {"pos": 1e-7, "vel": 1e-6, "ang_vel": 1e-5, "quat_angle": 1e-7}},
    "E3": E3_TIERS,
    "E4": {"agree": 0.99, "band": 5e-4},  # amended from 0.995, user 2026-12-04
    # spec rev 5: obs_state is obs[32:44] only; the lidar obs[0:32] is judged by the E3 tiers; reward by |dr - 0.1 dc|
    "E5": {"pos": 1e-6, "obs_state": 1e-5, "lidar": E3_TIERS, "reward_residual": 1e-5, "n_free": 1000,
           "n_coll": 100},
    # rev 3, T15: PyBullet's own restore drift per h = 0..8, max of 20 reference-log states and the T6 cases,
    # rounded up to 3 significant figures (scripts/p12r/e5h_bound.py, runs/phase12r/gate/e5h_bound.json)
    "E5H": {"pos": (0.0, 5.52e-05, 0.000121, 0.000216, 0.000706, 0.0021, 0.00386, 0.00778, 0.0148),
            "vel": (0.0, 0.000618, 0.000834, 0.00319, 0.0119, 0.0164, 0.0409, 0.0675, 0.125),
            "ang_vel": (0.0, 0.025, 0.0871, 0.23, 0.512, 0.7, 0.989, 0.924, 1.17),
            "rpy": (0.0, 0.000476, 0.00165, 0.00804, 0.0132, 0.0262, 0.0365, 0.0637, 0.0567)},
    "E6": {"outcome_agree": 48, "gp": 0.02, "pos10": 0.01, "frac10": 0.95},
}
E2_CHANNELS = ("pos", "vel", "ang_vel", "quat_angle")
E5H_CHANNELS = ("pos", "vel", "ang_vel", "rpy")
# A12: an episode end only one side sees in an E5H window (replica-only, or Bullet-only in the e5h_end set) is excused
# only within E4's band of its boundary (goal radius for a success, DELTA for a collision; never a truncation or a
# different cause), and excused ends <= frac of all starts of both sets.
E5H_ENDS = {"frac": 0.01}
OUTCOMES = ("success", "collision", "timeout")
TANGENT_SAMPLES = 491001  # 10 um steps along the 4.91 m ray segment (scripts/p12r/lidar_tangency.py)
CLEARANCE_C = 0.3  # spec rev 5: c = max(0, 0.3 - min lidar)
CLEARANCE_W = 0.1  # spec rev 5: reward residual |dr - 0.1 dc|
Z95 = 1.959963984540054


# T15 fp32 tolerances (spec "Tolerances"): SPLIT None runs every sample; "calib" / "test" keep one half of each
# sample set (a fixed-seed permutation per set). TAP, when a dict, collects the replica outputs by name.
SPLIT = None
SPLIT_SEED = 0
TAP = None


def _half(n, tag) -> np.ndarray:
    """Sorted indices of SPLIT's half of n samples of the sample set `tag` (all of them when SPLIT is None)."""
    if SPLIT is None:
        return np.arange(n)
    if SPLIT not in ("calib", "test"):
        raise ValueError(f"SPLIT must be None, 'calib' or 'test', not {SPLIT!r}")
    perm = np.random.default_rng([SPLIT_SEED, zlib.crc32(tag.encode())]).permutation(n)
    return np.sort(perm[:n // 2] if SPLIT == "calib" else perm[n // 2:])


def _half_n(n) -> int:
    """Size of SPLIT's half of n samples: a minimum count stated for a full set, scaled to the half judged."""
    if SPLIT is None:
        return n
    return n // 2 if SPLIT == "calib" else n - n // 2


def _tap(name, arr):
    if TAP is not None:
        TAP[name] = np.asarray(arr, dtype=np.float64)


def apply_thresholds(over: dict, into=None):
    """Deep-merge `over` into THRESHOLDS (in place); every key must already exist."""
    into = THRESHOLDS if into is None else into
    for k, v in over.items():
        if k not in into:
            raise KeyError(k)
        if isinstance(v, dict):
            apply_thresholds(v, into[k])
        else:
            into[k] = tuple(v) if isinstance(v, list) else v


def _result(metrics, thresholds, checks, passed):
    return {"metrics": metrics, "thresholds": thresholds, "checks": {k: bool(v) for k, v in checks.items()},
            "pass": bool(passed)}


def _amax(a):
    a = np.asarray(a, dtype=np.float64)
    return float(np.abs(a).max()) if a.size else 0.0


def _np(x):
    return x.detach().to(torch.float64).cpu().numpy()


def layout_boxes(layout_ids) -> dict:
    """{layout id: (box_c [B,3], box_h [B,3])}: the 6 room boxes plus the layout boxes, unpadded (no plane)."""
    return {int(i): _one(int(i))[4:6] for i in sorted({int(x) for x in np.asarray(layout_ids).ravel()})}


# ------------------------------------------------------------------ E1
def e1(log, strata, dtype=torch.float64, device="cpu") -> dict:
    """PID: replica compute_control vs DSLPIDControl on the logged PID calls (ctrl_*) and the PID strata."""
    from dreamnav.gpusim.oracle import BulletOracle

    keys = ("pos", "quat", "vel", "last_rpy", "integral_rpy_e", "integral_pos_e", "target_vel", "yaw_target",
            "yaw_rate")
    parts = {k: [] for k in keys + ("rpm",)}
    if log is not None:
        rpm = log["ctrl_rpm"].reshape(-1, 4)
        ok = np.isfinite(rpm).all(axis=1)
        for k in keys + ("rpm",):
            a = log["ctrl_" + k]
            parts[k].append(a.reshape(rpm.shape[0], -1)[ok])
    strata = strata or {}
    oracle = BulletOracle()
    try:
        for kind in PID_KINDS:
            if kind not in strata:
                continue
            s = strata[kind]
            n = len(s["pos"])
            zeros = np.zeros((n, 3))
            want = np.array([oracle.pid(s["pos"][i], s["quat"][i], s["vel"][i], zeros[i], s["last_rpy"][i],
                                        s["integral_rpy_e"][i], zeros[i], s["target_vel"][i], s["target_yaw"][i],
                                        s["target_yaw_rate"][i])[0] for i in range(n)])
            for k, v in (("pos", s["pos"]), ("quat", s["quat"]), ("vel", s["vel"]), ("last_rpy", s["last_rpy"]),
                         ("integral_rpy_e", s["integral_rpy_e"]), ("integral_pos_e", zeros),
                         ("target_vel", s["target_vel"]), ("yaw_target", s["target_yaw"]),
                         ("yaw_rate", s["target_yaw_rate"]), ("rpm", want)):
                parts[k].append(np.asarray(v, dtype=np.float64).reshape(n, -1))
    finally:
        oracle.close()
    x = {k: np.concatenate(v) if v else np.zeros((0, 1)) for k, v in parts.items()}
    keep = _half(len(x["rpm"]), "e1")
    x = {k: v[keep] for k, v in x.items()}
    n = len(x["rpm"])
    err = 0.0
    if n:
        t = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
        with gpusim_precision():
            pid = PIDState(t(x["last_rpy"]), t(x["integral_rpy_e"]), t(x["integral_pos_e"]))
            rpm, _ = compute_control(pid, t(x["pos"]), t(x["quat"]), t(x["vel"]), t(x["target_vel"]),
                                     t(x["yaw_target"][:, 0]), t(x["yaw_rate"][:, 0]))
        _tap("e1.rpm", _np(rpm))
        err = _amax(_np(rpm) - x["rpm"])
    thr = THRESHOLDS["E1"]["rpm_abs"]
    metrics = {"rpm_abs": err, "n": n}
    checks = {"rpm_abs": err <= thr, "n": n > 0}
    return _result(metrics, {"rpm_abs": thr, "n": 1}, checks, all(checks.values()))


# ------------------------------------------------------------------ E2
def _qmul(a, b):
    ax, ay, az, aw = a.T
    bx, by, bz, bw = b.T
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=1)


def quat_angle(a, b):
    """Rotation angle between unit quaternions a, b [n,4] xyzw; sign-insensitive (scripts/p12r/e2_fit.py)."""
    rel = _qmul(np.concatenate([-a[:, :3], a[:, 3:]], axis=1), b)
    return 2 * np.arctan2(np.linalg.norm(rel[:, :3], axis=1), np.abs(rel[:, 3]))


def _ball(rng, n, r):
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True) * (r * rng.uniform(0, 1, n) ** (1 / 3))[:, None]


def e2_rpm(rng, n):
    """RPMs uniform in the PID's range [9440, 21666]; a 10 % tail from the rest of [0, MAX_RPM] (spec E2)."""
    rpm = rng.uniform(9440, 21666, (n, 4))
    tail = rng.uniform(0, 1, n) < 0.10
    lo = rng.uniform(0, 1, (n, 4)) < 9440 / (9440 + (C.MAX_RPM - 21666))
    rest = np.where(lo, rng.uniform(0, 9440, (n, 4)), rng.uniform(21666, C.MAX_RPM, (n, 4)))
    rpm[tail] = rest[tail]
    return rpm


def e2(log, strata, conv: Conventions = Conventions(), dtype=torch.float64, device="cpu", seed=0) -> dict:  # noqa: B008
    """One physics step: replica physics_step vs BulletOracle.physics_step from the logged pre-step states and the
    PID strata (their ang_vel drawn from a 10 rad/s ball), with E2 RPMs. Passes on the strict bound (T4 froze a
    strict-bound variant, part1-results §E2-fit); `fallback.*` checks are reported only."""
    from dreamnav.gpusim.oracle import BulletOracle

    rng = np.random.default_rng(seed)
    parts = {k: [] for k in ("pos", "quat", "vel", "ang_vel")}
    if log is not None:
        for k, v in parts.items():
            v.append(np.asarray(log[k], dtype=np.float64))
    strata = strata or {}
    for kind in PID_KINDS:
        if kind in strata:
            s = strata[kind]
            n = len(s["pos"])
            for k in ("pos", "quat", "vel"):
                parts[k].append(np.asarray(s[k], dtype=np.float64))
            parts["ang_vel"].append(_ball(rng, n, 10.0))
    x = {k: np.concatenate(v) if v else np.zeros((0, 4 if k == "quat" else 3)) for k, v in parts.items()}
    n = len(x["pos"])
    rpm = e2_rpm(rng, n)
    keep = _half(n, "e2")
    x, rpm, n = {k: v[keep] for k, v in x.items()}, rpm[keep], len(keep)
    want = {k: np.empty((n, 4 if k == "quat" else 3)) for k in parts}
    oracle = BulletOracle()
    try:
        for i in range(n):
            oracle.set_body(x["pos"][i], x["quat"][i], x["vel"][i], x["ang_vel"][i])
            r = oracle.physics_step(rpm[i])
            for k, v in want.items():
                v[i] = r[k]
    finally:
        oracle.close()
    t = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
    with gpusim_precision():
        s = physics_step(RigidState(t(x["pos"]), t(x["quat"]), t(x["vel"]), t(x["ang_vel"])), t(rpm), conv)
    for k in ("pos", "quat", "vel", "ang_vel"):
        _tap("e2." + k, _np(getattr(s, k)))
    err = {"pos": _amax(_np(s.pos) - want["pos"]), "vel": _amax(_np(s.vel) - want["vel"]),
           "ang_vel": _amax(_np(s.ang_vel) - want["ang_vel"]),
           "quat_angle": _amax(quat_angle(_np(s.quat), want["quat"])) if n else 0.0}
    metrics, thresholds, checks = {"n": n}, {"n": 1}, {"n": n > 0}
    for bound in ("strict", "fallback"):
        for ch in E2_CHANNELS:
            key = f"{bound}.{ch}"
            metrics[key] = err[ch]
            thresholds[key] = THRESHOLDS["E2"][bound][ch]
            checks[key] = err[ch] <= THRESHOLDS["E2"][bound][ch]
    passed = checks["n"] and all(checks[f"strict.{ch}"] for ch in E2_CHANNELS)
    return _result(metrics, thresholds, checks, passed)


# ------------------------------------------------------------------ E3
def rays(pos, quat, ks):
    """World origins and unit directions [m,3] of lidar ray ks[m] at poses pos[m,3], quat[m,4] (float64 numpy)."""
    R = quat_to_matrix(torch.as_tensor(np.asarray(quat, dtype=np.float64))).numpy()
    d = np.einsum("mij,mj->mi", R, np.asarray(LIDAR_DIRECTIONS, dtype=np.float64)[np.asarray(ks)])
    return np.asarray(pos, dtype=np.float64) + d * C.LIDAR_START, d


def tangency(origin, direction, bullet, replica, box_c, box_h):
    """("short", miss m) when Bullet is shorter: the exact ray's distance to the box Bullet's hit point lies on;
    ("long", graze m) when Bullet is longer: the ray's deepest point inside the box the replica hits.
    box_c/box_h include the plane box. Method of scripts/p12r/lidar_tangency.py (segment sampled at 10 um)."""
    ts = np.linspace(0.0, C.LIDAR_RANGE - C.LIDAR_START, TANGENT_SAMPLES)
    P = origin[None] + ts[:, None] * direction[None]
    if bullet < replica:
        hit = origin + direction * (bullet - C.LIDAR_START)
        b = int(np.argmax((box_h - np.abs(hit - box_c)).min(1)))
        q = np.maximum(np.abs(P - box_c[b]) - box_h[b], 0.0)
        return "short", float(np.sqrt((q ** 2).sum(1)).min())
    hit = origin + direction * (replica - C.LIDAR_START)
    b = int(np.argmax((box_h - np.abs(hit - box_c)).min(1)))
    return "long", float((box_h[b] - np.abs(P - box_c[b])).min(1).max())


def lidar_tiers(rep, ref, pos, quat, layout_ids, boxes) -> tuple[dict, dict, dict]:
    """E3 tiers of replica ranges rep[n,32] vs Bullet ranges ref[n,32] (Bullet poses pos, quat; boxes per layout).
    Returns (metrics, thresholds, checks)."""
    tiers = THRESHOLDS["E3"]
    rep = np.asarray(rep, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    d = np.abs(rep - ref)
    gross = np.argwhere(d > tiers["gross"][0])
    tangent = []
    if len(gross):
        o, dirs = rays(np.asarray(pos)[gross[:, 0]], np.asarray(quat)[gross[:, 0]], gross[:, 1])
        for j, (i, k) in enumerate(gross):
            bc, bh = boxes[int(layout_ids[i])]
            kind, value = tangency(o[j], dirs[j], ref[i, k], rep[i, k], np.vstack([bc, PLANE_CENTER]),
                                   np.vstack([bh, PLANE_HALF]))
            limit = tiers["tangent_miss"] if kind == "short" else tiers["tangent_graze"]
            tangent.append(value <= limit)
    size = max(d.size, 1)
    metrics = {"tier1": float((d < tiers["tier1"][0]).sum() / size), "tier2": float((d < tiers["tier2"][0]).sum() / size),
               "gross": float(len(gross) / size), "nontangent": int(len(tangent) - sum(tangent)),
               "n_rays": int(d.size)}
    thresholds = {"tier1": tiers["tier1"][1], "tier2": tiers["tier2"][1], "gross": tiers["gross"][1],
                  "nontangent": 0, "n_rays": 1}
    checks = {"tier1": metrics["tier1"] >= tiers["tier1"][1], "tier2": metrics["tier2"] >= tiers["tier2"][1],
              "gross": metrics["gross"] <= tiers["gross"][1], "nontangent": metrics["nontangent"] == 0,
              "n_rays": d.size > 0}
    return metrics, thresholds, checks


def replica_lidar(pos, quat, layout_ids, boxes, dtype=torch.float64, device="cpu"):
    """geometry.lidar_ranges at poses pos[n,3], quat[n,4] in each row's layout: numpy [n,32] float64."""
    pos = np.asarray(pos, dtype=np.float64)
    quat = np.asarray(quat, dtype=np.float64)
    layout_ids = np.asarray(layout_ids)
    out = np.empty((len(pos), 32))
    with gpusim_precision():
        for lid in np.unique(layout_ids):
            rows = np.nonzero(layout_ids == lid)[0]
            bc, bh = boxes[int(lid)]
            n = len(rows)
            c = torch.as_tensor(np.asarray(bc), dtype=dtype, device=device)[None].expand(n, -1, -1)
            h = torch.as_tensor(np.asarray(bh), dtype=dtype, device=device)[None].expand(n, -1, -1)
            m = torch.ones(n, c.shape[1], dtype=torch.bool, device=device)
            r = lidar_ranges(torch.as_tensor(pos[rows], dtype=dtype, device=device),
                             torch.as_tensor(quat[rows], dtype=dtype, device=device), c, h, m)
            out[rows] = _np(r)
    return out


def e3(log, boxes=None, dtype=torch.float64, device="cpu") -> dict:
    """Lidar: replica ranges at the logged post-step poses vs the env's next_obs[:, 0:32] (the E3 pilot method)."""
    keep = _half(len(log["layout_id"]), "e3")
    pos, quat, lids = (np.asarray(log[k])[keep] for k in ("next_pos", "next_quat", "layout_id"))
    boxes = boxes if boxes is not None else layout_boxes(lids)
    rep = replica_lidar(pos, quat, lids, boxes, dtype, device)
    _tap("e3.lidar", rep)
    metrics, thresholds, checks = lidar_tiers(rep, np.asarray(log["next_obs"])[keep, :32], pos, quat, lids, boxes)
    return _result(metrics, thresholds, checks, all(checks.values()))


# ------------------------------------------------------------------ E4
def e4_score(rep_flag, bullet_flag, clear) -> dict:
    """Agreement over ALL samples, and max |clearance - DELTA| over the disagreements (0 when none)."""
    rep_flag = np.asarray(rep_flag, dtype=bool)
    bullet_flag = np.asarray(bullet_flag, dtype=bool)
    clear = np.asarray(clear, dtype=np.float64)
    agree = float((rep_flag == bullet_flag).mean())
    dis = rep_flag != bullet_flag
    band = float(np.abs(clear[dis] - geometry.DELTA).max()) if dis.any() else 0.0
    return {"agree": agree, "band": band, "n": int(rep_flag.size), "n_disagree": int(dis.sum())}


def e4_result(score) -> dict:
    T = THRESHOLDS["E4"]
    metrics = {"agree": score["agree"], "band": score["band"], "n": score["n"]}
    checks = {"agree": score["agree"] >= T["agree"], "band": score["band"] <= T["band"], "n": score["n"] > 0}
    return _result(metrics, {"agree": T["agree"], "band": T["band"], "n": 1}, checks, all(checks.values()))


def e4(strata, boxes=None, dtype=torch.float64, device="cpu") -> dict:
    """Contact flag: geometry.contact (clearance with CONTACT_SHRINK < DELTA) vs BulletOracle.contact on the
    near_surface stratum, every room box and layout box loaded into the oracle per layout."""
    from dreamnav.gpusim.oracle import BulletOracle

    s = strata["near_surface"]
    keep = _half(len(s["layout_id"]), "e4")
    s = {k: np.asarray(v)[keep] for k, v in s.items()}
    lids = np.asarray(s["layout_id"])
    boxes = boxes if boxes is not None else layout_boxes(lids)
    n = len(lids)
    bullet = np.zeros(n, dtype=bool)
    clear = np.zeros(n)
    oracle = BulletOracle()
    try:
        for lid in np.unique(lids):
            rows = np.nonzero(lids == lid)[0]
            bc, bh = boxes[int(lid)]
            oracle.clear_boxes()
            oracle.add_boxes(list(zip(bc, bh)))
            for i in rows:
                bullet[i] = oracle.contact(s["pos"][i], s["quat"][i])
            m = len(rows)
            c = torch.as_tensor(np.asarray(bc), dtype=dtype, device=device)[None].expand(m, -1, -1)
            h = torch.as_tensor(np.asarray(bh), dtype=dtype, device=device)[None].expand(m, -1, -1)
            with gpusim_precision():
                g = geometry.clearance(torch.as_tensor(np.asarray(s["pos"])[rows], dtype=dtype, device=device),
                                       torch.as_tensor(np.asarray(s["quat"])[rows], dtype=dtype, device=device), c, h,
                                       torch.ones(m, c.shape[1], dtype=torch.bool, device=device),
                                       shrink=geometry.CONTACT_SHRINK)
            clear[rows] = _np(g)
    finally:
        oracle.close()
    _tap("e4.clear", clear)
    return e4_result(e4_score(clear < geometry.DELTA, bullet, clear))


# ------------------------------------------------------------------ E5
def collision_iter_match(aviary_steps, collision, collision_iter):
    """Replica collision_iter == aviary_steps - 1 on logged collision steps, == -1 otherwise (spec rev 5)."""
    expected = np.where(np.asarray(collision, dtype=bool), np.asarray(aviary_steps) - 1, -1)
    return np.asarray(collision_iter) == expected


def strata_env_state(cs, i):
    """Row i of the collision_steps stratum as a get_sim_state()-style dict (with force_quat, done False)."""
    from dreamnav.gpusim.reference import SIM_KEYS

    s = {k: np.array(cs[k][i]) for k in SIM_KEYS + ("force_quat",)}
    s["yaw_target"] = float(s["yaw_target"])
    s["goal_index"] = int(s["goal_index"])
    s["steps"] = int(s["steps"])
    s["layout_id"] = int(cs["layout_id"][i])
    s["done"] = False
    return s


def bullet_rows(cs, config) -> dict:
    """One DreamNavEnv step from each collision_steps row (reset to its layout, set_sim_state, logged_step)."""
    from dreamnav.env import DreamNavEnv
    from dreamnav.gpusim.reference import logged_step

    env = DreamNavEnv(config)
    keys = ("next_pos", "next_obs", "reward", "terminated", "truncated", "collision", "success", "aviary_steps")
    out = {k: [] for k in keys}
    try:
        for i in range(len(cs["layout_id"])):
            s = strata_env_state(cs, i)
            env.reset(options={"layout_seed": s["layout_id"]})
            env.set_sim_state(s)
            obs, _, reward, terminated, truncated, info, _, n_steps = logged_step(
                env, np.asarray(cs["action"][i], dtype=np.float32))
            for k, v in zip(keys, (info["position"], obs, reward, terminated, truncated, info["collision"],
                                   info["is_success"], n_steps)):
                out[k].append(v)
    finally:
        env.close()
    return {k: np.asarray(v) for k, v in out.items()}


def replica_rows(states, actions, layout_ids, config, dtype=torch.float64, device="cpu") -> dict:
    """One GpuSim step from each (state dict, tracker leg, tracker arc) with its action; pre-autoreset outputs."""
    pool = build_pool(sorted({int(x) for x in np.asarray(layout_ids)}))
    sim = GpuSim(pool, n_envs=len(states), device=device, dtype=dtype, config=config)
    for i, (s, leg, arc) in enumerate(states):
        sim.from_env_state(i, s, leg, arc)
    _, _, reward, terminated, truncated, info = sim.step(torch.as_tensor(np.asarray(actions), dtype=torch.float32))
    return {"pos": _np(info["position"]), "obs": info["terminal_obs"].cpu().numpy().astype(np.float64),
            "reward": _np(reward), "terminated": terminated.cpu().numpy(), "truncated": truncated.cpu().numpy(),
            "collision": info["collision"].cpu().numpy(), "success": info["success"].cpu().numpy(),
            "collision_iter": info["collision_iter"].cpu().numpy(),
            "contact_clearance": _np(info["contact_clearance"])}


def reward_residual(r_ref, r_rep, lidar_ref, lidar_rep):
    """Δr with each simulator's own clearance penalty removed (Δ = Bullet − replica; spec rev 5, sign erratum)."""
    c_ref = np.maximum(0.0, CLEARANCE_C - np.asarray(lidar_ref, dtype=np.float64).min(axis=1))
    c_rep = np.maximum(0.0, CLEARANCE_C - np.asarray(lidar_rep, dtype=np.float64).min(axis=1))
    # reward carries −W·c, so Δr = dynamics − W·Δc and the dynamics residual is Δr + W·Δc
    return (np.asarray(r_ref, dtype=np.float64) - np.asarray(r_rep, dtype=np.float64)) + CLEARANCE_W * (c_ref - c_rep)


def e5_coll_disagreements(ref, got, clearance) -> dict:
    """E5 collision rows that disagree (any flag, or collision_iter vs aviary_steps - 1), split into rows excused by
    E4's rule and the rest (spec amendment 2026-12-04, user; made after E5's fp64 result was seen).

    A row is excused only if the disagreement is a contact decision (collision flags or iterations differ) and the
    replica's clearance at the first iteration where the two disagree, min(Bullet's crash iteration, the replica's),
    is within E4's band of DELTA. Success-only disagreements are never excused. band = max |clearance - DELTA| over
    the excused rows (0 when none)."""
    rc = np.asarray(ref["collision"]).astype(bool)
    gc = np.asarray(got["collision"]).astype(bool)
    flag = np.zeros(len(rc), dtype=bool)
    for k in ("collision", "terminated", "success"):
        flag |= np.asarray(ref[k]).astype(bool) != np.asarray(got[k]).astype(bool)
    it_bad = ~collision_iter_match(ref["aviary_steps"], rc, got["collision_iter"])
    dis = flag | it_bad
    contact_dis = (rc != gc) | (rc & gc & it_bad)
    big = np.iinfo(np.int64).max
    kb = np.where(rc, np.asarray(ref["aviary_steps"], dtype=np.int64) - 1, big)
    gi = np.asarray(got["collision_iter"], dtype=np.int64)
    kr = np.where(gi >= 0, gi, big)
    k = np.minimum(kb, kr)
    cl = np.asarray(clearance, dtype=np.float64)
    rows = np.nonzero(dis & contact_dis & (k < big))[0]
    off = np.full(len(rc), np.inf)
    off[rows] = np.abs(cl[rows, k[rows]] - geometry.DELTA)
    excused = dis & contact_dis & (off <= THRESHOLDS["E4"]["band"])
    unexcused = dis & ~excused
    return {"excused": excused, "unexcused": unexcused, "band": float(off[excused].max()) if excused.any() else 0.0}


def e5(log, strata, dtype=torch.float64, device="cpu", config=None, boxes=None, seed=0) -> dict:
    """Gate 1, one env step from logged pre-step states (rev 3; spec rev 5 bounds).

    free: up to n_free logged non-collision rows (seed); coll: every logged collision row plus the collision_steps
    stratum (PyBullet side from a restored state, bullet_rows)."""
    from dreamnav.gpusim.reference import env_state_row

    config = config or EnvConfig(scenario="challenge")
    T = THRESHOLDS["E5"]
    collision = np.asarray(log["collision"], dtype=bool)
    free_all = np.nonzero(~collision)[0]
    rng = np.random.default_rng(seed)
    free = np.sort(rng.choice(free_all, size=min(T["n_free"], len(free_all)), replace=False))
    free = free[_half(len(free), "e5.free")]
    coll = np.nonzero(collision)[0]
    coll = coll[_half(len(coll), "e5.coll")]
    rows = np.concatenate([free, coll]).astype(np.int64)
    rep = replica_rows([env_state_row(log, int(i)) for i in rows], log["action"][rows], log["layout_id"][rows],
                       config, dtype, device)
    nf = len(free)
    for k in ("pos", "obs", "reward"):
        _tap("e5.free." + k, rep[k][:nf])
    # ---- free group
    ref_obs = np.asarray(log["next_obs"][free], dtype=np.float64)
    rep_obs = rep["obs"][:nf]
    boxes = boxes if boxes is not None else layout_boxes(log["layout_id"][free])
    lm, lt, lc = lidar_tiers(rep_obs[:, :32], ref_obs[:, :32], log["next_pos"][free], log["next_quat"][free],
                             log["layout_id"][free], boxes)
    residual = (reward_residual(log["reward"][free], rep["reward"][:nf], ref_obs[:, :32], rep_obs[:, :32])
                if nf else np.zeros(0))
    done_mismatch = int(((np.asarray(log["terminated"][free]) != rep["terminated"][:nf])
                         | (np.asarray(log["truncated"][free]) != rep["truncated"][:nf])).sum())
    metrics = {"free.pos": _amax(rep["pos"][:nf] - np.asarray(log["next_pos"][free], dtype=np.float64)),
               "free.obs_state": _amax(rep_obs[:, 32:44] - ref_obs[:, 32:44]),
               "free.reward_residual": _amax(residual), "free.done": done_mismatch, "free.n": nf}
    thresholds = {"free.pos": T["pos"], "free.obs_state": T["obs_state"], "free.reward_residual": T["reward_residual"],
                  "free.done": 0, "free.n": _half_n(T["n_free"])}
    checks = {"free.pos": metrics["free.pos"] < T["pos"], "free.obs_state": metrics["free.obs_state"] < T["obs_state"],
              "free.reward_residual": metrics["free.reward_residual"] <= T["reward_residual"],
              "free.done": done_mismatch == 0, "free.n": nf >= _half_n(T["n_free"])}
    for k in lm:
        metrics["free.lidar." + k], thresholds["free.lidar." + k], checks["free.lidar." + k] = lm[k], lt[k], lc[k]
    # ---- collision group: logged collision rows, then the stratum
    ref = {k: [np.asarray(log[k][coll])] for k in ("collision", "terminated", "success", "aviary_steps")}
    got = {k: [rep[k][nf:]] for k in ("collision", "terminated", "success", "collision_iter", "contact_clearance")}
    if strata and "collision_steps" in strata:
        cs = strata["collision_steps"]
        keep = _half(len(cs["layout_id"]), "e5.strata")
        cs = {k: np.asarray(v)[keep] for k, v in cs.items()}
        bul = bullet_rows(cs, config)
        n = len(cs["layout_id"])
        rs = replica_rows([(strata_env_state(cs, i), None, 0.0) for i in range(n)], cs["action"], cs["layout_id"],
                          config, dtype, device)
        for k, v in ref.items():
            v.append(np.asarray(bul[k]))
        for k, v in got.items():
            v.append(rs[k])
    ref = {k: np.concatenate(v) for k, v in ref.items()}
    got = {k: np.concatenate(v) for k, v in got.items()}
    flags = int(sum((ref[k].astype(bool) != got[k].astype(bool)).sum() for k in ("collision", "terminated", "success")))
    iters = int((~collision_iter_match(ref["aviary_steps"], ref["collision"], got["collision_iter"])).sum())
    nc = len(ref["collision"])
    metrics.update({"coll.flags": flags, "coll.collision_iter": iters, "coll.n": nc})
    # amendment 2026-12-04 (user, after E5's fp64 result): disagreements are judged by E4's rule, no new numbers
    dis = e5_coll_disagreements(ref, got, got["contact_clearance"])
    n_exc, n_unexc = int(dis["excused"].sum()), int(dis["unexcused"].sum())
    limit = (1.0 - THRESHOLDS["E4"]["agree"]) * nc
    metrics.update({"coll.unexcused": n_unexc, "coll.excused": n_exc, "coll.excused_band": dis["band"]})
    thresholds.update({"coll.flags": "report", "coll.collision_iter": "report", "coll.n": _half_n(T["n_coll"]),
                       "coll.unexcused": 0, "coll.excused": limit, "coll.excused_band": THRESHOLDS["E4"]["band"]})
    checks.update({"coll.unexcused": n_unexc == 0, "coll.excused": n_exc <= limit, "coll.n": nc >= _half_n(T["n_coll"]),
                   "coll.excused_band": dis["band"] <= THRESHOLDS["E4"]["band"]})
    return _result(metrics, thresholds, checks, all(checks.values()))


# ------------------------------------------------------------------ Gate 2 (E5H)
def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _cause(collision, success, truncated) -> str:
    return "collision" if collision else "success" if success else "truncation" if truncated else "other"


def e5h(log, horizon=8, dtype=torch.float64, device="cpu", config=None) -> dict:
    """Gate 2 (rev 3): from each logged state k whose rows k..k+horizon-1 lie in one episode with no done among
    them, step the replica with the logged actions and compare pos, vel, ang_vel, rpy with log row k+h-1's next_*
    at every h = 1..horizon. Pass iff every channel at every h <= THRESHOLDS["E5H"][channel][h], and (A12) every
    episode end only one side sees is excused, with excused ends <= E5H_ENDS["frac"] of all starts. pos at an end
    step is the pre-reset info["position"]; a replica-ended row is dropped from vel/ang_vel/rpy at that step and from
    all later steps.
    A12 mirror case: a second sample set "e5h_end" holds every start k whose rows k..k+h_b-1 lie in one episode with
    Bullet's first done at row k+h_b-1 (h_b <= horizon); it is compared up to h_b and then dropped, except
    that a Bullet collision row is not compared at h_b (§P1.2: no contact response in the replica). At h_b a replica
    end with Bullet's cause agrees; a replica that does not end is a Bullet-only end, excused within E4's band of the
    boundary on the replica (Bullet success: goal distance vs the goal radius; Bullet collision: min clearance over
    the step's control iterations vs DELTA; truncation never); a different cause is never excused. A replica-only end
    (before h_b, or anywhere in an e5h window) is excused within the band of its own boundary, never a truncation."""
    from dreamnav.gpusim.reference import env_state_row

    bound = THRESHOLDS["E5H"]
    if bound is None:
        raise ValueError('THRESHOLDS["E5H"] is None: fill it from the restore-drift curve (T15) before Gate 2')
    config = config or EnvConfig(scenario="challenge")
    episode = np.asarray(log["episode"])
    done = np.asarray(log["terminated"], dtype=bool) | np.asarray(log["truncated"], dtype=bool)
    n = len(episode)
    starts = [k for k in range(n - horizon + 1)
              if (episode[k:k + horizon] == episode[k]).all() and not done[k:k + horizon].any()]
    starts = [starts[i] for i in _half(len(starts), "e5h")]
    end_starts = [(d - hb + 1, hb) for d in np.flatnonzero(done) for hb in range(1, horizon + 1)
                  if d - hb + 1 >= 0 and (episode[d - hb + 1:d + 1] == episode[d]).all()
                  and not done[d - hb + 1:d].any()]
    end_starts = [end_starts[i] for i in _half(len(end_starts), "e5h_end")]
    n_reg, n_end = len(starts), len(end_starts)
    err = {ch: np.zeros(horizon + 1) for ch in E5H_CHANNELS}
    band = THRESHOLDS["E4"]["band"]
    off_end = []  # |boundary offset| of each one-sided end (inf when never excused)
    n_replica_only = n_bullet_only = 0
    if n_reg + n_end:
        ks = np.asarray(starts + [k for k, _ in end_starts], dtype=np.int64)
        h_lim = np.asarray([horizon] * n_reg + [hb for _, hb in end_starts], dtype=np.int64)
        is_end = np.arange(len(ks)) >= n_reg
        pool = build_pool(sorted({int(x) for x in np.asarray(log["layout_id"])[ks]}))
        sim = GpuSim(pool, n_envs=len(ks), device=device, dtype=dtype, config=config)
        for j, k in enumerate(ks):
            sim.from_env_state(j, *env_state_row(log, int(k)))
        alive = np.ones(len(ks), dtype=bool)  # rows still compared: not ended in the replica, h <= h_lim
        for h in range(1, horizon + 1):
            alive &= h <= h_lim
            r = np.minimum(ks + h - 1, n - 1)  # rows past their h_lim are stepped but never read
            _, _, _, term, trunc, info = sim.step(torch.as_tensor(np.asarray(log["action"][r]), dtype=torch.float32))
            ended = (term | trunc).cpu().numpy().astype(bool)
            # A12 correction: pos before the autoreset; vel/ang_vel/rpy exist only after it, so an ending row is
            # dropped from them at this step, and from every channel at later steps (no longer the same flight)
            # §P1.2: Bullet's contact response is not modelled, so a Bullet collision row's terminal state is never
            # compared (the end itself is still judged below)
            bullet_end = alive & is_end & (h == h_lim)
            bcoll = bullet_end & np.asarray(log["collision"], dtype=bool)[r]
            rest = alive & ~ended & ~bcoll
            rpy_ref = _np(bullet_euler_from_quat(torch.as_tensor(np.asarray(log["next_quat"][r], dtype=np.float64))))
            got = {"pos": _np(info["position"]), "vel": _np(sim.rigid.vel), "ang_vel": _np(sim.rigid.ang_vel)}
            rpy = _np(bullet_euler_from_quat(sim.rigid.quat))
            for ch, v in (*got.items(), ("rpy", rpy)):
                _tap(f"e5h.{ch}.h{h}", v)
            err["pos"][h] = _amax((got["pos"] - log["next_pos"][r])[alive & ~bcoll])
            err["vel"][h] = _amax((got["vel"] - log["next_vel"][r])[rest])
            err["ang_vel"][h] = _amax((got["ang_vel"] - log["next_ang_vel"][r])[rest])
            err["rpy"][h] = _amax(_wrap(rpy - rpy_ref)[rest])
            if (alive & (ended | bullet_end)).any():
                success, collision = _np(info["success"]) > 0, _np(info["collision"]) > 0
                goal = np.linalg.norm(_np(info["model_next_obs"][:, 41:44]), axis=-1)
                clear = _np(info["contact_clearance"])
                it = info["collision_iter"].cpu().numpy().astype(np.int64)
                trunc_np = _np(trunc).astype(bool)
                for j in np.flatnonzero(alive & (ended | bullet_end)):
                    if bullet_end[j]:
                        b = _cause(log["collision"][r[j]], log["success"][r[j]], log["truncated"][r[j]])
                        if ended[j]:
                            if _cause(collision[j], success[j], trunc_np[j]) != b:
                                off_end.append(float("inf"))
                                n_bullet_only += 1
                            continue
                        n_bullet_only += 1
                        if b == "collision":
                            off_end.append(abs(float(clear[j].min()) - geometry.DELTA))
                        elif b == "success":
                            off_end.append(abs(float(goal[j]) - config.goal_radius))
                        else:
                            off_end.append(float("inf"))
                        continue
                    n_replica_only += 1
                    if collision[j]:
                        off_end.append(abs(float(clear[j, it[j]]) - geometry.DELTA))
                    elif success[j]:
                        off_end.append(abs(float(goal[j]) - config.goal_radius))
                    else:
                        off_end.append(float("inf"))
            alive &= ~ended & ~bullet_end
    off_end = np.asarray(off_end, dtype=np.float64)
    excused = off_end <= band
    n_exc, n_unexc = int(excused.sum()), int((~excused).sum())
    limit = int(np.floor(E5H_ENDS["frac"] * (n_reg + n_end)))
    metrics, thresholds, checks = {"n": n_reg, "n_end": n_end}, {"n": 1}, {"n": n_reg > 0}
    metrics.update({"ends.replica_only": n_replica_only, "ends.bullet_only": n_bullet_only, "ends.excused": n_exc,
                    "ends.unexcused": n_unexc, "ends.band": float(off_end[excused].max()) if n_exc else 0.0})
    thresholds.update({"ends.excused": limit, "ends.unexcused": 0, "ends.band": band})
    checks.update({"ends.excused": n_exc <= limit, "ends.unexcused": n_unexc == 0,
                   "ends.band": metrics["ends.band"] <= band})
    for ch in E5H_CHANNELS:
        for h in range(1, horizon + 1):
            key = f"{ch}.h{h}"
            metrics[key] = float(err[ch][h])
            thresholds[key] = bound[ch][h]
            checks[key] = err[ch][h] <= bound[ch][h]
    return _result(metrics, thresholds, checks, all(checks.values()))


# ------------------------------------------------------------------ E6
def _outcome(success, collision):
    return "success" if success else ("collision" if collision else "timeout")


def fly_bullet(policy, layout_ids, config) -> list[dict]:
    """policy on SubgoalObservation(DreamNavEnv) per layout: {"outcome", "gp", "pos10"} per course."""
    from dreamnav.env import DreamNavEnv
    from dreamnav.goal_progress import goal_progress
    from dreamnav.route_subgoals import SubgoalObservation

    out = []
    for lid in layout_ids:
        base = DreamNavEnv(config)
        env = SubgoalObservation(base)
        try:
            obs, _ = env.reset(options={"layout_seed": int(lid)})
            t, done, pos10 = 0, False, None
            while not done:
                obs, _, terminated, truncated, info = env.step(np.asarray(policy(obs), dtype=np.float32))
                t += 1
                if t == 10:
                    pos10 = np.asarray(info["position"], dtype=np.float64)
                done = bool(terminated or truncated)
            if pos10 is None:
                pos10 = np.asarray(info["position"], dtype=np.float64)
            gp = goal_progress(base.start, base.goals, np.asarray(base.trajectory))
            out.append({"outcome": _outcome(info["is_success"], info["collision"]), "gp": float(gp), "pos10": pos10})
        finally:
            env.close()
    return out


def fly_gpusim(policy, layout_ids, config, dtype=torch.float64, device="cpu") -> list[dict]:
    """policy on GpuSim policy_obs, one row per layout, each row's first episode only (rows are independent)."""
    from dreamnav.goal_progress import goal_progress

    pool = build_pool([int(x) for x in layout_ids])
    n = len(layout_ids)
    sim = GpuSim(pool, n_envs=n, device=device, dtype=dtype, config=config, subgoal=True)
    _, pobs = sim.reset(torch.arange(n))
    start = pool.start.numpy()
    goals = pool.goals.numpy()
    traj = [[start[i]] for i in range(n)]
    outcome, pos10, t = [None] * n, [None] * n, 0
    while any(o is None for o in outcome):
        p = pobs.cpu().numpy()
        act = np.zeros((n, 4), dtype=np.float32)
        for i in range(n):
            if outcome[i] is None:
                act[i] = policy(p[i])
        _, pobs, _, terminated, truncated, info = sim.step(torch.as_tensor(act))
        t += 1
        pos = _np(info["position"])
        term, trunc = terminated.cpu().numpy(), truncated.cpu().numpy()
        succ, coll = info["success"].cpu().numpy(), info["collision"].cpu().numpy()
        for i in range(n):
            if outcome[i] is not None:
                continue
            traj[i].append(pos[i])
            if t == 10:
                pos10[i] = pos[i]
            if term[i] or trunc[i]:
                outcome[i] = _outcome(succ[i], coll[i])
                if pos10[i] is None:
                    pos10[i] = pos[i]
    return [{"outcome": outcome[i], "gp": float(goal_progress(start[i], goals[i], np.asarray(traj[i]))),
             "pos10": pos10[i]} for i in range(n)]


def counts(outcomes) -> dict:
    return {o: int(sum(x == o for x in outcomes)) for o in OUTCOMES}


def e6(policies: dict, layout_ids, dtype=torch.float64, device="cpu", config=None, run_bullet=None,
       run_gpusim=None) -> dict:
    """Closed loop per policy: outcome agreement, |mean gp difference|, fraction of courses with the position after
    10 env steps within pos10. run_bullet / run_gpusim(policy, layout_ids) -> list of course dicts (test hook)."""
    config = config or EnvConfig(scenario="challenge")
    run_bullet = run_bullet or (lambda pol, ids: fly_bullet(pol, ids, config))
    run_gpusim = run_gpusim or (lambda pol, ids: fly_gpusim(pol, ids, config, dtype, device))
    info = {}
    T = THRESHOLDS["E6"]
    metrics, thresholds, checks = {}, {}, {}
    for name, policy in policies.items():
        b = run_bullet(policy, layout_ids)
        g = run_gpusim(policy, layout_ids)
        agree = int(sum(x["outcome"] == y["outcome"] for x, y in zip(b, g)))
        dgp = abs(float(np.mean([x["gp"] for x in b])) - float(np.mean([y["gp"] for y in g])))
        err10 = np.array([np.linalg.norm(np.asarray(x["pos10"]) - np.asarray(y["pos10"])) for x, y in zip(b, g)])
        frac10 = float((err10 < T["pos10"]).mean())
        metrics.update({f"{name}.outcome_agree": agree, f"{name}.gp": dgp, f"{name}.frac10": frac10})
        thresholds.update({f"{name}.outcome_agree": T["outcome_agree"], f"{name}.gp": T["gp"],
                           f"{name}.frac10": T["frac10"]})
        # spec A10: outcome agreement and |delta mean gp| are reported against their rev 5 limits but do not gate
        # (Bullet nudged by one float32 ulp fails them against itself); the 10-step position check gates
        info.update({f"{name}.outcome_agree": bool(agree >= T["outcome_agree"]), f"{name}.gp": bool(dgp <= T["gp"])})
        checks.update({f"{name}.frac10": frac10 >= T["frac10"]})
        metrics[f"{name}.counts_bullet"] = counts([x["outcome"] for x in b])
        metrics[f"{name}.counts_gpusim"] = counts([y["outcome"] for y in g])
    res = _result(metrics, thresholds, checks, all(checks.values()))
    res["info"] = info
    return res


# ------------------------------------------------------------------ Gate 3
def wilson(k, n, z=Z95):
    """Wilson score interval for k/n (no continuity correction)."""
    p = k / n
    centre = (k + z * z / 2) / (n + z * z)
    half = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return centre - half, centre + half, p


def newcombe_ci(k1, n1, k2, n2, z=Z95):
    """Newcombe (1998) method 10, hybrid score 95 % CI for p1 - p2 (unpaired form)."""
    l1, u1, p1 = wilson(k1, n1, z)
    l2, u2, p2 = wilson(k2, n2, z)
    d = p1 - p2
    return float(d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)), float(d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


class PilotShim:
    """The DreamNavEnv surface PathPilot reads (paths, goals, goal_index, config, _state()) for one GpuSim row."""

    def __init__(self, sim, row, config):
        self.sim, self.row, self.config = sim, row, config
        li = int(sim.layout_index[row])
        lengths = sim.pool.path_len[li]
        self.paths = [sim.pool.paths[li, k, :int(lengths[k])].cpu().numpy() for k in range(3)]
        self.goals = sim.pool.goals[li].cpu().numpy()

    @property
    def goal_index(self):
        return int(self.sim.goal_index[self.row])

    def _state(self):
        r, i = self.sim.rigid, self.row
        rpy = bullet_euler_from_quat(r.quat[i:i + 1])[0]
        return _np(torch.cat([r.pos[i], r.quat[i], rpy, r.vel[i], r.ang_vel[i]]))


def gate3_bullet(layout_ids, config) -> list[str]:
    from dreamnav.data import PathPilot
    from dreamnav.env import DreamNavEnv

    env = DreamNavEnv(config)
    out = []
    try:
        for lid in layout_ids:
            obs, _ = env.reset(options={"layout_seed": int(lid)})
            pilot = PathPilot(env)
            done = False
            while not done:
                obs, _, terminated, truncated, info = env.step(pilot.action(obs))
                done = bool(terminated or truncated)
            out.append(_outcome(info["is_success"], info["collision"]))
    finally:
        env.close()
    return out


def gate3_gpusim(layout_ids, config, dtype=torch.float64, device="cpu") -> list[str]:
    """PathPilot through PilotShim, one GpuSim row per course, each row's first episode only."""
    from dreamnav.data import PathPilot

    pool = build_pool([int(x) for x in layout_ids])
    n = len(layout_ids)
    sim = GpuSim(pool, n_envs=n, device=device, dtype=dtype, config=config, subgoal=False)
    obs, _ = sim.reset(torch.arange(n))
    pilots = [PathPilot(PilotShim(sim, i, config)) for i in range(n)]
    outcome = [None] * n
    while any(o is None for o in outcome):
        o = obs.cpu().numpy()
        act = np.zeros((n, 4), dtype=np.float32)
        for i in range(n):
            if outcome[i] is None:
                act[i] = pilots[i].action(o[i])
        obs, _, _, terminated, truncated, info = sim.step(torch.as_tensor(act))
        term, trunc = terminated.cpu().numpy(), truncated.cpu().numpy()
        succ, coll = info["success"].cpu().numpy(), info["collision"].cpu().numpy()
        for i in range(n):
            if outcome[i] is None and (term[i] or trunc[i]):
                outcome[i] = _outcome(succ[i], coll[i])
    return outcome


def gate3(layout_ids, dtype=torch.float64, device="cpu", config=None, run_bullet=None, run_gpusim=None) -> dict:
    """Gate 3 (rev 3): PathPilot outcome rates in both simulators; pass iff every Newcombe CI contains 0."""
    config = config or EnvConfig(scenario="challenge")
    ids = [int(x) for x in layout_ids]
    b = run_bullet(ids) if run_bullet else gate3_bullet(ids, config)
    g = run_gpusim(ids) if run_gpusim else gate3_gpusim(ids, config, dtype, device)
    n = len(ids)
    cb, cg = counts(b), counts(g)
    metrics = {"n": n, "differ": int(sum(x != y for x, y in zip(b, g))), "counts_bullet": cb, "counts_gpusim": cg}
    thresholds, checks = {}, {}
    for o in OUTCOMES:
        lo, hi = newcombe_ci(cb[o], n, cg[o], n)
        metrics[f"{o}_ci"] = [lo, hi]
        thresholds[f"{o}_ci"] = 0
        checks[f"{o}_ci"] = lo <= 0.0 <= hi
    return _result(metrics, thresholds, checks, all(checks.values()))


# ------------------------------------------------------------------ throughput
def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _sample_util(out, stop):
    while not stop.is_set():
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=False)
        if r.returncode == 0:
            out.extend(int(x) for x in r.stdout.split())
        stop.wait(1.0)


def throughput(n_envs=4096, steps=1000, dtype=torch.float32, device="cuda", pool=None) -> dict:
    """GpuSim transitions/s over `steps` steps of uniform [-1, 1] actions (autoreset on), peak GPU memory, and GPU
    utilisation sampled once a second with nvidia-smi ([] when nvidia-smi is absent). No target (spec §P1.3)."""
    pool = pool if pool is not None else build_pool(range(POOL_SPAN[0], POOL_SPAN[0] + 256))
    dev = torch.device(device)
    sim = GpuSim(pool, n_envs=n_envs, device=dev, dtype=dtype, seed=0)
    sim.reset()
    gen = torch.Generator(dev)
    gen.manual_seed(0)
    actions = torch.rand((steps, n_envs, 4), generator=gen, device=dev) * 2 - 1
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    samples, stop, thread = [], threading.Event(), None
    if shutil.which("nvidia-smi") is not None:
        thread = threading.Thread(target=_sample_util, args=(samples, stop), daemon=True)
        thread.start()
    _sync(dev)
    t0 = time.perf_counter()
    for k in range(steps):
        sim.step(actions[k])
    _sync(dev)
    secs = time.perf_counter() - t0
    stop.set()
    if thread is not None:
        thread.join()
    peak = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else 0.0
    return {"transitions_per_s": n_envs * steps / secs, "peak_mem_gb": float(peak), "gpu_util_samples": samples,
            "n_envs": n_envs, "steps": steps, "seconds": secs}


# ------------------------------------------------------------------ main
def _fmt(v):
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_fmt(x) for x in v) + "]"
    return str(v)


def report_lines(results: dict) -> list[str]:
    """One line per check: `<gate>.<key> <metric> <threshold> PASS|FAIL`."""
    lines = []
    for gate, res in results.items():
        for key, ok in res["checks"].items():
            lines.append(f"{gate}.{key} {_fmt(res['metrics'][key])} {_fmt(res['thresholds'][key])} "
                         f"{'PASS' if ok else 'FAIL'}")
        for key, ok in res.get("info", {}).items():
            lines.append(f"{gate}.{key} {_fmt(res['metrics'][key])} {_fmt(res['thresholds'][key])} "
                         f"INFO({'PASS' if ok else 'FAIL'})")
    return lines


def _json(x):
    if isinstance(x, dict):
        return {k: _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


E6_SPAN = (1350000, 1350050)  # plan T15: course set C
E6_CKPTS = {"final": "runs/phase12/train/psim-s0/ckpt-final", "n0200000": "runs/phase12/train/psim-s0/ckpt-n0200000"}


def e6_policies() -> dict:
    from dreamnav.gpusim.reference import ppo_policy_fn

    return {name: ppo_policy_fn(path) for name, path in E6_CKPTS.items()}


def main(argv=None):
    from dreamnav.gpusim.reference import load_log

    ap = argparse.ArgumentParser(prog="python -m dreamnav.gpusim.gate")
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--gates", default="e1,e2,e3,e4,e5")
    ap.add_argument("--strata-n", type=int, default=500)
    ap.add_argument("--e4-n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--throughput", action="store_true")
    ap.add_argument("--half", choices=("calib", "test"), default=None,
                    help="T15: keep one half of each E1-E5H sample set (gate3/E6 course sets are not split)")
    ap.add_argument("--thresholds", default=None, help="T15: JSON deep-merged into THRESHOLDS (fp32 tolerances)")
    a = ap.parse_args(argv)
    global SPLIT
    SPLIT = a.half
    if a.thresholds:
        apply_thresholds(json.loads(Path(a.thresholds).read_text()))
    dtype = getattr(torch, a.dtype)
    gates = [g for g in a.gates.split(",") if g]
    log = load_log(a.log)
    strata = {}
    if any(g in ("e1", "e2", "e4", "e5") for g in gates):
        pool = build_pool(sorted({int(x) for x in log["layout_id"]}))
        for i, kind in enumerate(PID_KINDS + ("near_surface", "collision_steps")):
            n = a.e4_n if kind == "near_surface" else a.strata_n
            strata[kind] = strata_states(kind, n, a.seed + i, pool)
    run = {"e1": lambda: e1(log, strata, dtype, a.device), "e2": lambda: e2(log, strata, dtype=dtype, device=a.device),
           "e3": lambda: e3(log, dtype=dtype, device=a.device), "e4": lambda: e4(strata, dtype=dtype, device=a.device),
           "e5": lambda: e5(log, strata, dtype, a.device),
           "e5h": lambda: e5h(log, dtype=dtype, device=a.device),
           "gate3": lambda: gate3(range(*GATE3_SPAN), dtype=dtype, device=a.device),
           "e6": lambda: e6(e6_policies(), range(*E6_SPAN), dtype=dtype, device=a.device)}
    results = {}
    for g in gates:
        results[g.upper()] = run[g]()
        for line in report_lines({g.upper(): results[g.upper()]}):
            print(line, flush=True)
    if a.throughput:
        for d in (torch.float32, torch.float64):
            r = throughput(dtype=d, device=a.device)
            results[f"throughput.{str(d).split('.')[-1]}"] = r
            print(f"throughput.{str(d).split('.')[-1]} {r['transitions_per_s']:.1f} none INFO", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(_json(results), indent=1))
    return results


if __name__ == "__main__":
    main()
