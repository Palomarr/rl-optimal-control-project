# Task: phase 12r T12 — create `dreamnav/gpusim/reference.py` and extend `dreamnav/gpusim/strata.py`

Create exactly ONE new file, `dreamnav/gpusim/reference.py`, and overwrite exactly ONE existing file,
`dreamnav/gpusim/strata.py`. Do not create, edit or delete any other file (no scratch files, no patch files).
Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`, `.claude/`, any other file under `dreamnav/`.
Do not run pytest (pybullet is not installed in your sandbox); do not install anything. Use LF line endings.

The red test file is `tests/test_gpusim_reference.py` (already in the tree; do not edit it). It must pass
(12 tests); the reviewer runs it.

**HOW TO WORK.** Transcribe the code below exactly, character for character. Do not explore the repo, do not
"improve", rename, reorder or simplify anything, do not add or remove imports. Keep your thinking before the
first write under ~1000 tokens.
1. Your FIRST tool call is the `write` that creates `dreamnav/gpusim/reference.py` with Code 1.
2. Your SECOND tool call is the `write` that overwrites `dreamnav/gpusim/strata.py` with Code 2 (the whole file).
   Code 2 is the current file with 4 import lines added under the existing imports and new code appended after
   `pid_strata`; the existing `pid_strata` function is unchanged, keep it byte for byte (the reviewer diffs it).
3. Then run `python3 -c "import ast; [ast.parse(open(f).read()) for f in ('dreamnav/gpusim/reference.py', 'dreamnav/gpusim/strata.py')]"`,
   fix only a syntax error if one is reported, and stop.

## Rules the code already follows (do not break them)
- `logged_step` wraps `base.pid.computeControl` and `base.aviary.step` with recorders and restores BOTH in the
  `finally` (one tuple assignment `pid.computeControl, aviary.step = inner_control, inner_step`). The PID inputs
  are copied BEFORE `inner_control` is called; `rpm` is taken from its output.
- `logged_step` steps the BASE env (`base.step`) and then applies `env.substitute(obs, info)` when `env` is the
  `SubgoalObservation` wrapper (this is exactly what `SubgoalObservation.step` does), so the raw obs is logged too.
- `env_snapshot` logs `force_quat = p.getLinkState(drone, 4)[1]` (PyBullet's cached link orientation, the force
  frame GpuSim needs to resume), never `quat`.
- Log rows: pre-step state under the plain names (`SIM_KEYS` + `force_quat`, `tracker_leg`, `tracker_arc`),
  post-step state under `"next_" + name`, PID records under `"ctrl_" + name` padded with NaN to 6 iterations.
- `ppo_policy_fn` normalises with `np.clip((obs - mean) / np.sqrt(var + eps), -clip, clip)` (eps INSIDE the sqrt).
- `strata.py` stays free of pybullet and gym_pybullet_drones imports.
- `_near_surface` and `_collision_steps` keep only draws whose measured clearance lies within `GAP_TOL` of the
  drawn target gap (the `ok = ...` lines); do not drop those filters.

## Code 1 (exactly this, the whole file `dreamnav/gpusim/reference.py`)
```python
"""Reference flights in DreamNavEnv for the gpusim gates (phase 12r T12).

fly_and_log flies SubgoalObservation(DreamNavEnv) and logs one row per env step: the pre-step state (get_sim_state,
force_quat and the subgoal tracker), the action, the post-step state under the prefix "next_", the outcome, the
number of aviary.step calls and, per control iteration, the PID inputs and output under the prefix "ctrl_".

force_quat is getLinkState(drone, 4)[1]: PyBullet applies the propeller forces with the links' cached world
transform, i.e. the pose at the start of the previous physics substep (T11 finding). It is what GpuSim.force_quat
must hold to resume from the logged state; it differs from quat after any physics step.
"""
import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pybullet as p

from dreamnav.env import DreamNavEnv
from dreamnav.route_subgoals import SubgoalObservation

SIM_KEYS = ("pos", "quat", "vel", "ang_vel", "last_rpy", "integral_rpy_e", "integral_pos_e", "yaw_target",
            "goal_index", "steps", "previous_action")
STATE_KEYS = SIM_KEYS + ("force_quat", "tracker_leg", "tracker_arc")
CTRL_SHAPES = {"pos": (3,), "quat": (4,), "vel": (3,), "ang_vel": (3,), "last_rpy": (3,), "integral_rpy_e": (3,),
               "integral_pos_e": (3,), "yaw_target": (), "target_vel": (3,), "yaw_rate": (), "rpm": (4,)}


def link_quat(base) -> np.ndarray:
    """The orientation PyBullet uses for the next propeller-force application (GpuSim.force_quat)."""
    return np.array(p.getLinkState(base.drone, 4, physicsClientId=base.client)[1], dtype=np.float64)


def tracker_state(env) -> tuple[int, float]:
    """(leg, arc) of the SubgoalObservation tracker; leg None -> -1; (-1, 0.0) without the wrapper."""
    tracker = getattr(env, "tracker", None)
    if tracker is None:
        return -1, 0.0
    return (-1 if tracker.leg is None else int(tracker.leg)), float(tracker.arc)


def env_snapshot(env) -> dict:
    """get_sim_state() of the base env plus force_quat, tracker_leg and tracker_arc."""
    base = env.unwrapped
    s = base.get_sim_state()
    s["force_quat"] = link_quat(base)
    s["tracker_leg"], s["tracker_arc"] = tracker_state(env)
    return s


def logged_step(env, action):
    """One env step with base.pid.computeControl and base.aviary.step wrapped by recorders (restored in a finally).

    Steps the base env and substitutes the subgoal exactly as SubgoalObservation.step does, so the raw obs is kept.
    Returns (obs, policy_obs, reward, terminated, truncated, info, ctrl, aviary_steps); ctrl is a list with one dict
    of PID inputs (taken before the call) and the rpm output per PID call.
    """
    base = env.unwrapped
    pid, aviary = base.pid, base.aviary
    inner_control, inner_step = pid.computeControl, aviary.step
    ctrl, calls = [], []

    def control(control_timestep, cur_pos, cur_quat, cur_vel, cur_ang_vel, **kwargs):
        rec = {"pos": np.array(cur_pos, dtype=np.float64), "quat": np.array(cur_quat, dtype=np.float64),
               "vel": np.array(cur_vel, dtype=np.float64), "ang_vel": np.array(cur_ang_vel, dtype=np.float64),
               "last_rpy": np.array(pid.last_rpy, dtype=np.float64),
               "integral_rpy_e": np.array(pid.integral_rpy_e, dtype=np.float64),
               "integral_pos_e": np.array(pid.integral_pos_e, dtype=np.float64),
               "yaw_target": float(kwargs["target_rpy"][2]),
               "target_vel": np.array(kwargs["target_vel"], dtype=np.float64),
               "yaw_rate": float(kwargs["target_rpy_rates"][2])}
        out = inner_control(control_timestep, cur_pos, cur_quat, cur_vel, cur_ang_vel, **kwargs)
        rec["rpm"] = np.array(out[0], dtype=np.float64)
        ctrl.append(rec)
        return out

    def step(*args, **kwargs):
        calls.append(1)
        return inner_step(*args, **kwargs)

    pid.computeControl, aviary.step = control, step
    try:
        obs, reward, terminated, truncated, info = base.step(action)
    finally:
        pid.computeControl, aviary.step = inner_control, inner_step
    policy_obs = obs if env is base else env.substitute(obs, info)
    return obs, policy_obs, reward, terminated, truncated, info, ctrl, len(calls)


def _ctrl_arrays(ctrl, iters) -> dict:
    out = {}
    for k, shape in CTRL_SHAPES.items():
        a = np.full((iters, *shape), np.nan)
        for i, rec in enumerate(ctrl):
            a[i] = rec[k]
        out["ctrl_" + k] = a
    return out


def fly_and_log(policy_fn: Callable[[np.ndarray], np.ndarray], layout_ids, config, subgoal: bool = True) -> dict:
    """Fly policy_fn on each layout (fresh env per layout) until done; one log row per env step (numpy arrays)."""
    iters = config.control_hz // config.navigation_hz
    rows = []
    for episode, layout_id in enumerate(layout_ids):
        base = DreamNavEnv(config)
        env = SubgoalObservation(base) if subgoal else base
        try:
            policy_obs, _ = env.reset(options={"layout_seed": int(layout_id)})
            done, t = False, 0
            while not done:
                pre = env_snapshot(env)
                action = np.array(policy_fn(policy_obs), dtype=np.float32).reshape(4)
                obs, next_policy_obs, reward, terminated, truncated, info, ctrl, n_steps = logged_step(env, action)
                post = env_snapshot(env)
                row = {"layout_id": int(layout_id), "episode": episode, "t": t, "action": action,
                       "policy_obs": np.asarray(policy_obs, dtype=np.float32),
                       "next_obs": np.asarray(obs, dtype=np.float32),
                       "next_policy_obs": np.asarray(next_policy_obs, dtype=np.float32),
                       "reward": float(reward), "terminated": bool(terminated), "truncated": bool(truncated),
                       "collision": bool(info["collision"]), "success": bool(info["is_success"]),
                       "aviary_steps": int(n_steps)}
                for k in STATE_KEYS:
                    row[k] = pre[k]
                    row["next_" + k] = post[k]
                row.update(_ctrl_arrays(ctrl, iters))
                rows.append(row)
                policy_obs, done, t = next_policy_obs, bool(terminated or truncated), t + 1
        finally:
            env.close()
    if not rows:
        raise ValueError("fly_and_log needs at least one layout")
    return {k: np.asarray([r[k] for r in rows]) for k in rows[0]}


def env_state_row(log: dict, i: int, prefix: str = ""):
    """Row i of a log as (get_sim_state()-style dict with force_quat, tracker_leg or None, tracker_arc).

    prefix "" gives the pre-step state, "next_" the post-step state; the dict suits DreamNavEnv.set_sim_state
    (after a reset to its layout) and GpuSim.from_env_state.
    """
    s = {k: np.array(log[prefix + k][i]) for k in SIM_KEYS + ("force_quat",)}
    s["yaw_target"] = float(s["yaw_target"])
    s["goal_index"] = int(s["goal_index"])
    s["steps"] = int(s["steps"])
    s["layout_id"] = int(log["layout_id"][i])
    s["done"] = bool(prefix) and bool(log["terminated"][i] or log["truncated"][i])
    leg = int(log[prefix + "tracker_leg"][i])
    return s, (None if leg < 0 else leg), float(log[prefix + "tracker_arc"][i])


def save_log(path, log: dict) -> None:
    np.savez_compressed(path, **log)


def load_log(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def ppo_policy_fn(checkpoint_dir) -> Callable[[np.ndarray], np.ndarray]:
    """Deterministic SB3 PPO policy on raw obs, normalised with the checkpoint's stored VecNormalize statistics."""
    from stable_baselines3 import PPO

    directory = Path(checkpoint_dir)
    # a local checkpoint written by our own training run; VecNormalize.load unpickles the same file
    with open(directory / "vecnormalize.pkl", "rb") as f:
        norm = pickle.load(f)
    mean = np.asarray(norm.obs_rms.mean, dtype=np.float64)
    var = np.asarray(norm.obs_rms.var, dtype=np.float64)
    eps, clip = float(norm.epsilon), float(norm.clip_obs)
    model = PPO.load(directory / "ppo.zip", device="cpu")

    def policy(obs):
        x = np.clip((np.asarray(obs, dtype=np.float32) - mean) / np.sqrt(var + eps), -clip, clip).astype(np.float32)
        return np.asarray(model.predict(x, deterministic=True)[0], dtype=np.float32)

    return policy
```

## Code 2 (exactly this, the whole file `dreamnav/gpusim/strata.py`)
```python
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
```
