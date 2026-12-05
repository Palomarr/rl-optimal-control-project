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
