"""Pure dream-side functions: the dream reward, the CEM plausibility predicate and a batched subgoal."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnv

from . import route_subgoals
from .data import read_episodes, segments
from .layouts import challenge_layout
from .model import collision_probability


def dream_reward(distance_before, distance_after, min_range, action, previous_action, collision, reached, config):
    """Tensors with batch dim N; returns reward [N] in distance_before.dtype. collision/reached: bool or float [N]."""
    f = distance_before.dtype
    distance_after = distance_after.to(f)
    min_range = min_range.to(f)
    action = action.to(f)
    previous_action = previous_action.to(f)
    collision = collision.to(f)
    reached = reached.to(f)
    return (config.progress_weight * (distance_before - distance_after)
            - config.collision_weight * collision
            - config.smoothness_weight * (action - previous_action).square().sum(-1)
            - config.clearance_weight * (
                config.clearance_distance - min_range).clamp_min(0)
            - config.time_cost
            + config.goal_bonus * reached)


def plausible_step(prediction, fed, risk, config):
    """bool [N]: all-finite prediction and risk, and the four CEMPlanner._member_rollout predicates."""
    finite = torch.isfinite(prediction).all(-1) & torch.isfinite(risk)
    p = torch.nan_to_num(prediction)
    ok = (p[:, 41:44] - fed[:, 41:44]).norm(dim=-1) < .6
    ok = ok & (p[:, 32:35].norm(dim=-1) < 4)
    ok = ok & (p[:, :32].min(-1).values > -.25)
    ok = ok & (p[:, :32].max(-1).values < config.lidar_range + .5)
    return finite & ok


def pad_paths(paths):
    """list of (L_i, 2+) arrays -> (float64 array [P, Lmax, 2] padded by repeating each path's last point, int64 lengths [P])."""
    arrays = [np.asarray(p, dtype=np.float64)[:, :2] for p in paths]
    lmax = max(a.shape[0] for a in arrays)
    padded = np.empty((len(arrays), lmax, 2), dtype=np.float64)
    for i, a in enumerate(arrays):
        padded[i, :a.shape[0]] = a
        padded[i, a.shape[0]:] = a[-1]
    lengths = np.array([a.shape[0] for a in arrays], dtype=np.int64)
    return padded, lengths


def batched_subgoal(paths, waypoint, position, start_arc, lookahead=0.8):
    """paths [N, L, 2] float64 torch (padded); waypoint, position [N, 3]; start_arc [N].

    Returns (point [N, 3], arc [N]) equal to route_subgoals.subgoal row by row.
    """
    paths = paths.to(torch.float64)
    waypoint = waypoint.to(torch.float64)
    position = position.to(torch.float64)
    start_arc = start_arc.to(torch.float64)
    n = paths.shape[0]
    path = paths[..., :2]
    seg = path[:, 1:] - path[:, :-1]
    length = seg.norm(dim=-1)
    arcs = torch.cat([torch.zeros(n, 1, dtype=torch.float64, device=paths.device),
                      length.cumsum(1)], 1)
    total = arcs[:, -1]

    # project_forward
    s = torch.minimum(torch.clamp_min(start_arc, 0.0), total)
    valid = (length > 0) & (arcs[:, 1:] >= s[:, None])
    safe = torch.where(length > 0, length, torch.ones_like(length))
    xy = position[:, :2][:, None]
    fraction = ((xy - path[:, :-1]) * seg).sum(-1) / safe ** 2
    fraction = torch.minimum(
        torch.tensor(1.0, dtype=torch.float64, device=paths.device),
        torch.maximum(fraction, torch.maximum((s[:, None] - arcs[:, :-1]) / safe,
                                              torch.zeros_like(fraction))))
    distance = (path[:, :-1] + fraction[..., None] * seg - xy).norm(dim=-1)
    distance = torch.where(valid, distance, torch.full_like(distance, float("inf")))
    j = distance.argmin(1)
    gather = j[:, None]
    arc = torch.where(
        torch.isinf(distance.min(1).values),
        s,
        arcs[:, :-1].gather(1, gather).squeeze(1)
        + fraction.gather(1, gather).squeeze(1) * length.gather(1, gather).squeeze(1))

    # point_at
    t = torch.minimum(torch.clamp_min(arc + lookahead, 0.0), total)
    hit = (length > 0) & (t[:, None] <= arcs[:, 1:])
    k = hit.int().argmax(1)
    none = ~hit.any(1)
    kg = k[:, None, None].expand(n, 1, 2)
    lam = ((t - arcs[:, :-1].gather(1, k[:, None]).squeeze(1))
           / safe.gather(1, k[:, None]).squeeze(1))
    xy_point = (path.gather(1, kg) + lam[:, None, None] * seg.gather(1, kg)).squeeze(1)
    xy_point = torch.where(none[:, None], path[:, -1], xy_point)

    # subgoal
    point = torch.where((arc + lookahead >= total)[:, None], waypoint,
                        torch.cat([xy_point, waypoint[:, 2:3]], 1))
    return point, arc


NAMES = ("fed", "actions", "position", "waypoint", "arc", "path_id", "paths", "collision", "segment_end",
         "episode", "step", "layout_id", "starts")


class StartWindows:
    def __init__(self, directories, subgoal, burn_in=5):
        """Flat per-step arrays over every episode of every directory (data.read_episodes order).

        numpy attributes (S = total logged steps):
          fed [S,44] float32 (observations; [41:44] = subgoal - position when subgoal), actions [S,4] float32,
          position [S,3] float64 (= episode positions[t]), waypoint [S,3] float64 (= goals[leg]), arc [S] float64,
          path_id [S] int64 (-1 when not subgoal), paths [P,Lmax,2] float64 (pad_paths; shape (0,1,2) when not subgoal),
          collision [S] bool, segment_end [S] int64 (flat index one past the step's segment end),
          episode [S] int64, step [S] int64, layout_id [S] int64,
          starts [W] int64 (flat indices s with s - segment_begin >= burn_in and s < segment_end).
        """
        episodes, scenarios = [], []
        for d in directories:
            d = Path(d)
            eps = read_episodes(d)
            manifest = d / "manifest.json"
            for ep in eps:
                if "scenario" in ep:
                    sc = str(ep["scenario"])
                elif manifest.exists():
                    sc = json.loads(manifest.read_text())["env_config"]["scenario"]
                else:
                    raise ValueError(f"no scenario for episode in {d} (no key, no manifest.json)")
                episodes.append(ep)
                scenarios.append(sc)
        all_paths = []
        fed_rows, action_rows, position_rows, waypoint_rows, arc_rows, path_id_rows = [], [], [], [], [], []
        collision_rows, segment_end_rows, episode_rows, step_rows, layout_rows = [], [], [], [], []
        starts = []
        offset = 0
        for e, (ep, sc) in enumerate(zip(episodes, scenarios)):
            T = len(ep["actions"])
            leg = np.concatenate([[0], np.cumsum(ep["goal_changed"])[:-1]]).astype(np.int64)
            fed_e = ep["observations"].astype(np.float32).copy()
            position_e = ep["positions"][:T].astype(np.float64)
            waypoint_e = ep["goals"][leg].astype(np.float64)
            if subgoal:
                if sc != "challenge":
                    raise ValueError("subgoal windows need challenge episodes")
                layout = challenge_layout(int(ep["layout_id"]))
                if not np.allclose(layout["goals"], ep["goals"]):
                    raise ValueError(f"layout mismatch for episode {e}")
                first = len(all_paths)
                all_paths.extend(layout["paths"])
                path_id_e = first + leg
                arc_e = np.zeros(T)
                for b, end in segments(ep):
                    arc = 0.0
                    for t in range(b, end):
                        point, arc = route_subgoals.subgoal(
                            all_paths[path_id_e[t]], ep["goals"][leg[t]], ep["positions"][t], arc)
                        fed_e[t, 41:44] = point - ep["positions"][t]
                        arc_e[t] = arc
            else:
                arc_e = np.zeros(T)
                path_id_e = np.full(T, -1, np.int64)
            segment_end_e = np.empty(T, dtype=np.int64)
            episode_e = np.full(T, e, dtype=np.int64)
            step_e = np.arange(T, dtype=np.int64)
            layout_e = np.full(T, int(ep["layout_id"]), dtype=np.int64)
            for b, end in segments(ep):
                segment_end_e[b:end] = offset + end
                starts.extend(offset + t for t in range(b + burn_in, end))
            collision_e = ep["collisions"].astype(bool)
            actions_e = ep["actions"].astype(np.float32)
            fed_rows.append(fed_e)
            action_rows.append(actions_e)
            position_rows.append(position_e)
            waypoint_rows.append(waypoint_e)
            arc_rows.append(arc_e.astype(np.float64))
            path_id_rows.append(path_id_e)
            collision_rows.append(collision_e)
            segment_end_rows.append(segment_end_e)
            episode_rows.append(episode_e)
            step_rows.append(step_e)
            layout_rows.append(layout_e)
            offset += T
        self.fed = np.concatenate(fed_rows).astype(np.float32)
        self.actions = np.concatenate(action_rows).astype(np.float32)
        self.position = np.concatenate(position_rows).astype(np.float64)
        self.waypoint = np.concatenate(waypoint_rows).astype(np.float64)
        self.arc = np.concatenate(arc_rows).astype(np.float64)
        self.path_id = np.concatenate(path_id_rows).astype(np.int64)
        self.collision = np.concatenate(collision_rows)
        self.segment_end = np.concatenate(segment_end_rows).astype(np.int64)
        self.episode = np.concatenate(episode_rows).astype(np.int64)
        self.step = np.concatenate(step_rows).astype(np.int64)
        self.layout_id = np.concatenate(layout_rows).astype(np.int64)
        self.starts = np.asarray(starts, dtype=np.int64)
        self.paths = pad_paths(all_paths)[0] if all_paths else np.zeros((0, 1, 2))
        self.burn_in = burn_in
        self.subgoal = subgoal

    def to(self, device):
        """Returns a dict of torch tensors (same names) on device; numpy arrays stay on self."""
        return {name: torch.as_tensor(getattr(self, name), device=device) for name in NAMES}


class DreamVecEnv(VecEnv):
    def __init__(self, model, windows, config, n_envs=1024, calibration=(1.0, 0.0), subgoal=True,
                 max_steps=100, seed=0, device="cpu", burn_in=5):
        if subgoal and config.scenario != "challenge":
            raise ValueError("subgoal dreams need scenario challenge")
        from .env import DreamNavEnv
        real = DreamNavEnv(config)
        observation_space = real.observation_space
        action_space = real.action_space
        real.close()
        self.n_envs = n_envs
        super().__init__(n_envs, observation_space, action_space)
        self.model = model
        self.windows = windows
        self.config = config
        self.subgoal = subgoal
        self.max_steps = max_steps
        self.burn_in = burn_in
        self.device = torch.device(device)
        self.ca, self.cb = float(calibration[0]), float(calibration[1])
        self.win = windows.to(self.device)
        self.start_generator = torch.Generator().manual_seed(seed)
        self.collision_generator = torch.Generator(device=self.device)
        self.collision_generator.manual_seed(seed + 1)
        self.fed = torch.zeros(n_envs, 44, dtype=torch.float32, device=self.device)
        self.p = torch.zeros(n_envs, 3, dtype=torch.float64, device=self.device)
        self.w = torch.zeros(n_envs, 3, dtype=torch.float64, device=self.device)
        self.arc = torch.zeros(n_envs, dtype=torch.float64, device=self.device)
        self.path_id = torch.full((n_envs,), -1, dtype=torch.int64, device=self.device)
        self.prev = torch.zeros(n_envs, 4, dtype=torch.float32, device=self.device)
        self.steps = torch.zeros(n_envs, dtype=torch.int64, device=self.device)
        self.start = torch.zeros(n_envs, dtype=torch.int64, device=self.device)
        self.hidden = None
        self.last_prediction = None
        self.last_risk = None
        self._actions = None
        self._counts = {"steps": 0, "episodes": 0, "arrival": 0, "collision": 0, "implausible": 0, "truncated": 0}

    def reset_to(self, env_ids, starts):
        with torch.inference_mode():
            win = self.win
            ids = torch.as_tensor(np.asarray(list(env_ids), dtype=np.int64), device=self.device)
            s = torch.as_tensor(np.asarray(starts, dtype=np.int64), device=self.device)
            self.fed[ids] = win["fed"][s]
            self.p[ids] = win["position"][s]
            self.w[ids] = win["waypoint"][s]
            self.arc[ids] = win["arc"][s]
            self.path_id[ids] = win["path_id"][s]
            self.prev[ids] = win["actions"][s - 1]
            self.steps[ids] = 0
            self.start[ids] = s
            offsets = torch.arange(-self.burn_in, 0, device=self.device)
            idx = s[:, None] + offsets[None]
            _, _, h = self.model(win["fed"][idx], win["actions"][idx])
            if h is None:
                self.hidden = None
            elif self.hidden is None:
                self.hidden = torch.zeros(h.shape[0], self.num_envs, h.shape[2], dtype=h.dtype, device=self.device)
                self.hidden[:, ids] = h
            else:
                self.hidden[:, ids] = h
            return self.fed.cpu().numpy().astype(np.float32)

    def reset(self):
        draw = torch.randint(len(self.windows.starts), (self.num_envs,), generator=self.start_generator)
        return self.reset_to(range(self.num_envs), self.windows.starts[draw.numpy()])

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        with torch.inference_mode():
            win = self.win
            n = self.num_envs
            config = self.config
            a = torch.as_tensor(np.asarray(self._actions), dtype=torch.float32, device=self.device)
            a = a.reshape(n, 4).clamp(-1.0, 1.0)
            pred, logit, h = self.model.step(self.fed, a, self.hidden)
            self.hidden = h
            risk = collision_probability(logit, self.ca, self.cb)
            plausible = plausible_step(pred, self.fed, risk, config)
            collide = plausible & (torch.rand(n, generator=self.collision_generator, device=self.device) < risk)
            goal_fed = self.p + self.fed[:, 41:44].to(torch.float64)
            p_next = goal_fed - pred[:, 41:44].to(torch.float64)
            before = (self.w - self.p).norm(dim=-1)
            after = (self.w - p_next).norm(dim=-1)
            reached = plausible & ~collide & (after < config.goal_radius)
            safe = torch.nan_to_num(pred)
            reward = dream_reward(before, after, safe[:, :32].min(-1).values, a, self.prev,
                                  collide, reached, config)
            reward = torch.where(plausible, reward, torch.full_like(reward, -config.collision_weight))
            self.steps += 1
            terminated = ~plausible | collide | reached
            truncated = ~terminated & (self.steps >= self.max_steps)
            p_safe = torch.nan_to_num(p_next)
            next_fed = safe.clone()
            if self.subgoal:
                point, arc = batched_subgoal(win["paths"][self.path_id], self.w, p_safe, self.arc)
                next_fed[:, 41:44] = (point - p_safe).to(torch.float32)
                self.arc = arc
            self.last_prediction = pred
            self.last_risk = risk
            self.fed, self.p, self.prev = next_fed, p_next, a
            done = terminated | truncated
            infos = [{} for _ in range(n)]
            for i in torch.nonzero(done).flatten().tolist():
                if not bool(plausible[i]):
                    end = "implausible"
                elif bool(collide[i]):
                    end = "collision"
                elif bool(reached[i]):
                    end = "arrival"
                else:
                    end = "truncated"
                infos[i] = {"terminal_observation": next_fed[i].cpu().numpy().astype(np.float32),
                            "dream_end": end}
                if end == "truncated":
                    infos[i]["TimeLimit.truncated"] = True
                self._counts[end] += 1
            if bool(done.any()):
                done_ids = torch.nonzero(done).flatten().cpu().numpy()
                draw = torch.randint(len(self.windows.starts), (len(done_ids),), generator=self.start_generator)
                self.reset_to(done_ids, self.windows.starts[draw.numpy()])
            self._counts["steps"] += n
            self._counts["episodes"] += int(done.sum())
            return (self.fed.cpu().numpy().astype(np.float32), reward.cpu().numpy().astype(np.float32),
                    done.cpu().numpy().astype(bool), infos)

    def pop_counts(self):
        out = dict(self._counts)
        for key in self._counts:
            self._counts[key] = 0
        return out

    def close(self):
        return None

    def get_attr(self, attr_name, indices=None):
        n = len(list(self._get_indices(indices)))
        if attr_name == "render_mode":
            return [None] * n
        return [getattr(self, attr_name)] * n

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError(method_name)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(list(self._get_indices(indices)))

    def seed(self, seed=None):
        if seed is None:
            return [None] * self.num_envs
        self.start_generator.manual_seed(int(seed))
        self.collision_generator.manual_seed(int(seed) + 1)
        return [int(seed)] * self.num_envs


def dream_replay(model, windows, config, n_windows=2000, seed=0, calibration=(1.0, 0.0), subgoal=True,
                 device="cpu", starts=None):
    """D0: replay the logged actions of n windows (or the given flat starts) to each segment's end."""
    if starts is None:
        starts = np.random.default_rng(seed).choice(windows.starts, n_windows, replace=False)
    starts = np.asarray(starts, dtype=np.int64)
    n = len(starts)
    env = DreamVecEnv(model, windows, config, n_envs=n, calibration=calibration, subgoal=subgoal,
                      max_steps=10**9, seed=seed, device=device)
    env.reset_to(range(n), starts)
    ends = windows.segment_end[starts]
    alive = np.ones(n, dtype=bool)
    dream_steps = dream_crashes = implausible = arrivals = 0
    logged_steps = int((ends - starts).sum())
    logged_crashes = int(windows.collision[ends - 1].sum())
    k = 0
    while alive.any():
        t = starts + k
        actions = np.zeros((n, 4), dtype=np.float32)
        actions[alive] = windows.actions[t[alive]]
        _, _, done, infos = env.step(actions)
        for i in np.flatnonzero(alive):
            dream_steps += 1
            if done[i]:
                end = infos[i]["dream_end"]
                if end == "collision":
                    dream_crashes += 1
                elif end == "implausible":
                    implausible += 1
                elif end == "arrival":
                    arrivals += 1
                alive[i] = False
            elif t[i] + 1 >= ends[i]:
                alive[i] = False
        k += 1
    return {"windows": n, "dream_steps": dream_steps, "logged_steps": logged_steps,
            "dream_crashes": dream_crashes, "logged_crashes": logged_crashes,
            "dream_crash_per_step": dream_crashes / max(dream_steps, 1),
            "logged_crash_per_step": logged_crashes / max(logged_steps, 1),
            "implausible": implausible, "arrivals": arrivals}
