"""Episode storage and sequence sampling with explicit waypoint boundaries."""
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import check_not_reserved, config_dict, layout_seed, save_json
from .env import DreamNavEnv, heading_rotation, lidar_directions


def guided_action(obs, config):
    """Local goal attraction + range repulsion; used only for data and diagnostics."""
    velocity = .65 * obs[41:44]
    norm = np.linalg.norm(velocity)
    if norm > .6:
        velocity *= .6 / norm
    import pybullet as p
    rotation = np.asarray(p.getMatrixFromQuaternion(p.getQuaternionFromEuler(obs[35:38]))).reshape(3, 3)
    rays = lidar_directions() @ rotation.T
    weight = np.maximum(0, .6 - obs[:32]) / .6
    velocity -= .35 * (rays * weight[:, None]).sum(axis=0)
    command = heading_rotation(obs[37]).T @ velocity
    return np.clip(np.r_[command / [config.max_speed_xy, config.max_speed_xy, config.max_speed_z], 0], -1, 1).astype(np.float32)


LOOKAHEAD = 0.4
WINDOW = 20


def repel_and_command(velocity, obs, config):
    """The repulsion and body-frame command half of guided_action, for any world-frame velocity."""
    velocity = np.array(velocity, dtype=float)
    import pybullet as p
    rotation = np.asarray(p.getMatrixFromQuaternion(p.getQuaternionFromEuler(obs[35:38]))).reshape(3, 3)
    rays = lidar_directions() @ rotation.T
    weight = np.maximum(0, .6 - obs[:32]) / .6
    velocity -= .35 * (rays * weight[:, None]).sum(axis=0)
    command = heading_rotation(obs[37]).T @ velocity
    return np.clip(np.r_[command / [config.max_speed_xy, config.max_speed_xy, config.max_speed_z], 0], -1, 1).astype(np.float32)


class PathPilot:
    """Follows the layout's A* path with a look-ahead point (map-privileged; data collection only)."""

    def __init__(self, env):
        self.env = env
        self.leg = -1
        self.index = 0

    def action(self, obs):
        env = self.env
        leg = env.goal_index
        if leg != self.leg:
            self.leg = leg
            self.index = 0
        path = env.paths[leg]
        pos = env._state()[:3]
        goal = env.goals[leg]
        last = min(self.index + WINDOW, len(path) - 1)
        best = self.index
        best_distance = np.linalg.norm(path[best] - pos[:2])
        for i in range(self.index + 1, last + 1):
            distance = np.linalg.norm(path[i] - pos[:2])
            if distance < best_distance:
                best, best_distance = i, distance
        self.index = best
        arc = 0.0
        target = path[-1]
        for i in range(self.index, len(path)):
            if arc >= LOOKAHEAD:
                target = path[i]
                break
            if i + 1 < len(path):
                arc += np.linalg.norm(path[i + 1] - path[i])
        d = target - pos[:2]
        speed = min(.6, .65 * np.linalg.norm(goal - pos))
        velocity = np.r_[d / max(np.linalg.norm(d), 1e-6) * speed, np.clip(.65 * (goal[2] - pos[2]), -.4, .4)]
        return repel_and_command(velocity, obs, env.config)


STEP_KEYS = ["observations", "actions", "next_observations", "collisions", "terminated", "truncated",
             "goal_changed", "goal_progress", "sensor_validity"]


def save_episode(path, rows, env, layout_id, pilot):
    arrays = {key: np.asarray(rows[key]) for key in STEP_KEYS}
    centers = np.array([center for center, _ in env.obstacles], dtype=np.float64).reshape(-1, 3)
    halves = np.array([half for _, half in env.obstacles], dtype=np.float64).reshape(-1, 3)
    np.savez_compressed(path, **arrays,
                        layout_id=np.array(layout_id), timestep=np.arange(len(rows["actions"])),
                        positions=np.asarray(env.trajectory), goals=env.goals,
                        pilot=np.array(pilot), room=env.room, start=env.start,
                        obstacle_centers=centers, obstacle_halves=halves, gates=env.gates,
                        scenario=np.array(env.config.scenario))


def collect(root, config, split="train", transitions=200_000, seed=0, pilots=None, eval_only=False):
    from .pilots import choose_pilot, default_pilots, make_pilot, parse_pilots
    spec = parse_pilots(pilots, config.scenario)
    first = layout_seed(split, seed)
    if transitions < 1:
        raise ValueError("transitions must be positive")
    directory = Path(root) / split
    directory.mkdir(parents=True, exist_ok=True)
    if list(directory.glob("episode-*.npz")):
        raise ValueError(f"{directory} already contains episodes. Use a fresh data directory.")
    env = DreamNavEnv(config)
    rng = np.random.default_rng(seed)
    count = episode = collisions = successes = timeouts = 0
    transitions_by_pilot = {}
    complete = False
    started = time.perf_counter()
    try:
        while count < transitions:
            current_seed = layout_seed(split, seed + episode)
            check_not_reserved(current_seed)
            obs, _ = env.reset(seed=current_seed)
            rows = {key: [] for key in STEP_KEYS}
            noise = np.zeros(4)
            pilot = make_pilot(choose_pilot(spec, rng.random()), env, config, seed, episode)
            for step in range(config.max_steps):
                if step % 8 == 0:
                    noise = rng.uniform(-1, 1, 4) * [1, 1, .65, .6]
                action = np.clip(pilot.action(obs, noise), -1, 1).astype(np.float32)
                next_obs, _, terminated, truncated, info = env.step(action)
                values = [obs, action, info["model_next_observation"], info["collision"], terminated, truncated,
                          info["goal_changed"], info["goal_progress"], info["sensor_validity"]]
                for key, value in zip(rows, values):
                    rows[key].append(value)
                obs = next_obs
                if terminated or truncated:
                    break
            label = pilot.label
            save_episode(directory / f"episode-{episode:06d}.npz", rows, env, current_seed, label)
            count += len(rows["actions"])
            collisions += int(info["collision"])
            successes += int(info["is_success"])
            timeouts += int(truncated)
            transitions_by_pilot[label] = transitions_by_pilot.get(label, 0) + len(rows["actions"])
            episode += 1
            if episode % 10 == 0 or count >= transitions:
                print(f"{split}: {count} transitions, {episode} episodes, {collisions} collisions", flush=True)
        complete = True
    finally:
        try:
            env.close()
        finally:
            manifest = {"schema_version": 3, "split": split, "env_config": config_dict(config), "seed": seed,
                        "pilot": ("astar-privileged" if config.scenario == "challenge" else "guided-local") if spec == default_pilots(config.scenario) else "mix",
                        "transitions": count, "requested_transitions": transitions, "episodes": episode,
                        "collision_episodes": collisions, "success_episodes": successes, "timeout_episodes": timeouts,
                        "transitions_by_pilot": transitions_by_pilot, "seconds": time.perf_counter() - started,
                        "note": "Complete episodes; count may exceed requested budget. Seeds are disjoint by split.",
                        "mix": {"pilots": [[name, weight] for name, weight in spec], "scenario": config.scenario,
                                "layout_ranges": [[first, first + episode - 1]] if episode >= 1 else []},
                        "eval_only": bool(eval_only) or split == "test",
                        "complete": complete}
            save_json(directory / "manifest.json", manifest)
    return manifest


def read_episodes(directory):
    paths = sorted(Path(directory).glob("episode-*.npz"))
    if not paths:
        raise ValueError(f"No episodes found in {directory}; run collect first.")
    episodes = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            episodes.append({key: archive[key] for key in archive.files})
    return episodes


def cap_episodes(episodes, limit=None):
    """Leading episodes, whole, until their transition count reaches limit (None keeps all)."""
    if limit is None:
        return episodes
    if limit < 1:
        raise ValueError("train_transitions must be positive")
    kept = []
    count = 0
    for episode in episodes:
        kept.append(episode)
        count += len(episode["actions"])
        if count >= limit:
            break
    return kept


def segments(episode):
    end = episode["goal_changed"] | episode["terminated"] | episode["truncated"]
    start = 0
    for index in np.flatnonzero(end):
        yield start, int(index) + 1
        start = int(index) + 1
    if start < len(end):
        yield start, len(end)


def lead_labels(collisions, steps):
    """For every flagged step T, steps max(0, T - steps + 1) ... T are true; all else false."""
    labels = np.zeros(len(collisions), dtype=bool)
    for t in np.flatnonzero(collisions):
        labels[max(0, t - steps + 1):t + 1] = True
    return labels


class EpisodeWindows(Dataset):
    def __init__(self, episodes, length=32, lead_steps=None):
        self.episodes = episodes
        self.length = length
        if lead_steps is not None:
            self.lead = [lead_labels(ep["collisions"], lead_steps) for ep in episodes]
        self.windows = []
        for ep_index, ep in enumerate(episodes):
            for begin, end in segments(ep):
                for start in range(begin, end, max(1, length // 2)):
                    self.windows.append((ep_index, start, min(end, start + length)))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        ep_index, start, end = self.windows[index]
        ep = self.episodes[ep_index]
        count = end - start
        result = {}
        for key in ["observations", "actions", "next_observations", "collisions", "sensor_validity"]:
            source = ep[key][start:end].astype(np.float32)
            padded = np.zeros((self.length, *source.shape[1:]), dtype=np.float32)
            padded[:count] = source
            result[key] = torch.from_numpy(padded)
        mask = torch.zeros(self.length)
        mask[:count] = 1
        result["mask"] = mask
        if getattr(self, "lead", None) is not None:
            source = self.lead[ep_index][start:end].astype(np.float32)
            padded = np.zeros((self.length, *source.shape[1:]), dtype=np.float32)
            padded[:count] = source
            result["lead"] = torch.from_numpy(padded)
        return result


def training_statistics(episodes):
    observations = np.concatenate([ep["observations"] for ep in episodes])
    mean = observations.mean(axis=0)
    std = np.maximum(observations.std(axis=0), .1)
    return mean.astype(np.float32), std.astype(np.float32)
