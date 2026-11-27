"""Pilot registry for data collection: named action policies with per-episode streams."""
import math

import numpy as np

from .data import PathPilot, guided_action
from .env import heading_rotation, lidar_directions

PILOT_NAMES = ("random", "guided", "astar", "risky", "yaw")
ALIASES = {"route": "astar"}


def default_pilots(scenario):
    return [("random", .35), ("astar" if scenario == "challenge" else "guided", .65)]


def parse_pilots(text, scenario):
    if text is None:
        return default_pilots(scenario)
    if not text:
        raise ValueError("pilot specification must not be empty")
    spec = []
    seen = set()
    for item in text.split(","):
        parts = item.split(":")
        if len(parts) != 2:
            raise ValueError(f"pilot item must be name:weight, got {item!r}")
        name, weight_text = parts
        name = ALIASES.get(name, name)
        if name not in PILOT_NAMES:
            raise ValueError(f"unknown pilot {name!r}")
        weight = float(weight_text)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"pilot weight for {name!r} must be a positive finite number")
        if name in seen:
            raise ValueError(f"pilot {name!r} appears more than once")
        if name == "astar" and scenario != "challenge":
            raise ValueError("pilot astar is only available in the challenge scenario")
        seen.add(name)
        spec.append((name, weight))
    return spec


def choose_pilot(spec, u):
    weights = [weight for _, weight in spec]
    thresholds = np.cumsum(weights) / np.sum(weights)
    for (name, _), threshold in zip(spec, thresholds):
        if u < threshold:
            return name
    return spec[-1][0]


def make_pilot(name, env, config, seed, episode):
    if name == "random":
        return RandomPilot()
    if name in ("guided", "astar"):
        return BasePilot(env, config, name)
    base = BasePilot(env, config, "astar" if config.scenario == "challenge" else "guided")
    rng = np.random.default_rng([seed, episode])
    if name == "risky":
        return RiskyPilot(base, config, rng)
    return YawPilot(base, config, rng)


class RandomPilot:
    label = "random"

    def action(self, obs, noise):
        return noise


class BasePilot:
    def __init__(self, env, config, kind):
        self.config = config
        self.label = kind
        self.path = PathPilot(env) if kind == "astar" else None

    def action(self, obs, noise):
        return (self.path.action(obs) if self.path else guided_action(obs, self.config)) + .2 * noise


class RiskyPilot:
    label = "risky"

    def __init__(self, base, config, rng):
        self.base = base
        self.config = config
        self.rng = rng
        self.remaining = 0
        self.excursion = False
        self.speed = 0.0

    def action(self, obs, noise):
        if self.remaining == 0:
            self.excursion = self.rng.random() < .3
            self.remaining = int(self.rng.integers(10, 31))
            self.speed = float(self.rng.uniform(.3, 1.0))
        self.remaining -= 1
        base = self.base.action(obs, noise)
        if not self.excursion:
            return base
        i = 8 + int(np.argmin(obs[8:24]))
        import pybullet as p
        rotation = np.asarray(p.getMatrixFromQuaternion(p.getQuaternionFromEuler(obs[35:38]))).reshape(3, 3)
        d = np.array((lidar_directions() @ rotation.T)[i], dtype=float)
        d[2] = 0
        d = d / np.linalg.norm(d)
        command = heading_rotation(obs[37]).T @ d
        return np.r_[self.speed * command[:2], 0, 0] + .2 * noise


class YawPilot:
    label = "yaw"

    def __init__(self, base, config, rng):
        self.base = base
        self.config = config
        self.rng = rng
        self.remaining = 0
        self.rate = 0.0

    def action(self, obs, noise):
        if self.remaining == 0:
            self.rate = float(self.rng.uniform(-1, 1))
            self.remaining = int(self.rng.integers(10, 21))
        self.remaining -= 1
        action = np.array(self.base.action(obs, noise), dtype=float)
        action[3] = self.rate
        return action
