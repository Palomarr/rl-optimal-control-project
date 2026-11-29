"""Measure how many lead steps a steady flight needs to come to rest, per direction."""

import argparse
import math

import numpy as np

from dreamnav.config import EnvConfig, save_json
from dreamnav.data import read_episodes
from dreamnav.env import DreamNavEnv


def typical_speed(position_arrays, hz=10):
    steps = np.concatenate([np.linalg.norm(np.diff(p, axis=0), axis=1) * hz for p in position_arrays])
    return float(np.percentile(steps, 90))


def steady_step(speeds):
    for n in range(10, len(speeds) + 1):
        window = speeds[n - 5:n]
        if max(window) - min(window) < 0.01:
            return n
    return None


def braking_count(positions, tolerance=0.05):
    rest = positions[-1]
    for n in range(len(positions)):
        if np.linalg.norm(positions[n] - rest) <= tolerance:
            return int(n)


def gated_lead(count):
    required = int(count) + 1
    gated = next((g for g in (3, 5, 10) if g >= required), None)
    return {"B": int(count), "required_lead": required, "gated_lead": gated}


def measure(direction, speed, config=None):
    config = config or EnvConfig(scenario="empty")
    limit = config.max_speed_xy
    if direction == "forward":
        action = np.array([speed / limit, 0, 0, 0], dtype=np.float32)
    elif direction == "sideways":
        action = np.array([0, speed / limit, 0, 0], dtype=np.float32)
    elif direction == "diagonal":
        limit = math.sqrt(2) * limit
        c = speed / limit
        action = np.array([c, c, 0, 0], dtype=np.float32)
    else:
        raise ValueError(f"unknown direction {direction!r}; use forward, sideways or diagonal")
    if speed > limit:
        raise ValueError(f"speed {speed} m/s exceeds the max_speed {limit} m/s for {direction}")
    hz = config.navigation_hz
    zero = np.zeros(4, dtype=np.float32)
    env = DreamNavEnv(config)
    try:
        _, info = env.reset(seed=900_600)
        positions = [np.array(info["position"], dtype=np.float64)]
        speeds = None
        steady_at = None
        for _ in range(40):
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                raise RuntimeError("the episode ended before the flight became steady")
            positions.append(np.array(info["position"], dtype=np.float64))
            speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) * hz
            steady_at = steady_step(speeds)
            if steady_at is not None:
                break
        if steady_at is None:
            raise RuntimeError("the speed was not steady after 40 steps of flight")
        steady_speed = float(speeds[-1])
        braking = [positions[-1]]
        slow = 0
        for _ in range(100):
            _, _, terminated, truncated, info = env.step(zero)
            if terminated or truncated:
                raise RuntimeError("the episode ended before the drone came to rest")
            braking.append(np.array(info["position"], dtype=np.float64))
            step_speed = float(np.linalg.norm(braking[-1] - braking[-2]) * hz)
            slow = slow + 1 if step_speed < 0.01 else 0
            if slow == 5:
                break
        else:
            raise RuntimeError("the drone never came to rest within 100 steps")
        return {
            "direction": direction,
            "commanded_speed": float(speed),
            "steady_speed": steady_speed,
            "steps_to_steady": int(steady_at),
            "braking_count": braking_count(np.asarray(braking)),
            "stopping_distance_m": float(np.linalg.norm(braking[-1] - braking[0])),
        }
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    position_arrays = []
    for directory in args.data:
        for episode in read_episodes(directory):
            position_arrays.append(episode["positions"])
    v90 = typical_speed(position_arrays)
    limit = EnvConfig(scenario="empty").max_speed_xy
    forward = measure("forward", min(v90, limit))
    sideways = measure("sideways", min(v90, limit))
    diagonal = measure("diagonal", min(v90, math.sqrt(2) * limit))
    counts = gated_lead(max(m["braking_count"] for m in (forward, sideways, diagonal)))
    report = {
        "v90": float(v90),
        "data": list(args.data),
        "forward": forward,
        "sideways": sideways,
        "diagonal": diagonal,
        "B": counts["B"],
        "required_lead": counts["required_lead"],
        "gated_lead": counts["gated_lead"],
    }
    save_json(args.output, report)
    return 0


if __name__ == "__main__":
    main()
