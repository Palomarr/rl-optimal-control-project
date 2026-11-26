"""Noise-free completion of guided_action and PathPilot on challenge layouts (predictions P2 and P7)."""
import argparse
import json
import time

import numpy as np

from dreamnav.config import EnvConfig, layout_seed
from dreamnav.data import PathPilot, guided_action
from dreamnav.env import DreamNavEnv
from dreamnav.layouts import challenge_layout


def run(env, seed, use_pilot):
    started = time.perf_counter()
    obs, _ = env.reset(seed=seed)
    reset_seconds = time.perf_counter() - started
    pilot = PathPilot(env) if use_pilot else None
    for _ in range(env.config.max_steps):
        action = pilot.action(obs) if pilot else guided_action(obs, env.config)
        obs, _, terminated, truncated, info = env.step(np.clip(action, -1, 1).astype(np.float32))
        if terminated or truncated:
            break
    return info, reset_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts", type=int, default=100)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output")
    args = parser.parse_args()
    config = EnvConfig(scenario="challenge")
    env = DreamNavEnv(config)
    result = {"layouts": args.layouts, "split": args.split}
    resets = []
    try:
        for name in ["guided", "astar"]:
            success = collision = timeout = 0
            legs = {kind: [0, 0] for kind in ["gate", "blocker", "open"]}  # completed, attempted
            for index in range(args.layouts):
                seed = layout_seed(args.split, index)
                info, seconds = run(env, seed, name == "astar")
                resets.append(seconds)
                success += info["is_success"]
                collision += info["collision"]
                timeout += not info["is_success"] and not info["collision"]
                reached = info["waypoints_reached"]
                for leg, kind in enumerate(challenge_layout(seed)["leg_kinds"][:reached + 1]):
                    legs[kind][0] += leg < reached
                    legs[kind][1] += 1
            result[name] = {"success": success, "collision": collision, "timeout": timeout,
                            "completion": success / args.layouts,
                            "legs": {kind: {"completed": done, "attempted": tried,
                                            "completion": done / tried if tried else None}
                                     for kind, (done, tried) in legs.items()}}
    finally:
        env.close()
    result["mean_reset_ms"] = 1000 * float(np.mean(resets))
    result["max_reset_ms"] = 1000 * float(np.max(resets))
    text = json.dumps(result, indent=2)
    if args.output:
        with open(args.output, "w") as handle:
            handle.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
