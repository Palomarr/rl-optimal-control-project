"""Time one control step (plan + history update) of the CEM planner on a checkpoint."""

import argparse
import time

import numpy
import torch

from dreamnav.config import EnvConfig, MPCConfig, save_json
from dreamnav.model import checkpoint_calibration, load_world_model
from dreamnav.planner import CEMPlanner

KEYS = ("world", "architecture", "parameters", "warmup", "steps", "deadline_ms", "mean_ms", "p95_ms",
        "max_ms", "act_mean_ms", "observe_mean_ms", "over_deadline_fraction")


def observation_at(k):
    observation = numpy.zeros(44, dtype=numpy.float32)
    observation[:32] = 2.0
    observation[41] = 3.0 - 0.001 * k
    return observation


def bench(world, warmup=40, steps=300, seed=0):
    torch.set_num_threads(1)
    model, metadata = load_world_model(world)
    a, b, threshold = checkpoint_calibration(metadata)
    planner = CEMPlanner(model, EnvConfig(**metadata["env_config"]), MPCConfig(), seed,
                         calibration=[(a, b)], risk_threshold=threshold)
    zeros = numpy.zeros(4, dtype=numpy.float32)
    for k in range(warmup):
        planner.observe_transition(observation_at(k), zeros)
    act_times = []
    observe_times = []
    for k in range(warmup, warmup + steps):
        observation = observation_at(k)
        start = time.perf_counter()
        action = planner.act(observation)
        act_times.append((time.perf_counter() - start) * 1000.0)
        start = time.perf_counter()
        planner.observe_transition(observation, action)
        observe_times.append((time.perf_counter() - start) * 1000.0)
    times = numpy.array(act_times) + numpy.array(observe_times)
    return {
        "world": str(world),
        "architecture": metadata.get("architecture", "gru"),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "warmup": warmup,
        "steps": steps,
        "deadline_ms": 100.0,
        "mean_ms": float(times.mean()),
        "p95_ms": float(numpy.percentile(times, 95)),
        "max_ms": float(times.max()),
        "act_mean_ms": float(numpy.array(act_times).mean()),
        "observe_mean_ms": float(numpy.array(observe_times).mean()),
        "over_deadline_fraction": float((times > 100.0).mean()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", nargs="+", required=True)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    results = []
    for world in args.world:
        result = bench(world, args.warmup, args.steps, args.seed)
        results.append(result)
        print(f"{result['world']}: {result['architecture']} mean {result['mean_ms']:.1f} ms, "
              f"p95 {result['p95_ms']:.1f} ms, max {result['max_ms']:.1f} ms")
    save_json(args.output, results)
    return 0


if __name__ == "__main__":
    main()
