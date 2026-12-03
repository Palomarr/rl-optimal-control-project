"""Time one control step (plan + history update) of the CEM planner on a checkpoint."""

import argparse
import json
import time

from pathlib import Path

import numpy
import torch

from dreamnav.config import EnvConfig, MPCConfig, save_json
from dreamnav.model import checkpoint_calibration, load_world_model
from dreamnav.planner import CEMPlanner

KEYS = ("world", "architecture", "parameters", "warmup", "steps", "deadline_ms", "mean_ms", "p95_ms",
        "max_ms", "act_mean_ms", "observe_mean_ms", "over_deadline_fraction")
ENSEMBLE_KEYS = KEYS + ("members", "ensemble_config", "risk_threshold")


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


def bench_ensemble(worlds, ensemble_config, warmup=40, steps=300, seed=0):
    """One CEMPlanner over all members, timed exactly as bench() times one model."""
    if len(worlds) < 2:
        raise ValueError("--ensemble-config needs at least 2 --world entries")
    config = json.loads(Path(ensemble_config).read_text())
    if len(config["members"]) != len(worlds):
        raise ValueError(
            f"ensemble config lists {len(config['members'])} members but {len(worlds)} worlds were given")
    if [str(w) for w in worlds] != config["members"]:
        raise ValueError("--world paths differ from the ensemble config members (same paths, same order)")
    torch.set_num_threads(1)
    models, metadata = [], []
    for world in worlds:
        model, member_metadata = load_world_model(world)
        models.append(model)
        metadata.append(member_metadata)
    calibration = [checkpoint_calibration(m)[:2] for m in metadata]
    threshold = float(config["risk_threshold"])
    planner = CEMPlanner(models, EnvConfig(**metadata[0]["env_config"]), MPCConfig(), seed,
                         calibration=calibration, risk_threshold=threshold)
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
    architectures = {m.get("architecture", "gru") for m in metadata}
    return {
        "world": str(ensemble_config),
        "architecture": architectures.pop() if len(architectures) == 1 else "mixed",
        "parameters": int(sum(sum(p.numel() for p in model.parameters()) for model in models)),
        "warmup": warmup,
        "steps": steps,
        "deadline_ms": 100.0,
        "mean_ms": float(times.mean()),
        "p95_ms": float(numpy.percentile(times, 95)),
        "max_ms": float(times.max()),
        "act_mean_ms": float(numpy.array(act_times).mean()),
        "observe_mean_ms": float(numpy.array(observe_times).mean()),
        "over_deadline_fraction": float((times > 100.0).mean()),
        "members": [str(w) for w in worlds],
        "ensemble_config": str(ensemble_config),
        "risk_threshold": threshold,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", nargs="+", required=True)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ensemble-config")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    results = []
    if args.ensemble_config is not None:
        if len(args.world) < 2:
            parser.error("--ensemble-config needs at least 2 --world entries")
        result = bench_ensemble(args.world, args.ensemble_config, args.warmup, args.steps, args.seed)
        results.append(result)
        print(f"{result['world']}: ensemble of {len(result['members'])} {result['architecture']} "
              f"mean {result['mean_ms']:.1f} ms, p95 {result['p95_ms']:.1f} ms, max {result['max_ms']:.1f} ms")
    else:
        for world in args.world:
            result = bench(world, args.warmup, args.steps, args.seed)
            results.append(result)
            print(f"{result['world']}: {result['architecture']} mean {result['mean_ms']:.1f} ms, "
                  f"p95 {result['p95_ms']:.1f} ms, max {result['max_ms']:.1f} ms")
    save_json(args.output, results)
    return 0


if __name__ == "__main__":
    main()
