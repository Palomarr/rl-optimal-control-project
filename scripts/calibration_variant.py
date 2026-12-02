"""Write a variant checkpoint with an adjusted risk threshold and verify the change."""
import argparse
import math
from pathlib import Path

import torch


def same(x, y) -> bool:
    """Return True if x and y match exactly (no tolerance)."""
    if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
        return (
            isinstance(x, torch.Tensor)
            and isinstance(y, torch.Tensor)
            and x.dtype == y.dtype
            and x.shape == y.shape
            and torch.equal(x, y)
        )
    if isinstance(x, dict) or isinstance(y, dict):
        return isinstance(x, dict) and isinstance(y, dict) and set(x) == set(y) and all(
            same(x[k], y[k]) for k in x
        )
    if isinstance(x, (list, tuple)) or isinstance(y, (list, tuple)):
        return (
            type(x) is type(y)
            and len(x) == len(y)
            and all(same(a, b) for a, b in zip(x, y))
        )
    return bool(x == y)


def differing_keys(a: dict, b: dict) -> set:
    """Return top-level keys missing from one dict or whose values are not same."""
    out = set()
    for key in set(a) | set(b):
        if key not in a or key not in b:
            out.add(key)
        elif not same(a[key], b[key]):
            out.add(key)
    return out


def write_variant(source, output, threshold=1.0) -> set:
    """Write a copy of the checkpoint with only risk_threshold changed, then verify it."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    source_ckpt = torch.load(source, map_location="cpu", weights_only=True)
    if "collision_a" not in source_ckpt:
        raise ValueError("checkpoint is missing 'collision_a'; refusing to write variant")
    variant = dict(source_ckpt)
    variant["risk_threshold"] = float(threshold)
    torch.save(variant, output)
    reloaded = torch.load(output, map_location="cpu", weights_only=True)
    return differing_keys(source_ckpt, reloaded)


def _finite_number(value) -> bool:
    """Return True if value is a finite int or float (not a bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def planner_calibration_problems(checkpoint: dict) -> list:
    """Return a list of human-readable problems; empty when all conditions hold."""
    problems = []
    calibration = checkpoint.get("calibration")
    if not isinstance(calibration, dict) or calibration.get("regime") != "planner":
        problems.append("calibration regime is not 'planner'")
    if "collision_a" not in checkpoint or not _finite_number(checkpoint["collision_a"]) or not checkpoint["collision_a"] > 0:
        problems.append("collision_a must be a positive finite number")
    if "collision_b" not in checkpoint or not _finite_number(checkpoint["collision_b"]):
        problems.append("collision_b must be a finite number")
    t = checkpoint.get("risk_threshold")
    if "risk_threshold" not in checkpoint or not _finite_number(t) or not (0 < t < 1):
        problems.append("risk_threshold must be a finite number in (0, 1)")
    return problems


def main(argv=None) -> int:
    """CLI entry point; returns 0 when only risk_threshold changed (or was already equal)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--threshold", type=float, default=1.0)
    args = parser.parse_args(argv)
    if not (math.isfinite(args.threshold) and 0 < args.threshold <= 1):
        print(f"refused: --threshold {args.threshold} must be finite and in (0, 1]")
        return 2
    changed = write_variant(args.source, args.output, threshold=args.threshold)
    print(f"changed: {sorted(changed)}")
    if changed == {"risk_threshold"}:
        return 0
    if changed == set():
        source_ckpt = torch.load(args.source, map_location="cpu", weights_only=True)
        if "risk_threshold" in source_ckpt and float(source_ckpt["risk_threshold"]) == args.threshold:
            return 0
    Path(args.output).unlink(missing_ok=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
