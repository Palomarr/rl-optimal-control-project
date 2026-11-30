"""Table the steady speed and stopping distance for each direction and speed."""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

SPEEDS = (0.2, 0.4, 0.6, 0.8)


def commanded_speeds(direction, max_speed_xy=0.8):
    if direction in ("forward", "sideways"):
        return list(SPEEDS)
    if direction == "diagonal":
        return [s * math.sqrt(2) for s in SPEEDS]
    raise ValueError(f"unknown direction {direction!r}; use forward, sideways or diagonal")


def build_table(measure):
    directions = ("forward", "sideways", "diagonal")
    table = {direction: [] for direction in directions}
    for direction in directions:
        for speed in commanded_speeds(direction):
            result = measure(direction, speed)
            table[direction].append([result["steady_speed"], result["stopping_distance_m"]])
    table["commanded"] = {direction: commanded_speeds(direction) for direction in directions}
    table["source"] = "scripts/braking.py:measure"
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        raise ValueError(f"{output} exists; refusing to overwrite")
    spec = importlib.util.spec_from_file_location("braking", Path(__file__).with_name("braking.py"))
    braking = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(braking)
    table = build_table(braking.measure)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(table, indent=2) + "\n")
    print(json.dumps(table, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
