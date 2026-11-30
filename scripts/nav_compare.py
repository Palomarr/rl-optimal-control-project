"""Paired comparison of navigation runs flown on the same courses."""

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

Z = 1.959963984540054
OUTCOMES = ("success", "collision", "timeout")


def wilson(k, n, z=Z):
    centre = (k + z * z / 2) / (n + z * z)
    half = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return centre - half, centre + half


def mcnemar_exact(b, c):
    total = b + c
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, i) for i in range(min(b, c) + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def newcombe(a, b, c, d):
    n = a + b + c + d
    p1 = (a + c) / n
    p2 = (a + b) / n
    difference = p1 - p2
    l1, u1 = wilson(a + c, n)
    l2, u2 = wilson(a + b, n)
    denominator = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    phi = (a * d - b * c) / denominator if denominator else 0.0
    lower = difference - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    upper = difference + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return difference, lower, upper


def parse_bool(value):
    if value in ("True", "true", "1"):
        return True
    if value in ("False", "false", "0"):
        return False
    raise ValueError(f"not a boolean: {value!r}")


def by_layout(rows):
    keyed = {}
    for row in rows:
        layout = int(row["layout_id"])
        if layout in keyed:
            raise ValueError(f"repeated layout_id {layout}")
        keyed[layout] = row
    return keyed


def outcome_block(first, second, layouts, key):
    a = b = c = d = 0
    for layout in layouts:
        x = parse_bool(first[layout][key])
        y = parse_bool(second[layout][key])
        if x and y:
            a += 1
        elif x:
            b += 1
        elif y:
            c += 1
        else:
            d += 1
    n = a + b + c + d
    difference, lower, upper = newcombe(a, b, c, d)
    return {"cells": [a, b, c, d], "first_rate": (a + b) / n, "second_rate": (a + c) / n,
            "first_wilson": list(wilson(a + b, n)), "second_wilson": list(wilson(a + c, n)),
            "difference": difference, "newcombe": [lower, upper], "mcnemar_p": mcnemar_exact(b, c)}


def compare(first_rows, second_rows, first, second):
    first_by = by_layout(first_rows)
    second_by = by_layout(second_rows)
    if set(first_by) != set(second_by):
        raise ValueError("layout_id sets differ between the two runs")
    layouts = sorted(first_by)
    if not layouts:
        raise ValueError("no layout_id rows to compare")
    result = {"first": first, "second": second, "n": len(layouts)}
    for key in OUTCOMES:
        result[key] = outcome_block(first_by, second_by, layouts, key)
    result["lost"] = [layout for layout in layouts if parse_bool(first_by[layout]["success"])
                      and not parse_bool(second_by[layout]["success"])]
    result["prevented"] = [layout for layout in layouts if parse_bool(first_by[layout]["collision"])
                           and not parse_bool(second_by[layout]["collision"])]
    return result


def read_rows(directory):
    with (Path(directory) / "episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    controllers = {row["controller"] for row in rows}
    if len(controllers) != 1:
        raise ValueError(f"{directory}/episodes.csv must hold one controller, found {sorted(controllers)}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, metavar="NAME=DIR")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = {}
    for item in args.runs:
        name, separator, directory = item.partition("=")
        if not separator or not name or not directory:
            raise ValueError(f"--runs expects NAME=DIR, got {item!r}")
        if name in runs:
            raise ValueError(f"repeated run name {name!r}")
        runs[name] = directory
    rows = {name: read_rows(directory) for name, directory in runs.items()}
    pairs = [compare(rows[first], rows[second], first, second)
             for first, second in itertools.combinations(runs, 2)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"runs": runs, "pairs": pairs}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
