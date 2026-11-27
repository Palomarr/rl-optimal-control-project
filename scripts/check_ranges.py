"""Check the layout ranges of every dataset under a data root: in-block, unreserved, disjoint, as planned."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from dreamnav.config import RESERVED_LAYOUT_IDS, SPLIT_OFFSET

PLANNED_FILE = "planned-ranges.json"
PLANNED_KEYS = {"name", "first", "last", "scenarios"}
RETIRED_FILES = ("retired directory still holds episode files; keep only its manifest.json here and move the "
                 "episode files outside the data root (do not delete them: they may not be reproducible from "
                 "their seeds), or stop passing --retired for it")


def collect_planned(root):
    path = Path(root) / PLANNED_FILE
    if not path.is_file():
        return []
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise ValueError(f"{path}: {PLANNED_FILE} must hold a list of rows.")
    for row in rows:
        valid = (isinstance(row, dict) and set(row) == PLANNED_KEYS
                 and isinstance(row["name"], str)
                 and type(row["first"]) is int and type(row["last"]) is int
                 and row["first"] <= row["last"]
                 and isinstance(row["scenarios"], list) and len(row["scenarios"]) > 0
                 and all(isinstance(scenario, str) for scenario in row["scenarios"]))
        if not valid:
            raise ValueError(f"{path}: bad row {row!r} in {PLANNED_FILE}; a row has exactly name (str), "
                             "first <= last (ints) and scenarios (non-empty list of str).")
    return rows


def collect_entries(root, retired=()):
    root = Path(root)
    retired = [Path(directory) for directory in retired]
    used, entries = set(), []
    for manifest_path in sorted(root.rglob("manifest.json")):
        directory = manifest_path.parent
        manifest = json.loads(manifest_path.read_text())
        split = manifest["split"]
        if "mix" in manifest:
            ranges = manifest["mix"]["layout_ranges"]
        elif manifest["episodes"]:
            first = SPLIT_OFFSET[split] + manifest["seed"]
            ranges = [[first, first + manifest["episodes"] - 1]]
        else:
            ranges = []
        hits = [n for n, other in enumerate(retired) if directory.resolve().is_relative_to(other.resolve())]
        used.update(hits)
        file_ids = []
        for episode in sorted(directory.glob("episode-*.npz")):
            with np.load(episode) as data:
                file_ids.append(int(data["layout_id"]))
        entries.append({"path": str(directory), "split": split, "scenario": manifest["env_config"]["scenario"],
                        "ranges": ranges, "retired": bool(hits), "legacy": "mix" not in manifest,
                        "file_ids": sorted(file_ids) if file_ids else None})
    for n, directory in enumerate(retired):
        if n not in used:
            raise ValueError(f"--retired {directory} retires no entry under {root}: a retired set keeps its "
                             "manifests so that its ranges stay checked.")
    return entries


def intersect(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def find_problems(entries, planned=()):
    problems = []
    low, high = RESERVED_LAYOUT_IDS
    for entry in entries:
        path, ranges = entry["path"], entry["ranges"]
        offset = SPLIT_OFFSET[entry["split"]]
        for first, last in ranges:
            if first > last or first < offset or last >= offset + 1_000_000:
                problems.append(f"{path}: range [{first}, {last}] is empty or leaves the {entry['split']} block "
                                f"[{offset}, {offset + 1_000_000})")
            if intersect([first, last], [low, high - 1]):
                problems.append(f"{path}: range [{first}, {last}] enters the reserved ids [{low}, {high})")
        if entry["retired"]:
            if entry["file_ids"] is not None:
                problems.append(f"{path}: {RETIRED_FILES}")
            continue
        if entry["file_ids"] is not None:
            covered = sorted(layout_id for first, last in ranges for layout_id in range(first, last + 1))
            if entry["file_ids"] != covered:
                problems.append(f"{path}: the layout ids of the episode files are not the ids of its ranges")
        for n, a in enumerate(ranges):
            for b in ranges[n + 1:]:
                if intersect(a, b):
                    problems.append(f"{path}: its ranges {a} and {b} intersect")
    for n, a in enumerate(entries):
        for b in entries[n + 1:]:
            if a["scenario"] != b["scenario"]:
                continue
            if not any(intersect(x, y) for x in a["ranges"] for y in b["ranges"]):
                continue
            if a["retired"] and b["retired"]:
                continue
            if (a["retired"] and b["legacy"]) or (b["retired"] and a["legacy"]):
                continue
            problems.append(f"{a['path']} and {b['path']}: {a['scenario']} ranges intersect")
    for entry in entries:
        for row in planned:
            if entry["scenario"] not in row["scenarios"]:
                continue
            if any(intersect(pair, [row["first"], row["last"]]) for pair in entry["ranges"]):
                problems.append(f"{entry['path']}: enters the planned range '{row['name']}' "
                                f"[{row['first']}, {row['last']}]")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default="data")
    parser.add_argument("--retired", nargs="*", default=[])
    args = parser.parse_args(argv)
    try:
        entries = collect_entries(args.root, args.retired)
        planned = collect_planned(args.root)
    except ValueError as error:
        print(f"error: {error}")
        return 1
    for entry in entries:
        print(entry["path"], entry["split"], entry["scenario"], entry["ranges"])
    for row in planned:
        print("planned", row["name"], row["scenarios"], [row["first"], row["last"]])
    problems = find_problems(entries, planned)
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
