"""Per-step log analysis: firing, shadow and applied vetoes, true clearance, gate passes, crash speeds."""

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from dreamnav.layouts import challenge_layout

NUISANCE = 0.5
GATE_WINDOW = 10
OVERSPEED = 1.116
PRE_IMPACT = 5


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


veto_gate_check = load("veto_gate_check")


def layout_episode(layout_id):
    layout = challenge_layout(int(layout_id))
    boxes = layout["boxes"]
    return {"room": layout["room"],
            "obstacle_centers": np.array([center for center, _ in boxes], dtype=np.float64).reshape(-1, 3),
            "obstacle_halves": np.array([half for _, half in boxes], dtype=np.float64).reshape(-1, 3),
            "gates": layout["gates"]}


def true_clearance(points, layout_id):
    centers, halves, _, _ = veto_gate_check.boxes(layout_episode(layout_id))
    distance, _ = veto_gate_check.box_distances(np.asarray(points, dtype=np.float64), centers, halves)
    return distance.min(axis=1) - veto_gate_check.CONTACT


def episodes(steps):
    controllers = sorted({str(row.get("controller")) for row in steps})
    if len(controllers) > 1:
        raise ValueError(f"one controller per steps.csv, got {controllers}")
    groups = {}
    for row in steps:
        groups.setdefault((int(row["layout_id"]), int(row["episode"])), []).append(row)
    return [sorted(rows, key=lambda row: int(row["step"])) for rows in groups.values()]


def positions(rows):
    # steps.csv x, y, z are the position BEFORE the step: row t's move is positions[t + 1] - positions[t].
    return np.array([[float(row["x"]), float(row["y"]), float(row["z"])] for row in rows], dtype=np.float64)


def step_speeds(rows):
    points = positions(rows)
    return np.linalg.norm(np.diff(points, axis=0), axis=1) / veto_gate_check.STEP_SECONDS


def summarise(steps):
    groups = episodes(steps)
    if not groups:
        raise ValueError("no step rows")
    total = sum(len(rows) for rows in groups)
    firing = [np.array([int(row["firing"]) > 0 for row in rows]) for rows in groups]
    changed = sum(row["changed"] == "True" for rows in groups for row in rows)
    clearances = []
    crossings = 0
    for rows in groups:
        layout_id = int(rows[0]["layout_id"])
        points = positions(rows)
        applied = np.array([row["applied"] == "True" for row in rows])
        if applied.any():
            clearances.extend(float(value) for value in true_clearance(points[applied], layout_id))
        crossings += len(veto_gate_check.gate_crossings(
            {"positions": points, "gates": layout_episode(layout_id)["gates"]}))
    clearances = np.array(clearances, dtype=np.float64)
    count = int(len(clearances))
    if count:
        spread = {"median": float(np.median(clearances)), "p10": float(np.percentile(clearances, 10)),
                  "p90": float(np.percentile(clearances, 90))}
        nuisance = float((clearances >= NUISANCE).sum() / count)
    else:
        spread = {"median": None, "p10": None, "p90": None}
        nuisance = None
    return {"steps": total,
            "firing_fraction": float(sum(int(flags.sum()) for flags in firing) / total),
            "episode_median_firing_fraction": float(np.median([flags.mean() for flags in firing])),
            "shadow_changed": int(changed), "shadow_changed_fraction": changed / total,
            "applied": count, "applied_fraction": count / total,
            "applied_clearance": spread, "nuisance_fraction": nuisance,
            "gate_crossings": int(crossings)}


def by_layout(steps):
    keyed = {}
    for rows in episodes(steps):
        layout_id = int(rows[0]["layout_id"])
        if layout_id in keyed:
            raise ValueError(f"more than one episode for layout_id {layout_id}")
        keyed[layout_id] = rows
    return keyed


def cross_run_gate_vetoes(a_steps, c_steps, window=GATE_WINDOW):
    a_by, c_by = by_layout(a_steps), by_layout(c_steps)
    result = {}
    for layout_id in sorted(set(a_by) & set(c_by)):
        a_rows = a_by[layout_id]
        indices = veto_gate_check.gate_crossings(
            {"positions": positions(a_rows), "gates": layout_episode(layout_id)["gates"]})
        crossings = [int(a_rows[k]["step"]) for k in indices]
        near = sorted(int(row["step"]) for row in c_by[layout_id]
                      if row["applied"] == "True"
                      and any(abs(int(row["step"]) - k) <= window for k in crossings))
        result[layout_id] = {"a_crossings": crossings, "c_applied_near": near}
    return result


def crash_speeds(steps, crashed):
    peaks = {}
    for rows in episodes(steps):
        layout_id = int(rows[0]["layout_id"])
        if layout_id not in crashed:
            continue
        if layout_id in peaks:
            raise ValueError(f"more than one episode for layout_id {layout_id}")
        speeds = step_speeds(rows)
        peaks[layout_id] = float(speeds[-PRE_IMPACT:].max()) if len(speeds) else 0.0
    missing = sorted(set(crashed) - set(peaks))
    if missing:
        raise ValueError(f"crashed layouts with no logged steps: {missing}")
    overspeed = sum(peak > OVERSPEED for peak in peaks.values())
    return {"crashes": len(peaks), "peaks": peaks, "overspeed": int(overspeed),
            "overspeed_share": overspeed / len(peaks) if peaks else None}


def crashed_layouts(episode_rows):
    return {int(row["layout_id"]) for row in episode_rows if row["collision"] == "True"}


def read_rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", required=True, metavar="NAME=DIR")
    parser.add_argument("--gate-pair", nargs=2, metavar=("A", "C"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    steps = {}
    crashed = {}
    for item in args.run:
        name, separator, directory = item.partition("=")
        if not separator or not name or not directory:
            raise ValueError(f"--run expects NAME=DIR, got {item!r}")
        if name in steps:
            raise ValueError(f"repeated run name {name!r}")
        steps[name] = read_rows(Path(directory) / "steps.csv")
        crashed[name] = crashed_layouts(read_rows(Path(directory) / "episodes.csv"))
    report = {"runs": {name: summarise(rows) for name, rows in steps.items()},
              "crash_speeds": {name: crash_speeds(rows, crashed[name]) for name, rows in steps.items()}}
    if args.gate_pair:
        first, second = args.gate_pair
        report["gate_vetoes"] = cross_run_gate_vetoes(steps[first], steps[second])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
