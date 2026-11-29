"""Velocity-veto trigger check on logged episodes: gate passes, LiDAR-vs-true gap, per-ray trigger.

Reads logged episodes only; it flies nothing and builds no environment. True clearance is the distance from
the logged drone centre to the nearest box surface (room walls, ceiling, floor, obstacles) stored in each episode.
"""

import argparse
from pathlib import Path

import numpy as np
import pybullet as p

from dreamnav.config import save_json
from dreamnav.data import read_episodes
from dreamnav.env import lidar_directions

CONTACT = 0.062
STOP_DISTANCE = 0.150
STOP_SPEED = 0.794
STEP_SECONDS = 0.1
HALF_WINDOW = 5
EFFECT = 0.05
NEAR = (0.5, 0.3)


def stop_linear(v):
    return STOP_DISTANCE * (v / STOP_SPEED)


def stop_squared(v):
    return STOP_DISTANCE * (v / STOP_SPEED) ** 2


STOPS = {"linear": stop_linear, "squared": stop_squared}


def keep_out(v, stop, margin):
    return CONTACT + stop(v) + STEP_SECONDS * v + margin


def check_path(data, split):
    if split == "test" or any(part.startswith("test-") for part in Path(data).parts):
        raise ValueError(f"refusing to read reserved test data: {data} / {split}")


def boxes(episode):
    W = float(episode["room"][1])
    room = [([0, -W, 1.5], [4, .06, 1.5]), ([0, W, 1.5], [4, .06, 1.5]),
            ([-4, 0, 1.5], [.06, W, 1.5]), ([4, 0, 1.5], [.06, W, 1.5]),
            ([0, 0, 3], [4, W, .06]), ([0, 0, -.035], [4, W, .03])]
    centers = np.array([c for c, _ in room] + [c for c in episode["obstacle_centers"]], dtype=np.float64)
    halves = np.array([h for _, h in room] + [h for h in episode["obstacle_halves"]], dtype=np.float64)
    horizontal = np.ones(len(centers), dtype=bool)
    horizontal[4:6] = False                                 # ceiling and floor
    gate_x = episode["gates"][:, 0]
    gate_wall = np.array([False] * 6 + [bool(abs(h[0] - 0.06) < 1e-9 and len(gate_x)
                                             and np.abs(gate_x - c[0]).min() < 1e-9)
                                        for c, h in zip(episode["obstacle_centers"], episode["obstacle_halves"])])
    return centers, halves, horizontal, gate_wall


def box_distances(points, centers, halves):
    closest = np.clip(points[:, None, :], centers[None] - halves[None], centers[None] + halves[None])
    delta = closest - points[:, None, :]
    distance = np.linalg.norm(delta, axis=2)
    return distance, delta / np.maximum(distance, 1e-9)[:, :, None]


def gate_crossings(episode):
    positions = episode["positions"]
    crossings = []
    for gx, centre, width in episode["gates"]:
        side = positions[:, 0] - gx
        for k in np.flatnonzero(np.sign(side[:-1]) * np.sign(side[1:]) < 0):
            t = side[k] / (side[k] - side[k + 1])
            y = positions[k, 1] + t * (positions[k + 1, 1] - positions[k, 1])
            if abs(y - centre) <= width / 2:
                crossings.append(int(k))
    return crossings


def ray_closing(observations):
    closing = np.zeros((len(observations), 32))
    directions = lidar_directions()
    for t, observation in enumerate(observations.astype(np.float64)):
        rotation = np.asarray(p.getMatrixFromQuaternion(p.getQuaternionFromEuler(observation[35:38].tolist()))).reshape(3, 3)
        closing[t] = (directions @ rotation.T) @ observation[32:35]
    return np.maximum(closing, 0.0)


def step_table(episodes):
    keys = ["true", "true_horizontal", "vertical_nearest", "lidar", "closing_nearest", "speed_xy", "window",
            "ranges", "closing", "validity"]
    columns = {key: [] for key in keys}
    passes, crashes, pass_minimum = [], [], []
    gates = offset = 0
    crash_surface = {"gate_wall": 0, "other": 0}
    for episode in episodes:
        observations = episode["observations"]
        T = len(observations)
        positions = episode["positions"][:T].astype(np.float64)
        velocity = observations[:, 32:35].astype(np.float64)
        centers, halves, horizontal, gate_wall = boxes(episode)
        distance, direction = box_distances(positions, centers, halves)
        nearest = distance.argmin(axis=1)
        rows = np.arange(T)
        true = distance[rows, nearest]
        window = np.zeros(T, dtype=bool)
        for k in gate_crossings(episode):
            low, high = max(0, k - HALF_WINDOW), min(T - 1, k + HALF_WINDOW)
            window[low:high + 1] = True
            passes.append((offset + low, offset + high + 1))
            pass_minimum.append(float(true[low:high + 1].min()))
        gates += len(episode["gates"])
        if episode["collisions"].any():
            crashes.append((offset, offset + T))
            final, _ = box_distances(episode["positions"][-1:].astype(np.float64), centers, halves)
            crash_surface["gate_wall" if gate_wall[int(final.argmin())] else "other"] += 1
        validity = episode["sensor_validity"].astype(bool)
        columns["true"].append(true)
        columns["true_horizontal"].append(distance[:, horizontal].min(axis=1))
        columns["vertical_nearest"].append(~horizontal[nearest])
        columns["lidar"].append(np.where(validity, observations[:, :32], np.inf).min(axis=1))
        columns["closing_nearest"].append(np.maximum(0.0, np.einsum("tk,tk->t", direction[rows, nearest], velocity)))
        columns["speed_xy"].append(np.linalg.norm(velocity[:, :2], axis=1))
        columns["window"].append(window)
        columns["ranges"].append(observations[:, :32].astype(np.float64))
        columns["closing"].append(ray_closing(observations))
        columns["validity"].append(validity)
        offset += T
    table = {key: np.concatenate(value) for key, value in columns.items()}
    table.update(passes=passes, crashes=crashes, pass_minimum=np.asarray(pass_minimum), gates=gates,
                 episodes=len(episodes), crash_surface=crash_surface)
    return table


def gap_statistics(tables, limit, key="true"):
    true = np.concatenate([table[key] for table in tables])
    lidar = np.concatenate([table["lidar"] for table in tables])
    vertical = np.concatenate([table["vertical_nearest"] for table in tables])
    near = true < limit
    gap = (lidar - true)[near]
    if gap.size == 0:
        return {"n": 0}
    return {"n": int(gap.size), "median": float(np.median(gap)), "p90": float(np.percentile(gap, 90)),
            "p95": float(np.percentile(gap, 95)), "p99": float(np.percentile(gap, 99)), "max": float(gap.max()),
            "under_read_fraction": float((gap < 0).mean()),
            "floor_ceiling_nearest": int(vertical[near].sum()) if key == "true" else 0}


def pass_summary(table, firing, effective=None):
    hits = sum(bool(firing[low:high].any()) for low, high in table["passes"])
    window = table["window"]
    result = {"passes_firing": hits, "passes": len(table["passes"]),
              "window_steps_firing": float(firing[window].mean()) if window.any() else None,
              "all_steps_firing": float(firing.mean())}
    if effective is not None:
        fired = firing & window
        result["window_firing_steps"] = int(fired.sum())
        result["window_firing_closing"] = float(effective[fired].mean()) if fired.any() else None
        result["passes_firing_closing"] = sum(bool((firing & effective)[low:high].any()) for low, high in table["passes"])
    return result


def geometry_triggers(table):
    true, closing, speed = table["true"], table["closing_nearest"], table["speed_xy"]
    effective = closing > EFFECT
    triggers = {"fixed_0.25": true < 0.25, "fixed_0.30": true < 0.30}
    for name, stop in STOPS.items():
        triggers[f"{name}_closing"] = true < keep_out(closing, stop, 0.05)
        triggers[f"{name}_speed_xy"] = true < keep_out(speed, stop, 0.05)
    return {name: pass_summary(table, firing, effective) for name, firing in triggers.items()}


def ray_firing(table, stop, margin):
    return (table["validity"] & (table["ranges"] < keep_out(table["closing"], stop, margin))).any(axis=1)


def crash_runs(table, firing):
    counts = {"not_firing": 0, "1": 0, "2": 0, "3": 0, "4": 0, "5+": 0}
    for begin, end in table["crashes"]:
        run = 0
        while end - 1 - run >= begin and firing[end - 1 - run]:
            run += 1
        counts["not_firing" if run == 0 else str(run) if run < 5 else "5+"] += 1
    return {"crashes": len(table["crashes"]), "firing_at_last_step": len(table["crashes"]) - counts["not_firing"],
            "run_began_steps_before_impact": counts}


def overview(table):
    minimum = table["pass_minimum"]
    return {"episodes": table["episodes"], "steps": int(len(table["true"])), "crashes": len(table["crashes"]),
            "crash_surface": table["crash_surface"],
            "true_below_0.30": float((table["true"] < 0.30).mean()), "true_below_0.25": float((table["true"] < 0.25).mean()),
            "lidar_below_0.30": float((table["lidar"] < 0.30).mean()), "lidar_below_0.25": float((table["lidar"] < 0.25).mean()),
            "gates": table["gates"], "gate_passes": len(table["passes"]), "pass_window_steps": int(table["window"].sum()),
            "pass_minimum_true": None if minimum.size == 0 else
            {"median": float(np.median(minimum)), "p10": float(np.percentile(minimum, 10)), "min": float(minimum.min())}}


def build_report(astar, mpc):
    groups = {"astar": [astar], "mpc": [mpc], "pooled": [astar, mpc]}
    report = {"overview": {"astar": overview(astar), "mpc": overview(mpc)},
              "geometry_triggers": {"astar": geometry_triggers(astar), "mpc": geometry_triggers(mpc)},
              "gap": {name: {str(limit): gap_statistics(tables, limit) for limit in NEAR} for name, tables in groups.items()},
              "gap_horizontal": {name: {str(limit): gap_statistics(tables, limit, "true_horizontal") for limit in NEAR}
                                 for name, tables in groups.items()}}
    pooled = report["gap"]["pooled"]["0.5"]
    margins = {"0.05": 0.05, "gap_p90": pooled["p90"], "gap_p95": pooled["p95"]}
    report["margins"] = margins
    report["ray_trigger"] = {}
    for stop_name, stop in STOPS.items():
        for margin_name, margin in margins.items():
            astar_firing, mpc_firing = ray_firing(astar, stop, margin), ray_firing(mpc, stop, margin)
            report["ray_trigger"][f"{stop_name}/{margin_name}"] = {
                "margin": margin, "astar": pass_summary(astar, astar_firing), "mpc": pass_summary(mpc, mpc_firing),
                "mpc_crashes": crash_runs(mpc, mpc_firing)}
    return report


def print_report(report):
    for name, entry in report["overview"].items():
        print("overview", name, {key: round(value, 4) if isinstance(value, float) else value for key, value in entry.items()})
    for name, triggers in report["geometry_triggers"].items():
        for trigger, entry in triggers.items():
            print("geometry", name, trigger, {key: round(value, 4) if isinstance(value, float) else value
                                              for key, value in entry.items()})
    for section in ("gap", "gap_horizontal"):
        for name, limits in report[section].items():
            for limit, entry in limits.items():
                print(section, name, f"<{limit}", {key: round(value, 4) if isinstance(value, float) else value
                                                   for key, value in entry.items()})
    for name, entry in report["ray_trigger"].items():
        a, m, c = entry["astar"], entry["mpc"], entry["mpc_crashes"]
        print("ray", name, f"margin {entry['margin']:.4f}",
              f"astar {a['passes_firing']}/{a['passes']} window {a['window_steps_firing']:.4f} all {a['all_steps_firing']:.4f}",
              f"mpc {m['passes_firing']}/{m['passes']} all {m['all_steps_firing']:.4f}",
              f"crashes firing {c['firing_at_last_step']}/{c['crashes']}", c["run_began_steps_before_impact"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--astar-data", default="data/val-challenge-v2")
    parser.add_argument("--mpc-data", default="data/val-mpc-challenge")
    parser.add_argument("--split", default="val")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    for data in (args.astar_data, args.mpc_data):
        check_path(data, args.split)
    if args.output and Path(args.output).exists():
        raise ValueError(f"output {args.output} already exists")
    astar = step_table([episode for episode in read_episodes(Path(args.astar_data) / args.split)
                        if str(episode["pilot"]) == "astar"])
    mpc = step_table(read_episodes(Path(args.mpc_data) / args.split))
    report = build_report(astar, mpc)
    report.update(astar_data=args.astar_data, mpc_data=args.mpc_data, split=args.split)
    print_report(report)
    if args.output:
        save_json(args.output, report)
    return 0


if __name__ == "__main__":
    main()
