import json
from pathlib import Path

import numpy as np

from .config import save_json
from .data import read_episodes


def _cell(value):
    return "—" if value is None else f"{value:.3f}"


def _group(episodes):
    actions = np.concatenate([episode["actions"] for episode in episodes])
    observations = np.concatenate([episode["observations"] for episode in episodes])
    transitions = len(actions)
    collided = [episode for episode in episodes if episode["collisions"].any()]
    floor_ceiling = 0
    bounded = 0
    for episode in collided:
        if "positions" in episode:
            bounded += 1
            z = float(episode["positions"][-1, 2])
            room_z = float(episode["room"][2]) if "room" in episode else 3.0
            floor_ceiling += z < 0.2 or z > room_z - 0.2
    progress = [episode["goal_progress"] for episode in episodes if "goal_progress" in episode]
    gates_total = 0
    gate_passages = 0
    for episode in episodes:
        if "gates" in episode and "positions" in episode:
            gates = episode["gates"]
            xs = episode["positions"][:, 0]
            gates_total += len(gates)
            gate_passages += int(np.sum((xs.min() < gates[:, 0]) & (gates[:, 0] < xs.max())))
    speed = np.linalg.norm(observations[:, 32:35], axis=1)
    clearance = observations[:, :32].min(axis=1)
    return {
        "episodes": len(episodes),
        "transitions": transitions,
        "collision_episodes": len(collided),
        "timeout_episodes": int(sum(bool(episode["truncated"][-1]) for episode in episodes)),
        "success_episodes": int(sum(bool(episode["terminated"][-1]) and not episode["collisions"].any()
                                    for episode in episodes)),
        "collisions_per_10k": float(10000 * len(collided) / transitions),
        "floor_ceiling_collision_fraction": None if bounded == 0 else floor_ceiling / bounded,
        "near_miss_0.5": float(np.mean(clearance < 0.5)),
        "near_miss_0.3": float(np.mean(clearance < 0.3)),
        "action_histograms": [np.histogram(actions[:, i], bins=10, range=(-1, 1))[0].tolist() for i in range(4)],
        "yaw_rate_fraction": float(np.mean(np.abs(actions[:, 3]) > 0.2)),
        "speed_mean": float(speed.mean()),
        "speed_p50": float(np.percentile(speed, 50)),
        "speed_p90": float(np.percentile(speed, 90)),
        "speed_max": float(speed.max()),
        "off_route_fraction": None if not progress else float(np.mean(np.concatenate(progress) < 0)),
        "gates_total": gates_total,
        "gate_passages": gate_passages,
    }


def data_stats(data_dir, split, output=None):
    directory = Path(data_dir) / split
    episodes = read_episodes(directory)
    try:
        manifest_scenario = str(json.loads((directory / "manifest.json").read_text())["env_config"]["scenario"])
    except (OSError, ValueError, KeyError, TypeError):
        manifest_scenario = "legacy"

    def pilot_label(episode):
        return str(episode["pilot"]) if "pilot" in episode else "legacy"

    def scenario_label(episode):
        return str(episode["scenario"]) if "scenario" in episode else manifest_scenario

    pilots = {}
    scenarios = {}
    for episode in episodes:
        pilots.setdefault(pilot_label(episode), []).append(episode)
        scenarios.setdefault(scenario_label(episode), []).append(episode)
    result = {
        "data": str(data_dir),
        "split": split,
        "all": _group(episodes),
        "by_pilot": {label: _group(group) for label, group in sorted(pilots.items())},
        "by_scenario": {label: _group(group) for label, group in sorted(scenarios.items())},
    }
    if output is not None:
        save_json(output, result)
        Path(output).with_suffix(".md").write_text(stats_markdown(result), encoding="utf-8")
    return result


def stats_markdown(result):
    lines = [
        "| group | episodes | transitions | success | collision | timeout | coll/10k | floor/ceil | <0.5 m | <0.3 m | "
        "yaw>0.2 | speed mean | off-route | gates |",
        "|" + "---|" * 14,
    ]
    groups = [("all", result["all"])]
    groups += [(f"pilot={label}", group) for label, group in result["by_pilot"].items()]
    groups += [(f"scenario={label}", group) for label, group in result["by_scenario"].items()]
    for label, group in groups:
        cells = [
            label,
            str(group["episodes"]),
            str(group["transitions"]),
            str(group["success_episodes"]),
            str(group["collision_episodes"]),
            str(group["timeout_episodes"]),
            f"{group['collisions_per_10k']:.3f}",
            _cell(group["floor_ceiling_collision_fraction"]),
            f"{group['near_miss_0.5']:.3f}",
            f"{group['near_miss_0.3']:.3f}",
            f"{group['yaw_rate_fraction']:.3f}",
            f"{group['speed_mean']:.3f}",
            _cell(group["off_route_fraction"]),
            f"{group['gate_passages']}/{group['gates_total']}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
