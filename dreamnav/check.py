"""Dataset validation for collected flights; see tests/test_check.py for the contract."""
import json
from pathlib import Path

import numpy as np

from .config import SPLIT_OFFSET, save_json

STEP_KEYS = ["observations", "actions", "next_observations", "collisions", "terminated", "truncated",
             "goal_changed", "goal_progress", "sensor_validity"]


def check_split(directory, split):
    """Validate one split directory; returns (failures, stats)."""
    failures, stats, _ = _check_split(directory, split)
    return failures, stats


def _load_manifest(directory):
    try:
        return json.loads((directory / "manifest.json").read_text())
    except (OSError, ValueError):
        return None


def _check_split(directory, split):
    """Like check_split, but also returns the set of layout ids found in the split."""
    directory = Path(directory)
    failures = []
    paths = sorted(directory.glob("episode-*.npz"))
    manifest = _load_manifest(directory)
    lidar_range = 5.0
    try:
        lidar_range = float(manifest["env_config"]["lidar_range"])
    except (TypeError, KeyError):
        pass
    offset = SPLIT_OFFSET[split]
    seen_ids = {}
    transitions = 0
    collision_episodes = 0
    timeout_episodes = 0
    by_pilot = {}
    piloted_mins = []
    gate_episodes = 0
    gate_crossing = 0

    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            episode = {key: archive[key] for key in archive.files}
        label = f"{split}/{path.name}"
        missing = [key for key in STEP_KEYS if key not in episode]
        valid = not missing
        if missing:
            for key in missing:
                failures.append(f"{label}: missing key {key}")
        else:
            t = len(episode["actions"])
            lengths = {key: len(episode[key]) for key in STEP_KEYS if len(episode[key]) != t}
            if t < 1 or lengths:
                valid = False
                failures.append(f"{label}: length: expected {t} rows for every step array, found {lengths or t}")
            else:
                bad_shapes = []
                if episode["observations"].shape != (t, 44):
                    bad_shapes.append(f"observations {episode['observations'].shape}")
                if episode["next_observations"].shape != (t, 44):
                    bad_shapes.append(f"next_observations {episode['next_observations'].shape}")
                if episode["actions"].shape != (t, 4):
                    bad_shapes.append(f"actions {episode['actions'].shape}")
                if bad_shapes:
                    valid = False
                    failures.append(f"{label}: shape: " + "; ".join(bad_shapes))
                else:
                    non_finite = [key for key in ("observations", "next_observations", "actions", "goal_progress")
                                  if not bool(np.isfinite(episode[key]).all())]
                    if non_finite:
                        failures.append(f"{label}: finite: non-finite values in {', '.join(non_finite)}")
                    lo, hi = .09 - 1e-6, lidar_range + 1e-6
                    out_of_range = any(not bool(np.all((episode[key][:, :32] >= lo) & (episode[key][:, :32] <= hi)))
                                       for key in ("observations", "next_observations"))
                    if out_of_range:
                        failures.append(f"{label}: range: lidar values outside [.09, {lidar_range}]")
                    if not bool(np.all((episode["actions"] >= -1) & (episode["actions"] <= 1))):
                        failures.append(f"{label}: action: values outside [-1, 1]")
                    if not non_finite:
                        keep = ~episode["goal_changed"][:-1].astype(bool)
                        continuous = (np.array_equal(episode["observations"][1:, :41], episode["next_observations"][:-1, :41])
                                      and np.array_equal(episode["observations"][1:, 41:][keep],
                                                        episode["next_observations"][:-1, 41:][keep]))
                        if not bool(continuous):
                            failures.append(f"{label}: continuity: next_observations do not match the following observations")
                    if bool(episode["collisions"][:-1].any()):
                        failures.append(f"{label}: collision: collision recorded before the final step")
                    terminated, truncated = episode["terminated"], episode["truncated"]
                    finished = (bool(terminated[-1] or truncated[-1]) and not bool(terminated[:-1].any())
                                and not bool(truncated[:-1].any()))
                    if not finished:
                        failures.append(f"{label}: termination: episode does not finish exactly at its final step")
        if "layout_id" not in episode:
            failures.append(f"{label}: missing key layout_id")
        else:
            lid = int(episode["layout_id"])
            if not offset <= lid < offset + 1_000_000:
                failures.append(f"{label}: layout_id: {lid} is outside the {split} block [{offset}, {offset + 1_000_000})")
            if lid in seen_ids:
                failures.append(f"{label}: unique: layout {lid} also in {seen_ids[lid]}")
            else:
                seen_ids[lid] = path.name
        if valid:
            transitions += len(episode["actions"])
            if bool(episode["collisions"][-1]):
                collision_episodes += 1
            if bool(episode["truncated"][-1]):
                timeout_episodes += 1
            pilot = str(episode["pilot"]) if "pilot" in episode else "unknown"
            by_pilot[pilot] = by_pilot.get(pilot, 0) + len(episode["actions"])
            if "pilot" not in episode or str(episode["pilot"]) != "random":
                piloted_mins.append(episode["observations"][:, :32].min(axis=1))
                gates = episode.get("gates")
                if gates is not None and len(gates) >= 1 and "positions" in episode:
                    gate_episodes += 1
                    x = episode["positions"][:, 0]
                    if any(float(x.min()) < float(gate[0]) < float(x.max()) for gate in gates):
                        gate_crossing += 1

    if manifest is None:
        failures.append(f"{split}: manifest: missing manifest.json")
    else:
        if manifest.get("episodes") != len(paths):
            failures.append(f"{split}: manifest: {manifest.get('episodes')} episodes listed, {len(paths)} files found")
        if manifest.get("transitions") != transitions:
            failures.append(f"{split}: manifest: {manifest.get('transitions')} transitions listed, {transitions} found")

    stats = {
        "episodes": len(paths),
        "transitions": transitions,
        "success_episodes": len(paths) - collision_episodes - timeout_episodes,
        "collision_episodes": collision_episodes,
        "timeout_episodes": timeout_episodes,
        "transitions_by_pilot": by_pilot,
        "p10_min_range_piloted": float(np.percentile(np.concatenate(piloted_mins), 10)) if piloted_mins else None,
        "gate_episodes_piloted": gate_episodes,
        "gate_crossing_piloted": gate_crossing,
    }
    return failures, stats, seen_ids


def check_data(data_dir):
    """Validate every split under data_dir, write check.json, and return the result dict."""
    data_dir = Path(data_dir)
    failures = []
    splits = {}
    ids = {}
    for split in ["train", "val", "test"]:
        directory = data_dir / split
        if not directory.is_dir():
            failures.append(f"{split}: missing split directory")
            continue
        split_failures, stats, split_ids = _check_split(directory, split)
        failures.extend(split_failures)
        splits[split] = stats
        ids[split] = set(split_ids)
    for i, first in enumerate(ids):
        for second in list(ids)[i + 1:]:
            shared = len(ids[first] & ids[second])
            if shared:
                failures.append(f"{first}/{second}: disjoint: {shared} shared layouts")
    result = {"ok": not failures, "failures": failures, "splits": splits}
    save_json(data_dir / "check.json", result)
    return result
