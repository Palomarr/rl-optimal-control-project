"""Merge split directories of collected episodes into one schema-3 split directory."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

SUMMED = ("transitions", "requested_transitions", "episodes", "collision_episodes", "success_episodes",
          "timeout_episodes", "seconds")
NOTE = "Merged by scripts/merge_episodes.py; episodes renumbered in source order, then name order."


def merge(sources, output):
    sources, output = [Path(source) for source in sources], Path(output)
    if not sources:
        raise ValueError("Give at least one source directory.")
    if any(output.glob("episode-*.npz")):
        raise ValueError(f"{output} already holds episode files.")
    manifests, files, seen = [], [], set()
    for source in sources:
        if not (source / "manifest.json").is_file():
            raise ValueError(f"{source} has no manifest.json.")
        manifest = json.loads((source / "manifest.json").read_text())
        episodes = sorted(source.glob("episode-*.npz"))
        if not episodes:
            raise ValueError(f"{source} holds no episode files.")
        if "mix" not in manifest:
            raise ValueError(f"{source} has no mix in its manifest (collected before schema 3).")
        if manifest.get("complete") is not True:
            raise ValueError(f"{source} is not a complete collection.")
        for episode in episodes:
            with np.load(episode) as data:
                layout_id = int(data["layout_id"])
            if layout_id in seen:
                raise ValueError(f"Layout {layout_id} occurs twice ({episode}).")
            seen.add(layout_id)
        manifests.append(manifest)
        files.extend(episodes)
    first = manifests[0]
    for source, manifest in zip(sources, manifests):
        for key in ("split", "env_config"):
            if manifest[key] != first[key]:
                raise ValueError(f"{source} differs from {sources[0]} in {key}.")
        if manifest["mix"]["pilots"] != first["mix"]["pilots"]:
            raise ValueError(f"{source} differs from {sources[0]} in mix pilots.")
    by_pilot = {}
    for manifest in manifests:
        for name, count in manifest["transitions_by_pilot"].items():
            by_pilot[name] = by_pilot.get(name, 0) + count
    merged = {"schema_version": 3, "split": first["split"], "env_config": first["env_config"], "seed": None,
              "pilot": first["pilot"]}
    for key in SUMMED:
        merged[key] = sum(manifest[key] or 0 for manifest in manifests)
    merged["transitions_by_pilot"] = by_pilot
    merged["mix"] = {"pilots": first["mix"]["pilots"], "scenario": first["mix"]["scenario"],
                     "layout_ranges": [pair for manifest in manifests for pair in manifest["mix"]["layout_ranges"]]}
    merged["eval_only"] = any(bool(manifest.get("eval_only", False)) for manifest in manifests)
    merged["complete"] = True
    merged["merged_from"] = [str(source) for source in sources]
    merged["note"] = NOTE
    output.mkdir(parents=True, exist_ok=True)
    for n, episode in enumerate(files):
        shutil.copyfile(episode, output / f"episode-{n:06d}.npz")
    (output / "manifest.json").write_text(json.dumps(merged, indent=2))
    return merged


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        manifest = merge(args.sources, args.output)
    except ValueError as error:
        print(f"error: {error}")
        return 1
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
