"""Mechanism analysis helpers for pcal timeout diagnostics."""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_compare import parse_bool  # noqa: E402

RAW = ("raw_a0", "raw_a1", "raw_a2", "raw_a3")


def read_csv(path):
    """Read a CSV file into a list of plain dicts keyed by header."""
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _unique_layouts(episodes_rows):
    """Return the int layout ids, refusing a layout that appears twice (concatenated flights)."""
    layouts = [int(r["layout_id"]) for r in episodes_rows]
    if len(set(layouts)) != len(layouts):
        raise ValueError("duplicate layout_id in episodes")
    return layouts


def timeout_course_shares(steps_rows, episodes_rows, zero_eps=0.05):
    """Compute fallback and near-zero shares per timeout episode's course rows."""
    _unique_layouts(episodes_rows)
    out = []
    timeouts = sorted((r for r in episodes_rows if parse_bool(r["timeout"])),
                      key=lambda r: int(r["layout_id"]))
    for row in timeouts:
        layout = int(row["layout_id"])
        course_steps = [s for s in steps_rows if int(s["layout_id"]) == layout]
        rows = len(course_steps)
        if rows == 0:
            raise ValueError(f"no steps for layout {layout}")
        fallback_share = int(row["fallbacks_risk"]) / rows
        near = sum(1 for s in course_steps
                   if max(abs(float(s[c])) for c in RAW) < zero_eps)
        near_zero_share = near / rows
        out.append({"layout_id": layout, "rows": rows,
                    "fallback_share": fallback_share, "near_zero_share": near_zero_share})
    return out


def durations_both_success(base_episodes, arm_episodes):
    """Pair (layout, base_duration, arm_duration) where both arms succeeded."""
    _unique_layouts(base_episodes)
    _unique_layouts(arm_episodes)
    base = {int(r["layout_id"]): r for r in base_episodes}
    arm = {int(r["layout_id"]): r for r in arm_episodes}
    if set(base) != set(arm):
        raise ValueError("base and arm layouts differ")
    return [(layout, float(base[layout]["duration_s"]), float(arm[layout]["duration_s"]))
            for layout in sorted(base)
            if parse_bool(base[layout]["success"]) and parse_bool(arm[layout]["success"])]
