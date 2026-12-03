"""prefix_check.py REF NEW (rev 3a: FLIGHT-LEVEL): per controller of REF/steps.csv, in REF's episode order, find the
flight's first row whose raw_a0..raw_a3 are all zero (episode E, row z). Every episode before E must equal NEW's
(same row count, every column except timing: names containing "latency"/"deadline"); episode E's rows before z
must equal NEW's first z rows (the z row itself is excluded: a fallback arm may act differently there); episodes
after E are NOT compared (the planner's generator is seeded once per flight, so a tier/fallback re-run's extra
draws shift every later episode). No zero row in the flight -> every episode must be equal.
Prints per episode first_zero_step (or none / not compared). Exit 0 all equal; 1 any difference;
2 usage/columns/episode-set mismatch."""
import csv
import sys
from collections import OrderedDict
from pathlib import Path

RAW = ["raw_a0", "raw_a1", "raw_a2", "raw_a3"]


def episodes(path):
    with open(Path(path) / "steps.csv", newline="") as handle:
        reader = csv.DictReader(handle)
        kept = [n for n in reader.fieldnames if "latency" not in n and "deadline" not in n]
        grouped = OrderedDict()
        for row in reader:
            grouped.setdefault((row["controller"], row["episode"]), []).append(row)
    return kept, grouped


def main(ref, new):
    kept_r, ref_eps = episodes(ref)
    kept_n, new_eps = episodes(new)
    if kept_r != kept_n:
        print("columns differ"); return 2
    if list(ref_eps) != list(new_eps):
        print(f"episode sets differ: {list(ref_eps)} vs {list(new_eps)}"); return 2
    bad = 0
    past_zero = set()  # controllers whose flight already reached its first zero row
    for key, rows in ref_eps.items():
        if key[0] in past_zero:
            print(f"episode {key[1]}: not compared (after the flight's first zero)")
            continue
        zero = next((i for i, r in enumerate(rows) if all(float(r[c]) == 0.0 for c in RAW)), None)
        other = new_eps[key]
        if zero is None:
            left, right = rows, other
            if len(left) != len(right):
                print(f"episode {key[1]}: first_zero_step none; {len(left)} rows vs {len(right)}"); bad = 1; continue
        else:
            past_zero.add(key[0])
            left, right = rows[:zero], other[:zero]
            if len(right) < zero:
                print(f"episode {key[1]}: NEW has {len(right)} rows before step {rows[zero]['step']}"); bad = 1; continue
        diff = next((i for i, (a, b) in enumerate(zip(left, right)) if [a[c] for c in kept_r] != [b[c] for c in kept_r]), None)
        label = "none" if zero is None else rows[zero]["step"]
        if diff is None:
            print(f"episode {key[1]}: first_zero_step {label}; prefix equal ({len(left)} rows)")
        else:
            cells = [c for c in kept_r if left[diff][c] != right[diff][c]]
            print(f"episode {key[1]}: first_zero_step {label}; DIFFERS at row {diff} in {cells}"); bad = 1
    return bad


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: prefix_check.py REF NEW")
    sys.exit(main(sys.argv[1], sys.argv[2]))
