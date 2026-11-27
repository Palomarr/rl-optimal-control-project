"""Compare two navigation episodes.csv files: the outcome columns must be identical, row by row."""

import csv
import sys

COLUMNS = ["controller", "layout_id", "success", "collision", "timeout", "waypoints_reached", "path_length_m",
           "duration_s", "return", "fallbacks", "training_transitions"]


def compare(a, b):
    with open(a, newline="") as left, open(b, newline="") as right:
        left, right = csv.DictReader(left), csv.DictReader(right)
        for path, reader in ((a, left), (b, right)):
            missing = [column for column in COLUMNS if column not in (reader.fieldnames or [])]
            if missing:
                return f"columns {missing} missing in {path}"
        left, right = list(left), list(right)
    for index, (row, other) in enumerate(zip(left, right)):
        for column in COLUMNS:
            if row[column] != other[column]:
                return f"row {index}: {column} differs: {row[column]} vs {other[column]}"
    if len(left) != len(right):
        return f"row count differs: {len(left)} vs {len(right)}"
    return None


def main():
    if len(sys.argv) != 3:
        print("usage: compare_nav_episodes.py GOLDEN_CSV NEW_CSV")
        return 2
    difference = compare(sys.argv[1], sys.argv[2])
    if difference:
        print(f"DIFFERENT: {difference}")
        return 1
    print(f"identical: {sys.argv[1]} == {sys.argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
