"""Compare two episode directories: every key of every episode in A must be identical in B."""

import sys
from pathlib import Path

import numpy as np


def compare(a, b):
    a, b = Path(a), Path(b)
    names = sorted(path.name for path in a.glob("episode-*.npz"))
    others = sorted(path.name for path in b.glob("episode-*.npz"))
    if not names:
        return f"no episodes in {a}"
    for name in names:
        if not (b / name).exists():
            return f"{name}: missing in {b}"
        with np.load(a / name) as left, np.load(b / name) as right:
            for key in left.files:
                if key not in right.files:
                    return f"{name}: key {key} missing in {b}"
                if not np.array_equal(left[key], right[key]):
                    return f"{name}: key {key} differs"
    if len(names) != len(others):
        return f"file count differs: {len(names)} vs {len(others)}"
    return None


def main():
    if len(sys.argv) != 3:
        print("usage: compare_episodes.py A B")
        return 2
    difference = compare(sys.argv[1], sys.argv[2])
    if difference:
        print(f"DIFFERENT: {difference}")
        return 1
    print(f"identical: {sys.argv[1]} == {sys.argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
