"""Compare two forecast.json files: every key of the golden must be in the new file with an equal value."""

import json
import sys
from pathlib import Path


def compare(golden, new, path=""):
    if isinstance(golden, dict):
        if not isinstance(new, dict):
            return f"{path or '<root>'}: not an object in the new file"
        for key, value in golden.items():
            where = f"{path}.{key}" if path else key
            if key not in new:
                return f"{where}: missing in the new file"
            difference = compare(value, new[key], where)
            if difference:
                return difference
        return None
    if isinstance(golden, list):
        if not isinstance(new, list) or len(golden) != len(new):
            return f"{path}: list differs"
        for index, (left, right) in enumerate(zip(golden, new)):
            difference = compare(left, right, f"{path}[{index}]")
            if difference:
                return difference
        return None
    if type(golden) is not type(new) or golden != new:
        return f"{path}: {golden!r} vs {new!r}"
    return None


def main():
    if len(sys.argv) != 3:
        print("usage: compare_forecast.py GOLDEN_JSON NEW_JSON")
        return 2
    golden, new = (json.loads(Path(name).read_text()) for name in sys.argv[1:])
    difference = compare(golden, new)
    if difference:
        print(f"DIFFERENT: {difference}")
        return 1
    print(f"identical: {sys.argv[1]} <= {sys.argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
