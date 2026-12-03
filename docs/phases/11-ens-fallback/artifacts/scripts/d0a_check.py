"""d0a_check.py NEW REF (plan T5, stage D0a): compare_golden.py-equivalent on episodes.csv and steps.csv (every
column except names containing "latency"/"deadline"). Prints "D0A pass", or "D0A FAIL <file> episode=E step=S
column=C" for the first difference (episodes.csv: E = row index, S = "-"). Exit 0 pass; 1 difference; 2 columns/rows."""
import csv
import sys
from pathlib import Path


def rows(path):
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        kept = [n for n in reader.fieldnames if "latency" not in n and "deadline" not in n]
        return kept, list(reader)


def main(new, ref):
    for name in ("episodes.csv", "steps.csv"):
        kept_n, rows_n = rows(Path(new) / name)
        kept_r, rows_r = rows(Path(ref) / name)
        if kept_n != kept_r:
            print(f"D0A FAIL {name}: columns differ"); return 2
        if len(rows_n) != len(rows_r) or not rows_r:
            print(f"D0A FAIL {name}: {len(rows_n)} rows against {len(rows_r)}"); return 2
        for index, (a, b) in enumerate(zip(rows_n, rows_r)):
            for col in kept_r:
                if a[col] != b[col]:
                    episode = b["episode"] if name == "steps.csv" else index
                    step = b["step"] if name == "steps.csv" else "-"
                    print(f"D0A FAIL {name} episode={episode} step={step} column={col}"); return 1
    print("D0A pass")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
