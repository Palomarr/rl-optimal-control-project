"""prefix_kgb.py SRC DST before|at: copy SRC/steps.csv (+ episodes.csv) to DST, changing raw_a0 of one row of the first
episode that has an all-zero raw_a row: the row just before that first zero row ("before") or the zero row itself ("at")."""
import csv
import shutil
import sys
from pathlib import Path

src, dst, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
dst.mkdir(parents=True, exist_ok=False)
shutil.copy(src / "episodes.csv", dst / "episodes.csv")
with open(src / "steps.csv", newline="") as handle:
    reader = csv.DictReader(handle)
    fields, rows = reader.fieldnames, list(reader)
raw = ["raw_a0", "raw_a1", "raw_a2", "raw_a3"]
# rev 3a modes: "early" = row 10 of the flight's first episode (must have no zero row: an episode BEFORE the
# first-zero episode); "late" = row 10 of the flight's last episode (must come AFTER the first-zero episode)
if mode in ("early", "late"):
    keys = list(dict.fromkeys((r["controller"], r["episode"]) for r in rows))
    key = keys[0] if mode == "early" else keys[-1]
    zero_eps = [k for k in keys if any(all(float(r[c]) == 0.0 for c in raw) for r in rows if (r["controller"], r["episode"]) == k)]
    assert zero_eps and (keys.index(key) < keys.index(zero_eps[0]) if mode == "early" else keys.index(key) > keys.index(zero_eps[0])), "fixture"
    target = [i for i, r in enumerate(rows) if (r["controller"], r["episode"]) == key][10]
    rows[target]["raw_a0"] = "0.123456"
    print(f"changed episode {key[1]} step {rows[target]['step']} ({mode})")
    with open(dst / "steps.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    sys.exit(0)
seen = set()
for i, row in enumerate(rows):
    key = (row["controller"], row["episode"])
    if key in seen or not all(float(row[c]) == 0.0 for c in raw):
        continue
    seen.add(key)
    if i > 0 and (rows[i - 1]["controller"], rows[i - 1]["episode"]) == key:
        target = i - 1 if mode == "before" else i
        rows[target]["raw_a0"] = "0.123456"
        print(f"changed episode {row['episode']} step {rows[target]['step']} ({mode})")
        break
else:
    sys.exit("no episode with a zero row after its first step")
with open(dst / "steps.csv", "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
