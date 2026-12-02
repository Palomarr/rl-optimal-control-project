"""smoke_fb.py <flight dir>: S/C/T and total fallbacks_risk of a flight (T7 live smoke 1b)."""
import csv
import sys
from pathlib import Path

rows = list(csv.DictReader(open(Path(sys.argv[1]) / "episodes.csv", newline="")))
succ = sum(r["success"] in ("1", "True", "true") for r in rows)
coll = sum(r["collision"] in ("1", "True", "true") for r in rows)
print(f"{Path(sys.argv[1]).name}: n {len(rows)} S/C/T {succ}/{coll}/{len(rows) - succ - coll} fallbacks_risk {sum(int(r['fallbacks_risk']) for r in rows)}")
