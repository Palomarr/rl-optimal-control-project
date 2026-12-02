"""check_flight.py <dir> <first> <n> <controller> <checkpoint> [--nofb]: a flight covers exactly courses
first..first+n-1 with one controller and the given checkpoint (phase 08 T8)."""
import csv
import hashlib
import json
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if a != "--nofb"]
nofb = "--nofb" in sys.argv[1:]
out, first, n, controller, checkpoint = Path(args[0]), int(args[1]), int(args[2]), args[3], args[4]
rows = list(csv.DictReader(open(out / "episodes.csv", newline="")))
summary = json.load(open(out / "summary.json"))
problems = []
if len(rows) != n:
    problems.append(f"episodes.csv has {len(rows)} rows, expected {n}")
if {int(r["layout_id"]) for r in rows} != set(range(first, first + n)):
    problems.append("layout_id set is not range(first, first + n)")
if any(r["controller"] != controller for r in rows):
    problems.append(f"controller column not all {controller}: {sorted({r['controller'] for r in rows})}")
if summary["layout_seed_start"] != first:
    problems.append(f"layout_seed_start {summary['layout_seed_start']} != {first}")
if list(summary["controllers"]) != [controller]:
    problems.append(f"summary controllers {list(summary['controllers'])} != [{controller}]")
digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
shas = summary["checkpoint_sha256"]
if len(shas) != 1 or list(shas.values())[0] != digest:
    problems.append(f"checkpoint_sha256 {shas} does not match {checkpoint} ({digest[:12]})")
if nofb:
    import torch
    threshold = torch.load(checkpoint, weights_only=True, map_location="cpu")["risk_threshold"]
    if float(threshold) != 1.0:
        problems.append(f"--nofb: risk_threshold {threshold} != 1.0")
    if any(int(r["fallbacks_risk"]) != 0 for r in rows):
        problems.append("--nofb: fallbacks_risk non-zero on some row")
for p in problems:
    print("FAIL", p)
if problems:
    sys.exit(1)
print(f"flight OK {out} {first} {n} {controller}")
