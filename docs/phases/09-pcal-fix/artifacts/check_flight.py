"""check_flight.py <dir> <first> <n> <controller> <checkpoint> [--cw W]: a flight covers exactly courses
first..first+n-1 with one controller and the given checkpoint, and its planner collision weight is W
(float) with --cw, None without (phase 09 T7)."""
import csv
import hashlib
import json
import sys
from pathlib import Path

args = sys.argv[1:]
cw = None
if "--cw" in args:
    i = args.index("--cw")
    cw = float(args[i + 1])
    args = args[:i] + args[i + 2:]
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
got_cw = summary["mpc_config"].get("collision_weight", "missing")
if got_cw != cw:
    problems.append(f"mpc_config collision_weight {got_cw!r} != {cw!r}")
for p in problems:
    print("FAIL", p)
if problems:
    sys.exit(1)
print(f"flight OK {out} {first} {n} {controller}")
