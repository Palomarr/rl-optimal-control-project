"""check_flight.py <dir> <first> <n> <controller> <ckpt>... [--ensemble-config J]: a flight covers exactly courses
first..first+n-1 with one controller; checkpoint_sha256 has exactly one entry per checkpoint, each matching;
mpc_config collision_weight is None; mpc_planner members == the given paths in order; disagreement_weight == 0;
with --ensemble-config, mpc_planner risk_threshold == the json's (phase 10 T7)."""
import csv
import hashlib
import json
import sys
from pathlib import Path

args = sys.argv[1:]
ens = None
if "--ensemble-config" in args:
    i = args.index("--ensemble-config")
    ens = json.load(open(args[i + 1]))
    args = args[:i] + args[i + 2:]
out, first, n, controller, ckpts = Path(args[0]), int(args[1]), int(args[2]), args[3], args[4:]
if not ckpts:
    sys.exit("no checkpoint given")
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
shas = summary["checkpoint_sha256"]
if len(shas) != len(ckpts) or set(shas) != set(ckpts):
    problems.append(f"checkpoint_sha256 keys {sorted(shas)} != {sorted(ckpts)}")
for c in ckpts:
    digest = hashlib.sha256(Path(c).read_bytes()).hexdigest()
    if shas.get(c) != digest:
        problems.append(f"checkpoint_sha256[{c}] {shas.get(c)} != {digest[:12]}")
got_cw = summary["mpc_config"].get("collision_weight", "missing")
if got_cw is not None:
    problems.append(f"mpc_config collision_weight {got_cw!r} != None")
mp = summary.get("mpc_planner", {})
if mp.get("members") != ckpts:
    problems.append(f"mpc_planner members {mp.get('members')} != {ckpts}")
if mp.get("disagreement_weight") != 0:
    problems.append(f"mpc_planner disagreement_weight {mp.get('disagreement_weight')!r} != 0")
if ens is not None and mp.get("risk_threshold") != ens["risk_threshold"]:
    problems.append(f"mpc_planner risk_threshold {mp.get('risk_threshold')!r} != config {ens['risk_threshold']!r}")
for p in problems:
    print("FAIL", p)
if problems:
    sys.exit(1)
print(f"flight OK {out} {first} {n} {controller} members={len(ckpts)}" + (" ensemble-config" if ens else ""))
