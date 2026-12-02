"""T8 step 2 (stage W0): totals of collisions and timeouts over pcal seeds 0-2 per weight, the phase 07 pcal
reference (weight 20) checked against its recorded counts, then phase09_rules.w0_select.

Timeouts = rows neither success nor collision (as score8.count). The reference must have timeouts 18/3/18 and
collisions 11/4/7, and each reference summary's mpc_config must equal asdict(MPCConfig()) minus collision_weight;
each W0 flight's mpc_config collision_weight must equal its weight. Any mismatch stops (exit 4) before writing.
Usage: w0.py [--ref-seeds 0,1,2] [--out PATH] (known-bad: --ref-seeds 1,1,2 must stop)."""
import argparse
import csv
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

from dreamnav.config import MPCConfig

sys.path.insert(0, "scripts")
from nav_compare import parse_bool  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase09_rules", Path("scripts/phase09_rules.py"))
rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rules)

WEIGHTS = {10: "10", 5: "5", 2.5: "2.5"}
REF_TIMEOUTS, REF_COLLISIONS = [18, 3, 18], [11, 4, 7]


def fail(msg):
    print(f"CHECK FAILED: {msg}")
    sys.exit(4)


def counts(flight):
    rows = list(csv.DictReader(open(flight / "episodes.csv", newline="")))
    success = sum(parse_bool(r["success"]) for r in rows)
    collisions = sum(parse_bool(r["collision"]) for r in rows)
    timeouts = sum(not parse_bool(r["success"]) and not parse_bool(r["collision"]) for r in rows)
    return {"n": len(rows), "success": success, "collisions": collisions, "timeouts": timeouts}


parser = argparse.ArgumentParser()
parser.add_argument("--ref-seeds", default="0,1,2")
parser.add_argument("--out", default="runs/phase09/w0/w0.json")
args = parser.parse_args()

today = asdict(MPCConfig())
today.pop("collision_weight")
ref = []
for s in [int(x) for x in args.ref_seeds.split(",")]:
    flight = Path(f"runs/phase07/tf-small-pcal-seed{s}-B")
    mpc = json.load(open(flight / "summary.json"))["mpc_config"]
    if mpc != today:
        fail(f"{flight} mpc_config {mpc} != today's {today}")
    ref.append(counts(flight))
if [r["timeouts"] for r in ref] != REF_TIMEOUTS or [r["collisions"] for r in ref] != REF_COLLISIONS:
    fail(f"reference timeouts {[r['timeouts'] for r in ref]} collisions {[r['collisions'] for r in ref]} "
         f"!= {REF_TIMEOUTS} / {REF_COLLISIONS}")
pcal = {"collisions": sum(r["collisions"] for r in ref), "timeouts": sum(r["timeouts"] for r in ref)}

results, per_flight = {}, {}
for w, tag in WEIGHTS.items():
    total = {"collisions": 0, "timeouts": 0}
    for s in (0, 1, 2):
        flight = Path(f"runs/phase09/w0/tf-small-pcalw{tag}-seed{s}-W0")
        got = json.load(open(flight / "summary.json"))["mpc_config"].get("collision_weight")
        if got != float(w):
            fail(f"{flight} collision_weight {got!r} != {float(w)}")
        c = counts(flight)
        if c["n"] != 75:
            fail(f"{flight} has {c['n']} rows, expected 75")
        per_flight[flight.name] = c
        total["collisions"] += c["collisions"]
        total["timeouts"] += c["timeouts"]
    results[w] = total

selected = rules.w0_select(results, pcal)
result = {"pcal_reference": {"per_seed": ref, "totals": pcal, "collision_limit": 1.5 * pcal["collisions"]},
          "per_flight": per_flight, "totals": {WEIGHTS[w]: v for w, v in results.items()},
          "selected": None if selected is None else WEIGHTS[selected]}
for w, v in results.items():
    print(f"w {WEIGHTS[w]:>3}: collisions {v['collisions']:3d} timeouts {v['timeouts']:3d} "
          f"qualifies {2 * v['collisions'] <= 3 * pcal['collisions']}")
print(f"pcal (w 20): collisions {pcal['collisions']} timeouts {pcal['timeouts']}; selected: {result['selected']}")
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2) + "\n")
