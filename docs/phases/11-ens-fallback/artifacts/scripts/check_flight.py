"""check_flight.py <dir> <first> <n> <controller> <ckpt>... [--ensemble-config J]: a flight covers exactly courses
first..first+n-1 with one controller; checkpoint_sha256 has exactly one entry per checkpoint, each matching;
mpc_config collision_weight is None; mpc_planner members == the given paths in order; disagreement_weight == 0;
with --ensemble-config, mpc_planner risk_threshold == the json's (phase 10 T7).
Phase 11 T5 additions: [--valid-quorum K] [--validity-stats] [--fallback-action A]:
mpc_config.valid_quorum == K (None if absent or no flag) and mpc_planner.valid_quorum present iff K (== K);
mpc_config.fallback_action == A (default and absent = hover) and mpc_planner.fallback_action present iff A != hover
(== A); episodes.csv has quorum_rescues iff K and best_mean_picks iff best-mean, and its last column is that one
(vetoed_steps when neither); first in {1400000, 1410000} requires both mpc_config keys present; validity.csv exists iff --validity-stats, and its row count per episode
(episodes.csv order) equals fallbacks_no_valid."""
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
quorum, stats, action = None, False, "hover"
if "--valid-quorum" in args:
    i = args.index("--valid-quorum")
    quorum = int(args[i + 1])
    args = args[:i] + args[i + 2:]
if "--validity-stats" in args:
    stats = True
    args.remove("--validity-stats")
if "--fallback-action" in args:
    i = args.index("--fallback-action")
    action = args[i + 1]
    args = args[:i] + args[i + 2:]
if any(a.startswith("--") for a in args):
    sys.exit(f"unknown flag in {args}")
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
mc = summary["mpc_config"]
if first in (1400000, 1410000):   # phase 11 flights (spent / fresh span): both keys must be recorded, not defaulted
    for key in ("valid_quorum", "fallback_action"):
        if key not in mc:
            problems.append(f"mpc_config has no {key} (required for a phase 11 flight)")
if mc.get("valid_quorum") != quorum:
    problems.append(f"mpc_config valid_quorum {mc.get('valid_quorum')!r} != {quorum!r}")
if ("valid_quorum" in mp) != (quorum is not None) or mp.get("valid_quorum") != quorum:
    problems.append(f"mpc_planner valid_quorum {mp.get('valid_quorum', 'absent')!r} vs flag {quorum!r}")
if mc.get("fallback_action", "hover") != action:
    problems.append(f"mpc_config fallback_action {mc.get('fallback_action', 'absent')!r} != {action!r}")
if ("fallback_action" in mp) != (action != "hover") or mp.get("fallback_action", "hover") != action:
    problems.append(f"mpc_planner fallback_action {mp.get('fallback_action', 'absent')!r} vs flag {action!r}")
header = list(rows[0].keys()) if rows else []
if ("quorum_rescues" in header) != (quorum is not None):
    problems.append(f"episodes.csv quorum_rescues column present={'quorum_rescues' in header} vs flag {quorum!r}")
if ("best_mean_picks" in header) != (action == "best-mean"):
    problems.append(f"episodes.csv best_mean_picks column present={'best_mean_picks' in header} vs flag {action!r}")
last = "quorum_rescues" if quorum is not None else "best_mean_picks" if action == "best-mean" else "vetoed_steps"
if header[-1:] != [last]:
    problems.append(f"episodes.csv last column {header[-1:]} != [{last!r}]")
vpath = out / "validity.csv"
if vpath.exists() != stats:
    problems.append(f"validity.csv exists={vpath.exists()} vs --validity-stats={stats}")
elif stats:
    vrows = list(csv.DictReader(open(vpath, newline="")))
    counts = {}
    for v in vrows:
        counts[v["episode"]] = counts.get(v["episode"], 0) + 1
    if set(counts) - {str(i) for i in range(len(rows))}:
        problems.append(f"validity.csv names unknown episodes {sorted(set(counts))[:5]}")
    for i, r in enumerate(rows):
        if counts.get(str(i), 0) != int(r["fallbacks_no_valid"]):
            problems.append(f"validity.csv episode {i}: {counts.get(str(i), 0)} rows != fallbacks_no_valid {r['fallbacks_no_valid']}")
for p in problems:
    print("FAIL", p)
if problems:
    sys.exit(1)
print(f"flight OK {out} {first} {n} {controller} members={len(ckpts)}" + (" ensemble-config" if ens else "")
      + (f" quorum={quorum}" if quorum is not None else "") + (" validity-stats" if stats else "")
      + (f" fallback={action}" if action != "hover" else ""))
