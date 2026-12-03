"""T10 check (p11, as p10 t9_check.py) over flight dirs: identical sorted layout lists, summary success/collision rates
match episodes.csv counts, S/C/T (T = neither success nor collision) per flight, plus fallbacks_risk / fallbacks_no_valid /
fallbacks_non_finite / quorum_rescues sums. Exit 1 on any mismatch.
Usage: t10_check.py DIR [DIR ...]"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from nav_compare import parse_bool  # noqa: E402

bad, ref = [], None
for d in map(Path, sys.argv[1:]):
    rows = list(csv.DictReader(open(d / "episodes.csv", newline="")))
    layouts = sorted(int(r["layout_id"]) for r in rows)
    ref = layouts if ref is None else ref
    s = sum(parse_bool(r["success"]) for r in rows)
    c = sum(parse_bool(r["collision"]) for r in rows)
    t = sum(not parse_bool(r["success"]) and not parse_bool(r["collision"]) for r in rows)
    summ = json.load(open(d / "summary.json"))["controllers"]["mpc+subgoal"]
    rates_ok = (summ["episodes"] == len(rows) and abs(summ["success_rate"] - s / len(rows)) < 1e-12
                and abs(summ["collision_rate"] - c / len(rows)) < 1e-12)
    if layouts != ref:
        bad.append(f"{d.name} layout list differs")
    if not rates_ok:
        bad.append(f"{d.name} summary rates != episode counts")
    # quorum_rescues exists only in --valid-quorum flights (no-flag CSVs stay byte-identical): "-" when absent
    fb = {k: sum(int(r[k]) for r in rows) if k in rows[0] else "-"
          for k in ("fallbacks_risk", "fallbacks_no_valid", "fallbacks_non_finite", "quorum_rescues")}
    print(f"{d.name:22s} S={s:3d} C={c:3d} T={t:3d} fb_risk={fb['fallbacks_risk']} fb_no_valid={fb['fallbacks_no_valid']} "
          f"fb_non_finite={fb['fallbacks_non_finite']} rescues={fb['quorum_rescues']} rates_ok={rates_ok}")
print(f"{len(sys.argv) - 1} flights; layout lists identical and rates match: {not bad}")
for b in bad:
    print("FAIL", b)
sys.exit(1 if bad else 0)
