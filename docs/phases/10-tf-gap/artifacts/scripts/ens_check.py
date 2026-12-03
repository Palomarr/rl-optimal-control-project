"""ens_check.py <ensemble.json> <member>... : members equal the given paths in order and 0 < risk_threshold < 1.
ens_check.py --same <a.json> <b.json> : members and risk_threshold equal (T6 E-a vs the T1 smoke json)."""
import json, sys
if sys.argv[1] == "--same":
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
    same = a["members"] == b["members"] and a["risk_threshold"] == b["risk_threshold"]
    print(f"E-a vs smoke: members {'equal' if a['members'] == b['members'] else 'DIFFER'}, "
          f"risk_threshold {a['risk_threshold']!r} vs {b['risk_threshold']!r} -> {'SAME' if same else 'DIFFER (rerun E0)'}")
    sys.exit(0 if same else 2)
j = json.load(open(sys.argv[1])); members = sys.argv[2:]
thr = j.get("risk_threshold"); bad = []
if j.get("members") != members: bad.append(f"members {j.get('members')} != {members}")
if not (isinstance(thr, float) and 0 < thr < 1): bad.append(f"risk_threshold {thr!r} not in (0, 1)")
print(("FAIL " + "; ".join(bad)) if bad else f"OK {sys.argv[1]} risk_threshold={thr}")
sys.exit(1 if bad else 0)
