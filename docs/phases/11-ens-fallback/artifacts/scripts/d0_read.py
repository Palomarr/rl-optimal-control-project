"""d0_read.py [--root DIR] [--out DIR] (plan T8 step 4): read the D0 (no-comparator) flights' validity.csv
(ens-a-D0, ens-c-D0, gru-ens-D0 under DIR, default runs/phase11/d0; never FB's) -> d0.json with phase11_rules.d0b(E-a),
f4(E-a, G-E), n_two fraction (K2 proxy), per-term / per-member rejection shares, hover fail_k distribution, lock start
steps. Writes <out>/d0.json (out defaults to root) and, only with neither flag, the artifact copy.
Per-term counts: a non-finite candidate is attributed to `nonfinite` and is ALSO counted under the four plausibility
terms (*_incl_nonfinite); the five terms are never a partition. Refuses (exit 6, nothing written) unless PRED is an
ancestor of HEAD; P11_KGB=1 P11_FAKE_PRED=<sha> replaces PRED (stricter only: an ancestor fake is refused)."""
import csv
import json
import os
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, "scripts")
import phase11_rules  # noqa: E402
from dreamnav.planner import TERMS  # noqa: E402

PRED = "3cc2a0c7d49d945257b7ee94fc9282a354dd631d"
ROOT = Path("runs/phase11/d0")
ART = Path("docs/phases/11-ens-fallback/artifacts/d0.json")
FLIGHTS = {"E-a": "ens-a-D0", "E-c": "ens-c-D0", "G-E": "gru-ens-D0"}
PLAUSIBILITY = [t for t in TERMS if t != "nonfinite"]


def ancestor(sha):
    return subprocess.run(["git", "merge-base", "--is-ancestor", sha, "HEAD"], capture_output=True).returncode == 0


def guard():
    pred = PRED
    if os.environ.get("P11_KGB") == "1" and os.environ.get("P11_FAKE_PRED"):
        if ancestor(os.environ["P11_FAKE_PRED"]):
            refuse("fake PRED is an ancestor of HEAD")
        pred = os.environ["P11_FAKE_PRED"]
    if not ancestor(pred):
        refuse("predictions not committed")


def refuse(why):
    print(f"d0_read: {why}; refusing", file=sys.stderr)
    sys.exit(6)


def frac(x):
    return {"frac": f"{x.numerator}/{x.denominator}", "value": float(x)}


def share(part, whole):
    return None if not whole else part / whole


def flight(path):
    rows = list(csv.DictReader(open(path / "validity.csv", newline="")))
    episodes = list(csv.DictReader(open(path / "episodes.csv", newline="")))
    cfg = json.load(open(path / "summary.json"))["mpc_config"]
    per_row = cfg["candidates"] * cfg["iterations"]
    members = sum(1 for c in rows[0] if c.endswith("_hover_fail_k")) if rows else 0
    out = {"no_valid_steps": len(rows), "candidates_per_step_per_member": per_row,
           "n_any_fraction": frac(phase11_rules.nonempty_fraction(rows)) if rows else None,
           "n_two_fraction": frac(Fraction(sum(int(r["n_two"]) >= 1 for r in rows), len(rows))) if rows else None,
           "members": {}}
    totals = Counter()
    for m in range(members):
        rejected = sum(per_row - int(r[f"m{m}_valid"]) for r in rows)
        counts = {t: sum(int(r[f"m{m}_{t}"]) for r in rows) for t in TERMS}
        totals["rejected"] += rejected
        totals.update(counts)
        out["members"][f"m{m}"] = {
            "rejected": rejected, "nonfinite": counts["nonfinite"],
            "nonfinite_share_of_rejected": share(counts["nonfinite"], rejected),
            **{f"{t}_incl_nonfinite": counts[t] for t in PLAUSIBILITY},
            **{f"{t}_incl_nonfinite_share_of_rejected": share(counts[t], rejected) for t in PLAUSIBILITY},
            "hover_valid_steps": sum(int(r[f"m{m}_hover_valid"]) for r in rows),
            "hover_fail_k": dict(sorted(Counter(int(r[f"m{m}_hover_fail_k"]) for r in rows).items()))}
    for m in range(members):
        out["members"][f"m{m}"]["share_of_all_member_rejections"] = share(out["members"][f"m{m}"]["rejected"],
                                                                         totals["rejected"])
    out["terms"] = {"rejected": totals["rejected"], "nonfinite": totals["nonfinite"],
                    "nonfinite_share_of_rejected": share(totals["nonfinite"], totals["rejected"]),
                    **{f"{t}_incl_nonfinite": totals[t] for t in PLAUSIBILITY},
                    **{f"{t}_incl_nonfinite_share_of_rejected": share(totals[t], totals["rejected"])
                       for t in PLAUSIBILITY}}
    out["hover_all_members_k0_steps"] = sum(all(int(r[f"m{m}_hover_fail_k"]) == 0 for m in range(members))
                                            for r in rows) if members else 0
    steps = {}
    for r in rows:
        steps.setdefault(r["layout_id"], []).append(int(r["step"]))
    locks = []
    for e in episodes:
        if e["timeout"] == "True" and int(e["fallbacks_no_valid"]) >= 100:
            s = steps.get(e["layout_id"], [])
            i = len(s) - 1
            while i > 0 and s[i - 1] == s[i] - 1:
                i -= 1
            locks.append({"layout_id": int(e["layout_id"]), "no_valid": int(e["fallbacks_no_valid"]),
                          "start_step": s[i] if s else None, "trailing_run": len(s) - i if s else 0})
    out["locks"] = locks
    return out, rows


def main(argv):
    guard()
    root, out = ROOT, None
    while argv:
        if argv[0] in ("--root", "--out") and len(argv) > 1:
            root, out = (Path(argv[1]), out) if argv[0] == "--root" else (root, Path(argv[1]))
            argv = argv[2:]
        else:
            sys.exit("usage: d0_read.py [--root DIR] [--out DIR]")
    real = root == ROOT and out is None
    read = {name: flight(root / d) for name, d in FLIGHTS.items()}
    ea, ge = read["E-a"][1], read["G-E"][1]
    d0b, f4 = phase11_rules.d0b(ea), phase11_rules.f4(ea, ge)
    result = {"pred": PRED, "root": str(root), "flights": FLIGHTS,
              "d0b": {"ea": frac(d0b["ea"]), "passes": d0b["passes"]},
              "f4": {"ea": frac(f4["ea"]), "ge": frac(f4["ge"]), "holds": f4["holds"]},
              "per_flight": {name: r[0] for name, r in read.items()}}
    text = json.dumps(result, indent=1) + "\n"
    dest = (out or root) / "d0.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
    if real:
        ART.write_text(text)
    print(f"d0b passes={d0b['passes']} ea={float(d0b['ea']):.3f}; f4 holds={f4['holds']}; wrote {dest}"
          + (f" and {ART}" if real else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
