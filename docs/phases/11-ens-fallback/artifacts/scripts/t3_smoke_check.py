"""t3_smoke_check.py FLIGHT REF: smoke 8 checks on a --fallback-action best-mean flight.
- episodes.csv last column is `best_mean_picks`, every value an integer >= 0, > 0 on at least one episode;
- summary.json mpc_planner.fallback_action == "best-mean".
Prints per episode best_mean_picks, fallbacks_no_valid, fallbacks_risk, the steps.csv count of non-zero raw_a rows
after the episode's first all-zero raw_a row, and S/C/T beside REF's. Exit 0 ok; 1 a check failed; 2 usage."""
import csv
import json
import sys
from pathlib import Path

RAW = ["raw_a0", "raw_a1", "raw_a2", "raw_a3"]


def read(path):
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def moved_after_first_zero(steps, episode):
    rows = [r for r in steps if r["episode"] == str(episode)]
    zero = next((i for i, r in enumerate(rows) if all(float(r[c]) == 0.0 for c in RAW)), None)
    if zero is None:
        return "none"
    return sum(any(float(r[c]) != 0.0 for c in RAW) for r in rows[zero + 1:])


def main(flight, ref):
    flight, ref = Path(flight), Path(ref)
    names, rows = read(flight / "episodes.csv")
    _, ref_rows = read(ref / "episodes.csv")
    _, steps = read(flight / "steps.csv")
    if not names or names[-1] != "best_mean_picks":
        print(f"FAIL: last column {names[-1] if names else None!r}"); return 1
    picks = [r["best_mean_picks"] for r in rows]
    if not all(p.isdigit() for p in picks):
        print(f"FAIL: best_mean_picks {picks}"); return 1
    action = json.loads((flight / "summary.json").read_text())["mpc_planner"].get("fallback_action")
    sct = lambda r: "".join(k[0].upper() for k in ("success", "collision", "timeout") if r[k] == "True") or "-"
    for i, (row, base) in enumerate(zip(rows, ref_rows)):
        print(f"episode {i} layout {row['layout_id']}: best_mean_picks {row['best_mean_picks']} "
              f"fallbacks_no_valid {row['fallbacks_no_valid']} (ref {base['fallbacks_no_valid']}) fallbacks_risk "
              f"{row['fallbacks_risk']} (ref {base['fallbacks_risk']}) moved_after_first_zero "
              f"{moved_after_first_zero(steps, i)} SCT {sct(row)} (ref {sct(base)})")
    ok = action == "best-mean" and any(int(p) > 0 for p in picks)
    print(f"fallback_action={action!r} picks={picks} -> {'ok' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
