"""T10 step 4 (M-log): per-seed pcal timeout shares, durations, last-100-row min_range, non-finite overlap and
the paired nofb comparisons, from phase 07 flights. Usage: mlog.py [output] (default $R8/stage-m/mlog.json).
Refuses (exit 6) unless PRED is an ancestor of HEAD. MLOG_NO_NOFB=1 skips the nofb pairs (known-good run)."""
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from nav_compare import compare, parse_bool, read_rows  # noqa: E402
from pcal_mechanism import durations_both_success, read_csv, timeout_course_shares  # noqa: E402

PRED = os.environ.get("PRED", "a0cece08a881a9646650433d6e5866a6e56b1b2c")
if subprocess.run(["git", "merge-base", "--is-ancestor", PRED, "HEAD"], capture_output=True).returncode != 0:
    print("predictions not committed; refusing")
    sys.exit(6)
R7, M = Path("runs/phase07"), Path("runs/phase08/stage-m")
out = Path(sys.argv[1]) if len(sys.argv) > 1 else M / "mlog.json"
skip_nofb = os.environ.get("MLOG_NO_NOFB") == "1"


def median(values):
    return statistics.median(values) if values else None


result = {"pred": PRED, "seeds": {}}
pooled = {"fallback_share": [], "near_zero_share": [], "near_zero_share_finite_only": []}
for s in range(3):
    pcal_dir, tf_dir = R7 / f"tf-small-pcal-seed{s}-B", R7 / f"tf-small-seed{s}-B"
    steps, eps = read_csv(pcal_dir / "steps.csv"), read_csv(pcal_dir / "episodes.csv")
    shares = {str(eps_): timeout_course_shares(steps, eps, zero_eps=eps_) for eps_ in (0.02, 0.05, 0.10)}
    by_layout = {int(r["layout_id"]): r for r in eps}
    records = []
    for rec in shares["0.05"]:
        layout = rec["layout_id"]
        course = sorted((r for r in steps if int(r["layout_id"]) == layout), key=lambda r: int(r["step"]))
        last = [float(r["min_range"]) for r in course[-100:]]
        row = by_layout[layout]
        records.append({**rec, "waypoints_reached": int(row["waypoints_reached"]),
                        "fallbacks_non_finite": int(row["fallbacks_non_finite"]),
                        "fallbacks_no_valid": int(row["fallbacks_no_valid"]),
                        "last100_min_range_min": min(last), "last100_min_range_median": statistics.median(last)})
    finite_only = [r["near_zero_share"] for r in records if r["fallbacks_non_finite"] == 0]
    durations = durations_both_success(read_csv(tf_dir / "episodes.csv"), eps)
    base_med = median([d[1] for d in durations])
    arm_med = median([d[2] for d in durations])
    seed = {"timeouts": records,
            "near_zero_share_median": {k: median([r["near_zero_share"] for r in v]) for k, v in shares.items()},
            "fallback_share_median": median([r["fallback_share"] for r in records]),
            "non_finite_courses": [r["layout_id"] for r in records if r["fallbacks_non_finite"] > 0],
            "near_zero_share_median_finite_only": median(finite_only),
            "durations_both_success": {"n": len(durations), "tf_small_median_s": base_med,
                                       "pcal_median_s": arm_med,
                                       "ratio": arm_med / base_med if durations else None}}
    if not skip_nofb:
        seed["paired"] = {
            v: compare(read_rows(R7 / f"{src}-seed{s}-B"), read_rows(M / f"{v}-seed{s}-M"), f"{src}-seed{s}-B",
                       f"{v}-seed{s}-M")
            for v, src in (("pcal-nofb", "tf-small-pcal"), ("tf-small-nofb", "tf-small"))}
        seed["nofb_counts"] = {
            v: {k: sum(parse_bool(r[k]) for r in read_rows(M / f"{v}-seed{s}-M"))
                for k in ("success", "collision", "timeout")} for v in ("pcal-nofb", "tf-small-nofb")}
    pooled["fallback_share"] += [r["fallback_share"] for r in records]
    pooled["near_zero_share"] += [r["near_zero_share"] for r in records]
    pooled["near_zero_share_finite_only"] += finite_only
    result["seeds"][str(s)] = seed
result["pooled"] = {"timeout_records": len(pooled["fallback_share"]),
                    **{f"{k}_median": median(v) for k, v in pooled.items()},
                    "finite_only_records": len(pooled["near_zero_share_finite_only"])}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2) + "\n")
print("timeout records per seed:", [len(result["seeds"][str(s)]["timeouts"]) for s in range(3)],
      "total", result["pooled"]["timeout_records"])
