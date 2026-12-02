"""T8 step 2: phase 10 screen (S0, S-sel/S-rest) and early read E1 on spent courses 1370000-1370074.

Per seed 6-11 (`tf-small-seed<s>-SCR`): successes and collisions (collision = `collision` column true);
phase10_rules.s0 on successes, phase10_rules.s_select on (successes, collisions). E1 = `ens-a-E1` successes >= 52,
with the reference checked first: mean successes of runs/phase07/tf-small-seed{0,1,2}-B (layout_seed_start 1370000,
75 rows each) must equal Fraction(133, 3), else stop (exit 4, nothing written).
Usage (repo root): screen.py [--screen-dir DIR] [--out DIR]. Writes <screen-dir>/screen.json and <out>/screen.json
(default docs/phases/10-tf-gap/artifacts). Refuses (exit 6) unless PRED is an ancestor of HEAD (P10_FAKE_PRED
replaces PRED only when P10_KGB=1). Known-bad hook: P10_KGB=1 P10_REF_SEEDS=0,1,1 reads other reference seeds."""
import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, "scripts")
from nav_compare import parse_bool  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase10_rules", Path("scripts/phase10_rules.py"))
rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rules)

PRED = "13f7ad56799dd0a04f10542af2eede56dec73689"
FIRST = 1370000
N = 75
SEEDS = range(6, 12)
E1_BAR = 52
REF = Fraction(133, 3)
LAYOUTS = set(range(FIRST, FIRST + N))


class CheckFailed(Exception):
    pass


def load(d):
    d = Path(d)
    if not (d / "summary.json").is_file() or not (d / "episodes.csv").is_file():
        raise CheckFailed(f"{d}: missing summary.json or episodes.csv")
    if json.loads((d / "summary.json").read_text())["layout_seed_start"] != FIRST:
        raise CheckFailed(f"{d}: layout_seed_start != {FIRST}")
    with open(d / "episodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [int(r["layout_id"]) for r in rows]
    if len(rows) != N or set(ids) != LAYOUTS:
        raise CheckFailed(f"{d}: {len(rows)} rows, layouts not {FIRST}..{FIRST + N - 1}")
    s = sum(parse_bool(r["success"]) for r in rows)
    c = sum(parse_bool(r["collision"]) for r in rows)
    return {"success": s, "collisions": c, "timeouts": N - s - c}


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--screen-dir", default="runs/phase10/screen")
    p.add_argument("--out", default="docs/phases/10-tf-gap/artifacts")
    a = p.parse_args(argv)
    kgb = os.environ.get("P10_KGB") == "1"
    pred = os.environ["P10_FAKE_PRED"] if kgb and os.environ.get("P10_FAKE_PRED") else PRED
    if subprocess.run(["git", "merge-base", "--is-ancestor", pred, "HEAD"], capture_output=True).returncode != 0:
        print("predictions not committed; refusing")
        return 6
    ref_seeds = [int(x) for x in os.environ["P10_REF_SEEDS"].split(",")] if kgb and os.environ.get("P10_REF_SEEDS") \
        else [0, 1, 2]
    sd = Path(a.screen_dir)
    try:
        ref = [load(f"runs/phase07/tf-small-seed{s}-B")["success"] for s in ref_seeds]
        ref_mean = Fraction(sum(ref), len(ref))
        if ref_mean != REF:
            raise CheckFailed(f"phase 07 reference mean {ref_mean} ({ref}) != {REF}")
        screen = {s: load(sd / f"tf-small-seed{s}-SCR") for s in SEEDS}
        e1 = load(sd / "ens-a-E1")
    except CheckFailed as e:
        print("CHECK FAILED:", e)
        return 4
    s0 = rules.s0({s: v["success"] for s, v in screen.items()})
    sel, rest = rules.s_select({s: (v["success"], v["collisions"]) for s, v in screen.items()})
    out = {"pred": PRED, "span": [FIRST, FIRST + N - 1],
           "screen": {str(s): v for s, v in screen.items()},
           "s0": {"span": s0["span"], "holds": bool(s0["holds"])},
           "s_sel": list(sel), "s_rest": list(rest),
           "e1": {"ens-a-E1": e1, "bar": E1_BAR, "holds": e1["success"] >= E1_BAR,
                  "reference": {"seeds": ref_seeds, "successes": ref, "mean": str(ref_mean)}}}
    text = json.dumps(out, indent=2) + "\n"
    for d in (sd, Path(a.out)):
        d.mkdir(parents=True, exist_ok=True)
        (d / "screen.json").write_text(text)
    for s, v in screen.items():
        print(f"seed{s}: S/C/T {v['success']}/{v['collisions']}/{v['timeouts']}")
    print(f"E1 ens-a-E1 S/C/T {e1['success']}/{e1['collisions']}/{e1['timeouts']} bar {E1_BAR} holds {out['e1']['holds']}; "
          f"ref {ref} mean {ref_mean}")
    print(f"S0 span {s0['span']} holds {out['s0']['holds']}; S-sel {list(sel)} S-rest {list(rest)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
