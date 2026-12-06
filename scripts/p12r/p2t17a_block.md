# Task: phase 12r Part 2 T17: `scripts/p12r/select_part2.py`

Create exactly ONE new file: `scripts/p12r/select_part2.py`. Do not create, edit or delete any other file. Do not
edit `tests/`, `docs/`, `data/`, `runs/`, `.claude/` or any other file in `scripts/`. Do not run pytest; do not
install anything. Keep LF line endings. The red tests are already in the tree
(`tests/test_sm_select_part2.py`); do not edit them; the reviewer runs them.

**HOW TO WORK.** Write the file below exactly, character for character, with one `write` tool call. Do not
explore the repo, do not "improve", rename, reorder or simplify anything, do not add imports. Then run
`python3 -c "import ast; ast.parse(open('scripts/p12r/select_part2.py').read())"`, fix only a syntax error if
one is reported, and stop.

## The file `scripts/p12r/select_part2.py`
```python
"""Phase 12r Part 2 T17: PyBullet selection flights on C for one S run, and that run's two picks.

    python scripts/p12r/select_part2.py --run RUN_DIR --out SELECT.json [--workers 24]

Spec section 5: of the run's K1 saves (`ckpt-NNNNNN`), every `ceil(saves / 20)`-th one from the first, plus the
final one, is flown on C (1350000-1350049) in PyBullet. best-on-C is the flown save with the highest mean gp
(ties: the earliest); the second pick is the save with the median gp among the last 3 flown saves before the
final one. The output file is rewritten after every save, so a killed job continues where it stopped.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

C_IDS = tuple(range(1350000, 1350050))  # spec section 5: selection courses, already spent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def iteration(label) -> int:
    """`ckpt-074999` -> 74999."""
    return int(label.split("-")[1])


def stride(saves) -> int:
    """ceil(saves / 20); ValueError for no saves."""
    if saves < 1:
        raise ValueError("stride needs at least 1 save")
    return math.ceil(saves / 20)


def flown(labels) -> list:
    """The saves to fly, in iteration order: every stride-th from the first, plus the final one."""
    ordered = sorted(labels, key=iteration)
    picked = ordered[::stride(len(ordered))]
    return picked if picked[-1] == ordered[-1] else picked + [ordered[-1]]


def best_on_c(rows) -> str:
    """Label of the row with the highest gp; ties -> the lowest iteration."""
    return min(rows, key=lambda r: (-r["gp"], iteration(r["label"])))["label"]


def median_of_last3(rows) -> str:
    """Label with the median gp among the last 3 rows before the final (highest-iteration) row."""
    body = sorted(rows, key=lambda r: iteration(r["label"]))[:-1]
    if len(body) < 3:
        raise ValueError("median_of_last3 needs at least 3 flown saves before the final one")
    return sorted(body[-3:], key=lambda r: (r["gp"], iteration(r["label"])))[1]["label"]


def fly_course(ckpt_dir, lid) -> dict:
    """One PyBullet flight through launch_gate.fly_course, without the trajectory."""
    f = _load("launch_gate", Path(__file__).with_name("launch_gate.py")).fly_course(ckpt_dir, lid)
    return {"lid": int(f["lid"]), "gp": float(f["gp"]), "outcome": f["outcome"]}


def _fly(args):
    return fly_course(*args)


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="phase 12r T17 selection flights for one S run")
    p.add_argument("--run", required=True, help="a run directory holding ckpt-NNNNNN directories")
    p.add_argument("--out", required=True, help="the json file to write (also read, to continue)")
    p.add_argument("--courses", default="", help="comma list of course ids; default: C")
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args(argv)
    run, out = Path(a.run), Path(a.out)
    lids = [int(x) for x in a.courses.split(",") if x] or list(C_IDS)
    labels = flown([d.name for d in run.iterdir() if d.is_dir() and d.name.startswith("ckpt-")])
    stored = json.loads(out.read_text(encoding="utf-8"))["rows"] if out.exists() else []
    rows = [r for r in stored if r["label"] in labels and r["lids"] == lids]
    have = {r["label"] for r in rows}
    course_se = _load("phase13_select", Path(__file__).resolve().parents[1] / "phase13_select.py").course_se
    workers = min(a.workers, len(lids))
    for label in labels:
        if label in have:
            continue
        jobs = [(str(run / label), lid) for lid in lids]
        if workers <= 1:
            flights = [_fly(job) for job in jobs]
        else:
            with mp.get_context("spawn").Pool(workers) as pool:
                flights = pool.map(_fly, jobs, chunksize=1)
        gps = [f["gp"] for f in flights]
        outcomes = [f["outcome"] for f in flights]
        rows.append({"label": label, "iteration": iteration(label), "gp": sum(gps) / len(gps),
                     "se": course_se(gps), "lids": lids, "gps": gps, "outcomes": outcomes})
        rows.sort(key=lambda r: r["iteration"])
        _write(out, {"run": str(run), "rows": rows})
        print(f"SELECT {label} gp={sum(gps) / len(gps):.4f} se={course_se(gps):.4f} "
              f"success={outcomes.count('success')}/{len(lids)}", flush=True)
    result = {"run": str(run), "courses": lids, "final": labels[-1], "best_on_c": best_on_c(rows),
              "median_of_last3": median_of_last3(rows), "rows": rows}
    _write(out, result)
    print(f"SELECT picks final={result['final']} best_on_c={result['best_on_c']} "
          f"median_of_last3={result['median_of_last3']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```
