"""Phase 13 scoring: build the checkpoint-selection table from phase 12 C curves (plan T2).
Loads the pure functions from scripts/phase13_select.py; standard library only."""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

RUN_RE = r"^(psim|pwm|bwm)-s[012]$"
RULE = "max C gp over ckpt-t* + ckpt-final; ties: smallest wall_seconds, then smallest grid label (spec 13 §3.3)"

_spec = importlib.util.spec_from_file_location("phase13_select", Path(__file__).parent / "phase13_select.py")
sel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sel)


def load_c_curves(r12: Path) -> dict[str, list[dict]]:
    """{run: points} for every r12/"c"/<run>/<ckpt>/goal_progress.json whose run matches RUN_RE.

    Each point is {"run", "ckpt", "wall_seconds", "gp", "se", "n"}; every ckpt (including
    ckpt-n*) is kept; each run's list is sorted by (wall_seconds, ckpt).
    """
    curves: dict[str, list[dict]] = {}
    for run_dir in sorted((r12 / "c").iterdir()):
        if not run_dir.is_dir() or re.match(RUN_RE, run_dir.name) is None:
            continue
        points = []
        for ckpt_dir in sorted(run_dir.iterdir()):
            gp_path = ckpt_dir / "goal_progress.json"
            if not gp_path.is_file():
                continue
            body = json.loads(gp_path.read_text())
            if len(body) != 1:
                raise ValueError(f"{gp_path}: expected exactly one controller, got {len(body)}")
            g = next(iter(body.values()))
            training_path = r12 / "train" / run_dir.name / ckpt_dir.name / "training.json"
            if not training_path.is_file():
                raise FileNotFoundError(training_path)
            training = json.loads(training_path.read_text())
            points.append({
                "run": run_dir.name,
                "ckpt": ckpt_dir.name,
                "wall_seconds": training["wall_seconds"],
                "gp": g["mean_gp"],
                "se": sel.course_se(g["gp"]),
                "n": g["episodes"],
            })
        if points:
            curves[run_dir.name] = sorted(points, key=lambda p: (p["wall_seconds"], p["ckpt"]))
    return curves


def build_selection(curves: dict[str, list[dict]]) -> dict:
    """{"rule": RULE, "runs": {run: {...}}} with runs in sorted order, per spec 13 §3.3."""
    runs = {}
    for run in sorted(curves):
        points = curves[run]
        chosen = sel.select_checkpoint(points)
        se = chosen["se"]
        nb = sel.near_best(points, se)
        runs[run] = {
            "ckpt": chosen["ckpt"],
            "c_gp": chosen["gp"],
            "wall_seconds": chosen["wall_seconds"],
            "se": se,
            "fresh_flight": None if chosen["ckpt"] == "ckpt-final" else f"fresh/{run}-sel",
            "near_best": {
                "ckpt": nb["ckpt"],
                "c_gp": nb["gp"],
                "wall_seconds": nb["wall_seconds"],
            },
        }
    return {"rule": RULE, "runs": runs}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="phase13_score")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sel = sub.add_parser("selection", help="build the checkpoint-selection table")
    p_sel.add_argument("--r12", type=Path, default=Path("runs/phase12"))
    p_sel.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "selection":
        if args.out.exists():
            print(f"REFUSED(3): {args.out} exists", file=sys.stderr)
            return 3
        table = build_selection(load_c_curves(args.r12))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(table, indent=1) + "\n")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
