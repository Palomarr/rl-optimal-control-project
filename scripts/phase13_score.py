"""Phase 13 scoring: build the checkpoint-selection table from phase 12 C curves (plan T2).
Loads the pure functions from scripts/phase13_select.py; standard library only."""
import argparse
import csv
import importlib.util
import json
import re
import statistics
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


ARMS = ("psim", "pwm", "bwm")
_BOOL = {"True": 1.0, "False": 0.0}


def load_fresh(d: Path) -> dict:
    """Read d/"episodes.csv" (one controller) and d/"goal_progress.json" (one controller).

    Returns {"success": {lid: 1.0|0.0}, "collision": {...}, "timeout": {...}, "gp": {lid: gp}}
    with lid = int(layout_id); ValueError on a second controller or gp ids != episodes ids.
    """
    episodes = d / "episodes.csv"
    success: dict[int, float] = {}
    collision: dict[int, float] = {}
    timeout: dict[int, float] = {}
    controllers: set[str] = set()
    with episodes.open(newline="") as fh:
        for row in csv.DictReader(fh):
            controllers.add(row["controller"])
            lid = int(row["layout_id"])
            for field, table in (("success", success), ("collision", collision), ("timeout", timeout)):
                if row[field] not in _BOOL:
                    raise ValueError(f"{episodes}: unparseable {field} value {row[field]!r}")
                table[lid] = _BOOL[row[field]]
    if len(controllers) != 1:
        raise ValueError(f"{episodes}: expected exactly one controller, got {len(controllers)}")
    gp_path = d / "goal_progress.json"
    body = json.loads(gp_path.read_text())
    if len(body) != 1:
        raise ValueError(f"{gp_path}: expected exactly one controller, got {len(body)}")
    g = next(iter(body.values()))
    gp = dict(zip((int(lid) for lid in g["layout_ids"]), g["gp"]))
    if set(gp) != set(success):
        raise ValueError(f"{gp_path}: layout ids {sorted(gp)} != episodes.csv ids {sorted(success)}")
    return {"success": success, "collision": collision, "timeout": timeout, "gp": gp}


def rates(f: dict) -> dict:
    """{"S", "C", "T", "gp", "n"}: mean of each map in load_fresh output, rounded to 9; n = len(success)."""
    return {
        "S": round(statistics.mean(f["success"].values()), 9),
        "C": round(statistics.mean(f["collision"].values()), 9),
        "T": round(statistics.mean(f["timeout"].values()), 9),
        "gp": round(statistics.mean(f["gp"].values()), 9),
        "n": len(f["success"]),
    }


def score_fresh(r12: Path, selection: dict, overhead_seconds: float) -> dict:
    """Score the fresh flights of the selected checkpoints (spec 13): table, arms, paired, P8-P10, near_best."""
    runs = selection["runs"]
    raw: dict[str, dict] = {}

    def fresh(d: str) -> dict:
        if d not in raw:
            raw[d] = load_fresh(r12 / d)
        return raw[d]

    required = [f"fresh/{arm}-s{k}" for arm in ARMS for k in range(3)]
    required += [runs[run]["fresh_flight"] for run in sorted(runs) if runs[run]["fresh_flight"] is not None]
    required.append("fresh/gru-B")
    table = {d: rates(fresh(d)) for d in required}
    table["fresh/gru-A"] = rates(fresh("fresh/gru-A")) if (r12 / "fresh/gru-A").is_dir() else None

    sel_dir = {run: runs[run]["fresh_flight"] or f"fresh/{run}" for run in sorted(runs)}
    kind_dirs = {
        "final": {arm: [f"fresh/{arm}-s{k}" for k in range(3)] for arm in ARMS},
        "sel": {arm: [sel_dir[f"{arm}-s{k}"] for k in range(3)] for arm in ARMS},
    }
    arms_out = {}
    for kind in ("final", "sel"):
        arms_out[kind] = {}
        for arm in ARMS:
            dirs = kind_dirs[kind][arm]
            entry = {}
            for field, name in (("success", "S"), ("collision", "C"), ("gp", "gp")):
                means = sel.arm_course_means({str(k): fresh(d)[field] for k, d in enumerate(dirs)})
                entry[name] = round(statistics.mean(means.values()), 9)
                entry[f"spread_{name}"] = [min(table[d][name] for d in dirs), max(table[d][name] for d in dirs)]
            arms_out[kind][arm] = entry

    paired_out = {}
    for kind in ("final", "sel"):
        success_means = {arm: sel.arm_course_means({str(k): fresh(d)["success"] for k, d in enumerate(kind_dirs[kind][arm])})
                         for arm in ARMS}
        paired_out[kind] = {}
        for arm in ARMS:
            entry = {"vs_gruB": sel.paired_compare(success_means[arm], fresh("fresh/gru-B")["success"])}
            if arm != "psim":
                entry["vs_psim"] = sel.paired_compare(success_means[arm], success_means["psim"])
            paired_out[kind][arm] = entry

    def p8_pairs(arm: str) -> list[tuple[float, float]]:
        return [(table[sel_dir[f"{arm}-s{k}"]]["gp"], runs[f"{arm}-s{k}"]["c_gp"]) for k in range(3)]

    p8_reported = {arm: sel.p8(p8_pairs(arm))["value"] for arm in ("psim", "pwm")}
    bwm_sel = {str(k): fresh(d) for k, d in enumerate(kind_dirs["sel"]["bwm"])}
    p9 = sel.p9(fresh("fresh/gru-B")["success"], sel.arm_course_means({k: f["success"] for k, f in bwm_sel.items()}))
    psim_sel = {str(k): fresh(d) for k, d in enumerate(kind_dirs["sel"]["psim"])}
    p10 = sel.p10(
        sel.arm_course_means({k: f["collision"] for k, f in bwm_sel.items()}),
        sel.arm_course_means({k: f["collision"] for k, f in psim_sel.items()}),
    )

    near_best = {}
    for run in sorted(runs):
        nb = runs[run]["near_best"]
        near_best[run] = {
            "ckpt": nb["ckpt"],
            "marginal_seconds": nb["wall_seconds"],
            "total_seconds": nb["wall_seconds"] + (0.0 if run.startswith("psim") else overhead_seconds),
        }

    return {
        "table": table,
        "sel_dir": sel_dir,
        "arms": arms_out,
        "paired": paired_out,
        "P8": sel.p8(p8_pairs("bwm")),
        "P8_reported": p8_reported,
        "P9": p9,
        "P10": p10,
        "near_best": near_best,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="phase13_score")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sel = sub.add_parser("selection", help="build the checkpoint-selection table")
    p_sel.add_argument("--r12", type=Path, default=Path("runs/phase12"))
    p_sel.add_argument("--out", type=Path, required=True)
    p_score = sub.add_parser("score", help="score the fresh flights of the selected checkpoints")
    p_score.add_argument("--r12", type=Path, default=Path("runs/phase12"))
    p_score.add_argument("--selection", type=Path, required=True)
    p_score.add_argument("--overhead-seconds", type=float, required=True)
    p_score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "selection":
        if args.out.exists():
            print(f"REFUSED(3): {args.out} exists", file=sys.stderr)
            return 3
        table = build_selection(load_c_curves(args.r12))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(table, indent=1) + "\n")
        return 0
    if args.cmd == "score":
        if args.out.exists():
            print(f"REFUSED(3): {args.out} exists", file=sys.stderr)
            return 3
        try:
            selection = json.loads(args.selection.read_text())
            result = score_fresh(args.r12, selection, args.overhead_seconds)
        except (ValueError, FileNotFoundError) as e:
            print(f"REFUSED(2): {e}", file=sys.stderr)
            return 2
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
