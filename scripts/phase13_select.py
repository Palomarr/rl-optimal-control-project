"""Phase 13 checkpoint selection and P8-P10 verdict rules (predictions.md Part 22, plan T1).
Pure functions, standard library only. Points on a learning curve are dicts with keys "ckpt",
"wall_seconds" and "gp" (goal progress); extra keys are ignored."""
import math
import re
import statistics

INF = float("inf")

_T_PATTERN = re.compile(r"^ckpt-t(\d{3})$")


def label_key(ckpt: str) -> float:
    """Numeric sort key for a checkpoint label: "ckpt-t015" -> 15.0, "ckpt-final" -> INF; anything else ValueError."""
    if ckpt == "ckpt-final":
        return INF
    match = _T_PATTERN.match(ckpt)
    if match is None:
        raise ValueError(f"unrecognized checkpoint label: {ckpt!r}")
    return float(match.group(1))


def in_curve(ckpt: str) -> bool:
    """True iff ckpt matches ^ckpt-t\\d{3}$ or == "ckpt-final"."""
    return ckpt == "ckpt-final" or _T_PATTERN.match(ckpt) is not None


def course_se(gps: list[float]) -> float:
    """Standard error of the course means: stdev / sqrt(n); ValueError for fewer than 2 values."""
    if len(gps) < 2:
        raise ValueError("course_se needs at least 2 courses")
    return statistics.stdev(gps) / math.sqrt(len(gps))


def select_checkpoint(curve: list[dict]) -> dict:
    """The in-curve point minimising (-gp, wall_seconds, label_key(ckpt)); ValueError if no in-curve point."""
    in_curve_points = [p for p in curve if in_curve(p["ckpt"])]
    if not in_curve_points:
        raise ValueError("no in-curve checkpoint")
    return min(in_curve_points, key=lambda p: (-p["gp"], p["wall_seconds"], label_key(p["ckpt"])))


def near_best(curve: list[dict], se: float) -> dict:
    """First in-curve point (by (wall_seconds, label_key)) with gp >= round(max in-curve gp - se, 9)."""
    in_curve_points = [p for p in curve if in_curve(p["ckpt"])]
    if not in_curve_points:
        raise ValueError("no in-curve checkpoint")
    threshold = round(max(p["gp"] for p in in_curve_points) - se, 9)
    ordered = sorted(in_curve_points, key=lambda p: (p["wall_seconds"], label_key(p["ckpt"])))
    for point in ordered:
        if point["gp"] >= threshold:
            return point
    raise ValueError("no in-curve checkpoint near best")


def arm_course_means(flights: dict[str, dict[int, float]]) -> dict[int, float]:
    """{layout_id: mean over runs}; ValueError if flights is empty or the runs' layout_id sets differ."""
    if not flights:
        raise ValueError("no flights")
    first_keys = set(next(iter(flights.values())))
    for values in flights.values():
        if set(values) != first_keys:
            raise ValueError("runs cover different layout sets")
    return {layout: statistics.mean(values[layout] for values in flights.values()) for layout in first_keys}


def paired_compare(a: dict[int, float], b: dict[int, float]) -> dict:
    """Per-course paired comparison: d = a - b; ValueError on mismatched keys or fewer than 2 courses."""
    if set(a) != set(b) or len(a) < 2:
        raise ValueError("a and b must cover the same 2+ courses")
    diffs = [a[k] - b[k] for k in sorted(a)]
    return {
        "n": len(diffs),
        "mean": round(statistics.mean(diffs), 9),
        "se": round(course_se(diffs), 9),
        "wins": sum(1 for d in diffs if d > 0),
        "losses": sum(1 for d in diffs if d < 0),
        "ties": sum(1 for d in diffs if d == 0),
    }


def p8(pairs: list[tuple[float, float]]) -> dict:
    """P8: value = median(fresh - contrast) over seeds; holds iff value >= -0.10."""
    value = round(statistics.median(f - c for f, c in pairs), 9)
    return {"value": value, "verdict": "holds" if value >= -0.10 else "falsified"}


def p9(gru_b: dict[int, float], bwm_sel: dict[int, float]) -> dict:
    """P9: paired gru_b vs bwm_sel; holds iff mean difference > 0."""
    c = paired_compare(gru_b, bwm_sel)
    return {**c, "verdict": "holds" if c["mean"] > 0 else "falsified"}


def p10(bwm_sel: dict[int, float], psim_sel: dict[int, float]) -> dict:
    """P10: plain per-course means; holds iff bwm >= psim."""
    bwm = round(statistics.mean(bwm_sel.values()), 9)
    psim = round(statistics.mean(psim_sel.values()), 9)
    return {"bwm": bwm, "psim": psim, "verdict": "holds" if bwm >= psim else "falsified"}
