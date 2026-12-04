"""Phase 12 pre-registered decision rules (predictions.md Part 21, plan T7). Pure functions, standard library only.
gp = goal progress. A curve is [(minute, gp)] in time order (grid checkpoints, then ckpt-final). A crossing is a
minute, or None when the run never crosses."""
from statistics import mean, median

GATE = 0.35        # S0 and the applicability floor
CAP_SPARSE = 0.92  # ceiling for T under the sparse fallback


def s0_pass(gp) -> bool:
    return gp >= GATE


def target(last3_by_seed, sparse) -> dict:
    """last3_by_seed: {seed: [gp of the seed's last 3 checkpoints]} (P-sim). T = 0.8 * median over seeds of the
    mean of each seed's list, capped at CAP_SPARSE only when sparse. applicable = T >= GATE."""
    T = 0.8 * median(mean(values) for values in last3_by_seed.values())
    if sparse:
        T = min(T, CAP_SPARSE)
    return {"T": T, "applicable": T >= GATE}


def crossing(curve, T):
    """Minute of the first point whose own gp and the next point's gp are both >= T; None if there is none."""
    for index in range(len(curve) - 1):
        minute, gp = curve[index]
        if gp >= T and curve[index + 1][1] >= T:
            return minute
    return None


def median_minutes(crossings, budget_minutes):
    """Median of the crossings, a None (never crossed) counted as budget_minutes."""
    return median(budget_minutes if minute is None else minute for minute in crossings)


def p2(pwm, psim, budget_minutes) -> dict:
    """pwm, psim: crossing minutes per seed. A None in pwm counts as budget_minutes and as one over-budget seed;
    a None in psim is a ValueError (score12 replaces it by the seed's ckpt-final minute before calling)."""
    if any(minute is None for minute in psim):
        raise ValueError("psim crossings must hold no None")
    ratio = median_minutes(pwm, budget_minutes) / median(psim)
    over_budget = sum(minute is None for minute in pwm)
    return {"ratio": ratio, "over_budget": over_budget, "holds": ratio <= 1 / 3 and over_budget < 2}


def p7(bwm_imagined, pwm_imagined) -> dict:
    """Imagined transitions to crossing per seed (None = never crossed, excluded from the median). holds is False
    when either list has no value left; otherwise holds = median(bwm) <= median(pwm) / 10."""
    bwm = [value for value in bwm_imagined if value is not None]
    pwm = [value for value in pwm_imagined if value is not None]
    if not bwm or not pwm:
        return {"bwm": median(bwm) if bwm else None, "pwm": median(pwm) if pwm else None, "holds": False}
    return {"bwm": median(bwm), "pwm": median(pwm), "holds": median(bwm) <= median(pwm) / 10}


def ratio_verdict(value, threshold, direction) -> str:
    """direction ">=": holds when value >= threshold; "<=": holds when value <= threshold."""
    if direction not in (">=", "<="):
        raise ValueError(f"direction must be '>=' or '<=', got {direction!r}")
    holds = value >= threshold if direction == ">=" else value <= threshold
    return "holds" if holds else "falsified"
