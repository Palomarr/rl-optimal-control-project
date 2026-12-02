"""Phase 08 acceptance rules for controller comparisons."""

import sys
from itertools import product
from math import ceil
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_compare import mcnemar_exact  # noqa: E402


def need_for(k: int) -> int:
    """Return the number of significant seeds required out of k seeds."""
    return ceil(2 * k / 3)


def _shared(base_successes, arm_successes, rows, margin, verdict_fn):
    if not (len(base_successes) == len(arm_successes) == len(rows) and len(rows) >= 1):
        raise ValueError("base_successes, arm_successes and rows must have equal, non-zero length")
    base_exact = Fraction(sum(base_successes), len(base_successes))
    arm_exact = Fraction(sum(arm_successes), len(arm_successes))
    exact_below = arm_exact - base_exact
    base_mean = float(base_exact)
    arm_mean = float(arm_exact)
    failures_below = float(exact_below)
    sig_for = 0
    sig_against = 0
    for row in rows:
        if row["p"] < 0.05:
            if row["arm_only"] > row["base_only"]:
                sig_for += 1
            elif row["base_only"] > row["arm_only"]:
                sig_against += 1
    need = need_for(len(rows))
    return {
        "base_mean": base_mean,
        "arm_mean": arm_mean,
        "failures_below": failures_below,
        "significant_for_arm": sig_for,
        "significant_against_arm": sig_against,
        "need": need,
        "verdict": verdict_fn(exact_below, margin, sig_for, sig_against, need),
    }


def _v2_verdict(failures_below, margin, sig_for, sig_against, need):
    if failures_below >= margin and sig_for >= need and sig_against == 0:
        return "improvement"
    if -failures_below >= margin and sig_against >= need and sig_for == 0:
        return "worse"
    if sig_for >= 1 and sig_against >= 1:
        return "seed-dependent"
    return "no difference shown"


def _v1_verdict(failures_below, margin, sig_for, sig_against, need):
    if failures_below >= margin and sig_for >= need:
        return "improvement"
    if -failures_below >= margin and sig_against >= need:
        return "worse"
    return "no difference shown"


def rule_v2(base_successes, arm_successes, rows, margin=16) -> dict:
    """Apply the v2 acceptance rule, counting reversals as seed-dependent."""
    return _shared(base_successes, arm_successes, rows, margin, _v2_verdict)


def rule_v1(base_successes, arm_successes, rows, margin=16) -> dict:
    """Apply the v1 acceptance rule, ignoring reversals."""
    return _shared(base_successes, arm_successes, rows, margin, _v1_verdict)


def cross_pairings(base_success, arm_success, margin=16) -> dict:
    """Compare every base seed against every arm seed and judge the gap."""
    if not base_success or not arm_success:
        raise ValueError("base_success and arm_success must each have at least one seed")
    inner_maps = list(base_success.values()) + list(arm_success.values())
    if any(set(inner.keys()) != set(inner_maps[0].keys()) for inner in inner_maps):
        raise ValueError("layout_id sets differ between seeds")
    pairings = []
    for base_seed, arm_seed in product(sorted(base_success), sorted(arm_success)):
        base_only = sum(1 for layout, ok in base_success[base_seed].items() if ok and not arm_success[arm_seed][layout])
        arm_only = sum(1 for layout, ok in arm_success[arm_seed].items() if ok and not base_success[base_seed][layout])
        p = mcnemar_exact(base_only, arm_only)
        pairings.append({"base_seed": base_seed, "arm_seed": arm_seed,
                         "base_only": base_only, "arm_only": arm_only, "p": p})
    exact_gap = (Fraction(sum(sum(v.values()) for v in arm_success.values()), len(arm_success))
                 - Fraction(sum(sum(v.values()) for v in base_success.values()), len(base_success)))
    gap = float(exact_gap)
    sig_for = sum(1 for p in pairings if p["p"] < 0.05 and p["arm_only"] > p["base_only"])
    sig_against = sum(1 for p in pairings if p["p"] < 0.05 and p["base_only"] > p["arm_only"])
    need = ceil(2 * len(pairings) / 3)
    if exact_gap >= margin and sig_for >= need and sig_against == 0:
        verdict = "better"
    elif -exact_gap >= margin and sig_against >= need and sig_for == 0:
        verdict = "worse"
    else:
        verdict = "no difference shown"
    return {"pairings": pairings, "gap": gap, "significant_for_arm": sig_for,
            "significant_against_arm": sig_against, "need": need, "verdict": verdict}
