"""Phase 10 pre-registered decision rules (spec §4). Success maps: dict seed -> {layout_id: bool}.
A single flight is passed as its own map {layout_id: bool} where named so."""
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_compare import mcnemar_exact  # noqa: E402
from phase08_rules import cross_pairings  # noqa: E402


def gap_successes(base, arm) -> Fraction:
    """mean base successes - mean arm successes, exact (Fraction(total, seeds) each). Positive = arm behind."""
    base_mean = Fraction(sum(sum(m.values()) for m in base.values()), len(base))
    arm_mean = Fraction(sum(sum(m.values()) for m in arm.values()), len(arm))
    return base_mean - arm_mean


def gap_closed(base, arm) -> dict:
    """k = len(arm); r = cross_pairings(base, arm); gap = gap_successes(base, arm);
    assert abs(r["gap"] + float(gap)) < 1e-9  (cross_pairings' gap is arm - base: the sign check);
    returns {"gap": float(gap), "k": k, "pairings": len(r["pairings"]), "against": r["significant_against_arm"],
             "closed": gap <= 8 and against <= k}   (gap compared as a Fraction)."""
    k = len(arm)
    r = cross_pairings(base, arm)
    gap = gap_successes(base, arm)
    assert abs(r["gap"] + float(gap)) < 1e-9
    against = r["significant_against_arm"]
    return {
        "gap": float(gap),
        "k": k,
        "pairings": len(r["pairings"]),
        "against": against,
        "closed": gap <= 8 and against <= k,
    }


def t0(base, tfs) -> dict:
    """{"gap": float, "holds": gap_successes(base, tfs) >= 16}."""
    gap = gap_successes(base, tfs)
    return {"gap": float(gap), "holds": gap >= 16}


def t1(ea, singles) -> dict:
    """ea: one map; singles: {0: map, 1: map, 2: map}. ValueError if any layout set differs.
    mean = Fraction(sum of the three single counts, 3); for s in (0, 1): ea_only = layouts ea True and single False,
    single_only = the reverse, p = mcnemar_exact(ea_only, single_only), win = p < 0.05 and ea_only > single_only.
    returns {"ea": int, "singles_mean": float(mean), "pairs": {0: {"ea_only", "single_only", "p", "win"}, 1: {...}},
             "holds": count(ea) >= mean + 16 and both wins}."""
    if set(singles) != {0, 1, 2}:
        raise ValueError("singles must be exactly seeds {0, 1, 2}")
    ea_set = set(ea)
    for s in (0, 1, 2):
        if set(singles[s]) != ea_set:
            raise ValueError("layout_id sets differ between ea and singles")
    mean = Fraction(sum(sum(m.values()) for m in singles.values()), 3)
    pairs = {}
    for s in (0, 1):
        ea_only = sum(1 for layout, ok in ea.items() if ok and not singles[s][layout])
        single_only = sum(1 for layout, ok in singles[s].items() if ok and not ea[layout])
        p = mcnemar_exact(ea_only, single_only)
        pairs[s] = {
            "ea_only": ea_only,
            "single_only": single_only,
            "p": p,
            "win": p < 0.05 and ea_only > single_only,
        }
    ea_count = sum(ea.values())
    holds = ea_count >= mean + 16 and pairs[0]["win"] and pairs[1]["win"]
    return {
        "ea": ea_count,
        "singles_mean": float(mean),
        "pairs": pairs,
        "holds": holds,
    }


def t2(base, ea, ec) -> dict:
    """{"E-a": gap_closed(base, {0: ea}), "E-c": gap_closed(base, {0: ec}), "holds": both "closed"}."""
    e_a = gap_closed(base, {0: ea})
    e_c = gap_closed(base, {0: ec})
    return {
        "E-a": e_a,
        "E-c": e_c,
        "holds": e_a["closed"] and e_c["closed"],
    }


def t3(ensembles, member_means) -> dict:
    """ensembles: {"E-a": int, "E-b": int, "E-c": int}; member_means: same keys -> Fraction. ValueError unless
    both key sets are exactly {"E-a", "E-b", "E-c"}. ens_range = max - min of ensembles; null_range = max - min of
    member_means (Fraction). returns {"ens_range": float, "null_range": float, "holds": 2 * ens_range <= null_range}."""
    expected = {"E-a", "E-b", "E-c"}
    if set(ensembles) != expected:
        raise ValueError("ensembles keys must be exactly {'E-a', 'E-b', 'E-c'}")
    if set(member_means) != expected:
        raise ValueError("member_means keys must be exactly {'E-a', 'E-b', 'E-c'}")
    ens_range = max(ensembles.values()) - min(ensembles.values())
    null_range = max(member_means.values()) - min(member_means.values())
    return {
        "ens_range": float(ens_range),
        "null_range": float(null_range),
        "holds": 2 * ens_range <= null_range,
    }


def spearman_parts(x, y) -> tuple:
    """Average ranks as Fractions (ties share the mean of their 1-based positions); returns exact
    (num, sxx, syy) = (sum((a - ma) * (b - mb)), sum((a - ma) ** 2), sum((b - mb) ** 2)) as Fractions.
    ValueError if len(x) != len(y) or len(x) < 3."""
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("x and y must have equal length of at least 3")
    n = len(x)

    def ranks(values):
        order = sorted(range(n), key=lambda i: values[i])
        ranks = [None] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg = Fraction(sum(range(i + 1, j + 2)), j - i + 1)
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        return ranks

    rx = ranks(x)
    ry = ranks(y)
    mx = sum(rx, Fraction(0)) / n
    my = sum(ry, Fraction(0)) / n
    num = Fraction(0)
    sxx = Fraction(0)
    syy = Fraction(0)
    for a, b in zip(rx, ry):
        da = a - mx
        db = b - my
        num += da * db
        sxx += da * da
        syy += db * db
    return num, sxx, syy


def spearman(x, y) -> float:
    """float(num) / math.sqrt(float(sxx * syy)) from spearman_parts (reported value only)."""
    import math
    num, sxx, syy = spearman_parts(x, y)
    return float(num) / math.sqrt(float(sxx * syy))


def s_select(screen) -> tuple:
    """screen: {seed: (successes, collisions)}, exactly 6 seeds. Order by (-successes, collisions, seed);
    returns (sorted(first three seeds), sorted(other three))."""
    if len(screen) != 6:
        raise ValueError("screen must have exactly 6 seeds")
    ordered = sorted(screen, key=lambda s: (-screen[s][0], screen[s][1], s))
    return (sorted(ordered[:3]), sorted(ordered[3:]))


def s0(screen_successes) -> dict:
    """screen_successes: {seed: int}. {"span": max - min, "holds": span >= 10}."""
    span = max(screen_successes.values()) - min(screen_successes.values())
    return {"span": span, "holds": span >= 10}


def t4(screen_successes, fresh_successes, s0_holds) -> dict:
    """ValueError unless the two key sets are equal; seeds paired in sorted order.
    RHO = Fraction(29, 35) (exact one-sided 5 % critical value at n = 6, p = 0.029; spec correction pending, see
    ledger M1). holds = rho >= RHO decided exactly: num > 0 and num * num >= RHO * RHO * sxx * syy.
    {"rho": spearman(...), "holds": None if not s0_holds else holds}."""
    if set(screen_successes) != set(fresh_successes):
        raise ValueError("key sets must be equal")
    seeds = sorted(screen_successes)
    if len(seeds) != 6:
        raise ValueError(f"t4 needs exactly 6 seeds, got {len(seeds)}")
    x = [screen_successes[s] for s in seeds]
    y = [fresh_successes[s] for s in seeds]
    num, sxx, syy = spearman_parts(x, y)
    rho = None if sxx * syy == 0 else spearman(x, y)      # undefined when either vector is all-equal
    if not s0_holds:
        return {"rho": rho, "holds": None}
    if rho is None:
        return {"rho": None, "holds": False}
    RHO = Fraction(29, 35)
    holds = num > 0 and num * num >= RHO * RHO * sxx * syy
    return {"rho": rho, "holds": holds}


def t5(base, sel, rest) -> dict:
    """sel, rest: {seed: map}, three seeds each. {"closed": gap_closed(base, sel),
    "sel_mean": float, "rest_mean": float, "holds": closed["closed"] and Fraction(sel mean) >= Fraction(rest mean) + 16}."""
    if len(sel) != 3 or len(rest) != 3 or set(sel) & set(rest):
        raise ValueError("t5 needs 3 seeds each for sel and rest, disjoint")
    layouts = set(next(iter(sel.values())))
    if any(set(m) != layouts for m in rest.values()):
        raise ValueError("layout_id sets differ between sel and rest")
    closed = gap_closed(base, sel)
    sel_mean = Fraction(sum(sum(m.values()) for m in sel.values()), len(sel))
    rest_mean = Fraction(sum(sum(m.values()) for m in rest.values()), len(rest))
    return {
        "closed": closed,
        "sel_mean": float(sel_mean),
        "rest_mean": float(rest_mean),
        "holds": closed["closed"] and sel_mean >= rest_mean + 16,
    }


def compound(t0, gate, parts) -> str:
    """"not testable" if not t0 or not gate; else ValueError if any part is None; "true" if all parts True; else "false"."""
    if not t0 or not gate:
        return "not testable"
    if any(p is None for p in parts):
        raise ValueError("a part is None")
    if any(not isinstance(p, bool) for p in parts):
        raise ValueError("every part must be a bool")
    return "true" if all(p is True for p in parts) else "false"
