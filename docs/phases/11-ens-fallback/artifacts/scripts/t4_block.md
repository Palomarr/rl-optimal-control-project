# Task: phase 11 T4 — create `scripts/phase11_rules.py`

Create exactly ONE new file: `scripts/phase11_rules.py`, with exactly the content below (byte for byte: same
text, same indentation, same comments, same docstrings; LF line endings; one trailing newline). Do not create,
edit or delete any other file. Do not touch `tests/`, `docs/`, `dreamnav/`, other files in `scripts/`, `data/`,
`runs/`, `.claude/`. Do not install anything. Do not run pytest on other test files.

## Interfaces (the specification)
```text
flight(rows) -> {"S","C","T","no_valid","map"}       episodes.csv DictReader rows; "True"/"False" only; duplicate layout -> ValueError
f0(and_arm) -> {"and_timeouts", "testable": T >= 8}
f1(and_arm, ksel_arm) -> {..., "sum_timeouts": 4*ksel_T <= and_T, "each_timeouts": every ksel T <= 2,
                          "sum_no_valid": 4*ksel_nv <= and_nv, "holds"}
paired(and_flight, ksel_flight) -> {"ksel_only","and_only","p","and_ahead": p < .05 and and_only > ksel_only}
f2(and_arm, ksel_arm) -> {"gain","removed","sum_clause": 2*gain >= removed,"pairs","holds"}
f3(base, and_maps, ksel_maps) -> {"and","ksel","targets","holds"}   (phase10_rules.gap_closed; holds None = not testable)
nonempty_fraction(rows) -> Fraction | None ; f4(ea_rows, ge_rows) -> {"ea","ge","holds": both >= 4/5}
d0b(ea_rows) -> {"ea","passes": >= 1/2} ; k_select(k2_arm, k1_arm) -> 1 | 2 ; f6_read(and_arm, fb_arm, ksel_arm=None)
```
Arms are `{name: flight}` with identical name sets (else ValueError). Compounds reuse
`phase10_rules.compound` (no new compound function).

## The file content (write exactly this)
```python
"""Phase 11 pre-registered decision rules (spec §4 and Decisions 2026-12-02). A flight is the dict built by
flight(): {"S": int, "C": int, "T": int, "no_valid": int, "map": {layout_id: bool}}. Arms are dicts
name -> flight with the same names (e.g. "E-a", "E-c", "G-E")."""
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_compare import mcnemar_exact  # noqa: E402
from phase10_rules import gap_closed  # noqa: E402


def flight(rows) -> dict:
    """rows = csv.DictReader rows of one episodes.csv (strings). success/collision/timeout are "True"/"False";
    any other value -> ValueError. no_valid = sum of int(fallbacks_no_valid). Duplicate layout_id -> ValueError."""
    def flag(value):
        if value not in ("True", "False"):
            raise ValueError(f"not a bool: {value!r}")
        return value == "True"
    out = {"S": 0, "C": 0, "T": 0, "no_valid": 0, "map": {}}
    for row in rows:
        layout = int(row["layout_id"])
        if layout in out["map"]:
            raise ValueError(f"duplicate layout {layout}")
        success, collision, timeout = flag(row["success"]), flag(row["collision"]), flag(row["timeout"])
        out["S"] += success
        out["C"] += collision
        out["T"] += timeout
        out["no_valid"] += int(row["fallbacks_no_valid"])
        out["map"][layout] = success
    return out


def _names(*arms):
    """The shared sorted name list; ValueError if the arms' name sets differ or are empty."""
    names = sorted(arms[0])
    if not names or any(sorted(arm) != names for arm in arms):
        raise ValueError("arms must name the same flights")
    return names


def _total(arm, key):
    return sum(f[key] for f in arm.values())


def f0(and_arm) -> dict:
    total = _total(and_arm, "T")
    return {"and_timeouts": total, "testable": total >= 8}


def f1(and_arm, ksel_arm) -> dict:
    _names(and_arm, ksel_arm)
    and_t, ksel_t = _total(and_arm, "T"), _total(ksel_arm, "T")
    and_nv, ksel_nv = _total(and_arm, "no_valid"), _total(ksel_arm, "no_valid")
    sum_t = 4 * ksel_t <= and_t
    each_t = all(f["T"] <= 2 for f in ksel_arm.values())
    sum_nv = 4 * ksel_nv <= and_nv
    return {"and_timeouts": and_t, "ksel_timeouts": ksel_t, "and_no_valid": and_nv, "ksel_no_valid": ksel_nv,
            "sum_timeouts": sum_t, "each_timeouts": each_t, "sum_no_valid": sum_nv,
            "holds": sum_t and each_t and sum_nv}


def paired(and_flight, ksel_flight) -> dict:
    """McNemar on the shared layouts; ValueError if the layout sets differ. b = ksel-only successes,
    c = and-only successes; and_ahead = p < 0.05 and c > b."""
    if sorted(and_flight["map"]) != sorted(ksel_flight["map"]):
        raise ValueError("flights must share their layouts")
    b = sum(ksel_flight["map"][k] and not and_flight["map"][k] for k in and_flight["map"])
    c = sum(and_flight["map"][k] and not ksel_flight["map"][k] for k in and_flight["map"])
    p = mcnemar_exact(b, c)
    return {"ksel_only": b, "and_only": c, "p": p, "and_ahead": p < 0.05 and c > b}


def f2(and_arm, ksel_arm) -> dict:
    names = _names(and_arm, ksel_arm)
    gain = _total(ksel_arm, "S") - _total(and_arm, "S")
    removed = _total(and_arm, "T") - _total(ksel_arm, "T")
    sum_clause = 2 * gain >= removed
    pairs = {name: paired(and_arm[name], ksel_arm[name]) for name in names}
    none_ahead = not any(p["and_ahead"] for p in pairs.values())
    return {"gain": gain, "removed": removed, "sum_clause": sum_clause, "pairs": pairs,
            "holds": sum_clause and none_ahead}


def f3(base, and_maps, ksel_maps) -> dict:
    """base = {seed: map} (gru-B s0-2); and_maps/ksel_maps = {name: map} for E-a and E-c.
    target = names whose AND flight is not gap_closed; holds None (not testable) when no target,
    else every target's Ksel flight is gap_closed."""
    names = _names(and_maps, ksel_maps)
    and_closed = {name: gap_closed(base, {0: and_maps[name]}) for name in names}
    ksel_closed = {name: gap_closed(base, {0: ksel_maps[name]}) for name in names}
    targets = [name for name in names if not and_closed[name]["closed"]]
    holds = None if not targets else all(ksel_closed[name]["closed"] for name in targets)
    return {"and": and_closed, "ksel": ksel_closed, "targets": targets, "holds": holds}


def nonempty_fraction(rows):
    """Fraction of validity.csv rows with int(n_any) >= 1; None when there are no rows."""
    rows = list(rows)
    if not rows:
        return None
    return Fraction(sum(int(row["n_any"]) >= 1 for row in rows), len(rows))


def f4(ea_rows, ge_rows) -> dict:
    ea, ge = nonempty_fraction(ea_rows), nonempty_fraction(ge_rows)
    if ea is None or ge is None:
        raise ValueError("F4 needs validity rows for E-a and G-E")
    return {"ea": ea, "ge": ge, "holds": ea >= Fraction(4, 5) and ge >= Fraction(4, 5)}


def d0b(ea_rows) -> dict:
    ea = nonempty_fraction(ea_rows)
    if ea is None:
        raise ValueError("D0b needs validity rows for E-a")
    return {"ea": ea, "passes": ea >= Fraction(1, 2)}


def k_select(k2_arm, k1_arm) -> int:
    """Higher summed successes; tie -> fewer summed collisions; tie -> 2."""
    _names(k2_arm, k1_arm)
    s2, s1 = _total(k2_arm, "S"), _total(k1_arm, "S")
    if s1 != s2:
        return 1 if s1 > s2 else 2
    return 1 if _total(k1_arm, "C") < _total(k2_arm, "C") else 2


def f6_read(and_arm, fb_arm, ksel_arm=None) -> dict:
    """Descriptive comparator read (spent span, E-a + E-c). ksel_arm None (K0 dropped) -> read "fb only"."""
    _names(and_arm, fb_arm)
    removed_fb = _total(and_arm, "T") - _total(fb_arm, "T")
    if ksel_arm is None:
        return {"removed_k": None, "removed_fb": removed_fb, "read": "fb only"}
    _names(and_arm, ksel_arm)
    removed_k = _total(and_arm, "T") - _total(ksel_arm, "T")
    if removed_k <= 0:
        read = "inconclusive"
    elif removed_fb >= removed_k:
        read = "movement suffices"
    elif 2 * removed_fb <= removed_k:
        read = "favours aggregation"
    else:
        read = "inconclusive"
    return {"removed_k": removed_k, "removed_fb": removed_fb, "read": read}
```


## Acceptance (self-check before you finish; paste the output)
1. `git status --porcelain` shows only `?? scripts/phase11_rules.py` (plus nothing else).
2. If `pytest` is available: `python3 -m pytest -q tests/test_phase11_rules.py -p no:cacheprovider` — paste the last line (needs only the
   standard library and pytest; `scripts/nav_compare.py` and `scripts/phase10_rules.py` already exist).
3. `python3 -c "import ast; ast.parse(open('scripts/phase11_rules.py').read())"` exits 0.
