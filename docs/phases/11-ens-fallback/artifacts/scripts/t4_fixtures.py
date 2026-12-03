"""t4_fixtures.py: spec §4 real-data fixtures for scripts/phase11_rules.py on phase 10 flights (plan T4 acceptance,
rev 2 A2). Run from the repo root after qwen_run.sh restored runs/. Prints a table; exit 0 iff every fixture
scores as stated, else 1 (stop before T7: the rule is wrong)."""
import copy
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts"))
import phase11_rules as r  # noqa: E402
from phase10_rules import gap_closed  # noqa: E402

R10 = Path("runs/phase10")
failures = []


def load(name):
    with open(R10 / name / "episodes.csv", newline="") as handle:
        return r.flight(csv.DictReader(handle))


def check(label, got, want):
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {label}: {got!r}" + ("" if ok else f" (want {want!r})"))
    if not ok:
        failures.append(label)


AND = {"E-a": load("ens-a-B"), "E-c": load("ens-c-B"), "G-E": load("gru-ens-B")}
GRU = {"E-a": load("gru-B-seed0"), "E-c": load("gru-B-seed1"), "G-E": load("gru-B-seed2")}
TFS = {"E-a": load("tf-small-seed0-B"), "E-c": load("tf-small-seed1-B"), "G-E": load("tf-small-seed2-B")}
for name, want in (("E-a", (125, 17, 8, 4109)), ("E-c", (123, 20, 7, 3497)), ("G-E", (135, 10, 5, 3950))):
    f = AND[name]
    check(f"AND {name} (S, C, T, no_valid)", (f["S"], f["C"], f["T"], f["no_valid"]), want)
check("f0(AND)", r.f0(AND), {"and_timeouts": 20, "testable": True})
check("f1(AND, AND).holds", r.f1(AND, AND)["holds"], False)
check("f1(AND, gru s0/s1/s2).holds", r.f1(AND, GRU)["holds"], True)
f2 = r.f2(AND, GRU)
check("f2(AND, gru) gain, removed, holds", (f2["gain"], f2["removed"], f2["holds"]), (18, 20, True))
for name, want in (("E-a", (17, 18)), ("E-c", (21, 12)), ("G-E", (15, 5))):
    p = f2["pairs"][name]
    check(f"f2(AND, gru) pair {name} (ksel_only, and_only)", (p["ksel_only"], p["and_only"]), want)
ge = f2["pairs"]["G-E"]
check("f2(AND, gru) G-E p < 0.05, and_ahead", (ge["p"] < 0.05, ge["and_ahead"]), (True, False))
check("f2(AND, tf-small s0-2).sum_clause", r.f2(AND, TFS)["sum_clause"], False)

# synthetic McNemar known-bad (spec §4): Ksel = AND with 10 E-a AND successes -> failures and 10 E-c AND
# failures -> successes; timeouts unchanged
bad = copy.deepcopy(AND)
ea_wins = sorted(k for k, v in bad["E-a"]["map"].items() if v)[:10]
ec_fails = sorted(k for k, v in bad["E-c"]["map"].items() if not v)[:10]
assert len(ea_wins) == 10 and len(ec_fails) == 10, "fixture"
for k in ea_wins:
    bad["E-a"]["map"][k] = False
for k in ec_fails:
    bad["E-c"]["map"][k] = True
bad["E-a"]["S"] -= 10
bad["E-c"]["S"] += 10
f2b = r.f2(AND, bad)
check("f2 synthetic McNemar: sum_clause, E-a and_ahead, holds",
      (f2b["sum_clause"], f2b["pairs"]["E-a"]["and_ahead"], f2b["holds"]), (True, True, False))

base = {0: GRU["E-a"]["map"], 1: GRU["E-c"]["map"], 2: GRU["G-E"]["map"]}
check("f3(gru base, E-a AND, E-a AND).targets", r.f3(base, {"E-a": AND["E-a"]["map"]}, {"E-a": AND["E-a"]["map"]})["targets"], ["E-a"])
EB = load("ens-b-B")["map"]
check("f3(gru base, E-a AND, E-a ens-b).holds", r.f3(base, {"E-a": AND["E-a"]["map"]}, {"E-a": EB})["holds"], True)
check("f3(gru base, E-a AND, E-a AND).holds", r.f3(base, {"E-a": AND["E-a"]["map"]}, {"E-a": AND["E-a"]["map"]})["holds"], False)
check("gap_closed(gru maps, {0: ens-b-B map}).closed", gap_closed(base, {0: load("ens-b-B")["map"]})["closed"], True)
rows = lambda good: [{"n_any": "1"}] * good + [{"n_any": "0"}] * (100 - good)
check("f4 synthetic 79/100 holds", r.f4(rows(79), rows(79))["holds"], False)
check("f4 synthetic 80/100 holds", r.f4(rows(80), rows(80))["holds"], True)
print(f"{len(failures)} failures" + (f": {failures}" if failures else ""))
sys.exit(1 if failures else 0)
