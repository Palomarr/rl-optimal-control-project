"""T11 step 1: score phase 11 (spec §4 + Decisions, predictions.md Part 20) from the T10 fresh flights on 1410000-1410149.

F0-F3 via phase11_rules on the fresh flights (AND / Ksel per ensemble E-a, E-c, G-E; gru-B s0-2 base); F4 via phase11_rules.f4
on the D0 validity.csv (spent span; must equal artifacts/d0.json); F5 descriptive; F6 via phase11_rules.f6_read on the spent
span (AND = phase 10 ens-{a,c}-B, FB = k0 ens-{a,c}-FB, ksel_arm = k0 ens-{a,c}-K<Ksel>) plus the FB-vs-AND McNemar per
ensemble; compounds via phase10_rules.compound (F3 None -> "not testable", never passed into compound). Rules are
phase11_rules.py unchanged; this script only wires flights into them.
Usage (repo root, PYTHONPATH=.): score11.py [--selftest] [--out DIR]. Writes <DIR>/score.json (default
docs/phases/11-ens-fallback/artifacts). Refuses (exit 6, nothing written) unless PRED is an ancestor of HEAD
(P11_KGB=1 P11_FAKE_PRED=<sha> replaces PRED, stricter only: an ancestor fake is refused); a data check failure exits 4
before writing. --selftest runs spec §4's pre-registered fixtures on real phase 10 data (needs no PRED)."""
import copy
import csv
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, "scripts")
import phase10_rules  # noqa: E402
import phase11_rules as rules  # noqa: E402
from phase08_rules import cross_pairings  # noqa: E402

PRED = "3cc2a0c7d49d945257b7ee94fc9282a354dd631d"
FIRST = 1410000
N = 150
LAYOUTS = set(range(FIRST, FIRST + N))
R10, R11 = Path("runs/phase10"), Path("runs/phase11")
ART = Path("docs/phases/11-ens-fallback/artifacts")
S = Path("/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11")
SKIP = S / "skip.txt"
ENS = ("E-a", "E-c", "G-E")
GRU = [f"gru-B-seed{s}" for s in range(3)]
AND = {"E-a": "ens-a-AND", "E-c": "ens-c-AND", "G-E": "gru-ens-AND"}
KSEL = {"E-a": "ens-a-KSEL", "E-c": "ens-c-KSEL", "G-E": "gru-ens-KSEL"}
NAMES = GRU + [n for e in ENS for n in (AND[e], KSEL[e])]
DROPPABLE = {AND["G-E"], KSEL["G-E"]}
NT = "not testable"
F6_CAVEAT = ("comparator = best plain member-mean candidate, plausibility ignored (Q5 rev 3): 'movement suffices' means "
             "flying the best finite candidate regardless of plausibility removes at least as many timeouts as the quorum; "
             "FB's pool overlaps K1's (ranked by all members' mean); best_mean_picks counts flown picks, quorum_rescues found "
             "ones (not compared directly); best_mean = the returned action, = flown only because every phase 11 flight is "
             "mpc+subgoal; hovered picks <= fallbacks_risk FB - AND (T3 review). Not inert: T8 step 5 found AND-lock "
             "courses with >= 1 pick E-a 5/8, E-c 6/6.")


# ---------- pure wiring (selftested) ----------

def verdict(holds):
    return NT if holds is None else ("held" if holds is True else "failed")


def lock_read(and_f, ksel_f):
    """Outcomes under Ksel on the AND flight's timeout (lock) courses."""
    locks = sorted(k for k, o in and_f["outcome"].items() if o == "T")
    got = [ksel_f["outcome"][k] for k in locks]
    return {"and_lock_courses": len(locks), "ksel_S": got.count("S"), "ksel_C": got.count("C"), "ksel_T": got.count("T")}


def score(data, f4_rows, spent):
    """data: fresh name -> flight (phase11_rules.flight + "outcome", "extra"), G-E pair may be None (dropped);
    f4_rows: (E-a validity rows, G-E validity rows) from D0; spent: {"d0a": bool, "d0b": bool, "and": arm, "fb": arm,
    "ksel": arm or None} (E-a, E-c)."""
    flown = [e for e in ENS if data[AND[e]] is not None]
    and_arm = {e: data[AND[e]] for e in flown}
    ksel_arm = {e: data[KSEL[e]] for e in flown}
    base = {s: data[GRU[s]]["map"] for s in range(3)}
    res = {"flown": flown}
    f0 = rules.f0(and_arm)
    testable = f0["testable"] and spent["d0b"]
    res["F0"] = {**f0, "verdict": "testable" if f0["testable"] else NT}
    f1 = rules.f1(and_arm, ksel_arm)
    res["F1"] = {**f1, "per_flight_ksel_timeouts": {e: ksel_arm[e]["T"] for e in flown},
                 "verdict": verdict(f1["holds"]) if testable else NT}
    f2 = rules.f2(and_arm, ksel_arm)
    res["F2"] = {**f2, "verdict": verdict(f2["holds"]) if testable else NT}
    f3 = rules.f3(base, {e: and_arm[e]["map"] for e in ("E-a", "E-c")}, {e: ksel_arm[e]["map"] for e in ("E-a", "E-c")})
    res["F3"] = {**f3, "verdict": verdict(f3["holds"]) if testable else NT}
    f4 = rules.f4(*f4_rows)
    res["F4"] = {**f4, "verdict": verdict(f4["holds"])}
    res["compound"] = {
        "AND aggregation causes the locks": phase10_rules.compound(True, spent["d0a"], [f4["holds"]]),
        "relaxing aggregation removes the locks at no collision cost":
            phase10_rules.compound(f0["testable"], spent["d0b"], [f1["holds"], f2["holds"]]),
        "...and closes the gap": NT if f3["holds"] is None else
            phase10_rules.compound(f0["testable"], spent["d0b"], [f1["holds"], f2["holds"], f3["holds"]]),
    }
    f5 = {}
    for e in flown:
        a, k = and_arm[e], ksel_arm[e]
        found = k["extra"]["quorum_rescues"]
        f5[e] = {"AND S/C/T": (a["S"], a["C"], a["T"]), "Ksel S/C/T": (k["S"], k["C"], k["T"]),
                 "fallbacks_risk AND, Ksel, Ksel-AND": (a["extra"]["fallbacks_risk"], k["extra"]["fallbacks_risk"],
                                                        k["extra"]["fallbacks_risk"] - a["extra"]["fallbacks_risk"]),
                 "fallbacks_no_valid AND, Ksel": (a["no_valid"], k["no_valid"]),
                 "quorum_rescues": found,
                 "rescue_rate": None if found + k["no_valid"] == 0 else Fraction(found, found + k["no_valid"]),
                 "locks": lock_read(a, k)}
    if "G-E" in flown:
        cp = cross_pairings(base, {0: ksel_arm["G-E"]["map"]})
        f5["G-E Ksel vs gru-B (cross_pairings)"] = {
            "gap_gru_minus_arm": -cp["gap"], "significant_against_arm": cp["significant_against_arm"],
            "pairings": [(p["base_seed"], p["base_only"], p["arm_only"], round(p["p"], 5)) for p in cp["pairings"]]}
    else:
        f5["G-E Ksel vs gru-B (cross_pairings)"] = {"verdict": "not flown"}
    f5["gru-B S/C/T"] = [(data[g]["S"], data[g]["C"], data[g]["T"]) for g in GRU]
    res["F5"] = f5
    f6 = rules.f6_read(spent["and"], spent["fb"], spent["ksel"])
    f6["fb_vs_and"] = {e: {**rules.paired(spent["and"][e], spent["fb"][e]),
                           "FB S/C/T": (spent["fb"][e]["S"], spent["fb"][e]["C"], spent["fb"][e]["T"]),
                           "fallbacks_no_valid": spent["fb"][e]["no_valid"],
                           "fallbacks_risk": spent["fb"][e]["extra"]["fallbacks_risk"],
                           "best_mean_picks": spent["fb"][e]["extra"]["best_mean_picks"]} for e in ("E-a", "E-c")}
    f6["caveat"] = F6_CAVEAT
    res["F6"] = f6
    return res


# ---------- data ----------

class CheckFailed(Exception):
    pass


EXTRA = ("fallbacks_risk", "fallbacks_non_finite", "quorum_rescues", "best_mean_picks")


def flight_of(rows):
    """phase11_rules.flight plus per-layout outcome ("S"/"C"/"T") and EXTRA column sums (None when the column is absent)."""
    rows = list(rows)
    f = rules.flight(rows)
    f["outcome"] = {int(r["layout_id"]): "S" if r["success"] == "True" else "C" if r["collision"] == "True" else "T"
                    for r in rows}
    f["extra"] = {k: sum(int(r[k]) for r in rows) if k in rows[0] else None for k in EXTRA}
    return f


def read(d):
    with open(d / "episodes.csv", newline="") as handle:
        return flight_of(csv.DictReader(handle))


def validity(d):
    with open(d / "validity.csv", newline="") as handle:
        return list(csv.DictReader(handle))


# ---------- selftest (spec §4 fixtures, real phase 10 data; stand-in pairing s0->E-a, s1->E-c, s2->G-E) ----------

def selftest():
    ok = []

    def check(label, got, want):
        ok.append((label, got == want))
        print(f"{'ok  ' if got == want else 'FAIL'} {label}: {got!r}" + ("" if got == want else f" (want {want!r})"))

    p10 = {n: read(R10 / n) for n in ("ens-a-B", "ens-b-B", "ens-c-B", "gru-ens-B", "gru-B-seed0", "gru-B-seed1",
                                      "gru-B-seed2", "tf-small-seed0-B", "tf-small-seed1-B", "tf-small-seed2-B")}
    gru = {"E-a": "gru-B-seed0", "E-c": "gru-B-seed1", "G-E": "gru-B-seed2"}
    tfs = {"E-a": "tf-small-seed0-B", "E-c": "tf-small-seed1-B", "G-E": "tf-small-seed2-B"}
    and10 = {"E-a": "ens-a-B", "E-c": "ens-c-B", "G-E": "gru-ens-B"}
    rows = lambda good: [{"n_any": "1"}] * good + [{"n_any": "0"}] * (100 - good)  # noqa: E731

    def spent_arm(t=None):
        arm = {e: copy.deepcopy(p10[and10[e]]) for e in ("E-a", "E-c")}
        if t is not None:
            arm["E-a"]["T"], arm["E-c"]["T"] = t, 0
        return arm

    def run(ksel, and_=None, f4=(80, 80), spent=None, **over):
        data = {g: p10[g] for g in GRU}
        for e in ENS:
            data[AND[e]] = copy.deepcopy(p10[(and_ or and10)[e]])
            data[KSEL[e]] = copy.deepcopy(p10[ksel[e]])
            data[KSEL[e]]["extra"]["quorum_rescues"] = 0
        for name, fn in over.items():
            fn(data)
        sp = spent or {"d0a": True, "d0b": True, "and": spent_arm(), "fb": spent_arm(), "ksel": spent_arm()}
        for arm in ("fb",):
            for f in sp[arm].values():
                f["extra"]["best_mean_picks"] = f["extra"]["best_mean_picks"] or 0
        return score(data, (rows(f4[0]), rows(f4[1])), sp)

    good = run(gru)
    check("F0 AND (20) testable", (good["F0"]["and_timeouts"], good["F0"]["verdict"]), (20, "testable"))
    check("F1 gru stand-in vs AND", good["F1"]["verdict"], "held")
    check("F2 gru stand-in: gain, removed, verdict", (good["F2"]["gain"], good["F2"]["removed"], good["F2"]["verdict"]),
          (18, 20, "held"))
    check("F2 pairs (ksel_only, and_only)", {e: (p["ksel_only"], p["and_only"]) for e, p in good["F2"]["pairs"].items()},
          {"E-a": (17, 18), "E-c": (21, 12), "G-E": (15, 5)})
    check("F2 G-E p < 0.05 with stand-in ahead, and_ahead", (good["F2"]["pairs"]["G-E"]["p"] < 0.05,
                                                             good["F2"]["pairs"]["G-E"]["and_ahead"]), (True, False))
    check("F1 AND vs itself", run(and10)["F1"]["verdict"], "failed")

    def two_each(data):  # Ksel timeouts 2/2/2: 4*6 > 20 (fails at 1/4), 3*6 <= 20 (would pass at 1/3)
        for e in ENS:
            data[KSEL[e]]["T"] = 2
    b1 = run(gru, b=two_each)
    check("F1 boundary 6 vs 20: sum_timeouts, each_timeouts", (b1["F1"]["sum_timeouts"], b1["F1"]["each_timeouts"]),
          (False, True))
    check("F2 tf-small s0-2 vs AND: sum_clause", run(tfs)["F2"]["sum_clause"], False)

    def mcnemar_bad(data):  # Ksel = AND with 10 E-a successes -> failures and 10 E-c failures -> successes
        for e in ENS:
            data[KSEL[e]] = copy.deepcopy(data[AND[e]])
            data[KSEL[e]]["extra"]["quorum_rescues"] = 0
        ea, ec = data[KSEL["E-a"]], data[KSEL["E-c"]]
        for k in sorted(k for k, v in ea["map"].items() if v)[:10]:
            ea["map"][k] = False
        for k in sorted(k for k, v in ec["map"].items() if not v)[:10]:
            ec["map"][k] = True
        ea["S"] -= 10
        ec["S"] += 10
    bm = run(gru, m=mcnemar_bad)
    check("F2 synthetic McNemar: sum_clause, E-a and_ahead, verdict",
          (bm["F2"]["sum_clause"], bm["F2"]["pairs"]["E-a"]["and_ahead"], bm["F2"]["verdict"]), (True, True, "failed"))

    def seven(data):  # AND timeouts 7/0/0
        for e, t in zip(ENS, (7, 0, 0)):
            data[AND[e]]["T"] = t
    s7 = run(gru, s=seven)
    check("F0 fixture with 7: F0, F1, F2, F3, compound", (s7["F0"]["verdict"], s7["F1"]["verdict"], s7["F2"]["verdict"],
          s7["F3"]["verdict"], s7["compound"]["relaxing aggregation removes the locks at no collision cost"]), (NT,) * 5)
    # F3: E-a (gap 8.7) not closed, E-b closed; Ksel E-a = ens-b-B (closed), Ksel E-c = ens-c-B (not closed) -> failed.
    f3k = dict(gru, **{"E-a": "ens-b-B", "E-c": "ens-c-B"})
    r3 = run(f3k)
    check("F3 AND E-a not closed (gap)", (r3["F3"]["and"]["E-a"]["closed"], round(r3["F3"]["and"]["E-a"]["gap"], 1)),
          (False, 8.7))
    check("F3 Ksel E-a = E-b closed, Ksel E-c = E-c not closed -> failed",
          (r3["F3"]["ksel"]["E-a"]["closed"], r3["F3"]["ksel"]["E-c"]["closed"], r3["F3"]["verdict"]), (True, False, "failed"))
    check("F3 both Ksel = E-b -> held", run(dict(gru, **{"E-a": "ens-b-B", "E-c": "ens-b-B"}))["F3"]["verdict"], "held")
    nt3 = run(gru, and_=dict(and10, **{"E-a": "ens-b-B", "E-c": "ens-b-B"}))
    check("F3 both AND closed -> not testable, compound 3", (nt3["F3"]["verdict"], nt3["compound"]["...and closes the gap"]),
          (NT, NT))
    check("F4 79/100 failed, compound 1 false", (run(gru, f4=(79, 79))["F4"]["verdict"],
          run(gru, f4=(79, 79))["compound"]["AND aggregation causes the locks"]), ("failed", "false"))
    check("F4 80/100 held, compound 1 true", (good["F4"]["verdict"], good["compound"]["AND aggregation causes the locks"]),
          ("held", "true"))
    # F6 synthetic triples (spent AND E-a T=10, E-c T=0): (removed_k, removed_fb) -> label
    for (k_t, fb_t), want in (((10, 5), "inconclusive"), ((4, 3), "movement suffices"),
                              ((4, 7), "favours aggregation"), ((4, 6), "inconclusive")):
        sp = {"d0a": True, "d0b": True, "and": spent_arm(10), "fb": spent_arm(fb_t), "ksel": spent_arm(k_t)}
        check(f"F6 AND 10, Ksel {k_t}, FB {fb_t}", run(gru, spent=sp)["F6"]["read"], want)
    sp = {"d0a": True, "d0b": True, "and": spent_arm(10), "fb": spent_arm(4), "ksel": None}
    check("F6 K0 dropped -> fb only", run(gru, spent=sp)["F6"]["read"], "fb only")
    check("G-E dropped -> F5 not flown, F1 over E-a/E-c",
          (lambda r: (r["F5"]["G-E Ksel vs gru-B (cross_pairings)"], r["F1"]["and_timeouts"]))(
              run(gru, g=lambda d: d.update({AND["G-E"]: None, KSEL["G-E"]: None}))), ({"verdict": "not flown"}, 15))
    bad = [name for name, passed in ok if not passed]
    print(f"selftest {len(ok) - len(bad)}/{len(ok)} passed" + (f"; FAIL {bad}" if bad else ""))
    return 1 if bad else 0


# ---------- main ----------

def ancestor(sha):
    return subprocess.run(["git", "merge-base", "--is-ancestor", sha, "HEAD"], capture_output=True).returncode == 0


def refuse(why, code):
    print(f"score11: {why}; refusing", file=sys.stderr)
    sys.exit(code)


def load(name):
    d = R11 / name
    if not (d / "summary.json").is_file() or not (d / "episodes.csv").is_file():
        raise CheckFailed(f"{d}: missing summary.json or episodes.csv")
    if json.loads((d / "summary.json").read_text())["layout_seed_start"] != FIRST:
        raise CheckFailed(f"{d}: layout_seed_start != {FIRST}")
    try:
        f = read(d)
    except ValueError as e:
        raise CheckFailed(f"{d}: {e}")
    if set(f["map"]) != LAYOUTS:
        raise CheckFailed(f"{d}: layouts not {FIRST}..{FIRST + N - 1}")
    if (f["extra"]["quorum_rescues"] is None) != (name not in KSEL.values()):
        raise CheckFailed(f"{d}: quorum_rescues column present iff a Ksel flight")
    return f


def main(argv):
    out_dir = ART
    if argv[:1] == ["--out"] and len(argv) == 2:
        out_dir = Path(argv[1])
    elif argv:
        refuse("usage: score11.py [--selftest] [--out DIR]", 2)
    pred = PRED
    if os.environ.get("P11_KGB") == "1" and os.environ.get("P11_FAKE_PRED"):
        if ancestor(os.environ["P11_FAKE_PRED"]):
            refuse("fake PRED is an ancestor of HEAD", 6)
        pred = os.environ["P11_FAKE_PRED"]
    if not ancestor(pred):
        refuse("predictions not committed", 6)
    skipped = set(SKIP.read_text().split()) if SKIP.exists() else set()
    try:
        if skipped & set(NAMES) not in (set(), DROPPABLE):
            raise CheckFailed(f"skip.txt may drop only the pair {sorted(DROPPABLE)}: {sorted(skipped & set(NAMES))}")
        data = {n: (None if n in skipped else load(n)) for n in NAMES}
        ks = subprocess.run([sys.executable, str(S / "ksel.py")], capture_output=True, text=True)
        if ks.returncode != 0:
            raise CheckFailed(f"ksel.py exit {ks.returncode}: {ks.stderr.strip()}")
        ksel = int(ks.stdout.strip())
        for e in ("E-a", "E-c", "G-E"):
            n = KSEL[e]
            if data[n] is not None and json.loads((R11 / n / "summary.json").read_text())["mpc_config"]["valid_quorum"] != ksel:
                raise CheckFailed(f"{n}: valid_quorum != Ksel {ksel}")
        d0 = json.loads((ART / "d0.json").read_text())
        f4_rows = (validity(R11 / "d0" / "ens-a-D0"), validity(R11 / "d0" / "gru-ens-D0"))
        f4 = rules.f4(*f4_rows)
        if (str(f4["ea"]), str(f4["ge"]), f4["holds"]) != (d0["f4"]["ea"]["frac"], d0["f4"]["ge"]["frac"], d0["f4"]["holds"]):
            raise CheckFailed("F4 recomputed from validity.csv differs from artifacts/d0.json")
        d0a = all(subprocess.run([sys.executable, str(S / "d0a_check.py"), str(R11 / "d0" / new), str(R10 / ref)],
                                 capture_output=True).returncode == 0
                  for new, ref in (("ens-a-D0", "ens-a-B"), ("ens-c-D0", "ens-c-B"), ("gru-ens-D0", "gru-ens-B")))
        spent = {"d0a": d0a, "d0b": d0["d0b"]["passes"],
                 "and": {e: read(R10 / n) for e, n in (("E-a", "ens-a-B"), ("E-c", "ens-c-B"))},
                 "fb": {e: read(R11 / "k0" / n) for e, n in (("E-a", "ens-a-FB"), ("E-c", "ens-c-FB"))},
                 "ksel": {e: read(R11 / "k0" / f"{n}-K{ksel}") for e, n in (("E-a", "ens-a"), ("E-c", "ens-c"))}}
    except CheckFailed as e:
        print("CHECK FAILED:", e)
        return 4
    res = score(data, f4_rows, spent)
    out = {"pred": PRED, "span": [FIRST, FIRST + N - 1], "ksel": ksel, "d0a": d0a, "d0b": d0["d0b"],
           "skipped": sorted(skipped & set(NAMES)),
           "counts": {n: None if f is None else {"S": f["S"], "C": f["C"], "T": f["T"], "no_valid": f["no_valid"],
                                                 **f["extra"]} for n, f in data.items()},
           "results": res}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "score.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    for n, c in out["counts"].items():
        print(f"{n:14s} " + ("not flown" if c is None else
                             f"S/C/T {c['S']}/{c['C']}/{c['T']} no_valid {c['no_valid']} risk {c['fallbacks_risk']} "
                             f"rescues {c['quorum_rescues']}"))
    for k in ("F0", "F1", "F2", "F3", "F4"):
        print(k, res[k]["verdict"], {x: v for x, v in res[k].items() if x not in ("verdict", "pairs", "and", "ksel")})
    print("F2 pairs", {e: (p["ksel_only"], p["and_only"], round(p["p"], 5), p["and_ahead"]) for e, p in res["F2"]["pairs"].items()})
    print("F3 and/ksel", {e: (res["F3"]["and"][e]["gap"], res["F3"]["and"][e]["closed"], res["F3"]["ksel"][e]["gap"],
                              res["F3"]["ksel"][e]["closed"]) for e in res["F3"]["and"]})
    print("compound", res["compound"])
    print("F5", json.dumps(res["F5"], default=str))
    print("F6", json.dumps({k: v for k, v in res["F6"].items() if k != "caveat"}, default=str))
    print("wrote", out_dir / "score.json")
    return 0


if __name__ == "__main__":
    sys.exit(selftest() if sys.argv[1:] == ["--selftest"] else main(sys.argv[1:]))
