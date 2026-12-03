"""T10 step 1: score phase 10 (spec §4, predictions.md Part 19) from the T9 flights on 1400000-1400149.

T0 t0(gru-B s0-2, tf-small s0-5); T1 t1(ens-a, {s0, s1, s2}); T2 t2(gru, ens-a, ens-c) ("not testable" if T0
fails); T3 t3({E-a, E-b, E-c}, member means s0-2 / s3-5 / s6-8 as Fractions); T4 t4(screen s6-11, fresh s6-11, S0);
T5 t5(gru, S-sel, S-rest) ("not testable" if T0 or S0 fails); T6 descriptive (cross_pairings(gru, {0: G-E}),
gap_closed(gru, {0: E-b}), arm E vs G-E gap, s6-11 vs s0-5 successes, per-flight columns); compounds via
phase10_rules.compound. Every E result carries E0's label (artifacts/bench-e0.json). Rules are phase10_rules.py
unchanged; this script only wires flights into them. Timeouts = rows neither success nor collision.
Usage (repo root): score10.py [--selftest] [--out DIR]. Writes <DIR>/score.json (default
docs/phases/10-tf-gap/artifacts). Refuses (exit 6, nothing written) unless PRED is an ancestor of HEAD
(P10_FAKE_PRED replaces PRED only when P10_KGB=1); a data check failure exits 4 before writing."""
import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, "scripts")
from nav_compare import parse_bool  # noqa: E402
from phase08_rules import cross_pairings  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase10_rules", Path("scripts/phase10_rules.py"))
rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rules)

PRED = "13f7ad56799dd0a04f10542af2eede56dec73689"
FIRST = 1400000
N = 150
LAYOUTS = set(range(FIRST, FIRST + N))
R10 = Path("runs/phase10")
ART = Path("docs/phases/10-tf-gap/artifacts")
SKIP = Path("/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/skip.txt")
GRU = [f"gru-B-seed{s}" for s in range(3)]
TFS = {s: f"tf-small-seed{s}-B" for s in range(12)}
ENS = {"E-a": "ens-a-B", "E-b": "ens-b-B", "E-c": "ens-c-B"}
MEMBERS = {"E-a": (0, 1, 2), "E-b": (3, 4, 5), "E-c": (6, 7, 8)}
GE = "gru-ens-B"
NAMES = list(ENS.values()) + GRU + list(TFS.values()) + [GE]
NT = "not testable"


# ---------- pure wiring (selftested) ----------

def pairings(base, arm):
    """Descriptive: (base seed, arm seed, base-only, arm-only, exact McNemar p) per cross pairing."""
    return [(p["base_seed"], p["arm_seed"], p["base_only"], p["arm_only"], round(p["p"], 5))
            for p in cross_pairings(base, arm)["pairings"]]


def verdict(holds):
    return NT if holds is None else ("held" if holds is True else "failed")


def score(data, screen, e0_label):
    """data: name -> {"succ": {layout: bool}, "counts": {...}} (GE may be None = not flown);
    screen: {"successes": {seed: int}, "s0_holds": bool, "s_sel": [..], "s_rest": [..]}."""
    gru = {s: data[GRU[s]]["succ"] for s in range(3)}
    tf = {s: data[TFS[s]]["succ"] for s in range(12)}
    ens = {e: data[n]["succ"] for e, n in ENS.items()}
    res = {}
    t0 = rules.t0(gru, {s: tf[s] for s in range(6)})
    res["T0"] = {**t0, "verdict": verdict(t0["holds"])}
    t1 = rules.t1(ens["E-a"], {s: tf[s] for s in (0, 1, 2)})
    res["T1"] = {**t1, "verdict": verdict(t1["holds"]), "label": e0_label}
    t2 = rules.t2(gru, ens["E-a"], ens["E-c"])
    res["T2"] = {**t2, "verdict": verdict(t2["holds"]) if t0["holds"] else NT, "label": e0_label,
                 "pairings": {e: pairings(gru, {0: ens[e]}) for e in ("E-a", "E-c")}}
    counts = {e: sum(m.values()) for e, m in ens.items()}
    means = {e: Fraction(sum(sum(tf[s].values()) for s in MEMBERS[e]), 3) for e in ENS}
    t3 = rules.t3(counts, means)
    res["T3"] = {**t3, "ensembles": counts, "member_means": {e: float(v) for e, v in means.items()},
                 "verdict": verdict(t3["holds"]), "label": e0_label}
    fresh = {s: sum(tf[s].values()) for s in range(6, 12)}
    t4 = rules.t4(screen["successes"], fresh, screen["s0_holds"])
    res["T4"] = {**t4, "screen": screen["successes"], "fresh": fresh, "verdict": verdict(t4["holds"])}
    t5 = rules.t5(gru, {s: tf[s] for s in screen["s_sel"]}, {s: tf[s] for s in screen["s_rest"]})
    testable5 = t0["holds"] and screen["s0_holds"]
    res["T5"] = {**t5, "s_sel": screen["s_sel"], "s_rest": screen["s_rest"],
                 "verdict": verdict(t5["holds"]) if testable5 else NT,
                 "pairings": pairings(gru, {s: tf[s] for s in screen["s_sel"]})}
    res["compound"] = {
        "ensembling closes the gap": rules.compound(t0["holds"], True, [t1["holds"], t2["holds"]]),
        "screening closes the gap": rules.compound(t0["holds"], screen["s0_holds"], [t4["holds"], t5["holds"]]),
    }
    t6 = {"E-b vs gru-B (gap_closed)": {**rules.gap_closed(gru, {0: ens["E-b"]}),
                                         "pairings": pairings(gru, {0: ens["E-b"]})},
          "tf-small s0-5 successes": [sum(tf[s].values()) for s in range(6)],
          "tf-small s6-11 successes": [sum(tf[s].values()) for s in range(6, 12)],
          "tf-small s0-5 mean": float(Fraction(sum(sum(tf[s].values()) for s in range(6)), 6)),
          "tf-small s6-11 mean": float(Fraction(sum(sum(tf[s].values()) for s in range(6, 12)), 6)),
          "label": e0_label}
    if data.get(GE) is None:
        t6["G-E vs gru-B (cross_pairings)"] = {"verdict": "not flown"}
        t6["arm E vs G-E gap"] = {"verdict": "not flown"}
    else:
        ge = data[GE]["succ"]
        cp = cross_pairings(gru, {0: ge})
        cp["gap_gru_minus_arm"] = -cp.pop("gap")
        cp["pairings"] = [(p["base_seed"], p["base_only"], p["arm_only"], round(p["p"], 5)) for p in cp["pairings"]]
        t6["G-E vs gru-B (cross_pairings)"] = cp
        t6["arm E vs G-E gap"] = {
            **{e: float(rules.gap_successes({0: ge}, {0: ens[e]})) for e in ENS},
            "arm E mean (E-a, E-b, E-c)": float(rules.gap_successes({0: ge}, {i: ens[e] for i, e in enumerate(ENS)})),
            "note": "G-E successes minus ensemble successes (positive = ensemble behind G-E)"}
    res["T6"] = t6
    return res


# ---------- selftest ----------

def smap(k):
    return {FIRST + i: i < k for i in range(N)}


def fx():
    """Synthetic flights (nested success ranges). Base: T0, T1, T2, T4, T5 hold, compounds 'true'."""
    k = {**{g: 130 for g in GRU}, **dict(zip(TFS.values(), [90, 90, 110, 100, 100, 100,
                                                             128, 100, 100, 128, 100, 128])),
         "ens-a-B": 126, "ens-b-B": 100, "ens-c-B": 125, GE: 130}
    return {n: {"succ": smap(v), "counts": {"success": v}} for n, v in k.items()}


SCREEN = {"successes": {6: 66, 7: 57, 8: 45, 9: 63, 10: 52, 11: 62}, "s0_holds": True,
          "s_sel": [6, 9, 11], "s_rest": [7, 8, 10]}


def selftest():
    ok = []

    def run(screen=SCREEN, **over):
        names = {k.replace("_", "-"): v for k, v in over.items()}
        base = fx()
        for n, v in names.items():
            assert n in base, n
            base[n] = None if v is None else {"succ": smap(v), "counts": {"success": v}}
        return score(base, screen, "LABEL")

    def tf6(*vals):  # tf-small seeds 0-5
        return {f"tf_small_seed{s}_B": v for s, v in enumerate(vals)}

    good = run()
    ok.append(("good T0", good["T0"]["holds"] is True and abs(good["T0"]["gap"] - (130 - 590 / 6)) < 1e-9))
    ok.append(("good T1", good["T1"]["holds"] is True and good["T1"]["ea"] == 126))
    ok.append(("good T2 (E-a, E-c closed; E-b not)", good["T2"]["verdict"] == "held"
               and good["T6"]["E-b vs gru-B (gap_closed)"]["closed"] is False))
    ok.append(("good T4", good["T4"]["holds"] is True and good["T4"]["verdict"] == "held"))
    ok.append(("good T5", good["T5"]["verdict"] == "held" and good["T5"]["sel_mean"] == 128.0))
    ok.append(("good compounds", good["compound"] == {"ensembling closes the gap": "true",
                                                      "screening closes the gap": "true"}))
    ok.append(("E label carried", good["T1"]["label"] == good["T2"]["label"] == good["T3"]["label"] == "LABEL"))
    # T0 known-bad: tf-small s0-5 at 120 -> gap 10; T2/T5 and both compounds not testable.
    bad0 = run(**tf6(120, 120, 120, 120, 120, 120))
    ok.append(("bad T0 -> T2/T5/compounds not testable", bad0["T0"]["holds"] is False
               and bad0["T2"]["verdict"] == NT and bad0["T5"]["verdict"] == NT
               and set(bad0["compound"].values()) == {NT}))
    # T1 known-bad: E-a 110 < mean 96.67 + 16; ensembling compound false.
    bad1 = run(ens_a_B=110)
    ok.append(("bad T1", bad1["T1"]["holds"] is False and bad1["compound"]["ensembling closes the gap"] == "false"))
    # T2 known-bad: E-c 100 (gap 30). A scorer reading E-b for E-c flips the good case (kills that mutant).
    ok.append(("bad T2", run(ens_c_B=100)["T2"]["verdict"] == "failed"))
    # T3 known-good: ensembles 120/118/122 (range 4) vs member means 100/110/90 (range 20).
    g3 = run(ens_a_B=120, ens_b_B=118, ens_c_B=122, **tf6(100, 100, 100, 110, 110, 110),
             tf_small_seed6_B=90, tf_small_seed7_B=90, tf_small_seed8_B=90)
    ok.append(("good T3", g3["T3"]["holds"] is True and g3["T3"]["null_range"] == 20.0))
    # T3 known-bad: ensemble range 8 vs null range 12 (fails at 1/2; would pass at margin 1).
    b3 = run(ens_a_B=120, ens_b_B=112, ens_c_B=116, **tf6(100, 100, 100, 112, 112, 112),
             tf_small_seed6_B=106, tf_small_seed7_B=106, tf_small_seed8_B=106)
    ok.append(("bad T3 (range 8 vs 12)", b3["T3"]["holds"] is False and b3["T3"]["ens_range"] == 8.0
               and b3["T3"]["null_range"] == 12.0))
    # T4 known-bad: fresh order reversed; not testable when S0 fails.
    b4 = run(tf_small_seed6_B=100, tf_small_seed7_B=110, tf_small_seed8_B=128, tf_small_seed9_B=105,
             tf_small_seed10_B=120, tf_small_seed11_B=108)
    ok.append(("bad T4", b4["T4"]["holds"] is False and b4["T4"]["rho"] < 0))
    s0bad = dict(SCREEN, s0_holds=False)
    n4 = run(screen=s0bad)
    ok.append(("S0 fails -> T4/T5/screening not testable", n4["T4"]["verdict"] == NT and n4["T5"]["verdict"] == NT
               and n4["compound"]["screening closes the gap"] == NT
               and n4["compound"]["ensembling closes the gap"] == "true"))
    # T5 known-bad: S-sel 128 vs S-rest 120 (closed, but 128 < 136; holds without the margin).
    b5 = run(tf_small_seed7_B=120, tf_small_seed8_B=120, tf_small_seed10_B=120)
    ok.append(("bad T5 (S-rest margin)", b5["T5"]["closed"]["closed"] is True and b5["T5"]["verdict"] == "failed"
               and b5["compound"]["screening closes the gap"] == "false"))
    # T6: G-E not flown.
    n6 = run(gru_ens_B=None)
    ok.append(("G-E not flown", n6["T6"]["G-E vs gru-B (cross_pairings)"]["verdict"] == "not flown"))
    ok.append(("G-E gap sign", good["T6"]["arm E vs G-E gap"]["E-b"] == 30.0
               and good["T6"]["G-E vs gru-B (cross_pairings)"]["gap_gru_minus_arm"] == 0.0))
    bad = [name for name, passed in ok if not passed]
    for name in bad:
        print("SELFTEST FAIL", name)
    print(f"selftest {len(ok) - len(bad)}/{len(ok)} passed")
    return 1 if bad else 0


# ---------- data ----------

class CheckFailed(Exception):
    pass


def load(name):
    d = R10 / name
    if not (d / "summary.json").is_file() or not (d / "episodes.csv").is_file():
        raise CheckFailed(f"{d}: missing summary.json or episodes.csv")
    if json.loads((d / "summary.json").read_text())["layout_seed_start"] != FIRST:
        raise CheckFailed(f"{d}: layout_seed_start != {FIRST}")
    with open(d / "episodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [int(r["layout_id"]) for r in rows]
    if len(rows) != N or set(ids) != LAYOUTS:
        raise CheckFailed(f"{d}: {len(rows)} rows, layouts not {FIRST}..{FIRST + N - 1}")
    s = sum(parse_bool(r["success"]) for r in rows)
    c = sum(parse_bool(r["collision"]) for r in rows)
    t = sum(not parse_bool(r["success"]) and not parse_bool(r["collision"]) for r in rows)
    counts = {"success": s, "collisions": c, "timeouts": t,
              **{k: sum(int(r[k]) for r in rows) for k in ("fallbacks_risk", "fallbacks_no_valid",
                                                           "fallbacks_non_finite")}}
    return {"succ": {int(r["layout_id"]): parse_bool(r["success"]) for r in rows}, "counts": counts}


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ART))
    a = p.parse_args(argv)
    pred = os.environ["P10_FAKE_PRED"] if os.environ.get("P10_KGB") == "1" and os.environ.get("P10_FAKE_PRED") \
        else PRED
    if subprocess.run(["git", "merge-base", "--is-ancestor", pred, "HEAD"], capture_output=True).returncode != 0:
        print("predictions not committed; refusing")
        return 6
    skipped = set(SKIP.read_text().split()) if SKIP.exists() else set()
    try:
        if skipped - {GE}:
            raise CheckFailed(f"skip.txt names more than {GE}: {sorted(skipped)}")
        data = {n: (None if n in skipped else load(n)) for n in NAMES}
        frozen = json.loads((R10 / "screen" / "screen.json").read_text())
        if frozen != json.loads((ART / "screen.json").read_text()):
            raise CheckFailed("runs/phase10/screen/screen.json differs from the artifact copy")
        succ = {int(s): v["success"] for s, v in frozen["screen"].items()}
        sel, rest = rules.s_select({int(s): (v["success"], v["collisions"]) for s, v in frozen["screen"].items()})
        if [list(sel), list(rest)] != [frozen["s_sel"], frozen["s_rest"]]:
            raise CheckFailed("frozen S-sel/S-rest do not match s_select on the frozen screen")
        if rules.s0(succ)["holds"] != frozen["s0"]["holds"]:
            raise CheckFailed("frozen S0 does not match s0 on the frozen screen")
        bench = json.loads((ART / "bench-e0.json").read_text())
        if len(bench) != 1:
            raise CheckFailed("bench-e0.json must hold one row")
        p95 = bench[0]["p95_ms"]
    except CheckFailed as e:
        print("CHECK FAILED:", e)
        return 4
    e0_label = (f"deployable at 10 Hz (E0 p95 {p95:.2f} ms <= 100 ms)" if p95 <= 100
                else f"not deployable at 10 Hz (E0 p95 {p95:.2f} ms > 100 ms)")
    screen = {"successes": succ, "s0_holds": frozen["s0"]["holds"], "s_sel": frozen["s_sel"],
              "s_rest": frozen["s_rest"]}
    res = score(data, screen, e0_label)
    out = {"pred": PRED, "span": [FIRST, FIRST + N - 1], "e0": {"p95_ms": p95, "label": e0_label},
           "s0": frozen["s0"], "e1": {"holds": frozen["e1"]["holds"], "success": frozen["e1"]["ens-a-E1"]["success"]},
           "counts": {n: (None if d is None else d["counts"]) for n, d in data.items()},
           "results": res}
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "score.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    for n, d in data.items():
        c = d["counts"] if d else None
        print(f"{n:18s} " + ("not flown" if c is None else
                             f"S/C/T {c['success']}/{c['collisions']}/{c['timeouts']} fb risk/no_valid/non_finite "
                             f"{c['fallbacks_risk']}/{c['fallbacks_no_valid']}/{c['fallbacks_non_finite']}"))
    for k in ("T0", "T1", "T2", "T3", "T4", "T5"):
        print(k, res[k]["verdict"], {x: v for x, v in res[k].items() if x not in ("verdict", "label", "pairings")})
        if "pairings" in res[k]:
            print("  pairings", res[k]["pairings"])
    print("compound", res["compound"])
    print("T6", json.dumps(res["T6"], default=str))
    print("E label:", e0_label)
    print("wrote", outdir / "score.json")
    return 0


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv[1:] else main(sys.argv[1:]))
