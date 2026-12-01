"""T11 step 1: paired tests, seed means, spec section 4 decision rules, Q7-Q10. --selftest validates the rule."""
import csv
import json
import sys

RUNS = "runs/phase07"
ARMS = ("gru", "tf-small", "tf-small-r22", "tf-small-pcal")
# (comparison base, arm, role): Q9/Q10 confirmatory; everything against the GRU descriptive
PAIRS = [("tf-small", "tf-small-r22", "confirmatory Q9"), ("tf-small", "tf-small-pcal", "confirmatory Q10"),
         ("gru", "tf-small", "descriptive Q8"), ("gru", "tf-small-r22", "descriptive"),
         ("gru", "tf-small-pcal", "descriptive")]


def rule(base_successes, arm_successes, rows):
    """Spec section 4: improvement = mean failures >= 8 below AND >= 2 of 3 paired tests significant for the arm
    (two seeds flown: both significant, S7); worse = mirror; else "no difference shown"."""
    n = len(rows)
    assert n in (2, 3) and len(base_successes) == len(arm_successes) == n
    need = 2     # 2 of 3, or both of 2 (S7)
    mean = lambda xs: sum(xs) / len(xs)
    gap = mean(arm_successes) - mean(base_successes)     # = base failures - arm failures
    for_arm = sum(r["p"] < 0.05 and r["arm_only"] > r["base_only"] for r in rows)
    against = sum(r["p"] < 0.05 and r["base_only"] > r["arm_only"] for r in rows)
    if gap >= 8 and for_arm >= need:
        verdict = "improvement"
    elif -gap >= 8 and against >= need:
        verdict = "worse"
    else:
        verdict = "no difference shown"
    return {"base_mean": mean(base_successes), "arm_mean": mean(arm_successes), "failures_below": gap,
            "significant_for_arm": int(for_arm), "significant_against_arm": int(against), "verdict": verdict}


def selftest():
    sig = lambda b, a: {"base_only": b, "arm_only": a, "p": 0.01}
    ns = lambda b, a: {"base_only": b, "arm_only": a, "p": 0.5}
    good = [rule([50] * 3, [60] * 3, [sig(1, 11)] * 2 + [ns(3, 5)])["verdict"] == "improvement",
            rule([60] * 3, [50] * 3, [sig(11, 1)] * 2 + [ns(5, 3)])["verdict"] == "worse",
            rule([50] * 3, [52] * 3, [ns(3, 5)] * 3)["verdict"] == "no difference shown"]
    bad = [rule([50] * 3, [60] * 3, [sig(1, 11)] + [ns(3, 5)] * 2)["verdict"] != "improvement",   # 1 of 3 only
           rule([50] * 2, [60] * 2, [sig(1, 11), ns(3, 5)])["verdict"] != "improvement",          # S7: both needed
           rule([50] * 3, [57] * 3, [sig(1, 11)] * 3)["verdict"] != "improvement"]                # gap 7 < 8
    print("selftest known-good", good, "known-bad", bad)
    return all(good) and all(bad)


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(0 if selftest() else 1)
    successes = lambda name: sum(r["success"] == "True" for r in csv.DictReader(open(f"{RUNS}/{name}/episodes.csv")))
    seeds = {arm: [s for s in range(3) if __import__("os").path.exists(f"{RUNS}/{arm}-seed{s}-B/episodes.csv")] for arm in ARMS}
    S = {arm: [successes(f"{arm}-seed{s}-B") for s in seeds[arm]] for arm in ARMS}
    out = {"successes": S, "seeds": seeds, "pairs": {}, "verdicts": {}, "predictions": {}}
    for base, arm, role in PAIRS:
        common = [s for s in seeds[arm] if s in seeds[base]]
        rows = []
        for s in common:
            pair = json.load(open(f"{RUNS}/compare-{base}-vs-{arm}-seed{s}.json"))["pairs"]
            assert len(pair) == 1 and pair[0]["first"] == "base" and pair[0]["second"] == "arm" and pair[0]["n"] == 75
            both, base_only, arm_only, neither = pair[0]["success"]["cells"]
            assert both + base_only == successes(f"{base}-seed{s}-B") and both + arm_only == successes(f"{arm}-seed{s}-B")
            rows.append({"seed": s, "base_only": base_only, "arm_only": arm_only, "p": pair[0]["success"]["mcnemar_p"]})
        key = f"{arm} vs {base}"
        out["pairs"][key] = rows
        out["verdicts"][key] = rule([S[base][seeds[base].index(s)] for s in common],
                                    [S[arm][seeds[arm].index(s)] for s in common], rows) | {"role": role}
    V, P = out["verdicts"], out["predictions"]
    P["Q7 (sanity)"] = all(3 <= 75 - x <= 22 for x in S["gru"])
    P["Q8 (descriptive)"] = all(t < g for t, g in zip(S["tf-small"], S["gru"]))
    P["Q9 (confirmatory)"] = V["tf-small-r22 vs tf-small"]["verdict"] == "improvement"
    if S["tf-small-pcal"]:
        P["Q10 (confirmatory)"] = V["tf-small-pcal vs tf-small"]["verdict"] == "no difference shown"
    out["predictions"] = {k: "held" if v else "failed" for k, v in P.items()}
    json.dump(out, open(f"{RUNS}/score.json", "w"), indent=2)
    for k, v in S.items():
        print(f"{k:14s} successes {v} mean {sum(v) / len(v):.1f} failures {[75 - x for x in v]}")
    for k, rows in out["pairs"].items():
        print(f"{k:28s}", [(r["base_only"], r["arm_only"], float(f"{r['p']:.2g}")) for r in rows], "->",
              V[k]["verdict"], f"(for {V[k]['significant_for_arm']}, against {V[k]['significant_against_arm']}; {V[k]['role']})")
    print(out["predictions"])
