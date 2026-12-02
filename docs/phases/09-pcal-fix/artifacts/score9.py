"""T10 step 1: score phase 09 (spec §4, predictions.md Part 18) from the T9 flights on 1390000-1390149.

Per surviving arm X (seeds 0-5): P1 p1(X timeouts, pcal timeouts); P2 p2(X coll, tf-small coll, pcal coll);
P3 p3(rows pcal vs X from success maps with mcnemar_exact, X failures, pcal failures); P4 rule_v2(tf-small
successes, X successes, rows tf-small vs X) verdict == "improvement"; P5 cross_pairings(gru-B, X) (descriptive;
"not flown" if any gru-B flight is in skip.txt); fixes = P1 and P2 and P3. Timeouts = rows neither success nor
collision (as w0.py). Every flight must have 150 rows and one shared layout set.
Usage: score9.py [--selftest] [--arms tf-small-pcalr[,...]] [--out DIR]. Writes <DIR>/score.json (default
docs/phases/09-pcal-fix/artifacts). Refuses (exit 6) unless PRED is an ancestor of HEAD (P09_FAKE_PRED replaces
PRED only when P09_KGB=1); a data check failure exits 4 before writing."""
import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from nav_compare import mcnemar_exact, parse_bool  # noqa: E402
from phase08_rules import cross_pairings, rule_v2  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase09_rules", Path("scripts/phase09_rules.py"))
rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rules)

PRED = "2b6c184a63873fa3ab196c0571667adf8d7766e9"
MARGIN = 16
N = 150
SEEDS = range(6)
GRU_SEEDS = range(3)
R9 = Path("runs/phase09")
SKIP = Path("/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09/skip.txt")
DIRS = {"gru-B": "gru-B-seed{s}", "tf-small": "tf-small-seed{s}-B", "tf-small-pcal": "tf-small-pcal-seed{s}-B",
        "tf-small-pcalr": "tf-small-pcalr-seed{s}-B", "tf-small-pcalw": "tf-small-pcalw-seed{s}-B"}


# ---------- pure rule logic (selftested) ----------

def pair_row(base_map, arm_map, base_key="base_only", arm_key="arm_only"):
    """Paired success counts of base vs arm over one shared layout set."""
    if set(base_map) != set(arm_map):
        raise ValueError("layout sets differ")
    base_only = sum(1 for k, ok in base_map.items() if ok and not arm_map[k])
    arm_only = sum(1 for k, ok in arm_map.items() if ok and not base_map[k])
    return {base_key: base_only, arm_key: arm_only, "p": mcnemar_exact(base_only, arm_only)}


def score_arm(x, tf, pcal, gru):
    """x, tf, pcal: {"succ": {seed: {layout: bool}}, "counts": {seed: {"success", "collisions", "timeouts"}}}
    over seeds 0-5; gru: the same over seeds 0-2, or None (not flown)."""
    def col(arm, key):
        return [arm["counts"][s][key] for s in SEEDS]
    res = {"P1": rules.p1(col(x, "timeouts"), col(pcal, "timeouts")),
           "P2": rules.p2(col(x, "collisions"), col(tf, "collisions"), col(pcal, "collisions"))}
    p3_rows = [pair_row(pcal["succ"][s], x["succ"][s], "pcal_only", "x_only") for s in SEEDS]
    res["P3"] = {**rules.p3(p3_rows, [N - c for c in col(x, "success")], [N - c for c in col(pcal, "success")]),
                 "rows": p3_rows}
    p4_rows = [pair_row(tf["succ"][s], x["succ"][s]) for s in SEEDS]
    v2 = rule_v2(col(tf, "success"), col(x, "success"), p4_rows, margin=MARGIN)
    res["P4"] = {**v2, "held": v2["verdict"] == "improvement", "rows": p4_rows}
    if gru is None:
        res["P5"] = {"verdict": "not flown"}
    else:
        cp = cross_pairings({s: gru["succ"][s] for s in GRU_SEEDS}, {s: x["succ"][s] for s in SEEDS}, margin=MARGIN)
        cp["pairings_summary"] = [(p["base_seed"], p["arm_seed"], p["base_only"], p["arm_only"], round(p["p"], 5))
                                  for p in cp.pop("pairings")]
        res["P5"] = cp
    res["fixes"] = rules.fixes(res["P1"], res["P2"], res["P3"])
    return res


# ---------- selftest ----------

def fixture(success, collisions, n_seeds=6, offset=0):
    """Synthetic arm: per seed, layouts offset..offset+success-1 succeed; counts follow."""
    succ, counts = {}, {}
    for s in range(n_seeds):
        k, c = success[s], collisions[s]
        succ[s] = {1390000 + i: (offset <= i < offset + k) for i in range(N)}
        counts[s] = {"success": k, "collisions": c, "timeouts": N - k - c}
    return {"succ": succ, "counts": counts}


def selftest():
    ok = []
    six = lambda v: [v] * 6  # noqa: E731
    tf = fixture(six(100), six(40))
    pcal = fixture(six(110), six(15))                       # 25 timeouts per seed: P1 testable
    gru = fixture([130] * 3, [10] * 3, n_seeds=3)
    # Known-good fix: X timeouts 3, collisions 15, success 132 (22 more than pcal at every seed, significant).
    good = score_arm(fixture(six(132), six(15)), tf, pcal, gru)
    ok.append(("good P1", good["P1"]["held"] is True and good["P1"]["x_total"] == 18))
    ok.append(("good P2", good["P2"]["held"] and good["P2"]["below_tf"] == 6))
    # P3 with significance FOR X at every seed holds (kills a mutant counting pro-X significance as against).
    ok.append(("good P3 (pro-X significance)", good["P3"]["held"] and good["P3"]["against"] == 0
               and good["P3"]["rows"][0] == {"pcal_only": 0, "x_only": 22, "p": good["P3"]["rows"][0]["p"]}
               and good["P3"]["rows"][0]["p"] < 0.05))
    ok.append(("good P4 (gain 32)", good["P4"]["held"] and good["P4"]["significant_for_arm"] == 6))
    ok.append(("good fixes", good["fixes"] is True))
    ok.append(("good P5 descriptive", good["P5"]["verdict"] == "no difference shown"
               and len(good["P5"]["pairings_summary"]) == 18))
    # Known-bad P1: one seed with 6 timeouts (5/6 at most 5 still holds) vs two seeds (fails); total over half.
    x = fixture(six(132), [15, 15, 15, 15, 12, 11])          # timeouts 3,3,3,3,6,7
    ok.append(("bad P1 two seeds over 5", score_arm(x, tf, pcal, gru)["P1"]["held"] is False))
    x = fixture(six(132), [15, 15, 15, 15, 15, 12])          # timeouts 3 x5, 6
    ok.append(("P1 one seed over 5 holds", score_arm(x, tf, pcal, gru)["P1"]["held"] is True))
    # P1 uses all six seeds: only seed 5 breaks the total (seeds 0-4 sum 15 <= 0.5*150; all six 15+70 > 75).
    x = fixture([132] * 5 + [60], [15] * 5 + [20])          # timeouts 3 x5, 70
    ok.append(("P1 sixth seed counts", score_arm(x, tf, pcal, gru)["P1"]["held"] is False))
    lazy = fixture(six(110), six(15))
    lazy["counts"] = {s: {"success": 110, "collisions": 15, "timeouts": 9} for s in SEEDS}
    ok.append(("P1 not testable", score_arm(fixture(six(132), six(15)), tf, lazy, gru)["P1"]["held"] is None
               and score_arm(fixture(six(132), six(15)), tf, lazy, gru)["fixes"] is False))
    # Known-bad P2: collisions at tf-small level at two seeds.
    x = fixture(six(100), [15, 15, 15, 15, 40, 40])
    ok.append(("bad P2", score_arm(x, tf, pcal, gru)["P2"]["held"] is False))
    # Known-bad P3: pcal significantly better at one seed (X 80 vs pcal 110).
    x = fixture([132] * 5 + [80], six(15))
    bad3 = score_arm(x, tf, pcal, gru)["P3"]
    ok.append(("bad P3", bad3["held"] is False and bad3["against"] == 1))
    # P4 margin 16: a 12-course gain, significant at every seed, is not an improvement (kills margin 8).
    x = fixture(six(112), six(15))
    p4 = score_arm(x, tf, pcal, gru)["P4"]
    ok.append(("P4 margin 16", not p4["held"] and p4["significant_for_arm"] == 6
               and p4["verdict"] == "no difference shown"))
    ok.append(("P5 not flown", score_arm(fixture(six(132), six(15)), tf, pcal, None)["P5"]["verdict"] == "not flown"))
    try:
        pair_row({1: True, 2: False}, {1: True, 3: False})
        ok.append(("layout mismatch rejected", False))
    except ValueError:
        ok.append(("layout mismatch rejected", True))
    bad = [name for name, passed in ok if not passed]
    for name in bad:
        print("SELFTEST FAIL", name)
    print(f"selftest {len(ok) - len(bad)}/{len(ok)} passed")
    return 1 if bad else 0


# ---------- data ----------

def load(arm, seeds):
    succ, counts = {}, {}
    for s in seeds:
        flight = R9 / DIRS[arm].format(s=s)
        with open(flight / "episodes.csv", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != N:
            print(f"CHECK FAILED: {flight} has {len(rows)} rows, expected {N}")
            sys.exit(4)
        succ[s] = {int(r["layout_id"]): parse_bool(r["success"]) for r in rows}
        sc = sum(parse_bool(r["success"]) for r in rows)
        cc = sum(parse_bool(r["collision"]) for r in rows)
        tc = sum(not parse_bool(r["success"]) and not parse_bool(r["collision"]) for r in rows)
        counts[s] = {"success": sc, "collisions": cc, "timeouts": tc}
    return {"succ": succ, "counts": counts}


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default="tf-small-pcalr")
    parser.add_argument("--out", default="docs/phases/09-pcal-fix/artifacts")
    args = parser.parse_args(argv)
    pred = PRED
    if os.environ.get("P09_KGB") == "1" and os.environ.get("P09_FAKE_PRED"):
        pred = os.environ["P09_FAKE_PRED"]
    if subprocess.run(["git", "merge-base", "--is-ancestor", pred, "HEAD"], capture_output=True).returncode != 0:
        print("predictions not committed; refusing")
        return 6
    arms = args.arms.split(",")
    data = {a: load(a, SEEDS) for a in ["tf-small", "tf-small-pcal"] + arms}
    skipped = SKIP.exists() and any(f"gru-B-seed{s}" in SKIP.read_text().split() for s in GRU_SEEDS)
    gru = None if skipped else load("gru-B", GRU_SEEDS)
    layouts = {frozenset(m) for d in list(data.values()) + ([gru] if gru else []) for m in d["succ"].values()}
    if len(layouts) != 1 or len(next(iter(layouts))) != N:
        print(f"CHECK FAILED: flights do not share one {N}-layout set ({len(layouts)} distinct sets)")
        return 4
    score = {"pred": PRED, "margin": MARGIN, "arms": arms,
             "counts": {a: d["counts"] for a, d in data.items()} | ({"gru-B": gru["counts"]} if gru else {}),
             "results": {a: score_arm(data[a], data["tf-small"], data["tf-small-pcal"], gru) for a in arms}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "score.json").write_text(json.dumps(score, indent=2) + "\n")
    for a, r in score["results"].items():
        print(f"{a}: P1 {r['P1']['held']} P2 {r['P2']['held']} P3 {r['P3']['held']} P4 {r['P4']['verdict']} "
              f"P5 {r['P5']['verdict']} fixes {r['fixes']}")
    print("wrote", out / "score.json")
    return 0


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv[1:] else main(sys.argv[1:]))
