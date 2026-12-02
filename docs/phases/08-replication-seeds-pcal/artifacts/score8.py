"""T11 step 1: score phase 08 (spec §4) from the T9 flights, nav_compare pair files, mlog.json and mrisk.json.
Usage: score8.py [--selftest]. Writes docs/phases/08-replication-seeds-pcal/artifacts/score.json and the
compare-<base>-vs-<arm>-seed<s>.json pair files (base is nav_compare's FIRST run). Refuses (exit 6) unless PRED
is an ancestor of HEAD."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
import nav_compare  # noqa: E402
from nav_compare import parse_bool  # noqa: E402
from phase08_rules import cross_pairings, need_for, rule_v1, rule_v2  # noqa: E402

PRED = os.environ.get("PRED", "a0cece08a881a9646650433d6e5866a6e56b1b2c")
MARGIN = 16
N = 150
R1_SEEDS = (3, 4, 5)
R8, R7 = Path("runs/phase08"), Path("runs/phase07")
ART = Path("docs/phases/08-replication-seeds-pcal/artifacts")
DIRS = {"gru-A": "gru-A-seed{s}", "gru-B": "gru-B-seed{s}", "gru-C": "gru-C-seed{s}",
        "tf-small": "tf-small-seed{s}-B", "tf-small-r22": "tf-small-r22-seed{s}-B",
        "tf-small-pcal": "tf-small-pcal-seed{s}-B"}
SEEDS = {"gru-A": range(3), "gru-B": range(3), "gru-C": range(3),
         "tf-small": range(6), "tf-small-r22": range(6), "tf-small-pcal": range(6)}


# ---------- pure rule logic (selftested) ----------

def row_from_pair(pair, base, arm):
    """nav_compare pair -> rule row; only valid when base is the FIRST run."""
    if pair["first"] != base or pair["second"] != arm:
        raise ValueError(f"pair order {pair['first']} vs {pair['second']} is not base {base} vs arm {arm}")
    cells = pair["success"]["cells"]
    return {"base_only": cells[1], "arm_only": cells[2], "p": pair["success"]["mcnemar_p"]}


def both_rules(base_succ, arm_succ, rows):
    return {"v2": rule_v2(base_succ, arm_succ, rows, margin=MARGIN),
            "v1": rule_v1(base_succ, arm_succ, rows, margin=MARGIN)}


def r1(base_by_seed, arm_by_seed, rows_by_seed):
    """R1 on seeds 3-5 only: (a) r22 mean failures lower, (b) >= 1 seed significant against r22."""
    seeds = [s for s in R1_SEEDS]
    rules = both_rules([base_by_seed[s] for s in seeds], [arm_by_seed[s] for s in seeds],
                       [rows_by_seed[s] for s in seeds])
    against = [s for s in seeds if rows_by_seed[s]["p"] < 0.05
               and rows_by_seed[s]["base_only"] > rows_by_seed[s]["arm_only"]]
    return {"seeds": seeds, **rules, "R1a": rules["v2"]["arm_mean"] > rules["v2"]["base_mean"],
            "R1b": len(against) >= 1, "significant_against_seeds": against}


def r2(pcal_timeouts, pcal_collisions, tf_collisions, nonpcal_timeouts, v2_verdict):
    """R2 over k pcal seeds (k = 6, or 3 under drop item 1)."""
    k = len(pcal_timeouts)
    need = need_for(k)
    persist = sum(t >= 10 for t in pcal_timeouts)
    no_more = sum(p <= t for p, t in zip(pcal_collisions, tf_collisions))
    return {"k": k, "need": need, "pcal_seeds_timeouts_ge_10": persist,
            "nonpcal_max_timeouts": max(nonpcal_timeouts),
            "R2a": persist >= need and max(nonpcal_timeouts) <= 5,
            "pcal_seeds_collisions_le_tf": no_more, "R2b": no_more >= need,
            "v2_verdict": v2_verdict, "R2c": v2_verdict != "improvement"}


def attribution(m1, m2, m3, m5):
    if m1 and m2 and (m3 or m5):
        return "risk term"
    if not m1 and not m2:
        return "fallback"
    return "mixed"


# ---------- selftest ----------

def selftest():
    def row(b, a, p):
        return {"base_only": b, "arm_only": a, "p": p}
    ok = []
    # R1b true: seed 4 significant against r22; R1a true (r22 higher mean success).
    rows = {0: row(0, 0, 1.0), 1: row(0, 0, 1.0), 2: row(0, 0, 1.0),
            3: row(2, 20, 0.001), 4: row(15, 3, 0.01), 5: row(1, 9, 0.04)}
    res = r1({s: 120 for s in range(6)}, {s: 128 for s in range(6)}, rows)
    ok.append(("R1b true", res["R1b"] and res["significant_against_seeds"] == [4] and res["R1a"]))
    # R1b false: only seed 0 (outside 3-5) significant against r22.
    rows = {0: row(30, 2, 1e-6), 1: row(0, 0, 1.0), 2: row(0, 0, 1.0),
            3: row(5, 6, 1.0), 4: row(4, 4, 1.0), 5: row(3, 5, 0.7)}
    res = r1({s: 120 for s in range(6)}, {0: 90, 1: 120, 2: 120, 3: 121, 4: 120, 5: 122}, rows)
    ok.append(("R1b false (seed 0 ignored)", not res["R1b"] and res["R1a"]))
    # R1a on seeds 3-5 only: seeds 0-2 alone would flip the mean.
    res = r1({0: 100, 1: 100, 2: 100, 3: 130, 4: 130, 5: 130}, {0: 140, 1: 140, 2: 140, 3: 125, 4: 125, 5: 125},
             {s: row(0, 0, 1.0) for s in range(6)})
    ok.append(("R1a seeds 3-5 only", not res["R1a"]))
    # Margin 16: a 12-course gain significant at every seed is not an improvement.
    rules = both_rules([100] * 3, [112] * 3, [row(1, 13, 0.002)] * 3)
    ok.append(("margin 16", rules["v2"]["verdict"] == "no difference shown"
               and rules["v1"]["verdict"] == "no difference shown"))
    rules = both_rules([100] * 3, [116] * 3, [row(1, 17, 0.0003)] * 3)
    ok.append(("margin 16 met", rules["v2"]["verdict"] == "improvement"))
    # R2a thresholds (k = 6).
    t4 = [10, 10, 10, 10, 9, 0]
    ok.append(("R2a 10 at 4 of 6 holds", r2(t4, [1] * 6, [5] * 6, [5, 0, 0], "no difference shown")["R2a"]))
    t3 = [10, 10, 10, 9, 9, 0]
    ok.append(("R2a 3 of 6 fails", not r2(t3, [1] * 6, [5] * 6, [0], "no difference shown")["R2a"]))
    ok.append(("R2a non-pcal 6 fails", not r2(t4, [1] * 6, [5] * 6, [0, 6, 1], "no difference shown")["R2a"]))
    # R2 under drop item 1 (k = 3).
    ok.append(("R2 k=3 2 of 3 holds", r2([10, 12, 0], [1, 1, 9], [5, 5, 5], [0], "x")["R2a"]
               and r2([10, 12, 0], [1, 1, 9], [5, 5, 5], [0], "x")["R2b"]))
    ok.append(("R2 k=3 1 of 3 fails", not r2([10, 2, 0], [1, 9, 9], [5, 5, 5], [0], "x")["R2a"]
               and not r2([10, 2, 0], [1, 9, 9], [5, 5, 5], [0], "x")["R2b"]))
    ok.append(("R2c", not r2(t4, [1] * 6, [5] * 6, [0], "improvement")["R2c"]
               and r2(t4, [1] * 6, [5] * 6, [0], "worse")["R2c"]))
    # Attribution branches.
    ok.append(("risk term", attribution(True, True, False, True) == "risk term"))
    ok.append(("fallback", attribution(False, False, True, True) == "fallback"))
    ok.append(("mixed M1 holds M2 fails", attribution(True, False, True, True) == "mixed"))
    ok.append(("mixed M1 fails M2 holds", attribution(False, True, True, True) == "mixed"))
    ok.append(("mixed M3 M5 fail", attribution(True, True, False, False) == "mixed"))
    # Swapped-order pair: base passed second must not be read as base.
    pair = {"first": "arm", "second": "base", "success": {"cells": [100, 3, 20, 27], "mcnemar_p": 0.0002}}
    try:
        row_from_pair(pair, "base", "arm")
        ok.append(("swapped order rejected", False))
    except ValueError:
        ok.append(("swapped order rejected", True))
    good = row_from_pair({**pair, "first": "base", "second": "arm"}, "base", "arm")
    ok.append(("pair mapping", good == {"base_only": 3, "arm_only": 20, "p": 0.0002}))
    bad = [name for name, passed in ok if not passed]
    for name in bad:
        print("SELFTEST FAIL", name)
    print(f"selftest {len(ok) - len(bad)}/{len(ok)} passed")
    return 1 if bad else 0


# ---------- data ----------

def episodes(directory):
    with open(Path(directory) / "episodes.csv", newline="") as stream:
        return list(csv.DictReader(stream))


def success_map(rows):
    return {int(r["layout_id"]): parse_bool(r["success"]) for r in rows}


def count(rows, key):
    return sum(parse_bool(r[key]) for r in rows)


def pair_row(base, arm, s):
    out = ART / f"compare-{base}-vs-{arm}-seed{s}.json"
    nav_compare.main(["--runs", f"{base}={R8 / DIRS[base].format(s=s)}", f"{arm}={R8 / DIRS[arm].format(s=s)}",
                      "--output", str(out)])
    return row_from_pair(json.loads(out.read_text())["pairs"][0], base, arm)


def lineage(base, arm, seeds, succ):
    rows = {s: pair_row(base, arm, s) for s in seeds}
    return rows, both_rules([sum(succ[base][s].values()) for s in seeds],
                            [sum(succ[arm][s].values()) for s in seeds], [rows[s] for s in seeds])


def main():
    if subprocess.run(["git", "merge-base", "--is-ancestor", PRED, "HEAD"], capture_output=True).returncode != 0:
        print("predictions not committed; refusing")
        return 6
    ART.mkdir(parents=True, exist_ok=True)
    eps = {arm: {s: episodes(R8 / DIRS[arm].format(s=s)) for s in seeds} for arm, seeds in SEEDS.items()}
    succ = {arm: {s: success_map(rows) for s, rows in by.items()} for arm, by in eps.items()}
    totals = {arm: {s: {k: count(rows, k) for k in ("success", "collision", "timeout")} for s, rows in by.items()}
              for arm, by in eps.items()}
    score = {"pred": PRED, "margin": MARGIN, "counts": totals}

    rows, _ = lineage("tf-small", "tf-small-r22", range(6), succ)
    sc = {s: sum(succ["tf-small"][s].values()) for s in range(6)}
    sr = {s: sum(succ["tf-small-r22"][s].values()) for s in range(6)}
    score["R1"] = r1(sc, sr, rows)
    score["R1_descriptive"] = {
        name: both_rules([sc[s] for s in seeds], [sr[s] for s in seeds], [rows[s] for s in seeds])
        for name, seeds in (("seeds 0-2", range(3)), ("seeds 0-5", range(6)))}
    score["R1_rows"] = rows

    prows, prules = lineage("tf-small", "tf-small-pcal", range(6), succ)
    nonpcal = [totals[a][s]["timeout"] for a in ("gru-B", "tf-small", "tf-small-r22") for s in SEEDS[a]]
    score["R2"] = {**r2([totals["tf-small-pcal"][s]["timeout"] for s in range(6)],
                        [totals["tf-small-pcal"][s]["collision"] for s in range(6)],
                        [totals["tf-small"][s]["collision"] for s in range(6)], nonpcal, prules["v2"]["verdict"]),
                   "rules": prules, "rows": prows}

    for name, arm in (("R3", "gru-B"), ("R4", "gru-C")):
        grows, grules = lineage("gru-A", arm, range(3), succ)
        holds = grules["v2"]["verdict"] == "improvement"
        if name == "R3":
            holds = holds and grules["v2"]["significant_for_arm"] == 3
        score[name] = {"holds": holds, "rules": grules, "rows": grows}

    gru_fail = [N - totals["gru-B"][s]["success"] for s in range(3)]
    score["R5"] = {"gru_B_failures": gru_fail, "holds": all(f >= 6 for f in gru_fail)}
    gru = {s: succ["gru-B"][s] for s in range(3)}
    cp = {arm: cross_pairings(gru, {s: succ[arm][s] for s in range(6)}, margin=MARGIN)
          for arm in ("tf-small", "tf-small-r22", "tf-small-pcal")}
    for c in cp.values():
        c["pairings_summary"] = [(p["base_seed"], p["arm_seed"], p["base_only"], p["arm_only"], round(p["p"], 5))
                                 for p in c.pop("pairings")]
    score["R6"] = {"holds": cp["tf-small"]["verdict"] == "worse", **cp["tf-small"]}
    tf_succ = [sc[s] for s in range(6)]
    score["R7"] = {"tf_small_successes": tf_succ, "span": max(tf_succ) - min(tf_succ),
                   "holds": max(tf_succ) - min(tf_succ) >= 23}
    score["R8"] = {"holds": all(cp[a]["verdict"] != "better" for a in ("tf-small-r22", "tf-small-pcal")),
                   "r22": cp["tf-small-r22"], "pcal": cp["tf-small-pcal"]}
    r9 = []
    for old, arm in (("gru", "gru-B"), ("tf-small", "tf-small"), ("tf-small-r22", "tf-small-r22"),
                     ("tf-small-pcal", "tf-small-pcal")):
        for s in range(3):
            prev = episodes(R7 / f"{old}-seed{s}-B")
            old_rate = count(prev, "success") / len(prev)
            new_rate = totals[arm][s]["success"] / N
            r9.append({"flight": f"{old}-seed{s}-B", "phase07_rate": old_rate, "phase08_rate": new_rate,
                       "within_0.15": abs(new_rate - old_rate) <= 0.15})
    within = sum(r["within_0.15"] for r in r9)
    score["R9"] = {"within": within, "of": len(r9), "holds": within >= 10, "flights": r9}

    mlog = json.loads((R8 / "stage-m/mlog.json").read_text())
    mrisk = json.loads((R8 / "stage-m/mrisk.json").read_text())
    seeds = [mlog["seeds"][str(s)] for s in range(3)]
    m1 = mlog["pooled"]["fallback_share_median"]
    nofb_t = [v["nofb_counts"]["pcal-nofb"]["timeout"] for v in seeds]
    ratios = [v["durations_both_success"]["ratio"] for v in seeds]
    m5 = mlog["pooled"]["near_zero_share_median"]
    m6 = []
    for v in seeds:
        cells = v["paired"]["tf-small-nofb"]["success"]["cells"]
        m6.append({"tf_small": cells[0] + cells[1], "tf_small_nofb": cells[0] + cells[2]})
    M = {"M1": {"pooled_median_fallback_share": m1, "holds": m1 < 0.10},
         "M2": {"pcal_nofb_timeouts": nofb_t, "sum": sum(nofb_t), "holds": sum(nofb_t) >= 20},
         "M3": {"ratios": ratios, "seeds_ge_1.15": sum(r >= 1.15 for r in ratios),
                "holds": sum(r >= 1.15 for r in ratios) >= 2},
         "M5": {"pooled_median_near_zero_share": m5,
                "per_seed_medians": [v["near_zero_share_median"] for v in seeds],
                "finite_only_pooled_median": mlog["pooled"]["near_zero_share_finite_only_median"],
                "non_finite_courses": [v["non_finite_courses"] for v in seeds], "holds": m5 >= 0.25},
         "M6": {"per_seed": m6, "holds": all(abs(d["tf_small"] - d["tf_small_nofb"]) <= 5 for d in m6)},
         "M4": {s: {k: {"median_risk": v[k]["median_risk"], "survival_10": v[k]["survival_10"]}
                    for k in ("teacher", "pcal")} for s, v in mrisk["seeds"].items()}}
    M["attribution"] = attribution(M["M1"]["holds"], M["M2"]["holds"], M["M3"]["holds"], M["M5"]["holds"])
    score["M"] = M
    (ART / "score.json").write_text(json.dumps(score, indent=2) + "\n")
    print("wrote", ART / "score.json")
    return 0


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv[1:] else main())
