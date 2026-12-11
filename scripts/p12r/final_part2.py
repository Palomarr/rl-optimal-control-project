"""Phase 12r Part 2 T17: predictions 2-5 of spec section 6 from the finished runs, and the table.

    python scripts/p12r/final_part2.py --runs RUNS --select SELECT_DIR --final FINAL.json
        [--psim-c runs/phase12/c] [--psim-train runs/phase12/train] [--out OUT.json]

Reads only json files; it flies nothing.
  RUNS/mlp-sS, RUNS/gru-sS   S runs: ckpt-NNNNNN/{meta.json, score.json}, snap-NNNNNN/score.json (written by
                             score_snaps.py), log.jsonl (wall-clock of the snapshots).
  RUNS/ppo-sS, ppo-snap-sS   P-gpu main run and its early-snapshot re-run: ckpt-<12 digits>/{training.json,
                             score.json}. The two are merged; a count saved by both must have the same score.
  SELECT_DIR/mlp-sS.json     select_part2.py output of the S-mlp runs (the C standard error of best-on-C).
  FINAL.json                 the final-test flights, {"rows": [{arm, seed, pick, sim, label, gp, lids}, ...]} with
                             arm in S-mlp/S-gru/P-gpu/P-sim, pick in final/best_on_c/median_of_last3, sim in
                             pybullet/gpusim. Every row must be on 1430000-1430149 (spec amendment A4).

--span followup (spec 14) reads the same FINAL.json but on 1440000-1440149 (amendment 14.4) and builds the
follow-up table: per-arm totals, the S-mlp control band, the per-course paired difference of S-mlp-nosucc
over P-gpu, the three-seed and two-seed verdicts F1-F3 (spec 14.11/14.12), the PyBullet vs GPU-sim gap
(report only, limit 0.05), and, with --runs and --run-list, the 0.90 goal-progress curves of the rented
S-mlp-nosucc runs.

--span replication (spec 15) reads a FINAL.json whose meta.span is "replication" (1450000-1450149) and a
--run-list (required) and builds the replication table: per-arm totals, the verdicts G1-G3, M1-M4 and R1-R2
with the S-mlp and S-gru control bands and the cluster-pair band, the paired differences over P-gpu, the
two sentence conditions, the PyBullet vs GPU-sim gap, and, with --runs, the cost rows and the 0.90 W1 check
of the new runs.

Prediction 3 (GPU-sim scores on C): crossing = the first save at or above the threshold whose next save is also
at or above it; a run that never crosses counts as its last save plus one K1 save. P-gpu saves sit at the first
rollout boundary at or after an S save count, so they are moved onto the S counts before the comparison;
equal medians are a tie. 0.90 is the prediction, 0.95 is report only.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path

THRESHOLDS = (0.90, 0.95)                    # the prediction, then report only
ONE_SAVE = 4_096_000                         # one K1 save, in transitions
ROLLOUT = 98_304                             # one P-gpu rollout: 24 steps of 4096 envs
FINAL_IDS = tuple(range(1430000, 1430150))   # the fresh span (amendment A4)
FOLLOWUP_IDS = tuple(range(1440000, 1440150))  # spec 14.4
REPLICATION_IDS = tuple(range(1450000, 1450150))  # spec 15.6
SPANS = {"final": FINAL_IDS, "followup": FOLLOWUP_IDS, "replication": REPLICATION_IDS}
SEEDS = (0, 1, 2)
ARMS = ("S-mlp", "S-gru", "P-gpu", "P-sim")
TOL = 1e-9                                   # float slack on the "within" comparisons
S_CKPT = re.compile(r"ckpt-\d{6}")
S_SNAP = re.compile(r"snap-\d{6}")
P_CKPT = re.compile(r"ckpt-\d{12}")
PARKED_GP = 0.90                                # a timeout at or above this goal progress is "parked" (spec 14.11)
F1_DROP = 15                                    # F1: final successes may drop at most 15 of 150 (spec 14.11)
CONTROL_BANDS = (45, 225)                       # the control collapse bands (spec 14.12)
THREE = {"seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100, "f3_margin": 45}
TWO = {"seeds": (1, 2), "f1_need": 2, "f2_total": 240, "f2_seed": 100, "f3_margin": 30}
G = {"arm": "S-gru-nosucc", "seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100, "f3_margin": 45}
M = {"arm": "S-mlp-nosucc-clu", "seeds": (1, 2), "f1_need": 2, "f2_total": 240, "f2_seed": 100, "f3_margin": 30}
R = {"arm": "S-mlp-nosucc", "seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100, "f3_margin": 45}
M4_DIFF = 15                                        # M4: |cluster - rented| per seed (spec 15.8)
PAIR_BANDS = (30, 150)                              # the cluster-pair collapse bands of 300 (spec 15.16)
PGPU_MEDIAN_090 = 2_461_696                         # the P-gpu median 0.90 crossing (spec 15.17)
WHY_FAIL = ("stopped", "late")
WHY_SKIP = ("node", "provider", "queue", "budget")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def crossing(gps, thr):
    """Index of the first value >= thr whose next value is also >= thr; None if there is none."""
    for i in range(len(gps) - 1):
        if gps[i] >= thr and gps[i + 1] >= thr:
            return i
    return None


def transitions_to(curve, thr) -> dict:
    """curve = rows {transitions, gp, wall_s} in transitions order -> {crossed, index, transitions, wall_s}."""
    i = crossing([r["gp"] for r in curve], thr)
    if i is None:
        return {"crossed": False, "index": None, "transitions": curve[-1]["transitions"] + ONE_SAVE,
                "wall_s": None}
    return {"crossed": True, "index": i, "transitions": curve[i]["transitions"], "wall_s": curve[i]["wall_s"]}


def ordered(rows) -> list:
    """The rows in transitions order; ValueError if two rows share a transition count."""
    out = sorted(rows, key=lambda r: r["transitions"])
    for a, b in itertools.pairwise(out):
        if a["transitions"] == b["transitions"]:
            raise ValueError(f"two saves at {a['transitions']} transitions")
    return out


def merge(a, b) -> list:
    """Two curves as one, in transitions order. A count in both keeps a's row; its gp must be the same in b."""
    out = {r["transitions"]: r for r in a}
    for r in b:
        if r["transitions"] not in out:
            out[r["transitions"]] = r
        elif out[r["transitions"]]["gp"] != r["gp"]:
            raise ValueError(f"the two runs disagree at {r['transitions']} transitions")
    return [out[t] for t in sorted(out)]


def align(curve, grid) -> list:
    """P-gpu rows on the S save counts: transitions -> the largest grid count <= it, the old value in "raw".

    ValueError if there is no such count or it is a whole rollout or more below the row.
    """
    out = []
    for r in curve:
        below = [g for g in grid if g <= r["transitions"]]
        if not below or r["transitions"] - max(below) >= ROLLOUT:
            raise ValueError(f"P-gpu save at {r['transitions']} transitions matches no S save count")
        out.append({**r, "transitions": max(below), "raw": r["transitions"]})
    return out


def verdict3(s, p) -> str:
    """pass if the median of s is lower than the median of p, tie if equal, else fail."""
    ms, mp = statistics.median(s), statistics.median(p)
    return "pass" if ms < mp else "tie" if ms == mp else "fail"


def within(a, b, limit) -> bool:
    return abs(a - b) <= limit + TOL


def prediction2(finals, bests) -> dict:
    """Per seed: final within 0.10 of best-on-C (both on the fresh span); pass = at least 2 seeds."""
    ok = [within(f, b, 0.10) for f, b in zip(finals, bests, strict=True)]
    return {"within": ok, "pass": sum(ok) >= 2}


def prediction4(gru, mlp) -> dict:
    """Median S-gru final minus median S-mlp final; pass = within +-0.10."""
    mg, mm = statistics.median(gru), statistics.median(mlp)
    return {"median_gru": mg, "median_mlp": mm, "diff": mg - mm, "pass": within(mg, mm, 0.10)}


def prediction5(pairs) -> dict:
    """pairs = [(name, pybullet gp, gpusim gp)]; pass = every pair within 0.05; failures = the other names."""
    failures = [name for name, pb, gs in pairs if not within(pb, gs, 0.05)]
    return {"failures": failures, "pass": not failures}


def check_rows(rows, lids=FINAL_IDS) -> list:
    """The final-test rows; ValueError if a row is not on lids or two rows have the same key."""
    seen = set()
    for r in rows:
        key = (r["arm"], r["seed"], r["pick"], r["sim"])
        if list(r["lids"]) != list(lids):
            raise ValueError(f"row {key} is not on {lids[0]}-{lids[-1]}")
        if key in seen:
            raise ValueError(f"row {key} appears twice")
        seen.add(key)
    return rows


def final_gp(rows, arm, seed, pick, sim) -> float:
    hit = [r for r in rows if (r["arm"], r["seed"], r["pick"], r["sim"]) == (arm, seed, pick, sim)]
    if len(hit) != 1:
        raise ValueError(f"{len(hit)} final-test rows for {(arm, seed, pick, sim)}")
    return float(hit[0]["gp"])


def tally(row) -> dict:
    """One FINAL row -> {n, success, parked, collision, other_timeout, gp}.

    parked = an outcome "timeout" with gps[i] >= PARKED_GP (no TOL); the other outcomes split by name.
    ValueError on a broken row: an unknown outcome, or gps/outcomes/lids of different lengths.
    """
    key = (row["arm"], row["seed"], row["pick"], row["sim"])
    outcomes, gps, lids = row["outcomes"], row["gps"], row["lids"]
    if len(gps) != len(outcomes) or len(lids) != len(outcomes):
        raise ValueError(f"row {key} has {len(gps)} gps for {len(outcomes)} outcomes")
    counts = {"success": 0, "parked": 0, "collision": 0, "other_timeout": 0}
    for o, g in zip(outcomes, gps):
        if o == "success":
            counts["success"] += 1
        elif o == "collision":
            counts["collision"] += 1
        elif o == "timeout":
            counts["parked" if g >= PARKED_GP else "other_timeout"] += 1
        else:
            raise ValueError(f"row {key} has outcome {o}")
    return {"n": len(outcomes), **counts, "gp": float(row["gp"])}


def f1(finals, bests, need) -> dict:
    """F1 per run: the final successes are within F1_DROP of the best-on-C successes."""
    ok = [f >= b - F1_DROP for f, b in zip(finals, bests, strict=True)]
    return {"ok": ok, "pass": sum(ok) >= need}


def f2(finals, total_min, seed_min) -> dict:
    """F2: the total successes reach total_min and every seed reaches seed_min."""
    total = sum(finals)
    return {"total": total, "pass": total >= total_min and min(finals) >= seed_min}


def f3(variant, pgpu, margin) -> dict:
    """F3: the variant total is within the one-sided margin of the P-gpu total."""
    return {"diff": variant - pgpu, "pass": variant >= pgpu - margin}


def control_reading(total) -> str:
    """The control collapse band of a total: <= 45, 46-225, or > 225 (spec 14.12)."""
    if total <= CONTROL_BANDS[0]:
        return "collapse repeated"
    if total <= CONTROL_BANDS[1]:
        return "collapse partly repeated"
    return "collapse did not repeat"


def wilson(k, n) -> list:
    """The Wilson score interval [lo, hi] of k/n with z = 1.96."""
    z = 1.96
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(centre - spread) / denom, (centre + spread) / denom]


def paired_diff(variant_rows, pgpu_rows) -> dict:
    """Per-course success difference of the variant rows over the P-gpu rows, with a 95% band.

    Both lists are FINAL rows on the same courses. d = the per-course difference of the success
    counts; diff = sum(d); half = 1.96 * stdev(d) * sqrt(len(d)); returns {diff, lo, hi}.
    """
    rows = list(variant_rows) + list(pgpu_rows)
    if any(list(r["lids"]) != list(rows[0]["lids"]) for r in rows):
        raise ValueError("paired rows are on different courses")

    def successes(rs, j):
        return sum(1 for r in rs if r["outcomes"][j] == "success")

    d = [successes(variant_rows, j) - successes(pgpu_rows, j) for j in range(len(rows[0]["lids"]))]
    diff = sum(d)
    half = 1.96 * statistics.stdev(d) * math.sqrt(len(d))
    return {"diff": diff, "lo": diff - half, "hi": diff + half}


def s_curve(run) -> list:
    """K1 saves and early snapshots of one S run, in transitions order, with their GPU-sim C score."""
    run = Path(run)
    walls = {}
    if (run / "log.jsonl").is_file():
        for line in (run / "log.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                walls[entry["iteration"]] = entry["wall_s"]
    rows, n_envs = [], None
    for d in sorted(run.iterdir()):
        if S_CKPT.fullmatch(d.name):
            meta = _read(d / "meta.json")
            n_envs = meta["cfg"]["n_envs"]
            rows.append({"label": d.name, "transitions": meta["transitions"],
                         "gp": _read(d / "score.json")["gp_mean"], "wall_s": meta["wall_s"]})
    for d in sorted(run.iterdir()):
        if S_SNAP.fullmatch(d.name):
            it = int(d.name[5:])
            rows.append({"label": d.name, "transitions": (it + 1) * n_envs,
                         "gp": _read(d / "score.json")["gp_mean"], "wall_s": walls.get(it)})
    return ordered(rows)


def p_curve(run) -> list:
    """The saves of one P-gpu run, in transitions order, with their GPU-sim C score."""
    rows = []
    for d in sorted(Path(run).iterdir()):
        if P_CKPT.fullmatch(d.name):
            t = _read(d / "training.json")
            rows.append({"label": d.name, "transitions": t["transitions"],
                         "gp": _read(d / "score.json")["gp_mean"], "wall_s": t["wall_s"]})
    return ordered(rows)


def psim_curve(c_dir, train_dir) -> list:
    """The phase-12 P-sim saves that were flown on C (PyBullet), in transitions order."""
    rows = []
    for d in sorted(Path(c_dir).iterdir()):
        if (d / "goal_progress.json").is_file():
            t = _read(Path(train_dir) / d.name / "training.json")
            rows.append({"label": d.name, "transitions": t["sim_transitions"],
                         "gp": _read(d / "goal_progress.json")["ppo+subgoal"]["mean_gp"],
                         "wall_s": t["wall_seconds"]})
    return ordered(rows)


def select_se(select) -> float:
    """The C standard error of the best-on-C save in one select_part2.py output."""
    return float(next(r["se"] for r in select["rows"] if r["label"] == select["best_on_c"]))


def build(runs, select_dir, final_path, psim_c, psim_train, seeds=SEEDS) -> dict:
    runs, select_dir = Path(runs), Path(select_dir)
    rows = check_rows(_read(final_path)["rows"])
    curves = {"S-mlp": [s_curve(runs / f"mlp-s{s}") for s in seeds],
              "S-gru": [s_curve(runs / f"gru-s{s}") for s in seeds]}
    grid = sorted({r["transitions"] for c in curves["S-mlp"] for r in c})
    curves["P-gpu"] = [align(merge(p_curve(runs / f"ppo-s{s}"), p_curve(runs / f"ppo-snap-s{s}")), grid)
                       for s in seeds]
    psim = [psim_curve(Path(psim_c) / f"psim-s{s}", Path(psim_train) / f"psim-s{s}") for s in seeds]
    p3 = {}
    for thr in THRESHOLDS:
        per = {arm: [transitions_to(c, thr) for c in cs] for arm, cs in curves.items()}
        for hit, c in zip(per["P-gpu"], curves["P-gpu"], strict=True):
            hit["raw"] = c[hit["index"]]["raw"] if hit["crossed"] else None
        medians = {arm: statistics.median(h["transitions"] for h in hits) for arm, hits in per.items()}
        per["P-sim"] = [transitions_to(c, thr) for c in psim]
        for hit in per["P-sim"]:
            if not hit["crossed"]:
                hit["transitions"] = None  # reported only: no budget rule is set for P-sim
        p3[str(thr)] = {"runs": per, "median": medians,
                        "verdict": verdict3([h["transitions"] for h in per["S-mlp"]],
                                            [h["transitions"] for h in per["P-gpu"]])}

    def gps(arm, pick, sim):
        return [final_gp(rows, arm, s, pick, sim) for s in seeds]

    p2 = prediction2(gps("S-mlp", "final", "pybullet"), gps("S-mlp", "best_on_c", "pybullet"))
    p2["final"] = gps("S-mlp", "final", "pybullet")
    p2["best_on_c"] = gps("S-mlp", "best_on_c", "pybullet")
    p2["se"] = [select_se(_read(select_dir / f"mlp-s{s}.json")) for s in seeds]
    p4 = prediction4(gps("S-gru", "final", "pybullet"), gps("S-mlp", "final", "pybullet"))
    pairs = [(f"{arm} s{s}", final_gp(rows, arm, s, "final", "pybullet"), final_gp(rows, arm, s, "final", "gpusim"))
             for arm in ARMS for s in seeds]
    p5 = prediction5(pairs)
    p5["pairs"] = [{"name": n, "pybullet": pb, "gpusim": gs} for n, pb, gs in pairs]
    finals = [{k: r[k] for k in ("arm", "seed", "pick", "sim", "label", "gp")} for r in rows]
    return {"span": [FINAL_IDS[0], FINAL_IDS[-1]], "seeds": list(seeds), "p2": p2, "p3": p3,
            "p3_supported": p5["pass"], "p4": p4, "p5": p5, "finals": finals}


def _word(ok) -> str:
    return "PASS" if ok else "FAIL"


def render(result) -> list:
    """The printed table, one string per line."""
    seeds = result["seeds"]
    lines = [f"FINAL TEST span {result['span'][0]}-{result['span'][1]} (PyBullet unless marked)"]
    for r in result["finals"]:
        lines.append(f"FLIGHT {r['arm']} s{r['seed']} {r['pick']} {r['sim']} {r['label']} gp={r['gp']:.4f}")
    p2 = result["p2"]
    for i, s in enumerate(seeds):
        lines.append(f"P2 S-mlp s{s}: final {p2['final'][i]:.4f} best_on_c {p2['best_on_c'][i]:.4f} "
                     f"within 0.10: {p2['within'][i]} (best_on_c C se {p2['se'][i]:.4f})")
    lines.append(f"P2 no collapse: {_word(p2['pass'])} ({sum(p2['within'])} of {len(seeds)} seeds within 0.10)")
    for thr, block in result["p3"].items():
        for arm in ARMS:
            for s, hit in zip(seeds, block["runs"][arm], strict=True):
                raw = f" raw {hit['raw']}" if arm == "P-gpu" else ""
                lines.append(f"P3 {thr} {arm} s{s}: {'crossed' if hit['crossed'] else 'never'} "
                             f"transitions {hit['transitions']}{raw} wall_s {hit['wall_s']}")
        m = block["median"]
        lines.append(f"P3 {thr} median transitions: S-mlp {m['S-mlp']} S-gru {m['S-gru']} P-gpu {m['P-gpu']}")
        note = "the prediction" if thr == str(THRESHOLDS[0]) else "report only"
        lines.append(f"P3 {thr} S-mlp vs P-gpu ({note}): {block['verdict'].upper()}")
    if not result["p3_supported"]:
        lines.append("P3 GPU-sim result is UNSUPPORTED: prediction 5 failed; rescore prediction 3 on PyBullet "
                     "saves (plan T17, last step)")
    p4 = result["p4"]
    lines.append(f"P4 GRU vs MLP: median S-gru {p4['median_gru']:.4f} - median S-mlp {p4['median_mlp']:.4f} = "
                 f"{p4['diff']:+.4f} (limit 0.10): {_word(p4['pass'])}")
    p5 = result["p5"]
    for pair in p5["pairs"]:
        lines.append(f"P5 {pair['name']}: pybullet {pair['pybullet']:.4f} gpusim {pair['gpusim']:.4f} "
                     f"diff {pair['pybullet'] - pair['gpusim']:+.4f}")
    lines.append(f"P5 sim-to-sim gap (limit 0.05): {_word(p5['pass'])} failures: {', '.join(p5['failures']) or 'none'}")
    return lines


def verdicts(rows, rule, arm="S-mlp-nosucc") -> dict:
    """F1-F3 of one rule (THREE, TWO, G, M or R) on the PyBullet rows of arm against P-gpu."""
    S = list(rule["seeds"])

    def get(arm, pick, seed):
        hit = [r for r in rows if (r["arm"], r["seed"], r["pick"], r["sim"]) == (arm, seed, pick, "pybullet")]
        if len(hit) != 1:
            raise ValueError(f"{len(hit)} follow-up rows for {(arm, seed, pick, 'pybullet')}")
        return hit[0]

    fin = [tally(get(arm, "final", s))["success"] for s in S]
    best = [tally(get(arm, "best_on_c", s))["success"] for s in S]
    gp = [(get(arm, "final", s)["gp"], get(arm, "best_on_c", s)["gp"]) for s in S]
    pg = [tally(get("P-gpu", "final", s))["success"] for s in S]
    return {"evaluated": True, "seeds": S,
            "f1": f1(fin, best, rule["f1_need"]),
            "f1_gp": [within(a, b, 0.10) for a, b in gp],
            "f2": f2(fin, rule["f2_total"], rule["f2_seed"]),
            "f3": f3(sum(fin), sum(pg), rule["f3_margin"]),
            "final": fin, "best_on_c": best, "pgpu": pg}


def arm_state(seeds, present, absent) -> str:
    """The state of one arm's seeds: evaluated, fail, or not evaluated.

    present = the seeds flown; absent = [{seed, why}] with why in WHY_FAIL or WHY_SKIP.
    ValueError on an unexplained absent set (unknown why, an absent seed also flown, or a missing
    seed that no entry in absent accounts for).
    """
    for a in absent:
        if a["why"] not in WHY_FAIL and a["why"] not in WHY_SKIP:
            raise ValueError(f"absent seed {a['seed']} has unknown reason {a['why']}")
    if any(a["seed"] in present for a in absent):
        raise ValueError(f"absent seed(s) {sorted(a['seed'] for a in absent)} are also in present")
    if set(present) | {a["seed"] for a in absent} != set(seeds):
        raise ValueError("present and the absent entries do not cover exactly the arm's seeds")
    if not absent:
        return "evaluated"
    if any(a["why"] in WHY_FAIL for a in absent):
        return "fail"
    return "not evaluated"


def m4(clu, rented) -> dict:
    """M4 per seed: the cluster-minus-rented success difference; pass = every |diff| <= M4_DIFF."""
    diffs = [c - r for c, r in zip(clu, rented, strict=True)]
    return {"diffs": diffs, "pass": all(abs(d) <= M4_DIFF for d in diffs)}


def pair_reading(total) -> str:
    """The cluster-pair collapse band of a total of 300: <= 30, 31-150, or > 150 (spec 15.16)."""
    if total <= PAIR_BANDS[0]:
        return "collapse repeated"
    if total <= PAIR_BANDS[1]:
        return "collapse partly repeated"
    return "not interpretable"


def w1(hits) -> dict:
    """W1: each cluster run crosses 0.90 in fewer than PGPU_MEDIAN_090 transitions; pass = all."""
    ok = [h["crossed"] and h["transitions"] < PGPU_MEDIAN_090 for h in hits]
    return {"ok": ok, "pass": all(ok)}


def build_followup(final_path, runs="", run_list="") -> dict:
    """The follow-up table on the 1440000-1440149 span (spec 14.4); it reads only, it flies nothing."""
    rows = check_rows(_read(final_path)["rows"], SPANS["followup"])

    def finals(arm):
        return [r for r in rows if (r["arm"], r["pick"], r["sim"]) == (arm, "final", "pybullet")]

    counting = sorted({r["seed"] for r in finals("S-mlp-nosucc")})
    three = verdicts(rows, THREE) if counting == [0, 1, 2] else {"evaluated": False}
    two = verdicts(rows, TWO) if counting == [0, 1, 2] else {"evaluated": False}
    totals = {}
    for arm in ("S-mlp-nosucc", "S-mlp", "P-gpu", "P-sim"):
        t = [tally(r) for r in sorted(finals(arm), key=lambda r: r["seed"])]
        if t:
            k, n = sum(x["success"] for x in t), sum(x["n"] for x in t)
            totals[arm] = {"per_seed": [x["success"] for x in t], "success": k, "n": n, "ci": wilson(k, n)}
    control = {"total": totals["S-mlp"]["success"], "reading": control_reading(totals["S-mlp"]["success"])}
    paired = paired_diff(finals("S-mlp-nosucc"), finals("P-gpu"))
    sentence = bool(three["evaluated"] and three["f1"]["pass"] and three["f2"]["pass"]
                    and control["reading"] == "collapse repeated")
    depends = bool(three["evaluated"] and two["evaluated"]
                   and any(three[kk]["pass"] != two[kk]["pass"] for kk in ("f1", "f2", "f3")))
    gap = []
    for g in rows:
        if (g["pick"], g["sim"]) != ("final", "gpusim"):
            continue
        pb = [r for r in rows if (r["arm"], r["seed"], r["pick"], r["sim"])
              == (g["arm"], g["seed"], "final", "pybullet")]
        if len(pb) != 1:
            continue
        p = pb[0]
        gap.append({"name": f"{g['arm']} s{g['seed']}", "pybullet": float(p["gp"]), "gpusim": float(g["gp"]),
                    "success_pybullet": tally(p)["success"], "success_gpusim": tally(g)["success"],
                    "within": within(float(p["gp"]), float(g["gp"]), 0.05)})
    curves = []
    if runs and run_list:
        for entry in _read(run_list)["rows"]:
            if entry["arm"] == "S-mlp-nosucc":
                curves.append({"run": entry["run"],
                               **transitions_to(s_curve(Path(runs) / entry["run"]), 0.90)})
    return {"span": [SPANS["followup"][0], SPANS["followup"][-1]],
            "rows": [{**{k: r[k] for k in ("arm", "seed", "pick", "sim", "label")}, **tally(r)} for r in rows],
            "counting": counting, "three": three, "two": two, "totals": totals, "control": control,
            "paired": paired, "sentence": sentence, "depends_on_seed0": depends, "gap": gap, "curves": curves}


def render_followup(result) -> list:
    """The printed follow-up table, one string per line."""
    span = result["span"]
    lines = [f"FOLLOWUP span {span[0]}-{span[1]} (PyBullet unless marked)"]
    for r in result["rows"]:
        lines.append(f"ROW {r['arm']} s{r['seed']} {r['pick']} {r['sim']} {r['label']} "
                     f"success={r['success']}/{r['n']} parked={r['parked']} collision={r['collision']} "
                     f"other_timeout={r['other_timeout']} gp={r['gp']:.4f}")
    for arm, t in result["totals"].items():
        lines.append(f"TOTAL {arm} final: {t['success']}/{t['n']} (95% {t['ci'][0]:.3f}-{t['ci'][1]:.3f}) "
                     f"per seed {' '.join(map(str, t['per_seed']))}")
    lines.append(f"CONTROL S-mlp final: {result['control']['total']} -> {result['control']['reading']}")
    d = result["paired"]
    lines.append(f"PAIRED S-mlp-nosucc minus P-gpu: {d['diff']:+d} (95% {d['lo']:+.1f} to {d['hi']:+.1f})")
    for name, block in (("three-seed", result["three"]), ("two-seed", result["two"])):
        if not block["evaluated"]:
            lines.append(f"{name}: not evaluated (n < 3)")
            continue
        lines.append(f"{name} F1 no collapse (final >= best_on_c - 15): {_word(block['f1']['pass'])} "
                     f"final {block['final']} best_on_c {block['best_on_c']}")
        lines.append(f"{name} F1 goal progress within 0.10 (supporting): {block['f1_gp']}")
        lines.append(f"{name} F2 final policy works: {_word(block['f2']['pass'])} total {block['f2']['total']}")
        lines.append(f"{name} F3 within 0.10 of P-gpu (read with F2): {_word(block['f3']['pass'])} "
                     f"diff {block['f3']['diff']:+d}")
    lines.append(f"SENTENCE no-late-collapse allowed: {result['sentence']}")
    lines.append(f"THREE-SEED VERDICT DEPENDS ON SEED 0: {result['depends_on_seed0']}")
    for g in result["gap"]:
        lines.append(f"GAP {g['name']}: pybullet {g['pybullet']:.4f} gpusim {g['gpusim']:.4f} "
                     f"diff {g['pybullet'] - g['gpusim']:+.4f} success {g['success_pybullet']} vs "
                     f"{g['success_gpusim']} (limit 0.05, report only: {_word(g['within'])})")
    for c in result["curves"]:
        lines.append(f"CURVE {c['run']} 0.9: {'crossed' if c['crossed'] else 'never'} "
                     f"transitions {c['transitions']} wall_s {c['wall_s']}")
    return lines


def cost_row(run_dir) -> dict:
    """The cost row of one new run: final-save cost, held-out rms_step7, and the 0.90/0.95 crossings."""
    run = Path(run_dir)
    meta = _read(run / "ckpt-074999" / "meta.json")
    rms = {g: v["rms_step7"] for g, v in _read(run / "ckpt-074999" / "wm_heldout.json").items()}
    snaps = [d for d in run.iterdir() if S_SNAP.fullmatch(d.name)]
    if not snaps or not all((d / "score.json").is_file() for d in snaps):
        hits = {str(t): "not scored" for t in THRESHOLDS}
    else:
        curve = s_curve(run)
        hits = {str(t): transitions_to(curve, t) for t in THRESHOLDS}
    return {"run": run.name, "transitions": meta["transitions"], "wall_s": meta["wall_s"],
            "imagined": meta["imagined"], "rms_step7": rms, **hits}


def build_replication(final_path, run_list, runs="") -> dict:
    """The replication table on the 1450000-1450149 span (spec 15); it reads only, it flies nothing."""
    data = _read(final_path)
    span = data.get("meta", {}).get("span")
    if span != "replication":
        raise ValueError(f"the file is of span {span}")
    rows = check_rows(data["rows"], SPANS["replication"])
    lst = _read(run_list)
    entries, absent = lst["rows"], lst.get("absent", [])
    for a in absent:
        if a["arm"] not in (G["arm"], M["arm"]):
            raise ValueError(f"absent lists {a['arm']} but only the two new arms may be absent")
        if a["why"] == "budget" and a["arm"] != M["arm"]:
            raise ValueError(f"absent {a['arm']} s{a['seed']}: only a cluster run may be left out by the budget")

    def finals(arm):
        return [r for r in rows if (r["arm"], r["pick"], r["sim"]) == (arm, "final", "pybullet")]

    def succ(arm, seed):
        return tally(next(r for r in finals(arm) if r["seed"] == seed))["success"]

    g_state = arm_state(G["seeds"], {r["seed"] for r in finals(G["arm"])},
                        [a for a in absent if a["arm"] == G["arm"]])
    m_state = arm_state(M["seeds"], {r["seed"] for r in finals(M["arm"])},
                        [a for a in absent if a["arm"] == M["arm"]])
    have = {(r["arm"], r["seed"]) for r in rows if (r["pick"], r["sim"]) == ("final", "pybullet")}
    for e in entries:
        if (e["arm"], e["seed"]) not in have:
            raise ValueError(f"no final PyBullet row of {e['arm']} seed {e['seed']}")
    g = {"state": g_state, **verdicts(rows, G, G["arm"])} if g_state == "evaluated" \
        else {"state": g_state, "evaluated": False}
    m = {"state": m_state, **verdicts(rows, M, M["arm"])} if m_state == "evaluated" \
        else {"state": m_state, "evaluated": False}
    r = {"state": "evaluated", **verdicts(rows, R, R["arm"])}
    m4r = {"state": m_state}
    if m_state == "evaluated":
        m4r.update(m4([succ(M["arm"], s) for s in M["seeds"]], [succ(R["arm"], s) for s in M["seeds"]]))
    totals = {}
    for arm in (G["arm"], M["arm"], R["arm"], "S-mlp", "S-gru", "P-gpu", "P-sim"):
        fr = sorted(finals(arm), key=lambda x: x["seed"])
        t = [tally(x) for x in fr]
        if t:
            k, n = sum(x["success"] for x in t), sum(x["n"] for x in t)
            totals[arm] = {"seeds": [x["seed"] for x in fr], "per_seed": [x["success"] for x in t],
                           "success": k, "n": n, "ci": wilson(k, n)}
    controls = {a: {"total": totals[a]["success"], "reading": control_reading(totals[a]["success"])}
                for a in ("S-mlp", "S-gru")}
    pair_total = sum(succ("S-mlp", s) for s in (1, 2))
    pair = {"total": pair_total, "reading": pair_reading(pair_total)}
    paired = []
    for arm in (G["arm"], M["arm"], R["arm"]):
        va = finals(arm)
        if va:
            pg = [p for p in finals("P-gpu") if p["seed"] in {x["seed"] for x in va}]
            paired.append({"name": f"{arm} minus P-gpu", **paired_diff(va, pg)})
    common = {x["seed"] for x in finals(G["arm"])} & {x["seed"] for x in finals(R["arm"])}
    if common:
        paired.append({"name": f"{G['arm']} minus {R['arm']}",
                       **paired_diff([x for x in finals(G["arm"]) if x["seed"] in common],
                                     [x for x in finals(R["arm"]) if x["seed"] in common])})
    gru_sentence = bool(g_state == "evaluated" and g["f1"]["pass"] and g["f2"]["pass"]
                        and controls["S-gru"]["reading"] == "collapse repeated")
    cluster_sentence = bool(m_state == "evaluated" and m["f1"]["pass"] and m["f2"]["pass"]
                            and pair["reading"] == "collapse repeated")
    gap = []
    for x in rows:
        if (x["pick"], x["sim"]) != ("final", "gpusim"):
            continue
        pb = [r for r in rows
              if (r["arm"], r["seed"], r["pick"], r["sim"]) == (x["arm"], x["seed"], "final", "pybullet")]
        if len(pb) != 1:
            continue
        p = pb[0]
        gap.append({"name": f"{x['arm']} s{x['seed']}", "pybullet": float(p["gp"]), "gpusim": float(x["gp"]),
                    "success_pybullet": tally(p)["success"], "success_gpusim": tally(x)["success"],
                    "within": within(float(p["gp"]), float(x["gp"]), 0.05)})
    cost, cluster = [], []
    if runs:
        for e in entries:
            if e["arm"] in (G["arm"], M["arm"]):
                c = cost_row(Path(runs) / e["run"])
                cost.append(c)
                if e["arm"] == M["arm"]:
                    cluster.append(c)
    if m_state != "evaluated":
        w1r = {"state": m_state}
    elif not runs:
        w1r = {"state": "not read"}
    elif any(c["0.9"] == "not scored" for c in cluster):
        w1r = {"state": "not evaluated (budget)"}
    else:
        hits = [transitions_to(s_curve(Path(runs) / e["run"]), 0.90) for e in entries if e["arm"] == M["arm"]]
        w1r = {"state": "evaluated", **w1(hits)}
    return {"span": [SPANS["replication"][0], SPANS["replication"][-1]],
            "rows": [{**{k: x[k] for k in ("arm", "seed", "pick", "sim", "label")}, **tally(x)} for x in rows],
            "absent": absent, "totals": totals, "G": g, "M": m, "R": r, "m4": m4r, "controls": controls,
            "pair": pair, "paired": paired, "gru_sentence": gru_sentence, "cluster_sentence": cluster_sentence,
            "gap": gap, "cost": cost, "w1": w1r}


def render_replication(result) -> list:
    """The printed replication table, one string per line."""
    span = result["span"]
    lines = [f"REPLICATION span {span[0]}-{span[1]} (PyBullet unless marked)"]
    for r in result["rows"]:
        lines.append(f"ROW {r['arm']} s{r['seed']} {r['pick']} {r['sim']} {r['label']} "
                     f"success={r['success']}/{r['n']} parked={r['parked']} collision={r['collision']} "
                     f"other_timeout={r['other_timeout']} gp={r['gp']:.4f}")
    for arm, t in result["totals"].items():
        lines.append(f"TOTAL {arm} final: {t['success']}/{t['n']} (95% {t['ci'][0]:.3f}-{t['ci'][1]:.3f}) "
                     f"seeds {t['seeds']} per seed {' '.join(map(str, t['per_seed']))}")
    g, m = result["G"], result["M"]

    def fail_or_skip(state, label, prefix, n_fail, n_seeds):
        if state == "fail":
            for i in range(1, n_fail + 1):
                lines.append(f"{prefix}{i}: FAIL (a run was stopped or late, spec 15.16 item 1)")
        elif state != "evaluated":
            lines.append(f"{label}: not evaluated (n < {n_seeds})")

    fail_or_skip(g["state"], "G1-G3", "G", 3, 3)
    if g["state"] == "evaluated":
        lines.append(f"G1 no collapse (final >= best_on_c - 15, 2 of 3 runs): {_word(g['f1']['pass'])} "
                     f"final {g['final']} best_on_c {g['best_on_c']}")
        lines.append(f"G2 final policy works (>= 360 of 450, each seed >= 100): "
                     f"{_word(g['f2']['pass'])} total {g['f2']['total']}")
        lines.append(f"G3 within 45 of P-gpu (read with G2): {_word(g['f3']['pass'])} diff {g['f3']['diff']:+d}")
    fail_or_skip(m["state"], "M1-M4, W1", "M", 4, 2)
    if m["state"] == "evaluated":
        lines.append(f"M1 no collapse (final >= best_on_c - 15, both runs): {_word(m['f1']['pass'])} "
                     f"final {m['final']} best_on_c {m['best_on_c']}")
        lines.append(f"M2 final policy works (>= 240 of 300, each seed >= 100): "
                     f"{_word(m['f2']['pass'])} total {m['f2']['total']}")
        lines.append(f"M3 within 30 of P-gpu seeds 1 and 2 (read with M2): {_word(m['f3']['pass'])} "
                     f"diff {m['f3']['diff']:+d}")
        lines.append(f"M4 no gross machine effect (cluster minus rented, at most 15 per seed): "
                     f"{_word(result['m4']['pass'])} diffs {result['m4']['diffs']}")
    rb = result["R"]
    lines.append(f"R1 final policy works (>= 360 of 450, each seed >= 100): "
                 f"{_word(rb['f2']['pass'])} total {rb['f2']['total']}")
    lines.append(f"R2 within 45 of P-gpu (read with R1): {_word(rb['f3']['pass'])} diff {rb['f3']['diff']:+d}")
    for arm in ("S-mlp", "S-gru"):
        c = result["controls"][arm]
        lines.append(f"CONTROL {arm} final: {c['total']} -> {c['reading']}")
    pair = result["pair"]
    lines.append(f"CONTROL cluster pair mlp-s1 + mlp-s2 final: {pair['total']} of 300 -> {pair['reading']}")
    for d in result["paired"]:
        lines.append(f"PAIRED {d['name']}: {d['diff']:+d} (95% {d['lo']:+.1f} to {d['hi']:+.1f})")
    lines.append(f"SENTENCE GRU no-late-collapse allowed: {result['gru_sentence']}")
    lines.append(f"SENTENCE cluster causal wording allowed: {result['cluster_sentence']}; "
                 "also needs the hardware/pool/image check of 15.16 item 5 (run sheet)")
    for x in result["gap"]:
        lines.append(f"GAP {x['name']}: pybullet {x['pybullet']:.4f} gpusim {x['gpusim']:.4f} "
                     f"diff {x['pybullet'] - x['gpusim']:+.4f} success {x['success_pybullet']} vs "
                     f"{x['success_gpusim']} (limit 0.05, report only: {_word(x['within'])})")
    w1 = result["w1"]
    if m["state"] != "not evaluated":
        if w1["state"] == "fail":
            lines.append("W1: FAIL (a run was stopped or late, spec 15.16 item 1)")
        elif w1["state"] == "not read":
            lines.append("W1: not read (no --runs)")
        elif w1["state"] == "not evaluated (budget)":
            lines.append("W1: not evaluated (budget)")
        else:
            lines.append(f"W1 cluster runs cross 0.90 below {PGPU_MEDIAN_090} transitions: "
                         f"{_word(w1['pass'])} {w1['ok']}")

    def hit(h):
        if h == "not scored":
            return "not scored"
        if h["crossed"]:
            return f"crossed at {h['transitions']} ({h['wall_s']} s)"
        return "never"

    for c in result["cost"]:
        rms = " ".join(f"{k}={v:.4f}" for k, v in c["rms_step7"].items())
        lines.append(f"COST {c['run']}: transitions {c['transitions']} wall_s {c['wall_s']:.0f} "
                     f"imagined {c['imagined']} rms_step7 {rms} 0.9 {hit(c['0.9'])} 0.95 {hit(c['0.95'])}")
    for a in result["absent"]:
        lines.append(f"ABSENT {a['arm']} s{a['seed']}: {a['why']}")
    return lines


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="phase 12r T17: predictions 2-5 and the table")
    p.add_argument("--runs", default="", help="holds mlp-sS, gru-sS, ppo-sS, ppo-snap-sS")
    p.add_argument("--select", default="", help="holds mlp-sS.json written by select_part2.py")
    p.add_argument("--final", required=True, help="the final-test flights json")
    p.add_argument("--span", required=True, choices=sorted(SPANS), help="the named course span")
    p.add_argument("--run-list", default="", help="the follow-up run list json (with --span followup)")
    p.add_argument("--psim-c", default="runs/phase12/c")
    p.add_argument("--psim-train", default="runs/phase12/train")
    p.add_argument("--out", default="", help="also write the result as json here")
    a = p.parse_args(argv)
    if a.span == "final":
        if not a.runs or not a.select:
            raise ValueError("--span final needs --runs and --select")
        result = build(a.runs, a.select, a.final, a.psim_c, a.psim_train)
        for line in render(result):
            print(line)
    elif a.span == "replication":
        if not a.run_list:
            raise ValueError("--span replication needs --run-list")
        result = build_replication(a.final, a.run_list, a.runs)
        for line in render_replication(result):
            print(line)
    else:
        result = build_followup(a.final, a.runs, a.run_list)
        for line in render_followup(result):
            print(line)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
