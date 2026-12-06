# Task: phase 12r Part 2 T17: `scripts/p12r/final_part2.py`

Create exactly ONE new file: `scripts/p12r/final_part2.py`. Do not create, edit or delete any other file. Do not
edit `tests/`, `docs/`, `data/`, `runs/`, `.claude/` or any other file in `scripts/`. Do not run pytest; do not
install anything. Keep LF line endings. The red tests are already in the tree
(`tests/test_sm_final_part2.py`); do not edit them; the reviewer runs them.

**HOW TO WORK.** Write the file below exactly, character for character, with one `write` tool call. Do not
explore the repo, do not "improve", rename, reorder or simplify anything, do not add imports. Then run
`python3 -c "import ast; ast.parse(open('scripts/p12r/final_part2.py').read())"`, fix only a syntax error if
one is reported, and stop.

## The file `scripts/p12r/final_part2.py`
```python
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

Prediction 3 (GPU-sim scores on C): crossing = the first save at or above the threshold whose next save is also
at or above it; a run that never crosses counts as its last save plus one K1 save. P-gpu saves sit at the first
rollout boundary at or after an S save count, so they are moved onto the S counts before the comparison;
equal medians are a tie. 0.90 is the prediction, 0.95 is report only.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import statistics
import sys
from pathlib import Path

THRESHOLDS = (0.90, 0.95)                    # the prediction, then report only
ONE_SAVE = 4_096_000                         # one K1 save, in transitions
ROLLOUT = 98_304                             # one P-gpu rollout: 24 steps of 4096 envs
FINAL_IDS = tuple(range(1430000, 1430150))   # the fresh span (amendment A4)
SEEDS = (0, 1, 2)
ARMS = ("S-mlp", "S-gru", "P-gpu", "P-sim")
TOL = 1e-9                                   # float slack on the "within" comparisons
S_CKPT = re.compile(r"ckpt-\d{6}")
S_SNAP = re.compile(r"snap-\d{6}")
P_CKPT = re.compile(r"ckpt-\d{12}")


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


def check_rows(rows) -> list:
    """The final-test rows; ValueError if a row is not on the fresh span or two rows have the same key."""
    seen = set()
    for r in rows:
        key = (r["arm"], r["seed"], r["pick"], r["sim"])
        if list(r["lids"]) != list(FINAL_IDS):
            raise ValueError(f"row {key} is not on {FINAL_IDS[0]}-{FINAL_IDS[-1]}")
        if key in seen:
            raise ValueError(f"row {key} appears twice")
        seen.add(key)
    return rows


def final_gp(rows, arm, seed, pick, sim) -> float:
    hit = [r for r in rows if (r["arm"], r["seed"], r["pick"], r["sim"]) == (arm, seed, pick, sim)]
    if len(hit) != 1:
        raise ValueError(f"{len(hit)} final-test rows for {(arm, seed, pick, sim)}")
    return float(hit[0]["gp"])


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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="phase 12r T17: predictions 2-5 and the table")
    p.add_argument("--runs", required=True, help="holds mlp-sS, gru-sS, ppo-sS, ppo-snap-sS")
    p.add_argument("--select", required=True, help="holds mlp-sS.json written by select_part2.py")
    p.add_argument("--final", required=True, help="the final-test flights json")
    p.add_argument("--psim-c", default="runs/phase12/c")
    p.add_argument("--psim-train", default="runs/phase12/train")
    p.add_argument("--out", default="", help="also write the result as json here")
    a = p.parse_args(argv)
    result = build(a.runs, a.select, a.final, a.psim_c, a.psim_train)
    for line in render(result):
        print(line)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```


## Acceptance (checked by the reviewer, not by you)
- `git status --short` shows exactly one new path, `scripts/p12r/final_part2.py`.
- The file equals the block above byte for byte (LF line endings, one trailing newline).
- `tests/test_sm_final_part2.py`: 55 passed.
