"""Phase 12r Part 2 T17: the final-test flights, flown once, into FINAL.json for final_part2.py.

    python scripts/p12r/final_fly.py --runs RUNS --select SELECT_DIR --final FINAL.json --sim pybullet
        [--psim-train runs/phase12/train] [--workers 24] --span final|followup
    python scripts/p12r/final_fly.py --runs RUNS --select SELECT_DIR --final FINAL.json --sim gpusim
        [--psim-train runs/phase12/train] [--device cuda] --span final|followup

Spec section 5 and amendment A4. `--sim pybullet` flies 24 saves on 1430000-1430149 in PyBullet: per S run
(RUNS/mlp-sS, RUNS/gru-sS) the three picks final, best_on_c and median_of_last3 named in SELECT_DIR/mlp-sS.json
and SELECT_DIR/gru-sS.json (select_part2.py output); per P-gpu run the last save of RUNS/ppo-sS (the largest
`ckpt-<12 digits>`); per P-sim run PSIM_TRAIN/psim-sS/ckpt-final. `--sim gpusim` flies the 12 finals on the same
courses in the GPU simulator, and refuses to start until all 24 PyBullet rows are in FINAL.json.

FINAL.json = {"rows": [{arm, seed, pick, sim, label, gp, lids, gps, outcomes}, ...]}; it is rewritten after
every row, so a killed job continues where it stopped. A stored row is never flown again. When two picks of a
run are the same save, the save is flown once and its flights are copied into the second row. A stored row that
is not one of the rows this call would make (other save, other courses, unknown key) stops the tool: it never
drops a row.

`--span followup` (spec 14.5) flies the follow-up runs on 1440000-1440149 into the same FINAL.json, with three
extra inputs: `--run-list` (a json file {"rows": [{arm, seed, kind, root, run, labels}, ...]} naming the 12 runs
in flight order, labels "select" or a literal {pick: label} map checked against `--reference`, the FINAL.json of
the span the run list was committed with), and `--commit` (the commit of the flight code that flies). The file
gains a stamp: {"meta": {"span": "followup", "pybullet": {commit, workers, host}, "gpusim": {commit, host}},
"rows": [...]}; host is $SLURM_JOB_PARTITION or "pc". A stored file with a different stamp (other commit,
workers or host for the same sim) or without a stamp stops the tool; a stamped file is never continued by
`--span final`, which still writes {"rows": [...]} with no meta.

`--span replication` (spec 15.6) flies the 20 replication runs (spec 15.7) on 1450000-1450149: 36 PyBullet rows
(5 select arms x 3 picks + 15 literal finals) and 20 gpusim finals, stamped like the follow-up file. Its
per-arm rules (REPLICATION_RULES) fix each arm's run name, kind, root, select/literal labels and the save
variant (cfg arm and no_success_term) that every save must be, checked against the save's own meta.json:
S-gru-nosucc rent-gru-sS-nosucc (gru, nosucc, select), S-mlp-nosucc-clu clu-mlp-sS-nosucc (mlp, nosucc,
select), S-mlp-nosucc rent-mlp-sS-nosucc (mlp, nosucc, literal), S-mlp mlp-sS (mlp, literal), S-gru gru-sS
(gru, literal), P-gpu ppo-sS, P-sim psim-sS (no cfg check). `--reference` is repeatable: the labels are
checked against the rows of all the given reference files as one list, the first row of a key winning, and
two files that name the same (arm, seed, pick, sim) with different labels stop the tool.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import pickle
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FINAL_IDS = tuple(range(1430000, 1430150))   # the fresh span (amendment A4)
FOLLOWUP_IDS = tuple(range(1440000, 1440150))  # spec 14.4
REPLICATION_IDS = tuple(range(1450000, 1450150))  # spec 15.6
SPANS = {"final": FINAL_IDS, "followup": FOLLOWUP_IDS, "replication": REPLICATION_IDS}
LIST_SPANS = ("followup", "replication")
SPENT = ("final",)  # flown by job 63732; never again
SEEDS = (0, 1, 2)
PICKS = ("final", "best_on_c", "median_of_last3")
S_ARMS = (("S-mlp", "mlp"), ("S-gru", "gru"))
SIMS = ("pybullet", "gpusim")
P_CKPT = re.compile(r"ckpt-\d{12}")
FILES = {"s": ("actor.pt", "meta.json"), "ppo": ("ppo.zip", "vecnormalize.pkl")}
LIST_ARMS = ("S-mlp-nosucc", "S-mlp", "P-gpu", "P-sim")
LAST_SAVE = "ckpt-074999"
ROOTS = ("runs", "psim")
REPLICATION_RULES = {
    "S-gru-nosucc": {"run": "rent-gru-s{seed}-nosucc", "kind": "s", "root": "runs", "select": True,
                     "cfg": ("gru", True)},
    "S-mlp-nosucc-clu": {"run": "clu-mlp-s{seed}-nosucc", "kind": "s", "root": "runs", "select": True,
                         "cfg": ("mlp", True)},
    "S-mlp-nosucc": {"run": "rent-mlp-s{seed}-nosucc", "kind": "s", "root": "runs", "select": False,
                     "cfg": ("mlp", True)},
    "S-mlp": {"run": "mlp-s{seed}", "kind": "s", "root": "runs", "select": False, "cfg": ("mlp", False)},
    "S-gru": {"run": "gru-s{seed}", "kind": "s", "root": "runs", "select": False, "cfg": ("gru", False)},
    "P-gpu": {"run": "ppo-s{seed}", "kind": "ppo", "root": "runs", "select": False, "cfg": None},
    "P-sim": {"run": "psim-s{seed}", "kind": "ppo", "root": "psim", "select": False, "cfg": None},
}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def targets(runs, select_dir, psim_train, seeds=SEEDS) -> list:
    """The saves of the final test in flight order, each {arm, seed, pick, label, dir, kind}.

    kind "s" = an S actor save, "ppo" = an SB3 PPO save. ValueError if a save or one of its files is missing.
    """
    runs, select_dir, psim_train = Path(runs), Path(select_dir), Path(psim_train)
    out = []
    for arm, name in S_ARMS:
        for s in seeds:
            select = _read(select_dir / f"{name}-s{s}.json")
            for pick in PICKS:
                out.append({"arm": arm, "seed": s, "pick": pick, "label": select[pick],
                            "dir": str(runs / f"{name}-s{s}" / select[pick]), "kind": "s"})
    for s in seeds:
        run = runs / f"ppo-s{s}"
        saves = sorted(d.name for d in run.iterdir() if d.is_dir() and P_CKPT.fullmatch(d.name))
        if not saves:
            raise ValueError(f"no ckpt-<12 digits> save under {run}")
        out.append({"arm": "P-gpu", "seed": s, "pick": "final", "label": saves[-1],
                    "dir": str(run / saves[-1]), "kind": "ppo"})
    for s in seeds:
        out.append({"arm": "P-sim", "seed": s, "pick": "final", "label": "ckpt-final",
                    "dir": str(psim_train / f"psim-s{s}" / "ckpt-final"), "kind": "ppo"})
    return check_files(out)


def check_files(out) -> list:
    """Every save of a target list; ValueError if one of its files is missing."""
    for t in out:
        for name in FILES[t["kind"]]:
            if not (Path(t["dir"]) / name).is_file():
                raise ValueError(f"{t['arm']} s{t['seed']} {t['pick']}: no {name} in {t['dir']}")
    return out


def merge_refs(row_lists) -> list:
    """The rows of several reference files as one list, first row of a key kept.

    Key is (arm, seed, pick, sim); a later row with the same key and another label is a ValueError, one
    with the same label is dropped.
    """
    out, seen = [], {}
    for rows in row_lists:
        for r in rows:
            key = (r["arm"], r["seed"], r["pick"], r["sim"])
            if key in seen:
                if seen[key] != r["label"]:
                    raise ValueError(f"reference files disagree on {key}: {seen[key]} and {r['label']}")
                continue
            seen[key] = r["label"]
            out.append(r)
    return out


def list_targets(run_list, runs, select_dir, psim_train, reference_rows, rules=None) -> list:
    """The saves of the follow-up test, from the run list, in run-list order, picks in PICKS order.

    Each {arm, seed, pick, label, dir, kind}. Without rules every line runs as a follow-up line; with rules,
    per entry: the run name, kind and root must be the rule's, and labels are select/literal per the rule.
    ValueError ("run list: ...") on a bad entry, a bad select file or a label that disagrees with the
    reference file; ValueError if a save or one of its files is missing.
    """
    runs, select_dir, psim_train = Path(runs), Path(select_dir), Path(psim_train)
    ref = {(r["arm"], r["seed"], r["pick"], r["sim"]): r["label"] for r in reference_rows}
    out, seen = [], set()
    for i, e in enumerate(run_list["rows"]):
        if set(e) != {"arm", "seed", "kind", "root", "run", "labels"}:
            raise ValueError(f"run list: entry {i} has keys {sorted(e)}")
        arms = rules if rules is not None else LIST_ARMS
        if e["arm"] not in arms or e["kind"] not in FILES or e["root"] not in ROOTS:
            raise ValueError(f"run list: entry {i} has unknown arm/kind/root")
        if (e["arm"], e["seed"]) in seen:
            raise ValueError(f"run list: {e['arm']} s{e['seed']} appears twice")
        seen.add((e["arm"], e["seed"]))
        if rules is not None:
            rule = rules[e["arm"]]
            want = rule["run"].format(seed=e["seed"])
            if e["run"] != want or e["kind"] != rule["kind"] or e["root"] != rule["root"]:
                raise ValueError(f"run list: {e['arm']} s{e['seed']} must be run {want}, "
                                 f"kind {rule['kind']}, root {rule['root']}")
            needs_select = rule["select"]
        else:
            needs_select = e["arm"] == "S-mlp-nosucc"
        labels = e["labels"]
        if (labels == "select") != needs_select:
            raise ValueError(f"run list: {e['arm']} s{e['seed']} labels must be 'select' or literal")
        base = runs if e["root"] == "runs" else psim_train
        if labels == "select":
            select = _read(select_dir / f"{e['run']}.json")
            if select["final"] != LAST_SAVE:
                raise ValueError(f"run list: {e['run']} final save is {select['final']}, not {LAST_SAVE}")
            picks = {pick: select[pick] for pick in PICKS}
        else:
            if set(labels) - set(PICKS) or "final" not in labels:
                raise ValueError(f"run list: {e['arm']} s{e['seed']} has picks {sorted(labels)}")
            picks = {}
            for pick in PICKS:
                if pick not in labels:
                    continue
                want = ref.get((e["arm"], e["seed"], pick, "pybullet"))
                if want is None:
                    raise ValueError(f"run list: {e['arm']} s{e['seed']} {pick} is not in the reference file")
                if labels[pick] != want:
                    raise ValueError(f"run list: {e['arm']} s{e['seed']} {pick} is {labels[pick]}, "
                                     f"the reference flew {want}")
                picks[pick] = labels[pick]
        for pick, label in picks.items():
            out.append({"arm": e["arm"], "seed": e["seed"], "pick": pick, "label": label,
                        "dir": str(base / e["run"] / label), "kind": e["kind"]})
    if rules is not None:
        return check_cfg(check_files(out), rules)
    return check_files(out)


def check_cfg(out, rules) -> list:
    """The save meta of every target whose rule has a cfg; ValueError if a save is of another arm, variant
    or seed."""
    for t in out:
        want = rules[t["arm"]]["cfg"]
        if want is None:
            continue
        cfg = _read(Path(t["dir"]) / "meta.json")["cfg"]
        got = (cfg["arm"], bool(cfg.get("no_success_term", False)))
        if got != want or cfg["seed"] != t["seed"]:
            raise ValueError(f"run list: {t['arm']} s{t['seed']} {t['pick']}: {t['dir']} "
                             f"is a save of arm {cfg['arm']} seed {cfg['seed']} no_success_term {got[1]}")
    return out


def check_stored(rows, want, lids) -> dict:
    """The stored rows by (arm, seed, pick, sim); ValueError if one is not a row this call would make."""
    labels = {(t["arm"], t["seed"], t["pick"]): t["label"] for t in want}
    have = {}
    for r in rows:
        key = (r["arm"], r["seed"], r["pick"], r["sim"])
        if key in have:
            raise ValueError(f"stored row {key} appears twice")
        if key[:3] not in labels or r["sim"] not in SIMS or (r["sim"] == "gpusim" and r["pick"] != "final"):
            raise ValueError(f"stored row {key} is not a final-test row")
        if r["label"] != labels[key[:3]]:
            raise ValueError(f"stored row {key} is save {r['label']}, the pick is now {labels[key[:3]]}")
        if list(r["lids"]) != list(lids):
            raise ValueError(f"stored row {key} was flown on other courses")
        have[key] = r
    return have


def fly_s(ckpt_dir, lid) -> dict:
    """One PyBullet flight of an S actor save through launch_gate.fly_course, without the trajectory."""
    f = _load("launch_gate", Path(__file__).with_name("launch_gate.py")).fly_course(ckpt_dir, lid)
    return {"gp": float(f["gp"]), "outcome": f["outcome"]}


def fly_ppo(ckpt_dir, lid) -> dict:
    """One PyBullet flight of an SB3 PPO save (P-gpu or P-sim) through gate.fly_bullet."""
    import torch

    from dreamnav.config import EnvConfig
    from dreamnav.gpusim.gate import fly_bullet
    from dreamnav.gpusim.reference import ppo_policy_fn

    torch.set_num_threads(1)
    f = fly_bullet(ppo_policy_fn(ckpt_dir), [lid], EnvConfig(scenario="challenge"))[0]
    return {"gp": float(f["gp"]), "outcome": f["outcome"]}


def _fly(args):
    kind, ckpt_dir, lid = args
    return fly_s(ckpt_dir, lid) if kind == "s" else fly_ppo(ckpt_dir, lid)


def flights(kind, ckpt_dir, lids, workers) -> list:
    """One PyBullet flight per course, in course order, each {gp, outcome}."""
    jobs = [(kind, ckpt_dir, lid) for lid in lids]
    if workers <= 1:
        return [_fly(job) for job in jobs]
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(_fly, jobs, chunksize=1)


def make_pool(lids):
    """The GPU-sim layout pool of the courses; ValueError if its rows are not in course order."""
    from dreamnav.gpusim.layout_pool import build_pool

    pool = build_pool(list(lids))
    if [int(i) for i in pool.ids] != list(lids):
        raise ValueError("the layout pool is not in course order")
    return pool


def score_s(ckpt_dir, pool, device) -> dict:
    """GPU-sim flights of an S actor save, as Runner.save scores a K1 save, in the run's own dtype."""
    import torch

    from dreamnav.config import EnvConfig
    from dreamnav.supermimic.nets import MultiEncoderAE
    from dreamnav.supermimic.runner import score_actor

    cfg = _read(Path(ckpt_dir) / "meta.json")["cfg"]
    actor = MultiEncoderAE(hidden=tuple(cfg["actor_hidden"]))
    actor.load_state_dict(torch.load(Path(ckpt_dir) / "actor.pt", map_location="cpu", weights_only=True))
    actor = actor.to(device).eval()
    return score_actor(actor, pool, EnvConfig(scenario="challenge"), getattr(torch, cfg["dtype"]),
                       torch.device(device))


def score_ppo(ckpt_dir, pool, device) -> dict:
    """GPU-sim flights of an SB3 PPO save, as ppo_gpu._save scores a P-gpu save (float32)."""
    import torch
    from stable_baselines3 import PPO

    from dreamnav.config import EnvConfig
    from dreamnav.supermimic.ppo_gpu import ppo_actor
    from dreamnav.supermimic.runner import score_actor

    ppo = PPO.load(Path(ckpt_dir) / "ppo.zip", device=device)
    # a local save written by our own training run; VecNormalize.load unpickles the same file
    with open(Path(ckpt_dir) / "vecnormalize.pkl", "rb") as f:
        norm = pickle.load(f)
    return score_actor(ppo_actor(ppo, norm), pool, EnvConfig(scenario="challenge"), torch.float32, ppo.device)


def stamp_meta(meta, has_rows, span, sim, stamp) -> dict:
    """The file stamp of a follow-up FINAL.json after this sim's rows are flown; ValueError if it cannot be."""
    if meta is None:
        if has_rows:
            raise ValueError("the file holds rows without a stamp")
        meta = {"span": span}
    if meta["span"] != span:
        raise ValueError(f"the file is of span {meta['span']}")
    if sim in meta and meta[sim] != stamp:
        raise ValueError(f"{sim} rows were flown with {meta[sim]}, this call is {stamp}")
    return {**meta, sim: stamp}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="phase 12r T17 final-test flights")
    p.add_argument("--runs", required=True, help="holds mlp-sS, gru-sS and ppo-sS run directories")
    p.add_argument("--select", required=True, help="holds the select_part2.py outputs mlp-sS.json, gru-sS.json")
    p.add_argument("--final", required=True, help="the json file to write (also read, to continue)")
    p.add_argument("--sim", required=True, choices=SIMS)
    p.add_argument("--psim-train", default="runs/phase12/train")
    p.add_argument("--span", required=True, choices=sorted(SPANS), help="the named course span")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--device", default="cuda")
    p.add_argument("--run-list", default="", help="the follow-up run list (with --span followup or replication)")
    p.add_argument("--reference", action="append", default=[],
                   help="a FINAL.json the run-list labels were committed with; may be given more than once")
    p.add_argument("--commit", default="", help="the flight-code commit stamp for the follow-up file")
    a = p.parse_args(argv)
    if a.span in SPENT:
        raise ValueError(f"span {a.span} is spent: no new flights on it")
    if a.span in LIST_SPANS:
        if not (a.run_list and a.reference and a.commit):
            raise ValueError(f"--span {a.span} needs --run-list, --reference and --commit")
        want = list_targets(_read(a.run_list), a.runs, a.select, a.psim_train,
                            merge_refs([_read(r)["rows"] for r in a.reference]),
                            rules=REPLICATION_RULES if a.span == "replication" else None)
    else:
        if a.run_list or a.reference or a.commit:
            raise ValueError("--run-list, --reference and --commit go with --span followup or replication")
        want = targets(a.runs, a.select, a.psim_train)
    final = Path(a.final)
    lids = list(SPANS[a.span])
    data = _read(final) if final.exists() else None
    if data is not None and "meta" in data:
        if a.span not in LIST_SPANS:
            raise ValueError(f"the file is of span {data['meta']['span']}")
        meta, rows = data["meta"], data["rows"]
    else:
        meta, rows = None, (data["rows"] if data is not None else [])
    have = check_stored(rows, want, lids)
    if a.span in LIST_SPANS:
        host = os.environ.get("SLURM_JOB_PARTITION") or "pc"
        stamp = {"commit": a.commit, "workers": a.workers, "host": host} if a.sim == "pybullet" \
            else {"commit": a.commit, "host": host}
        meta = stamp_meta(meta, bool(rows), a.span, a.sim, stamp)
    todo = want
    pool = None
    if a.sim == "gpusim":
        missing = [t for t in want if (t["arm"], t["seed"], t["pick"], "pybullet") not in have]
        if missing:
            raise ValueError(f"{len(missing)} of {len(want)} PyBullet rows are missing; fly --sim pybullet first")
        todo = [t for t in want if t["pick"] == "final"]
    for t in todo:
        key = (t["arm"], t["seed"], t["pick"], a.sim)
        if key in have:
            continue
        twin = next((r for r in rows if (r["arm"], r["seed"], r["sim"], r["label"])
                     == (t["arm"], t["seed"], a.sim, t["label"])), None)
        if twin is not None:
            gps, outcomes, how = list(twin["gps"]), list(twin["outcomes"]), f"copied from {twin['pick']}"
        elif a.sim == "pybullet":
            flown = flights(t["kind"], t["dir"], lids, min(a.workers, len(lids)))
            gps, outcomes, how = [f["gp"] for f in flown], [f["outcome"] for f in flown], "flown"
        else:
            pool = make_pool(lids) if pool is None else pool
            score = (score_s if t["kind"] == "s" else score_ppo)(t["dir"], pool, a.device)
            gps, outcomes, how = [float(g) for g in score["gp"]], list(score["outcome"]), "flown"
        row = {"arm": t["arm"], "seed": t["seed"], "pick": t["pick"], "sim": a.sim, "label": t["label"],
               "gp": sum(gps) / len(gps), "lids": lids, "gps": gps, "outcomes": outcomes}
        rows.append(row)
        have[key] = row
        _write(final, {"meta": meta, "rows": rows} if a.span in LIST_SPANS else {"rows": rows})
        print(f"FINAL {t['arm']} s{t['seed']} {t['pick']} {a.sim} {t['label']} gp={row['gp']:.4f} "
              f"success={outcomes.count('success')}/{len(lids)} ({how})", flush=True)
    done = sum(1 for t in todo if (t["arm"], t["seed"], t["pick"], a.sim) in have)
    print(f"FINAL {a.sim} rows {done}/{len(todo)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
