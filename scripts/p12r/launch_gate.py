"""Phase 12r Part 2 T15: smoke 2 and the launch gate. Flies a runner checkpoint in PyBullet (CPU, one process per
course), rechecks each gp from the saved trajectory, and compares the mean gp with the GPU-sim flight the runner
already stored in the checkpoint's score.json (score_actor on SCORE_IDS, the 50 C courses).

  python scripts/p12r/launch_gate.py --ckpt OUT/ckpt-002999 --out DIR [--courses 1350000] [--workers 24]

Writes DIR/launch_gate.json and DIR/trajectories.npz; prints LAUNCH lines; exit 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

GP_LIMIT = 0.05      # plan T15: |mean gp_bullet - mean gp_gpusim| <= 0.05
RECHECK_ATOL = 1e-9  # plan T15 smoke 2: stored gp equals gp recomputed from the trajectory


def fly_course(ckpt_dir, lid) -> dict:
    """One PyBullet flight, the loop of gate.fly_bullet, keeping the trajectory, start and goals."""
    import torch

    from dreamnav.config import EnvConfig
    from dreamnav.env import DreamNavEnv
    from dreamnav.goal_progress import goal_progress
    from dreamnav.gpusim.gate import _outcome
    from dreamnav.route_subgoals import SubgoalObservation
    from dreamnav.supermimic.actor_policy import actor_policy_fn

    torch.set_num_threads(1)
    policy = actor_policy_fn(ckpt_dir)
    base = DreamNavEnv(EnvConfig(scenario="challenge"))
    env = SubgoalObservation(base)
    try:
        obs, _ = env.reset(options={"layout_seed": int(lid)})
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(np.asarray(policy(obs), dtype=np.float32))
            done = bool(terminated or truncated)
        start = np.asarray(base.start, dtype=np.float64).copy()
        goals = np.asarray(base.goals, dtype=np.float64).copy()
        trajectory = np.asarray(base.trajectory, dtype=np.float64).copy()
        gp = float(goal_progress(start, goals, trajectory))
        return {"lid": int(lid), "outcome": _outcome(info["is_success"], info["collision"]), "gp": gp,
                "start": start, "goals": goals, "trajectory": trajectory}
    finally:
        env.close()


def _fly(args):
    return fly_course(*args)


def recheck(npz_path, lids, gps) -> float:
    """Largest |stored gp - gp recomputed from the trajectory file|."""
    from dreamnav.goal_progress import goal_progress

    worst = 0.0
    with np.load(npz_path) as z:
        for lid, gp in zip(lids, gps, strict=True):
            again = float(goal_progress(z[f"start_{lid}"], z[f"goals_{lid}"], z[f"traj_{lid}"]))
            worst = max(worst, abs(again - float(gp)))
    return worst


def summarize(lids, bullet_gp, bullet_outcome, score, score_ids, recheck_max) -> dict:
    """Compare the PyBullet flights with the checkpoint's GPU-sim score on the same course ids."""
    index = {int(c): i for i, c in enumerate(score_ids)}
    if len(score["gp"]) != len(score_ids) or len(score["outcome"]) != len(score_ids):
        raise ValueError("score.json does not have one entry per score id")
    missing = [int(c) for c in lids if int(c) not in index]
    if missing:
        raise ValueError(f"courses not in score.json: {missing}")
    sim_gp = [float(score["gp"][index[int(c)]]) for c in lids]
    sim_outcome = [score["outcome"][index[int(c)]] for c in lids]
    mean_b, mean_s = float(np.mean(bullet_gp)), float(np.mean(sim_gp))
    diff = abs(mean_b - mean_s)
    return {"courses": [int(c) for c in lids],
            "bullet": {"gp": [float(g) for g in bullet_gp], "outcome": list(bullet_outcome)},
            "gpusim": {"gp": sim_gp, "outcome": sim_outcome, "source": "score.json (runner score_actor)"},
            "mean_gp_bullet": mean_b, "mean_gp_gpusim": mean_s, "abs_diff": diff, "gp_limit": GP_LIMIT,
            "gate_pass": bool(diff <= GP_LIMIT),
            "outcome_agree": int(sum(a == b for a, b in zip(bullet_outcome, sim_outcome, strict=True))),
            "recheck_max_abs": float(recheck_max), "recheck_atol": RECHECK_ATOL,
            "recheck_pass": bool(recheck_max <= RECHECK_ATOL)}


def main(argv=None) -> int:
    from dreamnav.supermimic.runner import SCORE_IDS

    p = argparse.ArgumentParser(description="phase 12r T15 smoke 2 / launch gate")
    p.add_argument("--ckpt", required=True, help="a runner ckpt-XXXXXX directory with actor.pt, meta.json, score.json")
    p.add_argument("--out", required=True)
    p.add_argument("--courses", default="", help="comma list of course ids; default: all SCORE_IDS")
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args(argv)
    lids = [int(x) for x in a.courses.split(",") if x] or list(SCORE_IDS)
    score = json.loads((Path(a.ckpt) / "score.json").read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    workers = min(a.workers, len(lids))
    if workers <= 1:
        flights = [fly_course(a.ckpt, lid) for lid in lids]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            flights = pool.map(_fly, [(a.ckpt, lid) for lid in lids], chunksize=1)
    arrays = {}
    for f in flights:
        arrays[f"start_{f['lid']}"], arrays[f"goals_{f['lid']}"], arrays[f"traj_{f['lid']}"] = (
            f["start"], f["goals"], f["trajectory"])
    np.savez_compressed(out / "trajectories.npz", **arrays)
    gps, outcomes = [f["gp"] for f in flights], [f["outcome"] for f in flights]
    result = summarize(lids, gps, outcomes, score, SCORE_IDS, recheck(out / "trajectories.npz", lids, gps))
    result["ckpt"] = str(a.ckpt)
    (out / "launch_gate.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for lid, g, o, sg, so in zip(lids, gps, outcomes, result["gpusim"]["gp"], result["gpusim"]["outcome"], strict=True):
        print(f"LAUNCH course {lid} bullet gp={g:.4f} {o:9s} gpusim gp={sg:.4f} {so}", flush=True)
    print(f"LAUNCH n={len(lids)} mean_gp_bullet={result['mean_gp_bullet']:.4f} "
          f"mean_gp_gpusim={result['mean_gp_gpusim']:.4f} abs_diff={result['abs_diff']:.4f} limit={GP_LIMIT} "
          f"{'PASS' if result['gate_pass'] else 'FAIL'} outcome_agree={result['outcome_agree']}/{len(lids)}")
    print(f"LAUNCH recheck max_abs={result['recheck_max_abs']:.3e} atol={RECHECK_ATOL} "
          f"{'PASS' if result['recheck_pass'] else 'FAIL'}")
    return 0 if result["gate_pass"] and result["recheck_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
