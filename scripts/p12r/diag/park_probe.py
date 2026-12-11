"""Phase 12r diagnosis: do the timeout flights park just outside the last goal's radius? PyBullet, CPU only.

  python park_probe.py --ckpt RUN/ckpt-074999 [--ckpt ...] [--courses 1350000,1350001] [--workers 24]

Flies each save on the C courses (already spent) with the loop of launch_gate.fly_course and prints, per save,
PARK lines: the outcomes, where the timeouts end relative to goal 3, and how the successes cross the radius.
Reads only; writes nothing.
"""
import argparse
import math
import multiprocessing as mp
from collections import Counter

import numpy as np

C_IDS = tuple(range(1350000, 1350050))
SHARPNESS = 0.05  # imagine.SUCCESS_SHARPNESS


def fly(args):
    ckpt, lid = args
    import torch

    from dreamnav.config import EnvConfig
    from dreamnav.env import DreamNavEnv
    from dreamnav.gpusim.gate import _outcome
    from dreamnav.route_subgoals import SubgoalObservation
    from dreamnav.supermimic.actor_policy import actor_policy_fn

    torch.set_num_threads(1)
    policy = actor_policy_fn(ckpt)
    cfg = EnvConfig(scenario="challenge")
    base = DreamNavEnv(cfg)
    env = SubgoalObservation(base)
    try:
        obs, _ = env.reset(options={"layout_seed": int(lid)})
        last = np.asarray(base.goals, dtype=np.float64)[-1]
        pos, acts, index, done = [np.asarray(base.start, dtype=np.float64)], [], [], False
        while not done:
            action = np.asarray(policy(obs), dtype=np.float32)
            obs, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            pos.append(np.asarray(base.trajectory[-1], dtype=np.float64))
            acts.append(np.clip(action, -1, 1))
            index.append(int(base.goal_index))
    finally:
        env.close()
    pos, acts = np.asarray(pos), np.asarray(acts)
    d3 = np.linalg.norm(pos - last, axis=1)
    move = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    to_goal = (last - pos[:-1]) / np.maximum(d3[:-1, None], 1e-9)
    inward = (acts[:, :3] * to_goal).sum(1)
    tail = slice(-50, None)
    return {"lid": int(lid), "outcome": _outcome(info["is_success"], info["collision"]), "steps": len(acts),
            "index_end": index[-1], "d_end": float(d3[-1]), "d_min": float(d3.min()),
            "p_soft": 1 / (1 + math.exp(-(1 - float(d3[-1]) / cfg.goal_radius) / SHARPNESS)),
            "move_tail": float(move[tail].mean()), "move_last": float(move[-1]),
            "act_tail": float(np.abs(acts[tail, :3]).mean()), "inward_tail": float(inward[tail].mean()),
            "trace": [round(float(d3[min(k, len(d3) - 1)]), 3) for k in (100, 150, 200, 300, 450, 600)]}


def med(rows, key):
    return float(np.median([r[key] for r in rows])) if rows else float("nan")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", action="append", required=True)
    p.add_argument("--courses", default="")
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args(argv)
    lids = [int(x) for x in a.courses.split(",")] if a.courses else list(C_IDS)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for ckpt in a.ckpt:
            rows = pool.map(fly, [(ckpt, lid) for lid in lids])
            out = [r for r in rows if r["outcome"] == "timeout"]
            near = out; print("PARK   goal index at the end of the timeouts:", dict(Counter(r["index_end"] for r in out)))
            ok = [r for r in rows if r["outcome"] == "success"]
            print(f"PARK ckpt={ckpt} flights={len(rows)} outcomes={dict(Counter(r['outcome'] for r in rows))}")
            print(f"PARK   timeouts summarised below: {len(near)} of {len(out)}")
            print("PARK   those: end distance min/median/max %.4f / %.4f / %.4f m; closest ever (median) %.4f m; "
                  "soft success prob at the end (median) %.2f" % (
                      min([r["d_end"] for r in near], default=float("nan")), med(near, "d_end"),
                      max([r["d_end"] for r in near], default=float("nan")), med(near, "d_min"), med(near, "p_soft")))
            print("PARK   those, last 50 steps (medians): move %.4f m/step, |action xyz| %.3f, action toward goal 3 "
                  "%+.3f" % (med(near, "move_tail"), med(near, "act_tail"), med(near, "inward_tail")))
            print("PARK   successes: %d, steps (median) %.0f, move in the last step (median) %.4f m" % (
                len(ok), med(ok, "steps"), med(ok, "move_last")))
            for r in near[:3]:
                print(f"PARK   course {r['lid']} distance to goal 3 at steps 100/150/200/300/450/600: {r['trace']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
