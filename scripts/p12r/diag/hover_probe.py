"""Phase 12r diagnosis: is the hover short of goal 3 a learned push away from the goal? PyBullet, CPU only.

  python hover_probe.py --ckpt RUN/ckpt-074999 [--ckpt ...] [--courses 1350000,1350001] [--workers 24]
                        [--log RUN/log.jsonl]

Per save: flies the courses (default: the first 12 C courses, already spent), takes the last observation of every
timeout that ends on the last leg, and asks the saved actor what it would do if only the goal displacement
(obs[41:44]) had another length d along the same direction (everything else in the observation unchanged, so
this is a what-if on the actor, not a flight). Prints HOVER lines: the action component toward goal 3 in the
world frame at each d (+ is toward the goal) and the distance where it changes sign.
--log prints, from a run's training log, the logged scalars at a few iterations and the episode counters of
the last 2000 iterations. Reads only; writes nothing.
"""
import argparse
import json
import multiprocessing as mp
from collections import Counter

import numpy as np

C_IDS = tuple(range(1350000, 1350012))
GRID = tuple(round(0.20 + 0.02 * k, 2) for k in range(31))   # 0.20 .. 0.80 m


def toward(action, yaw, unit):
    """World-frame component of the action's xyz toward the goal; action xy is in the heading frame."""
    c, s = np.cos(yaw), np.sin(yaw)
    world = np.array([c * action[0] - s * action[1], s * action[0] + c * action[1], action[2]])
    return float(world @ unit)


def fly(args):
    ckpt, lid, any_leg = args
    import torch

    from dreamnav.config import EnvConfig
    from dreamnav.env import DreamNavEnv
    from dreamnav.gpusim.gate import _outcome
    from dreamnav.route_subgoals import SubgoalObservation
    from dreamnav.supermimic.actor_policy import actor_policy_fn

    torch.set_num_threads(1)
    policy = actor_policy_fn(ckpt)
    base = DreamNavEnv(EnvConfig(scenario="challenge"))
    env = SubgoalObservation(base)
    try:
        obs, _ = env.reset(options={"layout_seed": int(lid)})
        last = np.asarray(base.goals, dtype=np.float64)[-1]
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(np.asarray(policy(obs), dtype=np.float32))
            done = bool(terminated or truncated)
        index = int(base.goal_index)
        d_end = float(np.linalg.norm(np.asarray(base.trajectory[-1], dtype=np.float64) - last))
    finally:
        env.close()
    row = {"lid": int(lid), "outcome": _outcome(info["is_success"], info["collision"]), "index_end": index,
           "d_end": d_end, "sweep": None}
    if row["outcome"] == "timeout" and (index == 2 or any_leg):
        o = np.asarray(obs, dtype=np.float32).copy()
        sub = o[41:44].astype(np.float64)
        unit = sub / max(float(np.linalg.norm(sub)), 1e-9)
        row["d_obs"] = float(np.linalg.norm(sub))
        row["speed"] = float(np.linalg.norm(o[32:35]))
        row["at_park"] = toward(np.clip(policy(o), -1, 1), float(o[37]), unit)
        sweep = []
        for d in GRID:
            x = o.copy()
            x[41:44] = (unit * d).astype(np.float32)
            sweep.append(toward(np.clip(policy(x), -1, 1), float(o[37]), unit))
        row["sweep"] = sweep
    return row


def crossing(sweep):
    """Largest d on the grid where the action turns from away (<0) to toward (>=0) the goal; nan if none."""
    hits = [0.5 * (GRID[k] + GRID[k + 1]) for k in range(len(GRID) - 1) if sweep[k] < 0 <= sweep[k + 1]]
    return hits[-1] if hits else float("nan")


def show_log(path):
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    print(f"HOVER log={path} lines={len(rows)} last iteration={rows[-1]['iteration']}")
    keys = [k for k in ("Policy/return", "Policy/term_prob", "Policy/value_loss", "reward_mean") if k in rows[-1]]
    seen = set()
    for want in (5000, 20000, 40000, 52000, 60000, 70000, rows[-1]["iteration"]):
        r = min(rows, key=lambda q: abs(q["iteration"] - want))
        if r["iteration"] in seen:
            continue
        seen.add(r["iteration"])
        print("HOVER   it %6d: %s" % (r["iteration"], ", ".join(f"{k} {r[k]:.4g}" for k in keys)))
    a = min(rows, key=lambda q: abs(q["iteration"] - (rows[-1]["iteration"] - 2000)))
    names = ("episodes", "successes", "collisions", "timeouts", "sampler_starts", "step1_successes")
    print("HOVER   counters over iterations %d..%d: %s" % (
        a["iteration"], rows[-1]["iteration"],
        ", ".join(f"{k} {rows[-1][k] - a[k]}" for k in names if k in rows[-1])))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", action="append", default=[])
    p.add_argument("--log", action="append", default=[])
    p.add_argument("--courses", default="")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--any-leg", action="store_true", help="local test only: also sweep timeouts on other legs")
    a = p.parse_args(argv)
    lids = [int(x) for x in a.courses.split(",")] if a.courses else list(C_IDS)
    for path in a.log:
        show_log(path)
    if not a.ckpt:
        return 0
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for ckpt in a.ckpt:
            rows = pool.map(fly, [(ckpt, lid, a.any_leg) for lid in lids])
            park = [r for r in rows if r["sweep"] is not None]
            print(f"HOVER ckpt={ckpt} flights={len(rows)} outcomes={dict(Counter(r['outcome'] for r in rows))} "
                  f"last-leg timeouts={len(park)}")
            if not park:
                continue
            print("HOVER   at the park state (medians): distance %.4f m, speed %.4f m/s, action toward goal %+.4f" % (
                np.median([r["d_end"] for r in park]), np.median([r["speed"] for r in park]),
                np.median([r["at_park"] for r in park])))
            cross = [crossing(r["sweep"]) for r in park]
            print("HOVER   sign change away->toward at d (min/median/max over flights): %.2f / %.2f / %.2f m; "
                  "flights with none: %d" % (np.nanmin(cross) if not np.all(np.isnan(cross)) else float("nan"),
                                             np.nanmedian(cross) if not np.all(np.isnan(cross)) else float("nan"),
                                             np.nanmax(cross) if not np.all(np.isnan(cross)) else float("nan"),
                                             int(np.isnan(cross).sum())))
            table = np.asarray([r["sweep"] for r in park])
            lo, mid, hi = table.min(0), np.median(table, 0), table.max(0)
            for k in range(0, len(GRID), 6):
                print("HOVER   " + "  ".join(
                    f"d={GRID[j]:.2f}: {mid[j]:+.3f} [{lo[j]:+.3f},{hi[j]:+.3f}]" for j in range(k, min(k + 6, len(GRID)))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
