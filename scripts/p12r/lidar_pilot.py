"""Phase 12r E3 lidar pilot (plan T8, spec E3): replica lidar_ranges vs the env's own rayTestBatch lidar.

Flies the P-sim s0 final policy on PILOT_SPAN with fly_and_log, samples 500 logged post-step states (seed 0) and
compares geometry.lidar_ranges on the logged next pose with the env's logged next_obs[0:32]. Also reports the same
statistics over every logged row. Every gross miss (> 0.1 m) is diagnosed per box against an exact slab test.

    python scripts/p12r/lidar_pilot.py [--fly]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dreamnav.config import EnvConfig
from dreamnav.gpusim import constants as C
from dreamnav.gpusim.geometry import LIDAR_DIRECTIONS, lidar_ranges
from dreamnav.gpusim.layout_pool import _one
from dreamnav.gpusim.reference import fly_and_log, load_log, ppo_policy_fn, save_log
from dreamnav.gpusim.rotations import quat_to_matrix
from dreamnav.gpusim.spans import PILOT_SPAN

OUT = Path("runs/phase12r/e3-pilot")
CKPT = "runs/phase12/train/psim-s0/ckpt-final"
N_STATES = 500


def replica(log, rows, layouts):
    out = np.empty((len(rows), 32))
    for j, i in enumerate(rows):
        _, _, _, _, bc, bh, _ = layouts[int(log["layout_id"][i])]
        pos = torch.tensor(log["next_pos"][i], dtype=torch.float64)[None]
        quat = torch.tensor(log["next_quat"][i], dtype=torch.float64)[None]
        c = torch.tensor(bc, dtype=torch.float64)[None]
        h = torch.tensor(bh, dtype=torch.float64)[None]
        out[j] = lidar_ranges(pos, quat, c, h, torch.ones(1, c.shape[1], dtype=torch.bool))[0].numpy()
    return out


def stats(d):
    a = np.abs(d).ravel()
    return {"rays": int(a.size), "frac_lt_1e-4": float((a < 1e-4).mean()), "frac_lt_5cm": float((a < 0.05).mean()),
            "n_gt_0.1": int((a > 0.1).sum()), "frac_gt_0.1": float((a > 0.1).mean()),
            "n_ge_1e-4": int((a >= 1e-4).sum()), "n_ge_1e-3": int((a >= 1e-3).sum()), "max": float(a.max()),
            "p99": float(np.quantile(a, 0.99)), "p999": float(np.quantile(a, 0.999))}


def diagnose(log, i, k, layouts, rep, env):
    """Per-box exact slab hits for ray k of row i: which box the replica hits vs where Bullet stopped."""
    _, _, _, _, bc, bh, _ = layouts[int(log["layout_id"][i])]
    R = quat_to_matrix(torch.tensor(log["next_quat"][i], dtype=torch.float64)[None])[0].numpy()
    d = R @ np.asarray(LIDAR_DIRECTIONS[k])
    o = log["next_pos"][i] + d * C.LIDAR_START
    hits = []
    for b, (c, h) in enumerate(zip(bc, bh)):
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (c - h - o) / d, (c + h - o) / d
        te, tx = np.minimum(t1, t2).max(), np.maximum(t1, t2).min()
        if te <= tx and tx >= 0 and te <= C.LIDAR_RANGE - C.LIDAR_START:
            p = o + d * max(te, 0.0)
            margin = np.min(h - np.abs(p - c) + 1e-12)  # how far inside the face the hit point lies (edge proximity)
            hits.append({"box": b, "t_enter": float(te), "t_exit": float(tx), "edge_margin": float(margin)})
    pb = o + d * (env - C.LIDAR_START)  # Bullet's hit point
    return {"row": int(i), "ray": int(k), "layout": int(log["layout_id"][i]), "replica": float(rep), "bullet": float(env),
            "origin": o.tolist(), "dir": d.tolist(), "bullet_point": pb.tolist(), "slab_hits": hits}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fly", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "log.npz"
    if args.fly or not path.exists():
        log = fly_and_log(ppo_policy_fn(CKPT), range(*PILOT_SPAN), EnvConfig(scenario="challenge"))
        save_log(path, log)
    log = load_log(path)
    n = len(log["layout_id"])
    layouts = {int(i): _one(int(i)) for i in np.unique(log["layout_id"])}
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(n, size=N_STATES, replace=False))
    env_all = log["next_obs"][:, :32].astype(np.float64)
    rep_all = replica(log, range(n), layouts)
    d_all = rep_all - env_all
    res = {"rows": n, "episodes": len(np.unique(log["episode"])), "sample": stats(d_all[sample]),
           "all": stats(d_all)}
    gross = np.argwhere(np.abs(d_all) > 0.1)
    res["gross"] = [diagnose(log, i, k, layouts, rep_all[i, k], env_all[i, k]) for i, k in gross]
    mid = np.argwhere((np.abs(d_all) >= 1e-3) & (np.abs(d_all) <= 0.1))
    res["mid_examples"] = [diagnose(log, i, k, layouts, rep_all[i, k], env_all[i, k]) for i, k in mid[:10]]
    (OUT / "pilot.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("rows", "episodes", "sample", "all")}, indent=1))
    print("gross misses:", len(res["gross"]))
    for g in res["gross"][:20]:
        print(json.dumps(g))


if __name__ == "__main__":
    main()
