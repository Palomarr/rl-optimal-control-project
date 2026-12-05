"""Phase 12r T15: step-by-step trace of E6 mismatched courses (user 2026-12-04).

Per course: fly the policy in DreamNavEnv (SubgoalObservation, as gate.fly_bullet) and in a one-row GpuSim
(as gate.fly_gpusim), keep position per step. Prints the position gap |p_bullet - p_gpusim| over the flight, and at
Bullet's collision step: Bullet's contact points (other body, its base position and shape half extents, contact
distance) or the out-of-bounds test, and the replica clearance (CONTACT_SHRINK) - DELTA at Bullet's own final pose.
Replica margin < 0 at Bullet's pose = the replica agrees there is contact (paths diverged); margin >> 0 = the replica
does not see what Bullet hit (geometry gap).

    python scripts/p12r/diag/e6_trace.py --courses 1350019 1350033 --out runs/phase12r/gate/e6-trace.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pybullet as p
import torch

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv
from dreamnav.gpusim import gate, geometry
from dreamnav.gpusim.dynamics import gpusim_precision
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.sim import GpuSim
from dreamnav.route_subgoals import SubgoalObservation


def fly_bullet(policy, lid, config):
    base = DreamNavEnv(config)
    env = SubgoalObservation(base)
    try:
        obs, _ = env.reset(options={"layout_seed": int(lid)})
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(np.asarray(policy(obs), dtype=np.float32))
            done = bool(term or trunc)
        pos, quat = p.getBasePositionAndOrientation(base.drone, physicsClientId=base.client)
        contacts = []
        for c in p.getContactPoints(bodyA=base.drone, physicsClientId=base.client):
            b = c[2]
            bpos, _ = p.getBasePositionAndOrientation(b, physicsClientId=base.client)
            shape = p.getCollisionShapeData(b, -1, physicsClientId=base.client)
            contacts.append({"body": int(b), "body_pos": list(bpos), "half": list(shape[0][3]) if shape else None,
                             "geom": int(shape[0][2]) if shape else None, "pos_on_drone": list(c[5]),
                             "pos_on_body": list(c[6]), "distance": float(c[8])})
        W = base.room[1]
        oob = {"x": abs(pos[0]) > 3.96, "y": abs(pos[1]) > W - .04, "z_lo": pos[2] < .08, "z_hi": pos[2] > 2.96}
        return {"traj": np.asarray(base.trajectory), "collision": bool(info["collision"]),
                "success": bool(info["is_success"]), "pos": np.asarray(pos), "quat": np.asarray(quat),
                "contacts": contacts, "oob": oob}
    finally:
        env.close()


def fly_gpusim(policy, lid, config, device):
    pool = build_pool([int(lid)])
    sim = GpuSim(pool, n_envs=1, device=device, dtype=torch.float64, config=config, subgoal=True)
    _, pobs = sim.reset(torch.arange(1))
    traj = [pool.start.numpy()[0]]
    while True:
        act = np.asarray(policy(pobs.cpu().numpy()[0]), dtype=np.float32)[None]
        _, pobs, _, term, trunc, info = sim.step(torch.as_tensor(act))
        traj.append(info["position"].double().cpu().numpy()[0])
        if bool(term[0]) or bool(trunc[0]):
            return {"traj": np.asarray(traj), "collision": bool(info["collision"][0]),
                    "success": bool(info["success"][0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="final", choices=tuple(gate.E6_CKPTS))
    ap.add_argument("--courses", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from dreamnav.gpusim.reference import ppo_policy_fn

    policy = ppo_policy_fn(gate.E6_CKPTS[a.policy])
    config = EnvConfig(scenario="challenge")
    out = {}
    for lid in a.courses:
        b = fly_bullet(policy, lid, config)
        g = fly_gpusim(policy, lid, config, a.device)
        T = min(len(b["traj"]), len(g["traj"]))
        gap = np.linalg.norm(b["traj"][:T] - g["traj"][:T], axis=1)
        first = {f"{th:g}m": (int(np.argmax(gap > th)) if (gap > th).any() else None) for th in (1e-3, 1e-2, 0.05, 0.1)}
        bc, bh = gate.layout_boxes([lid])[lid]
        dt = torch.float64
        with gpusim_precision():
            cl = geometry.clearance(torch.as_tensor(b["pos"], dtype=dt)[None], torch.as_tensor(b["quat"], dtype=dt)[None],
                                    torch.as_tensor(np.asarray(bc), dtype=dt)[None], torch.as_tensor(np.asarray(bh), dtype=dt)[None],
                                    torch.ones(1, len(bc), dtype=torch.bool), shrink=geometry.CONTACT_SHRINK)
        margin = float(cl[0]) - geometry.DELTA
        print(f"== course {lid}: bullet {len(b['traj']) - 1} steps coll={b['collision']} succ={b['success']} | "
              f"gpusim {len(g['traj']) - 1} steps coll={g['collision']} succ={g['success']}", flush=True)
        marks = sorted({1, 5, 10, 20, 30, 40, 50, 60, T - 5, T - 3, T - 2, T - 1} & set(range(1, T)))
        print("   gap(step): " + " ".join(f"{k}:{gap[k]:.2e}" for k in marks), flush=True)
        print(f"   first step gap exceeds: {first}", flush=True)
        print(f"   bullet end pos {np.round(b['pos'], 4).tolist()} quat {np.round(b['quat'], 4).tolist()} "
              f"oob {[k for k, v in b['oob'].items() if v]}", flush=True)
        for c in b["contacts"]:
            print(f"   contact body {c['body']} geom {c['geom']} at {np.round(c['body_pos'], 3).tolist()} half "
                  f"{np.round(c['half'], 3).tolist() if c['half'] else None} on_drone {np.round(c['pos_on_drone'], 4).tolist()} "
                  f"dist {c['distance']:.2e}", flush=True)
        print(f"   replica clearance - DELTA at bullet's end pose: {margin:.3e}", flush=True)
        out[lid] = {"gap": gap.tolist(), "first_exceed": first, "bullet_end_pos": b["pos"].tolist(),
                    "bullet_end_quat": b["quat"].tolist(), "contacts": b["contacts"], "oob": b["oob"],
                    "replica_margin_at_bullet_pose": margin, "bullet_steps": len(b["traj"]) - 1,
                    "gpusim_steps": len(g["traj"]) - 1}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else bool(x)))


if __name__ == "__main__":
    main()
