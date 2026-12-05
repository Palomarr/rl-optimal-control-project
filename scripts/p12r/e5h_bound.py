"""Phase 12r T15 Gate-2 bound (rev 3): PyBullet's own restore drift over h = 1..8 nav steps.

(a) 20 states drawn (seed 0) from the reference log among Gate-2-valid starts (rows k..k+7 in one episode, no done):
    reset to the layout, set_sim_state(row k), step the logged actions, compare with the logged uninterrupted next_*.
(b) the four T6 cases (scripts/p12r/t6_drift.py): restored run vs uninterrupted run on layout 700501.
Per channel (pos, vel, ang_vel, rpy) and h: bound = max over (a) and (b). Writes runs/phase12r/gate/e5h_bound.json.

    python scripts/p12r/e5h_bound.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pybullet as p

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv
from dreamnav.gpusim.reference import env_state_row, load_log

H = 8
N = 20
LOG = Path("runs/phase12r/gate-ref/log.npz")
OUT = Path("runs/phase12r/gate/e5h_bound.json")
CH = ("pos", "vel", "ang_vel", "rpy")


def snap(e):
    s = e._state()
    return {"pos": s[0:3].copy(), "vel": s[10:13].copy(), "ang_vel": s[13:16].copy(),
            "rpy": np.array(p.getEulerFromQuaternion(s[3:7].tolist()))}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def diff(a, b):
    return {"pos": np.abs(a["pos"] - b["pos"]).max(), "vel": np.abs(a["vel"] - b["vel"]).max(),
            "ang_vel": np.abs(a["ang_vel"] - b["ang_vel"]).max(), "rpy": np.abs(wrap(a["rpy"] - b["rpy"])).max()}


def from_log(log):
    ep = log["episode"]
    done = log["terminated"].astype(bool) | log["truncated"].astype(bool)
    starts = [k for k in range(len(ep) - H + 1) if (ep[k:k + H] == ep[k]).all() and not done[k:k + H].any()]
    ks = np.sort(np.random.default_rng(0).choice(starts, N, replace=False))
    err = np.zeros((len(ks), H, len(CH)))
    cfg = EnvConfig(scenario="challenge")
    for j, k in enumerate(ks):
        s, _, _ = env_state_row(log, int(k))
        e = DreamNavEnv(cfg)
        try:
            e.reset(options={"layout_seed": s["layout_id"]})
            e.set_sim_state(s)
            for h in range(1, H + 1):
                r = int(k) + h - 1
                e.step(log["action"][r])
                ref = {"pos": log["next_pos"][r], "vel": log["next_vel"][r], "ang_vel": log["next_ang_vel"][r],
                       "rpy": np.array(p.getEulerFromQuaternion(log["next_quat"][r].tolist()))}
                d = diff(snap(e), ref)
                err[j, h - 1] = [d[c] for c in CH]
        finally:
            e.close()
    return err.max(0), [int(k) for k in ks]


def t6_cases():
    rng = np.random.default_rng(3)
    rand = rng.uniform(-1, 1, (80, 4)).astype(np.float32)
    fast = np.tile(np.array([1, 0, 0, 0], np.float32), (80, 1))
    cfg = EnvConfig(scenario="challenge")
    out = np.zeros((H, len(CH)))
    for acts, k in ((rand, 10), (rand, 20), (rand, 30), (fast, 5)):
        a = DreamNavEnv(cfg)
        a.reset(options={"layout_seed": 700501})
        for x in acts[:k]:
            a.step(x)
        s = a.get_sim_state()
        b = DreamNavEnv(cfg)
        b.reset(options={"layout_seed": 700501})
        b.set_sim_state(s)
        for h in range(1, H + 1):
            _, _, ta, ua, _ = a.step(acts[k + h - 1])
            _, _, tb, ub, _ = b.step(acts[k + h - 1])
            d = diff(snap(b), snap(a))
            out[h - 1] = np.maximum(out[h - 1], [d[c] for c in CH])
            if ta or ua or tb or ub:
                break
        a.close()
        b.close()
    return out


def main():
    log = load_log(LOG)
    a, ks = from_log(log)
    b = t6_cases()
    bound = np.maximum(a, b)
    res = {"rows": ks, "ref_log": {c: a[:, i].tolist() for i, c in enumerate(CH)},
           "t6": {c: b[:, i].tolist() for i, c in enumerate(CH)},
           "bound": {c: bound[:, i].tolist() for i, c in enumerate(CH)}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    for i, c in enumerate(CH):
        print(c, " ".join(f"h{h + 1}={bound[h, i]:.2e}(a{a[h, i]:.1e},t6{b[h, i]:.1e})" for h in range(H)))


if __name__ == "__main__":
    main()
