"""Phase 12r Part 2 T3: `c` check, yaw-target closed form, and force_quat restore error (report tables).

Real GpuSim data, fp32: pool = the first 64 ids of POOL_SPAN, 4096 envs x 200 steps, for a uniform-random
policy and for P-sim's psim-s0 final checkpoint. For every transition the oracle prediction (the true deltas
read from the stored next state) is integrated with c in {25/48, 1/2, 1} by rep.apply_prediction.
The next state of a finished row is captured just before the simulator resets it.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.reference import ppo_policy_fn
from dreamnav.gpusim.rotations import quat_to_matrix
from dreamnav.gpusim.sim import GpuSim
from dreamnav.gpusim.spans import POOL_SPAN
from dreamnav.supermimic import rep

CS = {"25/48": 25 / 48, "1/2": 0.5, "1": 1.0}
PSIM = "runs/phase12/train/psim-s0/ckpt-final"


def hooked_step(sim):
    """step(a) -> (step outputs, next full state [n, 20] taken before any reset of finished rows)."""
    snap = {}
    orig = sim.reset_rows

    def reset_rows(mask, layout_index, start_override=None):
        snap["full"] = rep.full_from_sim(sim)
        return orig(mask, layout_index, start_override)

    sim.reset_rows = reset_rows

    def step(a):
        snap.pop("full", None)
        out = sim.step(a)
        return out, snap["full"] if "full" in snap else rep.full_from_sim(sim)

    return step


def angle(qa, qb):
    """Rotation angle between two xyzw quaternions, fp64, well conditioned near 0."""
    qa, qb = qa.double(), qb.double()
    w = (qa * qb).sum(-1).abs()
    v = torch.linalg.cross(qa[..., :3], qb[..., :3]) + qa[..., 3:] * qb[..., :3] - qb[..., 3:] * qa[..., :3]
    return 2 * torch.atan2(v.norm(dim=-1), w)


class Acc:
    def __init__(self):
        self.s = {}

    def add(self, key, sq, mask):
        a = self.s.setdefault(key, [0.0, 0])
        a[0] += float(sq[mask].sum())
        a[1] += int(mask.sum())

    def rms(self, key):
        s, n = self.s[key]
        return math.sqrt(s / max(n, 1))

    def n(self, key):
        return self.s[key][1]


def oracle(full0, full1):
    r0, r1 = rep.represent(full0), rep.represent(full1)
    Rt = quat_to_matrix(full0[:, 3:7]).transpose(-1, -2)
    dv = (Rt @ full1[:, 7:10].unsqueeze(-1)).squeeze(-1) - r0[:, 4:7]
    dw = (Rt @ full1[:, 10:13].unsqueeze(-1)).squeeze(-1) - r0[:, 7:10]
    return r0, torch.cat([dv, dw, r1[:, 11:12] - r0[:, 11:12], r1[:, 12:15] - r0[:, 12:15]], dim=-1)


def run(name, pool, device, n_envs, n_steps, policy, save):
    sim = GpuSim(pool, n_envs, device, dtype=torch.float32, seed=0)
    sim2 = GpuSim(pool, n_envs, device, dtype=torch.float32, seed=0)
    step, step2 = hooked_step(sim), hooked_step(sim2)
    gen = torch.Generator(device="cpu").manual_seed(1)
    _, pobs = sim.reset()
    acc, yaw_max, fq_differs, n_coll, n_succ, n_done = Acc(), 0.0, 0, 0, 0, 0
    rows = {k: [] for k in ("full", "next_full", "action", "layout_index", "collided", "contact_clearance")}
    for _ in range(n_steps):
        if policy is None:
            a = torch.rand(n_envs, 4, generator=gen) * 2 - 1
        else:
            a = torch.from_numpy(np.asarray(policy(pobs.cpu().numpy()), dtype=np.float32))
        a = a.to(device).clamp(-1.0, 1.0)
        st = sim.get_state()
        layout = sim.layout_index.clone()
        full0 = rep.full_from_sim(sim)
        (_, pobs, _, term, trunc, info), full1 = step(a)
        coll = info["collision"]
        ok = ~coll
        every = torch.ones_like(ok)
        n_coll += int(coll.sum())
        n_succ += int(info["success"].sum())
        n_done += int((term | trunc).sum())

        r0, pred = oracle(full0, full1)
        aux0 = rep.extract_aux(full0)
        for cname, c in CS.items():
            rep.C_SUB = c
            aux_n, _ = rep.apply_prediction(aux0, r0, pred, a[:, 3])
            pe = ((aux_n[:, 0:3].double() - full1[:, 0:3].double()) ** 2).sum(-1)
            oe = angle(aux_n[:, 3:7], full1[:, 3:7]) ** 2
            for tag, m in (("all", every), ("nocoll", ok)):
                acc.add(f"pos/{cname}/{tag}", pe, m)
                acc.add(f"ori/{cname}/{tag}", oe, m)
        rep.C_SUB = 25 / 48
        yerr = rep.wrap(aux_n[:, 7].double() - full1[:, 19].double()).abs()
        if bool(ok.any()):
            yaw_max = max(yaw_max, float(yerr[ok].max()))

        # restore error: the true pre-step state with force_quat := quat, stepped once with the same action
        fq_differs += int((st["force_quat"] != st["quat"]).any(-1).sum())
        st2 = dict(st)
        st2["force_quat"] = st["quat"].clone()
        sim2.set_state(st2)
        (_, _, _, _, _, info2), full2 = step2(a)
        both = ok & ~info2["collision"]
        acc.add("restore/pos", ((full2[:, 0:3].double() - full1[:, 0:3].double()) ** 2).sum(-1), both)
        acc.add("restore/ori", angle(full2[:, 3:7], full1[:, 3:7]) ** 2, both)

        if save:
            for k, v in (("full", full0), ("next_full", full1), ("action", a), ("layout_index", layout),
                         ("collided", coll), ("contact_clearance", info["contact_clearance"].float())):
                rows[k].append(v.cpu())
    n = n_envs * n_steps
    out = {"policy": name, "transitions": n, "collisions": n_coll, "successes": n_succ, "done": n_done,
           "yaw_target_max_abs_err_nocoll": yaw_max, "force_quat_differs_from_quat": fq_differs,
           "restore": {"n": acc.n("restore/pos"), "pos_rms_m": acc.rms("restore/pos"),
                       "ori_rms_rad": acc.rms("restore/ori")},
           "c": {cname: {tag: {"n": acc.n(f"pos/{cname}/{tag}"), "pos_rms_m": acc.rms(f"pos/{cname}/{tag}"),
                               "ori_rms_rad": acc.rms(f"ori/{cname}/{tag}")} for tag in ("all", "nocoll")}
                 for cname in CS}}
    if save:
        torch.save({k: torch.stack(v) for k, v in rows.items()}, save)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", default="runs/phase12r/t3")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pool = build_pool(range(POOL_SPAN[0], POOL_SPAN[0] + 64))
    with torch.no_grad():
        res = [run("random", pool, device, a.envs, a.steps, None, None),
               run("psim-s0-final", pool, device, a.envs, a.steps, ppo_policy_fn(PSIM),
                   out / "transitions-psim.pt")]
    (out / "c_check.json").write_text(json.dumps({"device": device, "dtype": "float32", "envs": a.envs,
                                                  "steps": a.steps, "runs": res}, indent=1))
    for r in res:
        print(f"{r['policy']}: n={r['transitions']} coll={r['collisions']} succ={r['successes']} "
              f"yaw_max={r['yaw_target_max_abs_err_nocoll']:.3e} fq!=q={r['force_quat_differs_from_quat']}")
        for cname, d in r["c"].items():
            print(f"  c={cname:5s} all pos {d['all']['pos_rms_m']:.3e} ori {d['all']['ori_rms_rad']:.3e} | "
                  f"nocoll pos {d['nocoll']['pos_rms_m']:.3e} ori {d['nocoll']['ori_rms_rad']:.3e}")
        print(f"  restore pos {r['restore']['pos_rms_m']:.3e} ori {r['restore']['ori_rms_rad']:.3e} "
              f"(n={r['restore']['n']})")


if __name__ == "__main__":
    main()
