"""Phase 12r Part 2 T6: is the gradient of the clearance and of the lidar usable? (report tables)

Probe A: 4096 poses from uniform-random-policy GpuSim rollouts (pool = first 64 ids of POOL_SPAN) within 0.5 m
of an obstacle. Candidate 1 = autograd through geometry.clearance with the eager window; candidate 2 =
geometry.soft_clearance (envelope gradient). Reference = central finite differences of geometry.clearance,
h = 1e-4 m, float64, in the 3 position directions. Probe B: the same for lidar_ranges(...).amin(-1).
Both probes add 64 poses at the exact identity attitude, where every gradient must be finite.
Probe C: p_coll of the soft form on T3's P-sim transitions against the simulator's collision flag.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from dreamnav.gpusim import geometry
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.sim import GpuSim
from dreamnav.gpusim.spans import POOL_SPAN

H, N_POSES, N_IDENT = 1e-4, 4096, 64


def random_poses(pool, device):
    """Poses (float64) and layout rows of random-policy rollouts with 1 mm < clearance < 0.5 m."""
    sim = GpuSim(pool, 4096, device, dtype=torch.float32, seed=0)
    sim.reset()
    gen = torch.Generator(device="cpu").manual_seed(1)
    pos, quat, li = [], [], []
    with torch.no_grad():
        for _ in range(60):
            sim.step((torch.rand(4096, 4, generator=gen) * 2 - 1).to(device))
            pos.append(sim.rigid.pos.double().clone())
            quat.append(sim.rigid.quat.double().clone())
            li.append(sim.layout_index.clone())
    pos, quat, li = torch.cat(pos), torch.cat(quat), torch.cat(li)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    with torch.no_grad():
        cl = geometry.clearance(pos, quat, *boxes(pool, li, torch.float64))
    near = ((cl < 0.5) & (cl > 1e-3)).nonzero().squeeze(1)
    pick = near[torch.randperm(near.numel(), generator=torch.Generator().manual_seed(2))[:N_POSES].to(device)]
    return pos[pick], quat[pick], li[pick], int(near.numel())


def boxes(pool, li, dtype):
    return pool.box_c[li].to(dtype), pool.box_h[li].to(dtype), pool.box_mask[li]


def finite_diff(fn, pos):
    cols = []
    with torch.no_grad():
        for k in range(3):
            e = torch.zeros(3, dtype=pos.dtype, device=pos.device)
            e[k] = H
            cols.append((fn(pos + e) - fn(pos - e)) / (2 * H))
    return torch.stack(cols, dim=-1)


def grad_of(fn, pos, quat):
    p, q = pos.clone().requires_grad_(True), quat.clone().requires_grad_(True)
    gp, gq = torch.autograd.grad(fn(p, q).sum(), (p, q))
    return gp, gq


def judge(g, fd, sel):
    rel = (g - fd).norm(dim=-1) / fd.norm(dim=-1).clamp(min=1e-12)
    rel = rel[sel]
    return {"n": int(sel.sum()), "frac_rel_err_lt_5pct": float((rel < 0.05).double().mean()),
            "median_rel_err": float(rel.median()), "p95_rel_err": float(rel.quantile(0.95)),
            "pass": bool((rel < 0.05).double().mean() >= 0.95)}


def timed(fn, reps=5):
    fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/phase12r/t6")
    ap.add_argument("--transitions", default="runs/phase12r/t3/transitions-psim.pt")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pool = build_pool(range(POOL_SPAN[0], POOL_SPAN[0] + 64)).to(device)
    pos, quat, li, n_near = random_poses(pool, device)
    b64 = boxes(pool, li, torch.float64)
    res = {"device": device, "h": H, "poses": int(pos.shape[0]), "near_pool": n_near}

    # ---- probe A ----
    ref = lambda p: geometry.clearance(p, quat, *b64)
    with torch.no_grad():
        cl = ref(pos)
    fd = finite_diff(ref, pos)
    sel = cl > 1e-3
    geometry.COMPILE_WINDOW = False
    g1, q1 = grad_of(lambda p, q: geometry.clearance(p, q, *b64), pos, quat)
    geometry.COMPILE_WINDOW = True
    g2, q2 = grad_of(lambda p, q: geometry.soft_clearance(p, q, *b64), pos, quat)
    with torch.no_grad():
        dv64 = float((geometry.soft_clearance(pos, quat, *b64) - cl).abs().max())
        p32, q32, b32 = pos.float(), quat.float(), boxes(pool, li, torch.float32)
        dv32 = float((geometry.soft_clearance(p32, q32, *b32) - geometry.clearance(p32, q32, *b32)).abs().max())
        t_ref = timed(lambda: geometry.clearance(p32, q32, *b32))
        t_soft = timed(lambda: geometry.soft_clearance(p32, q32, *b32))
    t_soft_bw = timed(lambda: grad_of(lambda p, q: geometry.soft_clearance(p, q, *b32), p32, q32))
    geometry.COMPILE_WINDOW = False
    t_auto_bw = timed(lambda: grad_of(lambda p, q: geometry.clearance(p, q, *b32), p32, q32), reps=2)
    geometry.COMPILE_WINDOW = True
    res["A"] = {"clearance_min": float(cl.min()), "clearance_median": float(cl.median()),
                "autograd_eager": {**judge(g1, fd, sel), "finite": bool(torch.isfinite(g1).all() & torch.isfinite(q1).all()),
                                   "fwd_bwd_s": t_auto_bw},
                "soft_clearance": {**judge(g2, fd, sel), "finite": bool(torch.isfinite(g2).all() & torch.isfinite(q2).all()),
                                   "value_diff_fp64": dv64, "value_diff_fp32": dv32, "fwd_s": t_soft,
                                   "fwd_bwd_s": t_soft_bw, "clearance_fwd_s": t_ref, "fwd_ratio": t_soft / t_ref}}

    # ---- probe B ----
    lid = lambda p, q=quat: geometry.lidar_ranges(p, q, *b64).amin(-1)
    with torch.no_grad():
        rmin = lid(pos)
    fdl = finite_diff(lid, pos)
    gl, ql = grad_of(lambda p, q: lid(p, q), pos, quat)
    selb = rmin < 0.3
    res["B"] = {**judge(gl, fdl, selb), "finite": bool(torch.isfinite(gl).all() & torch.isfinite(ql).all()),
                "zero_grad_frac": float((gl[selb].norm(dim=-1) == 0).double().mean())}
    lidg = lambda p, q=quat: geometry.lidar_ranges_grad(p, q, *b64).amin(-1)
    gg, qg = grad_of(lambda p, q: lidg(p, q), pos, quat)
    with torch.no_grad():
        dvl = float((geometry.lidar_ranges_grad(pos, quat, *b64) - geometry.lidar_ranges(pos, quat, *b64)).abs().max())
    res["B_lidar_ranges_grad"] = {**judge(gg, fdl, selb), "value_diff_fp64": dvl,
                                  "finite": bool(torch.isfinite(gg).all() & torch.isfinite(qg).all())}

    # ---- identity attitude (level, yaw 0): every gradient must be finite ----
    ident = torch.zeros(N_IDENT, 4, dtype=torch.float64, device=device)
    ident[:, 3] = 1.0
    out = {}
    for dt in (torch.float64, torch.float32):
        pi, qi, bi = pos[:N_IDENT].to(dt), ident.to(dt), boxes(pool, li[:N_IDENT], dt)
        for name, fn in (("soft_clearance", lambda p, q, bi=bi: geometry.soft_clearance(p, q, *bi)),
                         ("soft_clearance_shrink", lambda p, q, bi=bi: geometry.soft_clearance(
                             p, q, *bi, shrink=geometry.CONTACT_SHRINK)),
                         ("lidar_min", lambda p, q, bi=bi: geometry.lidar_ranges(p, q, *bi).amin(-1)),
                         ("lidar_sum", lambda p, q, bi=bi: geometry.lidar_ranges(p, q, *bi).sum(-1)),
                         ("lidar_grad_min", lambda p, q, bi=bi: geometry.lidar_ranges_grad(p, q, *bi).amin(-1)),
                         ("lidar_grad_sum", lambda p, q, bi=bi: geometry.lidar_ranges_grad(p, q, *bi).sum(-1))):
            gp, gq = grad_of(fn, pi, qi)
            out[f"{name}/{str(dt).split('.')[-1]}"] = {
                "pos_finite": bool(torch.isfinite(gp).all()), "quat_finite": bool(torch.isfinite(gq).all()),
                "n_nonfinite": int((~torch.isfinite(gp)).sum() + (~torch.isfinite(gq)).sum())}
    res["identity"] = out

    # ---- probe C ----
    tr = torch.load(a.transitions, weights_only=True)
    nf = tr["next_full"].flatten(0, 1).to(device)
    lic = tr["layout_index"].flatten().to(device)
    coll = tr["collided"].flatten().to(device).bool()
    cls, ms = [], []
    with torch.no_grad():
        for i in range(0, nf.shape[0], 65536):
            s = slice(i, i + 65536)
            p, q = nf[s, 0:3].float(), nf[s, 3:7].float()
            cls.append(geometry.soft_clearance(p, q, *boxes(pool, lic[s], torch.float32),
                                               shrink=geometry.CONTACT_SHRINK))
            W = pool.W[lic[s]].float()
            ms.append(torch.stack([p[:, 0].abs() - 3.96, p[:, 1].abs() - (W - 0.04), 0.08 - p[:, 2],
                                   p[:, 2] - 2.96], dim=-1).amax(-1))
    clc, m = torch.cat(cls).double(), torch.cat(ms).double()
    res["C"] = {"transitions": int(coll.numel()), "collided": int(coll.sum())}
    for s in (0.005, 0.01, 0.02):
        pc = 1 - (1 - torch.sigmoid(m / s)) * (1 - torch.sigmoid((geometry.DELTA - clc) / s))
        res["C"][f"s={s}"] = {"mean_p_coll_collided": float(pc[coll].mean()),
                              "mean_p_coll_not_collided": float(pc[~coll].mean()),
                              "brier": float(((pc - coll.double()) ** 2).mean())}
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
