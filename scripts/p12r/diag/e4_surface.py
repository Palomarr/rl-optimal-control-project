"""Phase 12r T15 / spec A9: E4 at a larger n with a per-surface-kind breakdown of the disagreements.

Same stratum, oracle and replica flag as gate.e4 (near_surface stratum, seed = --seed + its PID_KINDS index),
plus, per sample, the surface nearest the drone (CONTACT_SHRINK clearance): wall (room boxes 0-3), ceiling (4),
floor (5), obstacle (layout boxes 6+) or plane (z = 0). Prints the gate's E4 lines and per kind: n, disagreements,
disagreement rate and max |clearance - DELTA|. A9 C-trigger: ceiling rate > 1 % or any ceiling band > 5e-4.

    python scripts/p12r/diag/e4_surface.py --e4-n 40000 --out runs/phase12r/gate/float64-e4-40k.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dreamnav.gpusim import geometry
from dreamnav.gpusim.gate import (
    THRESHOLDS,
    e4_result,
    e4_score,
    gpusim_precision,
    layout_boxes,
    report_lines,
)
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.oracle import BulletOracle
from dreamnav.gpusim.reference import load_log
from dreamnav.gpusim.strata import PID_KINDS, strata_states

KINDS = ("wall", "ceiling", "floor", "obstacle", "plane")


def box_kind(k: int) -> str:
    return "wall" if k < 4 else "ceiling" if k == 4 else "floor" if k == 5 else "obstacle"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="runs/phase12r/gate-ref/log.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--e4-n", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dtype = getattr(torch, a.dtype)
    log = load_log(a.log)
    pool = build_pool(sorted({int(x) for x in log["layout_id"]}))
    i_ns = len(PID_KINDS)  # gate.main: enumerate(PID_KINDS + ("near_surface", ...))
    s = strata_states("near_surface", a.e4_n, a.seed + i_ns, pool)
    lids = np.asarray(s["layout_id"])
    boxes = layout_boxes(lids)
    n = len(lids)
    bullet = np.zeros(n, dtype=bool)
    clear = np.zeros(n)
    kind = np.empty(n, dtype=object)
    oracle = BulletOracle()
    try:
        for lid in np.unique(lids):
            rows = np.nonzero(lids == lid)[0]
            bc, bh = boxes[int(lid)]
            oracle.clear_boxes()
            oracle.add_boxes(list(zip(bc, bh)))
            for i in rows:
                bullet[i] = oracle.contact(s["pos"][i], s["quat"][i])
            m = len(rows)
            c = torch.as_tensor(np.asarray(bc), dtype=dtype, device=a.device)[None].expand(m, -1, -1)
            h = torch.as_tensor(np.asarray(bh), dtype=dtype, device=a.device)[None].expand(m, -1, -1)
            pos = torch.as_tensor(np.asarray(s["pos"])[rows], dtype=dtype, device=a.device)
            quat = torch.as_tensor(np.asarray(s["quat"])[rows], dtype=dtype, device=a.device)
            nb = c.shape[1]
            with gpusim_precision():
                full = geometry.clearance(pos, quat, c, h, torch.ones(m, nb, dtype=torch.bool, device=a.device),
                                          shrink=geometry.CONTACT_SHRINK)
                per = []
                for k in range(nb):
                    mask = torch.zeros(m, nb, dtype=torch.bool, device=a.device)
                    mask[:, k] = True
                    per.append(geometry.clearance(pos, quat, c, h, mask, shrink=geometry.CONTACT_SHRINK))
                per.append(geometry.clearance(pos, quat, c, h, torch.zeros(m, nb, dtype=torch.bool, device=a.device),
                                              shrink=geometry.CONTACT_SHRINK))  # plane only (all boxes masked off)
            clear[rows] = full.double().cpu().numpy()
            # with box k alone the plane is still in the min, so per[k] <= plane: argmin picks the plane only
            # when no box is closer (ties go to the box, which is the surface the plane cannot be)
            P = torch.stack(per, dim=-1).double().cpu().numpy()
            arg = P.argmin(axis=-1)
            kind[rows] = ["plane" if j == nb else box_kind(int(j)) for j in arg]
    finally:
        oracle.close()
    rep = clear < geometry.DELTA
    res = {"E4": e4_result(e4_score(rep, bullet, clear))}
    for line in report_lines(res):
        print(line, flush=True)
    dis = rep != bullet
    band_lim = THRESHOLDS["E4"]["band"]
    by = {}
    for k in KINDS:
        sel = kind == k
        d = dis & sel
        off = np.abs(clear[d] - geometry.DELTA)
        by[k] = {"n": int(sel.sum()), "n_disagree": int(d.sum()),
                 "rate": float(d.sum() / sel.sum()) if sel.any() else 0.0,
                 "band": float(off.max()) if d.any() else 0.0, "n_outside_band": int((off > band_lim).sum()),
                 "rep_only": int((d & rep).sum()), "bullet_only": int((d & bullet).sum())}
        b = by[k]
        print(f"E4.kind.{k} n={b['n']} dis={b['n_disagree']} rate={b['rate']:.4f} band={b['band']:.3g} "
              f"outside={b['n_outside_band']} rep_only={b['rep_only']} bullet_only={b['bullet_only']}", flush=True)
    c = by["ceiling"]
    trig = c["rate"] > 0.01 or c["n_outside_band"] > 0
    print(f"A9.C_trigger {'YES' if trig else 'no'}", flush=True)
    res["by_kind"] = by
    res["a9_c_trigger"] = trig
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
