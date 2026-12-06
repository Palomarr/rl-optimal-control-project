"""Phase 12r T15, spec A16: E6 in fp32 per course, with the A11-style tolerance for the 10-step position limit.

1. Calibration (no PyBullet): the E6 policies fly the calibration courses in the fp32 and the fp64 replica;
   pos10_32 = 0.01 + 10 * max ||p32 - p64|| after 10 env steps, rounded up to 3 s.f.
2. Judged set C: PyBullet, fp32 replica and fp64 replica per policy. Per course: outcomes, gp, 10-step error,
   the first env step at which the fp32-vs-PyBullet gap exceeds 1 cm and the gap one step earlier.
3. Verdict by A16: PASS (every miss < pos10_32 < 0.10 m), STOP (a miss >= 0.10 m), else USER.

    sbatch --time=00:45:00 scripts/p12r/hpc/gpu.sbatch scripts/p12r/diag/e6_fp32.py --out runs/phase12r/gate/e6-fp32-a100.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

POS10 = 0.01  # the fp64 limit (gate.THRESHOLDS["E6"]["pos10"])
STOP = 0.10  # A16: a miss at or above this stops the launch
CAL_SPAN = (1420000, 1420050)  # spent phase 13 courses, calibration only


def up3(x: float) -> float:
    """Round up to 3 significant figures (same as scripts/p12r/fp32_thresholds.py)."""
    if x <= 0:
        return 0.0
    e = math.floor(math.log10(x)) - 2
    return float(f"{math.ceil(x / 10.0 ** e - 1e-9) * 10.0 ** e:.3g}")


def tolerance(cal_diffs) -> float:
    return up3(POS10 + 10.0 * float(np.max(cal_diffs)))


def first_over(traj_a, traj_b, limit=POS10):
    """(step, gap at that step, gap one step earlier) for the first common step with gap > limit, else None."""
    n = min(len(traj_a), len(traj_b))
    gap = np.linalg.norm(np.asarray(traj_a)[:n] - np.asarray(traj_b)[:n], axis=1)
    over = np.flatnonzero(gap > limit)
    if not len(over):
        return None
    s = int(over[0])
    return s, float(gap[s]), float(gap[s - 1]) if s > 0 else 0.0


def verdict(miss_errs, tol) -> str:
    if any(e >= STOP for e in miss_errs):
        return "STOP"
    if tol < STOP and all(e < tol for e in miss_errs):
        return "PASS"
    return "USER"


def gp_split(gp_b, gp_g, out_b, out_g) -> dict:
    """mean(gp_b - gp_g) split into the part from outcome-flip courses and the part from the rest."""
    d = np.asarray(gp_b, dtype=np.float64) - np.asarray(gp_g, dtype=np.float64)
    flip = np.array([x != y for x, y in zip(out_b, out_g)])
    n = len(d)
    return {"mean_diff": float(d.mean()), "from_flips": float(d[flip].sum() / n), "from_rest": float(d[~flip].sum() / n),
            "n_flips": int(flip.sum()), "n_abs_over_0p01": int((np.abs(d) > 0.01).sum()),
            "max_abs_rest": float(np.abs(d[~flip]).max()) if (~flip).any() else 0.0}


def fly(fn, *args):
    """fn(*args) -> course dicts; each gets "traj", the positions its goal_progress call was given (start first)."""
    import dreamnav.goal_progress as gpm

    orig, trajs = gpm.goal_progress, []

    def capture(start, goals, traj):
        trajs.append(np.asarray(traj, dtype=np.float64).copy())
        return orig(start, goals, traj)

    gpm.goal_progress = capture
    try:
        rows = fn(*args)
    finally:
        gpm.goal_progress = orig
    if len(trajs) != len(rows):
        raise RuntimeError(f"{len(trajs)} trajectories captured for {len(rows)} courses")
    for r, t in zip(rows, trajs):
        r["traj"] = t
    return rows


def _err10(a, b):
    return np.array([np.linalg.norm(np.asarray(x["pos10"]) - np.asarray(y["pos10"])) for x, y in zip(a, b)])


def main():
    import torch

    from dreamnav.config import EnvConfig
    from dreamnav.gpusim import gate
    from dreamnav.gpusim.reference import ppo_policy_fn

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--span", type=int, nargs=2, default=gate.E6_SPAN)
    ap.add_argument("--cal-span", type=int, nargs=2, default=CAL_SPAN)
    ap.add_argument("--policies", nargs="+", default=list(gate.E6_CKPTS), choices=tuple(gate.E6_CKPTS))
    a = ap.parse_args()
    ids, cal_ids = list(range(*a.span)), list(range(*a.cal_span))
    if set(ids) & set(cal_ids):
        raise SystemExit("calibration courses overlap the judged courses")
    config = EnvConfig(scenario="challenge")  # as gate.e6
    policies = {name: ppo_policy_fn(gate.E6_CKPTS[name]) for name in a.policies}
    print(f"E6FP32 device={a.device} judged={a.span} calibration={a.cal_span}", flush=True)

    cal = {}
    for name, pol in policies.items():
        d = _err10(gate.fly_gpusim(pol, cal_ids, config, torch.float32, a.device),
                   gate.fly_gpusim(pol, cal_ids, config, torch.float64, a.device))
        cal[name] = d
        print(f"CAL {name} n={len(d)} max={d.max():.3e} median={np.median(d):.3e}", flush=True)
    tol = tolerance(np.concatenate(list(cal.values())))
    print(f"CAL pos10_32={tol:.3g} m (= {POS10} + 10 x {max(float(d.max()) for d in cal.values()):.3e}, up to 3 s.f.)",
          flush=True)

    report = {"device": a.device, "span": list(a.span), "cal_span": list(a.cal_span), "pos10_32": tol,
              "cal_diff": {k: v.tolist() for k, v in cal.items()}, "policies": {}}
    arrays, all_miss = {}, []
    for name, pol in policies.items():
        b = fly(gate.fly_bullet, pol, ids, config)
        g32 = fly(gate.fly_gpusim, pol, ids, config, torch.float32, a.device)
        g64 = fly(gate.fly_gpusim, pol, ids, config, torch.float64, a.device)
        e32, e64, e3264 = _err10(b, g32), _err10(b, g64), _err10(g32, g64)
        rows = []
        for i, lid in enumerate(ids):
            fo = first_over(b[i]["traj"], g32[i]["traj"])
            n = min(len(b[i]["traj"]), len(g32[i]["traj"]))
            gap = np.linalg.norm(b[i]["traj"][:n] - g32[i]["traj"][:n], axis=1)
            rows.append({"course": lid, "outcome_bullet": b[i]["outcome"], "outcome_fp32": g32[i]["outcome"],
                         "outcome_fp64": g64[i]["outcome"], "gp_bullet": b[i]["gp"], "gp_fp32": g32[i]["gp"],
                         "gp_fp64": g64[i]["gp"], "err10_fp32": float(e32[i]), "err10_fp64": float(e64[i]),
                         "err10_fp32_vs_fp64": float(e3264[i]), "steps_bullet": len(b[i]["traj"]) - 1,
                         "steps_fp32": len(g32[i]["traj"]) - 1, "first_over_1cm": fo,
                         "gap_at_steps": {str(s): float(gap[s]) for s in (1, 2, 5, 8, 10, 15, 20, 30) if s < n}})
            arrays[f"{name}_{lid}_bullet"], arrays[f"{name}_{lid}_fp32"] = b[i]["traj"], g32[i]["traj"]
        miss = [r for r in rows if r["err10_fp32"] >= POS10]
        all_miss += [r["err10_fp32"] for r in miss]
        split32 = gp_split([r["gp_bullet"] for r in rows], [r["gp_fp32"] for r in rows],
                           [r["outcome_bullet"] for r in rows], [r["outcome_fp32"] for r in rows])
        report["policies"][name] = {"frac10_at_1cm": float((e32 < POS10).mean()), "frac10_at_tol": float((e32 < tol).mean()),
                                    "frac10_fp64_at_1cm": float((e64 < POS10).mean()), "gp_split_fp32": split32,
                                    "courses": rows}
        print(f"E6 {name} frac10@1cm={(e32 < POS10).mean():.2f} frac10@pos10_32={(e32 < tol).mean():.2f} "
              f"fp64 frac10@1cm={(e64 < POS10).mean():.2f} misses={len(miss)}")
        print(f"E6 {name} gp(bullet-fp32): mean={split32['mean_diff']:+.4f} from_flips={split32['from_flips']:+.4f} "
              f"({split32['n_flips']} courses) from_rest={split32['from_rest']:+.4f} "
              f"courses_with_|dgp|>0.01={split32['n_abs_over_0p01']} max_abs_rest={split32['max_abs_rest']:.4f}")
        for r in rows:
            flip = r["outcome_bullet"] != r["outcome_fp32"]
            if r["err10_fp32"] >= POS10 or flip or abs(r["gp_bullet"] - r["gp_fp32"]) > 0.01:
                tag = ("MISS " if r["err10_fp32"] >= POS10 else "") + ("FLIP" if flip else "")
                print(f"COURSE {name} {r['course']} {tag or 'DGP'} err10 fp32={r['err10_fp32']:.3e} fp64={r['err10_fp64']:.3e} "
                      f"fp32-fp64={r['err10_fp32_vs_fp64']:.3e} | outcome b/32/64={r['outcome_bullet']}/{r['outcome_fp32']}/"
                      f"{r['outcome_fp64']} | gp b/32/64={r['gp_bullet']:.3f}/{r['gp_fp32']:.3f}/{r['gp_fp64']:.3f} | steps b/32="
                      f"{r['steps_bullet']}/{r['steps_fp32']} | first>1cm={r['first_over_1cm']} | gaps={r['gap_at_steps']}")
        print(flush=True)
    v = verdict(all_miss, tol)
    report["verdict"], report["miss_errs"] = v, all_miss
    ok95 = all(p["frac10_at_tol"] >= 0.95 for p in report["policies"].values())
    report["frac10_at_tol_ok"] = ok95
    print(f"E6FP32 verdict={v} misses={len(all_miss)} max_miss={max(all_miss, default=0.0):.3e} pos10_32={tol:.3g} "
          f"frac10@pos10_32>=0.95: {ok95}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report), encoding="utf-8")
    np.savez_compressed(out.with_suffix(".npz"), **arrays)


if __name__ == "__main__":
    main()
