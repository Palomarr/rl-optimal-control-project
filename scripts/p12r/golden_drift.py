"""Phase 12r: how this machine's sim-hook rollout differs from the golden recorded on the 4090 box.

Prints, per float key, the first differing step with the size of that difference, the difference at fixed steps,
and the largest step-to-step growth. Rounding drift starts near 1e-16 (fp64 state; 1e-7 relative once it reaches
the fp32 observations) and grows gradually; a first difference far above that, or a jump at one step, is a bug.

    python scripts/p12r/golden_drift.py            (from the repo root; --nudge N is the local self-check)
"""
import argparse
import sys

import torch

sys.path.insert(0, "tests")  # run from the repo root
import test_sm_sim_hook as t

MARKS = (0, 1, 2, 5, 10, 20, 50, 99, 100, 101, 110, 150, 200, 250, 299)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--nudge", type=int, default=0, help="self-check: move the start position by N fp64 ulps")
    a = p.parse_args(argv)
    golden = torch.load(t.GOLDEN, weights_only=True)
    if a.nudge:
        real = t.GpuSim.reset

        def nudged(self, *args, **kw):
            r = real(self, *args, **kw)
            for _ in range(a.nudge):
                self.rigid.pos.copy_(torch.nextafter(self.rigid.pos, torch.full_like(self.rigid.pos, 1e9)))
            return r
        t.GpuSim.reset = nudged
    out = t._rollout()
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        cpu = next((x.split(":", 1)[1].strip() for x in f if x.startswith("model name")), "?")
    print(f"DRIFT machine: {cpu} | torch {torch.__version__}")
    recorded = t.GOLDEN.with_suffix(".platform")
    print(f"DRIFT golden:  {recorded.read_text(encoding='utf-8').strip() if recorded.exists() else '4090 box'}")
    print(f"DRIFT threads={torch.get_num_threads()} nudge={a.nudge}")
    done_g = golden["terminated"] | golden["truncated"]
    done_o = out["terminated"] | out["truncated"]
    print(f"DRIFT golden episode ends at steps {sorted(set(done_g.nonzero()[:, 0].tolist()))}")
    bad = (done_g != done_o).any(1).nonzero()[:, 0].tolist()
    print(f"DRIFT first step where an episode end differs: {bad[0] if bad else 'none'}")
    for k in ("obs", "policy_obs", "reward"):
        g, o = golden[k].double().flatten(1), out[k].double().flatten(1)
        d = (g - o).abs()
        per = d.max(1).values
        nz = per.nonzero()[:, 0].tolist()
        if not nz:
            print(f"DRIFT {k}: identical at all 300 steps")
            continue
        s = nz[0]
        j = int(d[s].argmax())
        print(f"DRIFT {k} ({golden[k].dtype}): first differing step {s}, {int((d[s] > 0).sum())} of {d.shape[1]} "
              f"values differ; largest abs {d[s, j]:.3e} on golden value {g[s, j]:.9g} "
              f"(relative {d[s, j] / max(abs(g[s, j]), 1e-300):.3e})")
        print(f"DRIFT {k} max abs diff at step: " + "  ".join(f"{m}:{per[m]:.1e}" for m in MARKS))
        ratio = per[s + 1:] / per[s:-1].clamp_min(1e-300)
        ok = per[s:-1] > 0
        if bool(ok.any()):
            r = torch.where(ok, ratio, torch.zeros_like(ratio))
            i = int(r.argmax())
            print(f"DRIFT {k} largest one-step growth: x{r[i]:.1f} at step {s + 1 + i} "
                  f"({per[s + i]:.1e} -> {per[s + 1 + i]:.1e})")
        for tol in (1e-6, 1e-5, 1e-3):
            over = (per > tol).nonzero()[:, 0].tolist()
            print(f"DRIFT {k} first step above {tol:g}: {over[0] if over else 'never'}")
    for k in sorted(golden):
        if k.startswith("state_") and golden[k].is_floating_point():
            print(f"DRIFT end {k}: max abs diff {(golden[k].double() - out[k].double()).abs().max():.3e}")


if __name__ == "__main__":
    main()
