"""Compile-vs-eager tolerance, K4 (phase 12r Part 2 T13).

For fixed world-model batches and fixed policy start batches, the loss and all gradients are computed twice with
the same weights: eager, and with the callables that `compile=True` compiles (WorldModelLearner.rollout / .loss
and the critic; `--only rollout,loss,act,value` adds the actor, which fails and so stays eager). No optimiser step is taken: the learners' own `update` methods run with
`optimize_step` replaced by a recorder, so the compared code path is the production one.

  python scripts/p12r/compile_tolerance.py --device cuda --out runs/p12r/compile-tolerance-4090.json
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dreamnav.gpusim.layout_pool import LayoutPool, build_pool
from dreamnav.gpusim.spans import POOL_SPAN
from dreamnav.supermimic import policy_learner as policy_learner_mod
from dreamnav.supermimic import wm_learner as wm_learner_mod
from dreamnav.supermimic.runner import HISTORY, Runner, RunnerCfg

REL_LOSS, COSINE, REL_NORM = 1e-3, 0.999, 1e-2
COMPONENTS = ("wm", "actor", "critic")
PRODUCTION = ("rollout", "loss", "value")   # what compile=True compiles; the compiled actor ("act") fails T13


def recorder(log):
    """Stands in for optim.optimize_step: backward, record (loss, flat gradient), no clipping, no step."""

    def step(optimizers, loss, params, max_norm, clip_value=0.0):
        params = list(params)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().double().reshape(-1)
                          for p in params])
        log.append((float(loss.detach().double()), flat.cpu()))
        return torch.linalg.vector_norm(flat).to(loss.dtype)

    return step


def compiled_callables(runner):
    """The four candidates, compiled the way the learners compile; measure() applies the ones in `only`."""
    wl, pl = runner.wm_learner, runner.policy_learner
    set_mode(runner, None)
    return {"rollout": torch.compile(wl.rollout), "loss": torch.compile(wl.loss),
            "act": torch.compile(pl.actor), "value": torch.compile(pl.critic)}


def set_mode(runner, compiled):
    """compiled = None: eager (the class methods and the bare modules); else the dict of compiled callables."""
    wl, pl = runner.wm_learner, runner.policy_learner
    if compiled is None:
        wl.__dict__.pop("rollout", None)
        wl.__dict__.pop("loss", None)
        pl.act, pl.value = pl.actor, pl.critic
    else:
        set_mode(runner, None)                                # a callable left out of the dict stays eager
        for name in ("rollout", "loss"):
            if name in compiled:
                setattr(wl, name, compiled[name])
        pl.act, pl.value = compiled.get("act", pl.actor), compiled.get("value", pl.critic)


def compare(eager, comp):
    (le, ge), (lc, gc) = eager, comp
    ne, nc = float(torch.linalg.vector_norm(ge)), float(torch.linalg.vector_norm(gc))
    return {"rel_loss": abs(lc - le) / max(abs(le), 1e-12),
            "cosine": float(torch.dot(ge, gc)) / max(ne * nc, 1e-300),
            "rel_norm": abs(nc - ne) / max(ne, 1e-12),
            "finite": bool(torch.isfinite(ge).all() and torch.isfinite(gc).all()
                           and torch.isfinite(torch.tensor([le, lc])).all())}


def sample_start(runner):
    cfg, replay = runner.cfg, runner.replay
    if cfg.arm == "mlp":
        return {k: v[:, 0] for k, v in replay.sample(1, cfg.policy_batch).items()}, None, None
    hist, pad = replay.sample_causal(HISTORY, cfg.policy_batch)
    return {k: v[:, -1] for k, v in hist.items()}, hist, pad


def measure(runner, n_batches, only=PRODUCTION):
    """rows[component] = one compare() dict per recorded loss (wm: n; actor: n; critic: n x its minibatch steps)."""
    cfg = runner.cfg
    for n in runner.norms:
        n.eval()
    wm_batches = [runner.replay.sample(cfg.wm_horizon, cfg.wm_batch) for _ in range(n_batches)]
    starts = [sample_start(runner) for _ in range(n_batches)]
    compiled = compiled_callables(runner)
    compiled = {k: v for k, v in compiled.items() if k in only}       # () compares eager with eager
    gen_state = runner.policy_learner.generator.get_state()
    rows = {c: [] for c in COMPONENTS}
    log = []
    real = wm_learner_mod.optimize_step, policy_learner_mod.optimize_step
    wm_learner_mod.optimize_step = policy_learner_mod.optimize_step = recorder(log)

    def both(fn):
        out = []
        for mode in (None, compiled):
            set_mode(runner, mode)
            for n in runner.norms:
                n.eval()
            log.clear()
            fn()
            out.append(list(log))
        assert len(out[0]) == len(out[1]) and len(out[0]) > 0
        return out

    def policy(start, hist, pad):
        runner.policy_learner.generator.set_state(gen_state)      # the same critic minibatch permutation
        runner.policy_learner.update(start, hist, pad)

    try:
        for batch in wm_batches:
            eager, comp = both(lambda batch=batch: runner.wm_learner.update([batch]))
            rows["wm"] += [compare(e, c) for e, c in zip(eager, comp)]
        for start, hist, pad in starts:
            eager, comp = both(lambda start=start, hist=hist, pad=pad: policy(start, hist, pad))
            rows["actor"].append(compare(eager[0], comp[0]))
            rows["critic"] += [compare(e, c) for e, c in zip(eager[1:], comp[1:])]
    finally:
        wm_learner_mod.optimize_step, policy_learner_mod.optimize_step = real
        set_mode(runner, None)
        runner.policy_learner.generator.set_state(gen_state)
    return rows


def summarise(rows):
    out = {}
    for name, items in rows.items():
        worst = {"n": len(items), "rel_loss": max(r["rel_loss"] for r in items),
                 "cosine": min(r["cosine"] for r in items), "rel_norm": max(r["rel_norm"] for r in items),
                 "finite": all(r["finite"] for r in items)}
        worst["pass"] = bool(worst["finite"] and worst["rel_loss"] <= REL_LOSS and worst["cosine"] >= COSINE
                             and worst["rel_norm"] <= REL_NORM)
        out[name] = worst
    return out


def run(arm, device, pool, n_envs=4096, iterations=64, n_batches=20, env_config=None, only=PRODUCTION, **overrides):
    """Build the runner eager, collect `iterations` real rounds (no training), measure; returns the worst cases."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = RunnerCfg(arm=arm, seed=0, n_envs=n_envs, max_iterations=0, out=tmp, device=device, compile=False,
                        **overrides)
        runner = Runner(cfg, pool=pool, score_pool=None, env_config=env_config)
        for _ in range(iterations):
            runner.collect()
        return summarise(measure(runner, n_batches, only))


def main(argv=None):
    p = argparse.ArgumentParser(description="compile-vs-eager tolerance (phase 12r Part 2 T13)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--arms", default="mlp,gru")
    p.add_argument("--pool", default="", help="a saved LayoutPool; default: build --layouts layouts of the pool span")
    p.add_argument("--layouts", type=int, default=64)
    p.add_argument("--n-envs", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=64)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--out", default="")
    p.add_argument("--only", default=",".join(PRODUCTION),
                   help="comma list of rollout,loss,act,value to compile; '' compares eager with eager")
    a = p.parse_args(argv)
    pool = LayoutPool.load(a.pool) if a.pool else build_pool(list(range(POOL_SPAN[0], POOL_SPAN[0] + a.layouts)))
    result = {"device": a.device, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "",
              "tolerance": {"rel_loss": REL_LOSS, "cosine": COSINE, "rel_norm": REL_NORM}, "compiled": a.only,
              "arms": {}}
    for arm in [x for x in a.arms.split(",") if x]:
        result["arms"][arm] = run(arm, a.device, pool, n_envs=a.n_envs, iterations=a.iterations,
                                  n_batches=a.batches,
                                  only=tuple(x for x in a.only.split(",") if x))
        for name, w in result["arms"][arm].items():
            print(f"{arm:4s} {name:6s} n={w['n']:4d} rel_loss={w['rel_loss']:.3e} cosine={w['cosine']:.6f} "
                  f"rel_norm={w['rel_norm']:.3e} finite={w['finite']} {'PASS' if w['pass'] else 'FAIL'}", flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0 if all(w["pass"] for arm in result["arms"].values() for w in arm.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
