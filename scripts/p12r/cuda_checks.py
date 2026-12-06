"""CUDA-only checks owed by phase 12r Part 2 T13: bf16 GruDynamics, runner resume on CUDA, sampler draw cost.

  python scripts/p12r/cuda_checks.py --out docs/phases/12r-supermimic/cuda-checks-4090.json
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from sm_fixtures import two_route_pool
from test_sm_runner import ENV, W3, diff, snapshot

from dreamnav.supermimic.nets import GruDynamics
from dreamnav.supermimic.rep import REP
from dreamnav.supermimic.runner import Runner, RunnerCfg


def gru_bf16(batch=2048, steps=3):
    """Forward + backward through `steps` chained GruDynamics calls under its own bf16 autocast."""
    torch.manual_seed(0)
    net = GruDynamics().cuda()
    rep = torch.randn(batch, REP, device="cuda")
    aux = torch.randn(batch, 8, device="cuda")
    aux[:, 3:7] = torch.nn.functional.normalize(aux[:, 3:7], dim=1)
    hidden, loss = None, 0.0
    for _ in range(steps):
        aux, rep, hidden = net(rep, torch.randn(batch, 4, device="cuda"), aux, hidden)
        loss = loss + rep.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in net.parameters()]
    return {"batch": batch, "steps": steps, "loss": float(loss), "hidden_dtype": str(hidden.dtype),
            "all_params_have_grad": all(g is not None for g in grads),
            "finite": bool(torch.isfinite(loss) and all(torch.isfinite(g).all() for g in grads if g is not None)),
            "grad_norm": float(torch.cat([g.reshape(-1) for g in grads if g is not None]).float().norm())}


def make(tmp, name, arm, **kw):
    base = dict(arm=arm, seed=0, n_envs=8, max_iterations=16, out=str(Path(tmp) / name), buffer_size=32,
                save_interval=20, snapshot_interval=5, snapshot_until=10, wm_batches=10, wm_batch=16, wm_horizon=8,
                policy_batch=16, horizon=4, device="cuda", **W3)
    base.update(kw)
    return Runner(RunnerCfg(**base), pool=two_route_pool(), score_pool=None, env_config=ENV)


def devices(obj, path=""):
    """Paths of tensors in a nested state that are not on CUDA."""
    if isinstance(obj, torch.Tensor):
        return [] if obj.is_cuda else [path]
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in devices(v, f"{path}/{k}")]
    if isinstance(obj, (list, tuple)):
        return [p for i, v in enumerate(obj) for p in devices(v, f"{path}/{i}")]
    return []


def resume(arm):
    """a: 30 iterations straight; b: 17 then resume to 30. Reports whether resume runs and where a and c differ."""
    with tempfile.TemporaryDirectory() as tmp:
        a = make(tmp, "a", arm, max_iterations=30)
        a.run()
        b = make(tmp, "b", arm, max_iterations=17)
        b.run()
        torch.manual_seed(999)
        c = Runner.resume(str(Path(tmp) / "b"), max_iterations=30, pool=two_route_pool(), env_config=ENV)
        at_load = diff(snapshot(b), snapshot(c))
        opt_cpu = devices([o.state_dict()["state"] for o in (*c.wm_learner.optimizers,
                                                             *c.policy_learner.actor_optimizers,
                                                             *c.policy_learner.critic_optimizers)])
        c.run()
        end = diff(snapshot(a), snapshot(c))
        finite = all(bool(torch.isfinite(p).all()) for m in (c.dynamics, c.actor, c.critic) for p in m.parameters())
        return {"resumed_iteration": 17, "end_iteration": c.iteration, "diff_at_load": at_load,
                "optimizer_state_not_on_cuda": opt_cpu, "heldout_gen_device": str(c.heldout_gen.device),
                "diff_at_end": end, "stats_equal": c.stats == a.stats, "finite": finite}


def draw_cost(n_envs=4096, reps=50):
    """Mean time of ReturnSampler.draw against one collection iteration, at the production env count."""
    from dreamnav.gpusim.layout_pool import build_pool
    from dreamnav.gpusim.spans import POOL_SPAN
    with tempfile.TemporaryDirectory() as tmp:
        cfg = RunnerCfg(arm="mlp", seed=0, n_envs=n_envs, max_iterations=0, out=tmp, device="cuda")
        r = Runner(cfg, pool=build_pool(list(range(POOL_SPAN[0], POOL_SPAN[0] + 64))), score_pool=None)
        for _ in range(8):
            r.collect()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            r.collect()
        torch.cuda.synchronize()
        collect = (time.perf_counter() - t0) / reps
        gen = r.sampler.generator.get_state()
        mask = torch.ones(n_envs, dtype=torch.bool, device="cuda")
        t0 = time.perf_counter()
        for _ in range(reps):
            r.sampler.draw(mask, r.sim.layout_index)
        torch.cuda.synchronize()
        draw = (time.perf_counter() - t0) / reps
        r.sampler.generator.set_state(gen)
        return {"n_envs": n_envs, "collect_ms": collect * 1e3, "draw_ms": draw * 1e3, "draw_over_collect": draw / collect}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="")
    p.add_argument("--only", default="gru,resume,draw")
    a = p.parse_args(argv)
    result = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    checks = {"gru": lambda: gru_bf16(), "resume": lambda: {arm: resume(arm) for arm in ("mlp", "gru")},
              "draw": lambda: draw_cost()}
    for name in [x for x in a.only.split(",") if x]:
        try:
            result[name] = checks[name]()
        except Exception as e:  # noqa: BLE001 - the check reports the failure instead of hiding the other checks
            result[name] = {"error": f"{type(e).__name__}: {e}"}
        print(name, json.dumps(result[name]), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
