"""Phase 12r Part 2 T14 timing probe: per-stage cost of S-mlp, S-gru and P-gpu at full size, the saved pools, the
A1 ratio with the real 19-in / 10-out dynamics (spec A7, plan E1), and the T13 checks repeated on this GPU.

  CPU job, once:   python scripts/p12r/timing_probe.py --build-pools --pools $SCRATCH/p12r-pools
  GPU job:         python scripts/p12r/timing_probe.py --pools $SCRATCH/p12r-pools --out probe.json
  local smoke:     python scripts/p12r/timing_probe.py --tiny --out <file>

Timing windows (600 iterations = 240 rounds at the update-to-data ratio 0.4): the first 100 iterations warm up
(compilation included), iterations 100-349 are timed per iteration with no inner timers (the number the N
arithmetic uses), iterations 350-599 = the last 100 rounds are timed per stage with a CUDA synchronise at each
boundary (the split; its total is an upper bound because the synchronises stop the stages overlapping).

A1 (registered before the A100 measurement): the deciding ratio is the A8/A14 protocol of a1_precheck.py with the
network sized as the real S-mlp dynamics MLP (19 in, 10 out, bare MLP, bf16, compiled both sides); the ratio with
the full Dynamics.forward (normalisation + state update) is reported only. Threshold 10, as before.
"""

import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dreamnav.gpusim import geometry
from dreamnav.gpusim.layout_pool import LayoutPool, build_pool
from dreamnav.gpusim.spans import POOL_SPAN
from dreamnav.supermimic import policy_learner as pl_mod
from dreamnav.supermimic import runner as runner_mod
from dreamnav.supermimic.nets import Dynamics
from dreamnav.supermimic.ratio import Ratio
from dreamnav.supermimic.rep import REP
from dreamnav.supermimic.runner import SCORE_IDS, Runner, RunnerCfg

MARGIN, CAP_GPU_H, N_CAP, N_MIN = 1.15, 250.0, 320000, 20000
N_ENVS, PPO_STEPS, SAVE_EVERY, A1_THRESHOLD = 4096, 24, 1000, 10.0
TINY = {"n_envs": 64, "iterations": 60, "fine_rounds": 8, "layouts": 4, "score_layouts": 2, "ppo_rollouts": 3,
        "overrides": {"buffer_size": 64, "wm_batch": 32, "policy_batch": 64, "horizon": 4,
                      "dyn_hidden": (64, 64, 64), "actor_hidden": (64, 64, 64, 64)}}


# ------------------------------------------------------------------ N arithmetic
def n_saves(n: int) -> int:
    """Scored saves of one run of n iterations: at it % 1000 == 0 and at the last iteration, n - 1."""
    n = int(n)
    return len(set(range(0, n, SAVE_EVERY)) | ({n - 1} if n > 0 else set()))


def gpu_hours(n: int, t: dict, margin: float = MARGIN) -> float:
    """GPU-hours of the 9 runs (3 seeds x S-mlp, S-gru, P-gpu) at N iterations; every time carries `margin`.

    t: seconds per iteration (mlp_iter, gru_iter), per P-gpu rollout of 24 * 4096 transitions (ppo_rollout) and per
    scored save (mlp_save, gru_save, ppo_save). Each run saves every 1000 iterations and at its end; P-gpu flies N * 4096 transitions.
    """
    n = int(n)
    saves = n_saves(n)
    rollouts = -(-n // PPO_STEPS)
    per_seed = (n * (t["mlp_iter"] + t["gru_iter"]) + rollouts * t["ppo_rollout"]
                + saves * (t["mlp_save"] + t["gru_save"] + t["ppo_save"]))
    return 3 * margin * per_seed / 3600.0


def solve_n(t: dict, cap_h: float = CAP_GPU_H, margin: float = MARGIN) -> int:
    """The largest multiple of 1000, at most N_CAP, whose 9 runs fit in cap_h GPU-hours; 0 if 1000 does not fit."""
    for n in range(N_CAP, 0, -SAVE_EVERY):
        if gpu_hours(n, t, margin) <= cap_h:
            return n
    return 0


def windows(iterations: int, fine_rounds: int) -> tuple:
    """((coarse_from, coarse_to), (fine_from, fine_to)): the fine window is the shortest tail holding fine_rounds
    training rounds, the coarse window the same number of rounds before it; a run too short for both splits what
    follows iteration 0 in half."""
    ratio = Ratio()
    reps = [ratio(it) for it in range(iterations)]

    def back(end, rounds):
        start, got = end, 0
        while start > 1 and got < rounds:
            start -= 1
            got += reps[start]
        return start, got

    fine_from, got = back(iterations, fine_rounds)
    coarse_from, got2 = back(fine_from, fine_rounds)
    if got < fine_rounds or got2 < fine_rounds:
        fine_from = 1 + (iterations - 1) // 2
        coarse_from = 1
    return (coarse_from, fine_from), (fine_from, iterations)


# ------------------------------------------------------------------ timers
class Timers:
    """Wall-clock accumulators with a device synchronise before and after each timed call; inert while off."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.t, self.n = defaultdict(float), defaultdict(int)
        self.on = False

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def wrap(self, fn, key, gate=None, after=None):
        def timed(*a, **kw):
            if not self.on or (gate is not None and not gate()):
                return fn(*a, **kw)
            name = key(*a, **kw) if callable(key) else key
            self.sync()
            t0 = time.perf_counter()
            out = fn(*a, **kw)
            self.sync()
            now = time.perf_counter()
            self.t[name] += now - t0
            self.n[name] += 1
            if after is not None:
                after(name, now)
            return out
        return timed


class GpuWatch:
    """Samples nvidia-smi utilisation (%) of the visible GPU in a thread; empty where nvidia-smi is missing."""

    def __init__(self, period=2.0):
        self.period, self.samples, self._stop = period, [], threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(self.period):
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                     check=False, capture_output=True, text=True, timeout=10).stdout.split()
                self.samples.append(float(out[0]))
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                return

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=15)

    def summary(self):
        s = self.samples
        return {"n": len(s), "mean": statistics.fmean(s) if s else None, "median": statistics.median(s) if s else None}


def _memory(device):
    if torch.device(device).type != "cuda":
        return {}
    return {"peak_allocated_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2 ** 30,
            "total_gb": torch.cuda.get_device_properties(0).total_memory / 2 ** 30}


# ------------------------------------------------------------------ S arms
def probe_arm(arm, pool, score_pool, n_envs=N_ENVS, iterations=600, fine_rounds=100, device="cuda", work=".",
              compile=True, env_config=None, overrides=None) -> dict:
    """Run `iterations` iterations of the runner's loop (no saves on the way), then one scored save."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    cfg = RunnerCfg(arm=arm, seed=0, n_envs=n_envs, max_iterations=iterations, out=str(Path(work) / arm),
                    compile=compile, device=device, **(overrides or {}))
    t0 = time.perf_counter()
    runner = Runner(cfg, pool=pool, score_pool=score_pool, env_config=env_config)
    build_s = time.perf_counter() - t0
    timers = Timers(dev)
    learner, env = runner.policy_learner, runner.imagined
    state = {"in_policy": False, "actor_done": 0.0}
    inside = lambda: state["in_policy"]

    def policy_update(*a, **kw):
        state["in_policy"] = True
        try:
            return real_update(*a, **kw)
        finally:
            state["in_policy"] = False

    def after_policy(_name, now):
        timers.t["critic_fit"] += now - state["actor_done"]

    def step_key(optimizers, *_a, **_kw):
        return "actor_step" if optimizers is learner.actor_optimizers else "critic_step"

    def after_step(name, now):
        if name == "actor_step":
            state["actor_done"] = now

    real_update = learner.update
    saved = (geometry.lidar_ranges_grad, geometry.soft_clearance, pl_mod.optimize_step, runner_mod.score_actor)
    runner.collect = timers.wrap(runner.collect, "collect")
    runner.replay.sample = timers.wrap(runner.replay.sample, "sample")
    runner.replay.sample_causal = timers.wrap(runner.replay.sample_causal, "sample")
    runner.wm_learner.update = timers.wrap(runner.wm_learner.update, "wm_update")
    learner.update = timers.wrap(policy_update, "policy_update", after=after_policy)
    env.reset = timers.wrap(env.reset, "imagination")
    env.step = timers.wrap(env.step, "imagination")
    learner.act = timers.wrap(learner.act, "actor_forward")
    geometry.lidar_ranges_grad = timers.wrap(saved[0], "lidar", gate=inside)
    geometry.soft_clearance = timers.wrap(saved[1], "clearance", gate=inside)
    pl_mod.optimize_step = timers.wrap(saved[2], step_key, gate=inside, after=after_step)
    score = Timers(dev)
    score.on = True
    runner_mod.score_actor = score.wrap(saved[3], "score")
    (c0, c1), (f0, f1) = windows(iterations, fine_rounds)
    coarse, fine, rounds = [], [], {"coarse": 0, "fine": 0}
    try:
        with GpuWatch() as watch:
            for it in range(iterations):
                timers.on = f0 <= it < f1
                if it == c0:
                    watch.samples.clear()
                before = runner.rounds
                runner._sync()
                t0 = time.perf_counter()
                runner.collect()
                for _ in range(runner.ratio(it)):
                    if runner.replay.num_transitions < cfg.wm_horizon:
                        continue
                    runner.train_round()
                runner._sync()
                dt = time.perf_counter() - t0
                runner.iteration = it + 1
                if c0 <= it < c1:
                    coarse.append(dt)
                    rounds["coarse"] += runner.rounds - before
                elif it >= f0:
                    fine.append(dt)
                    rounds["fine"] += runner.rounds - before
        timers.on = False
        runner._sync()
        t0 = time.perf_counter()
        runner.save(iterations - 1)
        runner._sync()
        save_s = time.perf_counter() - t0
    finally:
        geometry.lidar_ranges_grad, geometry.soft_clearance, pl_mod.optimize_step, runner_mod.score_actor = saved
    nr = max(rounds["fine"], 1)
    per_round = {k: timers.t[k] / nr for k in ("sample", "wm_update", "policy_update", "imagination", "lidar",
                                               "clearance", "actor_forward", "actor_step", "critic_fit")}
    round_s = per_round["sample"] + per_round["wm_update"] + per_round["policy_update"]
    resume = Path(cfg.out) / "resume.pt"
    return {"arm": arm, "n_envs": n_envs, "iterations": iterations, "compile": bool(compile), "build_s": build_s,
            "window_coarse": [c0, c1], "window_fine": [f0, f1], "rounds_coarse": rounds["coarse"],
            "rounds_fine": rounds["fine"], "s_per_iteration": statistics.fmean(coarse),
            "s_per_iteration_median": statistics.median(coarse), "s_per_iteration_max": max(coarse),
            "s_per_iteration_timed": statistics.fmean(fine), "collect_s": timers.t["collect"] / max(len(fine), 1),
            "per_round": per_round, "round_s": round_s,
            "lidar_clearance_share": (per_round["lidar"] + per_round["clearance"]) / round_s if round_s else 0.0,
            "save_s": save_s, "score_s": score.t["score"], "resume_bytes": resume.stat().st_size,
            "gpu_util": watch.summary(), "memory": _memory(device)}


# ------------------------------------------------------------------ P-gpu
def probe_ppo(pool, score_pool, n_envs=N_ENVS, rollouts=6, device="cuda", work=".", env_config=None) -> dict:
    """`rollouts` PPO rollouts with a scored save after each; seconds per rollout excludes the first (warm-up)."""
    from dreamnav.supermimic import ppo_gpu

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    size = ppo_gpu.N_STEPS * n_envs
    marks, real_save = [], ppo_gpu._save

    def timed_save(directory, ppo, venv, sim, transitions, wall_s, *rest):
        t0 = time.perf_counter()
        real_save(directory, ppo, venv, sim, transitions, wall_s, *rest)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        marks.append((int(transitions), float(wall_s), time.perf_counter() - t0))

    ppo_gpu._save = timed_save
    try:
        with GpuWatch() as watch:
            ppo_gpu.train_ppo_gpu(0, rollouts * size, Path(work) / "ppo", (), (), [size * k for k in range(1, rollouts + 1)],
                                  n_envs=n_envs, device=device, pool=pool, score_pool=score_pool, env_config=env_config)
    finally:
        ppo_gpu._save = real_save
    walls = [m[1] for m in marks]
    steps = [b - a for a, b in itertools.pairwise(walls)]
    return {"n_envs": n_envs, "rollouts": len(marks), "transitions_per_rollout": size, "first_rollout_s": walls[0],
            "s_per_rollout": statistics.fmean(steps), "s_per_rollout_max": max(steps),
            "save_s": statistics.fmean(m[2] for m in marks), "save_s_max": max(m[2] for m in marks),
            "gpu_util": watch.summary(), "memory": _memory(device)}


# ------------------------------------------------------------------ A1 with the real sizes
def a1_ratio(n_envs=N_ENVS, device="cuda", hidden=(2048, 2048, 2048)) -> dict:
    import a1_precheck as a1

    dev = torch.device(device)
    sim_tps, sim_secs, _ = a1.sim_rate(n_envs, dev, compile_=True)
    net = Dynamics(hidden=tuple(hidden)).to(dev).eval()
    x = torch.randn(n_envs, REP + 4, device=dev)
    rep, action, aux = torch.randn(n_envs, REP, device=dev), torch.rand(n_envs, 4, device=dev) * 2 - 1, \
        torch.randn(n_envs, 8, device=dev)
    aux[:, 3:7] = torch.nn.functional.normalize(aux[:, 3:7], dim=1)
    mlp, full = torch.compile(net.mlp, dynamic=True), torch.compile(net, dynamic=True)

    def bare(_i):
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
            mlp(x)

    def whole(_i):
        with torch.no_grad():
            full(rep, action, aux)

    out = {"n_envs": n_envs, "hidden": list(hidden), "in": REP + 4, "out": net.mlp[-1].out_features,
           "sim_tps": sim_tps, "sim_secs": sim_secs, "threshold": A1_THRESHOLD}
    for name, fn in (("mlp", bare), ("forward", whole)):
        a1._first(fn, dev)
        secs = a1._time(fn, dev)
        tps = n_envs * a1.ITERS / statistics.median(secs)
        out[name] = {"tps": tps, "secs": secs, "ratio": tps / sim_tps}
    out["ratio"] = out["mlp"]["ratio"]
    out["pass"] = bool(out["ratio"] >= A1_THRESHOLD)
    return out


# ------------------------------------------------------------------ pools, T13, main
def ensure_pools(directory, layouts=0, score_layouts=0, workers=8, build=False) -> tuple:
    """(train pool, score pool, seconds spent building); builds a missing file only when `build`."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    train_ids = list(range(*POOL_SPAN))[:layouts or None]
    score_ids = list(SCORE_IDS)[:score_layouts or None]
    out, spent = [], 0.0
    for name, ids in (("train.pt", train_ids), ("score.pt", score_ids)):
        path = directory / name
        if not path.exists():
            if not build:
                raise FileNotFoundError(f"{path} is missing: run --build-pools first")
            t0 = time.perf_counter()
            pool = build_pool(ids, workers=workers)
            tmp = path.with_suffix(".tmp")
            pool.save(tmp)
            os.replace(tmp, path)
            spent += time.perf_counter() - t0
            print(f"PROBE pool {name} layouts={len(ids)} built in {time.perf_counter() - t0:.1f} s", flush=True)
        pool = LayoutPool.load(path)
        if [int(i) for i in pool.ids] != ids:
            raise ValueError(f"{path} does not hold the expected {len(ids)} layout ids")
        out.append(pool)
    return out[0], out[1], spent


def run_t13(out_dir, tiny=False) -> dict:
    here = Path(__file__).resolve().parent
    extra = ["--layouts", "4", "--n-envs", "64", "--iterations", "16", "--batches", "2"] if tiny else []
    jobs = {"compile_tolerance": [str(here / "compile_tolerance.py"), "--out",
                                  str(Path(out_dir) / "compile-tolerance.json"), *extra],
            "cuda_checks": [str(here / "cuda_checks.py"), "--out", str(Path(out_dir) / "cuda-checks.json")]}
    result = {}
    for name, args in jobs.items():
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, *args], check=False, capture_output=True, text=True, cwd=ROOT)
        result[name] = {"returncode": p.returncode, "seconds": time.perf_counter() - t0,
                        "stdout": p.stdout[-4000:], "stderr": p.stderr[-2000:]}
        print(f"PROBE t13 {name} exit={p.returncode}\n{p.stdout[-4000:]}", flush=True)
    return result


def n_table(result) -> dict:
    """The N arithmetic from the measured times; None while a time is missing."""
    try:
        t = {"mlp_iter": result["arms"]["mlp"]["s_per_iteration"], "gru_iter": result["arms"]["gru"]["s_per_iteration"],
             "ppo_rollout": result["ppo"]["s_per_rollout"], "mlp_save": result["arms"]["mlp"]["save_s"],
             "gru_save": result["arms"]["gru"]["save_s"], "ppo_save": result["ppo"]["save_s"]}
    except KeyError:
        return None
    n = solve_n(t)
    return {"times": t, "margin": MARGIN, "cap_gpu_h": CAP_GPU_H, "n": n, "gpu_hours_at_n": gpu_hours(n, t),
            "gpu_hours_at_cap": gpu_hours(N_CAP, t), "gpu_hours_at_min": gpu_hours(N_MIN, t),
            "per_run_hours_at_n": {"mlp": MARGIN * (n * t["mlp_iter"] + n_saves(n) * t["mlp_save"]) / 3600,
                                   "gru": MARGIN * (n * t["gru_iter"] + n_saves(n) * t["gru_save"]) / 3600,
                                   "ppo": MARGIN * (n / PPO_STEPS * t["ppo_rollout"]
                                                    + n_saves(n) * t["ppo_save"]) / 3600},
            "below_min": bool(n < N_MIN)}


def main(argv=None):
    p = argparse.ArgumentParser(description="phase 12r Part 2 T14 timing probe")
    p.add_argument("--pools", default="", help="directory of train.pt and score.pt")
    p.add_argument("--build-pools", action="store_true", help="build the missing pool files and exit (CPU job)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="")
    p.add_argument("--work", default="", help="directory for the probe runs' checkpoints; default: <out>.work")
    p.add_argument("--device", default="cuda")
    p.add_argument("--arms", default="mlp,gru")
    p.add_argument("--iterations", type=int, default=600)
    p.add_argument("--fine-rounds", type=int, default=100)
    p.add_argument("--ppo-rollouts", type=int, default=6)
    p.add_argument("--skip", default="", help="comma list of ppo,a1,t13")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--tiny", action="store_true", help="local smoke: small sizes, its own small pools")
    a = p.parse_args(argv)
    tiny = TINY if a.tiny else {}
    n_envs = tiny.get("n_envs", N_ENVS)
    iterations = tiny.get("iterations", a.iterations)
    over = tiny.get("overrides", {})
    work = Path(a.work or (a.out + ".work" if a.out else "timing-probe.work"))
    work.mkdir(parents=True, exist_ok=True)
    pools_dir = a.pools or str(work / "pools")
    if not a.tiny and not a.pools:
        p.error("--pools is required (only --tiny builds its own)")
    pool, score_pool, built_s = ensure_pools(pools_dir, tiny.get("layouts", 0), tiny.get("score_layouts", 0),
                                             a.workers, build=a.build_pools or a.tiny)
    if a.build_pools:
        print(f"PROBE pools ready in {pools_dir}: train {len(pool.ids)} layouts, score {len(score_pool.ids)}")
        return 0
    cuda = a.device.startswith("cuda")
    result = {"device": a.device, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if cuda else "",
              "tiny": bool(a.tiny), "pool_layouts": len(pool.ids), "score_layouts": len(score_pool.ids),
              "pool_build_s": built_s, "arms": {}, "errors": {}}
    skip = {x for x in a.skip.split(",") if x}

    def write():
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")

    def stage(name, fn):
        t0 = time.perf_counter()
        try:
            value = fn()
        except Exception as e:  # noqa: BLE001 - one failed stage must not lose the others' measurements
            result["errors"][name] = f"{type(e).__name__}: {e}"
            print(f"PROBE {name} ERROR {type(e).__name__}: {e}", flush=True)
            value = None
        result.setdefault("stage_s", {})[name] = time.perf_counter() - t0
        write()
        return value

    for arm in [x for x in a.arms.split(",") if x]:
        r = stage(arm, lambda arm=arm: probe_arm(arm, pool, score_pool, n_envs=n_envs, iterations=iterations,
                                                 fine_rounds=tiny.get("fine_rounds", a.fine_rounds), device=a.device,
                                                 work=work, compile=not a.no_compile, overrides=over))
        if r is not None:
            result["arms"][arm] = r
            rd = r["per_round"]
            print(f"PROBE {arm} s/iteration={r['s_per_iteration']:.4f} (timed {r['s_per_iteration_timed']:.4f}) "
                  f"collect={r['collect_s']:.4f} round={r['round_s']:.4f} wm={rd['wm_update']:.4f} "
                  f"imagination={rd['imagination']:.4f} (lidar {rd['lidar']:.4f} clearance {rd['clearance']:.4f}) "
                  f"actor_fwd={rd['actor_forward']:.4f} actor_step={rd['actor_step']:.4f} "
                  f"critic_fit={rd['critic_fit']:.4f} save={r['save_s']:.1f} score={r['score_s']:.1f} "
                  f"util={r['gpu_util']['mean']} mem={r['memory'].get('peak_reserved_gb')}", flush=True)
    if "ppo" not in skip:
        r = stage("ppo", lambda: probe_ppo(pool, score_pool, n_envs=n_envs,
                                           rollouts=tiny.get("ppo_rollouts", a.ppo_rollouts), device=a.device, work=work))
        if r is not None:
            result["ppo"] = r
            print(f"PROBE ppo s/rollout={r['s_per_rollout']:.3f} first={r['first_rollout_s']:.3f} "
                  f"save={r['save_s']:.1f} util={r['gpu_util']['mean']}", flush=True)
    if "a1" not in skip:
        r = stage("a1", lambda: a1_ratio(n_envs, a.device, over.get("dyn_hidden", (2048, 2048, 2048))))
        if r is not None:
            result["a1"] = r
            print(f"PROBE a1 ratio={r['ratio']:.1f} (full forward {r['forward']['ratio']:.1f}) "
                  f"threshold={A1_THRESHOLD} {'PASS' if r['pass'] else 'FAIL'}", flush=True)
    if "t13" not in skip:
        r = stage("t13", lambda: run_t13(work, tiny=a.tiny))
        if r is not None:
            result["t13"] = r
    result["n"] = stage("n", lambda: n_table(result))
    write()  # stage() wrote before the "n" block was attached
    if result["n"]:
        print(f"PROBE n={result['n']['n']} gpu_hours={result['n']['gpu_hours_at_n']:.1f} "
              f"(at {N_CAP}: {result['n']['gpu_hours_at_cap']:.1f}) below_min={result['n']['below_min']}", flush=True)
    t13_failed = [k for k, v in (result.get("t13") or {}).items() if v["returncode"] != 0]
    bad = bool(result["errors"]) or ("a1" in result and not result["a1"]["pass"]) or bool(t13_failed)
    print(f"PROBE done errors={list(result['errors'])} t13_failed={t13_failed}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
