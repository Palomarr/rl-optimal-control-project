"""Phase 12r T15 live smokes 2-4 (Claude; plan-part1.md T15, spec §9 Part 1). One subcommand per smoke:

scale      throughput(4096, 1000) in fp32 and fp64 (gate.throughput), then a checked 4096 x 1000 run per dtype:
           obs/reward finite every step, autoreset rows reset (steps, goal_index, previous_action, PID state zero;
           obs equal to a fresh reset of the same layouts on the first step with dones), other rows advance by one.
sb3        PPO 1M transitions on GpuSimVecEnv(4096, fp32) under online VecNormalize; losses finite; the saved policy
           flies one gate-span course in PyBullet through reference.ppo_policy_fn (the P-gpu path).
roundtrip  PyBullet state round-trip on the longest gate-span reference episode: replay from reset (exact), restore
           mid-episode and replay (4 steps judged against the T6 drift bound, the rest reported), and the known-bad
           case (last_rpy dropped) diverging.
Usage: source header.inc && $PY scripts/p12r/smokes.py <scale [float32|float64]|sb3|roundtrip>; writes runs/phase12r/smokes/<name>[-dtype].json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path("runs/phase12r/smokes")


def scale(dtypes=(torch.float32, torch.float64)):
    from dreamnav.gpusim import gate
    from dreamnav.gpusim.layout_pool import build_pool
    from dreamnav.gpusim.sim import GpuSim
    from dreamnav.gpusim.spans import POOL_SPAN

    pool = build_pool(range(POOL_SPAN[0], POOL_SPAN[0] + 256))
    dev = torch.device("cuda")
    res = {}
    for dt in dtypes:
        name = str(dt).split(".")[-1]
        tp = gate.throughput(4096, 1000, dtype=dt, device="cuda", pool=pool)
        print(f"throughput {name}: {tp['transitions_per_s']:.0f}/s peak {tp['peak_mem_gb']:.2f} GB", flush=True)
        sim = GpuSim(pool, n_envs=4096, device=dev, dtype=dt, seed=0)
        sim.reset()
        gen = torch.Generator(dev)
        gen.manual_seed(1)
        nonfinite = bad_reset = bad_advance = n_done = 0
        obs_checked = None
        for _ in range(1000):
            prev_steps = sim.steps.clone()
            a = torch.rand((4096, 4), generator=gen, device=dev) * 2 - 1
            obs, pobs, r, term, trunc, _info = sim.step(a)
            nonfinite += int((~torch.isfinite(obs).all(1) | ~torch.isfinite(pobs).all(1) | ~torch.isfinite(r)).sum())
            done = term | trunc
            n_done += int(done.sum())
            if done.any():
                d = done
                ok = ((sim.steps[d] == 0) & (sim.goal_index[d] == 0) & ~sim.previous_action[d].any(1)
                      & ~sim.pid.last_rpy[d].any(1) & ~sim.pid.integral_rpy_e[d].any(1)
                      & ~sim.pid.integral_pos_e[d].any(1))
                bad_reset += int((~ok).sum())
                if obs_checked is None:
                    fresh = GpuSim(pool, n_envs=int(d.sum()), device=dev, dtype=dt)
                    want_obs, want_pobs = fresh.reset(sim.layout_index[d].clone())
                    obs_checked = {"rows": int(d.sum()), "obs_equal": bool(torch.equal(obs[d], want_obs)),
                                   "policy_obs_equal": bool(torch.equal(pobs[d], want_pobs))}
            bad_advance += int((sim.steps[~done] != prev_steps[~done] + 1).sum())
        res[name] = {"throughput": tp, "checked": {"nonfinite_rows": nonfinite, "done_rows": n_done,
                                                   "bad_reset_rows": bad_reset, "bad_advance_rows": bad_advance,
                                                   "first_reset_obs": obs_checked}}
        print(name, json.dumps(res[name]["checked"]), flush=True)
        del sim
        torch.cuda.empty_cache()
    res["pass"] = all(v["checked"]["nonfinite_rows"] == 0 and v["checked"]["bad_reset_rows"] == 0
                      and v["checked"]["bad_advance_rows"] == 0 and v["checked"]["done_rows"] > 0
                      and v["checked"]["first_reset_obs"]["obs_equal"]
                      and v["checked"]["first_reset_obs"]["policy_obs_equal"] for k, v in res.items())
    return res


def sb3():
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecNormalize

    from dreamnav.config import EnvConfig
    from dreamnav.gpusim.layout_pool import build_pool
    from dreamnav.gpusim.reference import fly_and_log, ppo_policy_fn
    from dreamnav.gpusim.sb3_adapter import GpuSimVecEnv
    from dreamnav.gpusim.sim import GpuSim
    from dreamnav.gpusim.spans import GATE_SPAN, POOL_SPAN

    class Losses(BaseCallback):
        def __init__(self):
            super().__init__()
            self.rows = []

        def _on_step(self):
            return True

        def _on_rollout_start(self):
            v = {k: float(x) for k, x in self.logger.name_to_value.items() if k.startswith("train/")}
            if v:
                self.rows.append(v)

    pool = build_pool(range(POOL_SPAN[0], POOL_SPAN[0] + 256))
    sim = GpuSim(pool, n_envs=4096, device="cuda", dtype=torch.float32, seed=0)
    venv = VecNormalize(GpuSimVecEnv(sim), norm_obs=True, norm_reward=False, clip_obs=10.0)
    model = PPO("MlpPolicy", venv, n_steps=64, batch_size=16384, n_epochs=4, seed=0, device="cuda", verbose=0)
    cb = Losses()
    t0 = time.time()
    model.learn(total_timesteps=1_000_000, callback=cb)
    secs = time.time() - t0
    last = {k: float(x) for k, x in model.logger.name_to_value.items() if k.startswith("train/")}
    if last:
        cb.rows.append(last)
    finite = bool(cb.rows) and all(np.isfinite(list(r.values())).all() for r in cb.rows)
    ck = OUT / "sb3-ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    model.save(ck / "ppo.zip")
    venv.save(str(ck / "vecnormalize.pkl"))
    course = GATE_SPAN[0]
    log = fly_and_log(ppo_policy_fn(ck), [course], EnvConfig(scenario="challenge"))
    flight = {"course": course, "steps": len(log["action"]), "success": bool(np.asarray(log["success"])[-1]),
              "collision": bool(np.asarray(log["collision"])[-1]),
              "finite_actions": bool(np.isfinite(log["action"]).all())}
    print(json.dumps(flight), flush=True)
    return {"timesteps": int(model.num_timesteps), "seconds": secs, "n_updates_logged": len(cb.rows),
            "losses_finite": finite, "last_losses": cb.rows[-1] if cb.rows else None, "pybullet_flight": flight,
            "pass": finite and model.num_timesteps >= 1_000_000 and flight["steps"] > 0 and flight["finite_actions"]}


def roundtrip():
    from dreamnav.config import EnvConfig
    from dreamnav.env import DreamNavEnv
    from dreamnav.gpusim.reference import load_log

    log = load_log("runs/phase12r/gate-ref/log.npz")
    ep = np.asarray(log["episode"])
    lens = np.bincount(ep)
    e = int(lens.argmax())
    rows = np.nonzero(ep == e)[0]
    layout, actions, ref_pos = int(log["layout_id"][rows[0]]), np.asarray(log["action"][rows]), log["next_pos"][rows]
    cfg = EnvConfig(scenario="challenge")

    def fly(env, acts):
        out = []
        for a in acts:
            _, _, term, trunc, _ = env.step(a)
            out.append(env._state()[:16].copy())
            if term or trunc:
                break
        return np.array(out)

    a = DreamNavEnv(cfg)
    a.reset(options={"layout_seed": layout})
    full = fly(a, actions)
    a.close()
    replay_err = float(np.abs(full[:, :3] - ref_pos[:len(full)]).max())
    k = len(actions) // 2
    a = DreamNavEnv(cfg)
    a.reset(options={"layout_seed": layout})
    fly(a, actions[:k])
    s = a.get_sim_state()
    a.close()
    got = {}
    for name, keep in (("full", None), ("drop_last_rpy", {"last_rpy"})):
        b = DreamNavEnv(cfg)
        b.reset(options={"layout_seed": layout})
        b.set_sim_state(s, keep=keep)
        got[name] = fly(b, actions[k:])
        b.close()
    want = full[k:]
    bound = {"pos": (slice(0, 3), 4.9e-3), "vel": (slice(10, 13), 7.4e-2), "ang_vel": (slice(13, 16), 1.9)}  # T6
    n4 = min(4, len(got["full"]), len(want))
    short = {ch: float(np.abs(got["full"][:n4, c] - want[:n4, c]).max()) for ch, (c, _) in bound.items()}
    n = min(len(got["full"]), len(want))
    curve = [float(np.abs(got["full"][h, :3] - want[h, :3]).max()) for h in range(0, n, 10)]
    m = min(len(got["full"]), len(got["drop_last_rpy"]))
    bad = float(np.abs(got["full"][:m] - got["drop_last_rpy"][:m]).max())
    res = {"episode": e, "layout": layout, "steps": len(rows), "replay_from_reset_pos_err": replay_err,
           "restore_at": k, "restored_first4": short, "restored_first4_bound": {c: b[1] for c, b in bound.items()},
           "restored_pos_err_every10": curve, "drop_last_rpy_maxdiff": bad}
    res["pass"] = (replay_err == 0.0 and all(short[c] <= bound[c][1] for c in bound) and bad > 1e-6)
    return res


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "scale" and len(sys.argv) > 2:  # optional dtype, e.g. scale float64
        r = scale((getattr(torch, sys.argv[2]),))
        name = f"scale-{sys.argv[2]}"
    else:
        r = {"scale": scale, "sb3": sb3, "roundtrip": roundtrip}[name]()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(r, indent=1, default=float))
    print(name, "PASS" if r["pass"] else "FAIL", flush=True)
