"""Phase 12r diagnosis follow-up 2 (exploratory): two points the park follow-up left open.

  python park_start_probe.py starts --run RUN --saves 4000 ... [--pool-first 1350000] [--pool-n 50]
  python park_start_probe.py drift  --run RUN --saves 16000 ...

starts  Why the training log counts over 90 % successes while course-start flights of the same save park.
        One PST line per save: the saved actor (deterministic, as in Runner.collect) is flown in the GPU
        simulator with the training reset rule (a fresh ReturnSampler attached, automatic reset, 600-step
        limit) for --steps steps. Every finished episode is kept with its order in its environment (0 = the
        course start, 1 = the first sampled start), its start leg, its start distance to goal 3 and its
        outcome. --noise adds Gaussian noise to every action. "logged" counts all episodes the way log.jsonl does; "course" is order 0; "first" is order 1,
        one episode per environment, so fast episodes do not weigh more.
drift   Why the world model's rollout crosses goal 3 from a hover the simulator holds. One PDR line per
        save: the actor is flown from the course start on the 50 C courses with the time limit lifted; the
        states at step 590 of the rows on the last leg are the parked states. From them, for --long steps:
        sim (the flight itself), closed (the world model with the actor in the loop), replay (the world
        model fed the simulator's own actions), and one-step (the world model's next state from every
        simulator state of the hover with the simulator's action).
Reads only; writes nothing. The sampler state of the training run is not in the saves, so "starts" uses a
fresh sampler that adapts during the probe.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import park_switch_probe as psp
import succ_grad_probe as sgp

HORIZONS = (32, 100, 300, 960)
D3_EDGES = (0.6, 1.5)
EVENT_KEYS = ("order", "leg", "d3", "success", "collision", "timeout", "length")


def share(x):
    return round(float(x.float().mean()), 4) if x.numel() else None


def group(ev, mask):
    """Episode table, row mask -> {n, success, collision, timeout, median length} over the masked episodes."""
    n = int(mask.sum())
    return {"n": n, "success": share(ev["success"][mask]), "collision": share(ev["collision"][mask]),
            "timeout": share(ev["timeout"][mask]),
            "length_median": float(ev["length"][mask].float().median()) if n else None}


def tally(ev):
    """Episode table {name: [E]} -> shares as the log counts them, from the course start, and per first
    sampled start (by start leg, and for last-leg starts by start distance to goal 3)."""
    every = torch.ones_like(ev["success"], dtype=torch.bool)
    first = ev["order"] == 1
    out = {"logged": group(ev, every), "course": group(ev, ev["order"] == 0), "first": group(ev, first),
           "first_by_leg": {str(k + 1): group(ev, first & (ev["leg"] == k)) for k in range(3)},
           "logged_by_leg": {str(k + 1): group(ev, (ev["order"] >= 1) & (ev["leg"] == k)) for k in range(3)}}
    last = first & (ev["leg"] == 2)
    lo, hi = D3_EDGES
    out["first_last_leg_by_d3"] = {f"under_{lo}": group(ev, last & (ev["d3"] < lo)),
                                   f"{lo}_to_{hi}": group(ev, last & (ev["d3"] >= lo) & (ev["d3"] < hi)),
                                   f"over_{hi}": group(ev, last & (ev["d3"] >= hi))}
    return out


def run_starts(actor, pool, config, device, dtype, n_envs, steps, seed, noise=0.0):
    """Fly with the training reset rule -> episode table {name: [E]} of every finished episode.

    noise is the standard deviation of independent Gaussian noise added to every action (0 = the saved actor
    as it is); it stands in for the actor changing from step to step during training.
    """
    from dreamnav.gpusim.sim import GpuSim
    from dreamnav.supermimic.rep import full_from_sim
    from dreamnav.supermimic.reset_sampler import ReturnSampler, route_bin

    sim = GpuSim(pool, n_envs=n_envs, device=device, dtype=dtype, seed=seed, config=config, subgoal=True)
    sampler = ReturnSampler(pool, n_envs, device=device, seed=seed + 2, goal_radius=config.goal_radius)
    sim.reset_sampler = sampler

    def to_goal3():
        return (pool.goals[sim.layout_index, 2] - full_from_sim(sim)[:, 0:3]).norm(dim=-1).float()

    rows = {k: [] for k in EVENT_KEYS}
    gen = torch.Generator(device=sim.device).manual_seed(seed + 7)
    with torch.no_grad():
        _, pobs = sim.reset()
        order = torch.zeros(n_envs, dtype=torch.long, device=sim.device)
        length = torch.zeros_like(order)
        leg, d3 = sim.goal_index.clone(), to_goal3()
        for _ in range(steps):
            bin = route_bin(sampler.leg_len[sim.layout_index], sim.goal_index, sim.tracker_arc)
            action = actor(pobs, pobs[:, 41:44]).float()
            if noise > 0:
                action = action + noise * torch.randn(action.shape, generator=gen, device=action.device)
            _, pobs, reward, terminated, truncated, info = sim.step(action)
            sampler.record(bin, reward, info["collision"], info["success"], truncated)
            done = terminated | truncated
            length += 1
            now = {"order": order, "leg": leg, "d3": d3, "success": info["success"],
                   "collision": info["collision"], "timeout": truncated, "length": length}
            for k in EVENT_KEYS:
                rows[k].append(now[k][done].clone())
            order = order + done.long()
            length = torch.where(done, torch.zeros_like(length), length)
            leg = torch.where(done, sim.goal_index, leg)
            d3 = torch.where(done, to_goal3(), d3)
    return {k: torch.cat(v) for k, v in rows.items()}


def crossed_by(d, radius, horizons=HORIZONS):
    """d [T, P] -> {horizon: share of columns with a distance under radius within the first horizon rows}."""
    return {str(h): share(d[:h].amin(0) < radius) for h in horizons if h <= d.shape[0]}


def median_at(d, horizons=HORIZONS):
    """d [T, P] -> {horizon: median over the columns of row horizon - 1}."""
    return {str(h): round(float(d[h - 1].median()), 4) for h in horizons if h <= d.shape[0]}


def one_step_stats(d_now, d_next, d_pred, valid):
    """Distances to goal 3 [T, P] before a step, after it in the simulator and after it in the model, and
    the [T, P] mask of rows whose next simulator state exists -> mean approach per step in the simulator and
    in the model, and their difference (bias > 0: the model moves closer to the goal than the simulator)."""
    real = (d_now - d_next)[valid]
    model = (d_now - d_pred)[valid]
    return {"n": int(valid.sum()), "sim_approach": float(real.mean()), "model_approach": float(model.mean()),
            "bias": float((model - real).mean()), "bias_toward_share": share(model > real)}


def trace(actor, pool, config, device, dtype, start, long):
    """Course-start flight with the time limit lifted -> pre-step rows, actions and masks from step `start`."""
    from dreamnav.gpusim.sim import GpuSim
    from dreamnav.supermimic.rep import full_from_sim

    n, steps = len(pool.ids), start + long + 1
    free = dataclasses.replace(config, max_steps=steps + 1)
    sim = GpuSim(pool, n_envs=n, device=device, dtype=dtype, seed=0, config=free, subgoal=True)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    rows, actions, alives, on = {k: [] for k in psp.KEYS}, [], [], None
    with torch.no_grad():
        _, pobs = sim.reset(torch.arange(n, device=sim.device))
        goal3 = pool.goals[sim.layout_index.clone(), 2].float()
        for t in range(steps):
            action = actor(pobs, pobs[:, 41:44]).float()
            if t >= start:
                row = {"full": full_from_sim(sim), "prev_action": sim.previous_action,
                       "layout_index": sim.layout_index, "goal_index": sim.goal_index,
                       "tracker_leg": sim.tracker_leg, "tracker_arc": sim.tracker_arc}
                for k in psp.KEYS:
                    rows[k].append(row[k].clone())
                actions.append(action.clone())
                alives.append(alive.clone())
                if t == start:
                    on = alive & (sim.goal_index == 2)
            _, pobs, _, terminated, truncated, _ = sim.step(action)
            assert not bool(truncated.any())
            alive &= ~terminated
    return {"rows": {k: torch.stack(v)[:, on] for k, v in rows.items()}, "actions": torch.stack(actions)[:, on],
            "alive": torch.stack(alives)[:, on], "goal3": goal3[on]}


def imagine(env, start, goal3, policy, steps):
    """Model rollout from `start`; policy(t, obs) gives the action -> (d [steps, P], actions [steps, P, A])."""
    ds, acts = [], []
    with torch.no_grad():
        obs = env.reset(start)
        for t in range(steps):
            action = policy(t, obs)
            obs, _, _ = env.step(action)
            ds.append((goal3 - env.aux[:, 0:3]).norm(dim=-1))
            acts.append(action)
    return torch.stack(ds), torch.stack(acts)


def drift(env, actor, tr, radius, long):
    """Trace of the parked rows -> JSON-ready comparison of the simulator hover with the model's rollouts."""
    rows, acts, alive, goal3 = tr["rows"], tr["actions"], tr["alive"], tr["goal3"]
    n = int(goal3.shape[0])
    if n == 0:
        return {"n": 0}
    d_sim = (goal3[None] - rows["full"][..., 0:3].float()).norm(dim=-1)
    first = {k: v[0] for k, v in rows.items()}
    d_closed, a_closed = imagine(env, first, goal3, lambda t, obs: actor(obs["policy"], obs["goal"]).float(), long)
    d_replay, _ = imagine(env, first, goal3, lambda t, obs: acts[t], long)
    flat = {k: v[:long].flatten(0, 1) for k, v in rows.items()}
    d_pred, _ = imagine(env, flat, goal3.repeat(long, 1), lambda t, obs: acts[:long].flatten(0, 1), 1)
    one = one_step_stats(d_sim[:long], d_sim[1:long + 1], d_pred[0].view(long, n), alive[1:long + 1])
    still = alive[1:long + 1]
    gone = {str(h): share(~still[h - 1]) for h in HORIZONS if h <= long}
    held = torch.where(still, d_sim[1:long + 1], torch.full_like(d_sim[1:long + 1], float("nan")))
    return {"n": n, "d_start_median": round(float(d_sim[0].median()), 4),
            "sim_ended_by": gone, "sim_d_median": {h: round(float(held[int(h) - 1].nanmedian()), 4) for h in gone},
            "closed_crossed_by": crossed_by(d_closed, radius), "closed_d_median": median_at(d_closed),
            "replay_crossed_by": crossed_by(d_replay, radius), "replay_d_median": median_at(d_replay),
            "one_step": one, "one_step_bias_times_long": one["bias"] * long,
            "action_gap_first": float((a_closed[0] - acts[0]).abs().mean()),
            "action_gap_32": float((a_closed[:32] - acts[:long][:32]).abs().mean()),
            "sim_action_abs_32": float(acts[:32].abs().mean())}


def main(argv=None) -> int:
    from dreamnav.config import EnvConfig
    from dreamnav.gpusim.layout_pool import build_pool
    from dreamnav.supermimic.imagine import ImaginedEnv

    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("starts", "drift"))
    p.add_argument("--run", required=True)
    p.add_argument("--saves", nargs="+", type=int, required=True)
    p.add_argument("--pool-first", type=int, default=sgp.C_IDS[0])
    p.add_argument("--pool-n", type=int, default=len(sgp.C_IDS))
    p.add_argument("--n-envs", type=int, default=500)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--long", type=int, default=960)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    config = EnvConfig(scenario="challenge")
    first = a.pool_first if a.mode == "starts" else sgp.C_IDS[0]
    count = a.pool_n if a.mode == "starts" else len(sgp.C_IDS)
    pool = build_pool(list(range(first, first + count))).to(a.device)
    for k in a.saves:
        cfg, nets = sgp.load_run(Path(a.run) / f"ckpt-{k:06d}", a.device)
        dtype = getattr(torch, cfg["dtype"])
        if a.mode == "starts":
            ev = run_starts(nets["actor"], pool, config, a.device, dtype, a.n_envs, a.steps, a.seed, a.noise)
            rec = {"save": k, "pool_first": first, "pool_n": count, "n_envs": a.n_envs, "steps": a.steps,
                   "noise": a.noise, **tally(ev)}
            print("PST " + json.dumps(rec), flush=True)
        else:
            env = ImaginedEnv(nets["wm"], pool, config, soft_s=cfg["soft_s"], lidar_grad=cfg["lidar_grad"])
            tr = trace(nets["actor"], pool, config, a.device, dtype, psp.PARK_STEP, a.long)
            rec = {"save": k, **drift(env, nets["actor"], tr, config.goal_radius, a.long)}
            print("PDR " + json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
