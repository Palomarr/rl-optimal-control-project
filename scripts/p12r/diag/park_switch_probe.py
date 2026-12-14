"""Phase 12r diagnosis follow-up (exploratory): when does an as-specified run park, and is the park value real?

  python park_switch_probe.py --run RUN --saves 1000 2000 ... [--fixed 4000] [--steps 1550]
  python park_switch_probe.py --log RUN/log.jsonl

Per save (one JSON line, prefix PSP), with the save's own world model, actor and critic (S-mlp, fp32):
  flight   the actor flown on the 50 C courses (already spent) in the GPU simulator for --steps steps with the
           time limit lifted; outcome counted at step 600 as in training (success / collision / timeout), and
           what the rows still flying at 600 do afterwards
  entry    the first state of each flight on the last leg within 0.60 m of goal 3 (a state the actor visits)
  park     the state at step 590 of the rows still flying on the last leg
  grad     the succ_grad_probe gradient split of the 32-step imagined return with respect to a push toward
           goal 3, on the save's own entry states ("own") and on the entry states of the --fixed save ("fixed",
           the same states for every save); edge = the critic on the fixed states moved to 0.32 and 0.40 m
  audit    on the entry and the park states: v0 the critic; target the critic's own training target for that
           state (the GAE return of policy_learner.update); rsum the 32 imagined rewards (survival-weighted);
           long the survival-weighted imagined reward sum over 960 steps with no bootstrap, and long_bonus its
           goal-bonus part; reached the share of rows whose imagined rollout crosses goal 3; real the
           discounted simulator return from that state to the end of the flight (hard termination)
--log prints the iterations where the success share of consecutive 100-iteration windows crosses one half.
Reads only; writes nothing.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import succ_grad_probe as sgp

ENTRY_RADIUS = 0.60
PARK_STEP = 590
LIMIT = 600
EDGE = (0.32, 0.40)
KEYS = ("full", "prev_action", "layout_index", "goal_index", "tracker_leg", "tracker_arc")


def survival_return(rewards, dones, gamma):
    """rewards, dones [T, B] -> [B]: sum over t of gamma^t * prod_{j<t}(1 - dones[j]) * rewards[t]."""
    total = torch.zeros_like(rewards[0])
    surv = torch.ones_like(rewards[0])
    for t in range(rewards.shape[0]):
        total = total + gamma ** t * surv * rewards[t]
        surv = surv * (1.0 - dones[t])
    return total


def first_entry(d, on, radius):
    """d [T, B], on [T, B] bool -> [B] long: the first t with on and d < radius, -1 when there is none."""
    hit = on & (d < radius)
    first = hit.float().argmax(dim=0)
    return torch.where(hit.any(dim=0), first, torch.full_like(first, -1))


def mc_return(rewards, done, start, gamma):
    """rewards [T, B], done [T, B] bool, start [B] long -> (return [B], end [B] long).

    The discounted sum from step start through the first done step at or after start (or the last step); end is
    that done step, -1 when there is none.
    """
    steps = rewards.shape[0]
    ret = torch.zeros_like(rewards[0])
    live = torch.ones_like(start, dtype=torch.bool)
    end = torch.full_like(start, -1)
    for t in range(steps):
        use = live & (t >= start)
        ret = ret + torch.where(use, gamma ** (t - start).clamp(min=0).to(rewards.dtype) * rewards[t],
                                torch.zeros_like(ret))
        stop = use & done[t]
        end = torch.where(stop, torch.full_like(end, t), end)
        live = live & ~stop
    return ret, end


def log_crossings(rows, window, level=0.5):
    """Cumulative log rows -> [(iteration, 'up' | 'down')] where the success share of consecutive windows of
    `window` rows changes side of `level`; the iteration is the first row of the window that changed side."""
    out, prev = [], None
    for k in range(0, len(rows) - window, window):
        a, b = rows[k], rows[k + window]
        side = (b["successes"] - a["successes"]) / max(b["episodes"] - a["episodes"], 1) > level
        if prev is not None and side != prev:
            out.append((a["iteration"], "up" if side else "down"))
        prev = side
    return out


def audit(env, actor, critic, start, horizon, long, gamma, lam, goal_bonus):
    """Imagined rollout with no push and no gradient -> {name: [B]}; see the module docstring."""
    from dreamnav.supermimic.policy_learner import V_MAX, gae_returns

    with torch.no_grad():
        obs = env.reset(start)
        xs, rewards, dones, bonus = [], [], [], []
        last = None
        for t in range(long):
            if t < horizon:
                xs.append(obs["critic"])
            obs, reward, prob = env.step(actor(obs["policy"], obs["goal"]).float())
            if t == horizon - 1:
                last = critic(obs["critic"])
            rewards.append(reward)
            dones.append(prob)
            bonus.append(goal_bonus * env.last_terms["reached"].to(reward.dtype))
        rewards, dones, bonus = torch.stack(rewards), torch.stack(dones), torch.stack(bonus)
        values = critic(torch.stack(xs))
        target = gae_returns(values, last, rewards[:horizon], dones[:horizon], gamma, lam).clamp(max=V_MAX)
        return {"v0": values[0].squeeze(-1), "target": target[0].squeeze(-1),
                "rsum": survival_return(rewards[:horizon], dones[:horizon], gamma),
                "long": survival_return(rewards, dones, gamma),
                "long_bonus": survival_return(bonus, dones, gamma), "reached": bonus.sum(0) > 0}


def fly(actor, pool, config, device, dtype, steps):
    """Fly every C course once with the time limit lifted -> per-row records of the first flight of each row."""
    from dreamnav.gpusim.sim import GpuSim
    from dreamnav.supermimic.rep import full_from_sim

    n = len(pool.ids)
    free = dataclasses.replace(config, max_steps=steps + 1)
    sim = GpuSim(pool, n_envs=n, device=device, dtype=dtype, seed=0, config=free, subgoal=True)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    snaps = {"entry": None, "park": None}
    taken = torch.zeros(n, dtype=torch.bool, device=device)
    rewards, dones, ds, ons = [], [], [], []
    success = torch.zeros(n, dtype=torch.bool, device=device)
    with torch.no_grad():
        _, pobs = sim.reset(torch.arange(n, device=sim.device))
        layout = sim.layout_index.clone()
        goal3 = pool.goals[layout, 2]
        for t in range(steps):
            full = full_from_sim(sim)
            row = {"full": full, "prev_action": sim.previous_action, "layout_index": sim.layout_index,
                   "goal_index": sim.goal_index, "tracker_leg": sim.tracker_leg, "tracker_arc": sim.tracker_arc}
            d = (goal3 - full[:, 0:3]).norm(dim=-1)
            on = alive & (sim.goal_index == 2)
            take = on & (d < ENTRY_RADIUS) & ~taken
            if snaps["entry"] is None:
                snaps["entry"] = {k: v.clone() for k, v in row.items()}
            for k in KEYS:
                snaps["entry"][k][take] = row[k][take]
            taken |= take
            if t == PARK_STEP:
                snaps["park"] = ({k: v.clone() for k, v in row.items()}, on.clone())
            ds.append(d)
            ons.append(on)
            _, pobs, reward, terminated, truncated, info = sim.step(actor(pobs, pobs[:, 41:44]).float())
            assert not bool(truncated.any())
            rewards.append(reward)
            dones.append(terminated & alive)
            success |= terminated & alive & info["success"]
            alive &= ~terminated
    return {"rewards": torch.stack(rewards).double(), "done": torch.stack(dones), "d": torch.stack(ds),
            "on": torch.stack(ons), "success": success, "entry": snaps["entry"], "park": snaps["park"],
            "goal3": goal3.float()}


def pick(rows, mask):
    return {k: rows[k][mask].clone() for k in KEYS}


def mean(x):
    return round(float(x.float().mean()), 4) if x.numel() else None


def summarise_flight(f, gamma):
    """Flight record -> (JSON-ready dict, entry start dict, park start dict, real returns for both)."""
    steps = f["rewards"].shape[0]
    first = f["done"].float().argmax(0)
    end = torch.where(f["done"].any(0), first, torch.full_like(first, steps))
    ok, crash = f["success"] & (end < LIMIT), ~f["success"] & (end < LIMIT)
    late = end >= LIMIT
    entry_t = first_entry(f["d"], f["on"], ENTRY_RADIUS)
    has = entry_t >= 0
    t0 = entry_t.clamp(min=1)
    close = (f["d"].gather(0, (t0 - 1)[None])[0] - f["d"].gather(0, t0[None])[0])[has]
    park_rows, park_on = f["park"]
    real_entry, _ = mc_return(f["rewards"], f["done"], entry_t.clamp(min=0), gamma)
    real_park, _ = mc_return(f["rewards"], f["done"], torch.full_like(entry_t, PARK_STEP), gamma)
    d_last = f["d"][LIMIT - 1]
    won = late & f["success"]
    rec = {"success": int(ok.sum()), "collision": int(crash.sum()), "timeout": int(late.sum()),
           "late_success": int(won.sum()), "late_collision": int((late & ~f["success"] & (end < steps)).sum()),
           "late_median_extra_steps": float((end[won] - LIMIT).float().median()) if bool(won.any()) else None,
           "entry_n": int(has.sum()),
           "entry_step_median": float(entry_t[has].float().median()) if bool(has.any()) else None,
           "closing_m_per_step": mean(close), "park_n": int(park_on.sum()),
           "park_d_median": round(float(f["d"][PARK_STEP][park_on].median()), 4) if bool(park_on.any()) else None,
           "timeout_d_median": round(float(d_last[late].median()), 4) if bool(late.any()) else None}
    return rec, pick(f["entry"], has), pick(park_rows, park_on), real_entry[has].float(), real_park[park_on].float()


def grad_block(env, nets, start, goal3, cfg):
    """Gradient split on a state set -> JSON-ready means (None when the set is empty)."""
    if start["full"].shape[0] == 0:
        return None
    pos = start["full"][:, 0:3].float()
    unit = (goal3 - pos) / (goal3 - pos).norm(dim=-1, keepdim=True).clamp(min=1e-9)
    out = sgp.rollout(env, nets["actor"], nets["critic"], start, unit, cfg["horizon"], 0.99)
    names = ("v0", "act", "return", "boot", "total", "reward", "value", "coll", "succ", "flag_off", "p_succ_max")
    rec = {k: mean(out[k]) for k in names}
    rec["away"] = mean(out["total"] < 0)
    rec["succ_away"] = mean(out["succ"] < 0)
    rec["n"] = int(pos.shape[0])
    return rec


def audit_block(env, nets, start, real, cfg, goal_bonus, long):
    if start["full"].shape[0] == 0:
        return None
    out = audit(env, nets["actor"], nets["critic"], start, cfg["horizon"], long, 0.99, 0.95, goal_bonus)
    rec = {k: mean(v) for k, v in out.items()}
    rec["real"] = mean(real)
    rec["n"] = int(real.shape[0])
    return rec


def main(argv=None) -> int:
    from dreamnav.config import EnvConfig
    from dreamnav.gpusim.layout_pool import build_pool
    from dreamnav.supermimic.imagine import ImaginedEnv

    p = argparse.ArgumentParser()
    p.add_argument("--run")
    p.add_argument("--saves", nargs="*", type=int, default=[])
    p.add_argument("--fixed", type=int, default=4000)
    p.add_argument("--steps", type=int, default=1550)
    p.add_argument("--long", type=int, default=960)
    p.add_argument("--log")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    if a.log:
        with open(a.log, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        print("PSP " + json.dumps({"log": a.log, "crossings": log_crossings(rows, 10)}))
        return 0
    config = EnvConfig(scenario="challenge")
    pool = build_pool(list(sgp.C_IDS)).to(a.device)

    def name(k):
        return Path(a.run) / f"ckpt-{k:06d}"

    cfg, nets = sgp.load_run(name(a.fixed), a.device)
    dtype = getattr(torch, cfg["dtype"])
    f = fly(nets["actor"], pool, config, a.device, dtype, a.steps)
    _, fixed, _, _, _ = summarise_flight(f, 0.99)
    fixed_goal = pool.goals[fixed["layout_index"], 2].float()
    moved, _, _ = sgp.sweep(fixed, fixed_goal, grid=EDGE)
    print("PSP " + json.dumps({"fixed": a.fixed, "fixed_n": int(fixed["full"].shape[0])}), flush=True)
    for k in a.saves:
        cfg, nets = sgp.load_run(name(k), a.device)
        env = ImaginedEnv(nets["wm"], pool, config, soft_s=cfg["soft_s"], lidar_grad=cfg["lidar_grad"])
        f = fly(nets["actor"], pool, config, a.device, dtype, a.steps)
        rec, entry, park, real_entry, real_park = summarise_flight(f, 0.99)
        rec = {"save": k, "flight": rec}
        rec["grad_own"] = grad_block(env, nets, entry, pool.goals[entry["layout_index"], 2].float(), cfg)
        rec["grad_fixed"] = grad_block(env, nets, fixed, fixed_goal, cfg)
        with torch.no_grad():
            v = nets["critic"](env.reset(moved)["critic"]).squeeze(-1).view(len(EDGE), -1).mean(1)
        rec["edge"] = {f"{d:.2f}": round(float(x), 4) for d, x in zip(EDGE, v, strict=True)}
        rec["audit_entry"] = audit_block(env, nets, entry, real_entry, cfg, config.goal_bonus, a.long)
        rec["audit_park"] = audit_block(env, nets, park, real_park, cfg, config.goal_bonus, a.long)
        print("PSP " + json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
