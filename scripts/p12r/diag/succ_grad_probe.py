"""Phase 12r diagnosis (exploratory): does the imagined success termination teach the push away from goal 3?

  python succ_grad_probe.py --park RUN/ckpt-074999 --spec RUN/ckpt-XXXXXX --nosucc RUN2/ckpt-XXXXXX [--spec ...]

Park states: flies the --park actor in the GPU simulator on the C courses (already spent) for 590 steps and keeps
the rows that never ended and are on the last leg. Each park state is then moved along its own line to goal 3 so
that it sits at d = 0.20 .. 1.00 m from the goal; nothing else in the state changes (a what-if, not a flight).
Rows whose moved pose already has a collision probability above 0.01 are dropped.

Per --spec save (paired in order with a --nosucc save) and per d, means over the rows:
  V spec / V nosucc   the two saved critics on the same observation
  act                 first action of the --spec actor, component toward goal 3 (+ is toward)
  return / rsum       the 32-step imagined return, and its part that comes from the rewards (the rest is the
                      discounted bootstrap value that survives)
  the gradient of the 32-step imagined return (the --spec world model, actor and critic; the actor loss of
  policy_learner.update, in fp32) with respect to a constant push toward goal 3 added to every action, and its
  exact split into four paths that sum to it:
    reward  through the rewards, survival held fixed       value  through the bootstrap value, survival fixed
    coll    through the collision term of the survival     succ   through the success term of the survival
  flag    the same gradient when the success term is removed from the survival (no_success_term)
  away    share of rows whose total gradient points away from the goal
Reads only; writes nothing.
"""
import argparse
import json
from pathlib import Path

import torch

C_IDS = tuple(range(1350000, 1350050))
GRID = (0.20, 0.25, 0.28, 0.30, 0.32, 0.34, 0.36, 0.40, 0.45, 0.50, 0.60, 0.80, 1.00)
PATHS = ("total", "reward", "value", "coll", "succ", "flag_off")


def split_paths(rewards, p_coll, p_succ, value, gamma):
    """Lists of [B] tensors (one per step) and value [B] -> {name: [B] return}; see the module docstring.

    The gradients of reward, value, coll and succ sum to the gradient of total (the return is linear in each
    factor), and total is the actor objective of policy_learner.update.
    """

    def ret(r, pc, ps, v):
        total, surv = 0.0, 1.0
        for t in range(len(r)):
            total = total + gamma ** t * surv * r[t]
            surv = surv * (1.0 - pc[t]) * (1.0 - ps[t])
        return total + gamma ** len(r) * surv * v

    def det(xs):
        return [x.detach() for x in xs]

    zero = [torch.zeros_like(x) for x in p_succ]
    v0 = value.detach()
    return {"total": ret(rewards, p_coll, p_succ, value),
            "reward": ret(rewards, det(p_coll), det(p_succ), v0),
            "value": ret(det(rewards), det(p_coll), det(p_succ), value),
            "coll": ret(det(rewards), p_coll, det(p_succ), v0),
            "succ": ret(det(rewards), det(p_coll), p_succ, v0),
            "flag_off": ret(rewards, p_coll, zero, value)}


def path_gradients(returns, wrt):
    """{name: [B] return} -> {name: [B] d return / d wrt, or None when the return does not depend on wrt}.

    Each row's return depends on its own wrt entry only.
    """
    return {k: (torch.autograd.grad(v.sum(), wrt, retain_graph=True, allow_unused=True)[0] if v.requires_grad
                else None) for k, v in returns.items()}


def heading_frame(world, yaw):
    """World xyz [B, 3] -> the action frame (xy in the heading frame, z world), as a [B, 4] action offset."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * world[:, 0] + s * world[:, 1], -s * world[:, 0] + c * world[:, 1], world[:, 2],
                        torch.zeros_like(yaw)], dim=-1)


def rollout(env, actor, critic, start, unit, horizon, gamma):
    """Imagined rollout with a constant push toward the goal on every action -> per-row tensors (no graph)."""
    from dreamnav.gpusim.rotations import bullet_euler_from_quat
    from dreamnav.supermimic.policy_learner import V_MAX

    push = torch.zeros(unit.shape[0], device=unit.device, requires_grad=True)
    obs = env.reset(start)
    out = {"v0": critic(obs["critic"]).squeeze(-1).detach()}
    rewards, pc, ps = [], [], []
    for t in range(horizon):
        yaw = bullet_euler_from_quat(env.aux[:, 3:7])[:, 2].detach()
        raw = actor(obs["policy"], obs["goal"]).float()
        if t == 0:
            first = raw.detach().clamp(-1, 1)
            out["act"] = (heading_frame(unit, yaw)[:, :3] * first[:, :3]).sum(-1)
        obs, reward, _ = env.step(raw + heading_frame(push[:, None] * unit, yaw))
        rewards.append(reward)
        pc.append(env.last_terms["p_coll"])
        ps.append(env.last_terms["p_succ"])
    value = critic(obs["critic"]).clamp(max=V_MAX).squeeze(-1)
    returns = split_paths(rewards, pc, ps, value, gamma)
    grads = path_gradients(returns, push)
    out.update({k: (torch.zeros_like(push) if g is None else g).detach() for k, g in grads.items()})
    out["return"] = returns["total"].detach()
    zero = [torch.zeros_like(x) for x in rewards]
    out["boot"] = split_paths(zero, pc, ps, value, gamma)["total"].detach()
    out["p_coll0"] = pc[0].detach()
    out["p_succ_max"] = torch.stack(ps).amax(0).detach()
    return out


def load_run(ckpt, device):
    from dreamnav.supermimic.nets import Dynamics, MultiEncoderAE, build_critic

    ckpt = Path(ckpt)
    with open(ckpt / "meta.json", encoding="utf-8") as f:
        cfg = json.load(f)["cfg"]
    assert cfg["arm"] == "mlp", "this probe covers the S-mlp arm only"
    nets = {"wm": Dynamics(hidden=tuple(cfg["dyn_hidden"])), "actor": MultiEncoderAE(hidden=tuple(cfg["actor_hidden"])),
            "critic": build_critic(tuple(cfg["critic_hidden"]))}
    for name, net in nets.items():
        net.load_state_dict(torch.load(ckpt / f"{name}.pt", map_location="cpu", weights_only=True))
        net.to(device).eval().requires_grad_(False)
    return cfg, nets


def park_states(actor, pool, config, device, dtype, steps=590):
    """Fly the actor from every course start; rows still flying on the last leg after `steps` -> start dict."""
    from dreamnav.gpusim.sim import GpuSim
    from dreamnav.supermimic.rep import full_from_sim

    n = len(pool.ids)
    sim = GpuSim(pool, n_envs=n, device=device, dtype=dtype, seed=0, config=config, subgoal=True)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    with torch.inference_mode():
        _, pobs = sim.reset(torch.arange(n, device=sim.device))
        for _ in range(steps):
            _, pobs, _, terminated, truncated, _ = sim.step(actor(pobs, pobs[:, 41:44]).float())
            alive &= ~(terminated | truncated)
        keep = alive & (sim.goal_index == 2)
        row = {"full": full_from_sim(sim), "prev_action": sim.previous_action, "layout_index": sim.layout_index,
               "goal_index": sim.goal_index, "tracker_leg": sim.tracker_leg, "tracker_arc": sim.tracker_arc}
        return {k: v[keep].clone() for k, v in row.items()}


def sweep(start, goal3, grid=GRID):
    """Every park state at every grid distance from goal 3 along its own line -> (start dict, d [B], unit [B, 3])."""
    n = start["full"].shape[0]
    pos = start["full"][:, 0:3]
    unit = (goal3 - pos) / (goal3 - pos).norm(dim=-1, keepdim=True).clamp(min=1e-9)
    d = torch.tensor(grid, dtype=pos.dtype, device=pos.device).repeat_interleave(n)
    big = {k: v.repeat(len(grid), *([1] * (v.dim() - 1))) for k, v in start.items()}
    unit = unit.repeat(len(grid), 1)
    big["full"] = big["full"].clone()
    big["full"][:, 0:3] = goal3.repeat(len(grid), 1) - unit * d[:, None]
    return big, d, unit


def main(argv=None) -> int:
    from dreamnav.config import EnvConfig
    from dreamnav.gpusim.layout_pool import build_pool
    from dreamnav.supermimic.imagine import ImaginedEnv

    p = argparse.ArgumentParser()
    p.add_argument("--park", required=True)
    p.add_argument("--spec", action="append", required=True)
    p.add_argument("--nosucc", action="append", required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    assert len(a.spec) == len(a.nosucc)
    config = EnvConfig(scenario="challenge")
    pool = build_pool(list(C_IDS)).to(a.device)
    cfg, nets = load_run(a.park, a.device)
    start = park_states(nets["actor"], pool, config, a.device, getattr(torch, cfg["dtype"]))
    goal3 = pool.goals[start["layout_index"], 2].float()
    d_park = (goal3 - start["full"][:, 0:3]).norm(dim=-1)
    print(f"SGP park={a.park} states={len(d_park)} of {len(C_IDS)} flights, distance to goal 3 "
          f"min/median/max {d_park.min():.3f} / {d_park.median():.3f} / {d_park.max():.3f} m")
    big, d, unit = sweep(start, goal3)
    for spec, nosucc in zip(a.spec, a.nosucc, strict=True):
        cfg, nets = load_run(spec, a.device)
        _, other = load_run(nosucc, a.device)
        env = ImaginedEnv(nets["wm"], pool, config, soft_s=cfg["soft_s"], lidar_grad=cfg["lidar_grad"])
        out = rollout(env, nets["actor"], nets["critic"], big, unit, cfg["horizon"], 0.99)
        with torch.no_grad():
            out["v_other"] = other["critic"](env.reset(big)["critic"]).squeeze(-1)
        ok = out["p_coll0"] < 0.01
        print(f"SGP spec={spec} nosucc={nosucc} horizon={cfg['horizon']} rows kept {int(ok.sum())} of {len(ok)}")
        print("SGP     d    n  V spec V nosucc    act  return    rsum |   total  reward   value    coll    succ |    flag  away"
              "  p_succ")
        for g in GRID:
            m = ok & ((d - g).abs() < 1e-6)
            if not bool(m.any()):
                print(f"SGP  {g:.2f}    0")
                continue
            mean = {k: float(v[m].float().mean()) for k, v in out.items()}
            mean["rsum"] = mean["return"] - mean["boot"]
            away = float((out["total"][m] < 0).float().mean())
            print(f"SGP  {g:.2f} {int(m.sum()):4d} {mean['v0']:7.2f} {mean['v_other']:8.2f} {mean['act']:+6.3f} "
                  f"{mean['return']:7.2f} {mean['rsum']:7.2f} | {mean['total']:+7.2f} {mean['reward']:+7.2f} {mean['value']:+7.2f} "
                  f"{mean['coll']:+7.2f} {mean['succ']:+7.2f} | {mean['flag_off']:+7.2f} {away:5.2f} "
                  f"{mean['p_succ_max']:7.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
