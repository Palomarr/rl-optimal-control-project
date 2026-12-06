# Task: phase 12r Part 2 T11 — create `dreamnav/supermimic/runner.py`

Create exactly ONE new file: `dreamnav/supermimic/runner.py`.
Do not create, edit or delete any other file. Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`,
`.claude/`, or any existing file under `dreamnav/`. Do not run pytest; do not install anything. Use LF line endings.

The red test file is `tests/test_sm_runner.py` (18 tests), already in the tree; do not edit it. It must
pass; the reviewer runs it.

**HOW TO WORK.** Transcribe the code below exactly, character for character. Do not explore the repo, do not
"improve", rename, reorder or simplify anything, do not add imports. Keep your thinking before the first
write under ~1000 tokens.
1. Your FIRST tool call is the `write` that creates `dreamnav/supermimic/runner.py` with the FILE below.
2. Then run `python3 -c "import ast; ast.parse(open('dreamnav/supermimic/runner.py').read())"`,
   fix only a syntax error if one is reported, and stop.

## Rules the code already follows (do not break them)
- `collect`: the replay row (`full`, `prev_action`, `layout_index`, `goal_index`, `tracker_leg`, `tracker_arc`)
  and the route bin are read from the sim BEFORE `sim.step`; the stored `action` is the raw actor output (not
  clipped). The actor is called BEFORE any normaliser update.
- The four normalisers are put in train mode only for the four `update` calls at the end of `collect`, which are
  OUTSIDE the `torch.inference_mode()` block, and are returned to eval right after. `train_round` calls
  `n.eval()` on all four after the world-model update and again after the policy update.
- `train_round`: all `wm_batches` windows are sampled first, then `wm_learner.update`, and only then the start
  batch (`replay.sample(1, ...)`, or `sample_causal(HISTORY, ...)` for the gru arm, start = last history frame).
- `run`: a round whose replay holds fewer than `wm_horizon` transitions is skipped with `continue`; the ratio is
  called with `it`; `self.iteration = it + 1` is set BEFORE the log, the save and the snapshot; the save is at
  `it % save_interval == 0`; the snapshot needs `it <= snapshot_until` and `it % save_interval != 0`.
- `_heldout` samples with `generator=self.heldout_gen`. `score_actor` builds its own `GpuSim` with `seed=0`
  and resets it with `torch.arange(n)`; it never touches `self.sim`.
- `save_resume` writes `resume.pt.tmp` and then `os.replace`s it onto `resume.pt`. `resume` loads with
  `map_location="cpu", weights_only=True`, restores every item that `save_resume` wrote, cuts `log.jsonl` to
  the lines with `iteration <` the resumed iteration, and sets the torch RNG state last.

## FILE: `dreamnav/supermimic/runner.py`

```python
"""Training runner for the SuperMimic reproduction (phase 12r Part 2 T11): collect, train, save, resume, score."""

import argparse
import dataclasses
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dreamnav.config import EnvConfig
from dreamnav.goal_progress import goal_progress
from dreamnav.gpusim.layout_pool import LayoutPool, build_pool
from dreamnav.gpusim.sim import GpuSim
from dreamnav.gpusim.spans import POOL_SPAN
from dreamnav.supermimic.imagine import ImaginedEnv
from dreamnav.supermimic.nets import Dynamics, GruDynamics, MultiEncoderAE, build_critic
from dreamnav.supermimic.policy_learner import PolicyLearner
from dreamnav.supermimic.ratio import Ratio
from dreamnav.supermimic.rep import extract_aux, full_from_sim, loss_blocks, represent
from dreamnav.supermimic.replay import ReplayBuffer
from dreamnav.supermimic.reset_sampler import ReturnSampler, route_bin
from dreamnav.supermimic.wm_learner import WorldModelLearner

HISTORY = 6
HELDOUT_WINDOWS = 2048
SCORE_IDS = tuple(range(1350000, 1350050))
STATS = ("episodes", "successes", "collisions", "timeouts")


@dataclass
class RunnerCfg:
    arm: str = "mlp"
    seed: int = 0
    n_envs: int = 4096
    max_iterations: int = 0
    out: str = ""
    buffer_size: int = 1000
    save_interval: int = 1000
    snapshot_interval: int = 100
    snapshot_until: int = 2000
    wm_batches: int = 10
    wm_batch: int = 2048
    wm_horizon: int = 8
    policy_batch: int = 4096
    horizon: int = 32
    dyn_hidden: tuple = (2048, 2048, 2048)
    actor_hidden: tuple = (2048, 1024, 512, 256)
    critic_hidden: tuple = (256, 128)
    score_ids: tuple = ()
    train_ids: tuple = ()
    soft_s: float = 0.01
    lidar_grad: bool = True
    compile: bool = False
    dtype: str = "float32"
    device: str = "cuda"
    wall_limit_s: float = 0.0


def _outcome(success, collision):
    return "success" if success else ("collision" if collision else "timeout")


def score_actor(actor, pool, config, dtype, device) -> dict:
    """One row per layout from the course start, each row's first episode only; own sim, seed 0, no sampler."""
    n = len(pool.ids)
    sim = GpuSim(pool, n_envs=n, device=device, dtype=dtype, seed=0, config=config, subgoal=True)
    start = pool.start.cpu().numpy()
    goals = pool.goals.cpu().numpy()
    traj = [[start[i]] for i in range(n)]
    outcome = [None] * n
    with torch.inference_mode():
        _, pobs = sim.reset(torch.arange(n, device=sim.device))
        while any(o is None for o in outcome):
            action = actor(pobs, pobs[:, 41:44]).float()
            _, pobs, _, terminated, truncated, info = sim.step(action)
            pos = info["position"].cpu().numpy()
            done = (terminated | truncated).cpu().numpy()
            succ, coll = info["success"].cpu().numpy(), info["collision"].cpu().numpy()
            for i in range(n):
                if outcome[i] is not None:
                    continue
                traj[i].append(pos[i])
                if done[i]:
                    outcome[i] = _outcome(succ[i], coll[i])
    gp = [float(goal_progress(start[i], goals[i], np.asarray(traj[i]))) for i in range(n)]
    return {"gp": gp, "outcome": outcome, "gp_mean": float(np.mean(gp))}


def _write_json(path, obj):
    Path(path).write_text(json.dumps(obj), encoding="utf-8")


class Runner:
    def __init__(self, cfg: RunnerCfg, pool=None, score_pool=None, env_config=None):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = getattr(torch, cfg.dtype)
        self.env_config = EnvConfig(scenario="challenge") if env_config is None else env_config
        self.out = Path(cfg.out)
        self.out.mkdir(parents=True, exist_ok=True)
        if pool is None:
            pool = build_pool(list(cfg.train_ids))
        if score_pool is None and len(cfg.score_ids) > 0:
            score_pool = build_pool(list(cfg.score_ids))
        self.pool, self.score_pool = pool, score_pool
        seed, dev = int(cfg.seed), self.device
        torch.manual_seed(seed)
        dynamics = Dynamics(hidden=tuple(cfg.dyn_hidden)) if cfg.arm == "mlp" else GruDynamics()
        self.dynamics = dynamics.to(dev)
        self.actor = MultiEncoderAE(hidden=tuple(cfg.actor_hidden)).to(dev)
        self.critic = build_critic(tuple(cfg.critic_hidden)).to(dev)
        self.norms = (self.dynamics.state_norm, self.dynamics.action_norm, self.actor.obs_norm, self.actor.goal_norm)
        self.sim = GpuSim(pool, n_envs=cfg.n_envs, device=dev, dtype=self.dtype, seed=seed, config=self.env_config,
                          subgoal=True)
        self.replay = ReplayBuffer(cfg.n_envs, cfg.buffer_size, device=dev, seed=seed + 1)
        self.sampler = ReturnSampler(pool, cfg.n_envs, device=dev, seed=seed + 2)
        self.sim.reset_sampler = self.sampler
        self.wm_learner = WorldModelLearner(self.dynamics, device=dev, compile=cfg.compile)
        self.imagined = ImaginedEnv(self.dynamics, pool, self.env_config, soft_s=cfg.soft_s, lidar_grad=cfg.lidar_grad)
        self.policy_learner = PolicyLearner(self.actor, self.critic, self.imagined, self.dynamics, horizon=cfg.horizon,
                                            device=dev, seed=seed + 3, compile=cfg.compile)
        self.heldout_gen = torch.Generator(dev)
        self.heldout_gen.manual_seed(seed + 4)
        self.ratio = Ratio()
        self.iteration, self.rounds, self.train_wall_s = 0, 0, 0.0
        self.wm_log, self.pol_log = {}, {}
        self.stats = dict.fromkeys(STATS, 0)
        self.reward_mean = 0.0
        self.actor.train()
        for n in self.norms:
            n.eval()
        with torch.inference_mode():
            _, self.policy_obs = self.sim.reset()

    # ---------------------------------------------------------------- collection
    def collect(self) -> None:
        sim = self.sim
        with torch.inference_mode():
            full = full_from_sim(sim)
            policy_obs = self.policy_obs
            row = {"full": full, "prev_action": sim.previous_action.clone(), "layout_index": sim.layout_index.clone(),
                   "goal_index": sim.goal_index.clone(), "tracker_leg": sim.tracker_leg.clone(),
                   "tracker_arc": sim.tracker_arc.clone()}
            bin = route_bin(self.sampler.leg_len[sim.layout_index], sim.goal_index, sim.tracker_arc)
            action = self.actor(policy_obs, policy_obs[:, 41:44]).float()
            _, self.policy_obs, reward, terminated, truncated, info = sim.step(action)
            row.update(action=action, terminated=terminated, truncated=truncated)
            self.replay.insert(row)
            self.sampler.record(bin, reward, info["collision"], info["success"], truncated)
            self._last = (reward.mean(), (terminated | truncated).sum(), info["success"].sum(),
                          info["collision"].sum(), truncated.sum())
        for n in self.norms:
            n.train()
        self.dynamics.state_norm.update(represent(full))
        self.dynamics.action_norm.update(action * self.dynamics.action_scale)
        self.actor.obs_norm.update(policy_obs)
        self.actor.goal_norm.update(policy_obs[:, 41:44])
        for n in self.norms:
            n.eval()

    # ---------------------------------------------------------------- training
    def train_round(self) -> dict:
        cfg = self.cfg
        batches = [self.replay.sample(cfg.wm_horizon, cfg.wm_batch) for _ in range(cfg.wm_batches)]
        self.wm_log = self.wm_learner.update(batches)
        for n in self.norms:
            n.eval()
        if cfg.arm == "gru":
            hist, pad = self.replay.sample_causal(HISTORY, cfg.policy_batch)
            start = {k: v[:, -1] for k, v in hist.items()}
        else:
            hist, pad = None, None
            start = {k: v[:, 0] for k, v in self.replay.sample(1, cfg.policy_batch).items()}
        self.pol_log = self.policy_learner.update(start, hist, pad)
        for n in self.norms:
            n.eval()
        self.rounds += 1
        return {**self.wm_log, **self.pol_log}

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def run(self) -> None:
        cfg = self.cfg
        began = time.time()
        for it in range(self.iteration, cfg.max_iterations):
            t0 = time.perf_counter()
            self.collect()
            for _ in range(self.ratio(it)):
                if self.replay.num_transitions < cfg.wm_horizon:
                    continue
                self.train_round()
            self._sync()
            self.train_wall_s += time.perf_counter() - t0
            reward, *counts = (float(x) for x in self._last)
            self.reward_mean = reward
            for name, c in zip(STATS, counts, strict=True):
                self.stats[name] += int(c)
            self.iteration = it + 1
            if it % 10 == 0:
                self._log(it)
            if it % cfg.save_interval == 0:
                self.save(it)
            if it % cfg.snapshot_interval == 0 and it <= cfg.snapshot_until and it % cfg.save_interval != 0:
                d = self.out / f"snap-{it:06d}"
                d.mkdir(parents=True, exist_ok=True)
                torch.save(self.actor.state_dict(), d / "actor.pt")
            limit = cfg.wall_limit_s > 0 and time.time() - began >= cfg.wall_limit_s
            if limit or it + 1 == cfg.max_iterations:
                self.save_resume()
                break

    @property
    def imagined_steps(self) -> int:
        return self.rounds * self.cfg.policy_batch * self.cfg.horizon

    def _log(self, it):
        line = {"iteration": it, "transitions": (it + 1) * self.cfg.n_envs, **self.wm_log, **self.pol_log,
                "wall_s": self.train_wall_s, "imagined": self.imagined_steps, "rounds": self.rounds,
                "reward_mean": self.reward_mean, **self.stats}
        with open(self.out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")

    # ---------------------------------------------------------------- saving
    def _heldout(self) -> dict:
        """Per loss group: RMS error at step 7 and the mean of the per-step RMS over steps 1-7."""
        batch = self.replay.sample(8, HELDOUT_WINDOWS, generator=self.heldout_gen)
        with torch.no_grad():
            pred_aux, pred_rep = self.wm_learner.rollout(batch["full"], batch["action"])
            gt = loss_blocks(represent(batch["full"][:, 1:]), extract_aux(batch["full"][:, 1:]))
            pr = loss_blocks(pred_rep, pred_aux)
            out = {}
            for name in gt:
                rms = ((pr[name] - gt[name]) ** 2).mean(dim=(0, 2)).sqrt()
                out[name] = {"rms_step7": float(rms[6]), "rms_mean": float(rms.mean())}
        return out

    def save(self, it=None) -> None:
        it = self.iteration - 1 if it is None else int(it)
        d = self.out / f"ckpt-{it:06d}"
        d.mkdir(parents=True, exist_ok=True)
        torch.save(self.dynamics.state_dict(), d / "wm.pt")
        torch.save(self.actor.state_dict(), d / "actor.pt")
        torch.save(self.critic.state_dict(), d / "critic.pt")
        _write_json(d / "meta.json", {"iteration": it, "transitions": (it + 1) * self.cfg.n_envs,
                                      "wall_s": self.train_wall_s, "imagined": self.imagined_steps,
                                      "cfg": dataclasses.asdict(self.cfg)})
        if self.score_pool is not None:
            _write_json(d / "score.json",
                        score_actor(self.actor, self.score_pool, self.env_config, self.dtype, self.device))
        if self.replay.num_transitions >= 8:
            _write_json(d / "wm_heldout.json", self._heldout())
        self.save_resume()

    def save_resume(self) -> None:
        learner = self.policy_learner
        cuda = self.device.type == "cuda"
        state = {
            "cfg": dataclasses.asdict(self.cfg), "iteration": self.iteration, "rounds": self.rounds,
            "train_wall_s": self.train_wall_s, "wm": self.dynamics.state_dict(), "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "wm_opt": [o.state_dict() for o in self.wm_learner.optimizers],
            "actor_opt": [o.state_dict() for o in learner.actor_optimizers],
            "critic_opt": [o.state_dict() for o in learner.critic_optimizers],
            "replay": self.replay.state_dict(), "sim": self.sim.get_state(), "sampler": self.sampler.state_dict(),
            "ratio": self.ratio.state_dict(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if cuda else [],
            "policy_gen": learner.generator.get_state(), "heldout_gen": self.heldout_gen.get_state(),
            "policy_obs": self.policy_obs.clone(), "wm_log": self.wm_log, "pol_log": self.pol_log,
            "stats": self.stats, "reward_mean": self.reward_mean,
        }
        tmp = self.out / "resume.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.out / "resume.pt")

    @classmethod
    def resume(cls, out: str, max_iterations: int | None = None, pool=None, score_pool=None,
               env_config=None) -> "Runner":
        out = Path(out)
        state = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
        raw = dict(state["cfg"])
        for f in dataclasses.fields(RunnerCfg):
            if isinstance(raw[f.name], list):
                raw[f.name] = tuple(raw[f.name])
        raw["out"] = str(out)
        if max_iterations is not None:
            raw["max_iterations"] = int(max_iterations)
        self = cls(RunnerCfg(**raw), pool=pool, score_pool=score_pool, env_config=env_config)
        learner = self.policy_learner
        self.dynamics.load_state_dict(state["wm"])
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        for key, opts in (("wm_opt", self.wm_learner.optimizers), ("actor_opt", learner.actor_optimizers),
                          ("critic_opt", learner.critic_optimizers)):
            for opt, sd in zip(opts, state[key], strict=True):
                opt.load_state_dict(sd)
        self.replay.load_state_dict(state["replay"])
        with torch.inference_mode():
            self.sim.set_state(state["sim"])
            self.sampler.load_state_dict(state["sampler"])
            self.policy_obs = state["policy_obs"].to(self.device).clone()
        self.ratio.load_state_dict(state["ratio"])
        learner.generator.set_state(state["policy_gen"])
        self.heldout_gen.set_state(state["heldout_gen"])
        self.iteration, self.rounds = int(state["iteration"]), int(state["rounds"])
        self.train_wall_s = float(state["train_wall_s"])
        self.wm_log, self.pol_log = dict(state["wm_log"]), dict(state["pol_log"])
        self.stats, self.reward_mean = dict(state["stats"]), float(state["reward_mean"])
        log = out / "log.jsonl"
        if log.exists():
            lines = [x for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
            keep = [x for x in lines if json.loads(x)["iteration"] < self.iteration]
            log.write_text("".join(x + "\n" for x in keep), encoding="utf-8")
        torch.set_rng_state(state["torch_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        return self


def main(argv=None):
    p = argparse.ArgumentParser(description="SuperMimic reproduction training run (phase 12r Part 2)")
    p.add_argument("--arm", choices=("mlp", "gru"), default="mlp")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-iterations", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pool", default="")
    p.add_argument("--score-pool", default="")
    p.add_argument("--wall-limit", type=float, default=0.0, help="seconds; 0 = none")
    p.add_argument("--n-envs", type=int, default=4096)
    p.add_argument("--device", default="cuda")
    p.add_argument("--compile", action="store_true")
    a = p.parse_args(argv)
    pool = LayoutPool.load(a.pool) if a.pool else None
    score_pool = LayoutPool.load(a.score_pool) if a.score_pool else None
    if a.resume and (Path(a.out) / "resume.pt").exists():
        runner = Runner.resume(a.out, max_iterations=a.max_iterations, pool=pool, score_pool=score_pool)
        runner.cfg.wall_limit_s = a.wall_limit
    else:
        cfg = RunnerCfg(arm=a.arm, seed=a.seed, n_envs=a.n_envs, max_iterations=a.max_iterations, out=a.out,
                        train_ids=tuple(range(*POOL_SPAN)), score_ids=SCORE_IDS, compile=a.compile,
                        device=a.device, wall_limit_s=a.wall_limit)
        runner = Runner(cfg, pool=pool, score_pool=score_pool)
    runner.run()


if __name__ == "__main__":
    main()
```
