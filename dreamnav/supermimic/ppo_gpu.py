"""P-gpu arm: SB3 PPO on the GPU simulator with the return-based reset sampler (phase 12r Part 2 T12)."""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

from dreamnav.config import EnvConfig
from dreamnav.gpusim.layout_pool import LayoutPool, build_pool
from dreamnav.gpusim.sb3_adapter import GpuSimVecEnv
from dreamnav.gpusim.sim import GpuSim
from dreamnav.gpusim.spans import POOL_SPAN
from dreamnav.supermimic.reset_sampler import ReturnSampler, route_bin
from dreamnav.supermimic.runner import SCORE_IDS, score_actor

N_STEPS = 24
CKPT_FILES = ("ppo.zip", "vecnormalize.pkl", "training.json", "score.json", "resume_state.pt")


def save_transitions(s_saves, n_steps: int, n_envs: int) -> list:
    """For each S save transition count T: the smallest k * n_steps * n_envs >= T (k >= 0 integer)."""
    rollout = int(n_steps) * int(n_envs)
    return [-(-int(t) // rollout) * rollout for t in s_saves]


class SamplerVecEnv(GpuSimVecEnv):
    """GpuSimVecEnv that reports every step to sim.reset_sampler (the PRE-step route bin, as the S runner does)."""

    def step_wait(self):
        sim = self.sim
        bin = route_bin(sim.reset_sampler.leg_len[sim.layout_index], sim.goal_index, sim.tracker_arc)
        obs, policy_obs, reward, terminated, truncated, info = self.sim.step(self._actions)
        sim.reset_sampler.record(bin, reward, info["collision"], info["success"], truncated)
        self._actions = None
        if self.use_policy_obs:
            out, terminal = policy_obs, info["terminal_policy_obs"]
        else:
            out, terminal = obs, info["terminal_obs"]
        out = out.detach().cpu().numpy().astype(np.float32)
        terminal = terminal.detach().cpu().numpy().astype(np.float32)
        rewards = reward.detach().cpu().numpy().astype(np.float32)
        terminated = terminated.detach().cpu().numpy().astype(bool)
        truncated = truncated.detach().cpu().numpy().astype(bool)
        dones = terminated | truncated
        infos = []
        for i in range(self.num_envs):
            row = {"TimeLimit.truncated": bool(truncated[i] and not terminated[i])}
            if dones[i]:
                row["terminal_observation"] = terminal[i].copy()
            infos.append(row)
        return out, rewards, dones, infos


def ppo_actor(ppo, norm):
    """actor(policy_obs, goal) -> action [N, 4]: ppo_policy_fn's normalisation and deterministic clipped action."""
    device = ppo.device
    mean = torch.as_tensor(np.asarray(norm.obs_rms.mean, dtype=np.float64), device=device)
    var = torch.as_tensor(np.asarray(norm.obs_rms.var, dtype=np.float64), device=device)
    eps, clip = float(norm.epsilon), float(norm.clip_obs)

    def actor(policy_obs, goal):
        x = (policy_obs.to(device).float().double() - mean) / torch.sqrt(var + eps)
        x = torch.clamp(x, -clip, clip).float()
        ppo.policy.set_training_mode(False)
        return torch.clamp(ppo.policy._predict(x, deterministic=True), -1.0, 1.0)

    return actor


def _rng_state(device):
    np_state = np.random.get_state()
    state = {"torch": torch.get_rng_state(), "numpy_keys": torch.from_numpy(np_state[1].astype(np.int64)),
             "numpy_pos": int(np_state[2]), "numpy_has_gauss": int(np_state[3]),
             "numpy_cached": float(np_state[4])}
    if torch.device(device).type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _set_rng_state(state, device):
    torch.set_rng_state(state["torch"])
    np.random.set_state(("MT19937", state["numpy_keys"].numpy().astype(np.uint32), int(state["numpy_pos"]),
                         int(state["numpy_has_gauss"]), float(state["numpy_cached"])))
    if torch.device(device).type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def _save(directory, ppo, venv, sim, transitions, wall_s, score_pool, config):
    directory.mkdir(parents=True, exist_ok=True)
    ppo.save(directory / "ppo.zip")
    venv.save(str(directory / "vecnormalize.pkl"))
    (directory / "training.json").write_text(json.dumps({"transitions": int(transitions), "wall_s": float(wall_s)}),
                                             encoding="utf-8")
    state = {"sim": sim.get_state(), "sampler": sim.reset_sampler.state_dict(),
             "last_obs": torch.from_numpy(np.asarray(ppo._last_obs).copy()),
             "last_episode_starts": torch.from_numpy(np.asarray(ppo._last_episode_starts).copy()),
             "rng": _rng_state(ppo.device)}
    if score_pool is not None:
        with torch.inference_mode():
            score = score_actor(ppo_actor(ppo, venv), score_pool, config, torch.float32, ppo.device)
        (directory / "score.json").write_text(json.dumps(score), encoding="utf-8")
        _set_rng_state(state["rng"], ppo.device)
    torch.save(state, directory / "resume_state.pt")


def latest_checkpoint(out):
    done = [d for d in sorted(Path(out).glob("ckpt-*")) if (d / "resume_state.pt").exists()]
    return done[-1] if done else None


def train_ppo_gpu(seed, max_transitions, out, train_ids, score_ids, s_save_transitions, n_envs=4096,
                  device="cuda", resume=False, pool=None, score_pool=None, env_config=None) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = EnvConfig(scenario="challenge") if env_config is None else env_config
    if pool is None:
        pool = build_pool(list(train_ids))
    if score_pool is None and len(score_ids) > 0:
        score_pool = build_pool(list(score_ids))
    seed, n_envs = int(seed), int(n_envs)
    rollout = N_STEPS * n_envs
    saves = set(save_transitions(s_save_transitions, N_STEPS, n_envs))
    sim = GpuSim(pool, n_envs=n_envs, device=device, dtype=torch.float32, seed=seed, config=config, subgoal=True)
    sim.reset_sampler = ReturnSampler(pool, n_envs, seed=seed + 2, device=device, goal_radius=config.goal_radius)
    base = VecMonitor(SamplerVecEnv(sim, use_policy_obs=True))
    ckpt = latest_checkpoint(out) if resume else None
    if ckpt is None:
        venv = VecNormalize(base, norm_obs=True, norm_reward=False)
        ppo = PPO("MlpPolicy", venv, policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}},
                  n_steps=N_STEPS, batch_size=512, n_epochs=10, learning_rate=3e-4, seed=seed, device=device,
                  verbose=0)
        wall_s = 0.0
    else:
        # a local checkpoint written by this function; VecNormalize.load unpickles it
        with open(ckpt / "vecnormalize.pkl", "rb") as f:
            venv = pickle.load(f)
        venv.set_venv(base)
        ppo = PPO.load(ckpt / "ppo.zip", env=venv, device=device)
        state = torch.load(ckpt / "resume_state.pt", map_location="cpu", weights_only=True)
        sim.set_state(state["sim"])
        sim.reset_sampler.load_state_dict(state["sampler"])
        ppo._last_obs = state["last_obs"].numpy().copy()
        ppo._last_episode_starts = state["last_episode_starts"].numpy().copy()
        wall_s = float(json.loads((ckpt / "training.json").read_text(encoding="utf-8"))["wall_s"])
        _set_rng_state(state["rng"], ppo.device)
    while ppo.num_timesteps < int(max_transitions):
        t0 = time.perf_counter()
        ppo.learn(total_timesteps=rollout, reset_num_timesteps=False)
        if ppo.device.type == "cuda":
            torch.cuda.synchronize()
        wall_s += time.perf_counter() - t0
        if ppo.num_timesteps in saves:
            _save(out / f"ckpt-{ppo.num_timesteps:012d}", ppo, venv, sim, ppo.num_timesteps, wall_s, score_pool,
                  config)


def main(argv=None):
    p = argparse.ArgumentParser(description="P-gpu arm: SB3 PPO on the GPU simulator (phase 12r Part 2)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-transitions", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--save-at", required=True, help="comma-separated S save transition counts")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pool", default="")
    p.add_argument("--score-pool", default="")
    p.add_argument("--n-envs", type=int, default=4096)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    pool = LayoutPool.load(a.pool) if a.pool else None
    score_pool = LayoutPool.load(a.score_pool) if a.score_pool else None
    train_ppo_gpu(a.seed, a.max_transitions, a.out, tuple(range(*POOL_SPAN)), SCORE_IDS,
                  [int(t) for t in a.save_at.split(",") if t], n_envs=a.n_envs, device=a.device, resume=a.resume,
                  pool=pool, score_pool=score_pool)


if __name__ == "__main__":
    main()
