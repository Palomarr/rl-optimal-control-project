"""Phase 12: timed-checkpoint PPO harness for P-sim (PyBullet workers) and P-wm (DreamVecEnv)."""

import csv
import functools
import hashlib
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from .config import config_dict, layout_seed, save_json
from .env import DreamNavEnv

GRID_MINUTES = (1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 120)
COUNT_KEYS = ("steps", "episodes", "arrival", "collision", "implausible", "truncated")
ROLLOUT_COLUMNS = ("num_timesteps", "elapsed", "rollout_seconds", "update_seconds", "ep_return_mean") + COUNT_KEYS


class TrainingLayouts(DreamNavEnv):
    """Module-level copy of train_ppo's local class (picklable for SubprocVecEnv)."""

    def __init__(self, config, seed, index):
        super().__init__(config)
        self.layout_rng = np.random.default_rng(seed * 1000 + index)

    def reset(self, *, seed=None, options=None):
        return super().reset(seed=layout_seed("train", int(self.layout_rng.integers(1_000_000))), options=options)


def make_sim_env(config, seed, index, subgoal):
    env = TrainingLayouts(config, seed, index)
    if subgoal:
        from .route_subgoals import SubgoalObservation
        env = SubgoalObservation(env)
    return env


def frozen_vecnormalize(venv, mean, std, clip=10.0):
    venv = VecNormalize(venv, training=False, norm_obs=True, norm_reward=False, clip_obs=clip, epsilon=1e-8)
    venv.obs_rms.mean = np.asarray(mean).astype(np.float64)
    venv.obs_rms.var = np.asarray(std).astype(np.float64) ** 2 - 1e-8
    return venv


class CheckpointClock:
    def __init__(self, started, grid_minutes=GRID_MINUTES, every=None, clock=time.perf_counter):
        self.started = started
        self.grid = sorted(grid_minutes)
        self.every = every
        self.next_n = every
        self.paused = 0.0
        self.clock = clock

    def elapsed(self):
        return self.clock() - self.started - self.paused

    def due(self, transitions):
        labels = []
        while self.grid and self.grid[0] * 60 <= self.elapsed():
            labels.append(f"ckpt-t{int(self.grid.pop(0)):03d}")
        while self.every and transitions >= self.next_n:
            labels.append(f"ckpt-n{self.next_n:07d}")
            self.next_n += self.every
        return labels

    @contextmanager
    def paused_block(self):
        begin = self.clock()
        try:
            yield
        finally:
            self.paused += self.clock() - begin


class TimedCheckpoints(BaseCallback):
    def __init__(self, clock, save, budget_seconds=None, on_rollout_end=None):
        super().__init__(verbose=0)
        self.clock = clock
        self.save = save
        self.budget_seconds = budget_seconds
        self.hook = on_rollout_end
        self.rollout_seconds = 0.0
        self.update_seconds = 0.0
        self._rollout_began = None
        self._rollout_ended = None

    def _on_rollout_start(self):
        now = self.clock.elapsed()
        if self._rollout_ended is not None:
            self.update_seconds += now - self._rollout_ended
            self._rollout_ended = None
        self._rollout_began = now

    def _on_step(self):
        for label in self.clock.due(self.num_timesteps):
            with self.clock.paused_block():
                self.save(label)
        return not (self.budget_seconds and self.clock.elapsed() >= self.budget_seconds)

    def _on_rollout_end(self):
        now = self.clock.elapsed()
        if self._rollout_began is not None:
            self.rollout_seconds += now - self._rollout_began
            self._rollout_began = None
        self._rollout_ended = now
        if self.hook is not None:
            self.hook(self)

    def _on_training_end(self):
        now = self.clock.elapsed()
        if self._rollout_began is not None:  # stopped inside a rollout (budget): SB3 skips on_rollout_end
            self.rollout_seconds += now - self._rollout_began
            self._rollout_began = None
        elif self._rollout_ended is not None:
            self.update_seconds += now - self._rollout_ended
            self._rollout_ended = None


def load_info():
    try:
        loadavg = list(os.getloadavg())
    except (AttributeError, OSError):
        loadavg = None
    me = os.getpid()
    count = 0
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            pid = int(entry.name)
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ")
            parent = int((entry / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if pid == me or parent == me:
            continue
        if b"train-speed" in command or b"train-bptt" in command:
            count += 1
    return {"nproc": os.cpu_count(), "torch_threads": torch.get_num_threads(), "loadavg": loadavg,
            "train_processes": count}


def train_speed(arm, config, output, world, data=(), seed=0, subgoal=True, budget_seconds=None,
                budget_transitions=None, n_envs=None, n_steps=None, batch_size=512, n_epochs=10,
                device="cuda", grid_minutes=GRID_MINUTES, every=None, threads=8, dream_steps=100,
                started=None):
    if arm not in {"p-sim", "p-wm"}:
        raise ValueError(f"unknown arm {arm!r} (p-sim or p-wm)")
    if subgoal and config.scenario != "challenge":
        raise ValueError("subgoal training needs scenario challenge")
    if arm == "p-wm" and not data:
        raise ValueError("p-wm needs --data")
    from .model import checkpoint_calibration, load_world_model
    from .train import seed_everything

    if started is None:
        started = time.perf_counter()
    clock = CheckpointClock(started, grid_minutes, every)
    output = Path(output)
    world = Path(world)
    seed_everything(seed)  # sets torch threads to 1, so set_num_threads comes after it
    torch.set_num_threads(threads)
    model, ckpt = load_world_model(world, "cpu")
    mean, std = model.mean.numpy(), model.std.numpy()
    world_sha256 = hashlib.sha256(world.read_bytes()).hexdigest()
    dream_env = None
    if arm == "p-sim":
        n_envs = n_envs or 16
        n_steps = n_steps or 1024
        venv = SubprocVecEnv([functools.partial(make_sim_env, config, seed, i, subgoal) for i in range(n_envs)],
                             start_method="forkserver")
    else:
        from .dream import DreamVecEnv, StartWindows
        n_envs = n_envs or 1024
        n_steps = n_steps or 16
        windows = StartWindows(data, subgoal)
        dream_env = DreamVecEnv(load_world_model(world, device)[0], windows, config, n_envs,
                                checkpoint_calibration(ckpt)[:2], subgoal, dream_steps, seed, device)
        venv = dream_env
    counts = dict.fromkeys(COUNT_KEYS, 0) if dream_env is not None else None
    try:
        venv = frozen_vecnormalize(VecMonitor(venv), mean, std)
        ppo = PPO("MlpPolicy", venv, policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}},
                  n_steps=n_steps, batch_size=batch_size, n_epochs=n_epochs, learning_rate=3e-4, seed=seed,
                  device=device, verbose=0)
        output.mkdir(parents=True, exist_ok=False)
        csv_path = output / "rollouts.csv"
        with csv_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(ROLLOUT_COLUMNS)
        callback = None

        def save(label):
            directory = output / label
            directory.mkdir(parents=True, exist_ok=True)
            meta = {"env_config": config_dict(config),
                    "task": "challenge+subgoal" if subgoal else "sparse-obs",
                    "arm": arm, "seed": seed, "wall_seconds": clock.elapsed(),
                    "sim_transitions": ppo.num_timesteps if arm == "p-sim" else 0,
                    "imagined_transitions": ppo.num_timesteps if arm == "p-wm" else 0,
                    "train_transitions": ppo.num_timesteps,
                    "rollout_seconds": callback.rollout_seconds, "update_seconds": callback.update_seconds,
                    "checkpoint_seconds": clock.paused, "setup_seconds": setup_seconds, "load": load_info(),
                    "world": str(world), "world_sha256": world_sha256,
                    "ppo": {"n_envs": n_envs, "n_steps": n_steps, "batch_size": batch_size, "n_epochs": n_epochs,
                            "learning_rate": 3e-4, "device": device, "threads": threads},
                    "dream_counts": dict(counts) if counts is not None else None,
                    "dream_max_steps": dream_steps if arm == "p-wm" else None}
            ppo.save(directory / "ppo")
            venv.save(directory / "vecnormalize.pkl")
            save_json(directory / "training.json", meta)
            return meta

        def rollout_end(timed):
            buffer = timed.model.ep_info_buffer
            ret = float(np.mean([info["r"] for info in buffer])) if buffer else math.nan
            row = [timed.num_timesteps, clock.elapsed(), timed.rollout_seconds, timed.update_seconds, ret]
            if dream_env is not None:
                popped = dream_env.pop_counts()
                for key in COUNT_KEYS:
                    counts[key] += popped[key]
                row += [popped[key] for key in COUNT_KEYS]
            else:
                row += [""] * len(COUNT_KEYS)
            with csv_path.open("a", newline="") as handle:
                csv.writer(handle).writerow(row)

        callback = TimedCheckpoints(clock, save, budget_seconds, rollout_end)
        setup_seconds = clock.elapsed()
        ppo.learn(total_timesteps=budget_transitions or 10**12, callback=callback)
        if dream_env is not None:
            popped = dream_env.pop_counts()
            for key in COUNT_KEYS:
                counts[key] += popped[key]
        return save("ckpt-final")
    finally:
        venv.close()


def env_throughput(venv, steps=1000, warmup=50, seed=0, sync=None, clock=time.perf_counter):
    """Random uniform actions in [-1, 1]; `warmup` untimed steps, then `steps` timed steps."""
    rng = np.random.default_rng(seed)
    n = venv.num_envs
    venv.reset()
    for _ in range(warmup):
        venv.step(rng.uniform(-1.0, 1.0, (n, 4)).astype(np.float32))
    if sync is not None:
        sync()
    begin = clock()
    for _ in range(steps):
        venv.step(rng.uniform(-1.0, 1.0, (n, 4)).astype(np.float32))
    if sync is not None:
        sync()
    seconds = clock() - begin
    return {"transitions_per_second": steps * n / seconds, "steps": steps, "num_envs": n, "seconds": seconds}
