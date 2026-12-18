"""Measure training cost to a navigation target on matched simulator courses."""

import csv
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
import torch

from .config import config_dict, layout_seed, save_json
from .env import DreamNavEnv
from .evaluate import Controller, plotting, run_episode
from .imagination import FlightReplay, OnlineImagination, SimulatorRollouts
from .train import ppo_policy_kwargs, ppo_training_env, seed_everything


METHODS = ("ppo", "gru_assisted")
LABELS = {"ppo": "PPO", "gru_assisted": "PPO + online GRU"}
TARGET_SUCCESS = .8
TARGET_COLLISION = .1
ROLLOUT_STEPS = 256


class MeasuredPPO(PPO):
    """Record checkpoints after all updates using the current real rollout."""

    def train(self):
        started = perf_counter()
        super().train()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.ppo_seconds += perf_counter() - started
        if self.imagination is not None:
            self.imagination.update(self.num_timesteps)
        self.measure(self)

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["imagination", "measure"]


class LivePolicy:
    name = "ppo"
    planner = None
    training_transitions = None

    def __init__(self, model):
        self.model = model
        self.normalizer = model.get_vec_normalize_env()

    def reset(self):
        pass

    def update(self, obs, action, info):
        pass

    def act(self, obs):
        normalized = self.normalizer.normalize_obs(obs[None])
        return self.model.predict(normalized, deterministic=True)[0][0]


def score(env, controller, split, episodes):
    rows = [run_episode(env, controller, layout_seed(split, index))[0] for index in range(episodes)]
    return {key: float(np.mean([row[field] for row in rows])) for key, field in [
        ("success_rate", "success"), ("collision_rate", "collision"), ("mean_waypoints", "waypoints_reached"),
        ("mean_return", "return")]}


def save_policy(model, output, metadata):
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / "ppo.zip")
    model.get_vec_normalize_env().save(output / "vecnormalize.pkl")
    save_json(output / "training.json", metadata)


def _run_arm(config, method, seed, output, budget, n_envs, interval, val_episodes, test_episodes, horizon, device):
    started = perf_counter()
    paused_seconds = 0.0
    seed_everything(seed)
    output.mkdir()
    replay = FlightReplay(n_envs, seed=seed) if method == "gru_assisted" else None
    raw_env = SimulatorRollouts(ppo_training_env(config, seed, n_envs), replay)
    env = VecNormalize(raw_env, norm_obs=True, norm_reward=False, clip_obs=10.)
    eval_env = DreamNavEnv(config)
    history = []
    first_target = None
    imagination = None

    def metadata(row):
        return {"method": method, "seed": seed, "env_config": config_dict(config),
                "train_transitions": row["simulator_transitions"], "imagined_transitions": row["imagined_transitions"],
                "seconds": row["training_seconds"]}

    def measure(model):
        nonlocal first_target, paused_seconds
        if model.num_timesteps % interval and model.num_timesteps < budget:
            return
        paused = perf_counter()
        row = {"method": method, "seed": seed, "simulator_transitions": model.num_timesteps,
               "training_seconds": paused - started - paused_seconds,
               "simulator_seconds": raw_env.seconds, "ppo_seconds": model.ppo_seconds,
               "world_model_seconds": imagination.model_seconds if imagination else 0.0,
               "imagined_actor_seconds": imagination.actor_seconds if imagination else 0.0,
               "imagined_transitions": imagination.imagined_transitions if imagination else 0,
               "world_model_batches": imagination.model_batches if imagination else 0,
               "latest_world_model_training_loss": imagination.last_model_loss if imagination else None}
        row.update(score(eval_env, LivePolicy(model), "val", val_episodes))
        history.append(row)
        if first_target is None and row["success_rate"] >= TARGET_SUCCESS and row["collision_rate"] <= TARGET_COLLISION:
            first_target = row
            save_policy(model, output / "target", metadata(row))
        save_json(output / "curve.json", history)
        print(f"{method} seed={seed} steps={model.num_timesteps} success={row['success_rate']:.0%} "
              f"collisions={row['collision_rate']:.0%} training={row['training_seconds']:.1f}s", flush=True)
        paused_seconds += perf_counter() - paused

    try:
        ppo = MeasuredPPO("MlpPolicy", env, policy_kwargs=ppo_policy_kwargs(), n_steps=ROLLOUT_STEPS,
                          batch_size=64, learning_rate=3e-4, seed=seed, device=device, verbose=0)
        imagination = OnlineImagination(ppo, replay, config, horizon) if replay is not None else None
        ppo.ppo_seconds = 0.0
        ppo.imagination = imagination
        ppo.measure = measure
        measure(ppo)
        ppo.learn(total_timesteps=budget)
        final = history[-1]
        save_policy(ppo, output / "final", metadata(final))
        if imagination is not None and imagination.world is not None:
            torch.save({"model": imagination.world.state_dict(), "env_config": config_dict(config),
                        "train_transitions": ppo.num_timesteps, "seed": seed, "architecture": "gru",
                        "schema_version": 1, "collision_positive_weight": imagination.positive_class_weight},
                       output / "online_gru.pt")
        test_final = score(eval_env, LivePolicy(ppo), "test", test_episodes)
        test_target = None
        if first_target is not None:
            if first_target is final:
                test_target = test_final
            else:
                controller = Controller("ppo", config, output / "target/ppo.zip")
                try:
                    test_target = score(eval_env, controller, "test", test_episodes)
                finally:
                    controller.close()
    finally:
        env.close()
        eval_env.close()

    result = {"method": method, "seed": seed, "first_validation_target": first_target,
              "final_validation": final, "held_out_test_at_target": test_target, "held_out_test_final": test_final}
    save_json(output / "result.json", result)
    return history, result


def _plot_curves(output, curves):
    plt = plotting()
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(3, 2, figsize=(11, 9.5), sharex="col", sharey="row")
    metrics = (("success_rate", "Validation mission success"), ("collision_rate", "Validation collision rate"),
               ("mean_waypoints", "Mean waypoints reached"))
    colors = dict(zip(METHODS, ["#264e89", "#b34d2d"]))
    for method in METHODS:
        runs = [curve for curve in curves if curve[0]["method"] == method]
        for ax_row, (metric, _) in zip(axes, metrics):
            for ax, axis, scale in zip(ax_row, ("simulator_transitions", "training_seconds"), (1e-3, 1.)):
                for i, run in enumerate(runs):
                    ax.plot([row[axis] * scale for row in run], [row[metric] for row in run],
                            marker=".", color=colors[method], alpha=.8, label=LABELS[method] if i == 0 else None)
    for ax_row, level, label in zip(axes[:2], (TARGET_SUCCESS, TARGET_COLLISION), ("Success target", "Collision limit")):
        for ax in ax_row:
            ax.axhline(level, ls="--", color="#777777", linewidth=1, label=label)
            ax.set_ylim(-.04, 1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0, 0].legend(loc="upper left", fontsize=8)
    axes[1, 0].annotate("Collision limit", xy=(.99, TARGET_COLLISION), xycoords=("axes fraction", "data"),
                        xytext=(0, 4), textcoords="offset points", ha="right", color="#666", fontsize=8)
    for ax_row, (_, label) in zip(axes, metrics):
        ax_row[0].set_ylabel(label)
    axes[-1, 0].set_xlabel("Simulator transitions (thousands)")
    axes[-1, 1].set_xlabel("Training time (seconds)")
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.suptitle("Navigation training on PyBullet", fontsize=13)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)


def training_benchmark(config, output, transitions=65_536, seeds=(0, 1, 2), n_envs=4, eval_every=8192,
                       val_episodes=10, test_episodes=30, horizon=5, device="cpu"):
    rollout = n_envs * ROLLOUT_STEPS
    if min(transitions, n_envs, eval_every, val_episodes, test_episodes, horizon) < 1:
        raise ValueError("Budgets, episode counts, environment count and horizon must be positive.")
    if transitions % rollout or eval_every % rollout:
        raise ValueError(f"Training budget and evaluation interval must be multiples of {rollout}.")
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Provide distinct nonnegative seeds.")
    if max(val_episodes, test_episodes) > 1_000_000:
        raise ValueError("Each evaluation split contains at most one million layouts.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or run on a CUDA host.")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"{output} already contains files. Use a fresh output directory.")

    curves, results = [], []
    for index, seed in enumerate(seeds):
        # Reverse the order every other seed to reduce systematic warm-up bias.
        for method in METHODS if index % 2 == 0 else reversed(METHODS):
            curve, result = _run_arm(config, method, seed, output / f"{method}-{seed}", transitions,
                                     n_envs, eval_every, val_episodes, test_episodes, horizon, device)
            curves.append(curve)
            results.append(result)
    rows = [row for curve in curves for row in curve]
    with (output / "learning_curves.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _plot_curves(output, curves)
    summary = {"protocol": {"target_success": TARGET_SUCCESS, "target_collision": TARGET_COLLISION,
                            "target_split": "validation", "validation_episodes": val_episodes,
                            "test_episodes": test_episodes, "env_config": config_dict(config),
                            "simulator_budget_per_arm": transitions, "eval_every": eval_every,
                            "n_envs": n_envs, "ppo_rollout_steps": ROLLOUT_STEPS, "training_seeds": list(seeds),
                            "imagined_horizon": horizon, "imagined_history_steps": OnlineImagination.history_steps,
                            "world_model_batches_per_update": OnlineImagination.world_updates,
                            "imagined_actor_batches_per_update": OnlineImagination.actor_updates,
                            "world_model_warmup_simulator_transitions": OnlineImagination.warmup_transitions,
                            "simulator": "PyBullet CPU", "torch_device": device,
                            "torch_version": str(torch.__version__), "os": platform.platform(),
                            "timing": "Includes initialization, simulator rollouts, PPO, GRU fitting and imagined updates; excludes evaluation, plots and checkpoint writes."},
               "arms": results}
    save_json(output / "summary.json", summary)
    return summary
