import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .config import config_dict, layout_seed, save_json
from .data import EpisodeWindows, cap_episodes, lead_labels, read_episodes, training_statistics
from .model import GRUWorldModel, TransformerWorldModel, prediction_difference


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def batch_loss(model, batch, positive_weight, rollout_steps=0, lead_weight=None, return_parts=False,
               rollout_burn=None):
    obs, actions, target, mask = (batch[k] for k in ["observations", "actions", "next_observations", "mask"])
    if lead_weight is not None:
        prediction, collision, _, lead_logits = model(obs, actions, return_lead=True)
    else:
        prediction, collision, _ = model(obs, actions)
    error = prediction_difference(prediction, target) / model.std
    valid_rays = batch["sensor_validity"] * mask[..., None]
    lidar = (error[..., :32].square() * valid_rays).sum() / valid_rays.sum().clamp_min(1)
    state = (error[..., 32:].square().mean(-1) * mask).sum() / mask.sum().clamp_min(1)
    collision_loss = F.binary_cross_entropy_with_logits(collision, batch["collisions"], reduction="none", pos_weight=positive_weight)
    collision_loss = (collision_loss * mask).sum() / mask.sum().clamp_min(1)
    loss = lidar + state + .2 * collision_loss
    lead_loss = torch.zeros((), device=obs.device)
    if lead_weight is not None:
        lead_bce = F.binary_cross_entropy_with_logits(lead_logits, batch["lead"], reduction="none", pos_weight=lead_weight)
        lead_loss = .2 * (lead_bce * mask).sum() / mask.sum().clamp_min(1)
        loss = loss + lead_loss
    if rollout_steps:
        # Warm up recurrent state before the open-loop rollout.
        burn = min(5, obs.shape[1] - 1) if rollout_burn is None else rollout_burn
        _, _, hidden = model(obs[:, :burn], actions[:, :burn]) if burn else (None, None, None)
        current = obs[:, burn]
        rollout_loss = torch.zeros((), device=obs.device)
        count = min(rollout_steps, obs.shape[1] - burn) if rollout_burn is None else rollout_steps
        for k in range(count):
            t = burn + k
            current, _, hidden = model.step(current, actions[:, t], hidden)
            err = prediction_difference(current, target[:, t]) / model.std
            channel_mask = torch.cat([batch["sensor_validity"][:, t], torch.ones_like(err[:, 32:])], -1)
            valid = channel_mask * mask[:, t, None]
            rollout_loss += (err.square() * valid).sum() / valid.sum().clamp_min(1)
        loss += .2 * rollout_loss / max(count, 1)
    if return_parts:
        return loss, loss - lead_loss, lead_loss
    return loss


def check_training_input(directory, manifest, episodes):
    if manifest.get("split") == "test":
        raise ValueError(f"{directory} is a test-split dataset; it cannot be used for training or validation.")
    if manifest.get("eval_only"):
        raise ValueError(f"{directory} is marked eval_only; it cannot be used for training or validation.")
    if manifest.get("complete") is False:
        raise ValueError(f"{directory} is incomplete (its collection did not finish); recollect it.")
    if any(int(episode["layout_id"]) >= 2_000_000 for episode in episodes):
        raise ValueError(f"{directory} contains a test layout (layout_id >= 2000000).")


def train_world(data_dir, output, epochs=30, batch_size=64, length=32, seed=0, device="cpu",
                rollout_steps=5, train_transitions=None, val_data=None, patience=None, lead_steps=None,
                architecture="gru", model_config=None, rollout_burn=None):
    if epochs < 1 or batch_size < 1 or length < 2 or rollout_steps < 0:
        raise ValueError("Use positive epochs/batch size, sequence length >= 2 and rollout_steps >= 0.")
    if patience is not None and patience < 1:
        raise ValueError("patience must be a positive integer when given.")
    if lead_steps is not None and lead_steps < 1:
        raise ValueError("lead_steps must be a positive integer when given.")
    if rollout_burn is not None and rollout_burn < 1:
        raise ValueError(f"rollout_burn must be at least 1, got {rollout_burn}")
    if rollout_burn is not None and rollout_steps < 1:
        raise ValueError(f"rollout_burn requires rollout_steps >= 1, got {rollout_steps}")
    if rollout_burn is not None and rollout_burn + rollout_steps > length:
        raise ValueError(f"rollout_burn + rollout_steps ({rollout_burn} + {rollout_steps}) exceeds the "
                         f"sequence length {length}")
    burn_kw = {} if rollout_burn is None else {"rollout_burn": rollout_burn}
    if architecture not in ("gru", "transformer"):
        raise ValueError(f"architecture must be 'gru' or 'transformer', got {architecture!r}.")
    if architecture == "gru" and model_config is not None:
        raise ValueError("model_config is only accepted when architecture is 'transformer'.")
    if architecture == "transformer":
        context = (model_config or {}).get("context", 32)
        if length > context:
            raise ValueError(f"sequence length ({length}) exceeds the transformer context ({context})")
    seed_everything(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    directories = [Path(data_dir)] if isinstance(data_dir, (str, os.PathLike)) else [Path(d) for d in data_dir]
    if not directories:
        raise ValueError("Give at least one data directory.")
    caps = list(train_transitions) if isinstance(train_transitions, (list, tuple)) else [train_transitions]
    if len(caps) not in (1, len(directories)):
        raise ValueError("Give one cap or one per data directory.")
    if len(caps) == 1:
        caps = caps * len(directories)
    caps = [None if cap == 0 else cap for cap in caps]
    if val_data is None:
        val_directories = None
    elif isinstance(val_data, (str, os.PathLike)):
        val_directories = [Path(val_data)]
    else:
        val_directories = [Path(d) for d in val_data]
    if val_directories is not None and not val_directories:
        raise ValueError("Give at least one validation directory.")
    sources, env_configs, directory_val, training, validation = [], [], [], [], []
    reference_config = None
    for directory, cap in zip(directories, caps):
        splits = ["train", "val"] if val_directories is None else ["train"]
        manifests = [json.loads((directory / split / "manifest.json").read_text()) for split in splits]
        if val_directories is None and manifests[0]["env_config"] != manifests[1]["env_config"]:
            raise ValueError("Training and validation environment configurations differ.")
        env_config = manifests[0]["env_config"]
        without_scenario = {key: value for key, value in env_config.items() if key != "scenario"}
        if reference_config is None:
            reference_config = without_scenario
        elif without_scenario != reference_config:
            raise ValueError("Data directories differ in environment configuration beyond scenario.")
        env_configs.append(env_config)
        train_episodes = read_episodes(directory / "train")
        check_training_input(directory / "train", manifests[0], train_episodes)
        train_episodes = cap_episodes(train_episodes, cap)
        if val_directories is None:
            val_episodes = read_episodes(directory / "val")
            check_training_input(directory / "val", manifests[1], val_episodes)
            directory_val.append(val_episodes)
        else:
            val_episodes = []
        training.extend(train_episodes)
        validation.extend(val_episodes)
        train_layout_ids = sorted({int(ep["layout_id"]) for ep in train_episodes})
        val_layout_ids = sorted({int(ep["layout_id"]) for ep in val_episodes})
        sources.append({"directory": str(directory), "scenario": env_config["scenario"],
                        "train_transitions_cap": cap, "train_episodes": len(train_episodes),
                        "train_transitions": sum(len(ep["actions"]) for ep in train_episodes),
                        "val_episodes": len(val_episodes),
                        "val_transitions": sum(len(ep["actions"]) for ep in val_episodes),
                        "train_layouts": len(train_layout_ids), "val_layouts": len(val_layout_ids),
                        "train_layout_ids": train_layout_ids, "val_layout_ids": val_layout_ids})
    val_sources = None
    if val_directories is not None:
        val_sources = []
        for directory in val_directories:
            manifest = json.loads((directory / "val" / "manifest.json").read_text())
            env_config = manifest["env_config"]
            if {key: value for key, value in env_config.items() if key != "scenario"} != reference_config:
                raise ValueError("Data directories differ in environment configuration beyond scenario.")
            val_episodes = read_episodes(directory / "val")
            check_training_input(directory / "val", manifest, val_episodes)
            validation.extend(val_episodes)
            directory_val.append(val_episodes)
            val_layout_ids = sorted({int(ep["layout_id"]) for ep in val_episodes})
            val_sources.append({"directory": str(directory), "scenario": env_config["scenario"],
                                "val_episodes": len(val_episodes),
                                "val_transitions": sum(len(ep["actions"]) for ep in val_episodes),
                                "val_layouts": len(val_layout_ids), "val_layout_ids": val_layout_ids})
    val_records = sources if val_sources is None else val_sources
    train_ids = {int(ep["layout_id"]) for ep in training}
    val_ids = {int(ep["layout_id"]) for ep in validation}
    if train_ids & val_ids:
        raise ValueError("Training and validation layouts overlap.")
    mean, std = training_statistics(training)
    if architecture == "transformer":
        model = TransformerWorldModel(mean, std, lead_steps=lead_steps, **(model_config or {})).to(device)
    else:
        model = GRUWorldModel(mean, std, lead_steps=lead_steps).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    train_loader = DataLoader(EpisodeWindows(training, length, lead_steps=lead_steps), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(EpisodeWindows(validation, length, lead_steps=lead_steps), batch_size=batch_size)
    val_source_loaders = ([DataLoader(EpisodeWindows(episodes, length, lead_steps=lead_steps), batch_size=batch_size)
                           for episodes in directory_val] if len(directory_val) > 1 else None)
    positives = sum(ep["collisions"].sum() for ep in training)
    total = sum(len(ep["actions"]) for ep in training)
    pos_weight = torch.tensor(min(20., max(1., (total - positives) / max(1, positives))), device=device)
    lead_positives = lead_weight = None
    if lead_steps is not None:
        lead_positives = int(sum(lead_labels(ep["collisions"], lead_steps).sum() for ep in training))
        lead_weight = torch.tensor(min(20., max(1., (total - lead_positives) / max(1, lead_positives))), device=device)
    history, best, best_row, stale = [], float("inf"), None, 0
    started = time.perf_counter()
    for epoch in range(epochs):
        losses, base_losses, lead_losses = [], [], []
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            if lead_steps is not None:
                loss, base, lead = batch_loss(model, batch, pos_weight, rollout_steps,
                                              lead_weight=lead_weight, return_parts=True,
                                              **burn_kw)
            else:
                loss = batch_loss(model, batch, pos_weight, rollout_steps, **burn_kw)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite world-model loss; inspect data/normalization.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            if lead_steps is not None:
                base_losses.append(base.item())
                lead_losses.append(lead.item())
        model.eval()
        with torch.inference_mode():
            if lead_steps is not None:
                val_parts = [batch_loss(model, {k: v.to(device) for k, v in batch.items()}, pos_weight, rollout_steps,
                                         lead_weight=lead_weight, return_parts=True,
                                         **burn_kw) for batch in val_loader]
                val_losses = [total_loss.item() for total_loss, _, _ in val_parts]
                val_base_losses = [base_loss.item() for _, base_loss, _ in val_parts]
                val_lead_losses = [lead_loss.item() for _, _, lead_loss in val_parts]
                val_source_losses = ([float(np.mean([batch_loss(model, {k: v.to(device) for k, v in batch.items()},
                                                  pos_weight, rollout_steps,
                                                  lead_weight=lead_weight, return_parts=True,
                                                  **burn_kw)[0].item()
                                                  for batch in loader]))
                                      for loader in val_source_loaders] if val_source_loaders else None)
            else:
                val_losses = [batch_loss(model, {k: v.to(device) for k, v in batch.items()}, pos_weight, rollout_steps,
                                         **burn_kw).item()
                              for batch in val_loader]
                val_source_losses = ([float(np.mean([batch_loss(model, {k: v.to(device) for k, v in batch.items()},
                                              pos_weight, rollout_steps, **burn_kw).item() for batch in loader]))
                                      for loader in val_source_loaders] if val_source_loaders else None)
        if lead_steps is not None:
            row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_loss": float(np.mean(val_losses)),
                   "train_base_loss": float(np.mean(base_losses)), "train_lead_loss": float(np.mean(lead_losses)),
                   "val_base_loss": float(np.mean(val_base_losses)), "val_lead_loss": float(np.mean(val_lead_losses))}
        else:
            row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_loss": float(np.mean(val_losses))}
        if val_source_losses is not None:
            row["val_loss_by_source"] = {source["directory"]: loss for source, loss in zip(val_records, val_source_losses)}
        history.append(row)
        print(json.dumps(row), flush=True)
        if row["val_loss"] < best:
            best = row["val_loss"]
            best_row = row
            stale = 0
            checkpoint = {"model": model.state_dict(), "epoch": epoch + 1, "val_loss": best,
                          "env_config": env_configs[0], "train_transitions": total,
                          "train_layout_ids": sorted({layout for source in sources for layout in source["train_layout_ids"]}),
                          "val_layout_ids": sorted({layout for source in val_records for layout in source["val_layout_ids"]}),
                          "seed": seed, "architecture": architecture, "schema_version": 2, "data_sources": sources}
            if architecture == "transformer":
                checkpoint["model_config"] = dict(model.model_config)
            if lead_steps is not None:
                checkpoint["lead_steps"] = int(lead_steps)
            if rollout_burn is not None:
                checkpoint["rollout_burn"] = int(rollout_burn)
            if val_sources is not None:
                checkpoint["val_sources"] = val_sources
            torch.save(checkpoint, output / "world.pt")
        else:
            stale += 1
            if patience is not None and stale >= patience:
                break
    result = {"history": history, "seconds": time.perf_counter() - started, "train_transitions": total,
              "validation_transitions": sum(len(ep["actions"]) for ep in validation),
              "collision_positive_transitions": int(positives), "positive_weight": float(pos_weight),
              "seed": seed, "sequence_length": length, "rollout_training_steps": rollout_steps,
              "architecture": architecture,
              "model_config": dict(model.model_config) if architecture == "transformer" else None,
              "parameters": int(sum(p.numel() for p in model.parameters())),
              "best_val_loss": best, "rollout_burn": rollout_burn,
              "data_sources": [{key: value for key, value in source.items()
                                if key not in ("train_layout_ids", "val_layout_ids")} for source in sources]}
    if lead_steps is not None:
        result["lead_steps"] = int(lead_steps)
        result["lead_positive_transitions"] = int(lead_positives)
        result["lead_positive_weight"] = float(lead_weight)
        result["best_val_base_loss"] = best_row["val_base_loss"]
        result["best_val_lead_loss"] = best_row["val_lead_loss"]
    if patience is not None:
        result["patience"] = int(patience)
        result["best_epoch"] = int(best_row["epoch"])
        result["stopped_epoch"] = len(history)
    if val_sources is not None:
        result["val_sources"] = [{key: value for key, value in source.items() if key != "val_layout_ids"}
                                 for source in val_sources]
    save_json(output / "training.json", result)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/dreamnav-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([x["train_loss"] for x in history], label="Train")
    ax.plot([x["val_loss"] for x in history], label="Validation")
    ax.set(xlabel="Epoch (zero-indexed)", ylabel="Weighted prediction loss", title="GRU world model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "loss.png", dpi=150)
    plt.close(fig)
    return result


def ppo_training_env(config, seed, n_envs):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv
    from .env import DreamNavEnv

    class TrainingLayouts(DreamNavEnv):
        def __init__(self, index):
            super().__init__(config)
            self.layout_rng = np.random.default_rng(seed * 1000 + index)

        def reset(self, *, seed=None, options=None):
            return super().reset(seed=layout_seed("train", int(self.layout_rng.integers(1_000_000))), options=options)

    return DummyVecEnv([lambda index=i: Monitor(TrainingLayouts(index)) for i in range(n_envs)])


def ppo_policy_kwargs():
    return {"net_arch": {"pi": [256, 256], "vf": [256, 256]}}


def train_ppo(config, output, transitions=200_000, seed=0, n_envs=4):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize

    if transitions < 1 or n_envs < 1:
        raise ValueError("transitions and n_envs must be positive")
    seed_everything(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    env = VecNormalize(ppo_training_env(config, seed, n_envs), norm_obs=True, norm_reward=False, clip_obs=10.)
    n_steps = max(32, min(1024, transitions // n_envs))
    model = PPO("MlpPolicy", env, policy_kwargs=ppo_policy_kwargs(),
                n_steps=n_steps, batch_size=min(64, n_steps * n_envs), learning_rate=3e-4,
                seed=seed, device="cpu", verbose=1)
    started = time.perf_counter()
    try:
        model.learn(total_timesteps=transitions)
        model.save(output / "ppo")
        env.save(output / "vecnormalize.pkl")
        result = {"env_config": config_dict(config), "seed": seed, "requested_transitions": transitions,
                  "train_transitions": model.num_timesteps, "seconds": time.perf_counter() - started,
                  "n_envs": n_envs, "layout_split": "train"}
        save_json(output / "training.json", result)
        return result
    finally:
        env.close()
