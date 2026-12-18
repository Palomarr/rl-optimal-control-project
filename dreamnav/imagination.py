"""Online GRU distillation and policy gradients through short imagined flights."""

from time import perf_counter

import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnvWrapper

from .model import GRUWorldModel
from .train import batch_loss


class FlightReplay:
    """Keep aligned, raw transitions from parallel simulator streams."""

    def __init__(self, n_envs, capacity=32_768, seed=0):
        self.capacity = max(1, capacity // n_envs)
        self.rng = np.random.default_rng(seed)
        self.n_envs = n_envs
        self.ticks = 0
        shape = (self.capacity, n_envs)
        self.data = {
            "observations": np.empty((*shape, 44), dtype=np.float32),
            "actions": np.empty((*shape, 4), dtype=np.float32),
            "next_observations": np.empty((*shape, 44), dtype=np.float32),
            "collisions": np.empty(shape, dtype=np.float32),
            "sensor_validity": np.empty((*shape, 32), dtype=np.float32),
        }
        self.boundaries = np.empty(shape, dtype=bool)

    def append(self, observations, actions, infos, dones):
        index = self.ticks % self.capacity
        self.data["observations"][index] = observations
        self.data["actions"][index] = actions
        for field, key in [("next_observations", "model_next_observation"),
                           ("collisions", "collision"), ("sensor_validity", "sensor_validity")]:
            self.data[field][index] = [info[key] for info in infos]
        self.boundaries[index] = dones | np.array([info["goal_changed"] for info in infos])
        self.ticks += 1

    def sample(self, batch_size, length, device, recent=None):
        available = min(self.ticks, self.capacity, recent or self.capacity)
        if length < 1 or available < length:
            raise ValueError("Replay has too few transitions for the requested sequence length.")
        starts = self.rng.integers(self.ticks - available, self.ticks - length + 1, size=batch_size)
        envs = self.rng.integers(self.n_envs, size=(batch_size, 1))
        indices = (starts[:, None] + np.arange(length)) % self.capacity
        batch = {key: torch.as_tensor(values[indices, envs], device=device) for key, values in self.data.items()}
        # Keep the transition ending a segment. Mask the following episode or waypoint.
        valid = np.ones((batch_size, length), dtype=bool)
        valid[:, 1:] = np.logical_and.accumulate(~self.boundaries[indices[:, :-1], envs], axis=1)
        batch["mask"] = torch.as_tensor(valid, dtype=torch.float32, device=device)
        return batch


class SimulatorRollouts(VecEnvWrapper):
    def __init__(self, env, replay=None):
        super().__init__(env)
        self.replay = replay
        self.seconds = 0.0

    def reset(self):
        started = perf_counter()
        self.observations = self.venv.reset()
        self.seconds += perf_counter() - started
        return self.observations

    def step_async(self, actions):
        self.actions = actions
        self.venv.step_async(actions)

    def step_wait(self):
        started = perf_counter()
        observations, rewards, dones, infos = self.venv.step_wait()
        self.seconds += perf_counter() - started
        if self.replay is not None:
            self.replay.append(self.observations, self.actions, infos, dones)
        self.observations = observations
        return observations, rewards, dones, infos


def imagined_return(world, policy, current, hidden, previous, normalizer, config, horizon, positive_weight):
    """Score a single waypoint segment with a differentiable expected return."""
    stats = normalizer.obs_rms
    mean = current.new_tensor(stats.mean)
    std = current.new_tensor(np.sqrt(stats.var + normalizer.epsilon))
    survival = torch.ones(len(current), device=current.device)
    returns = torch.zeros_like(survival)
    for step in range(horizon):
        normalized = ((current - mean) / std).clamp(-normalizer.clip_obs, normalizer.clip_obs)
        action = policy.get_distribution(normalized).distribution.mean.clamp(-1, 1)
        prediction, logits, hidden = world.step(current, action, hidden)
        # Undo the positive-class odds multiplier before using the sigmoid in the reward.
        risk = torch.sigmoid(logits - positive_weight.log())
        distance = prediction[:, 41:44].norm(dim=-1)
        progress = current[:, 41:44].norm(dim=-1) - distance
        clearance = (config.clearance_distance - prediction[:, :32].amin(-1)).clamp_min(0)
        smoothness = (action - previous).square().sum(-1)
        # A soft arrival indicator supplies a gradient near the waypoint radius.
        arrival = torch.sigmoid((config.goal_radius - distance) / .05)
        reward = (config.progress_weight * progress - config.collision_weight * risk
                  - config.smoothness_weight * smoothness - config.clearance_weight * clearance
                  - config.time_cost + config.goal_bonus * (1 - risk) * arrival)
        returns = returns + .99 ** step * survival * reward
        survival = survival * (1 - risk) * (1 - arrival)
        current = torch.cat([prediction[:, :32].clamp(0, config.lidar_range), prediction[:, 32:]], dim=-1)
        previous = action
    return returns


class OnlineImagination:
    sequence_length = 16
    history_steps = 5
    batch_size = 64
    world_updates = 12
    actor_updates = 4
    actor_learning_rate = 1e-4
    world_learning_rate = 3e-4
    warmup_transitions = 4096
    recent_ticks = 1024
    positive_class_weight = 5.0

    def __init__(self, model, replay, config, horizon):
        self.device = model.device
        self.policy = model.policy
        self.normalizer = model.get_vec_normalize_env()
        self.replay = replay
        self.config = config
        self.horizon = horizon
        self.world = None
        self.actor_params = list(self.policy.mlp_extractor.policy_net.parameters()) + list(self.policy.action_net.parameters())
        self.actor_optimizer = torch.optim.Adam(self.actor_params, lr=self.actor_learning_rate)
        self.positive_weight = torch.tensor(self.positive_class_weight, device=self.device)
        self.model_seconds = self.actor_seconds = 0.0
        self.model_batches = self.imagined_transitions = 0
        self.last_model_loss = None

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def update(self, transitions):
        if transitions < self.warmup_transitions or self.replay.ticks < self.sequence_length:
            return
        started = perf_counter()
        if self.world is None:
            obs = self.replay.data["observations"][:min(self.replay.ticks, self.replay.capacity)].reshape(-1, 44)
            # Isolate GRU initialization from the policy's future action-sampling RNG.
            with torch.random.fork_rng(devices=[]):
                self.world = GRUWorldModel(obs.mean(0), obs.std(0).clip(.1)).to(self.device)
            self.optimizer = torch.optim.Adam(self.world.parameters(), lr=self.world_learning_rate)
        self.world.train()
        losses = []
        for _ in range(self.world_updates):
            batch = self.replay.sample(self.batch_size, self.sequence_length, self.device)
            self.optimizer.zero_grad()
            loss = batch_loss(self.world, batch, self.positive_weight, self.horizon)
            if not torch.isfinite(loss):
                raise RuntimeError("Online GRU produced a nonfinite training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.world.parameters(), 1.0)
            self.optimizer.step()
            losses.append(loss.detach())
            self.model_batches += 1
        self.last_model_loss = torch.stack(losses).mean().item()
        self._sync()
        self.model_seconds += perf_counter() - started

        started = perf_counter()
        self.world.eval().requires_grad_(False)
        try:
            for _ in range(self.actor_updates):
                self._update_actor()
        finally:
            self.world.requires_grad_(True)
        self._sync()
        self.actor_seconds += perf_counter() - started

    def _update_actor(self):
        burn = self.history_steps
        batch = self.replay.sample(self.batch_size, burn + 1, self.device, recent=self.recent_ticks)
        keep = batch["mask"][:, burn].bool()
        obs, actions = batch["observations"][keep], batch["actions"][keep]
        if len(obs) == 0:
            return
        with torch.no_grad():
            _, _, hidden = self.world(obs[:, :burn], actions[:, :burn])
        self.actor_optimizer.zero_grad()
        returns = imagined_return(self.world, self.policy, obs[:, burn], hidden, actions[:, burn - 1],
                                  self.normalizer, self.config, self.horizon, self.positive_weight)
        if not torch.isfinite(returns).all():
            raise RuntimeError("The imagined policy return became nonfinite.")
        (-returns.mean()).backward()
        torch.nn.utils.clip_grad_norm_(self.actor_params, .5, error_if_nonfinite=True)
        self.actor_optimizer.step()
        self.imagined_transitions += len(obs) * self.horizon
