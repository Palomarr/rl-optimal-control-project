import math

import numpy as np
import torch
from torch import nn


class GRUWorldModel(nn.Module):
    def __init__(self, mean=None, std=None, lead_steps=None):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(np.zeros(44) if mean is None else mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(np.ones(44) if std is None else std, dtype=torch.float32))
        self.encoder = nn.Sequential(nn.Linear(44, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU())
        self.gru = nn.GRU(68, 128, batch_first=True)
        self.delta = nn.Linear(128, 44)
        self.collision = nn.Linear(128, 1)
        nn.init.normal_(self.delta.weight, std=.001)
        nn.init.zeros_(self.delta.bias)
        nn.init.constant_(self.collision.bias, -3.)
        self.lead_steps = lead_steps
        if lead_steps is not None:
            self.lead = nn.Linear(128, 1)
            nn.init.constant_(self.lead.bias, -3.)

    def forward(self, observations, actions, hidden=None, return_lead=False):
        if return_lead and self.lead_steps is None:
            raise ValueError("This model has no lead head; build it with lead_steps to enable one.")
        encoded = self.encoder((observations - self.mean) / self.std)
        features, hidden = self.gru(torch.cat([encoded, actions], dim=-1), hidden)
        prediction = observations + self.delta(features) * self.std
        # Keep Euler angles in [-pi, pi].
        angles = torch.atan2(torch.sin(prediction[..., 35:38]), torch.cos(prediction[..., 35:38]))
        prediction = torch.cat([prediction[..., :35], angles, prediction[..., 38:]], dim=-1)
        collision = self.collision(features).squeeze(-1)
        if return_lead:
            return prediction, collision, hidden, self.lead(features).squeeze(-1)
        return prediction, collision, hidden

    def step(self, observation, action, hidden=None, return_lead=False):
        outputs = self(observation[:, None], action[:, None], hidden, return_lead)
        if return_lead:
            prediction, collision, hidden, lead = outputs
            return prediction[:, 0], collision[:, 0], hidden, lead[:, 0]
        prediction, collision, hidden = outputs
        return prediction[:, 0], collision[:, 0], hidden

    def expand_hidden(self, hidden, n, steps):
        """State for n parallel rollouts. steps is ignored."""
        return None if hidden is None else hidden.expand(-1, n, -1).contiguous()


class TransformerBlock(nn.Module):
    def __init__(self, d_model, heads, feedforward):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d_model)
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, feedforward)
        self.ff2 = nn.Linear(feedforward, d_model)

    def forward(self, x):
        return self.forward_with_cache(x)[0]

    def _split_qkv(self, h):
        batch, length, width = h.shape

        def split(t):
            return t.view(batch, length, self.heads, width // self.heads).transpose(1, 2)

        return split(self.query(h)), split(self.key(h)), split(self.value(h)), width

    def forward_with_cache(self, x):
        """One causal pass over every position; returns (x, keys, values) with keys/values head-split."""
        batch, length, width = x.shape
        h = self.norm1(x)
        q, k, v, width = self._split_qkv(h)
        scores = q @ k.transpose(-1, -2) / math.sqrt(width // self.heads)
        future = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), 1)
        mixed = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1) @ v
        x = x + self.out(mixed.transpose(1, 2).reshape(batch, length, width))
        x = x + self.ff2(torch.nn.functional.silu(self.ff1(self.norm2(x))))
        return x, k, v

    def step_cached(self, x_new, cached_keys, cached_values):
        """Compute one new position [B, 1, d_model] against cached head-split keys/values; returns (x_new, keys, values)."""
        h = self.norm1(x_new)
        q, k, v, width = self._split_qkv(h)
        keys = k if cached_keys is None else torch.cat([cached_keys, k], dim=2)
        values = v if cached_values is None else torch.cat([cached_values, v], dim=2)
        scores = q @ keys.transpose(-1, -2) / math.sqrt(width // self.heads)
        mixed = torch.softmax(scores, dim=-1) @ values
        x_new = x_new + self.out(mixed.transpose(1, 2).reshape(x_new.shape[0], 1, width))
        x_new = x_new + self.ff2(torch.nn.functional.silu(self.ff1(self.norm2(x_new))))
        return x_new, keys, values


class TransformerWorldModel(nn.Module):
    def __init__(self, mean=None, std=None, lead_steps=None, d_model=64, layers=2, heads=4,
                 feedforward=128, context=32):
        super().__init__()
        if d_model % heads != 0:
            raise ValueError(f"d_model must be divisible by heads: {d_model} % {heads} != 0")
        if context < 2:
            raise ValueError(f"context must be at least 2, got {context}")
        self.register_buffer("mean", torch.as_tensor(np.zeros(44) if mean is None else mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(np.ones(44) if std is None else std, dtype=torch.float32))
        self.encoder = nn.Sequential(nn.Linear(44, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU())
        self.token_proj = nn.Linear(68, d_model)
        self.position = nn.Embedding(context, d_model)
        self.blocks = nn.ModuleList(TransformerBlock(d_model, heads, feedforward) for _ in range(layers))
        self.norm = nn.LayerNorm(d_model)
        self.delta = nn.Linear(d_model, 44)
        self.collision = nn.Linear(d_model, 1)
        nn.init.normal_(self.delta.weight, std=.001)
        nn.init.zeros_(self.delta.bias)
        nn.init.constant_(self.collision.bias, -3.)
        self.lead_steps = lead_steps
        if lead_steps is not None:
            self.lead = nn.Linear(d_model, 1)
            nn.init.constant_(self.lead.bias, -3.)
        self.context = context
        self.model_config = {"d_model": d_model, "layers": layers, "heads": heads,
                             "feedforward": feedforward, "context": context}

    def forward(self, observations, actions, hidden=None, return_lead=False):
        if return_lead and self.lead_steps is None:
            raise ValueError("This model has no lead head; build it with lead_steps to enable one.")
        if hidden is not None or observations.shape[1] > self.context:
            length = observations.shape[1]
            predictions, collisions, leads = [], [], []
            for t in range(length):
                if return_lead:
                    prediction, collision, hidden, lead = self.step(
                        observations[:, t], actions[:, t], hidden, return_lead)
                    leads.append(lead)
                else:
                    prediction, collision, hidden = self.step(
                        observations[:, t], actions[:, t], hidden, return_lead)
                predictions.append(prediction)
                collisions.append(collision)
            prediction = torch.stack(predictions, dim=1)
            collision = torch.stack(collisions, dim=1)
            if return_lead:
                return prediction, collision, hidden, torch.stack(leads, dim=1)
            return prediction, collision, hidden
        encoded = self.encoder((observations - self.mean) / self.std)
        length = observations.shape[1]
        tokens = self.token_proj(torch.cat([encoded, actions], dim=-1))
        x = tokens + self.position(torch.arange(length, device=tokens.device))
        caches = []
        for block in self.blocks:
            x, keys, values = block.forward_with_cache(x)
            caches.append((keys, values))
        features = self.norm(x)
        prediction, collision = self._decode(observations, features)
        hidden = (tokens, caches)
        if return_lead:
            return prediction, collision, hidden, self.lead(features).squeeze(-1)
        return prediction, collision, hidden

    def _decode(self, observations, features):
        prediction = observations + self.delta(features) * self.std
        # Keep Euler angles in [-pi, pi].
        angles = torch.atan2(torch.sin(prediction[..., 35:38]), torch.cos(prediction[..., 35:38]))
        prediction = torch.cat([prediction[..., :35], angles, prediction[..., 38:]], dim=-1)
        return prediction, self.collision(features).squeeze(-1)

    def step(self, observation, action, hidden=None, return_lead=False):
        if return_lead and self.lead_steps is None:
            raise ValueError("This model has no lead head; build it with lead_steps to enable one.")
        encoded = self.encoder((observation - self.mean) / self.std)
        new_token = self.token_proj(torch.cat([encoded, action], dim=-1))
        if hidden is None:
            tokens, caches, length = new_token[:, None], [None] * len(self.blocks), 0
        else:
            tokens, caches = hidden
            length = tokens.shape[1]
        if length < self.context:
            x = new_token[:, None] + self.position(torch.tensor([length], device=new_token.device))
            new_caches = []
            for block, cached in zip(self.blocks, caches):
                keys, values = (None, None) if cached is None else cached
                x, keys, values = block.step_cached(x, keys, values)
                new_caches.append((keys, values))
            new_tokens = torch.cat([tokens, new_token[:, None]], dim=1) if length else new_token[:, None]
        else:
            new_tokens = torch.cat([tokens[:, 1:], new_token[:, None]], dim=1)
            x = new_tokens + self.position(torch.arange(self.context, device=new_tokens.device))
            new_caches = []
            for block in self.blocks:
                x, keys, values = block.forward_with_cache(x)
                new_caches.append((keys, values))
        features = self.norm(x)[:, -1]
        prediction, collision = self._decode(observation, features)
        hidden = (new_tokens, new_caches)
        if return_lead:
            return prediction, collision, hidden, self.lead(features).squeeze(-1)
        return prediction, collision, hidden

    def expand_hidden(self, hidden, n, steps):
        if steps >= self.context:
            raise ValueError(f"steps ({steps}) must be smaller than the context ({self.context})")
        if hidden is None:
            return None
        tokens, caches = hidden
        keep = self.context - steps
        if tokens.shape[1] > keep:
            tokens = tokens[:, -keep:]
            x = tokens + self.position(torch.arange(keep, device=tokens.device))
            caches = []
            for block in self.blocks:
                x, keys, values = block.forward_with_cache(x)
                caches.append((keys, values))
        new_tokens = tokens.expand(n, *tokens.shape[1:]).contiguous()
        new_caches = [(keys.expand(n, *keys.shape[1:]).contiguous(),
                       values.expand(n, *values.shape[1:]).contiguous())
                      for keys, values in caches]
        return new_tokens, new_caches


def prediction_difference(prediction, target):
    error = prediction - target
    angle = torch.atan2(torch.sin(error[..., 35:38]), torch.cos(error[..., 35:38]))
    return torch.cat([error[..., :35], angle, error[..., 38:]], dim=-1)


def load_world_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    architecture = checkpoint.get("architecture", "gru")
    if architecture == "gru":
        model = GRUWorldModel(lead_steps=checkpoint.get("lead_steps")).to(device)
    elif architecture == "transformer":
        if not checkpoint.get("model_config"):
            raise ValueError("transformer checkpoint has no model_config")
        model = TransformerWorldModel(lead_steps=checkpoint.get("lead_steps"), **checkpoint["model_config"]).to(device)
    else:
        raise ValueError(f"unknown architecture: {architecture!r}")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def collision_probability(logits, a=1.0, b=0.0):
    return torch.sigmoid(a * logits + b)


def checkpoint_calibration(checkpoint, uncalibrated=False):
    if uncalibrated:
        return 1.0, 0.0, None
    return float(checkpoint.get("collision_a", 1.0)), float(checkpoint.get("collision_b", 0.0)), checkpoint.get("risk_threshold")
