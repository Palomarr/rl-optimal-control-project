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
        batch, length, width = x.shape
        h = self.norm1(x)

        def split(t):
            return t.view(batch, length, self.heads, width // self.heads).transpose(1, 2)

        q, k, v = split(self.query(h)), split(self.key(h)), split(self.value(h))
        scores = q @ k.transpose(-1, -2) / math.sqrt(width // self.heads)
        future = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), 1)
        mixed = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1) @ v
        x = x + self.out(mixed.transpose(1, 2).reshape(batch, length, width))
        return x + self.ff2(torch.nn.functional.silu(self.ff1(self.norm2(x))))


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
            raise NotImplementedError("T2c")
        encoded = self.encoder((observations - self.mean) / self.std)
        length = observations.shape[1]
        x = self.token_proj(torch.cat([encoded, actions], dim=-1))
        x = x + self.position(torch.arange(length, device=x.device))
        for block in self.blocks:
            x = block(x)
        features = self.norm(x)
        prediction = observations + self.delta(features) * self.std
        # Keep Euler angles in [-pi, pi].
        angles = torch.atan2(torch.sin(prediction[..., 35:38]), torch.cos(prediction[..., 35:38]))
        prediction = torch.cat([prediction[..., :35], angles, prediction[..., 38:]], dim=-1)
        collision = self.collision(features).squeeze(-1)
        if return_lead:
            return prediction, collision, None, self.lead(features).squeeze(-1)
        return prediction, collision, None

    def step(self, observation, action, hidden=None, return_lead=False):
        raise NotImplementedError("T2b")

    def expand_hidden(self, hidden, n, steps):
        raise NotImplementedError("T2c")


def prediction_difference(prediction, target):
    error = prediction - target
    angle = torch.atan2(torch.sin(error[..., 35:38]), torch.cos(error[..., 35:38]))
    return torch.cat([error[..., :35], angle, error[..., 38:]], dim=-1)


def load_world_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = GRUWorldModel(lead_steps=checkpoint.get("lead_steps")).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def collision_probability(logits, a=1.0, b=0.0):
    return torch.sigmoid(a * logits + b)


def checkpoint_calibration(checkpoint, uncalibrated=False):
    if uncalibrated:
        return 1.0, 0.0, None
    return float(checkpoint.get("collision_a", 1.0)), float(checkpoint.get("collision_b", 0.0)), checkpoint.get("risk_threshold")
