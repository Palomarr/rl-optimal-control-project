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
