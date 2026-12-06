"""Networks for the SuperMimic reproduction (phase 12r Part 2 T5)."""

import torch
from torch import nn

from dreamnav.supermimic.normalization import EmpiricalNormalization
from dreamnav.supermimic.rep import PRED, REP, apply_prediction

ACTION_SCALE = (0.8, 0.8, 0.4, 0.6)


def build_mlp(inp, hidden, out):
    """[Linear, LayerNorm, GELU] per hidden width, then Linear; default init."""
    layers, width = [], inp
    for h in hidden:
        layers += [nn.Linear(width, h), nn.LayerNorm(h), nn.GELU()]
        width = h
    layers.append(nn.Linear(width, out))
    return nn.Sequential(*layers)


class Dynamics(nn.Module):
    """S-mlp world model: (rep, raw action, aux) -> (next_aux, next_rep, None)."""

    def __init__(self, hidden=(2048, 2048, 2048)):
        super().__init__()
        self.state_norm = EmpiricalNormalization(REP)
        self.action_norm = EmpiricalNormalization(4)
        self.register_buffer("action_scale", torch.tensor(ACTION_SCALE))
        self.mlp = build_mlp(REP + 4, hidden, PRED)

    def forward(self, rep, action, aux, hidden=None):
        x = torch.cat([self.state_norm(rep), self.action_norm(action * self.action_scale)], dim=-1)
        with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
            pred = self.mlp(x).float()
        return (*apply_prediction(aux, rep, pred, action[..., 3].clamp(-1, 1)), None)


class GruDynamics(nn.Module):
    """S-gru world model: (rep, raw action, aux, hidden [1, B, 128] or None) -> (next_aux, next_rep, hidden)."""

    def __init__(self):
        super().__init__()
        self.state_norm = EmpiricalNormalization(REP)
        self.action_norm = EmpiricalNormalization(4)
        self.register_buffer("action_scale", torch.tensor(ACTION_SCALE))
        self.encoder = nn.Sequential(nn.Linear(REP, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU())
        self.gru = nn.GRU(64 + 4, 128, batch_first=True)
        self.head = nn.Linear(128, PRED)

    def forward(self, rep, action, aux, hidden=None):
        a = self.action_norm(action * self.action_scale)
        with torch.autocast("cuda", torch.bfloat16, enabled=rep.is_cuda):
            e = self.encoder(self.state_norm(rep))
            y, h = self.gru(torch.cat([e, a], dim=-1)[:, None], hidden)
            pred = self.head(y[:, 0]).float()
        return (*apply_prediction(aux, rep, pred, action[..., 3].clamp(-1, 1)), h)


class MultiEncoderAE(nn.Module):
    """Actor: decoder(cat[tanh(encoder(goal)), obs]) -> raw action (no squash)."""

    def __init__(self, obs_dim=44, goal_dim=3, action_dim=4, hidden=(2048, 1024, 512, 256), latent=32):
        super().__init__()
        self.obs_norm = EmpiricalNormalization(obs_dim)
        self.goal_norm = EmpiricalNormalization(goal_dim)
        self.encoder = build_mlp(goal_dim, hidden, latent)
        self.decoder = build_mlp(latent + obs_dim, hidden, action_dim)

    def forward(self, obs, goal):
        z = torch.tanh(self.encoder(self.goal_norm(goal)))
        return self.decoder(torch.cat([z, self.obs_norm(obs)], dim=-1))


def build_critic(hidden=(256, 128)):
    """Input 53 = rep 15 + body-frame subgoal 3 + lidar 32 + goal-index one-hot 3 (E14)."""
    return build_mlp(53, hidden, 1)
