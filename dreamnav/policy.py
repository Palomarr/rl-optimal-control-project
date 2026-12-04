"""Phase 12: a deterministic MLP policy (and critic) trained in the world model, with frozen obs normalisation."""

import torch
from torch import nn


class PolicyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(44, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 4), nn.Tanh())

    def forward(self, x):
        return self.net(x)


class CriticMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(44, 256), nn.Tanh(), nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def normalize(obs, mean, std, clip=10.0):
    return ((obs - mean) / std).clamp(-clip, clip)


def save_policy(path, policy, mean, std, clip=10.0):
    torch.save({"policy": policy.state_dict(),
                "mean": torch.as_tensor(mean, dtype=torch.float32).detach().cpu().clone(),
                "std": torch.as_tensor(std, dtype=torch.float32).detach().cpu().clone(),
                "clip": float(clip)}, path)


def load_policy(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    policy = PolicyMLP().to(device)
    policy.load_state_dict(data["policy"])
    policy.eval()
    mean = torch.as_tensor(data["mean"], dtype=torch.float32, device=device)
    std = torch.as_tensor(data["std"], dtype=torch.float32, device=device)
    return policy, mean, std, float(data["clip"])
