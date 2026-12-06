"""Empirical (running mean/variance) normalisation for the SuperMimic reproduction (phase 12r Part 2 T1)."""

import torch


class EmpiricalNormalization(torch.nn.Module):
    """Normalise with running statistics that change only through `update` in training mode (spec W2)."""

    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    def forward(self, x):
        return (x - self.mean) / (torch.sqrt(self.var) + self.eps)

    @torch.no_grad()
    def update(self, x):
        if not self.training:
            return
        n = x.shape[0]
        self.count += n
        rate = float(n / self.count.item())
        bm = x.mean(0)
        bv = x.var(0, unbiased=False)
        delta = bm - self.mean
        self.mean += rate * delta
        self.var += rate * (bv - self.var + delta * (bm - self.mean))
