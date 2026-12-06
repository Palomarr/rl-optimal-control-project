"""Optimisers for the SuperMimic reproduction (phase 12r Part 2 T5)."""

import torch
from torch import nn


def build_optimizers(modules, lr=2e-4, betas=(0.9, 0.999), device="cpu"):
    """[Adam] or [Adam, Muon]: Muon takes the middle Linear weights of every nn.Sequential, Adam the rest."""
    modules = list(modules)
    hidden = []
    for m in modules:
        for seq in m.modules():
            if isinstance(seq, nn.Sequential):
                hidden += [c.weight for c in seq if isinstance(c, nn.Linear)][1:-1]
    taken = {id(p) for p in hidden}
    rest = [p for m in modules for p in m.parameters() if p.requires_grad and id(p) not in taken]
    extra = {"fused": True, "capturable": True} if torch.device(device).type == "cuda" else {}
    adam = torch.optim.Adam(rest, lr=lr, betas=betas, **extra)
    if not hidden:
        return [adam]
    muon = torch.optim.Muon(hidden, lr=lr, weight_decay=0.1, momentum=0.95, nesterov=True,
                            adjust_lr_fn="match_rms_adamw")
    return [adam, muon]


def optimize_step(optimizers, loss, params, max_norm=1.0, clip_value=0.0):
    """One update of every optimiser; returns the gradient norm before clipping."""
    params = list(params)
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
    if clip_value > 0:
        torch.nn.utils.clip_grad_value_(params, clip_value)
    for opt in optimizers:
        opt.step()
    return norm
