# Task: phase 12r Part 2 T5 — create `dreamnav/supermimic/nets.py` and `dreamnav/supermimic/optim.py`

Create exactly TWO new files: `dreamnav/supermimic/nets.py` and `dreamnav/supermimic/optim.py`.
Do not create, edit or delete any other file. Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`,
`.claude/`, or any existing file under `dreamnav/`. Do not run pytest; do not install anything. Use LF line endings.

The red test files are `tests/test_sm_nets.py` (9 tests) and `tests/test_sm_optim.py` (4 tests), already in the
tree; do not edit them. They must pass (13 tests); the reviewer runs them.

**HOW TO WORK.** Transcribe the code below exactly, character for character. Do not explore the repo, do not
"improve", rename, reorder or simplify anything, do not add imports. Keep your thinking before the first
write under ~1000 tokens.
1. Your FIRST tool call is the `write` that creates `dreamnav/supermimic/nets.py` with FILE 1 below.
2. Your SECOND tool call is the `write` that creates `dreamnav/supermimic/optim.py` with FILE 2 below.
3. Then run
   `python3 -c "import ast; [ast.parse(open('dreamnav/supermimic/' + f).read()) for f in ('nets.py', 'optim.py')]"`,
   fix only a syntax error if one is reported, and stop.

## Rules the code already follows (do not break them)
- `build_mlp` is `[Linear, LayerNorm, GELU]` per hidden width, then one last `Linear`. No custom weight init.
- `Dynamics.forward` and `GruDynamics.forward` take the RAW action. The network input is
  `action * action_scale` (NOT clamped). Only `action[..., 3].clamp(-1, 1)` is clamped, and only as the last
  argument of `apply_prediction`.
- Both dynamics classes return `(next_aux, next_rep, hidden)` in that order; `Dynamics` returns `None` as hidden.
- `MultiEncoderAE.forward`: `tanh` is applied to the encoder output only. The decoder output (the action) is
  returned raw, with no `tanh` and no clamp.
- `build_optimizers`: the Muon list holds the weights of the Linear layers of every `nn.Sequential`, except
  its first and its last Linear (`[1:-1]`). Everything else goes to `torch.optim.Adam` (not AdamW).
- `optimize_step`: `params = list(params)` is the first line. The norm clip runs before the value clip.

## FILE 1: `dreamnav/supermimic/nets.py` (exactly this, the whole file)
```python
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
```

## FILE 2: `dreamnav/supermimic/optim.py` (exactly this, the whole file)
```python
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
```
