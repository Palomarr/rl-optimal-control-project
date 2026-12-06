# Task: phase 12r Part 2 T9 — create `dreamnav/supermimic/policy_learner.py`

Create exactly ONE new file: `dreamnav/supermimic/policy_learner.py`.
Do not create, edit or delete any other file. Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`,
`.claude/`, or any existing file under `dreamnav/`. Do not run pytest; do not install anything. Use LF line endings.

The red test file is `tests/test_sm_policy_learner.py` (17 tests), already in the tree; do not edit it. It must
pass; the reviewer runs it.

**HOW TO WORK.** Transcribe the code below exactly, character for character. Do not explore the repo, do not
"improve", rename, reorder or simplify anything, do not add imports. Keep your thinking before the first
write under ~1000 tokens.
1. Your FIRST tool call is the `write` that creates `dreamnav/supermimic/policy_learner.py` with the FILE below.
2. Then run `python3 -c "import ast; ast.parse(open('dreamnav/supermimic/policy_learner.py').read())"`,
   fix only a syntax error if one is reported, and stop.

## Rules the code already follows (do not break them)
- `gae_returns` unsqueezes `rewards` and `dones` to `[H, B, 1]` first; the reward is NOT multiplied by `nd`;
  after each step `nv = values[t]`.
- In the rollout the reward is added with the survival BEFORE this step's termination probability, then the
  survival is updated. The stored critic observation is the one from BEFORE the step (`obs`, not `nxt`), detached.
- The bootstrap value is clamped from above only (`clamp(max=V_MAX)`), its input is NOT detached, and it is
  squeezed to `[B]`. It is discounted by `gamma ** horizon`.
- The actor step comes first: `optimize_step(..., max_norm=1.0, clip_value=0.1)` on `(-ret).mean()`, with the
  dynamics and the critic frozen (`requires_grad_(False)`) before the rollout and unfrozen right after the step.
- The critic targets are computed once under `torch.no_grad()` (exactly two critic calls), values are not clamped,
  the returns are clamped from above. One permutation from `self.generator`, drawn once; 5 epochs x 4 batches;
  the critic `optimize_step` has `max_norm=1.0` and no `clip_value`.
- `update` returns Python floats.

## FILE: `dreamnav/supermimic/policy_learner.py`

```python
"""Policy learner for the SuperMimic reproduction (phase 12r Part 2 T9)."""

import torch

from dreamnav.supermimic.optim import build_optimizers, optimize_step

V_MAX = 560.0


def gae_returns(values, last_value, rewards, dones, gamma=0.99, lam=0.95):
    """values [H, B, 1], last_value [B, 1], rewards [H, B], dones [H, B] (termination probabilities) -> [H, B, 1]."""
    rewards = rewards.unsqueeze(-1)
    dones = dones.unsqueeze(-1)
    returns = torch.zeros_like(values)
    adv = torch.zeros_like(last_value)
    nv = last_value
    for t in reversed(range(values.shape[0])):
        nd = 1.0 - dones[t]
        delta = rewards[t] + nd * gamma * nv - values[t]
        adv = delta + nd * gamma * lam * adv
        returns[t] = adv + values[t]
        nv = values[t]
    assert returns.shape == values.shape
    return returns


class PolicyLearner:
    """Actor step by backpropagation through an imagined rollout, then a critic fit on the same rollout."""

    def __init__(self, actor, critic, env, dynamics, horizon=32, gamma=0.99, lam=0.95, lr=2e-4, device="cpu",
                 seed=0, compile: bool = False):
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.env = env
        self.dynamics = dynamics
        self.horizon, self.gamma, self.lam = horizon, gamma, lam
        self.device = torch.device(device)
        self.actor_optimizers = build_optimizers([self.actor], lr, betas=(0.9, 0.95), device=device)
        self.critic_optimizers = build_optimizers([self.critic], lr, device=device)
        self.generator = torch.Generator().manual_seed(seed)
        self.act = torch.compile(self.actor) if compile else self.actor
        self.value = torch.compile(self.critic) if compile else self.critic

    def update(self, start, history=None, pad=None):
        """One actor step and 20 critic steps; returns the logged scalars as floats."""
        cuda = self.device.type == "cuda"
        self.actor.train()
        self.dynamics.eval()
        self.dynamics.requires_grad_(False)
        self.critic.requires_grad_(False)
        obs = self.env.reset(start, history, pad)
        ret, survival, rollout = 0.0, 1.0, []
        for t in range(self.horizon):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                action = self.act(obs["policy"], obs["goal"]).float()
            nxt, reward, prob = self.env.step(action)
            rollout.append((obs["critic"].detach(), reward.detach(), prob.detach()))
            ret = ret + self.gamma ** t * survival * reward
            survival = survival * (1.0 - prob)
            obs = nxt
        value = self.value(obs["critic"]).clamp(max=V_MAX).squeeze(-1)
        ret = ret + self.gamma ** self.horizon * value * survival
        loss = (-ret).mean()
        norm = optimize_step(self.actor_optimizers, loss, self.actor.parameters(), max_norm=1.0, clip_value=0.1)
        self.dynamics.requires_grad_(True)
        self.critic.requires_grad_(True)
        with torch.no_grad():
            x = torch.stack([row[0] for row in rollout])
            values = self.value(x)
            last_value = self.value(obs["critic"].detach())
            rewards = torch.stack([row[1] for row in rollout])
            dones = torch.stack([row[2] for row in rollout])
            returns = gae_returns(values, last_value, rewards, dones, self.gamma, self.lam).clamp(max=V_MAX)
        x = x.flatten(0, 1)
        returns = returns.flatten(0, 1)
        perm = torch.randperm(x.shape[0] // 4 * 4, generator=self.generator).to(x.device)
        losses = []
        for _ in range(5):
            for idx in perm.view(4, -1):
                value_loss = ((returns[idx] - self.value(x[idx])) ** 2).mean()
                optimize_step(self.critic_optimizers, value_loss, self.critic.parameters(), max_norm=1.0)
                losses.append(value_loss.detach())
        return {"Policy/return": ret.mean().item(), "Policy/grad_norm": float(norm),
                "Policy/value_loss": torch.stack(losses).mean().item(), "Policy/term_prob": dones.mean().item()}
```
