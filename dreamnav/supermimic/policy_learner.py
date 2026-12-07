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
        self.act = self.actor       # never compiled: the compiled actor fails the T13 gradient tolerance on CUDA
        self.value = torch.compile(self.critic) if compile else self.critic

    def update(self, start, history=None, pad=None):
        """One actor step and 20 critic steps; returns the logged scalars as floats."""
        cuda = self.device.type == "cuda"
        self.actor.train()
        self.dynamics.eval()
        for m in self.dynamics.modules():       # cuDNN refuses an RNN backward in eval mode; no dropout, same maths
            if isinstance(m, torch.nn.RNNBase):
                m.train()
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
        log = {"Policy/return": ret.mean().item(), "Policy/grad_norm": float(norm),
               "Policy/value_loss": torch.stack(losses).mean().item(), "Policy/term_prob": dones.mean().item()}
        if getattr(self.env, "no_success_term", False):
            log.update(self.env.final_goal_stats())
        return log
