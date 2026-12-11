"""World-model learner for the SuperMimic reproduction (phase 12r Part 2 T8)."""

import torch

from dreamnav.supermimic.optim import build_optimizers, optimize_step
from dreamnav.supermimic.rep import LOSS_GROUPS, extract_aux, loss_blocks, represent


class WorldModelLearner:
    """Trains a dynamics model on 8-frame replay windows: 7 open-loop steps from frame 0, loss on absolute state."""

    def __init__(self, dynamics, lr=2e-4, device="cpu", compile: bool = False):
        self.dynamics = dynamics.to(device)
        self.optimizers = build_optimizers([self.dynamics], lr, device=device)
        self.weights = {name: 1.0 / nominal ** 2 for name, _, nominal in LOSS_GROUPS}
        self.widths = {name: width for name, width, _ in LOSS_GROUPS}
        if compile:
            self.rollout = torch.compile(self.rollout)
            self.loss = torch.compile(self.loss)

    def rollout(self, full, action):
        """full [B, 8, 20], action [B, 8, 4] -> (aux [B, 7, 8], rep [B, 7, 15]); uses frame 0 and actions 0..6."""
        rep, aux, hidden = represent(full[:, 0]), extract_aux(full[:, 0]), None
        auxs, reps = [], []
        for k in range(7):
            aux, rep, hidden = self.dynamics(rep, action[:, k], aux, hidden)
            auxs.append(aux)
            reps.append(rep)
        return torch.stack(auxs, dim=1), torch.stack(reps, dim=1)

    def loss(self, pred_aux, pred_rep, full):
        """-> (weighted loss, {group: unweighted mse}); targets are the absolute states of frames 1..7."""
        gt = loss_blocks(represent(full[:, 1:]), extract_aux(full[:, 1:]))
        pr = loss_blocks(pred_rep, pred_aux)
        mse = {name: ((pr[name] - gt[name]) ** 2).mean() for name in self.widths}
        total = sum(mse[name] * self.weights[name] * self.widths[name] for name in self.widths)
        return total / sum(self.widths.values()), mse

    def update(self, batches):
        """One optimiser step per batch, in order; returns the means over the batches as floats."""
        self.dynamics.train()
        params = [p for p in self.dynamics.parameters() if p.requires_grad]
        rows = []
        for batch in batches:
            pred_aux, pred_rep = self.rollout(batch["full"], batch["action"])
            loss, mse = self.loss(pred_aux, pred_rep, batch["full"])
            norm = optimize_step(self.optimizers, loss, params, max_norm=1.0)
            rows.append(torch.stack([loss.detach(), norm.detach(), *[mse[name].detach() for name in self.widths]]))
        mean = torch.stack(rows).mean(0).tolist()
        out = {"Loss/state": mean[0], "WM/grad_norm": mean[1]}
        for i, name in enumerate(self.widths):
            out[f"Loss/{name}"] = mean[2 + i]
        return out
