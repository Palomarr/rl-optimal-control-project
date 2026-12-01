"""Verbatim copy of dreamnav.train.batch_loss at 83d5fb0 (phase 07 T5 reference). Never edit."""
import torch
from torch.nn import functional as F

from dreamnav.model import prediction_difference


def batch_loss(model, batch, positive_weight, rollout_steps=0, lead_weight=None, return_parts=False):
    obs, actions, target, mask = (batch[k] for k in ["observations", "actions", "next_observations", "mask"])
    if lead_weight is not None:
        prediction, collision, _, lead_logits = model(obs, actions, return_lead=True)
    else:
        prediction, collision, _ = model(obs, actions)
    error = prediction_difference(prediction, target) / model.std
    valid_rays = batch["sensor_validity"] * mask[..., None]
    lidar = (error[..., :32].square() * valid_rays).sum() / valid_rays.sum().clamp_min(1)
    state = (error[..., 32:].square().mean(-1) * mask).sum() / mask.sum().clamp_min(1)
    collision_loss = F.binary_cross_entropy_with_logits(collision, batch["collisions"], reduction="none", pos_weight=positive_weight)
    collision_loss = (collision_loss * mask).sum() / mask.sum().clamp_min(1)
    loss = lidar + state + .2 * collision_loss
    lead_loss = torch.zeros((), device=obs.device)
    if lead_weight is not None:
        lead_bce = F.binary_cross_entropy_with_logits(lead_logits, batch["lead"], reduction="none", pos_weight=lead_weight)
        lead_loss = .2 * (lead_bce * mask).sum() / mask.sum().clamp_min(1)
        loss = loss + lead_loss
    if rollout_steps:
        # Warm up recurrent state before the open-loop rollout.
        burn = min(5, obs.shape[1] - 1)
        _, _, hidden = model(obs[:, :burn], actions[:, :burn]) if burn else (None, None, None)
        current = obs[:, burn]
        rollout_loss = torch.zeros((), device=obs.device)
        count = min(rollout_steps, obs.shape[1] - burn)
        for k in range(count):
            t = burn + k
            current, _, hidden = model.step(current, actions[:, t], hidden)
            err = prediction_difference(current, target[:, t]) / model.std
            channel_mask = torch.cat([batch["sensor_validity"][:, t], torch.ones_like(err[:, 32:])], -1)
            valid = channel_mask * mask[:, t, None]
            rollout_loss += (err.square() * valid).sum() / valid.sum().clamp_min(1)
        loss += .2 * rollout_loss / max(count, 1)
    if return_parts:
        return loss, loss - lead_loss, lead_loss
    return loss
