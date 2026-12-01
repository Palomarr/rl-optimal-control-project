"""From-scratch reference for TransformerWorldModel: explicit windows, no cache, no hidden state."""
import math

import torch
from torch.nn import functional as F


def reference_block(block, x, heads):
    batch, length, width = x.shape
    h = block.norm1(x)

    def split(t):
        return t.view(batch, length, heads, width // heads).transpose(1, 2)

    q, k, v = split(block.query(h)), split(block.key(h)), split(block.value(h))
    scores = q @ k.transpose(-1, -2) / math.sqrt(width // heads)
    future = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), 1)
    mixed = torch.softmax(scores.masked_fill(future, float("-inf")), -1) @ v
    x = x + block.out(mixed.transpose(1, 2).reshape(batch, length, width))
    return x + block.ff2(F.silu(block.ff1(block.norm2(x))))


def reference_window_output(model, tokens):
    """tokens [B, L, d_model] before positions, 1 <= L <= context -> last position's features [B, d_model]."""
    length = tokens.shape[1]
    assert 1 <= length <= model.context
    x = tokens + model.position(torch.arange(length, device=tokens.device))
    for block in model.blocks:
        x = reference_block(block, x, model.model_config["heads"])
    return model.norm(x)[:, -1]


def reference_outputs(model, observations, actions):
    """An explicit window of inputs [B, L, 44], [B, L, 4] -> (prediction [B, 44], collision [B], lead [B])."""
    encoded = model.encoder((observations - model.mean) / model.std)
    features = reference_window_output(model, model.token_proj(torch.cat([encoded, actions], -1)))
    prediction = observations[:, -1] + model.delta(features) * model.std
    angles = torch.atan2(torch.sin(prediction[..., 35:38]), torch.cos(prediction[..., 35:38]))
    prediction = torch.cat([prediction[..., :35], angles, prediction[..., 38:]], -1)
    return prediction, model.collision(features).squeeze(-1), model.lead(features).squeeze(-1)
