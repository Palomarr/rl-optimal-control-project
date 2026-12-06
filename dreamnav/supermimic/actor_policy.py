"""Saved SuperMimic actor -> policy(obs) -> action, for fly_bullet / fly_gpusim (phase 12r Part 2 T12)."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from dreamnav.supermimic.nets import MultiEncoderAE


def actor_policy_fn(ckpt_dir, device="cpu") -> Callable[[np.ndarray], np.ndarray]:
    """policy(obs44) = actor(obs, obs[41:44]) as float32 [4]; fp32, no autocast, no clamp (the env clips)."""
    directory = Path(ckpt_dir)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    actor = MultiEncoderAE(hidden=tuple(meta["cfg"]["actor_hidden"]))
    actor.load_state_dict(torch.load(directory / "actor.pt", map_location="cpu", weights_only=True))
    actor = actor.to(device).float().eval()

    def policy(obs):
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=device)[None]
        with torch.inference_mode():
            action = actor(x, x[:, 41:44])[0]
        return action.float().cpu().numpy().astype(np.float32)

    return policy
