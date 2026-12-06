import json

import numpy as np
import torch

from dreamnav.supermimic.actor_policy import actor_policy_fn
from dreamnav.supermimic.nets import MultiEncoderAE


def save_actor(tmp_path, scale=1.0):
    torch.manual_seed(0)
    actor = MultiEncoderAE(hidden=(16, 8))
    with torch.no_grad():
        actor.obs_norm.train()
        actor.obs_norm.update(torch.randn(64, 44) * 3.0 + 1.0)     # non-trivial normaliser statistics
        actor.goal_norm.train()
        actor.goal_norm.update(torch.randn(64, 3) * 2.0 - 1.0)
        last = [m for m in actor.decoder.modules() if isinstance(m, torch.nn.Linear)][-1]
        last.weight.mul_(scale)
        last.bias.mul_(scale)
    actor.eval()
    torch.save(actor.state_dict(), tmp_path / "actor.pt")
    (tmp_path / "meta.json").write_text(json.dumps({"cfg": {"actor_hidden": [16, 8]}}), encoding="utf-8")
    return actor


def test_actor_policy_fn_matches_module(tmp_path):
    actor = save_actor(tmp_path)
    policy = actor_policy_fn(tmp_path)
    obs = np.random.default_rng(1).normal(size=44).astype(np.float32)
    out = policy(obs)
    x = torch.from_numpy(obs)
    with torch.no_grad():
        want = actor(x[None], x[None, 41:44])[0].numpy()
    assert isinstance(out, np.ndarray) and out.dtype == np.float32 and out.shape == (4,)
    np.testing.assert_array_equal(out, want)
    assert np.abs(want).max() > 1e-4


def test_actor_policy_fn_goal_is_obs_41_44(tmp_path):
    actor = save_actor(tmp_path)
    policy = actor_policy_fn(tmp_path)
    obs = np.random.default_rng(2).normal(size=44).astype(np.float32)
    x = torch.from_numpy(obs)[None]
    with torch.no_grad():
        want = actor(x, x[:, 41:44])[0].numpy()
        zero_goal = actor(x, torch.zeros(1, 3))[0].numpy()
        shifted = actor(x, x[:, 40:43])[0].numpy()
    assert np.abs(want - zero_goal).max() > 1e-6 and np.abs(want - shifted).max() > 1e-6   # the goal input matters
    np.testing.assert_array_equal(policy(obs), want)


def test_actor_policy_fn_no_clamp(tmp_path):
    save_actor(tmp_path, scale=100.0)
    policy = actor_policy_fn(tmp_path)
    obs = np.random.default_rng(1).normal(size=44).astype(np.float32)
    assert np.abs(policy(obs)).max() > 1.0


def test_actor_policy_fn_does_not_update_normaliser(tmp_path):
    save_actor(tmp_path)
    policy = actor_policy_fn(tmp_path)
    obs = np.random.default_rng(3).normal(size=44).astype(np.float32)
    first = policy(obs)
    for _ in range(3):
        policy(obs * 5.0)
    np.testing.assert_array_equal(policy(obs), first)
