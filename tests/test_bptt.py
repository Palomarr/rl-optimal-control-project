"""Phase 12 T8: B-wm rollout gradients, bookkeeping against DreamVecEnv, TD-lambda and checkpoints."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig
from dreamnav.dream import (
    DreamVecEnv,
    StartWindows,
    bptt_rollout,
    td_lambda_targets,
    train_bptt,
)
from dreamnav.evaluate import evaluate
from dreamnav.model import GRUWorldModel
from dreamnav.policy import CriticMLP, PolicyMLP, normalize

FIXTURE = Path(__file__).parent / "fixtures" / "dream" / "challenge" / "train"
CONFIG = EnvConfig(scenario="challenge")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = torch.arange(44.0) * 0.01, torch.full((44,), 2.0)
QUIET = (0.0, -50.0)


def rollout(config, policy, critic, model, starts, horizon, device="cpu", calibration=(1.0, 0.0)):
    windows = StartWindows([FIXTURE], subgoal=True)
    return bptt_rollout(policy, critic, model, windows.to(device), torch.as_tensor(starts, device=device), config,
                        calibration, True, horizon, 0.99, MEAN.to(device), STD.to(device))


def test_policy_gradients_are_finite_and_nonzero_and_the_gru_and_critic_get_none():
    torch.manual_seed(0)
    windows = StartWindows([FIXTURE], subgoal=True)
    model = GRUWorldModel().to(DEVICE)
    policy, critic = PolicyMLP().to(DEVICE), CriticMLP().to(DEVICE)
    out = rollout(CONFIG, policy, critic, model, windows.starts[:8], 4, DEVICE)
    (-out["objective"].mean()).backward()
    grads = [p.grad for p in policy.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in critic.parameters()) and all(p.requires_grad for p in critic.parameters())
    assert out["states"].shape == (5, 8, 44) and out["rewards"].shape == (4, 8)
    fed = torch.as_tensor(windows.fed[windows.starts[:8]], device=DEVICE)
    assert torch.allclose(out["states"][0], normalize(fed, MEAN.to(DEVICE), STD.to(DEVICE)), atol=1e-6)


def test_policy_gradient_flows_through_the_gru_not_only_the_smoothness_term():
    torch.manual_seed(0)
    windows = StartWindows([FIXTURE], subgoal=True)
    model, policy, critic = GRUWorldModel(), PolicyMLP(), CriticMLP()
    out = rollout(replace(CONFIG, smoothness_weight=0.0), policy, critic, model, windows.starts[:8], 4)
    (-out["objective"].mean()).backward()
    assert sum(float(p.grad.abs().sum()) for p in policy.parameters()) > 0


def test_critic_tail_is_differentiable_in_the_state_but_not_in_its_parameters():
    windows = StartWindows([FIXTURE], subgoal=True)
    grads = []
    for scale in (1.0, 10.0):
        torch.manual_seed(0)
        model, policy, critic = GRUWorldModel(), PolicyMLP(), CriticMLP()
        with torch.no_grad():
            critic.net[-1].weight.mul_(scale)
        out = rollout(CONFIG, policy, critic, model, windows.starts[:8], 2)
        (-out["objective"].mean()).backward()
        assert all(p.grad is None for p in critic.parameters())
        grads.append(torch.cat([p.grad.flatten() for p in policy.parameters()]))
    assert not torch.allclose(grads[0], grads[1])


class Fixed(torch.nn.Module):
    def __init__(self, action):
        super().__init__()
        self.action = torch.as_tensor(action)

    def forward(self, x):
        return self.action.expand(len(x), 4)


def test_rollout_rewards_and_weights_match_dream_env_steps():
    torch.manual_seed(0)
    windows = StartWindows([FIXTURE], subgoal=True)
    model = GRUWorldModel().eval()
    far = [int(s) for s in windows.starts if np.linalg.norm(windows.waypoint[s] - windows.position[s]) > 1.5][:6]
    action = np.array([0.3, -0.2, 0.1, 0.0], dtype=np.float32)
    env = DreamVecEnv(model, windows, CONFIG, n_envs=len(far), calibration=QUIET, subgoal=True, max_steps=100)
    env.reset_to(list(range(len(far))), far)
    expected, live, after = [], [], []
    alive = np.ones(len(far), dtype=bool)
    for _ in range(4):
        live.append(alive.copy())
        _, reward, done, _ = env.step(np.repeat(action[None], len(far), axis=0))
        expected.append(reward.astype(np.float64))
        alive = alive & ~done
        after.append(alive.copy())
    out = rollout(CONFIG, Fixed(action), CriticMLP(), model, far, 4, calibration=QUIET)
    live, after = np.array(live), np.array(after)
    assert live[-1].any()  # at least one env survives all 4 steps (Claude confirms at the red run)
    np.testing.assert_allclose(out["rewards"].detach().numpy()[live], np.array(expected)[live], rtol=0, atol=1e-4)
    weights = out["weights"].detach().numpy()
    assert (weights[0] == 1).all()
    np.testing.assert_allclose(weights[1:], after.astype(np.float64), rtol=0, atol=1e-6)


def test_td_lambda_matches_hand_computed_cases():
    rewards = torch.tensor([[1.0], [2.0]])
    values = torch.tensor([[0.0], [10.0], [100.0]])
    got = td_lambda_targets(rewards, values, torch.ones(3, 1), gamma=0.5, lam=0.5)
    last = 2.0 + 0.5 * 100.0
    first = 1.0 + 0.5 * ((1 - 0.5) * 10.0 + 0.5 * last)
    assert torch.allclose(got, torch.tensor([[first], [last]]))
    # w_1 = 0: G_0 = r_0; G_1 = r_1 + gamma * w_2 * V_2
    got = td_lambda_targets(rewards, values, torch.tensor([[1.0], [0.0], [1.0]]), gamma=0.5, lam=0.5)
    assert torch.allclose(got, torch.tensor([[1.0], [52.0]]))
    # w_2 = 0: G_1 = r_1; G_0 = 1 + 0.5 * (0.5 * 10 + 0.5 * 2)
    got = td_lambda_targets(rewards, values, torch.tensor([[1.0], [1.0], [0.0]]), gamma=0.5, lam=0.5)
    assert torch.allclose(got, torch.tensor([[4.0], [2.0]]))


def world_file(tmp_path):
    torch.manual_seed(0)
    world = tmp_path / "world.pt"
    torch.save({"model": GRUWorldModel(mean=np.zeros(44), std=np.ones(44)).state_dict(), "env_config": {},
                "train_transitions": 0, "collision_a": 1.0, "collision_b": 0.0}, world)
    return world


def test_train_bptt_writes_policy_checkpoints_that_fly(tmp_path):
    final = train_bptt(CONFIG, tmp_path / "run", world_file(tmp_path), [FIXTURE], seed=0, subgoal=True,
                       iterations=3, n=8, horizon=4, device="cpu", grid_minutes=(0,), threads=1)
    assert sorted(p.name for p in (tmp_path / "run").iterdir() if p.is_dir()) == ["ckpt-final", "ckpt-t000"]
    meta = json.loads((tmp_path / "run" / "ckpt-final" / "training.json").read_text())
    assert meta["arm"] == "b-wm" and meta["imagined_transitions"] == 3 * 8 * 4 == final["imagined_transitions"]
    assert np.isfinite(meta["last_loss"])
    result = evaluate(EnvConfig(scenario="challenge", max_steps=3), tmp_path / "fly", ["policy+subgoal"],
                      policy=tmp_path / "run" / "ckpt-final" / "policy.pt", episodes=1, split="train",
                      layout_offset=900_500)
    assert result["controllers"]["policy+subgoal"]["episodes"] == 1


def test_train_bptt_stops_on_the_seconds_budget_and_refuses_sparse_subgoal(tmp_path):
    final = train_bptt(CONFIG, tmp_path / "run", world_file(tmp_path), [FIXTURE], seed=0, subgoal=True,
                       budget_seconds=1e-6, n=8, horizon=4, device="cpu", grid_minutes=(), threads=1)
    assert final["imagined_transitions"] == 8 * 4  # one iteration, then the budget check stops it
    with pytest.raises(ValueError, match="challenge"):
        train_bptt(EnvConfig(scenario="sparse"), tmp_path / "bad", world_file(tmp_path), [FIXTURE], subgoal=True,
                   iterations=1, n=8, horizon=4, device="cpu", threads=1)
    assert not (tmp_path / "bad").exists()


def far_starts(windows):
    return [int(s) for s in windows.starts if np.linalg.norm(windows.waypoint[s] - windows.position[s]) > 1.5][:6]


def test_critic_tail_gradient_reaches_the_policy_through_the_state_alone():
    # QUIET risk and far starts leave survival without a gradient, so the critic reaches the policy only via s_H
    windows = StartWindows([FIXTURE], subgoal=True)
    grads = []
    for scale in (1.0, 10.0):
        torch.manual_seed(0)
        model, policy, critic = GRUWorldModel(), PolicyMLP(), CriticMLP()
        with torch.no_grad():
            critic.net[-1].weight.mul_(scale)
        out = rollout(CONFIG, policy, critic, model, far_starts(windows), 2, calibration=QUIET)
        (-out["objective"].mean()).backward()
        grads.append(torch.cat([p.grad.flatten() for p in policy.parameters()]))
    assert float((grads[0] - grads[1]).abs().max()) > 1e-6


def test_objective_is_the_survival_weighted_sum_of_the_recorded_rewards_and_the_tail():
    torch.manual_seed(0)
    windows = StartWindows([FIXTURE], subgoal=True)
    policy, critic, starts = PolicyMLP(), CriticMLP(), far_starts(windows)
    out = rollout(CONFIG, policy, critic, GRUWorldModel(), starts, 3, calibration=(0.0, 0.0))  # risk 0.5 per step
    weights = out["weights"]
    halves = torch.tensor([1.0, 0.5, 0.25, 0.125], dtype=torch.float64)[:, None].expand(4, len(starts))
    assert torch.allclose(weights, halves, rtol=0, atol=1e-6)
    discount = 0.99 ** torch.arange(4, dtype=torch.float64)[:, None]
    expected = (discount[:3] * weights[:3] * out["rewards"]).sum(0) + discount[3] * weights[3] * critic(out["states"][3])
    assert torch.allclose(out["objective"], expected, rtol=0, atol=1e-6)


def test_an_implausible_step_pays_the_flat_penalty_once_and_zeroes_the_later_weights():
    torch.manual_seed(0)
    windows = StartWindows([FIXTURE], subgoal=True)
    config = replace(CONFIG, lidar_range=-10.0)  # every predicted lidar maximum is above lidar_range + 0.5
    out = rollout(config, PolicyMLP(), CriticMLP(), GRUWorldModel(), windows.starts[:8], 3, calibration=QUIET)
    assert (out["rewards"] == -config.collision_weight).all()
    assert (out["weights"][0] == 1).all() and (out["weights"][1:] == 0).all()
    assert torch.allclose(out["objective"], torch.full((8,), -config.collision_weight, dtype=torch.float64))
