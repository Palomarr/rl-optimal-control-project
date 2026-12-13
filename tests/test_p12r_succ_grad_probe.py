import importlib.util
import math
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "p12r" / "diag" / "succ_grad_probe.py"
R, K, GAMMA = 0.3, 0.05, 0.99


def load():
    spec = importlib.util.spec_from_file_location("succ_grad_probe", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def toy(value, d0=R, steps=1, time_cost=0.0, progress=0.0):
    """1-D toy: the push moves the point toward the goal by `push` per step; soft success as in imagine.py."""
    push = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    d = torch.full((1,), d0, dtype=torch.float64)
    rewards, pc, ps = [], [], []
    for _ in range(steps):
        new = d - push
        rewards.append(progress * (d - new) - time_cost)
        pc.append(torch.zeros(1, dtype=torch.float64))
        ps.append(torch.sigmoid((1 - new / R) / K))
        d = new
    v = torch.full((1,), value, dtype=torch.float64)
    return push, rewards, pc, ps, v


def grads(mod, value, **kw):
    push, rewards, pc, ps, v = toy(value, **kw)
    g = mod.path_gradients(mod.split_paths(rewards, pc, ps, v, GAMMA), push)
    return {k: (0.0 if x is None else float(x)) for k, x in g.items()}


def test_survival_path_pushes_away_when_the_future_is_worth_having():
    # at d = R: p = 0.5, dp/d(toward) = 0.25 / (R K); return = gamma (1 - p) V  ->  gradient = -gamma V 0.25 / (R K)
    g = grads(load(), value=2.0)
    assert g["succ"] == pytest.approx(-GAMMA * 2.0 * 0.25 / (R * K), rel=1e-9)
    assert g["succ"] < 0 and g["total"] == pytest.approx(g["succ"], rel=1e-9)
    assert g["reward"] == 0.0 and g["value"] == 0.0 and g["coll"] == 0.0 and g["flag_off"] == 0.0


def test_survival_path_pulls_in_when_the_future_is_a_cost():
    g = grads(load(), value=-2.0)
    assert g["succ"] == pytest.approx(+GAMMA * 2.0 * 0.25 / (R * K), rel=1e-9)


def test_four_paths_sum_to_the_total_and_the_flag_removes_only_the_success_path():
    mod = load()
    g = grads(mod, value=1.5, d0=0.33, steps=4, time_cost=0.01, progress=5.0)
    assert g["reward"] + g["value"] + g["coll"] + g["succ"] == pytest.approx(g["total"], rel=1e-9)
    assert g["succ"] != 0.0 and g["reward"] != 0.0
    # with the success term gone, survival is 1 in the toy: the gradient is the undiscounted-survival progress sum
    assert g["flag_off"] == pytest.approx(5.0 * sum(GAMMA ** t for t in range(4)), rel=1e-9)


def test_total_matches_the_policy_learner_recursion():
    mod = load()
    torch.manual_seed(0)
    r = [torch.randn(3) for _ in range(5)]
    pc = [torch.rand(3) * 0.2 for _ in range(5)]
    ps = [torch.rand(3) * 0.2 for _ in range(5)]
    v = torch.randn(3)
    ret, survival = 0.0, 1.0
    for t in range(5):                                # policy_learner.update, lines 55-65
        prob = 1 - (1 - pc[t]) * (1 - ps[t])
        ret = ret + GAMMA ** t * survival * r[t]
        survival = survival * (1.0 - prob)
    ret = ret + GAMMA ** 5 * v * survival
    assert torch.allclose(mod.split_paths(r, pc, ps, v, GAMMA)["total"], ret, atol=1e-6)


def test_heading_frame_inverts_the_simulator_rotation():
    mod = load()
    yaw = torch.tensor([0.7, -2.1])
    world = torch.tensor([[1.0, 2.0, 3.0], [-0.5, 0.25, 1.0]])
    local = mod.heading_frame(world, yaw)
    c, s = torch.cos(yaw), torch.sin(yaw)             # gpusim/sim.py: local -> world
    back = torch.stack([c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1], local[:, 2]], dim=-1)
    assert torch.allclose(back, world, atol=1e-6) and torch.all(local[:, 3] == 0)


def test_sweep_places_every_state_at_every_distance_on_its_own_line():
    mod = load()
    start = {"full": torch.zeros(2, 20), "goal_index": torch.tensor([2, 2])}
    start["full"][:, 0:3] = torch.tensor([[1.0, 0.0, 1.0], [0.0, 2.0, 1.0]])
    goal = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    big, d, unit = mod.sweep(start, goal, grid=(0.2, 0.5))
    assert big["full"].shape == (4, 20) and big["goal_index"].tolist() == [2, 2, 2, 2]
    assert torch.allclose((goal.repeat(2, 1) - big["full"][:, 0:3]).norm(dim=-1), d)
    assert d.tolist() == pytest.approx([0.2, 0.2, 0.5, 0.5])
    assert torch.allclose(unit[0], torch.tensor([-1.0, 0.0, 0.0])) and math.isclose(float(unit[1, 1]), -1.0)
