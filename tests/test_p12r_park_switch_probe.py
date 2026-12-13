import importlib.util
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "p12r" / "diag" / "park_switch_probe.py"


def load():
    spec = importlib.util.spec_from_file_location("park_switch_probe", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_survival_return_weights_each_reward_by_the_survival_before_it():
    mod = load()
    rewards = torch.tensor([[1.0, 0.0], [2.0, 0.0], [4.0, 8.0]])
    dones = torch.tensor([[0.5, 0.0], [0.25, 1.0], [0.0, 0.0]])
    out = mod.survival_return(rewards, dones, 0.5)
    # column 0: 1 + 0.5 * 0.5 * 2 + 0.25 * (0.5 * 0.75) * 4; column 1: the reward after a certain end is lost
    assert out.tolist() == pytest.approx([1.875, 0.0])


def test_first_entry_needs_the_row_on_the_leg_and_inside_the_radius():
    mod = load()
    d = torch.tensor([[1.0, 1.0, 0.5], [0.5, 0.5, 0.9], [0.4, 0.7, 0.9]])
    on = torch.tensor([[True, True, False], [False, True, True], [True, True, True]])
    assert mod.first_entry(d, on, 0.6).tolist() == [2, 1, -1]


def test_mc_return_stops_at_the_first_end_at_or_after_the_start():
    mod = load()
    rewards = torch.tensor([[1.0, 1.0, 1.0], [2.0, 1.0, 2.0], [3.0, 1.0, 3.0], [4.0, 1.0, 4.0]])
    done = torch.tensor([[False, False, True], [False, False, False], [True, False, False], [False, False, False]])
    ret, end = mod.mc_return(rewards, done, torch.tensor([1, 2, 1]), 0.5)
    # column 0: 2 + 0.5 * 3 and stops; column 1: no end, 1 + 0.5; column 2: the end before the start is ignored
    assert ret.tolist() == pytest.approx([3.5, 1.5, 2 + 0.5 * 3 + 0.25 * 4])
    assert end.tolist() == [2, -1, -1]


def test_log_crossings_reports_each_change_of_side():
    mod = load()
    rows, episodes, successes = [], 0, 0
    for i, share in enumerate([0.9, 0.9, 0.1, 0.1, 0.8]):
        for j in range(2):
            episodes += 10
            successes += int(10 * share)
            rows.append({"iteration": 10 * (2 * i + j + 1), "episodes": episodes, "successes": successes})
    rows.insert(0, {"iteration": 0, "episodes": 0, "successes": 0})
    assert mod.log_crossings(rows, 2) == [(40, "down"), (80, "up")]


class ToyEnv:
    """Constant reward and termination probability; the observation never changes."""

    def __init__(self, reward, prob, reach_at=None):
        self.reward, self.prob, self.reach_at = reward, prob, reach_at
        self.last_terms = {}

    def _obs(self):
        z = torch.zeros(self.n, 2)
        return {"policy": z, "goal": z, "critic": z}

    def reset(self, start):
        self.n, self.t = start["full"].shape[0], 0
        return self._obs()

    def step(self, action):
        hit = torch.full((self.n,), self.t == self.reach_at)
        self.last_terms = {"reached": hit}
        self.t += 1
        return self._obs(), torch.full((self.n,), self.reward), torch.full((self.n,), self.prob)


def run_audit(mod, value, reach_at=None):
    env = ToyEnv(-0.02, 0.1, reach_at)
    start = {"full": torch.zeros(3, 4)}
    return mod.audit(env, lambda p, g: torch.zeros(p.shape[0], 4), lambda x: torch.full(x.shape[:-1] + (1,), value),
                     start, horizon=8, long=400, gamma=0.9, lam=0.95, goal_bonus=5.0)


def test_audit_target_equals_the_value_only_at_the_fixed_point():
    mod = load()
    fixed = -0.02 / (1 - 0.9 * 0.9)
    out = run_audit(mod, fixed)
    assert out["v0"].tolist() == pytest.approx([fixed] * 3)
    assert out["target"].tolist() == pytest.approx([fixed] * 3, abs=1e-6)
    assert out["long"].tolist() == pytest.approx([fixed] * 3, abs=1e-5)
    high = run_audit(mod, fixed + 1.0)
    assert float(high["target"][0]) < fixed + 1.0 - 0.3
    assert float(high["target"][0]) > fixed


def test_audit_counts_the_bonus_part_and_the_reach():
    mod = load()
    out = run_audit(mod, 0.0, reach_at=2)
    assert out["reached"].tolist() == [True] * 3
    assert out["long_bonus"].tolist() == pytest.approx([5.0 * (0.9 * 0.9) ** 2] * 3)
    assert out["rsum"].tolist() == pytest.approx([sum(-0.02 * 0.81 ** t for t in range(8))] * 3)
    assert run_audit(mod, 0.0)["reached"].tolist() == [False] * 3
