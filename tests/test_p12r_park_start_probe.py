import importlib.util
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "p12r" / "diag" / "park_start_probe.py"


def load():
    spec = importlib.util.spec_from_file_location("park_start_probe", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def table(rows):
    """rows of (order, leg, d3, success, collision, timeout, length) -> episode table."""
    cols = list(zip(*rows, strict=True))
    kinds = (torch.long, torch.long, torch.float32, torch.bool, torch.bool, torch.bool, torch.long)
    names = ("order", "leg", "d3", "success", "collision", "timeout", "length")
    return {k: torch.tensor(c, dtype=t) for k, c, t in zip(names, cols, kinds, strict=True)}


def test_tally_counts_fast_episodes_many_times_in_logged_and_once_in_first():
    mod = load()
    # environment A: course start times out, then five quick successes from last-leg starts;
    # environment B: course start times out, then one timeout from a first-leg start
    rows = [(0, 0, 9.0, False, False, True, 600), (0, 0, 9.0, False, False, True, 600),
            (1, 2, 0.5, True, False, False, 10), (2, 2, 0.5, True, False, False, 10),
            (3, 2, 0.5, True, False, False, 10), (4, 2, 0.5, True, False, False, 10),
            (5, 2, 0.5, True, False, False, 10), (1, 0, 9.0, False, False, True, 600)]
    out = mod.tally(table(rows))
    assert out["logged"]["n"] == 8 and out["logged"]["success"] == pytest.approx(5 / 8)
    assert out["course"] == {"n": 2, "success": 0.0, "collision": 0.0, "timeout": 1.0, "length_median": 600.0}
    assert out["first"]["n"] == 2 and out["first"]["success"] == pytest.approx(0.5)
    assert out["first_by_leg"]["1"]["success"] == 0.0 and out["first_by_leg"]["3"]["success"] == 1.0
    assert out["first_by_leg"]["2"] == {"n": 0, "success": None, "collision": None, "timeout": None,
                                        "length_median": None}
    assert out["logged_by_leg"]["3"]["n"] == 5 and out["logged_by_leg"]["1"]["n"] == 1


def test_tally_splits_first_last_leg_starts_by_start_distance():
    mod = load()
    rows = [(1, 2, 0.4, True, False, False, 5), (1, 2, 0.6, False, False, True, 600),
            (1, 2, 1.49, True, False, False, 40), (1, 2, 1.5, False, True, False, 30),
            (1, 1, 0.4, False, False, True, 600), (2, 2, 0.4, False, False, True, 600)]
    out = mod.tally(table(rows))["first_last_leg_by_d3"]
    assert out["under_0.6"]["n"] == 1 and out["under_0.6"]["success"] == 1.0
    assert out["0.6_to_1.5"]["n"] == 2 and out["0.6_to_1.5"]["success"] == 0.5
    assert out["over_1.5"]["n"] == 1 and out["over_1.5"]["collision"] == 1.0


def test_crossed_by_uses_only_the_rows_before_the_horizon():
    mod = load()
    d = torch.tensor([[0.5, 0.5], [0.2, 0.5], [0.5, 0.5], [0.5, 0.1]])
    assert mod.crossed_by(d, 0.3, horizons=(1, 2, 4, 9)) == {"1": 0.0, "2": 0.5, "4": 1.0}


def test_median_at_reads_the_row_at_the_horizon():
    mod = load()
    d = torch.tensor([[0.5, 0.7, 0.9], [0.1, 0.2, 0.3]])
    assert mod.median_at(d, horizons=(1, 2, 3)) == {"1": pytest.approx(0.7), "2": pytest.approx(0.2)}


def test_one_step_stats_bias_is_model_approach_minus_simulator_approach_on_valid_rows():
    mod = load()
    d_now = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    d_next = torch.tensor([[1.0, 0.9], [1.0, 5.0]])     # the last entry is a reset row, masked out
    d_pred = torch.tensor([[0.98, 0.9], [1.01, 0.0]])
    valid = torch.tensor([[True, True], [True, False]])
    out = mod.one_step_stats(d_now, d_next, d_pred, valid)
    assert out["n"] == 3
    assert out["sim_approach"] == pytest.approx(0.1 / 3)
    assert out["model_approach"] == pytest.approx((0.02 + 0.1 - 0.01) / 3)
    assert out["bias"] == pytest.approx((0.02 + 0.0 - 0.01) / 3)
    assert out["bias_toward_share"] == pytest.approx(1 / 3, abs=1e-4)   # shares are rounded to 4 places


def test_imagine_records_the_distance_after_each_step_and_the_actions():
    mod = load()

    class Env:
        def reset(self, start):
            self.aux = start["full"].clone()
            return {"t": 0}

        def step(self, action):
            self.aux = self.aux + action
            return {"t": 1}, None, None

    start = {"full": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])}
    goal3 = torch.tensor([[3.0, 0.0, 0.0], [1.0, 4.0, 0.0]])
    push = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    d, acts = mod.imagine(Env(), start, goal3, lambda t, obs: push, 2)
    assert d.tolist() == [[2.0, 3.0], [1.0, 2.0]]
    assert acts.shape == (2, 2, 3)


def test_drift_one_step_bias_is_zero_when_the_model_is_the_simulator():
    mod = load()

    class Env:
        def reset(self, start):
            self.aux = start["full"].clone().float()
            return {"policy": self.aux, "goal": self.aux}

        def step(self, action):
            self.aux = self.aux + action
            return {"policy": self.aux, "goal": self.aux}, None, None

    long, n = 4, 2
    acts = torch.tensor([[0.1, 0.0, 0.0], [0.0, -0.2, 0.0]]).repeat(long + 1, 1, 1)      # [T, P, 3]
    start = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    full = torch.stack([start + t * acts[0] for t in range(long + 1)])                   # simulator = aux + action
    goal3 = torch.tensor([[3.0, 0.0, 0.0], [1.0, 4.0, 0.0]])                             # one goal per column
    tr = {"rows": {"full": full}, "actions": acts, "goal3": goal3,
          "alive": torch.ones(long + 1, n, dtype=torch.bool)}
    out = mod.drift(Env(), lambda pobs, goal: torch.zeros(pobs.shape[0], 3), tr, 0.3, long)
    assert out["n"] == 2 and out["d_start_median"] == pytest.approx(3.0)
    assert out["one_step"]["n"] == long * n
    assert out["one_step"]["bias"] == pytest.approx(0.0, abs=1e-6)
    assert out["one_step"]["sim_approach"] == pytest.approx((0.1 - 0.2) / 2, abs=1e-3)
    assert out["action_gap_32"] == pytest.approx(0.3 / 6, abs=1e-6)                      # mean over the 6 action entries
    assert out["action_gap_first"] == pytest.approx(0.3 / 6, abs=1e-6)
