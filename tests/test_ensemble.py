import copy
import csv
import importlib.util
import inspect
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import dreamnav.cli
import dreamnav.evaluate
from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.env import DreamNavEnv
from dreamnav.evaluate import Controller, evaluate, run_episode
from dreamnav.model import GRUWorldModel
from dreamnav.planner import CEMPlanner

_spec = importlib.util.spec_from_file_location("reference_planner", Path(__file__).parent / "reference_planner.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
ReferencePlanner = _module.ReferencePlanner

SMALL = dict(horizon=4, candidates=16, elites=4, iterations=2)
ZERO = {"non_finite_observation": 0, "no_valid_candidate": 0, "risk_above_threshold": 0}


def make_model(seed, collision_bias=None, edit=None):
    torch.manual_seed(seed)
    model = GRUWorldModel()
    with torch.no_grad():
        if collision_bias is not None:
            model.collision.bias.fill_(collision_bias)
        if edit is not None:
            edit(model)
    return model


def observation(k):
    obs = np.zeros(44, dtype=np.float32)
    obs[:32] = 2
    obs[41] = 3 - 0.1 * k
    return obs


def fly(planner, steps=12, switch=6):
    trace = []
    for k in range(steps):
        obs = observation(k)
        action = planner.act(obs)
        predictions = planner.last_predictions
        trace.append((action.copy(), None if predictions is None else predictions.copy(), planner.fallbacks))
        planner.observe_transition(obs, action, goal_changed=k == switch)
    return trace


def same(trace, reference):
    assert len(trace) == len(reference)
    for (action, predictions, fallbacks), (ref_action, ref_predictions, ref_fallbacks) in zip(trace, reference):
        assert np.array_equal(action, ref_action) and fallbacks == ref_fallbacks
        assert (predictions is None) == (ref_predictions is None)
        assert predictions is None or np.array_equal(predictions, ref_predictions)


def nan_delta(model):
    model.delta.bias.fill_(float("nan"))


CASES = [(dict(), None), (dict(collision_bias=5.0), "risk_above_threshold"), (dict(edit=nan_delta), "no_valid_candidate")]


@pytest.mark.parametrize("arguments, reason", CASES)
def test_one_member_is_bit_identical_to_the_reference(arguments, reason):
    torch.set_num_threads(1)
    planner = CEMPlanner(make_model(7, **arguments), EnvConfig(), MPCConfig(**SMALL), seed=3)
    reference = ReferencePlanner(make_model(7, **arguments), EnvConfig(), MPCConfig(**SMALL), seed=3)
    trace, expected = fly(planner), fly(reference)
    same(trace, expected)
    assert torch.equal(planner.hidden, reference.hidden) and torch.equal(planner.mean, reference.mean)
    assert planner.risk_threshold == 0.85 and planner.calibration == [(1.0, 0.0)] and len(planner.models) == 1
    if reason is None:
        assert planner.fallbacks == 0 and planner.fallback_reasons == ZERO
        assert any(action.any() for action, _, _ in trace)           # the fixture really plans
    else:
        assert planner.fallbacks == 12 and planner.fallback_reasons == ZERO | {reason: 12}
    planner.reset()
    assert planner.fallback_reasons == ZERO and planner.hidden is None and planner.hiddens == [None]


def test_non_finite_observation_is_its_own_reason():
    planner = CEMPlanner(make_model(7), EnvConfig(), MPCConfig(**SMALL))
    obs = observation(0)
    obs[3] = np.nan
    assert not planner.act(obs).any()
    assert planner.fallbacks == 1 and planner.fallback_reasons == ZERO | {"non_finite_observation": 1}


@pytest.mark.parametrize("weight", [0.0, 0.5])
def test_two_identical_members_equal_the_reference(weight):
    torch.set_num_threads(1)
    model = make_model(7)
    planner = CEMPlanner([model, copy.deepcopy(model)], EnvConfig(), MPCConfig(**SMALL), seed=3,
                         disagreement_weight=weight)
    reference = ReferencePlanner(make_model(7), EnvConfig(), MPCConfig(**SMALL), seed=3)
    same(fly(planner), fly(reference))
    assert torch.equal(planner.hiddens[1], reference.hidden)


def pair():
    def shifted(model):
        model.delta.bias[:32].fill_(0.01)                            # ranges drift by 1 cm per step
    return make_model(7), make_model(8, edit=shifted)


def prepared(models, **arguments):
    planner = CEMPlanner(models, EnvConfig(), MPCConfig(**SMALL), seed=0, **arguments)
    for k in range(2):
        planner.observe_transition(observation(k), np.full(4, 0.1, dtype=np.float32))
    return planner


def candidates():
    return torch.randn((16, 4, 4), generator=torch.Generator().manual_seed(1)).clamp(-1, 1)


def test_members_roll_out_on_their_own_predictions_and_are_averaged():
    torch.set_num_threads(1)
    first, second = pair()
    obs, actions = torch.as_tensor(observation(2)), candidates()
    s1, p1, r1 = prepared(first)._rollout(obs, actions)
    s2, p2, r2 = prepared(second)._rollout(obs, actions)
    assert torch.isfinite(s1).all() and torch.isfinite(s2).all() and not torch.allclose(s1, s2)
    both = prepared([first, second])
    assert len(both.hiddens) == 2 and both.hidden is both.hiddens[0]
    assert torch.equal(both.hiddens[0], prepared(first).hidden)
    assert torch.equal(both.hiddens[1], prepared(second).hidden)
    score, predictions, risks = both._rollout(obs, actions)
    torch.testing.assert_close(score, (s1 + s2) / 2, rtol=0, atol=1e-5)
    torch.testing.assert_close(risks, (r1 + r2) / 2, rtol=0, atol=1e-6)
    assert torch.equal(predictions, p1)                              # member 0's forecasts are the ones drawn
    term = (p1[..., :32] - p2[..., :32]).abs().div(2).mean((1, 2))   # population std of two values
    assert (term > 1e-3).all()
    weighted, _, _ = prepared([first, second], disagreement_weight=0.5)._rollout(obs, actions)
    torch.testing.assert_close(weighted, (s1 + s2) / 2 - 0.5 * term, rtol=0, atol=1e-5)
    alone, _, _ = prepared(first, disagreement_weight=0.5)._rollout(obs, actions)
    assert torch.equal(alone, s1)                                    # one member: the term is skipped
    both.observe_transition(observation(2), np.zeros(4, dtype=np.float32), goal_changed=True)
    assert both.hiddens == [None, None]


def test_a_candidate_must_be_valid_under_every_member():
    def jump(model):
        model.delta.bias[41] = 1.0                                   # goal offset jumps 1 m: implausible
    good, bad = make_model(7), make_model(8, edit=jump)
    for models in ([good, bad], [bad, good]):
        planner = prepared(models, disagreement_weight=0.5)
        score, _, _ = planner._rollout(torch.as_tensor(observation(2)), candidates())
        assert torch.isinf(score).all() and (score < 0).all()
        assert not planner.act(observation(2)).any()
        assert planner.fallbacks == 1 and planner.fallback_reasons == ZERO | {"no_valid_candidate": 1}


def test_hover_rule_uses_the_member_mean_risk_and_the_given_threshold():
    low, high = make_model(7, collision_bias=-5.0), make_model(8, collision_bias=5.0)   # mean risk about 0.5
    for models in ([low, high], [high, low]):
        for threshold, fallbacks in [(0.6, 0), (0.4, 1)]:
            planner = prepared(models, risk_threshold=threshold)
            planner.act(observation(2))
            assert planner.fallbacks == fallbacks
            assert planner.fallback_reasons == ZERO | {"risk_above_threshold": fallbacks}
    assert CEMPlanner(low, EnvConfig(), MPCConfig(risk_threshold=0.3, **SMALL)).risk_threshold == 0.3
    assert CEMPlanner(low, EnvConfig(), MPCConfig(risk_threshold=0.3, **SMALL), risk_threshold=0.7).risk_threshold == 0.7


def test_calibration_is_applied_per_member():
    first, second = pair()
    obs, actions = torch.as_tensor(observation(2)), candidates()
    s_raw, _, raw = prepared(first)._rollout(obs, actions)
    s_cal, _, calibrated = prepared(first, calibration=[(2.0, -1.0)])._rollout(obs, actions)
    torch.testing.assert_close(calibrated, torch.sigmoid(2 * torch.logit(raw) - 1), rtol=0, atol=1e-6)
    assert not torch.allclose(s_cal, s_raw)                          # the score uses the calibrated risk
    _, _, r2 = prepared(second, calibration=[(0.5, 1.0)])._rollout(obs, actions)
    _, _, both = prepared([first, second], calibration=[(2.0, -1.0), (0.5, 1.0)])._rollout(obs, actions)
    torch.testing.assert_close(both, (calibrated + r2) / 2, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="calibration"):
        CEMPlanner([first, second], EnvConfig(), calibration=[(1.0, 0.0)])


def save(path, seed, **extra):
    torch.save({"model": make_model(seed).state_dict(), "env_config": asdict(EnvConfig()),
                "train_transitions": 100 + seed, "train_layout_ids": [0], "val_layout_ids": [1_000_000]} | extra, path)
    return path


def test_controller_threshold_precedence(tmp_path):
    plain = save(tmp_path / "plain.pt", 1)
    calibrated = save(tmp_path / "cal.pt", 2, collision_a=2.0, collision_b=-1.0, risk_threshold=0.4)
    other = save(tmp_path / "other.pt", 3, collision_a=0.5, collision_b=1.0, risk_threshold=0.6)
    config = tmp_path / "ensemble.json"
    config.write_text(json.dumps({"members": [str(calibrated), str(other)], "risk_threshold": 0.2}))
    three = tmp_path / "three.json"
    three.write_text(json.dumps({"members": ["a", "b", "c"], "risk_threshold": 0.2}))

    def planner(checkpoint, **arguments):
        return Controller("mpc", EnvConfig(), checkpoint, MPCConfig(**SMALL), **arguments).planner

    one = planner(plain)
    assert one.risk_threshold == 0.85 and one.calibration == [(1.0, 0.0)] and len(one.models) == 1
    one = planner([str(calibrated)])
    assert one.risk_threshold == 0.4 and one.calibration == [(2.0, -1.0)]
    one = planner(calibrated, uncalibrated=True)
    assert one.risk_threshold == 0.85 and one.calibration == [(1.0, 0.0)]
    two = planner([calibrated, other], ensemble_config=config, disagreement_weight=0.5)
    assert two.risk_threshold == 0.2 and two.calibration == [(2.0, -1.0), (0.5, 1.0)]
    assert len(two.models) == 2 and two.disagreement_weight == 0.5
    two = planner([calibrated, other], uncalibrated=True)
    assert two.risk_threshold == 0.85 and two.calibration == [(1.0, 0.0), (1.0, 0.0)]
    two = planner([calibrated, other], uncalibrated=True, ensemble_config=config)
    assert two.risk_threshold == 0.85
    for checkpoint, arguments, message in [([calibrated, other], {}, "ensemble-config"),
                                           ([calibrated, other], {"ensemble_config": three}, "members"),
                                           (calibrated, {"ensemble_config": config}, "ensemble-config"),
                                           (calibrated, {"ensemble_config": config, "uncalibrated": True}, "ensemble-config")]:
        with pytest.raises(ValueError, match=message):
            planner(checkpoint, **arguments)
    controller = Controller("mpc", EnvConfig(), [calibrated, other], MPCConfig(**SMALL), ensemble_config=config)
    assert controller.training_transitions == 102
    assert controller.mpc_planner == {"members": [str(calibrated), str(other)], "calibration": [[2.0, -1.0], [0.5, 1.0]],
                                      "risk_threshold": 0.2, "uncalibrated": False, "disagreement_weight": 0.0}
    assert Controller("guided", EnvConfig()).mpc_planner is None


def csv_rows(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def test_evaluate_flies_an_ensemble_and_reports_fallback_reasons(tmp_path):
    first, second = save(tmp_path / "a.pt", 1), save(tmp_path / "b.pt", 2)
    mpc = MPCConfig(horizon=3, candidates=8, elites=2, iterations=1)
    result = evaluate(EnvConfig(max_steps=30), tmp_path / "out", ["guided", "mpc"], world=[first, second],
                      mpc_config=mpc, episodes=1, split="train", layout_offset=900_010, uncalibrated=True,
                      disagreement_weight=0.5)
    rows = csv_rows(tmp_path / "out/episodes.csv")
    header = list(rows[0])
    start = header.index("fallbacks")
    assert header[start:start + 5] == ["fallbacks", "fallbacks_no_valid", "fallbacks_risk", "fallbacks_non_finite",
                                       "training_transitions"]
    for row in rows:
        parts = [int(row[key]) for key in ("fallbacks_no_valid", "fallbacks_risk", "fallbacks_non_finite")]
        assert sum(parts) == int(row["fallbacks"])
    assert rows[0]["fallbacks"] == "0"                               # guided
    saved = json.loads((tmp_path / "out/summary.json").read_text())
    assert saved["mpc_planner"] == result["mpc_planner"] == {
        "members": [str(first), str(second)], "calibration": [[1.0, 0.0], [1.0, 0.0]], "risk_threshold": 0.85,
        "uncalibrated": True, "disagreement_weight": 0.5}
    single = evaluate(EnvConfig(max_steps=30), tmp_path / "one", ["mpc"], world=str(first), mpc_config=mpc,
                      episodes=1, split="train", layout_offset=900_010)
    assert single["mpc_planner"]["members"] == [str(first)]
    assert evaluate(EnvConfig(max_steps=30), tmp_path / "g", ["guided"], episodes=1, split="train",
                    layout_offset=900_010)["mpc_planner"] is None
    with pytest.raises(ValueError, match="ensemble-config"):
        evaluate(EnvConfig(max_steps=30), tmp_path / "bad", ["mpc"], world=[first, second], mpc_config=mpc,
                 episodes=1, split="train", layout_offset=900_010)


def test_cli_takes_several_worlds(tmp_path):
    first, second = save(tmp_path / "a.pt", 1), save(tmp_path / "b.pt", 2)
    base = [sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc", "--max-steps", "20",
            "--episodes", "1", "--split", "train", "--layout-offset", "900010", "--horizon", "3",
            "--candidates", "8", "--elites", "2", "--iterations", "1"]
    done = subprocess.run(base + ["--world", str(first), str(second), "--uncalibrated", "--disagreement-weight", "0.5",
                                  "--output", str(tmp_path / "out")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    planner = json.loads((tmp_path / "out/summary.json").read_text())["mpc_planner"]
    assert planner["members"] == [str(first), str(second)] and planner["disagreement_weight"] == 0.5
    refused = subprocess.run(base + ["--world", str(first), str(second), "--output", str(tmp_path / "no")],
                             capture_output=True, text=True)
    assert refused.returncode == 2 and "ensemble-config" in refused.stderr


def save_model(path, model, **extra):
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_transitions": 100,
                "train_layout_ids": [0], "val_layout_ids": [1_000_000]} | extra, path)
    return path


def test_fallback_columns_carry_their_own_reason(tmp_path):
    mpc = MPCConfig(horizon=3, candidates=8, elites=2, iterations=1)
    for name, model, column in [("risk", make_model(1, collision_bias=5.0), "fallbacks_risk"),
                                ("invalid", make_model(1, edit=nan_delta), "fallbacks_no_valid")]:
        world = save_model(tmp_path / f"{name}.pt", model)
        evaluate(EnvConfig(max_steps=30), tmp_path / name, ["mpc"], world=world, mpc_config=mpc, episodes=1,
                 split="train", layout_offset=900_010)
        row = csv_rows(tmp_path / name / "episodes.csv")[0]
        assert int(row["fallbacks"]) > 0 and row[column] == row["fallbacks"]


def test_evaluate_and_cli_pass_the_ensemble_config(tmp_path):
    first = save(tmp_path / "a.pt", 1, collision_a=2.0, collision_b=-1.0, risk_threshold=0.4)
    second = save(tmp_path / "b.pt", 2, collision_a=0.5, collision_b=1.0, risk_threshold=0.6)
    config = tmp_path / "ensemble.json"
    config.write_text(json.dumps({"members": [str(first), str(second)], "risk_threshold": 0.2}))
    mpc = MPCConfig(horizon=3, candidates=8, elites=2, iterations=1)
    result = evaluate(EnvConfig(max_steps=20), tmp_path / "out", ["mpc"], world=[first, second], mpc_config=mpc,
                      episodes=1, split="train", layout_offset=900_010, ensemble_config=config)
    assert result["mpc_planner"]["risk_threshold"] == 0.2
    assert result["mpc_planner"]["calibration"] == [[2.0, -1.0], [0.5, 1.0]]
    done = subprocess.run([sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc", "--max-steps", "20",
                           "--episodes", "1", "--split", "train", "--layout-offset", "900010", "--horizon", "3",
                           "--candidates", "8", "--elites", "2", "--iterations", "1", "--world", str(first), str(second),
                           "--ensemble-config", str(config), "--output", str(tmp_path / "cli")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "cli/summary.json").read_text())["mpc_planner"]["risk_threshold"] == 0.2


def test_demo_passes_the_ensemble_config(tmp_path):
    world = save(tmp_path / "cal.pt", 2, collision_a=2.0, collision_b=-1.0, risk_threshold=0.4)
    config = tmp_path / "ensemble.json"
    config.write_text(json.dumps({"members": ["a", "b"], "risk_threshold": 0.2}))
    done = subprocess.run([sys.executable, "-m", "dreamnav", "demo", "--controller", "mpc", "--world", str(world),
                           "--ensemble-config", str(config), "--output", str(tmp_path / "demo")],
                          capture_output=True, text=True)
    assert done.returncode == 2 and "ensemble-config" in done.stderr       # refused before any flight


def test_reset_clears_every_counter_and_every_member():              # kills 15a, 15d, 15e
    planner = prepared(list(pair()))
    obs = observation(2)
    obs[3] = np.nan
    planner.act(obs)
    assert planner.fallbacks == 1 and planner.fallback_reasons == ZERO | {"non_finite_observation": 1}
    assert all(hidden is not None for hidden in planner.hiddens)
    planner.reset()
    assert planner.fallbacks == 0 and planner.fallback_reasons == ZERO and planner.hiddens == [None, None]


def test_constructor_edge_cases():                                   # kills A8b, A9b, A24
    first, second = pair()
    assert CEMPlanner(first, EnvConfig(), MPCConfig(**SMALL), risk_threshold=0.0).risk_threshold == 0.0
    both = CEMPlanner([first, second], EnvConfig(), MPCConfig(**SMALL))
    assert both.model is first and both.models == [first, second]
    for models, pairs in [([first, second], 3), (first, 2)]:         # too many pairs is refused as well
        with pytest.raises(ValueError, match="calibration"):
            CEMPlanner(models, EnvConfig(), calibration=[(1.0, 0.0)] * pairs)


def test_negative_disagreement_weight_is_applied():                  # kills A2b
    torch.set_num_threads(1)
    first, second = pair()
    obs, actions = torch.as_tensor(observation(2)), candidates()
    _, p1, _ = prepared(first)._rollout(obs, actions)
    _, p2, _ = prepared(second)._rollout(obs, actions)
    plain, _, _ = prepared([first, second])._rollout(obs, actions)
    term = (p1[..., :32] - p2[..., :32]).abs().div(2).mean((1, 2))
    assert (term > 1e-3).all()
    weighted, _, _ = prepared([first, second], disagreement_weight=-0.5)._rollout(obs, actions)
    torch.testing.assert_close(weighted, plain + 0.5 * term, rtol=0, atol=1e-5)


def test_hover_rule_is_strictly_above_the_threshold():               # kills A10
    for threshold, fallbacks in [(0.5, 0), (0.5 - 1e-6, 1)]:
        planner = prepared(make_model(7), risk_threshold=threshold)
        rollout = planner._rollout

        def fixed(obs, actions):
            score, predictions, risks = rollout(obs, actions)
            return score, predictions, torch.full_like(risks, 0.5)   # 0.5 is exact in float32

        planner._rollout = fixed
        planner.act(observation(2))
        assert planner.fallbacks == fallbacks and planner.fallback_reasons == ZERO | {"risk_above_threshold": fallbacks}
        assert (planner.last_predictions is None) == bool(fallbacks)


def test_nan_risk_counts_as_certain_collision():                     # kills A18 (only visible in _rollout's risks)
    def nan_collision(model):
        model.collision.bias.fill_(float("nan"))
    for models in (make_model(7, edit=nan_collision), [make_model(7), make_model(8, edit=nan_collision)]):
        score, _, risks = prepared(models)._rollout(torch.as_tensor(observation(2)), candidates())
        expected = 1.0 if not isinstance(models, list) else None
        assert torch.isinf(score).all() and torch.isfinite(risks).all()
        if expected is not None:
            assert (risks == 1).all()
        else:
            assert (risks > 0.5).all()                               # mean of a finite risk and 1


def test_controller_checks_every_member_and_ignores_the_config_when_uncalibrated(tmp_path):   # kills A15, A5b
    good = save(tmp_path / "good.pt", 1)
    bad = save(tmp_path / "bad.pt", 2, env_config=asdict(EnvConfig()) | {"goal_radius": 9.0})
    for checkpoint in ([good, bad], [bad, good]):
        with pytest.raises(ValueError, match="mismatch for goal_radius"):
            Controller("mpc", EnvConfig(), checkpoint, MPCConfig(**SMALL), uncalibrated=True)
    other = save(tmp_path / "other.pt", 3)
    controller = Controller("mpc", EnvConfig(), [good, other], MPCConfig(**SMALL), uncalibrated=True,
                            ensemble_config=tmp_path / "missing.json")            # not read: it need not exist
    assert controller.planner.risk_threshold == 0.85


def test_run_episode_reports_each_reason_in_its_own_column():        # kills 19f (and 19a-19e directly)
    class Stub:
        name, training_transitions = "mpc", 7
        planner = SimpleNamespace(fallbacks=6, last_predictions=None,
                                  fallback_reasons={"no_valid_candidate": 1, "risk_above_threshold": 2,
                                                    "non_finite_observation": 3})

        def reset(self):
            pass

        def act(self, obs):
            return np.zeros(4, dtype=np.float32)

        def update(self, obs, action, info):
            pass

    env = DreamNavEnv(EnvConfig(max_steps=3))
    try:
        row, _ = run_episode(env, Stub(), 1_950_000)
    finally:
        env.close()
    assert [row[key] for key in ("fallbacks", "fallbacks_no_valid", "fallbacks_risk", "fallbacks_non_finite")] == [6, 1, 2, 3]


def test_demo_hands_every_planner_argument_to_the_controller(tmp_path, monkeypatch):   # kills 21e, 21f, 21h, 21j
    calls = []

    def recorder(*args, **kwargs):
        calls.append(inspect.signature(Controller).bind(*args, **kwargs).arguments)
        raise ValueError("recorded")                                 # stop before any flight (no window, no video)

    monkeypatch.setattr(dreamnav.evaluate, "Controller", recorder)
    base = ["dreamnav", "demo", "--controller", "mpc", "--output", str(tmp_path / "demo")]
    for extra in (["--world", "a.pt", "b.pt", "--uncalibrated", "--ensemble-config", "e.json", "--disagreement-weight", "0.25"],
                  ["--world", "a.pt"]):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit) as stop:
            dreamnav.cli.main()
        assert stop.value.code == 2
    assert len(calls) == 2
    given, default = calls
    assert given["checkpoint"] == ["a.pt", "b.pt"] and default["checkpoint"] == ["a.pt"]
    assert [given[key] for key in ("uncalibrated", "ensemble_config", "disagreement_weight")] == [True, "e.json", 0.25]
    assert [default.get(key, "absent") for key in ("uncalibrated", "ensemble_config", "disagreement_weight")] == [False, None, 0.0]


# ---- phase 11 T1: tiered validity quorum (spec §3.2, §5 (i)-(iv), (vi), (vii)) ----

class Stub(torch.nn.Module):
    """Deterministic stand-in member (phase 11). Each step predicts the observation with goal x reduced by
    gain * action[:, 0] (a forward first action makes progress). Rows in `bad` ("all" = every row) also get goal x
    + jump and lidar - drop, then fill {index: value}, and goal x = +inf when inf is True. Constant collision logit."""

    def __init__(self, gain=0.3, bad=(), jump=0.0, drop=0.0, inf=False, logit=-5.0, fill=None):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.gain, self.bad, self.jump, self.drop, self.inf, self.logit = gain, bad, jump, drop, inf, logit
        self.fill = fill or {}

    def expand_hidden(self, hidden, n, steps):
        return None

    def step(self, observation, action, hidden=None):
        prediction = observation.clone()
        prediction[:, 41] = observation[:, 41] - self.gain * action[:, 0]
        n = observation.shape[0]
        rows = list(range(n)) if self.bad == "all" else [row for row in self.bad if row < n]
        if rows:
            prediction[rows, 41] += self.jump
            prediction[rows, :32] -= self.drop
            for index, value in self.fill.items():
                prediction[rows, index] = value
            if self.inf:
                prediction[rows, 41] = float("inf")
        return prediction, torch.full((n,), self.logit), hidden


def quorum_planner(models, quorum=None, **arguments):
    return CEMPlanner(models, EnvConfig(), MPCConfig(valid_quorum=quorum, **SMALL), seed=0, **arguments)


def steps(planner, count=50):
    actions = []
    for k in range(count):
        obs = observation(k % 20)
        action = planner.act(obs)
        actions.append(action.copy())
        planner.observe_transition(obs, action)
    return actions


def same_actions(first, second):
    return len(first) == len(second) and all(np.array_equal(x, y) for x, y in zip(first, second))


def test_quorum_equal_to_the_member_count_is_the_and_path():               # spec §5 (i)
    torch.set_num_threads(1)
    obs, actions = torch.as_tensor(observation(2)), candidates()
    planner = prepared([make_model(7), make_model(8), make_model(9)])
    reference, _, _ = planner._rollout(obs, actions)
    assert torch.isfinite(reference).sum() >= 4                      # fixture: candidates valid under all three
    assert torch.equal(planner._rollout(obs, actions, quorum=None)[0], reference)
    assert torch.equal(planner._rollout(obs, actions, quorum=3)[0], reference)
    members = lambda: [make_model(7), make_model(8), Stub(bad="all", jump=1.0)]   # member 2 rejects everything
    no_flag, full = quorum_planner(members()), quorum_planner(members(), quorum=3)
    assert same_actions(steps(no_flag), steps(full))
    assert torch.equal(no_flag.generator.get_state(), full.generator.get_state())   # no tier re-run, no extra draws
    assert no_flag.fallback_reasons["no_valid_candidate"] == full.fallback_reasons["no_valid_candidate"] == 50
    assert full.fallback_reasons["quorum_rescue"] == 0 and "quorum_rescue" not in no_flag.fallback_reasons


def test_quorum_tier_scores_by_the_members_that_accept():                 # spec §5 (ii), (iii)
    obs, actions = torch.as_tensor(observation(2)), candidates()
    pair = [Stub(gain=0.1), Stub(gain=0.5, bad=[3, 5], jump=1.0)]
    alone, _, _ = quorum_planner(Stub(gain=0.1))._rollout(obs, actions)
    two, _, _ = quorum_planner(pair, quorum=2)._rollout(obs, actions, quorum=2)
    one, _, _ = quorum_planner(pair, quorum=1)._rollout(obs, actions, quorum=1)
    assert torch.isneginf(two[3]) and torch.isneginf(two[5])
    assert torch.isfinite(one[3]) and torch.equal(one[3], alone[3]) and torch.equal(one[5], alone[5])
    assert torch.isfinite(two[0]) and not torch.equal(two[0], alone[0])
    both_bad = [Stub(gain=0.1, bad=[5], jump=1.0), Stub(gain=0.5, bad=[3, 5], jump=1.0)]
    for quorum in (1, 2):
        score, _, _ = quorum_planner(both_bad, quorum=quorum)._rollout(obs, actions, quorum=quorum)
        assert torch.isneginf(score[5]) and torch.isfinite(score[0])


def test_quorum_refusals():                                               # spec §5 (iv)
    three = [Stub(), Stub(), Stub()]
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="valid_quorum"):
            MPCConfig(valid_quorum=bad)
    with pytest.raises(ValueError, match="valid_quorum"):
        quorum_planner(three, quorum=4)
    with pytest.raises(ValueError, match="valid_quorum"):
        quorum_planner(Stub(), quorum=1)
    with pytest.raises(ValueError, match="valid_quorum"):
        quorum_planner(three, quorum=2, disagreement_weight=0.5)
    assert quorum_planner(three, quorum=3).config.valid_quorum == 3
    assert MPCConfig().valid_quorum is None


def test_quorum_masks_a_non_finite_member_score():                         # spec §5 (vi): known-bad for R1
    obs, actions = torch.as_tensor(observation(2)), candidates()
    inf_member = Stub(gain=0.2, bad=[5], inf=True)
    probe = quorum_planner(inf_member)
    with torch.inference_mode():
        raw, valid, _, _ = probe._member_rollout(inf_member, None, 1.0, 0.0, obs, actions, 16, 4)
    assert not torch.isfinite(raw[5]) and not valid[5] and valid[0]   # fixture: the rejected score is inf/NaN
    s0, _, _ = quorum_planner(Stub(gain=0.1))._rollout(obs, actions)
    s1, _, _ = quorum_planner(Stub(gain=0.2))._rollout(obs, actions)
    s2, _, _ = quorum_planner(Stub(gain=0.5))._rollout(obs, actions)
    members = [Stub(gain=0.1), Stub(gain=0.2, bad=[5], inf=True), Stub(gain=0.5)]
    score, _, _ = quorum_planner(members, quorum=2)._rollout(obs, actions, quorum=2)
    assert torch.isfinite(score[5])
    assert torch.allclose(score[5], (s0[5] + s2[5]) / 2, rtol=0, atol=1e-6)
    assert torch.allclose(score[0], (s0[0] + s1[0] + s2[0]) / 3, rtol=0, atol=1e-6)


def test_tier_runs_only_where_and_finds_nothing():                         # spec §5 (vii)
    torch.set_num_threads(1)
    pair = lambda: [Stub(gain=0.3), Stub(gain=0.1)]
    no_flag, tier = quorum_planner(pair()), quorum_planner(pair(), quorum=1)
    assert same_actions(steps(no_flag, 20), steps(tier, 20))
    assert torch.equal(no_flag.generator.get_state(), tier.generator.get_state())
    assert tier.fallbacks == 0 and tier.fallback_reasons == ZERO | {"quorum_rescue": 0}
    rescue = lambda: [Stub(gain=0.3), Stub(gain=0.1, bad="all", jump=1.0)]
    plain, rescued = quorum_planner(rescue()), quorum_planner(rescue(), quorum=1)
    assert not plain.act(observation(2)).any()
    assert plain.fallback_reasons == ZERO | {"no_valid_candidate": 1}
    action = rescued.act(observation(2))
    assert action[0] > 0
    assert rescued.fallbacks == 0 and rescued.fallback_reasons == ZERO | {"quorum_rescue": 1}
    assert rescued.last_predictions is not None
    assert not torch.equal(plain.generator.get_state(), rescued.generator.get_state())   # the tier drew a second set


def test_tier_rescue_then_risk_hover_counts_both():                        # rev 2 (A3): pins the counter semantics
    rescue = lambda: [Stub(gain=0.3, logit=5.0), Stub(gain=0.1, bad="all", jump=1.0, logit=5.0)]
    planner = quorum_planner(rescue(), quorum=1)
    assert not planner.act(observation(2)).any()
    assert planner.fallbacks == 1 and planner.last_predictions is None and not planner.mean.any()
    assert planner.fallback_reasons == ZERO | {"risk_above_threshold": 1, "quorum_rescue": 1}


def three(tmp_path):
    paths = [save(tmp_path / f"m{k}.pt", k, collision_a=1.0, collision_b=0.0, risk_threshold=0.5) for k in (1, 2, 3)]
    config = tmp_path / "ensemble.json"
    config.write_text(json.dumps({"members": [str(p) for p in paths], "risk_threshold": 0.5}))
    return paths, config


def fly_three(tmp_path, name, paths, config, controllers=("mpc+subgoal",), **mpc):
    return evaluate(EnvConfig(scenario="challenge", max_steps=40), tmp_path / name, list(controllers), world=paths,
                    mpc_config=MPCConfig(horizon=3, candidates=8, elites=2, iterations=1, **mpc), episodes=2,
                    split="train", layout_offset=900_010, ensemble_config=config)


def test_evaluate_reports_the_quorum(tmp_path):
    paths, config = three(tmp_path)
    plain = fly_three(tmp_path, "plain", paths, config)
    tier = fly_three(tmp_path, "tier", paths, config, valid_quorum=2)
    assert "valid_quorum" not in plain["mpc_planner"] and tier["mpc_planner"]["valid_quorum"] == 2
    assert plain["mpc_config"]["valid_quorum"] is None and tier["mpc_config"]["valid_quorum"] == 2
    plain_rows, tier_rows = csv_rows(tmp_path / "plain/episodes.csv"), csv_rows(tmp_path / "tier/episodes.csv")
    assert "quorum_rescues" not in plain_rows[0]
    assert list(tier_rows[0])[-1] == "quorum_rescues" and list(tier_rows[0])[:-1] == list(plain_rows[0])
    assert all(int(row["quorum_rescues"]) >= 0 for row in tier_rows)
    with pytest.raises(ValueError, match="one controller"):
        fly_three(tmp_path, "two", paths, config, controllers=("mpc+subgoal", "guided"), valid_quorum=2)
    with pytest.raises(ValueError, match="valid_quorum"):
        fly_three(tmp_path, "four", paths, config, valid_quorum=4)


def test_cli_quorum_flags(tmp_path):
    paths, config = three(tmp_path)
    base = [sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc+subgoal", "--scenario", "challenge", "--max-steps", "20",
            "--episodes", "1", "--split", "train", "--layout-offset", "900010", "--horizon", "3", "--candidates", "8",
            "--elites", "2", "--iterations", "1", "--ensemble-config", str(config)]
    done = subprocess.run(base + ["--world", *map(str, paths), "--valid-quorum", "2", "--output", str(tmp_path / "ok")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "ok/summary.json").read_text())["mpc_planner"]["valid_quorum"] == 2
    for extra in (["--valid-quorum", "4"], ["--valid-quorum", "0"]):
        done = subprocess.run(base + ["--world", *map(str, paths), *extra, "--output", str(tmp_path / "bad")],
                              capture_output=True, text=True)
        assert done.returncode == 2, (extra, done.stderr)
    one = subprocess.run(base[:-2] + ["--world", str(paths[0]), "--valid-quorum", "1", "--output", str(tmp_path / "one")],
                         capture_output=True, text=True)
    assert one.returncode == 2 and "valid_quorum" in one.stderr


# ---- phase 11 T2: validity statistics, stage D0 (spec §3.3, §5 (v)) ----

def test_validity_stats_change_nothing_and_count_by_hand():                # spec §5 (v)
    from dreamnav.planner import validity_columns
    torch.set_num_threads(1)
    members = lambda: [Stub(gain=0.3, bad=[0, 1], jump=1.0), Stub(gain=0.1, bad="all", drop=3.0)]
    plain, logged = quorum_planner(members()), quorum_planner(members())
    logged.validity_rows = []
    assert same_actions(steps(plain), steps(logged))
    assert torch.equal(plain.generator.get_state(), logged.generator.get_state())
    assert plain.validity_rows is None
    assert len(logged.validity_rows) == logged.fallback_reasons["no_valid_candidate"] == 50
    row = logged.validity_rows[3]
    assert list(row) == validity_columns(2)
    assert row == {"step": 3, "n_any": 28, "n_two": 0, "n_all": 0,
                   "m0_valid": 28, "m0_nonfinite": 0, "m0_goal_jump": 4, "m0_speed": 0, "m0_lidar_low": 0,
                   "m0_lidar_high": 0, "m0_hover_valid": 0, "m0_hover_fail_k": 0,
                   "m1_valid": 0, "m1_nonfinite": 0, "m1_goal_jump": 0, "m1_speed": 0, "m1_lidar_low": 32,
                   "m1_lidar_high": 0, "m1_hover_valid": 0, "m1_hover_fail_k": 0}


def test_validity_stats_count_each_candidate_at_its_first_failing_step():
    from dreamnav.planner import validity_columns
    planner = quorum_planner([Stub(gain=0.3, bad=[1], drop=1.0), Stub(gain=0.3, bad="all", jump=1.0)])
    planner.validity_rows = []
    assert not planner.act(observation(2)).any()
    row = planner.validity_rows[0]
    assert row["step"] == 0
    assert row["m0_hover_fail_k"] == 2 and row["m0_hover_valid"] == 0      # lidar 2 -> 1 -> 0 -> -1: fails at k = 2
    assert row["m0_lidar_low"] == 2 and row["m0_valid"] == 30              # once per iteration, not again at k = 3
    assert row["m1_goal_jump"] == 32 and row["m1_hover_fail_k"] == 0
    assert row["n_any"] == 30 and row["n_two"] == 0 and row["n_all"] == 0
    assert validity_columns(1) == ["step", "n_any", "n_two", "n_all", "m0_valid", "m0_nonfinite", "m0_goal_jump",
                                   "m0_speed", "m0_lidar_low", "m0_lidar_high", "m0_hover_valid", "m0_hover_fail_k"]


def test_validity_stats_see_speed_lidar_high_and_non_finite_rejections():
    planner = quorum_planner([Stub(bad="all", fill={32: 5.0}), Stub(bad="all", inf=True), Stub(bad="all", fill={0: 5.6})])
    planner.validity_rows = []
    planner.act(observation(2))
    row = planner.validity_rows[0]
    assert row["m0_speed"] == 32 and row["m0_goal_jump"] == 0 and row["m0_nonfinite"] == 0
    assert row["m1_nonfinite"] == 32
    assert row["m2_lidar_high"] == 32 and row["m2_lidar_low"] == 0


def test_validity_stats_use_the_planners_own_thresholds():
    inside = Stub(gain=0.0, bad="all", jump=0.55, drop=2.2, fill={32: 3.9, 0: 5.4}, logit=float("nan"))
    outside = Stub(gain=0.0, bad="all", jump=0.65, drop=2.3, fill={32: 4.1, 0: 5.6})
    planner = quorum_planner([inside, outside])
    planner.validity_rows = []
    planner.act(observation(2))
    row = planner.validity_rows[0]
    assert [row[f"m0_{term}"] for term in ("nonfinite", "goal_jump", "speed", "lidar_low", "lidar_high")] == [32, 0, 0, 0, 0]
    assert [row[f"m1_{term}"] for term in ("nonfinite", "goal_jump", "speed", "lidar_low", "lidar_high")] == [0, 32, 32, 32, 32]


def test_validity_stats_cover_the_and_search_only():
    members = lambda: [Stub(bad="all", jump=1.0), Stub(bad="all", drop=3.0)]
    plain, tiered = quorum_planner(members()), quorum_planner(members(), quorum=1)
    plain.validity_rows, tiered.validity_rows = [], []
    plain.act(observation(2))
    tiered.act(observation(2))
    assert len(plain.validity_rows) == 1 and tiered.validity_rows == plain.validity_rows


def test_evaluate_writes_validity_rows(tmp_path, monkeypatch):
    from dreamnav.planner import validity_columns
    original = CEMPlanner._member_rollout

    def strict(self, model, *args, **kwargs):                        # member 2 rejects every candidate
        score, valid, predictions, risks = original(self, model, *args, **kwargs)
        return score, valid & (model is not self.models[2]), predictions, risks
    monkeypatch.setattr(CEMPlanner, "_member_rollout", strict)
    paths, config = three(tmp_path)
    plain = fly_three(tmp_path, "plain", paths, config)
    logged = evaluate(EnvConfig(scenario="challenge", max_steps=40), tmp_path / "logged", ["mpc+subgoal"], world=paths,
                      mpc_config=MPCConfig(horizon=3, candidates=8, elites=2, iterations=1), episodes=2,
                      split="train", layout_offset=900_010, ensemble_config=config, validity_stats=True)
    timing = ("latency_mean_ms", "latency_p95_ms", "deadline_miss_fraction")
    untimed = lambda rows: [{k: v for k, v in row.items() if k not in timing} for row in rows]
    assert untimed(csv_rows(tmp_path / "plain/episodes.csv")) == untimed(csv_rows(tmp_path / "logged/episodes.csv"))
    assert np.array_equal(np.load(tmp_path / "plain/trajectories.npz")["mpc+subgoal_1"],
                          np.load(tmp_path / "logged/trajectories.npz")["mpc+subgoal_1"])
    assert not (tmp_path / "plain/validity.csv").exists()
    episodes = csv_rows(tmp_path / "logged/episodes.csv")
    with (tmp_path / "logged/validity.csv").open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["episode", "layout_id"] + validity_columns(3)
        rows = list(reader)
    assert sum(int(row["fallbacks_no_valid"]) for row in episodes) == len(rows) >= 1
    for episode, row in enumerate(episodes):
        mine = [v for v in rows if v["episode"] == str(episode)]
        assert len(mine) == int(row["fallbacks_no_valid"])
        assert all(v["layout_id"] == row["layout_id"] for v in mine)
        assert [int(v["step"]) for v in mine] == sorted({int(v["step"]) for v in mine})
        assert all(0 <= int(v["step"]) < 40 for v in mine)
    assert logged["mpc_planner"] == plain["mpc_planner"]
    with pytest.raises(ValueError, match="validity_stats"):
        evaluate(EnvConfig(scenario="challenge", max_steps=20), tmp_path / "guided", ["guided"], episodes=1, split="train",
                 layout_offset=900_010, validity_stats=True)
    with pytest.raises(ValueError, match="validity_stats"):
        evaluate(EnvConfig(scenario="challenge", max_steps=20), tmp_path / "pair", ["mpc+subgoal", "mpc"], world=paths,
                 mpc_config=MPCConfig(horizon=3, candidates=8, elites=2, iterations=1), episodes=1, split="train",
                 layout_offset=900_010, ensemble_config=config, validity_stats=True)


def test_cli_validity_stats_flag(tmp_path):
    paths, config = three(tmp_path)
    done = subprocess.run([sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc+subgoal", "--scenario", "challenge", "--max-steps",
                           "20", "--episodes", "1", "--split", "train", "--layout-offset", "900010", "--horizon", "3",
                           "--candidates", "8", "--elites", "2", "--iterations", "1", "--ensemble-config", str(config),
                           "--world", *map(str, paths), "--validity-stats", "--output", str(tmp_path / "cli")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "cli/validity.csv").read_text().startswith("episode,layout_id,step,n_any,n_two,n_all,m0_valid,")


# ---- phase 11 T3 (rev 3): best-by-mean-score fallback comparator (spec Decisions 2026-12-02, Q5 as changed) ----

class NanAhead(Stub):
    """Phase 11 T3 fixture: Stub, then goal x = NaN on every row whose action[:, 0] > 0.3. The planner's nan_to_num
    turns that into goal x = 0, a large *finite* progress score, so only the forecast-finiteness mask excludes it."""

    def step(self, observation, action, hidden=None):
        prediction, logits, hidden = super().step(observation, action, hidden)
        prediction[action[:, 0] > 0.3, 41] = float("nan")
        return prediction, logits, hidden


def best_planner(models, **arguments):
    return CEMPlanner(models, EnvConfig(), MPCConfig(fallback_action="best-mean", **SMALL), seed=0, **arguments)


def lock():
    return Stub(gain=0.1, bad="all", jump=1.0)          # finite forecasts; rejects every candidate (goal jump)


def test_best_mean_flies_from_a_cold_lock():                               # (d): red on the rev 2 warm-start semantics
    planner = best_planner([Stub(gain=0.3), lock()])
    action = planner.act(observation(2))                 # mean is all zero here: warm-start hovered at this step
    assert action[0] > 0
    assert planner.fallbacks == 0
    assert planner.fallback_reasons == ZERO | {"best_mean": 1}
    assert planner.last_predictions is not None and planner.mean.any()
    for k in range(3, 8):                                # a lock: every step flies a pick, none is a no-valid fallback
        assert planner.act(observation(k)).any()
    assert planner.fallbacks == 0 and planner.fallback_reasons == ZERO | {"best_mean": 6}


def test_best_mean_pool_masks_every_non_finite_forecast():                  # (a), pool level
    obs, actions = torch.as_tensor(observation(2)), candidates()
    members = [Stub(gain=0.1), Stub(gain=0.2, bad=[5], inf=True), Stub(gain=0.5, bad=[3], fill={0: float("nan")})]
    planner = best_planner(members)
    with torch.inference_mode():
        raw = [planner._member_rollout(m, None, 1.0, 0.0, obs, actions, 16, 4)[0] for m in members]
    assert not torch.isfinite(raw[1][5]) and torch.isfinite(raw[2][3])  # fixture: row 3's NaN forecast scores finite
    pool = []
    score, _, _ = planner._rollout(obs, actions, pick=pool)
    reference, _, _ = best_planner(members)._rollout(obs, actions)
    assert torch.equal(score, reference)                 # the pool changes nothing about the AND score
    assert len(pool) == 1 and pool[0].shape == (16,)
    assert torch.isneginf(pool[0][3]) and torch.isneginf(pool[0][5])
    assert not torch.isnan(pool[0]).any()
    rest = [k for k in range(16) if k not in (3, 5)]
    assert torch.allclose(pool[0][rest], torch.stack(raw).mean(0)[rest], rtol=0, atol=1e-6)


def test_best_mean_never_picks_a_non_finite_forecast():                     # (a), act level
    control = best_planner([Stub(gain=0.3), Stub(gain=0.3), lock()])
    assert control.act(observation(2))[0] > 0.3          # fixture: unmasked, the top candidate is strongly forward
    planner = best_planner([Stub(gain=0.3), NanAhead(gain=0.3), lock()])
    action = planner.act(observation(2))
    assert action.any() and action[0] <= 0.3
    assert (planner.mean[:, 0] <= 0.3).all()             # mean = the pick's steps 1.. : the whole pick is finite
    assert planner.fallbacks == 0 and planner.fallback_reasons == ZERO | {"best_mean": 1}


def test_best_mean_pick_is_the_best_over_every_round(monkeypatch):
    seen = []
    original = CEMPlanner._rollout

    def spy(self, observation, actions, **kwargs):
        result = original(self, observation, actions, **kwargs)
        seen.append((actions.clone(), kwargs["pick"][-1].clone()))
        return result
    monkeypatch.setattr(CEMPlanner, "_rollout", spy)
    rounds = set()
    for seed in (0, 1):
        seen.clear()
        planner = best_planner([Stub(gain=0.3), NanAhead(gain=0.3), lock()])
        planner.generator.manual_seed(seed)
        action = planner.act(observation(2))
        assert len(seen) == SMALL["iterations"]
        flat_actions = torch.cat([a for a, _ in seen])
        flat_scores = torch.cat([s for _, s in seen])
        assert not torch.isnan(flat_scores).any()
        best = int(flat_scores.argmax())
        rounds.add(best // SMALL["candidates"])
        assert np.array_equal(action, flat_actions[best, 0].numpy())
        assert torch.isneginf(flat_scores[1]) and torch.isneginf(flat_scores[0])   # hover and the zero warm start
    assert rounds == {0, 1}                              # fixture: seed 1's best is in round 0, seed 0's in round 1


def test_best_mean_hovers_when_no_candidate_is_finite():                    # (b)
    for broken in (Stub(gain=0.3, bad="all", inf=True), Stub(gain=0.3, bad="all", fill={0: float("nan")})):
        planner = best_planner([Stub(gain=0.3), broken])
        assert not planner.act(observation(2)).any()
        assert planner.fallbacks == 1 and planner.last_predictions is None and not planner.mean.any()
        assert planner.fallback_reasons == ZERO | {"no_valid_candidate": 1, "best_mean": 0}


def test_best_mean_keeps_the_risk_check():                                 # as the T1 rescue: risk hover, no count
    planner = best_planner([Stub(gain=0.3, logit=5.0), Stub(gain=0.1, bad="all", jump=1.0, logit=5.0)])
    assert not planner.act(observation(2)).any()
    assert planner.fallbacks == 1 and planner.last_predictions is None and not planner.mean.any()
    assert planner.fallback_reasons == ZERO | {"risk_above_threshold": 1, "best_mean": 0}


def test_default_fallback_is_byte_identical():                             # (c)
    torch.set_num_threads(1)
    hover_planner = lambda models: CEMPlanner(models, EnvConfig(), MPCConfig(fallback_action="hover", **SMALL), seed=0)
    pair = lambda: [Stub(gain=0.3), Stub(gain=0.1)]
    absent, explicit, best = quorum_planner(pair()), hover_planner(pair()), best_planner(pair())
    first = steps(absent, 20)
    assert same_actions(first, steps(explicit, 20)) and same_actions(first, steps(best, 20))
    assert torch.equal(absent.generator.get_state(), best.generator.get_state())
    assert absent.fallback_reasons == explicit.fallback_reasons == ZERO and best.fallback_reasons == ZERO | {"best_mean": 0}
    locked = lambda: [Stub(gain=0.3), lock()]
    absent, explicit, best = quorum_planner(locked()), hover_planner(locked()), best_planner(locked())
    assert same_actions(steps(absent, 10), steps(explicit, 10))
    assert absent.fallback_reasons == explicit.fallback_reasons == ZERO | {"no_valid_candidate": 10}
    best.act(observation(0))
    fresh = quorum_planner(locked())
    fresh.act(observation(0))
    assert torch.equal(fresh.generator.get_state(), best.generator.get_state())   # the pick draws no extra noise


def test_fallback_action_refusals():
    for bad in ("best", "Hover", "", "warm-start"):
        with pytest.raises(ValueError, match="fallback_action"):
            MPCConfig(fallback_action=bad)
    with pytest.raises(ValueError, match="fallback_action"):
        MPCConfig(fallback_action="best-mean", valid_quorum=1)
    with pytest.raises(ValueError, match="fallback_action"):
        best_planner([Stub(), Stub()], disagreement_weight=0.5)
    assert MPCConfig().fallback_action == "hover"
    assert best_planner([Stub()]).config.fallback_action == "best-mean"


def test_evaluate_reports_best_mean_picks(tmp_path):
    paths, config = three(tmp_path)
    plain = fly_three(tmp_path, "plain", paths, config)
    best = fly_three(tmp_path, "best", paths, config, fallback_action="best-mean")
    assert best["mpc_planner"]["fallback_action"] == "best-mean" and "fallback_action" not in plain["mpc_planner"]
    assert best["mpc_config"]["fallback_action"] == "best-mean" and plain["mpc_config"]["fallback_action"] == "hover"
    rows, plain_rows = csv_rows(tmp_path / "best/episodes.csv"), csv_rows(tmp_path / "plain/episodes.csv")
    assert list(rows[0])[-1] == "best_mean_picks" and list(rows[0])[:-1] == list(plain_rows[0])
    assert all(int(row["best_mean_picks"]) >= 0 for row in rows)
    with pytest.raises(ValueError, match="one controller"):
        fly_three(tmp_path, "two", paths, config, controllers=("mpc+subgoal", "guided"), fallback_action="best-mean")
    done = subprocess.run([sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc+subgoal", "--scenario", "challenge", "--max-steps",
                           "20", "--episodes", "1", "--split", "train", "--layout-offset", "900010", "--horizon", "3",
                           "--candidates", "8", "--elites", "2", "--iterations", "1", "--ensemble-config", str(config),
                           "--world", *map(str, paths), "--fallback-action", "best-mean", "--output", str(tmp_path / "cli")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "cli/summary.json").read_text())["mpc_planner"]["fallback_action"] == "best-mean"
    for extra in (["--fallback-action", "warm-start"], ["--valid-quorum", "2", "--fallback-action", "best-mean"]):
        done = subprocess.run([sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc+subgoal",
                               "--scenario", "challenge", "--max-steps", "20", "--episodes", "1", "--split", "train",
                               "--layout-offset", "900010", "--ensemble-config", str(config), "--world",
                               *map(str, paths), *extra, "--output", str(tmp_path / "bad")], capture_output=True, text=True)
        assert done.returncode == 2 and "fallback_action" in done.stderr, (extra, done.stderr)
