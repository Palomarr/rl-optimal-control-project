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
