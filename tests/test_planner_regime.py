import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav import planner_regime as pr
from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.layouts import challenge_layout
from dreamnav.model import GRUWorldModel, TransformerWorldModel
from dreamnav.planner import CEMPlanner
from dreamnav.route_subgoals import point_at, subgoal

HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("reference_transformer", HERE / "reference_transformer.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

LAYOUT = 1_950_010
CFG = EnvConfig(scenario="challenge")
MEAN, STD = np.linspace(-.5, .5, 44), np.linspace(.5, 2., 44)


def spread(model, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        model.delta.weight.normal_(std=.3)
        model.collision.weight.mul_(8)
    return model.eval()


def tf(seed=0):
    torch.manual_seed(seed)
    return spread(TransformerWorldModel(mean=MEAN, std=STD, lead_steps=5, d_model=16, layers=2, heads=2,
                                        feedforward=32, context=32), seed + 100)


def gru(seed=0):
    torch.manual_seed(seed)
    return spread(GRUWorldModel(mean=MEAN, std=STD, lead_steps=5), seed + 100)


def episode(lengths=(40, 30), collide=True, seed=3, goals=None):
    layout = challenge_layout(LAYOUT)
    goals = layout["goals"].astype(np.float64) if goals is None else goals
    rng = np.random.default_rng(seed)
    positions, legs = [], []
    for leg, n in enumerate(lengths):
        for i in range(n):
            xy = point_at(layout["paths"][leg], .04 * i) + rng.normal(scale=.03, size=2)
            positions.append([xy[0], xy[1], 1.2 + rng.normal(scale=.02)])
            legs.append(leg)
    positions.append(positions[-1])
    positions = np.asarray(positions, dtype=np.float64)
    total = sum(lengths)
    obs = rng.normal(size=(total, 44)).astype(np.float32)
    nxt = rng.normal(size=(total, 44)).astype(np.float32)
    for t in range(total):
        obs[t, 41:44] = goals[legs[t]] - positions[t]
        nxt[t, 41:44] = goals[legs[t]] - positions[t + 1]          # old goal at a switch, as the env does
    changed = np.zeros(total, dtype=bool)
    edge = 0
    for n in lengths[:-1]:
        edge += n
        changed[edge - 1] = True
    ended = np.zeros(total, dtype=bool)
    ended[-1] = True
    collisions = np.zeros(total, dtype=bool)
    collisions[-1] = collide
    return {"observations": obs, "next_observations": nxt, "actions": rng.uniform(-1, 1, (total, 4)).astype(np.float32),
            "collisions": collisions, "goal_changed": changed, "terminated": ended,
            "truncated": np.zeros(total, dtype=bool), "sensor_validity": np.ones((total, 32), dtype=bool),
            "layout_id": np.array(LAYOUT), "positions": positions, "goals": goals, "scenario": np.array("challenge")}


def planner_hidden(model, inputs, actions):
    planner = CEMPlanner(model, CFG)
    for o, a in zip(inputs, actions):
        planner.observe_transition(o, a)
    return planner.hiddens[0]


def test_horizon_is_the_planners():
    assert pr.HORIZON == MPCConfig().horizon == 10


def test_layout_matches():
    ep = episode()
    assert pr.layout_matches(ep)
    assert not pr.layout_matches(episode(goals=challenge_layout(LAYOUT)["goals"] + 1e-3))
    assert not pr.layout_matches(ep | {"scenario": np.array("sparse")})
    assert not pr.layout_matches({k: v for k, v in ep.items() if k != "goals"})
    assert not pr.layout_matches({k: v for k, v in ep.items() if k != "scenario"})


def test_segment_legs():
    assert pr.segment_legs(episode()) == [(0, 40, 0), (40, 70, 1)]
    assert pr.segment_legs(episode((12, 9, 20))) == [(0, 12, 0), (12, 21, 1), (21, 41, 2)]


def test_substitution_follows_the_route_controller_and_resets_the_arc_per_leg():
    ep = episode()
    layout = challenge_layout(LAYOUT)
    for begin, end, leg in [(0, 40, 0), (40, 70, 1)]:
        observations, subgoals = pr.substituted_observations(ep, begin, end, leg)
        arc = 0.0
        expected = ep["observations"][begin:end].copy()
        for row, tau in enumerate(range(begin, end)):
            s, arc = subgoal(layout["paths"][leg], np.asarray(ep["goals"][leg], dtype=np.float64), ep["positions"][tau], arc)
            np.testing.assert_array_equal(subgoals[row], s)
            expected[row, 41:44] = s - ep["positions"][tau]
        assert observations.dtype == np.float32 and subgoals.dtype == np.float64
        np.testing.assert_array_equal(observations, expected)
        np.testing.assert_array_equal(observations[:, :41], ep["observations"][begin:end, :41])
    # the subgoal really moves (otherwise substitution would be a no-op the test could not see)
    assert np.ptp(pr.substituted_observations(ep, 0, 40, 0)[1][:, 0]) > .1


def test_anchors_regular_and_collision_end():
    got = [(x["t"], x["steps"], x["regular"], x["collision_end"], x["leg"]) for x in pr.anchors(episode())]
    expected = [(t, 10, True, False, 0) for t in range(0, 31, 5)]
    expected += [(t, 10, True, False, 1) for t in (40, 45, 50, 55)]
    expected += [(60, 10, True, True, 1)] + [(t, 70 - t, False, True, 1) for t in range(61, 70)]
    assert got == expected
    no_hit = [(x["t"], x["steps"]) for x in pr.anchors(episode(collide=False))]
    assert no_hit == [(t, 10) for t in range(0, 31, 5)] + [(t, 10) for t in range(40, 61, 5)]
    short = [(x["t"], x["steps"], x["regular"]) for x in pr.anchors(episode((40, 7)))]
    assert short[-7:] == [(t, 47 - t, False) for t in range(40, 47)]


def test_plausible_checks_each_condition():
    previous = torch.zeros(6, 44)
    prediction = torch.ones(6, 44)
    prediction[:, 32:44] = 0.
    risk = torch.full((6,), .1)
    prediction[1, 41] = .61                                   # goal offset jump
    prediction[2, 32] = 4.01                                  # speed
    prediction[3, 5] = -.26                                   # lidar below range
    prediction[4, 7] = CFG.lidar_range + .51                  # lidar above range
    risk[5] = float("nan")
    assert pr.plausible(previous, prediction, risk, CFG).tolist() == [True, False, False, False, False, False]
    prediction[0, 0] = float("nan")
    assert not bool(pr.plausible(previous, prediction, risk, CFG)[0])
    edge = torch.zeros(2, 44)
    edge[0, 41] = .6                                          # exactly .6 is NOT plausible (strict <)
    edge[1, 41] = .59
    assert pr.plausible(torch.zeros(2, 44), edge, torch.zeros(2), CFG).tolist() == [False, True]


class NanLogits:
    def expand_hidden(self, hidden, n, steps):
        return hidden

    def step(self, observation, action, hidden):
        return observation.clone(), torch.full((observation.shape[0],), float("nan")), hidden


def test_nan_risk_becomes_one_and_implausible():
    out = pr.rollout(NanLogits(), None, np.zeros(44, np.float32), np.zeros((3, 4), np.float32), 1., 0., CFG)
    assert out["risks"].tolist() == [1., 1., 1.] and out["plausible"].tolist() == [False, False, False]
    assert np.isnan(out["logits"]).all()


@pytest.mark.parametrize("make", [gru, tf])
@pytest.mark.parametrize("history", [0, 5, 30, 40])
def test_rollout_equals_the_planners_member_rollout(make, history):
    model = make()
    rng = np.random.default_rng(history)
    obs = rng.normal(size=(history + 11, 44)).astype(np.float32)
    act = rng.uniform(-1, 1, (history + 11, 4)).astype(np.float32)
    hidden = planner_hidden(model, obs[:history], act[:history])
    planner = CEMPlanner(model, CFG)
    with torch.inference_mode():
        _, valid, predictions, risks = planner._member_rollout(
            model, hidden, 1.3, -.4, torch.as_tensor(obs[history]), torch.as_tensor(act[history:history + 10])[None], 1, 10)
    ours = pr.rollout(model, hidden, obs[history], act[history:history + 10], 1.3, -.4, CFG)
    np.testing.assert_allclose(ours["predictions"], torch.stack(predictions)[:, 0].numpy(), atol=1e-5)
    np.testing.assert_allclose(ours["risks"], torch.stack(risks)[:, 0].numpy(), atol=1e-6)
    assert bool(np.logical_and.accumulate(ours["plausible"])[-1]) == bool(valid[0])
    assert ours["predictions"].shape == (10, 44) and ours["logits"].shape == (10,)
    np.testing.assert_allclose(1 / (1 + np.exp(-(1.3 * ours["logits"] - .4))), ours["risks"], atol=1e-6)


@pytest.mark.parametrize("keep,history,real", [(None, 30, 22), (None, 5, 5), (None, 40, 22), (5, 30, 5), (5, 3, 3)])
def test_rollout_windows_match_an_explicit_window(keep, history, real):
    model = tf()
    rng = np.random.default_rng(1)
    obs = rng.normal(size=(history + 6, 44)).astype(np.float32)
    act = rng.uniform(-1, 1, (history + 6, 4)).astype(np.float32)
    hidden = planner_hidden(model, obs[:history], act[:history])
    ours = pr.rollout(model, hidden, obs[history], act[history:history + 6], 1., 0., CFG, keep=keep)
    window_obs = [obs[i] for i in range(history - real, history)] + [obs[history]]
    window_act = [act[i] for i in range(history - real, history + 1)]
    for k in range(6):
        with torch.no_grad():
            prediction, logit, _ = ref.reference_outputs(model, torch.as_tensor(np.stack(window_obs))[None],
                                                         torch.as_tensor(np.stack(window_act))[None])
        np.testing.assert_allclose(ours["predictions"][k], prediction[0].numpy(), atol=1e-5)
        np.testing.assert_allclose(ours["logits"][k], logit[0].item(), atol=1e-5)
        window_obs.append(ours["predictions"][k])
        window_act.append(act[history + k + 1] if k + 1 < 6 else act[history])


def test_keep_needs_a_context():
    with pytest.raises(ValueError, match="keep"):
        pr.rollout(gru(), None, np.zeros(44, np.float32), np.zeros((3, 4), np.float32), 1., 0., CFG, keep=5)


@pytest.mark.parametrize("make", [gru, tf])
@pytest.mark.parametrize("mode", ["waypoint", "subgoal"])
def test_replay_equals_the_planner_fed_step_by_step(make, mode):
    model = make()
    ep = episode()
    records = pr.replay(model, ep, mode, 1.3, -.4, CFG)
    assert [r["t"] for r in records] == [x["t"] for x in pr.anchors(ep)]
    for r in records:
        begin, end, leg, t, steps = r["begin"], r["end"], r["leg"], r["t"], r["steps"]
        inputs = ep["observations"][begin:end] if mode == "waypoint" else pr.substituted_observations(ep, begin, end, leg)[0]
        hidden = planner_hidden(model, inputs[:t - begin], ep["actions"][begin:t])
        expected = pr.rollout(model, hidden, inputs[t - begin], ep["actions"][t:t + steps], 1.3, -.4, CFG)
        for key in ("predictions", "logits", "risks"):
            np.testing.assert_allclose(r[key], expected[key], atol=1e-5)
        np.testing.assert_array_equal(r["plausible"], expected["plausible"])
        assert r["h"] == t - begin and len(r["predictions"]) == steps


def test_replay_targets_labels_and_validity():
    ep = episode()
    waypoint = pr.replay(gru(), ep, "waypoint")
    sub = pr.replay(gru(), ep, "subgoal")
    for w, s in zip(waypoint, sub):
        t, steps, begin, leg = w["t"], w["steps"], w["begin"], w["leg"]
        np.testing.assert_array_equal(w["targets"], ep["next_observations"][t:t + steps])
        subgoals = pr.substituted_observations(ep, begin, w["end"], leg)[1]
        shift = (subgoals[t - begin] - ep["goals"][leg]).astype(np.float32)
        np.testing.assert_allclose(s["targets"][:, 41:44], ep["next_observations"][t:t + steps, 41:44] + shift, atol=1e-6)
        np.testing.assert_array_equal(s["targets"][:, :41], ep["next_observations"][t:t + steps, :41])
        np.testing.assert_array_equal(w["labels"], ep["collisions"][t:t + steps])
        assert w["labels"].dtype == bool and w["validity"].shape == (steps, 32)
    assert sum(r["labels"].sum() for r in waypoint) == 10          # the one collision, seen from 10 anchors


@pytest.mark.parametrize("make", [gru, tf])
def test_truncated_history_rebuilds_from_the_last_tokens(make):
    model = make()
    ep = episode((40, 30))
    records = pr.replay(model, ep, "waypoint", truncate=22)
    for r in records:
        t, begin = r["t"], r["begin"]
        start = max(begin, t - 22)
        hidden = planner_hidden(model, ep["observations"][start:t], ep["actions"][start:t])
        expected = pr.rollout(model, hidden, ep["observations"][t], ep["actions"][t:t + r["steps"]], 1., 0., CFG)
        np.testing.assert_allclose(r["predictions"], expected["predictions"], atol=1e-5)
    full = pr.replay(model, ep, "waypoint")
    late = [i for i, r in enumerate(records) if r["h"] > 22]
    assert late and any(not np.allclose(records[i]["predictions"], full[i]["predictions"]) for i in late)


def test_refusals_and_no_mutation():
    ep = episode()
    copy = {k: np.array(v, copy=True) for k, v in ep.items()}
    with pytest.raises(ValueError, match="mode"):
        pr.replay(gru(), ep, "teacher")
    with pytest.raises(ValueError, match="layout"):
        pr.replay(gru(), episode(goals=challenge_layout(LAYOUT)["goals"] + 1e-3), "subgoal")
    pr.replay(tf(), ep, "subgoal", keep=5)
    for k, v in copy.items():
        np.testing.assert_array_equal(ep[k], v)


def test_imagined_logits_pool_every_record():
    model = tf()
    eps = [episode(), episode((25, 30), seed=4)]
    logits, labels = pr.imagined_logits(model, eps, "subgoal", CFG)
    records = [r for ep in eps for r in pr.replay(model, ep, "subgoal", 1., 0., CFG)]
    np.testing.assert_allclose(logits.numpy(), np.concatenate([r["logits"] for r in records]), atol=1e-6)
    np.testing.assert_array_equal(labels, np.concatenate([r["labels"] for r in records]))
    assert logits.dtype == torch.float32 and labels.dtype == bool and labels.sum() == 20
