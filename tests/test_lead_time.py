import importlib.util
import inspect
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig
from dreamnav.model import GRUWorldModel


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lead_time = load("lead_time")


def make_model(seed, lead_steps=None):
    torch.manual_seed(seed)
    model = GRUWorldModel(lead_steps=lead_steps)
    with torch.no_grad():
        model.collision.weight.mul_(8)
        if lead_steps:
            model.lead.weight.mul_(8)
    return model.eval()


def make_episode(length, crash=False, switches=(), seed=0, layout_id=1_000_000):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
    obs[:, :32] = rng.uniform(0.5, 4.0, (length + 1, 32))
    collisions = np.zeros(length, dtype=bool)
    collisions[-1] = crash
    changed = np.zeros(length, dtype=bool)
    changed[list(switches)] = True
    ended = np.zeros(length, dtype=bool)
    ended[-1] = True
    return {"observations": obs[:-1], "next_observations": obs[1:],
            "actions": rng.uniform(-1, 1, (length, 4)).astype(np.float32), "collisions": collisions,
            "goal_changed": changed, "terminated": ended, "truncated": np.zeros(length, dtype=bool),
            "sensor_validity": np.ones((length, 32), dtype=bool), "layout_id": np.array(layout_id)}


def lists(groups):
    return {key: value.tolist() for key, value in groups.items()}


def test_reference_windows_literal():
    crash = make_episode(30, crash=True, switches=[12])              # T = 29
    assert lists(lead_time.reference_windows(crash, 5)) == {"crash": [29], "early": [4, 5, 6, 7, 8], "no_crash": []}
    assert lists(lead_time.reference_windows(crash, 1)) == {"crash": [29], "early": list(range(9)), "no_crash": []}
    assert lists(lead_time.reference_windows(crash, 10)) == {"crash": [29], "early": [], "no_crash": []}
    assert lists(lead_time.reference_windows(crash, 5, far=10))["early"] == list(range(4, 13)) + [17, 18]
    late_switch = make_episode(30, crash=True, switches=[27])
    assert lists(lead_time.reference_windows(late_switch, 5))["crash"] == []      # a switch inside [25, 29)
    assert lists(lead_time.reference_windows(late_switch, 2))["crash"] == [29]    # [28, 29) is clean
    assert lists(lead_time.reference_windows(make_episode(4, crash=True), 5)) == {"crash": [], "early": [], "no_crash": []}
    plain = make_episode(30, switches=[12])
    assert lists(lead_time.reference_windows(plain, 5)) == {"crash": [], "early": [],
                                                            "no_crash": list(range(4, 13)) + list(range(17, 30))}
    assert lead_time.reference_windows(plain, 5)["no_crash"].dtype.kind == "i"
    twice = make_episode(30, crash=True)
    twice["collisions"][10] = True
    middle = make_episode(30)
    middle["collisions"][10] = True
    assert lead_time.reference_windows(twice, 5) is None and lead_time.reference_windows(middle, 5) is None


def slow_scores(model, ep, r, lead):
    s = r - lead + 1
    begin = 0
    for t in range(s):
        if ep["goal_changed"][t]:
            begin = t + 1
    obs, act = torch.as_tensor(ep["observations"]), torch.as_tensor(ep["actions"])
    hidden, probs = None, []
    with torch.inference_mode():
        for t in range(begin, s):
            _, _, hidden = model.step(obs[t:t + 1], act[t:t + 1], hidden)
        current = obs[s:s + 1]
        for j in range(lead):
            if model.lead_steps is None:
                current, logit, hidden = model.step(current, act[s + j:s + j + 1], hidden)
            else:
                current, _, hidden, logit = model.step(current, act[s + j:s + j + 1], hidden, return_lead=True)
            probs.append(float(torch.sigmoid(logit[0])))
    return max(probs), probs[-1]


@pytest.mark.parametrize("lead_steps", [None, 5])
def test_model_scores_match_a_step_by_step_loop(lead_steps):
    torch.set_num_threads(1)
    model = make_model(1, lead_steps)
    episode = make_episode(45, switches=[12, 30], seed=3)
    for lead in (1, 3, 10):
        references = lead_time.reference_windows(episode, lead)["no_crash"]
        assert 0 in references or lead > 1                           # s == 0 is covered at lead 1
        highest, last = lead_time.model_scores(model, episode, references, lead)
        assert highest.dtype == np.float64 and highest.shape == last.shape == references.shape
        expected = np.array([slow_scores(model, episode, int(r), lead) for r in references])
        np.testing.assert_allclose(highest, expected[:, 0], rtol=0, atol=1e-5)
        np.testing.assert_allclose(last, expected[:, 1], rtol=0, atol=1e-5)
        assert highest.std() > 1e-3
    assert np.array_equal(*lead_time.model_scores(model, episode, np.array([20, 40]), 1))   # one step: max is last
    empty = lead_time.model_scores(model, episode, np.array([], dtype=int), 3)
    assert empty[0].shape == (0,) and empty[1].shape == (0,)
    if lead_steps:                                                   # the lead head is the one that is read
        plain = GRUWorldModel()
        plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("lead.")})
        other, _ = lead_time.model_scores(plain.eval(), episode, np.array([20, 40]), 3)
        mine, _ = lead_time.model_scores(model, episode, np.array([20, 40]), 3)
        assert not np.allclose(other, mine, atol=1e-4)


C15 = float(np.cos(np.deg2rad(15)))                                 # rays 8..23 are 15 degrees off the horizontal
S45 = float(np.sin(np.deg2rad(45)))


def rule_episode():
    episode = make_episode(10)
    episode["observations"][:, :32] = 4.0
    episode["observations"][:, 32:38] = 0.0                          # at rest, level, yaw 0
    return episode


def test_rule_scores_literal():
    episode = rule_episode()
    obs = episode["observations"]
    obs[4, 32:35] = [1.0, 0.0, 0.0]                                  # 1 m/s along world +x
    obs[4, 16] = 1.2                                                 # ray 16 (elevation 15, azimuth 0) points ahead: closing cos 15
    obs[4, 20] = 1.0                                                 # ray 20 (azimuth 180) points behind: the shortest range, opening
    obs[0, 32:35] = [0.0, 0.0, -1.0]                                 # s = 0: descending; rays 0..7 point 45 degrees down
    obs[3, :32] = 0.3                                                # the step before s = 4 is not read
    obs[6, 0] = 0.2
    episode["sensor_validity"][6, 0] = False                         # an invalid ray is ignored
    scores = lead_time.rule_scores(episode, np.array([8, 4, 9]), 5)  # s = 4, 0, 5
    assert scores.dtype == np.float64
    # s = 4: ray 16 gives 1.2 - 0.5 cos 15 = 0.717, ray 20 gives 1.0 + 0.5 cos 15; the rev-2 scalar rule gave -1.0 or lower
    assert scores.tolist() == pytest.approx([-(1.2 - C15 * 0.5), -(4.0 - S45 * 0.5), -4.0])
    assert lead_time.rule_scores(episode, np.array([4]), 1).tolist() == pytest.approx([-(1.0 + C15 * 0.1)])   # 0.1 s: ray 20 is the minimum
    assert lead_time.rule_scores(episode, np.array([6]), 1).tolist() == pytest.approx([-4.0])   # s = 6: the 0.2 ray is invalid
    clearance = lead_time.predicted_clearance(obs[4], episode["sensor_validity"][4], 5)
    assert type(clearance) is float and clearance == pytest.approx(1.2 - C15 * 0.5)
    obs[4, 32:35] = [-1.0, 0.0, 0.0]                                 # the other way: ray 20 closes
    assert lead_time.rule_scores(episode, np.array([8]), 5).tolist() == pytest.approx([-(1.0 - C15 * 0.5)])


@pytest.mark.parametrize("euler, velocity, ray, closing", [
    ((0.0, 0.0, np.pi / 2), (0.0, 1.0, 0.0), 16, C15),              # yaw 90: ray 16 points along world +y, 15 degrees up
    ((0.0, np.pi / 12, 0.0), (1.0, 0.0, 0.0), 16, 1.0),             # pitch +15: ray 16 is exactly world +x
    ((-np.pi / 12, 0.0, 0.0), (0.0, 1.0, 0.0), 18, 1.0),            # roll -15: ray 18 (azimuth 90) is exactly world +y
    ((0.0, np.pi / 12, np.pi / 2), (0.0, 1.0, 0.0), 16, 1.0)])      # pitch, then yaw: ray 16 is exactly world +y
def test_rule_rays_turn_with_the_body_and_the_velocity_is_in_the_world_frame(euler, velocity, ray, closing):
    episode = rule_episode()
    episode["observations"][4, 32:35] = velocity
    episode["observations"][4, 35:38] = euler
    episode["observations"][4, ray] = 1.2
    assert lead_time.rule_scores(episode, np.array([8]), 5).tolist() == pytest.approx([-(1.2 - closing * 0.5)], abs=1e-6)


def test_auc_threshold_metrics_and_sparse_alarms_literal():
    assert lead_time.auc([3, 2], [1, 2]) == pytest.approx(0.875)
    assert lead_time.auc([3, 2], [1, 2], positive_weights=[2, 0]) == pytest.approx(1.0)
    assert lead_time.auc([3, 2], [1, 2], positive_weights=[1, 3], negative_weights=[1, 1]) == pytest.approx(6.5 / 8)
    assert lead_time.auc([], [1.0]) is None and lead_time.auc([1.0], []) is None
    assert lead_time.auc([1.0], [1.0], negative_weights=[0]) is None
    assert lead_time.alarm_threshold(np.arange(1, 101)[::-1]) == 95   # 5 of 100 are above
    assert lead_time.alarm_threshold([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == 10
    assert lead_time.alarm_threshold(np.arange(1, 21)) == 19 and lead_time.alarm_threshold([7.0]) == 7.0
    index = lambda *values: np.array(values, dtype=np.int64)
    record = {"crash": (index(0, 1, 2, 3), np.array([.95, .9, .2, 1.0])),
              "early": (index(0, 0, 0, 1, 1, 1, 2, 2, 2, 2), np.arange(1, 11) / 10),
              "no_crash": (index(4, 4, 4, 4, 4, 5, 5, 5, 5, 5), np.full(10, .05)),
              "crash_last": np.array([.5, .1, .3, .7]), "label_violations": 0, "episodes": 6}
    result = lead_time.metrics(record)
    assert [result[k] for k in ("n_crash", "n_early", "n_no_crash")] == [4, 10, 10]
    assert [result[k] for k in ("episodes_crash", "episodes_early", "episodes_no_crash")] == [4, 3, 2]
    assert result["threshold"] == pytest.approx(0.9)                  # sorted pooled controls, index 18 of 20
    assert result["recall"] == 0.5                                    # .95 and 1.0; .9 is not above .9
    assert result["false_alarm_early"] == pytest.approx(0.1) and result["false_alarm_no_crash"] == 0.0
    assert result["auc_early"] == pytest.approx(28.5 / 40) and result["auc_no_crash"] == 1.0
    assert result["crash_last"] == {"n": 4, "p50": pytest.approx(0.4), "p90": pytest.approx(0.64)}
    empty = lead_time.metrics(record | {"crash": (index(), np.array([])), "crash_last": np.array([])})
    assert empty["recall"] is None and empty["auc_early"] is None and empty["crash_last"]["n"] == 0
    sparse = {"no_crash": (index(0, 0, 1, 1, 2), np.array([.1, .95, .2, .3, .99]))}
    assert lead_time.sparse_alarms(sparse, 0.9) == {"windows": 5, "window_alarm_rate": pytest.approx(0.4),
                                                    "episodes": 3, "episode_alarm_rate": pytest.approx(2 / 3)}
    assert lead_time.sparse_alarms(sparse, 0.95)["window_alarm_rate"] == pytest.approx(0.2)   # strict >


def test_build_record_counts_and_values():
    torch.set_num_threads(1)
    model = make_model(1)
    violation = make_episode(30, seed=9)
    violation["collisions"][3] = True
    episodes = [make_episode(40, crash=True, seed=1), make_episode(30, seed=2), violation, make_episode(8, crash=True, seed=4)]
    record = lead_time.build_record(model, episodes, 5)
    assert record["label_violations"] == 1 and record["episodes"] == 4
    assert record["crash"][0].tolist() == [0, 3] and record["crash"][0].dtype == np.int64
    assert record["early"][0].tolist() == [0] * 15 and record["no_crash"][0].tolist() == [1] * 26
    highest, last = lead_time.model_scores(model, episodes[0], np.array([39]), 5)
    assert record["crash"][1][0] == pytest.approx(highest[0], abs=1e-6)
    assert record["crash_last"].tolist() == pytest.approx([last[0], lead_time.model_scores(model, episodes[3], np.array([7]), 5)[1][0]], abs=1e-6)
    early, _ = lead_time.model_scores(model, episodes[0], np.arange(4, 19), 5)
    np.testing.assert_allclose(record["early"][1], early, atol=1e-6)
    rule = lead_time.build_record(None, episodes, 5)
    np.testing.assert_allclose(rule["no_crash"][1], lead_time.rule_scores(episodes[1], np.arange(4, 30), 5))
    np.testing.assert_allclose(rule["crash_last"], rule["crash"][1])


def random_record(seed, episodes=12):
    rng = np.random.default_rng(seed)
    crash = np.arange(0, episodes, 2, dtype=np.int64)
    early = np.repeat(crash, 4)
    return {"crash": (crash, rng.normal(0.5, 1, len(crash))), "early": (early, rng.normal(0, 1, len(early))),
            "no_crash": (np.array([1, 1, 3], dtype=np.int64), rng.normal(0, 1, 3))}


def slow_bootstrap(arm, other, episodes, resamples, seed):
    rng = np.random.default_rng(seed)

    def statistic(records, counts):
        values = [lead_time.auc(np.repeat(r["crash"][1], counts[r["crash"][0]]),
                                np.repeat(r["early"][1], counts[r["early"][0]])) for r in records]
        return None if any(v is None for v in values) else float(np.mean(values))

    kept = []
    for _ in range(resamples):
        counts = np.bincount(rng.integers(0, episodes, episodes), minlength=episodes)
        left, right = statistic(arm, counts), statistic(other, counts)
        if left is not None and right is not None:
            kept.append(left - right)
    return kept


def test_bootstrap_matches_a_literal_resampling():
    arm, other = [random_record(1), random_record(2), random_record(3)], [random_record(4)]
    result = lead_time.bootstrap_difference(arm, other, 12, resamples=200, seed=5)
    kept = slow_bootstrap(arm, other, 12, 200, 5)
    assert result["resamples"] == 200 and result["used"] == len(kept) and 0 < len(kept) <= 200
    assert result["low"] == pytest.approx(np.percentile(kept, 2.5), abs=1e-9)
    assert result["high"] == pytest.approx(np.percentile(kept, 97.5), abs=1e-9)
    point = np.mean([lead_time.auc(r["crash"][1], r["early"][1]) for r in arm]) - lead_time.auc(other[0]["crash"][1], other[0]["early"][1])
    assert result["difference"] == pytest.approx(point, abs=1e-9)
    assert result["excludes_zero"] == (result["low"] > 0 or result["high"] < 0)
    assert lead_time.bootstrap_difference(arm, other, 12, resamples=200, seed=6)["low"] != result["low"]
    same = lead_time.bootstrap_difference(arm, arm, 12, resamples=50, seed=0)
    assert same["difference"] == 0 and same["low"] == 0 and same["high"] == 0 and same["excludes_zero"] is False


def test_verdict_literal():
    good = [{"auc_early": 0.80, "recall": 0.45}, {"auc_early": 0.76, "recall": 0.41}, {"auc_early": 0.75, "recall": 0.40}]
    beats = {"low": 0.01, "high": 0.2}
    arguments = dict(arm_metrics=good, comparison=beats, rule=beats, arm_sparse_rates=[0.02, 0.03, 0.04],
                     baseline_sparse_rate=0.025, arm_auc1=0.86, comparison_auc1=0.88)
    result = lead_time.verdict(**arguments)
    assert result["mean_auc_early"] == pytest.approx(0.77) and result["mean_recall"] == pytest.approx(0.42)
    assert result["mean_sparse_rate"] == pytest.approx(0.03)
    assert [result[k] for k in ("pass_1", "pass_2", "pass_3", "pass_4", "guard_auc1", "passed")] == [True] * 6
    changes = [("pass_1", dict(arm_metrics=[{"auc_early": 0.74, "recall": 0.9}] * 3)),
               ("pass_1", dict(arm_metrics=[{"auc_early": 0.9, "recall": 0.39}] * 3)),
               ("pass_2", dict(comparison={"low": 0.0, "high": 0.2})),
               ("pass_2", dict(comparison={"low": -0.2, "high": -0.1})),
               ("pass_3", dict(rule={"low": -0.01, "high": 0.2})),
               ("pass_4", dict(arm_sparse_rates=[0.02, 0.03, 0.06], baseline_sparse_rate=0.05)),
               ("pass_4", dict(arm_sparse_rates=[0.04, 0.04, 0.04], baseline_sparse_rate=0.02)),
               ("guard_auc1", dict(arm_auc1=0.84))]
    for key, change in changes:
        result = lead_time.verdict(**(arguments | change))
        failed = [k for k in ("pass_1", "pass_2", "pass_3", "pass_4", "guard_auc1") if not result[k]]
        assert failed == [key] and result["passed"] is False


def write_set(root, episodes, split="val"):
    directory = root / split
    directory.mkdir(parents=True)
    for index, episode in enumerate(episodes):
        np.savez(directory / f"episode-{index:06d}.npz", **episode)
    (directory / "manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig()), "split": split}))
    return root


def save(path, seed, lead_steps=None):
    checkpoint = {"model": make_model(seed, lead_steps).state_dict(), "env_config": asdict(EnvConfig()),
                  "train_layout_ids": [0], "val_layout_ids": [1_000_000], "train_transitions": 100}
    torch.save(checkpoint | ({"lead_steps": lead_steps} if lead_steps else {}), path)
    return str(path)


def test_main_writes_the_report(tmp_path):
    torch.set_num_threads(1)
    challenge_episodes = [make_episode(45, crash=True, seed=i) for i in range(4)] + [make_episode(30, seed=10)]
    challenge = write_set(tmp_path / "challenge", challenge_episodes)
    sparse = write_set(tmp_path / "sparse", [make_episode(30, seed=20), make_episode(30, seed=21)])
    transfer = write_set(tmp_path / "transfer", [make_episode(45, crash=True, seed=30), make_episode(30, seed=31)])
    baseline, other = save(tmp_path / "base.pt", 1), save(tmp_path / "other.pt", 2)
    arm = [save(tmp_path / "arm0.pt", 3, 5), save(tmp_path / "arm1.pt", 4, 5)]
    common = ["--challenge", str(challenge), "--sparse", str(sparse), "--transfer", str(transfer),
              "--leads", "1", "5", "--gated-lead", "5"]
    assert lead_time.main(["--worlds", baseline, "--output", str(tmp_path / "base.json")] + common) == 0
    base = json.loads((tmp_path / "base.json").read_text())
    assert base["leads"] == [1, 5] and base["gated_lead"] == 5 and base["split"] == "val"
    assert base["counts"]["challenge"] == {"episodes": 5, "crash_episodes": 4, "no_crash_episodes": 1, "label_violations": 0}
    assert set(base["models"]) == {baseline} and base["models"][baseline]["head"] == "collision"
    assert "verdict" not in base and set(base["bootstrap"]) == {"rule"}
    model = make_model(1)
    record = lead_time.build_record(model, challenge_episodes, 5)
    expected = lead_time.metrics(record)
    got = base["models"][baseline]["challenge"]["5"]
    assert got["n_crash"] == 4 and got["n_early"] == 4 * 20 and got["n_no_crash"] == 26
    for key in ("auc_early", "auc_no_crash", "threshold", "recall"):
        assert got[key] == pytest.approx(expected[key], abs=1e-6)
    sparse_record = lead_time.build_record(model, [make_episode(30, seed=20), make_episode(30, seed=21)], 5)
    assert base["models"][baseline]["sparse"]["5"] == pytest.approx(lead_time.sparse_alarms(sparse_record, expected["threshold"]), abs=1e-6)
    assert set(base["models"][baseline]["transfer"]) == {"5"} and set(base["rule"]["challenge"]) == {"1", "5"}
    rule = lead_time.metrics(lead_time.build_record(None, challenge_episodes, 5))
    assert base["rule"]["challenge"]["5"]["auc_early"] == pytest.approx(rule["auc_early"], abs=1e-9)
    assert lead_time.main(["--worlds", *arm, "--compare", baseline, other, "--baseline-json", str(tmp_path / "base.json"),
                           "--output", str(tmp_path / "arm.json")] + common) == 0
    report = json.loads((tmp_path / "arm.json").read_text())
    assert list(report["models"]) == arm + [baseline, other]
    assert [report["models"][path]["head"] for path in arm] == ["lead", "lead"]
    assert set(report["bootstrap"]) == {"rule", "comparison"} and report["bootstrap"]["rule"]["resamples"] == 2000
    verdict = report["verdict"]
    assert set(verdict) == {"mean_auc_early", "mean_recall", "mean_sparse_rate", "pass_1", "pass_2", "pass_3",
                            "pass_4", "guard_auc1", "passed"}
    aucs = [report["models"][path]["challenge"]["5"]["auc_early"] for path in arm]
    assert verdict["mean_auc_early"] == pytest.approx(np.mean(aucs))
    assert verdict["pass_2"] == (report["bootstrap"]["comparison"]["low"] > 0)
    with pytest.raises(ValueError, match="already exists"):
        lead_time.main(["--worlds", baseline, "--output", str(tmp_path / "base.json")] + common)
    with pytest.raises(ValueError, match="one model"):
        lead_time.main(["--worlds", *arm, "--compare", baseline, "--baseline-json", str(tmp_path / "arm.json"),
                        "--output", str(tmp_path / "x.json")] + common)


@pytest.mark.parametrize("lead_steps", [None, 5])
def test_history_longer_than_a_training_window(lead_steps):
    torch.set_num_threads(1)
    model = make_model(1, lead_steps)
    with torch.no_grad():
        model.gru.bias_hh_l0[128:256] += 3.0                         # slow update gate: the state remembers ~20 steps
    episode = make_episode(80, seed=4)                               # no switch: up to 79 steps of history
    references = np.array([40, 60, 79])
    highest, last = lead_time.model_scores(model, episode, references, 3)
    expected = np.array([slow_scores(model, episode, int(r), 3) for r in references])
    np.testing.assert_allclose(highest, expected[:, 0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(last, expected[:, 1], rtol=0, atol=1e-6)
    # the check has teeth only if a 32-step history gives a different score
    obs, act = torch.as_tensor(episode["observations"]), torch.as_tensor(episode["actions"])
    with torch.inference_mode():
        hidden = None
        for t in range(77 - 32, 77):
            _, _, hidden = model.step(obs[t:t + 1], act[t:t + 1], hidden)
        current, probs = obs[77:78], []
        for j in range(3):
            out = model.step(current, act[77 + j:78 + j], hidden, **({"return_lead": True} if lead_steps else {}))
            current, hidden = out[0], out[2]
            probs.append(float(torch.sigmoid(out[3 if lead_steps else 1][0])))
    assert abs(max(probs) - expected[2, 0]) > 1e-5


def test_bootstrap_skips_resamples_without_a_crash_or_control():
    rng = np.random.default_rng(0)
    record = {"crash": (np.array([0]), rng.normal(1, 1, 1)), "early": (np.array([0, 1, 1]), rng.normal(0, 1, 3)),
              "no_crash": (np.array([2]), rng.normal(0, 1, 1))}
    other = {"crash": (np.array([0]), rng.normal(0, 1, 1)), "early": (np.array([0, 1, 1]), rng.normal(0, 1, 3)),
             "no_crash": (np.array([2]), rng.normal(0, 1, 1))}
    result = lead_time.bootstrap_difference([record], [other], 3, resamples=300, seed=1)
    kept = slow_bootstrap([record], [other], 3, 300, 1)
    assert result["used"] == len(kept) and 150 < len(kept) < 250     # episode 0 is missing in (2/3)^3 = 30 %
    assert result["low"] == pytest.approx(np.percentile(kept, 2.5), abs=1e-9)
    assert result["high"] == pytest.approx(np.percentile(kept, 97.5), abs=1e-9)


def test_verdict_boundaries():
    arguments = dict(arm_metrics=[{"auc_early": 0.75, "recall": 0.40}], comparison={"low": 0.01, "high": 0.2},
                     rule={"low": 0.01, "high": 0.2}, arm_sparse_rates=[0.05], baseline_sparse_rate=0.05,
                     arm_auc1=0.5, comparison_auc1=0.5)
    result = lead_time.verdict(**arguments)
    assert result["pass_1"] is True and result["pass_4"] is True and result["passed"] is True


def test_main_feeds_the_verdict_and_the_bootstrap_with_the_right_numbers(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    challenge_episodes = [make_episode(45, crash=True, seed=i) for i in range(4)] + [make_episode(30, seed=10)]
    sparse_episodes = [make_episode(30, seed=20), make_episode(30, seed=21)]
    challenge = write_set(tmp_path / "challenge", challenge_episodes)
    sparse = write_set(tmp_path / "sparse", sparse_episodes)
    baseline, other = save(tmp_path / "base.pt", 1), save(tmp_path / "other.pt", 2)
    arm = [save(tmp_path / "arm0.pt", 3, 5), save(tmp_path / "arm1.pt", 4, 5)]
    common = ["--challenge", str(challenge), "--sparse", str(sparse), "--leads", "1", "3", "--gated-lead", "5"]
    assert lead_time.main(["--worlds", baseline, "--output", str(tmp_path / "base.json")] + common) == 0
    base = json.loads((tmp_path / "base.json").read_text())
    assert base["leads"] == [1, 3, 5]                                # the gated lead is added at the end
    assert "transfer" not in base["counts"] and "transfer" not in base["models"][baseline]
    rule_record = lead_time.build_record(None, challenge_episodes, 5)
    rule = lead_time.metrics(rule_record)
    assert base["rule"]["sparse"]["5"] == pytest.approx(
        lead_time.sparse_alarms(lead_time.build_record(None, sparse_episodes, 5), rule["threshold"]), abs=1e-9)
    real, seen = lead_time.verdict, []

    def spy(*args, **kwargs):
        seen.append(inspect.signature(real).bind(*args, **kwargs).arguments)
        return real(*args, **kwargs)

    monkeypatch.setattr(lead_time, "verdict", spy)
    assert lead_time.main(["--worlds", *arm, "--compare", baseline, other, "--baseline-json", str(tmp_path / "base.json"),
                           "--output", str(tmp_path / "arm.json")] + common) == 0
    report = json.loads((tmp_path / "arm.json").read_text())
    models = {baseline: make_model(1), other: make_model(2), arm[0]: make_model(3, 5), arm[1]: make_model(4, 5)}
    records = {path: lead_time.build_record(model, challenge_episodes, 5) for path, model in models.items()}
    expected_rule = lead_time.bootstrap_difference([records[p] for p in arm], [rule_record], 5)
    expected_comparison = lead_time.bootstrap_difference([records[p] for p in arm], [records[baseline], records[other]], 5)
    assert expected_rule != expected_comparison
    assert report["bootstrap"]["rule"] == pytest.approx(expected_rule, abs=1e-6)
    assert report["bootstrap"]["comparison"] == pytest.approx(expected_comparison, abs=1e-6)
    at_one = lead_time.bootstrap_difference([lead_time.build_record(models[p], challenge_episodes, 1) for p in arm],
                                            [lead_time.build_record(None, challenge_episodes, 1)], 5)
    assert at_one["difference"] != pytest.approx(expected_rule["difference"], abs=1e-6)
    (call,) = seen
    at = lambda path, lead, name, key: report["models"][path][name][str(lead)][key]
    assert call["arm_metrics"] == [report["models"][p]["challenge"]["5"] for p in arm]
    assert call["comparison"] == pytest.approx(expected_comparison, abs=1e-6)
    assert call["rule"] == pytest.approx(expected_rule, abs=1e-6)
    assert list(call["arm_sparse_rates"]) == [at(p, 5, "sparse", "window_alarm_rate") for p in arm]
    assert call["baseline_sparse_rate"] == base["models"][baseline]["sparse"]["5"]["window_alarm_rate"]
    assert call["arm_auc1"] == pytest.approx(np.mean([at(p, 1, "challenge", "auc_early") for p in arm]))
    assert call["comparison_auc1"] == pytest.approx(np.mean([at(p, 1, "challenge", "auc_early") for p in (baseline, other)]))
    # the fixture separates the readings a wrong main could take
    assert call["arm_auc1"] != pytest.approx(np.mean([at(p, 5, "challenge", "auc_early") for p in arm]))
    assert call["baseline_sparse_rate"] != base["models"][baseline]["sparse"]["1"]["window_alarm_rate"]
    assert list(call["arm_sparse_rates"]) != [at(p, 5, "sparse", "window_alarm_rate") for p in (baseline, other)]


def test_main_refuses_a_set_recorded_with_another_env_config(tmp_path):
    challenge = write_set(tmp_path / "challenge", [make_episode(45, crash=True, seed=0), make_episode(30, seed=1)])
    sparse = write_set(tmp_path / "sparse", [make_episode(30, seed=2)])
    (tmp_path / "sparse/val/manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig(max_speed_xy=0.5))}))
    with pytest.raises(ValueError):
        lead_time.main(["--worlds", save(tmp_path / "w.pt", 1), "--challenge", str(challenge), "--sparse", str(sparse),
                        "--leads", "1", "--gated-lead", "1", "--output", str(tmp_path / "o.json")])
    assert not (tmp_path / "o.json").exists()


def test_score_arrays_are_float64_and_index_arrays_int64():
    torch.set_num_threads(1)
    model = make_model(1)
    episodes = [make_episode(40, crash=True, seed=1), make_episode(30, seed=2)]
    highest, last = lead_time.model_scores(model, episodes[0], np.array([10, 39]), 3)
    assert highest.dtype == np.float64 and last.dtype == np.float64
    for record in (lead_time.build_record(model, episodes, 5), lead_time.build_record(None, episodes, 5)):
        for key in ("crash", "early", "no_crash"):
            assert record[key][0].dtype == np.int64 and record[key][1].dtype == np.float64
        assert record["crash_last"].dtype == np.float64
    assert type(lead_time.auc([3, 2], [1, 2])) is float
    assert type(lead_time.alarm_threshold([1, 2, 3])) is float


def test_predicted_clearance_is_float64_unclipped_and_signed():
    observation = np.zeros(44)
    observation[:32] = 6.0                                           # beyond the sensor range: not clipped
    valid = np.ones(32, dtype=bool)
    assert lead_time.predicted_clearance(observation, valid, 5) == 6.0
    observation[3] = 1.0 + 1e-10                                     # float32 would round this to 1.0
    assert lead_time.predicted_clearance(observation, valid, 5) == 1.0 + 1e-10
    observation[:32] = 4.0
    observation[16] = 0.2
    observation[32:35] = [1.0, 0.0, 0.0]                             # closing cos 15 on ray 16 for 0.5 s: past the obstacle
    assert 0.2 - C15 * 0.5 < -0.25
    assert lead_time.predicted_clearance(observation, valid, 5) == pytest.approx(0.2 - C15 * 0.5)   # negative, no clamp


def test_alarm_threshold_rounds_the_rank_up():
    assert lead_time.alarm_threshold(np.arange(1, 12)) == 11         # rank ceil(10.45) = 11, not round(10.45) = 10
    assert lead_time.alarm_threshold(np.arange(1, 41)) == 38


def test_metrics_with_one_control_group_or_none():
    index = lambda *values: np.array(values, dtype=np.int64)
    none = (index(), np.array([]))
    record = {"crash": (index(0, 0, 1), np.array([.95, .5, .7])), "early": (index(0, 0), np.array([.6, .8])),
              "no_crash": none, "crash_last": np.array([.5, .1, .3])}
    only_early = lead_time.metrics(record)
    assert only_early["threshold"] == pytest.approx(0.8) and only_early["recall"] == pytest.approx(1 / 3)
    assert only_early["false_alarm_early"] == 0.0 and only_early["false_alarm_no_crash"] is None
    assert only_early["auc_no_crash"] is None and only_early["n_crash"] == 3
    assert only_early["episodes_crash"] == 2                         # distinct episodes, not windows
    only_plain = lead_time.metrics(record | {"early": none, "no_crash": (index(2, 2), np.array([.6, .8]))})
    assert only_plain["threshold"] == pytest.approx(0.8) and only_plain["recall"] == pytest.approx(1 / 3)
    assert only_plain["false_alarm_early"] is None and only_plain["false_alarm_no_crash"] == 0.0
    bare = lead_time.metrics(record | {"early": none})               # no control at all
    assert bare["threshold"] is None and bare["recall"] is None
    assert bare["false_alarm_early"] is None and bare["false_alarm_no_crash"] is None
    assert bare["auc_early"] is None and bare["auc_no_crash"] is None and bare["n_crash"] == 3
    empty = lead_time.metrics(record | {"crash": none, "crash_last": np.array([])})
    assert empty["crash_last"] == {"n": 0, "p50": None, "p90": None}


def test_sparse_alarms_empty_and_repeated_alarm_episodes():
    index = lambda *values: np.array(values, dtype=np.int64)
    assert lead_time.sparse_alarms({"no_crash": (index(), np.array([]))}, 0.5) == {
        "windows": 0, "window_alarm_rate": None, "episodes": 0, "episode_alarm_rate": None}
    record = {"no_crash": (index(0, 0, 0, 1, 2, 2), np.array([.9, .8, .1, .2, .3, .7]))}
    assert lead_time.sparse_alarms(record, 0.5) == {"windows": 6, "window_alarm_rate": pytest.approx(0.5),
                                                    "episodes": 3, "episode_alarm_rate": pytest.approx(2 / 3)}


def test_bootstrap_edges():
    index = lambda *values: np.array(values, dtype=np.int64)

    def record(crash, early):
        return {"crash": (index(0, 1), np.array(crash, dtype=float)),
                "early": (index(0, 0, 1, 1), np.array(early, dtype=float)), "no_crash": (index(), np.array([]))}

    high, low = record([3, 4], [1, 2, 1, 2]), record([0, 0], [1, 2, 1, 2])   # AUC 1 and AUC 0 under every resample
    better = lead_time.bootstrap_difference([high], [low], 2, resamples=50)
    assert better == {"difference": 1.0, "low": 1.0, "high": 1.0, "resamples": 50, "used": 50, "excludes_zero": True}
    worse = lead_time.bootstrap_difference([low], [high], 2, resamples=50)
    assert worse["low"] == -1.0 and worse["high"] == -1.0 and worse["excludes_zero"] is True
    nothing = lead_time.bootstrap_difference([high], [low], 2, resamples=0)
    assert nothing == {"difference": 1.0, "low": None, "high": None, "resamples": 0, "used": 0, "excludes_zero": False}
    no_early = high | {"early": (index(), np.array([]))}
    unusable = lead_time.bootstrap_difference([high, no_early], [low], 2, resamples=20)
    assert unusable == {"difference": None, "low": None, "high": None, "resamples": 20, "used": 0, "excludes_zero": False}
    one = {"crash": (index(0), np.array([1.0])), "early": (index(0, 1), np.array([0.0, 0.5])),
           "no_crash": (index(), np.array([]))}
    partial = lead_time.bootstrap_difference([one], [one], 3, resamples=100, seed=2)
    assert partial["resamples"] == 100 and 0 < partial["used"] < 100
    arm, other = [random_record(1)], [random_record(4)]
    default = lead_time.bootstrap_difference(arm, other, 12, resamples=50)
    assert default == lead_time.bootstrap_difference(arm, other, 12, resamples=50, seed=0)   # the default seed is 0
    assert default["low"] != lead_time.bootstrap_difference(arm, other, 12, resamples=50, seed=1)["low"]


def test_verdict_edges():
    arguments = dict(arm_metrics=[{"auc_early": 0.80, "recall": 0.45}], comparison={"low": 0.01, "high": 0.2},
                     rule={"low": 0.01, "high": 0.2}, arm_sparse_rates=[0.01], baseline_sparse_rate=0.0,
                     arm_auc1=0.0, comparison_auc1=0.03)
    result = lead_time.verdict(**arguments)                          # pass_4 and the guard are exactly on their limits
    assert result["pass_4"] is True and result["guard_auc1"] is True and result["passed"] is True
    assert lead_time.verdict(**(arguments | dict(arm_auc1=0.855, comparison_auc1=0.88)))["guard_auc1"] is True
    missing = {"low": None, "high": None}
    changes = [("pass_1", dict(arm_metrics=[{"auc_early": 0.745, "recall": 0.45}])),
               ("pass_1", dict(arm_metrics=[{"auc_early": 0.80, "recall": 0.395}])),
               ("pass_2", dict(comparison=missing)),
               ("pass_3", dict(rule={"low": 0.0, "high": 0.2})),
               ("pass_3", dict(rule=missing)),
               ("pass_4", dict(baseline_sparse_rate=None)),
               ("guard_auc1", dict(arm_auc1=None)),
               ("guard_auc1", dict(comparison_auc1=None))]
    for key, change in changes:
        result = lead_time.verdict(**(arguments | change))
        failed = [k for k in ("pass_1", "pass_2", "pass_3", "pass_4", "guard_auc1") if not result[k]]
        assert failed == [key] and result["passed"] is False


def test_main_default_leads_another_split_counts_and_transfer(tmp_path):
    violation = make_episode(30, seed=9)
    violation["collisions"][3] = True
    challenge_episodes = [make_episode(45, crash=True, seed=0), make_episode(45, crash=True, seed=1),
                          make_episode(30, seed=10), violation]
    sparse_episodes = [make_episode(30, seed=20), make_episode(30, seed=21), make_episode(45, crash=True, seed=22)]
    sparse_episodes[0]["observations"][:, :32] *= 0.8                # closer walls: some rule alarms on the sparse set
    transfer_episodes = [make_episode(45, crash=True, seed=30), make_episode(30, seed=31)]
    challenge = write_set(tmp_path / "challenge", challenge_episodes, "test")
    sparse = write_set(tmp_path / "sparse", sparse_episodes, "test")
    transfer = write_set(tmp_path / "transfer", transfer_episodes, "test")
    for name, seed in (("challenge", 50), ("sparse", 51), ("transfer", 52)):   # a val split that must not be read
        write_set(tmp_path / name, [make_episode(30, seed=seed)], "val")
    world = save(tmp_path / "w.pt", 1)
    torch.set_num_threads(2)
    assert lead_time.main(["--worlds", world, "--challenge", str(challenge), "--sparse", str(sparse),
                           "--transfer", str(transfer), "--split", "test", "--gated-lead", "5",
                           "--output", str(tmp_path / "o.json")]) == 0
    assert torch.get_num_threads() == 1
    report = json.loads((tmp_path / "o.json").read_text())
    assert report["split"] == "test" and report["leads"] == [1, 3, 5, 10] and report["gated_lead"] == 5
    assert report["counts"] == {
        "challenge": {"episodes": 4, "crash_episodes": 2, "no_crash_episodes": 1, "label_violations": 1},
        "sparse": {"episodes": 3, "crash_episodes": 1, "no_crash_episodes": 2, "label_violations": 0},
        "transfer": {"episodes": 2, "crash_episodes": 1, "no_crash_episodes": 1, "label_violations": 0}}
    assert set(report["models"][world]["challenge"]) == set(report["rule"]["sparse"]) == {"1", "3", "5", "10"}
    assert set(report["models"][world]["transfer"]) == set(report["rule"]["transfer"]) == {"5"}
    model = make_model(1)
    keys = ("n_crash", "n_early", "n_no_crash", "auc_early", "auc_no_crash", "threshold", "recall")
    for got, scorer in ((report["models"][world]["transfer"]["5"], model), (report["rule"]["transfer"]["5"], None)):
        expected = lead_time.metrics(lead_time.build_record(scorer, transfer_episodes, 5))
        assert [got[k] for k in ("n_crash", "n_early", "n_no_crash")] == [1, 20, 26]
        assert {k: got[k] for k in keys} == pytest.approx({k: expected[k] for k in keys}, abs=1e-6)
    thresholds = {lead: lead_time.metrics(lead_time.build_record(None, challenge_episodes, lead))["threshold"] for lead in (1, 5)}
    at_one = lead_time.build_record(None, sparse_episodes, 1)
    assert report["rule"]["sparse"]["1"] == pytest.approx(lead_time.sparse_alarms(at_one, thresholds[1]), abs=1e-9)
    # the rule's sparse rate at lead 1 uses the lead-1 threshold; the gated one gives another rate
    assert lead_time.sparse_alarms(at_one, thresholds[5]) != pytest.approx(lead_time.sparse_alarms(at_one, thresholds[1]), abs=1e-9)


def test_main_checks_every_set_and_every_checkpoint(tmp_path):
    other_config = {"env_config": asdict(EnvConfig(max_speed_xy=0.5))}
    good = save(tmp_path / "good.pt", 1)
    bad = str(tmp_path / "bad.pt")
    torch.save({"model": make_model(2).state_dict(), "train_layout_ids": [0], "val_layout_ids": [1_000_000],
                "train_transitions": 100} | other_config, bad)

    def sets(root):
        challenge = write_set(root / "challenge", [make_episode(45, crash=True, seed=0), make_episode(30, seed=1)])
        sparse = write_set(root / "sparse", [make_episode(30, seed=2)])
        transfer = write_set(root / "transfer", [make_episode(45, crash=True, seed=3), make_episode(30, seed=4)])
        return ["--challenge", str(challenge), "--sparse", str(sparse), "--transfer", str(transfer),
                "--leads", "1", "--gated-lead", "1", "--output", str(root / "o.json")]

    for name in ("challenge", "transfer"):                           # the sparse set is covered above
        common = sets(tmp_path / name)
        (tmp_path / name / name / "val/manifest.json").write_text(json.dumps(other_config))
        with pytest.raises(ValueError):
            lead_time.main(["--worlds", good] + common)
        assert not (tmp_path / name / "o.json").exists()
    for flags in (["--worlds", good, bad], ["--worlds", good, "--compare", bad]):   # not only the first checkpoint
        common = sets(tmp_path / f"checkpoint{len(flags)}")
        with pytest.raises(ValueError):
            lead_time.main(flags + common)
        assert not (tmp_path / f"checkpoint{len(flags)}" / "o.json").exists()


def test_main_argument_rules(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    challenge = write_set(tmp_path / "challenge", [make_episode(45, crash=True, seed=0), make_episode(45, crash=True, seed=1),
                                                   make_episode(30, seed=2)])
    sparse = write_set(tmp_path / "sparse", [make_episode(30, seed=3)])
    world, other = save(tmp_path / "w.pt", 1), save(tmp_path / "other.pt", 2)
    sets = ["--challenge", str(challenge), "--sparse", str(sparse)]
    (tmp_path / "base.json").write_text(json.dumps({"models": {"only": {}}}))
    with pytest.raises(ValueError, match="lead 1"):                  # the guard needs lead 1, said before any scoring
        lead_time.main(["--worlds", world, "--compare", other, "--baseline-json", str(tmp_path / "base.json"),
                        "--leads", "3", "--gated-lead", "3", "--output", str(tmp_path / "guard.json")] + sets)
    assert not (tmp_path / "guard.json").exists()
    # without a baseline file there is no verdict, and lead 1 is not needed
    assert lead_time.main(["--worlds", world, "--compare", other, "--leads", "3", "--gated-lead", "3",
                           "--output", str(tmp_path / "plain.json")] + sets) == 0
    report = json.loads((tmp_path / "plain.json").read_text())
    assert report["leads"] == [3] and "verdict" not in report and set(report["bootstrap"]) == {"rule", "comparison"}
    with pytest.raises(SystemExit):
        lead_time.main(["--worlds", world, "--leads", "1", "--output", str(tmp_path / "a.json")] + sets)
    with pytest.raises(SystemExit):
        lead_time.main(["--worlds", world, "--leads", "1", "--gated-lead", "1"] + sets)
    assert not (tmp_path / "a.json").exists() and not (tmp_path / "lead_time.json").exists()


def x_index(*values):
    return np.array(values, dtype=np.int64)


def x_violation(seed):
    episode = make_episode(30, seed=seed)
    episode["collisions"][3] = True                                  # a collision that is not on the last step
    return episode


def x_far(episode):
    episode["observations"][:, :32] += 10.0                          # every range 10 m longer: the rule never alarms
    return episode


def x_bad_checkpoint(path):
    torch.save({"model": make_model(2).state_dict(), "env_config": asdict(EnvConfig(max_speed_xy=0.5)),
                "train_layout_ids": [0], "val_layout_ids": [1_000_000], "train_transitions": 100}, path)
    return str(path)


def test_x_score_arrays_are_int64_and_float64():
    torch.set_num_threads(1)
    model = make_model(1)
    episodes = [make_episode(40, crash=True, seed=1), make_episode(30, seed=2)]
    highest, last = lead_time.model_scores(model, episodes[0], np.array([10, 39]), 3)
    assert highest.dtype == np.float64 and last.dtype == np.float64
    for scorer in (model, None):
        record = lead_time.build_record(scorer, episodes, 5)
        for key in ("crash", "early", "no_crash"):
            assert record[key][0].dtype == np.int64 and record[key][1].dtype == np.float64
            assert record[key][0].size == record[key][1].size > 0
        assert record["crash_last"].dtype == np.float64


def test_x_rule_is_float64_reads_validity_at_s_and_raises_without_a_valid_ray():
    episode = rule_episode()                                         # every range 4.0, at rest, level
    observation = episode["observations"][4].astype(np.float64)
    observation[5] = 1.000000001                                     # lost in float32
    clearance = lead_time.predicted_clearance(observation, np.ones(32, dtype=bool), 5)
    assert abs(clearance - 1.000000001) < 1e-12
    episode["observations"][4, 3] = 1.0                              # s = 4 for r = 8, lead 5
    episode["sensor_validity"][8, 3] = False                         # validity at r is not the one that counts
    assert lead_time.rule_scores(episode, np.array([8]), 5).tolist() == pytest.approx([-1.0])
    episode["observations"][5, 7] = 0.5                              # s = 5 for r = 9
    episode["sensor_validity"][5, 7] = False                         # invalid at s, valid at r
    assert lead_time.rule_scores(episode, np.array([9]), 5).tolist() == pytest.approx([-4.0])
    with pytest.raises(ValueError):
        lead_time.predicted_clearance(observation, np.zeros(32, dtype=bool), 5)
    episode["sensor_validity"][2] = False
    with pytest.raises(ValueError):
        lead_time.rule_scores(episode, np.array([6]), 5)             # s = 2 has no valid ray: no substitute


def test_x_alarm_threshold_rounds_the_index_up():
    assert lead_time.alarm_threshold(np.arange(1, 13)) == 12         # 0.95 * 12 = 11.4 -> the 12th value: none above
    assert lead_time.alarm_threshold(np.arange(1, 12)) == 11         # 0.95 * 11 = 10.45 -> the 11th value
    assert lead_time.alarm_threshold(np.arange(1, 42)) == 39         # 0.95 * 41 = 38.95 -> the 39th value: 2 of 41 above


def test_x_metrics_distinct_episodes_percentiles_and_empty_groups():
    record = {"crash": (x_index(0, 1, 7), np.array([.9, .2, .6])),
              "early": (x_index(0, 0, 7), np.array([.1, .5, .3])),
              "no_crash": (x_index(3), np.array([.4])),
              "crash_last": np.array([.1, .2, .9]), "label_violations": 0, "episodes": 8}
    result = lead_time.metrics(record)
    assert [result[k] for k in ("episodes_crash", "episodes_early", "episodes_no_crash")] == [3, 2, 1]
    assert result["threshold"] == pytest.approx(0.5)                  # 4 controls: the 4th
    assert result["recall"] == pytest.approx(2 / 3) and result["false_alarm_early"] == 0.0
    assert result["crash_last"] == {"n": 3, "p50": pytest.approx(0.2), "p90": pytest.approx(0.76)}   # the mean is 0.4
    no_control = lead_time.metrics(record | {"early": (x_index(), np.array([])), "no_crash": (x_index(), np.array([]))})
    assert no_control["threshold"] is None and no_control["n_early"] == 0 and no_control["n_no_crash"] == 0
    assert no_control["recall"] is None and no_control["false_alarm_early"] is None and no_control["false_alarm_no_crash"] is None
    assert no_control["auc_early"] is None and no_control["auc_no_crash"] is None
    assert no_control["crash_last"]["p50"] == pytest.approx(0.2)
    no_crash_window = lead_time.metrics(record | {"crash": (x_index(), np.array([])), "crash_last": np.array([])})
    assert no_crash_window["crash_last"] == {"n": 0, "p50": None, "p90": None}
    assert no_crash_window["threshold"] == pytest.approx(0.5) and no_crash_window["false_alarm_no_crash"] == 0.0


def test_x_sparse_alarms_counts_distinct_episodes_and_handles_no_window():
    record = {"no_crash": (x_index(0, 0, 5, 5, 9), np.array([.95, .99, .2, .3, .1]))}   # both alarms in episode 0
    assert lead_time.sparse_alarms(record, 0.9) == {"windows": 5, "window_alarm_rate": pytest.approx(0.4),
                                                    "episodes": 3, "episode_alarm_rate": pytest.approx(1 / 3)}
    empty = {"no_crash": (x_index(), np.array([]))}
    assert lead_time.sparse_alarms(empty, 0.9) == {"windows": 0, "window_alarm_rate": None,
                                                   "episodes": 0, "episode_alarm_rate": None}


def test_x_bootstrap_literal_intervals_and_empty_cases():
    none = (x_index(), np.array([]))
    good = {"crash": (x_index(0), np.array([1.0])), "early": (x_index(1, 1), np.array([.25, .5])), "no_crash": none}   # AUC 1
    bad = {"crash": (x_index(0), np.array([0.0])), "early": (x_index(1, 1), np.array([.25, .5])), "no_crash": none}    # AUC 0
    better = lead_time.bootstrap_difference([good], [bad], 3, resamples=60)
    assert 0 < better["used"] < 60                                    # episode 0 or 1 is missing in over half the draws
    assert better == {"difference": 1.0, "low": 1.0, "high": 1.0, "resamples": 60, "used": better["used"], "excludes_zero": True}
    worse = lead_time.bootstrap_difference([bad], [good], 3, resamples=60)
    assert worse == {"difference": -1.0, "low": -1.0, "high": -1.0, "resamples": 60, "used": better["used"], "excludes_zero": True}
    assert lead_time.bootstrap_difference([good], [bad], 3, resamples=0) == {
        "difference": 1.0, "low": None, "high": None, "resamples": 0, "used": 0, "excludes_zero": False}
    no_early = good | {"early": none}                                 # no AUC at all on this side
    nothing = {"difference": None, "low": None, "high": None, "resamples": 20, "used": 0, "excludes_zero": False}
    assert lead_time.bootstrap_difference([no_early], [bad], 3, resamples=20) == nothing
    assert lead_time.bootstrap_difference([bad], [no_early], 3, resamples=20) == nothing
    assert lead_time.bootstrap_difference([good, no_early], [bad], 3, resamples=20) == nothing
    arm, other = [random_record(1), random_record(2)], [random_record(4)]
    default = lead_time.bootstrap_difference(arm, other, 12, resamples=50)
    assert default == lead_time.bootstrap_difference(arm, other, 12, resamples=50, seed=0)      # the default seed is 0
    assert default["low"] != lead_time.bootstrap_difference(arm, other, 12, resamples=50, seed=1)["low"]


def test_x_verdict_more_literal_cases():
    beats = {"low": 0.01, "high": 0.2}
    arguments = dict(arm_metrics=[{"auc_early": 0.80, "recall": 0.45}] * 3, comparison=beats, rule=beats,
                     arm_sparse_rates=[0.02, 0.03, 0.04], baseline_sparse_rate=0.025, arm_auc1=0.86, comparison_auc1=0.88)
    keys = ("pass_1", "pass_2", "pass_3", "pass_4", "guard_auc1")
    assert all(lead_time.verdict(**arguments)[k] for k in keys)
    fails = [("pass_3", dict(rule={"low": -0.2, "high": -0.1})),      # significantly worse than the rule
             ("pass_3", dict(rule={"low": 0.0, "high": 0.2})),
             ("pass_1", dict(arm_metrics=[{"auc_early": 0.745, "recall": 0.9}] * 3)),
             ("pass_1", dict(arm_metrics=[{"auc_early": 0.9, "recall": 0.395}] * 3)),
             ("pass_1", dict(arm_metrics=[{"auc_early": a, "recall": 0.9} for a in (0.80, 0.70, 0.70)])),   # mean 0.733
             ("guard_auc1", dict(arm_auc1=0.849, comparison_auc1=0.88))]
    for key, change in fails:
        result = lead_time.verdict(**(arguments | change))
        assert [k for k in keys if not result[k]] == [key] and result["passed"] is False
    passes = [dict(arm_metrics=[{"auc_early": 0.9, "recall": r} for r in (0.30, 0.50, 0.50)]),   # mean recall 0.433
              dict(arm_sparse_rates=[0.01], baseline_sparse_rate=0.0),                              # 0.01 <= 0.0 + 0.01
              dict(arm_auc1=0.75, comparison_auc1=0.78),                                            # exactly 0.03 lower
              dict(arm_auc1=0.475, comparison_auc1=0.5)]
    for change in passes:
        result = lead_time.verdict(**(arguments | change))
        assert all(result[k] for k in keys) and result["passed"] is True
    skewed = lead_time.verdict(**(arguments | dict(arm_sparse_rates=[0.0, 0.0, 0.03], baseline_sparse_rate=0.0)))
    assert skewed["mean_sparse_rate"] == pytest.approx(0.01) and skewed["pass_4"] is True          # the median is 0.0


@pytest.mark.parametrize("bad", ["challenge", "transfer", "second_world", "compare"])
def test_x_main_checks_every_checkpoint_against_every_set_before_scoring(tmp_path, monkeypatch, bad):
    sets = {name: write_set(tmp_path / name, [make_episode(45, crash=True, seed=0), make_episode(30, seed=1)])
            for name in ("challenge", "sparse", "transfer")}
    if bad in sets:
        (tmp_path / bad / "val/manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig(max_speed_xy=0.5))}))
    worlds, more = [save(tmp_path / "w.pt", 1)], []
    if bad == "second_world":
        worlds.append(x_bad_checkpoint(tmp_path / "bad.pt"))
    if bad == "compare":
        more = ["--compare", x_bad_checkpoint(tmp_path / "bad.pt")]

    def scored(*args, **kwargs):
        raise AssertionError("a record was scored before the configs were checked")

    monkeypatch.setattr(lead_time, "build_record", scored)
    with pytest.raises(ValueError, match="mismatch"):
        lead_time.main(["--worlds", *worlds, *more, "--challenge", str(sets["challenge"]), "--sparse", str(sets["sparse"]),
                        "--transfer", str(sets["transfer"]), "--leads", "1", "--gated-lead", "1",
                        "--output", str(tmp_path / "o.json")])
    assert not (tmp_path / "o.json").exists()


def test_x_main_split_transfer_counts_and_default_leads(tmp_path):
    challenge_episodes = [make_episode(45, crash=True, seed=0), make_episode(45, crash=True, seed=1),
                          make_episode(30, seed=2), x_violation(3)]
    sparse_episodes = [x_far(make_episode(30, seed=20)), x_far(make_episode(30, seed=21)), x_violation(22)]
    transfer_episodes = [make_episode(45, crash=True, seed=30), make_episode(30, seed=31)]
    challenge = write_set(tmp_path / "challenge", challenge_episodes, split="test")
    sparse = write_set(tmp_path / "sparse", sparse_episodes, split="test")
    transfer = write_set(tmp_path / "transfer", transfer_episodes, split="test")
    worlds = [save(tmp_path / "w0.pt", 3, 5), save(tmp_path / "w1.pt", 1)]
    torch.set_num_threads(4)
    assert lead_time.main(["--worlds", *worlds, "--challenge", str(challenge), "--sparse", str(sparse), "--transfer", str(transfer),
                           "--split", "test", "--gated-lead", "5", "--output", str(tmp_path / "o.json")]) == 0
    assert torch.get_num_threads() == 1
    report = json.loads((tmp_path / "o.json").read_text())
    assert report["split"] == "test" and report["leads"] == [1, 3, 5, 10] and report["gated_lead"] == 5
    assert report["counts"] == {
        "challenge": {"episodes": 4, "crash_episodes": 2, "no_crash_episodes": 1, "label_violations": 1},
        "sparse": {"episodes": 3, "crash_episodes": 0, "no_crash_episodes": 2, "label_violations": 1},
        "transfer": {"episodes": 2, "crash_episodes": 1, "no_crash_episodes": 1, "label_violations": 0}}
    models = [make_model(3, 5), make_model(1)]
    for scorer, entry in [(None, report["rule"]), (models[0], report["models"][worlds[0]]), (models[1], report["models"][worlds[1]])]:
        assert set(entry["challenge"]) == set(entry["sparse"]) == {"1", "3", "5", "10"} and set(entry["transfer"]) == {"5"}
        # a 45-step crash episode holds 25 - L early windows, a 30-step episode 31 - L windows
        assert [entry["challenge"][L]["n_early"] for L in ("1", "3", "5", "10")] == [48, 44, 40, 30]
        assert [entry["challenge"][L]["n_no_crash"] for L in ("1", "3", "5", "10")] == [30, 28, 26, 21]
        assert [entry["sparse"][L]["windows"] for L in ("1", "3", "5", "10")] == [60, 56, 52, 42]
        assert [entry["sparse"][L]["episodes"] for L in ("1", "3", "5", "10")] == [2, 2, 2, 2]
        got = entry["transfer"]["5"]
        assert [got[k] for k in ("n_crash", "n_early", "n_no_crash")] == [1, 20, 26]
        expected = lead_time.metrics(lead_time.build_record(scorer, transfer_episodes, 5))
        for key in ("auc_early", "auc_no_crash", "threshold", "recall", "false_alarm_no_crash"):
            assert got[key] == pytest.approx(expected[key], abs=1e-6)
    assert report["rule"]["transfer"]["5"]["threshold"] != pytest.approx(report["models"][worlds[0]]["transfer"]["5"]["threshold"], abs=1e-3)
    # the rule on the sparse set: every range is 10 m longer than on the challenge set, so the challenge threshold never fires
    for lead in (1, 3, 5, 10):
        assert report["rule"]["sparse"][str(lead)]["window_alarm_rate"] == 0.0
        own = lead_time.build_record(None, sparse_episodes, lead)
        assert lead_time.sparse_alarms(own, lead_time.metrics(own)["threshold"])["window_alarm_rate"] > 0   # its own threshold would fire
    # the second model's sparse rates use the second model's own challenge threshold
    second = lead_time.build_record(models[1], sparse_episodes, 5)
    own_threshold = lead_time.metrics(lead_time.build_record(models[1], challenge_episodes, 5))["threshold"]
    first_threshold = report["models"][worlds[0]]["challenge"]["5"]["threshold"]
    assert report["models"][worlds[1]]["challenge"]["5"]["threshold"] == pytest.approx(own_threshold, abs=1e-6)
    assert report["models"][worlds[1]]["sparse"]["5"] == pytest.approx(lead_time.sparse_alarms(second, own_threshold), abs=1e-6)
    assert (lead_time.sparse_alarms(second, first_threshold)["window_alarm_rate"]
            != pytest.approx(lead_time.sparse_alarms(second, own_threshold)["window_alarm_rate"], abs=1e-6))


def test_x_main_lead_one_guard_gated_lead_order_and_baseline_file(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    challenge = write_set(tmp_path / "challenge", [make_episode(45, crash=True, seed=0), make_episode(45, crash=True, seed=1),
                                                   make_episode(30, seed=2)])
    sparse = write_set(tmp_path / "sparse", [make_episode(30, seed=20)])
    world, other = save(tmp_path / "w.pt", 3, 5), save(tmp_path / "c.pt", 1)
    sets = ["--challenge", str(challenge), "--sparse", str(sparse)]
    # no --baseline-json: lead 1 is not needed, the comparison bootstrap is still reported, the gated lead goes last
    assert lead_time.main(["--worlds", world, "--compare", other, "--leads", "5", "--gated-lead", "3",
                           "--output", str(tmp_path / "plain.json")] + sets) == 0
    plain = json.loads((tmp_path / "plain.json").read_text())
    assert plain["leads"] == [5, 3] and set(plain["bootstrap"]) == {"rule", "comparison"} and "verdict" not in plain
    assert "transfer" not in plain["rule"] and "transfer" not in plain["counts"] and set(plain["rule"]) == {"challenge", "sparse"}
    assert lead_time.main(["--worlds", world, "--leads", "5", "--gated-lead", "3", "--output", str(tmp_path / "alone.json")] + sets) == 0
    (tmp_path / "base.json").write_text(json.dumps({"models": {"hand": {"sparse": {"1": {"window_alarm_rate": 0.125},
                                                                                  "3": {"window_alarm_rate": 0.5}}}}}))
    real, seen = lead_time.verdict, []

    def spy(*args, **kwargs):
        seen.append(inspect.signature(real).bind(*args, **kwargs).arguments)
        return real(*args, **kwargs)

    monkeypatch.setattr(lead_time, "verdict", spy)
    # the gated lead 1 is added to --leads 3, so the AUC_1 guard has what it needs; one --compare model is enough for a verdict
    assert lead_time.main(["--worlds", world, "--compare", other, "--baseline-json", str(tmp_path / "base.json"),
                           "--leads", "3", "--gated-lead", "1", "--output", str(tmp_path / "v.json")] + sets) == 0
    report = json.loads((tmp_path / "v.json").read_text())
    assert report["leads"] == [3, 1] and "verdict" in report
    (call,) = seen
    assert call["baseline_sparse_rate"] == 0.125                     # read from the file, at the gated lead
    with pytest.raises(ValueError):                                  # --compare and --baseline-json without lead 1
        lead_time.main(["--worlds", world, "--compare", other, "--baseline-json", str(tmp_path / "base.json"),
                        "--leads", "3", "--gated-lead", "3", "--output", str(tmp_path / "n.json")] + sets)
    assert not (tmp_path / "n.json").exists() and len(seen) == 1
    (tmp_path / "two.json").write_text(json.dumps({"models": {"a": {"sparse": {"1": {"window_alarm_rate": 0.1}}},
                                                              "b": {"sparse": {"1": {"window_alarm_rate": 0.1}}}}}))
    with pytest.raises(ValueError, match="one model"):
        lead_time.main(["--worlds", world, "--compare", other, "--baseline-json", str(tmp_path / "two.json"),
                        "--leads", "3", "--gated-lead", "1", "--output", str(tmp_path / "t.json")] + sets)
    assert not (tmp_path / "t.json").exists()
