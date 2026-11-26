import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("world_matrix", Path(__file__).parents[1] / "scripts/world_matrix.py")
wm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wm)

GOOD = {("base", "base"): [.21, .20, .19], ("base", "challenge"): [.05, .06, .04],
        ("challenge", "challenge"): [.20, .21, .19], ("challenge", "base"): [.05, .05, .05],
        ("base-half", "base"): [.17, .18, .16], ("base-half", "challenge"): [.03, .03, .03],
        ("challenge-half", "challenge"): [.17, .18, .16], ("challenge-half", "base"): [.03, .03, .03],
        ("mixed", "base"): [.17, .17, .17], ("mixed", "challenge"): [.17, .17, .17],
        ("shipped", "base"): [.19], ("shipped", "challenge"): [.04]}
ALL_PASS = {"Q1": True, "Q2": True, "Q3": True, "Q4a": True, "Q4b": True, "Q5": True, "Q6": True}


def cells(table):
    # Only horizon 10 carries the table's value, so reading another horizon for a horizon-10 rule shows.
    return [{"config": config, "seed": seed, "test": test, "horizon": horizon,
             "lidar_rmse": 1 - (value if horizon == 10 else .5), "persistence_lidar_rmse": 1.0,
             "skill": value if horizon == 10 else .5, "goal_offset_rmse": .1, "velocity_rmse": .1,
             "attitude_rmse": .1, "state_normalized_rmse": .1}
            for (config, test), values in table.items() for seed, value in enumerate(values)
            for horizon in wm.HORIZONS]


def collision(recall=.9, precision=.4, brier=.001, base=.002):
    rows = [{"config": config, "seed": seed, "test": test, "recall": recall, "precision": precision,
             "brier": brier, "base_rate_brier": base}
            for config, tests in wm.IN_DOMAIN.items() for test in tests for seed in range(3)]
    # Out-of-domain and shipped rows are bad on purpose: Q5 must not read them.
    return rows + [{"config": config, "seed": 0, "test": test, "recall": 0., "precision": None, "brier": .9,
                    "base_rate_brier": .002}
                   for config, test in [("base", "challenge"), ("challenge-half", "base"),
                                        ("shipped", "base"), ("shipped", "challenge")]]


def verdicts(table=GOOD, **collision_arguments):
    return {key: value["pass"] for key, value in wm.predictions(cells(table), collision(**collision_arguments)).items()}


def test_skill():
    assert wm.skill(.5, 1.) == pytest.approx(.5)
    assert wm.skill(None, 1.) is None and wm.skill(.5, None) is None and wm.skill(.5, 0.) is None


def test_all_predictions_pass_on_the_good_table():
    assert verdicts() == ALL_PASS


@pytest.mark.parametrize("change,failed", [
    ({("mixed", "base"): [-.02, 0., .01]}, {"Q1", "Q4a", "Q4b"}),
    ({("shipped", "base"): [.27]}, {"Q2"}),
    ({("shipped", "base"): [.155]}, {"Q2"}),  # seed 0 is .055 away; the seed mean is only .045 away
    ({("base", "challenge"): [.16, .16, .16]}, {"Q3"}),
    ({("mixed", "challenge"): [.135, .135, .135]}, {"Q4a", "Q4b"}),
    ({("mixed", "challenge"): [.145, .145, .145]}, {"Q4b"}),
    ({("base-half", "challenge"): [.01, .03, .06]}, {"Q6"}),
    ({("challenge-half", "base"): [.01, .03, .06]}, {"Q6"}),
    ({("base-half", "challenge"): [.01, .03, .0525]}, {"Q6"}),
    ({("base-half", "challenge"): [-.02, -.02, -.02]}, set()),  # out of domain: Q1 does not judge it
    ({("challenge", "base"): [-.05, -.05, -.05]}, set()),
    ({("shipped", "challenge"): [-.5]}, set()),
])
def test_each_prediction_can_fail(change, failed):
    result = verdicts(GOOD | change)
    assert {key for key, value in result.items() if value is False} == failed
    assert all(value is True for key, value in result.items() if key not in failed)


def test_q1_reads_every_horizon():
    rows = cells(GOOD)
    for row in rows:
        if (row["config"], row["test"], row["horizon"]) == ("mixed", "base", 20):
            row["skill"] = -.1
    result = {key: value["pass"] for key, value in wm.predictions(rows, collision()).items()}
    assert result == ALL_PASS | {"Q1": False}


@pytest.mark.parametrize("arguments", [dict(recall=.69), dict(precision=.24), dict(brier=.002), dict(recall=None)])
def test_collision_prediction_needs_all_three(arguments):
    assert verdicts(**arguments)["Q5"] is False


def test_missing_inputs_give_none():
    table = {key: value for key, value in GOOD.items() if key[0] != "shipped"}
    assert verdicts(table)["Q2"] is None


def write_run(root, config, seed, rmse):
    run = root / config / f"seed{seed}"
    for test in wm.TESTS:
        (run / f"forecast-{test}").mkdir(parents=True)
        horizons = {str(h): {"lidar_rmse": rmse if h != 20 else None, "persistence_lidar_rmse": 1.0,
                             "goal_offset_rmse": .1, "velocity_rmse": .2, "attitude_rmse": .3,
                             "state_normalized_rmse": .4} for h in wm.HORIZONS}
        block = {"recall_at_0.5": .9, "precision_at_0.5": .4, "brier_score": .001, "base_rate_brier_score": .002}
        (run / f"forecast-{test}/forecast.json").write_text(
            json.dumps({"horizons": horizons, "one_step_collision_all_transitions": block}))
    history = [{"epoch": 1, "train_loss": 1., "val_loss": .5}, {"epoch": 2, "train_loss": .9, "val_loss": .3},
               {"epoch": 3, "train_loss": .8, "val_loss": .3}]
    (run / "training.json").write_text(json.dumps({"history": history, "seconds": 1.5, "train_transitions": 7}))


def test_collect_and_main_read_the_run_tree(tmp_path):
    root = tmp_path / "runs"
    for seed in (2, 0, 1):
        write_run(root, "base", seed, .8)
    write_run(root, "_epochs30", 0, .1)
    for test in wm.TESTS:  # the shipped model: no seed level, no training.json
        (root / f"shipped/forecast-{test}").mkdir(parents=True)
        (root / f"shipped/forecast-{test}/forecast.json").write_text(
            (root / f"base/seed0/forecast-{test}/forecast.json").read_text().replace("0.8", "0.9"))
    data = wm.collect(root)
    assert {cell["config"] for cell in data["cells"]} == {"base", "shipped"}
    base = [cell for cell in data["cells"] if cell["config"] == "base"]
    assert len(base) == 3 * 2 * 4
    assert [(cell["seed"], cell["test"], cell["horizon"]) for cell in base[:5]] == [
        (0, "base", 1), (0, "base", 5), (0, "base", 10), (0, "base", 20), (0, "challenge", 1)]
    ten = [cell for cell in base if cell["horizon"] == 10]
    assert all(cell["skill"] == pytest.approx(.2) and cell["velocity_rmse"] == .2
               and cell["state_normalized_rmse"] == .4 for cell in ten)
    assert all(cell["skill"] is None for cell in data["cells"] if cell["horizon"] == 20)
    shipped = [cell for cell in data["cells"] if cell["config"] == "shipped"]
    assert len(shipped) == 2 * 4 and {cell["seed"] for cell in shipped} == {0}
    assert all(cell["skill"] == pytest.approx(.1) for cell in shipped if cell["horizon"] == 10)
    assert [(row["config"], row["seed"]) for row in data["training"]] == [("base", 0), ("base", 1), ("base", 2)]
    assert data["training"][0] == {"config": "base", "seed": 0, "epochs": 3, "best_epoch": 2,
                                   "best_val_loss": .3, "seconds": 1.5, "train_transitions": 7}
    assert len(data["collision"]) == 8 and data["collision"][0]["base_rate_brier"] == .002
    rows = [row for row in wm.summarise(data["cells"]) if row["config"] == "base"]
    assert {row["horizon"] for row in rows} == {1, 5, 10}
    assert all(row["seeds"] == 3 and row["skill_mean"] == pytest.approx(.2) for row in rows)
    wm.main(root, tmp_path / "out")
    written = json.loads((tmp_path / "out/matrix.json").read_text())
    assert set(written) == {"cells", "collision", "training", "summary", "predictions"}
    assert written["predictions"]["Q2"]["pass"] is False  # |0.2 - 0.1| > 0.05, read through shipped/
    assert written["predictions"]["Q3"]["pass"] is None
    for name in ["val_loss.png", "skill_base.png", "skill_challenge.png"]:
        assert (tmp_path / "out" / name).stat().st_size > 0
