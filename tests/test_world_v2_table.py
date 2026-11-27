import importlib.util
import json
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


table_script = load("world_v2_table")
SETS = ("val-sparse-v2", "val-challenge-v2")


def write_run(root, name, seed, sparse, challenge, brier, weight=20.0, best_epoch=7, losses=(0.5,)):
    """losses is (best_val_loss,) for a plain run and (total, base, lead) for a lead arm."""
    run = root / name / f"seed{seed}"
    for label, value in (("val-sparse-v2", sparse), ("val-challenge-v2", challenge)):
        (run / f"forecast-{label}").mkdir(parents=True)
        (run / f"forecast-{label}/forecast.json").write_text(json.dumps(
            {"horizons": {"1": {"lidar_rmse": 0.5, "persistence_lidar_rmse": 1.0},
                          "10": {"lidar_rmse": 2.0 * (1 - value), "persistence_lidar_rmse": 2.0}}}))
    (run / "forecast-val-mpc").mkdir()
    (run / "forecast-val-mpc/forecast.json").write_text(json.dumps(
        {"one_step_collision_all_transitions": {"brier_score": 0.9},
         "calibrated": {"one_step_collision_all_transitions": {"brier_score": brier}}}))
    training = {"positive_weight": weight, "train_transitions": 400_000} | ({"best_epoch": best_epoch} if best_epoch else {})
    training["best_val_loss"] = losses[0]
    if len(losses) == 3:
        training |= {"best_val_base_loss": losses[1], "best_val_lead_loss": losses[2], "lead_steps": 5}
    (run / "training.json").write_text(json.dumps(training))


def row(name, sparse, challenge, brier, lead=None, weights=(20.0,), loss=0.5):
    return {"name": name, "config": name.split("-lead")[0], "lead": lead, "seeds": [0],
            "skill": {"val-sparse-v2": {"mean": sparse, "min": sparse, "max": sparse},
                      "val-challenge-v2": {"mean": challenge, "min": challenge, "max": challenge}},
            "brier": {"mean": brier, "min": brier, "max": brier}, "positive_weights": list(weights),
            "val_base_loss": {"mean": loss, "min": loss, "max": loss}}


def test_skill_literal():
    forecast = {"horizons": {"10": {"lidar_rmse": 1.5, "persistence_lidar_rmse": 2.0},
                             "5": {"lidar_rmse": 1.0, "persistence_lidar_rmse": 4.0},
                             "1": {"lidar_rmse": None, "persistence_lidar_rmse": 2.0},
                             "20": {"lidar_rmse": 1.0, "persistence_lidar_rmse": 0.0}}}
    assert table_script.skill(forecast) == pytest.approx(0.25)
    assert table_script.skill(forecast, 5) == pytest.approx(0.75)
    assert table_script.skill(forecast, 1) is None and table_script.skill(forecast, 20) is None


def test_read_matrix_and_aggregate(tmp_path):
    write_run(tmp_path, "mixed-400k", 0, 0.40, 0.30, 0.020)
    write_run(tmp_path, "mixed-400k", 1, 0.44, 0.34, 0.030)
    write_run(tmp_path, "mixed-400k", 2, 0.42, 0.32, 0.025, weight=18.5)
    write_run(tmp_path, "mixed-400k-lead10", 0, 0.41, 0.31, 0.021)
    write_run(tmp_path, "mixed-200k", 0, 0.50, 0.50, 0.010, best_epoch=None)
    (tmp_path / "mixed-400k/notes").mkdir()                          # not a seed directory
    (tmp_path / "braking.json").write_text("{}")                     # T8 writes files next to the name directories
    (tmp_path / "mixed-400k/ensemble.json").write_text("{}")
    rows = table_script.read_matrix(tmp_path)
    assert [(r["name"], r["seed"]) for r in rows] == [("mixed-200k", 0), ("mixed-400k", 0), ("mixed-400k", 1),
                                                      ("mixed-400k", 2), ("mixed-400k-lead10", 0)]
    assert set(rows[0]) == {"name", "config", "lead", "seed", "skill", "brier", "positive_weight", "best_epoch",
                            "train_transitions", "val_base_loss"}
    assert rows[1]["skill"] == {"val-sparse-v2": pytest.approx(0.40), "val-challenge-v2": pytest.approx(0.30)}
    assert rows[1]["brier"] == 0.020 and rows[1]["best_epoch"] == 7 and rows[0]["best_epoch"] is None
    assert [(r["config"], r["lead"]) for r in rows[3:]] == [("mixed-400k", None), ("mixed-400k", 10)]
    table = table_script.aggregate(rows)
    assert [r["name"] for r in table] == ["mixed-200k", "mixed-400k", "mixed-400k-lead10"]
    mixed = table[1]
    assert mixed["seeds"] == [0, 1, 2] and mixed["lead"] is None and mixed["positive_weights"] == [20.0, 20.0, 18.5]
    assert mixed["skill"]["val-sparse-v2"] == {"mean": pytest.approx(0.42), "min": pytest.approx(0.40), "max": pytest.approx(0.44)}
    assert mixed["skill"]["val-challenge-v2"]["mean"] == pytest.approx(0.32)
    assert mixed["brier"] == {"mean": pytest.approx(0.025), "min": 0.020, "max": 0.030}
    (tmp_path / "mixed-400k/seed1/forecast-val-mpc/forecast.json").unlink()
    with pytest.raises(FileNotFoundError, match="forecast-val-mpc"):
        table_script.read_matrix(tmp_path)


def test_shortlist_literal():
    table = [row("mixed-200k", 0.50, 0.50, 0.001),                   # never a candidate, never the best
             row("mixed-400k", 0.40, 0.42, 0.020),
             row("mixed+collision", 0.41, 0.385, 0.010),             # 0.035 below the best challenge skill
             row("mixed+mpc", 0.385, 0.40, 0.005),
             row("mixed+collision+mpc", 0.381, 0.391, 0.015),
             row("mixed-400k-lead5", 0.45, 0.45, 0.0001, lead=5)]    # an arm: never a candidate
    result = table_script.shortlist(table)
    assert result["best_skill"] == {"val-sparse-v2": 0.41, "val-challenge-v2": 0.42}
    assert [(e["name"], e["set"]) for e in result["excluded"]] == [("mixed+collision", "val-challenge-v2")]
    assert result["excluded"][0]["skill"] == 0.385 and result["excluded"][0]["below_best"] == pytest.approx(0.035)
    assert result["ranked"] == ["mixed+mpc", "mixed+collision+mpc", "mixed-400k"]
    assert result["shortlist"] == ["mixed+mpc", "mixed+collision+mpc"]
    assert result["positive_weight_same"] is True and result["positive_weights"] == [20.0]
    worse = table_script.shortlist(table[:4] + [row("mixed+collision+mpc", 0.379, 0.38, 0.015)])
    assert [(e["name"], e["set"]) for e in worse["excluded"]] == [("mixed+collision", "val-challenge-v2"),
                                                                  ("mixed+collision+mpc", "val-sparse-v2"),
                                                                  ("mixed+collision+mpc", "val-challenge-v2")]
    assert worse["shortlist"] == ["mixed+mpc", "mixed-400k"]
    tie = table_script.shortlist([row("b", 0.4, 0.4, 0.01), row("a", 0.4, 0.4, 0.01), row("c", 0.4, 0.4, 0.02, weights=(20.0, 12.5))])
    assert tie["ranked"] == ["a", "b", "c"] and tie["shortlist"] == ["a", "b"]
    assert tie["positive_weight_same"] is False and tie["positive_weights"] == [12.5, 20.0]
    assert table_script.shortlist([row("only", 0.4, 0.4, 0.01)])["shortlist"] == ["only"]


def test_main_writes_json_and_markdown(tmp_path):
    for seed in range(2):
        write_run(tmp_path / "matrix", "mixed-400k", seed, 0.40, 0.42, 0.020)
        write_run(tmp_path / "matrix", "mixed+mpc", seed, 0.39, 0.41, 0.005)
    assert table_script.main(["--root", str(tmp_path / "matrix"), "--output", str(tmp_path / "t.json"),
                              "--markdown", str(tmp_path / "t.md")]) == 0
    report = json.loads((tmp_path / "t.json").read_text())
    assert [r["name"] for r in report["table"]] == ["mixed+mpc", "mixed-400k"]
    assert report["shortlist"]["shortlist"] == ["mixed+mpc", "mixed-400k"]
    text = (tmp_path / "t.md").read_text()
    assert "mixed+mpc" in text and "mixed-400k" in text and text.count("\n|") >= 3


def test_exactly_003_below_is_kept():
    result = table_script.shortlist([row("a", 0.03, 0.4, 0.02), row("b", 0.0, 0.4, 0.01)])   # 0.03 - 0.0 == 0.03
    assert result["excluded"] == [] and result["ranked"] == ["b", "a"]


def test_positive_weights_cover_every_row():
    table = [row("mixed-400k", 0.4, 0.4, 0.02), row("mixed+mpc", 0.4, 0.4, 0.01),
             row("mixed-200k", 0.5, 0.5, 0.001, weights=(12.5,)), row("mixed-400k-lead5", 0.4, 0.4, 0.01, lead=5, weights=(7.0,))]
    result = table_script.shortlist(table)
    assert result["positive_weight_same"] is False and result["positive_weights"] == [7.0, 12.5, 20.0]


def test_read_matrix_numeric_seeds_stray_files_and_asymmetric_mean(tmp_path):
    for seed, sparse, brier in ((10, 0.45, 0.040), (2, 0.44, 0.012), (0, 0.40, 0.020)):
        write_run(tmp_path, "mixed-400k", seed, sparse, 0.30, brier)
    (tmp_path / "braking.json").write_text("{}")                     # T8 writes files next to the name directories
    (tmp_path / "mixed-400k/ensemble.json").write_text("{}")
    rows = table_script.read_matrix(tmp_path)
    assert [r["seed"] for r in rows] == [0, 2, 10]
    mixed = table_script.aggregate(rows)[0]
    assert mixed["seeds"] == [0, 2, 10]
    assert mixed["skill"]["val-sparse-v2"]["mean"] == pytest.approx(0.43)      # the median is 0.44
    assert mixed["brier"]["mean"] == pytest.approx(0.024)                      # the median is 0.020


def spread_row(name, sparse, challenge, brier):
    """sparse/challenge/brier are (mean, min, max)."""
    keys = ("mean", "min", "max")
    return {"name": name, "config": name, "lead": None, "seeds": [0, 1, 2],
            "skill": {"val-sparse-v2": dict(zip(keys, sparse)), "val-challenge-v2": dict(zip(keys, challenge))},
            "brier": dict(zip(keys, brier)), "positive_weights": [20.0] * 3,
            "val_base_loss": {"mean": 0.5, "min": 0.5, "max": 0.5}}


def test_the_seed_mean_decides_not_the_best_or_worst_seed():
    table = [spread_row("a", (0.40, 0.40, 0.40), (0.40, 0.40, 0.40), (0.020, 0.001, 0.030)),
             spread_row("b", (0.39, 0.30, 0.45), (0.39, 0.30, 0.45), (0.010, 0.009, 0.011))]
    result = table_script.shortlist(table)
    assert result["excluded"] == [] and result["ranked"] == ["b", "a"]


def test_markdown_marks_exactly_the_shortlisted_lines():
    table = [row("a", 0.4, 0.4, 0.03), row("b", 0.4, 0.4, 0.01), row("c", 0.4, 0.4, 0.02)]
    chosen = table_script.shortlist(table)
    assert chosen["shortlist"] == ["b", "c"]
    marked = table_script.markdown(table, chosen).splitlines()
    plain = table_script.markdown(table, dict(chosen, shortlist=[])).splitlines()
    assert len(marked) == len(plain)
    changed = [m for m, p in zip(marked, plain) if m != p]
    assert len(changed) == 2 and "| b " in changed[0] and "| c " in changed[1]


def test_an_arm_reports_the_loss_without_the_lead_term_and_no_loss_ranks(tmp_path):
    write_run(tmp_path, "mixed-400k", 0, 0.40, 0.30, 0.020, losses=(0.50,))
    write_run(tmp_path, "mixed-400k", 1, 0.40, 0.30, 0.020, losses=(0.56,))
    write_run(tmp_path, "mixed-400k-lead5", 0, 0.40, 0.30, 0.020, losses=(0.90, 0.48, 0.42))   # total, base, lead
    write_run(tmp_path, "mixed-400k-lead5", 1, 0.40, 0.30, 0.020, losses=(0.70, 0.52, 0.18))
    rows = table_script.read_matrix(tmp_path)
    assert [r["val_base_loss"] for r in rows] == [0.50, 0.56, 0.48, 0.52]      # never an arm's total (0.90, 0.70)
    table = table_script.aggregate(rows)
    assert table[0]["val_base_loss"] == {"mean": pytest.approx(0.53), "min": 0.50, "max": 0.56}
    assert table[1]["val_base_loss"] == {"mean": pytest.approx(0.50), "min": 0.48, "max": 0.52}
    text = table_script.markdown(table, table_script.shortlist(table))
    assert "val loss without lead term" in text.splitlines()[0]
    assert "0.500" in [line for line in text.splitlines() if "mixed-400k-lead5" in line][0]
    assert "0.800" not in text and "0.900" not in text and "0.700" not in text
    low, high = row("a", 0.4, 0.4, 0.02, loss=0.1), row("b", 0.4, 0.4, 0.01, loss=0.9)
    assert table_script.shortlist([low, high])["ranked"] == ["b", "a"]         # Brier ranks; the loss does not
    assert table_script.shortlist([row("a", 0.4, 0.4, 0.01, loss=0.9), row("b", 0.4, 0.4, 0.01, loss=0.1)])["ranked"] == ["a", "b"]
