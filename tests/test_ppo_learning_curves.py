import importlib.util
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def table(steps, reward=None):
    rows = ["-----------------------------------------"]
    if reward is not None:
        rows += ["| rollout/                |             |", "|    ep_len_mean          | 61.6        |",
                 f"|    ep_rew_mean          | {reward:<11} |"]
    rows += ["| time/                   |             |", "|    fps                  | 509         |",
              f"|    total_timesteps      | {steps:<11} |", "-----------------------------------------"]
    return "\n".join(rows) + "\n"


LOG = "Using cpu device\n" + table(4096) + table(8192, -29.5) + table(12288, "-1.2e+03") + table(16384, 3)


def test_curve_pairs_each_reward_with_its_own_table_and_skips_tables_without_one():
    module = load("ppo_learning_curves")
    assert module.curve(LOG) == [(8192, -29.5), (12288, -1200.0), (16384, 3.0)]


def test_curve_of_a_log_without_tables_is_empty():
    assert load("ppo_learning_curves").curve("Using cpu device\n") == []


def test_main_writes_the_figure_and_refuses_an_empty_log(tmp_path):
    module = load("ppo_learning_curves")
    good, empty = tmp_path / "seed0.log", tmp_path / "seed1.log"
    good.write_text(LOG)
    empty.write_text("Using cpu device\n")
    output = tmp_path / "curves.png"
    assert module.main(["--log", f"seed 0={good}", "--mark", "8192", "--output", str(output)]) == 0
    assert output.stat().st_size > 1000
    with pytest.raises(SystemExit):
        module.main(["--log", f"seed 1={empty}", "--output", str(tmp_path / "none.png")])
    assert not (tmp_path / "none.png").exists()
