import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_sm_actor_policy import save_actor

SPEC = importlib.util.spec_from_file_location(
    "launch_gate", Path(__file__).resolve().parents[1] / "scripts" / "p12r" / "launch_gate.py")
lg = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lg)

IDS = (1350000, 1350001, 1350002)
SCORE = {"gp": [0.5, 0.2, 0.9], "outcome": ["timeout", "collision", "success"], "gp_mean": 0.5333}


def test_summarize_passes_inside_limit_and_orders_by_course():
    r = lg.summarize([1350002, 1350000], [0.86, 0.5], ["success", "collision"], SCORE, IDS, 0.0)
    assert r["gpusim"]["gp"] == [0.9, 0.5] and r["gpusim"]["outcome"] == ["success", "timeout"]
    assert r["abs_diff"] == pytest.approx(0.02) and r["gate_pass"] is True
    assert r["outcome_agree"] == 1 and r["recheck_pass"] is True


def test_summarize_fails_outside_limit():
    r = lg.summarize([1350000, 1350001], [0.5, 0.32], ["timeout", "collision"], SCORE, IDS, 0.0)
    assert r["abs_diff"] == pytest.approx(0.06) and r["gate_pass"] is False


def test_summarize_recheck_limit():
    assert lg.summarize([1350000], [0.5], ["timeout"], SCORE, IDS, 2e-9)["recheck_pass"] is False
    assert lg.summarize([1350000], [0.5], ["timeout"], SCORE, IDS, 5e-10)["recheck_pass"] is True


def test_summarize_rejects_unknown_course_and_short_score():
    with pytest.raises(ValueError):
        lg.summarize([1350009], [0.5], ["timeout"], SCORE, IDS, 0.0)
    with pytest.raises(ValueError):
        lg.summarize([1350000], [0.5], ["timeout"], {"gp": [0.5], "outcome": ["timeout"]}, IDS, 0.0)


def test_fly_course_matches_gate_fly_bullet_and_recheck(tmp_path):
    pytest.importorskip("pybullet")
    from dreamnav.config import EnvConfig
    from dreamnav.gpusim.gate import fly_bullet
    from dreamnav.supermimic.actor_policy import actor_policy_fn

    save_actor(tmp_path)
    f = lg.fly_course(tmp_path, 1350000)
    want = fly_bullet(actor_policy_fn(tmp_path), [1350000], EnvConfig(scenario="challenge"))[0]
    assert f["gp"] == want["gp"] and f["outcome"] == want["outcome"]
    assert f["trajectory"].ndim == 2 and len(f["trajectory"]) >= 2
    npz = tmp_path / "t.npz"
    np.savez_compressed(npz, start_1350000=f["start"], goals_1350000=f["goals"], traj_1350000=f["trajectory"])
    assert lg.recheck(npz, [1350000], [f["gp"]]) == 0.0
    assert lg.recheck(npz, [1350000], [f["gp"] + 1e-3]) == pytest.approx(1e-3)


def test_main_end_to_end_one_course(tmp_path, capsys):
    pytest.importorskip("pybullet")
    from dreamnav.supermimic.runner import SCORE_IDS

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    save_actor(ckpt)
    gp = lg.fly_course(ckpt, 1350000)["gp"]
    score = {"gp": [gp + 0.2] * len(SCORE_IDS), "outcome": ["timeout"] * len(SCORE_IDS)}
    (ckpt / "score.json").write_text(json.dumps(score), encoding="utf-8")
    args = ["--ckpt", str(ckpt), "--out", str(tmp_path / "o"), "--courses", "1350000", "--workers", "1"]
    assert lg.main(args) == 1                                   # 0.2 apart: gate fails
    score["gp"] = [gp + 0.01] * len(SCORE_IDS)
    (ckpt / "score.json").write_text(json.dumps(score), encoding="utf-8")
    assert lg.main(args) == 0
    r = json.loads((tmp_path / "o" / "launch_gate.json").read_text(encoding="utf-8"))
    assert r["courses"] == [1350000] and r["bullet"]["gp"] == [gp] and r["recheck_max_abs"] == 0.0
    assert "LAUNCH recheck" in capsys.readouterr().out
