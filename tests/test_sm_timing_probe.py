import importlib.util
import time
from pathlib import Path

import pytest
import torch
from sm_fixtures import two_route_pool
from test_sm_runner import ENV, W3

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "p12r" / "timing_probe.py"


def load():
    spec = importlib.util.spec_from_file_location("timing_probe", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TIMES = {"mlp_iter": 0.5, "gru_iter": 0.7, "ppo_rollout": 2.4, "mlp_save": 30.0, "gru_save": 40.0, "ppo_save": 20.0}


def test_gpu_hours_arithmetic():
    tp = load()
    # saves: every 1000 iterations from 0, plus the last iteration (n - 1)
    assert [tp.n_saves(k) for k in (0, 1, 2, 1000, 1001, 1002, 3000, 24000)] == [0, 1, 2, 2, 2, 3, 4, 25]
    # N = 24000: 25 saves per run, 1000 P-gpu rollouts (24000 * 4096 transitions / (24 * 4096))
    per_seed = 24000 * (0.5 + 0.7) + 1000 * 2.4 + 25 * (30.0 + 40.0 + 20.0)
    assert tp.gpu_hours(24000, TIMES) == pytest.approx(3 * 1.15 * per_seed / 3600)
    assert tp.gpu_hours(24000, TIMES, margin=1.0) == pytest.approx(3 * per_seed / 3600)
    more = 24002 * (0.5 + 0.7) + 1001 * 2.4 + 26 * (30.0 + 40.0 + 20.0)                  # one more rollout and save
    assert tp.gpu_hours(24002, TIMES, margin=1.0) == pytest.approx(3 * more / 3600)
    assert tp.n_table({"arms": {"mlp": {"s_per_iteration": 0.5, "save_s": 30.0}, "gru": {"s_per_iteration": 0.7, "save_s": 40.0}},
                       "ppo": {"s_per_rollout": 2.4, "save_s": 20.0}})["per_run_hours_at_n"]["mlp"] == pytest.approx(
        1.15 * (tp.solve_n(TIMES) * 0.5 + tp.n_saves(tp.solve_n(TIMES)) * 30.0) / 3600)


def test_solve_n_is_largest_multiple_of_1000_under_the_cap():
    tp = load()
    n = tp.solve_n(TIMES)
    assert n % 1000 == 0 and 0 < n < tp.N_CAP
    assert tp.gpu_hours(n, TIMES) <= tp.CAP_GPU_H < tp.gpu_hours(n + 1000, TIMES)


def test_solve_n_cap_and_zero():
    tp = load()
    fast = dict.fromkeys(TIMES, 1e-6)
    assert tp.solve_n(fast) == 320000 == tp.N_CAP
    slow = dict(TIMES, mlp_iter=1e6)
    assert tp.solve_n(slow) == 0
    assert tp.solve_n(TIMES, cap_h=10.0) < tp.solve_n(TIMES, cap_h=20.0)


def test_timers_accumulate_only_when_on_and_gated():
    tp = load()
    timers = tp.Timers(torch.device("cpu"))
    gate = {"open": False}
    f = timers.wrap(lambda x: (time.sleep(0.01), x + 1)[1], "f")
    g = timers.wrap(lambda: time.sleep(0.01), "g", gate=lambda: gate["open"])
    assert f(1) == 2 and "f" not in timers.t          # off: passes through, nothing recorded
    timers.on = True
    assert f(2) == 3
    g()
    assert timers.n["f"] == 1 and timers.t["f"] >= 0.009 and "g" not in timers.t
    gate["open"] = True
    g()
    assert timers.n["g"] == 1


def test_windows_cover_the_last_rounds():
    tp = load()
    coarse, fine = tp.windows(600, 100)
    assert fine == (350, 600) and coarse == (100, 350)          # ratio 0.4: 100 rounds = 250 iterations
    coarse, fine = tp.windows(30, 100)                           # too short: halves of what follows the warm-up
    assert coarse[1] == fine[0] and fine[1] == 30 and coarse[0] >= 1


def test_probe_arm_cpu_tiny(tmp_path):
    tp = load()
    over = dict(buffer_size=32, save_interval=1000, wm_batch=16, policy_batch=16, horizon=4, **W3)
    for arm in ("mlp", "gru"):
        r = tp.probe_arm(arm, two_route_pool(), two_route_pool(), n_envs=8, iterations=40, fine_rounds=6,
                         device="cpu", work=tmp_path, compile=False, env_config=ENV, overrides=over)
        assert r["rounds_fine"] >= 6 and r["rounds_coarse"] >= 1
        assert r["s_per_iteration"] > 0 and r["save_s"] > 0 and r["score_s"] > 0 and r["save_s"] >= r["score_s"]
        rd = r["per_round"]
        parts = rd["imagination"] + rd["actor_forward"] + rd["actor_step"] + rd["critic_fit"]
        assert 0 < parts <= rd["policy_update"] * 1.001
        assert 0 < rd["lidar"] + rd["clearance"] <= rd["imagination"] * 1.001
        assert rd["wm_update"] > 0 and rd["sample"] > 0 and r["collect_s"] > 0
        assert 0 < r["lidar_clearance_share"] < 1
        assert (tmp_path / arm / "resume.pt").exists() and r["resume_bytes"] > 0
    # the patches are undone: module globals are the originals again
    from dreamnav.gpusim import geometry
    from dreamnav.supermimic import policy_learner, runner
    assert geometry.lidar_ranges_grad.__module__ == "dreamnav.gpusim.geometry"
    assert policy_learner.optimize_step.__module__ == "dreamnav.supermimic.optim"
    assert runner.score_actor.__module__ == "dreamnav.supermimic.runner"


def test_main_writes_the_n_block_to_the_json(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    tp = load()
    fake = SimpleNamespace(ids=[1, 2])
    block = {"n": 5000, "gpu_hours_at_n": 1.0, "gpu_hours_at_cap": 2.0, "below_min": False}
    monkeypatch.setattr(tp, "ensure_pools", lambda *a, **k: (fake, fake, 0.0))
    monkeypatch.setattr(tp, "n_table", lambda result: block)
    monkeypatch.setitem(sys.modules, "timing_probe", tp)
    out = tmp_path / "probe.json"
    rc = tp.main(["--pools", str(tmp_path), "--out", str(out), "--device", "cpu", "--arms", "",
                  "--skip", "ppo,a1,t13"])
    assert rc == 0
    assert json.loads(out.read_text(encoding="utf-8"))["n"] == block
