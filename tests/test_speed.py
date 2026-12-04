"""Phase 12 T5: frozen normalisation, checkpoint clock, timed checkpoint directories that fly."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv
from dreamnav.evaluate import Controller, evaluate
from dreamnav.model import GRUWorldModel
from dreamnav.speed import (
    CheckpointClock,
    TimedCheckpoints,
    frozen_vecnormalize,
    train_speed,
)

FIXTURE = Path(__file__).parent / "fixtures" / "dream" / "challenge" / "train"


def test_frozen_vecnormalize_is_the_fixed_affine_map_and_never_updates(tmp_path):
    mean = np.linspace(-1, 1, 44).astype(np.float32)
    std = np.linspace(1e-3, 3, 44).astype(np.float32)  # small std makes the 1e-8 epsilon correction visible
    venv = frozen_vecnormalize(DummyVecEnv([lambda: DreamNavEnv(EnvConfig())]), mean, std)
    x = (mean + std * np.random.default_rng(0).normal(0, 3, (7, 44))).astype(np.float32)
    expected = np.clip((x.astype(np.float64) - mean) / std.astype(np.float64), -10, 10)
    np.testing.assert_allclose(venv.normalize_obs(x), expected, rtol=0, atol=1e-6)
    venv.reset()
    venv.step(np.zeros((1, 4), dtype=np.float32))
    np.testing.assert_allclose(venv.normalize_obs(x), expected, rtol=0, atol=1e-6)
    venv.save(tmp_path / "v.pkl")
    loaded = VecNormalize.load(tmp_path / "v.pkl", DummyVecEnv([lambda: DreamNavEnv(EnvConfig())]))
    assert loaded.training is False and loaded.norm_reward is False
    np.testing.assert_allclose(loaded.normalize_obs(x), venv.normalize_obs(x), rtol=0, atol=0)
    venv.close()
    loaded.close()


def test_checkpoint_clock_grid_pause_and_every():
    now = [100.0]
    clock = CheckpointClock(started=70.0, grid_minutes=(1, 2, 3), every=1000, clock=lambda: now[0])
    assert clock.due(500) == []
    now[0] = 130.0
    assert clock.due(999) == ["ckpt-t001"]
    with clock.paused_block():
        now[0] += 500.0
    assert clock.elapsed() == pytest.approx(60.0)
    now[0] += 125.0
    assert clock.due(2500) == ["ckpt-t002", "ckpt-t003", "ckpt-n0001000", "ckpt-n0002000"]
    assert clock.due(2600) == []


def world_file(tmp_path):
    torch.manual_seed(0)
    model = GRUWorldModel(mean=np.zeros(44), std=np.ones(44))
    path = tmp_path / "world.pt"
    torch.save({"model": model.state_dict(), "env_config": {}, "train_transitions": 0,
                "collision_a": 0.0, "collision_b": -50.0}, path)
    return path


def test_p_wm_writes_checkpoint_directories_that_fly(tmp_path):
    config = EnvConfig(scenario="challenge")
    final = train_speed("p-wm", config, tmp_path / "run", world_file(tmp_path), data=[FIXTURE], seed=0,
                        subgoal=True, budget_transitions=64, n_envs=4, n_steps=8, batch_size=16, n_epochs=1,
                        device="cpu", grid_minutes=(0,), every=32, threads=1, dream_steps=5)
    names = sorted(p.name for p in (tmp_path / "run").iterdir() if p.is_dir())
    assert names == ["ckpt-final", "ckpt-n0000032", "ckpt-n0000064", "ckpt-t000"]
    for name in names:
        directory = tmp_path / "run" / name
        assert {p.name for p in directory.iterdir()} >= {"ppo.zip", "vecnormalize.pkl", "training.json"}
        meta = json.loads((directory / "training.json").read_text())
        for key in ("env_config", "task", "arm", "seed", "wall_seconds", "sim_transitions", "imagined_transitions",
                    "train_transitions", "rollout_seconds", "update_seconds", "checkpoint_seconds",
                    "setup_seconds", "load", "world_sha256", "ppo", "dream_counts"):
            assert key in meta, (name, key)
        assert meta["arm"] == "p-wm" and meta["task"] == "challenge+subgoal" and meta["sim_transitions"] == 0
    assert final["imagined_transitions"] == final["train_transitions"] >= 64
    assert final["checkpoint_seconds"] > 0  # three saves happened before ckpt-final, all inside paused_block
    # cumulative counts: every env step the dream took, popped once per rollout end plus once before ckpt-final
    assert final["dream_counts"]["steps"] == final["imagined_transitions"]
    assert final["dream_counts"]["episodes"] == sum(final["dream_counts"][k] for k in
                                                    ("arrival", "collision", "implausible", "truncated"))
    assert (tmp_path / "run" / "rollouts.csv").read_text().count("\n") >= 2
    flight = evaluate(EnvConfig(scenario="challenge", max_steps=3), tmp_path / "fly", ["ppo+subgoal"],
                      ppo=tmp_path / "run" / "ckpt-final" / "ppo.zip", episodes=1, split="train", layout_offset=900_500)
    assert flight["controllers"]["ppo+subgoal"]["episodes"] == 1
    plain = Controller("ppo", EnvConfig(scenario="challenge"), tmp_path / "run" / "ckpt-t000" / "ppo.zip")
    plain.close()


def test_p_sim_two_subprocess_workers_and_budget(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=20)
    final = train_speed("p-sim", config, tmp_path / "run", world_file(tmp_path), seed=0, subgoal=True,
                        budget_transitions=32, n_envs=2, n_steps=16, batch_size=16, n_epochs=1, device="cpu",
                        grid_minutes=(), threads=1)
    assert final["sim_transitions"] == final["train_transitions"] == 32 and final["imagined_transitions"] == 0
    assert final["load"]["nproc"] >= 1 and final["ppo"]["n_envs"] == 2
    assert sorted(p.name for p in (tmp_path / "run").iterdir() if p.is_dir()) == ["ckpt-final"]


def test_unknown_arm_and_subgoal_without_challenge_are_refused(tmp_path):
    with pytest.raises(ValueError, match="arm"):
        train_speed("b-wm", EnvConfig(scenario="challenge"), tmp_path, world_file(tmp_path))
    for arm in ("p-wm", "p-sim"):
        with pytest.raises(ValueError, match="challenge"):
            train_speed(arm, EnvConfig(scenario="sparse"), tmp_path / arm, world_file(tmp_path), data=[FIXTURE],
                        subgoal=True, budget_transitions=8, device="cpu", threads=1)
        assert not (tmp_path / arm).exists()


def test_timed_checkpoints_split_time_pause_saves_and_stop_at_the_budget():
    now = [0.0]
    clock = CheckpointClock(started=0.0, grid_minutes=(1,), clock=lambda: now[0])
    saved = []

    def save(label):
        saved.append(label)
        now[0] += 7.0  # inside paused_block: never charged to the clock

    callback = TimedCheckpoints(clock, save, budget_seconds=100.0)
    callback.model = SimpleNamespace(num_timesteps=0)
    callback.on_rollout_start()
    now[0] = 30.0
    callback.model.num_timesteps = 16
    assert callback.on_step() is True and saved == []
    now[0] = 61.0
    assert callback.on_step() is True and saved == ["ckpt-t001"]
    assert clock.elapsed() == pytest.approx(61.0)
    callback.on_rollout_end()             # rollout: elapsed 0 -> 61
    now[0] = 88.0                         # update: elapsed 61 -> 81
    callback.on_rollout_start()
    now[0] = 101.0                        # elapsed 94 < 100
    assert callback.on_step() is True
    now[0] = 107.0                        # elapsed 100 >= budget
    assert callback.on_step() is False
    callback.on_rollout_end()             # rollout: elapsed 81 -> 100
    now[0] = 112.0                        # last rollout end -> training end: 5 more update seconds
    callback.on_training_end()
    assert callback.rollout_seconds == pytest.approx(61.0 + 19.0)
    assert callback.update_seconds == pytest.approx(20.0 + 5.0)
