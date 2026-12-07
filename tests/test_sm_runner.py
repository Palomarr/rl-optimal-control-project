import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from sm_fixtures import tiny_pool, two_route_pool

import dreamnav.supermimic.runner as runner_mod
from dreamnav.config import EnvConfig
from dreamnav.gpusim import gate
from dreamnav.gpusim.sim import GpuSim
from dreamnav.supermimic.rep import full_from_sim
from dreamnav.supermimic.runner import Runner, RunnerCfg, score_actor

ENV = EnvConfig(scenario="challenge", max_steps=12)   # short episodes: every env is done within 12 steps
W1 = {"dyn_hidden": (16,), "actor_hidden": (16,), "critic_hidden": (16,)}                 # Adam only
W3 = {"dyn_hidden": (16, 16, 16), "actor_hidden": (16, 16, 16), "critic_hidden": (16, 16, 16)}  # Adam + Muon


def make(tmp_path, name="run", pool=None, score_pool=None, **kw):
    base = dict(arm="mlp", seed=0, n_envs=8, max_iterations=16, out=str(tmp_path / name), buffer_size=32,
                save_interval=20, snapshot_interval=5, snapshot_until=10, wm_batches=10, wm_batch=16, wm_horizon=8,
                policy_batch=16, horizon=4, device="cpu", **W1)
    base.update(kw)
    return Runner(RunnerCfg(**base), pool=tiny_pool() if pool is None else pool, score_pool=score_pool,
                  env_config=ENV)


def test_sampler_gets_the_env_goal_radius(tmp_path):
    # spec A15: the sampler redraws starts inside the goal radius, so it must use the env's own radius.
    base = dict(arm="mlp", seed=0, n_envs=8, max_iterations=16, out=str(tmp_path / "run"), buffer_size=32,
                save_interval=20, snapshot_interval=5, snapshot_until=10, wm_batches=10, wm_batch=16, wm_horizon=8,
                policy_batch=16, horizon=4, device="cpu", **W1)
    env = EnvConfig(scenario="challenge", max_steps=12, goal_radius=0.25)
    runner = Runner(RunnerCfg(**base), pool=tiny_pool(), env_config=env)
    assert runner.sampler.goal_radius == 0.25
    assert make(tmp_path, name="default").sampler.goal_radius == 0.3


def diff(a, b, path=""):
    """Paths at which two nested dict/list/tensor/scalar structures differ (bit-for-bit on tensors)."""
    if isinstance(a, torch.Tensor):
        ok = isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
        return [] if ok else [path]
    if isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            return [path + ":keys"]
        return [p for k in a for p in diff(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, (list, tuple)):
        if not isinstance(b, (list, tuple)) or len(a) != len(b):
            return [path + ":len"]
        return [p for i, (x, y) in enumerate(zip(a, b, strict=True)) for p in diff(x, y, f"{path}/{i}")]
    return [] if a == b else [path]


def snapshot(r):
    learner = r.policy_learner
    return {"wm": r.dynamics.state_dict(), "actor": r.actor.state_dict(), "critic": r.critic.state_dict(),
            "replay": r.replay.state_dict(), "sim": r.sim.get_state(), "sampler": r.sampler.state_dict(),
            "ratio": r.ratio.state_dict(), "policy_gen": learner.generator.get_state(),
            "heldout_gen": r.heldout_gen.get_state(), "policy_obs": r.policy_obs, "iteration": r.iteration,
            "rounds": r.rounds, "fresh": r.fresh,
            "opt": [o.state_dict() for o in
                    (*r.wm_learner.optimizers, *learner.actor_optimizers, *learner.critic_optimizers)]}


def counts(r):
    return [float(n.count) for n in r.norms]


def log_lines(out):
    return [json.loads(x) for x in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]


def test_replay_row_after_done_is_post_reset(tmp_path):
    r = make(tmp_path)
    sim, n = r.sim, 8
    r.actor.forward = lambda obs, goal: torch.full((n, 4), 3.0)
    with torch.inference_mode():   # every env 1 mm before the last goal of the tiny route: success on the next step
        pos = torch.tensor([2.999, 0.0, 1.0], dtype=sim.rigid.pos.dtype).repeat(n, 1)
        sim.reset_rows(torch.ones(n, dtype=torch.bool), sim.layout_index,
                       start_override={"pos": pos, "goal_index": torch.full((n,), 2, dtype=torch.int64),
                                       "tracker_arc": torch.full((n,), 1.999, dtype=torch.float64)})
    pre = full_from_sim(sim).clone()
    assert torch.allclose(pre[:, 0:3], pos.to(pre.dtype))
    r.collect()
    st = r.replay.storage
    assert st["terminated"][:, 0].all()
    assert torch.equal(st["full"][:, 0], pre.to(st["full"].dtype))            # the done row holds the pre-step state
    assert torch.equal(st["action"][:, 0], torch.full((n, 4), 3.0))           # raw action, not the clipped one
    post = full_from_sim(sim).clone()
    moved = (post[:, 0:3] - pre[:, 0:3]).norm(dim=1) > 0.05                  # the sim has reset the rows; a draw
    assert moved.sum() >= 6                                                   # past the route end lands back here
    r.collect()
    assert torch.equal(st["full"][:, 1], post.to(st["full"].dtype))
    assert torch.equal(st["prev_action"][:, 1], torch.zeros(n, 4))


def test_collection_action_before_normaliser_update(tmp_path):
    r = make(tmp_path)
    seen, forward = [], r.actor.forward

    def spy(obs, goal):
        seen.append(counts(r))
        return forward(obs, goal)

    r.actor.forward = spy
    for k in range(3):
        r.collect()
        assert seen[k] == [k * 8.0] * 4
        assert counts(r) == [(k + 1) * 8.0] * 4


def test_normalisers_frozen_during_rounds(tmp_path):
    r = make(tmp_path)
    for _ in range(8):
        r.collect()
    before = [(n.count.clone(), n.mean.clone(), n.var.clone()) for n in r.norms]
    r.train_round()
    after = [(n.count.clone(), n.mean.clone(), n.var.clone()) for n in r.norms]
    assert diff(before, after) == []
    assert r.rounds == 1


def test_normalisers_keep_updating_after_rounds(tmp_path):
    r = make(tmp_path, max_iterations=16)
    r.run()
    assert r.rounds == 4
    assert counts(r) == [16 * 8.0] * 4
    r.collect()
    assert counts(r) == [17 * 8.0] * 4
    assert [n.training for n in r.norms] == [False] * 4


def test_collection_actor_train_mode_fp32_no_noise(tmp_path):
    a, b = make(tmp_path, "a"), make(tmp_path, "b")
    seen, forward = [], a.actor.forward

    def spy(obs, goal):
        out = forward(obs, goal)
        seen.append((a.actor.training, obs.dtype, out.dtype, torch.is_autocast_enabled()))
        return out

    a.actor.forward = spy
    for _ in range(3):
        a.collect()
        b.collect()
    assert seen == [(True, torch.float32, torch.float32, False)] * 3
    assert torch.equal(a.replay.storage["action"][:, :3], b.replay.storage["action"][:, :3])
    assert a.replay.storage["action"][:, :3].abs().sum() > 0


def test_rounds_before_8_are_lost(tmp_path):
    r = make(tmp_path, max_iterations=16)
    calls, update = [], r.wm_learner.update

    def spy(batches):
        calls.append(r.replay.num_transitions - 1)   # == the iteration while the buffer is not full
        return update(batches)

    r.wm_learner.update = spy
    r.run()
    assert calls == [8, 10, 13, 15]
    assert r.rounds == 4


def test_round_order(tmp_path):
    r = make(tmp_path)
    for _ in range(8):
        r.collect()
    seq = []
    sample, wm_update, pol_update = r.replay.sample, r.wm_learner.update, r.policy_learner.update

    def spy_sample(length, batch, generator=None):
        seq.append(f"sample{length}")
        assert batch == 16 and generator is None
        return sample(length, batch)

    def spy_wm(batches):
        seq.append("wm_update")
        assert len(batches) == 10
        return wm_update(batches)

    def spy_pol(start, hist=None, pad=None):
        seq.append("policy_update")
        assert hist is None and pad is None and start["full"].shape[0] == 16 and start["full"].dim() == 2
        return pol_update(start, hist, pad)

    r.replay.sample, r.wm_learner.update, r.policy_learner.update = spy_sample, spy_wm, spy_pol
    r.train_round()
    assert seq == ["sample8"] * 10 + ["wm_update", "sample1", "policy_update"]


def test_gru_round_uses_causal_history(tmp_path):
    r = make(tmp_path, arm="gru")
    for _ in range(8):
        r.collect()
    got = {}
    causal, pol_update = r.replay.sample_causal, r.policy_learner.update

    def spy_causal(history, batch):
        got["args"] = (history, batch)
        got["hist"], got["pad"] = causal(history, batch)
        return got["hist"], got["pad"]

    def spy_pol(start, hist=None, pad=None):
        got["update"] = (start, hist, pad)
        return pol_update(start, hist, pad)

    r.replay.sample_causal, r.policy_learner.update = spy_causal, spy_pol
    r.train_round()
    start, hist, pad = got["update"]
    assert got["args"] == (6, 16)
    assert hist is got["hist"] and pad is got["pad"]
    assert diff(start, {k: v[:, -1] for k, v in hist.items()}) == []


def test_save_schedule(tmp_path):
    r = make(tmp_path, max_iterations=21, score_pool=tiny_pool())
    r.run()
    out = tmp_path / "run"
    assert sorted(p.name for p in out.iterdir()) == ["ckpt-000000", "ckpt-000020", "log.jsonl", "resume.pt",
                                                     "snap-000005", "snap-000010"]
    for it in (0, 20):
        d = out / f"ckpt-{it:06d}"
        assert {"wm.pt", "actor.pt", "critic.pt", "meta.json", "score.json"} <= {p.name for p in d.iterdir()}
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        assert (meta["iteration"], meta["transitions"]) == (it, (it + 1) * 8)
        assert meta["cfg"]["seed"] == 0 and meta["imagined"] >= 0 and meta["wall_s"] > 0
        score = json.loads((d / "score.json").read_text(encoding="utf-8"))
        assert len(score["gp"]) == 1 and score["outcome"][0] in ("success", "collision", "timeout")
    for it in (5, 10):
        assert [p.name for p in (out / f"snap-{it:06d}").iterdir()] == ["actor.pt"]
    sd = torch.load(out / "ckpt-000020" / "actor.pt", weights_only=True)
    assert diff(sd, r.actor.state_dict()) == []
    assert torch.load(out / "resume.pt", weights_only=True)["iteration"] == 21


def test_scoring_starts_at_course_start(tmp_path, monkeypatch):
    seen = []

    class Spy(GpuSim):
        def reset(self, layout_index=None):
            out = super().reset(layout_index)
            seen.append((self.rigid.pos.clone(), self.reset_sampler, layout_index.clone()))
            return out

    r = make(tmp_path)
    monkeypatch.setattr(runner_mod, "GpuSim", Spy)
    pool = two_route_pool()
    score_actor(r.actor, pool, ENV, torch.float32, torch.device("cpu"))
    assert len(seen) == 1
    pos, sampler, index = seen[0]
    assert torch.allclose(pos.double(), pool.start, atol=1e-6)
    assert sampler is None
    assert torch.equal(index, torch.arange(2))


def test_score_actor_matches_fly_gpusim(tmp_path, monkeypatch):
    pool = two_route_pool()
    monkeypatch.setattr(gate, "build_pool", lambda ids: pool)
    r = make(tmp_path, pool=pool)
    r.run()                                                    # 16 iterations: a trained, non-trivial actor
    env = EnvConfig(scenario="challenge", max_steps=40)

    def policy(p):
        with torch.inference_mode():
            x = torch.as_tensor(p, dtype=torch.float32)[None]
            return r.actor(x, x[:, 41:44])[0].numpy()

    want = gate.fly_gpusim(policy, [0, 1], env, dtype=torch.float32)
    got = score_actor(r.actor, pool, env, torch.float32, torch.device("cpu"))
    assert got["outcome"] == [w["outcome"] for w in want]
    assert np.allclose(got["gp"], [w["gp"] for w in want], atol=1e-6)
    assert math.isclose(got["gp_mean"], float(np.mean(got["gp"])))


def test_scoring_does_not_change_training(tmp_path):
    ends = []
    for name, score_pool in (("scored", two_route_pool()), ("plain", None)):
        r = make(tmp_path, name, pool=two_route_pool(), score_pool=score_pool, max_iterations=30)
        r.run()
        ends.append({**snapshot(r), "torch_rng": torch.get_rng_state()})
    assert (tmp_path / "scored" / "ckpt-000020" / "score.json").exists()
    assert not (tmp_path / "plain" / "ckpt-000020" / "score.json").exists()
    assert diff(ends[0], ends[1]) == []


def test_final_iteration_is_saved(tmp_path):
    r = make(tmp_path, max_iterations=24, score_pool=tiny_pool())
    r.run()
    out = tmp_path / "run"
    assert sorted(p.name for p in out.iterdir() if p.name.startswith("ckpt-")) == [
        "ckpt-000000", "ckpt-000020", "ckpt-000023"]
    d = out / "ckpt-000023"
    assert {"wm.pt", "actor.pt", "critic.pt", "meta.json", "score.json"} <= {p.name for p in d.iterdir()}
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert (meta["iteration"], meta["transitions"]) == (23, 24 * 8)
    assert diff(torch.load(d / "actor.pt", weights_only=True), r.actor.state_dict()) == []


def test_step1_shares_counted(tmp_path):
    """Spec A15: of the episodes begun by a sampler draw, count those that succeed / collect a bonus on step 1."""
    r = make(tmp_path, max_iterations=3)
    assert r.stats["sampler_starts"] == 0 and not r.fresh.any()       # the first episodes start at the course start
    real = r.sim.step

    def rows(*idx):
        m = torch.zeros(8, dtype=torch.bool)
        m[list(idx)] = True
        return m

    #          terminated   truncated  success    reached
    script = [(rows(0, 3), rows(1), rows(0), rows(0, 2)),     # nobody is fresh; rows 0, 1, 3 end and are redrawn
              (rows(0), rows(), rows(0, 2), rows(0, 1, 2)),   # fresh 0, 1, 3: row 0 succeeds, row 1 gets a bonus;
              #                                                 row 2 is not fresh and must not count
              (rows(), rows(), rows(), rows(1, 4))]           # fresh 0 only; row 1 is past its step 1
    calls = iter(script)

    def fake(action):
        out = list(real(action))
        terminated, truncated, success, reached = next(calls)
        out[3], out[4] = terminated, truncated
        out[5] = {**out[5], "success": success, "reached": reached, "collision": terminated & ~success}
        return tuple(out)

    r.sim.step = fake
    r.run()
    assert (r.stats["sampler_starts"], r.stats["step1_successes"], r.stats["step1_bonuses"]) == (4, 1, 2)
    assert r.fresh.tolist() == [False] * 8
    line = log_lines(tmp_path / "run")[0]
    assert (line["sampler_starts"], line["step1_successes"], line["step1_bonuses"]) == (0, 0, 0)


def test_resume_restores_fresh(tmp_path):
    b = make(tmp_path, "b", max_iterations=12)                 # max_steps 12: the last step ends episodes
    b.run()
    assert b.fresh.any()
    c = Runner.resume(str(tmp_path / "b"), max_iterations=30, pool=tiny_pool(), env_config=ENV)
    assert torch.equal(c.fresh, b.fresh)


def test_resume_bit_identical(tmp_path):
    a = make(tmp_path, "a", pool=two_route_pool(), max_iterations=30, **W3)
    a.run()
    assert len(a.wm_learner.optimizers) == 2 and len(a.policy_learner.actor_optimizers) == 2   # Muon is covered
    assert a.replay.storage["terminated"].any() or a.replay.storage["truncated"].any()
    b = make(tmp_path, "b", pool=two_route_pool(), max_iterations=17, **W3)
    b.run()
    torch.manual_seed(999)                                     # the resume must restore the global RNG itself
    c = Runner.resume(str(tmp_path / "b"), max_iterations=30, pool=two_route_pool(), env_config=ENV)
    assert c.iteration == 17 and c.cfg.max_iterations == 30 and c.cfg.dyn_hidden == (16, 16, 16)
    assert diff(snapshot(b), snapshot(c)) == []
    c.run()
    # b ended at iteration 16, so it saved and scored there and drew one held-out batch that a never drew.
    # heldout_gen feeds only that diagnostic batch; every other field must match bit for bit.
    # test_resume_from_periodic_save covers the same-N resume, where heldout_gen matches too.
    assert diff(snapshot(a), snapshot(c)) == ["/heldout_gen"]
    assert c.stats == a.stats


def test_resume_from_periodic_save(tmp_path):
    a = make(tmp_path, "a", pool=two_route_pool(), max_iterations=30, **W3)
    a.run()
    b = make(tmp_path, "b", pool=two_route_pool(), max_iterations=31, **W3)
    out, copy, save = tmp_path / "b", tmp_path / "resume-20.pt", b.save

    def spy(it=None):
        save(it)
        if it == 20:
            shutil.copy(out / "resume.pt", copy)

    b.save = spy
    b.run()
    assert [x["iteration"] for x in log_lines(out)] == [0, 10, 20, 30]
    shutil.copy(copy, out / "resume.pt")
    c = Runner.resume(str(out), max_iterations=30, pool=two_route_pool(), env_config=ENV)
    assert c.iteration == 21
    assert [x["iteration"] for x in log_lines(out)] == [0, 10, 20]       # the line from iteration 30 is cut
    c.run()
    assert diff(snapshot(a), snapshot(c)) == []
    assert [{k: v for k, v in x.items() if k != "wall_s"} for x in log_lines(out)] == \
           [{k: v for k, v in x.items() if k != "wall_s"} for x in log_lines(tmp_path / "a")]


def test_wall_limit_stops_and_saves_resume(tmp_path):
    r = make(tmp_path, max_iterations=16, wall_limit_s=1e-9)
    r.run()
    assert r.iteration == 1
    state = torch.load(tmp_path / "run" / "resume.pt", weights_only=True)
    assert state["iteration"] == 1 and state["cfg"]["max_iterations"] == 16
    assert not (tmp_path / "run" / "resume.pt.tmp").exists()


def test_log_jsonl_fields(tmp_path):
    r = make(tmp_path, max_iterations=16)
    r.run()
    first, line = log_lines(tmp_path / "run")
    assert (first["iteration"], first["transitions"], first["imagined"]) == (0, 8, 0)
    for key in ("iteration", "transitions", "Loss/state", "Policy/return", "wall_s", "imagined"):
        assert math.isfinite(line[key]), key
    assert (line["iteration"], line["transitions"]) == (10, 88)
    assert line["imagined"] == 2 * 16 * 4            # rounds at iterations 8 and 10
    assert r.imagined_steps == 4 * 16 * 4            # 4 rounds x policy_batch 16 x horizon 4
    assert 0 < first["wall_s"] < line["wall_s"] <= r.train_wall_s


def test_wm_heldout_written(tmp_path):
    r = make(tmp_path, max_iterations=21)
    r.run()
    out = tmp_path / "run"
    assert not (out / "ckpt-000000" / "wm_heldout.json").exists()
    held = json.loads((out / "ckpt-000020" / "wm_heldout.json").read_text(encoding="utf-8"))
    assert len(held) == 4
    for name, v in held.items():
        assert math.isfinite(v["rms_step7"]) and v["rms_step7"] > 0, name
        assert math.isfinite(v["rms_mean"]) and v["rms_mean"] > 0, name


def test_heldout_does_not_change_training(tmp_path):
    ends = []
    for name, stub in (("held", False), ("stubbed", True)):
        r = make(tmp_path, name, max_iterations=30)
        if stub:
            r._heldout = dict
        r.run()
        ends.append(snapshot(r))
    assert (tmp_path / "held" / "ckpt-000020" / "wm_heldout.json").read_text(encoding="utf-8") != "{}"
    ends[1]["heldout_gen"] = ends[0]["heldout_gen"]           # the only state the held-out draw may advance
    assert diff(ends[0], ends[1]) == []


# ---------------------------------------------------------------- spec section 12 (variant N)
def _sha(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def test_switch_off_is_bit_identical_to_the_main_run_code(tmp_path):
    # tests/sm_switch_off_pin.json was written by this same recipe on the code of commit b388d64 (the code of
    # the nine main runs), before the switch existed. Bit-exact on the machine that wrote it (WSL, CPU).
    pin = json.loads((Path(__file__).parent / "sm_switch_off_pin.json").read_text(encoding="utf-8"))
    r = make(tmp_path, "pin", pool=two_route_pool(), max_iterations=30, **W3)
    assert r.cfg.no_success_term is False and r.imagined.no_success_term is False
    r.run()
    lines = [{k: v for k, v in x.items() if k != "wall_s"} for x in log_lines(tmp_path / "pin")]
    assert [sorted(x) for x in lines] == [sorted(x) for x in pin["log"]]
    assert lines == pin["log"]
    assert _sha(r.actor.state_dict()) == pin["actor"]
    assert _sha(r.critic.state_dict()) == pin["critic"]
    assert _sha(r.dynamics.state_dict()) == pin["wm"]


def test_no_success_term_reaches_env_log_and_meta(tmp_path):
    r = make(tmp_path, max_iterations=16, no_success_term=True)
    assert r.imagined.no_success_term is True
    r.run()
    line = log_lines(tmp_path / "run")[-1]
    assert 0.0 <= line["Imag/final_reached"] <= 1.0 and math.isfinite(line["Imag/final_dist_after"])
    meta = json.loads((tmp_path / "run" / "ckpt-000015" / "meta.json").read_text(encoding="utf-8"))
    assert meta["cfg"]["no_success_term"] is True
    c = Runner.resume(str(tmp_path / "run"), max_iterations=20, pool=tiny_pool(), env_config=ENV)
    assert c.cfg.no_success_term is True and c.imagined.no_success_term is True


def test_resume_fills_cfg_keys_missing_from_an_old_resume_file(tmp_path):
    b = make(tmp_path, "b", max_iterations=12)
    b.run()
    path = tmp_path / "b" / "resume.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    del state["cfg"]["no_success_term"]
    torch.save(state, path)
    c = Runner.resume(str(tmp_path / "b"), max_iterations=30, pool=tiny_pool(), env_config=ENV)
    assert c.cfg.no_success_term is False and c.iteration == 12


class _FakeRunner:
    made = None
    resume_cfg = None

    def __init__(self, cfg, pool=None, score_pool=None):
        self.cfg = cfg
        _FakeRunner.made.append(self)

    @classmethod
    def resume(cls, out, max_iterations=None, pool=None, score_pool=None):
        return cls(cls.resume_cfg)

    def run(self):
        pass


def test_cli_no_success_term_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "Runner", _FakeRunner)
    _FakeRunner.made = []
    base = ["--max-iterations", "1", "--out", str(tmp_path / "x"), "--device", "cpu"]
    runner_mod.main(base)
    runner_mod.main([*base, "--no-success-term"])
    assert [r.cfg.no_success_term for r in _FakeRunner.made] == [False, True]


@pytest.mark.parametrize("saved, flag", [(False, True), (True, False)])
def test_cli_refuses_a_resume_whose_switch_differs(tmp_path, monkeypatch, saved, flag):
    monkeypatch.setattr(runner_mod, "Runner", _FakeRunner)
    _FakeRunner.made = []
    _FakeRunner.resume_cfg = RunnerCfg(no_success_term=saved)
    (tmp_path / "resume.pt").write_bytes(b"")
    argv = ["--max-iterations", "1", "--out", str(tmp_path), "--device", "cpu", "--resume"]
    with pytest.raises(SystemExit, match="no-success-term"):
        runner_mod.main(argv + (["--no-success-term"] if flag else []))
    _FakeRunner.resume_cfg = RunnerCfg(no_success_term=flag)
    runner_mod.main(argv + (["--no-success-term"] if flag else []))
