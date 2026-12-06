import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import torch
from sm_fixtures import tiny_pool, two_route_pool

from dreamnav.config import EnvConfig
from dreamnav.supermimic.nets import MultiEncoderAE
from dreamnav.supermimic.runner import Runner, RunnerCfg, score_actor

SPEC = importlib.util.spec_from_file_location(
    "score_snaps", Path(__file__).resolve().parents[1] / "scripts" / "p12r" / "score_snaps.py")
sp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sp)

ENV = EnvConfig(scenario="challenge", max_steps=12)   # short episodes: every env is done within 12 steps
HIDDEN = (16,)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A tiny finished run: ckpt-000000, ckpt-000020 (scored by the runner), snap-000005, snap-000010."""
    out = tmp_path_factory.mktemp("trained") / "run"
    cfg = RunnerCfg(arm="mlp", seed=1, n_envs=8, max_iterations=21, out=str(out), buffer_size=32, save_interval=20,
                    snapshot_interval=5, snapshot_until=10, wm_batches=10, wm_batch=16, wm_horizon=8,
                    policy_batch=16, horizon=4, device="cpu", dyn_hidden=HIDDEN, actor_hidden=HIDDEN,
                    critic_hidden=HIDDEN, score_ids=(7, 8))
    Runner(cfg, pool=two_route_pool(), score_pool=two_route_pool(), env_config=ENV).run()
    return out


@pytest.fixture
def run(trained, tmp_path):
    out = tmp_path / "run"
    shutil.copytree(trained, out)
    return out


def listing(run):
    return sorted(str(p.relative_to(run)).replace("\\", "/") for p in Path(run).rglob("*"))


def expected(d, config=ENV, pool=None):
    actor = MultiEncoderAE(hidden=HIDDEN)
    actor.load_state_dict(torch.load(Path(d) / "actor.pt", map_location="cpu", weights_only=True))
    return score_actor(actor, two_route_pool() if pool is None else pool, config, torch.float32, torch.device("cpu"))


def stored(d):
    return json.loads((Path(d) / "score.json").read_text(encoding="utf-8"))


def test_fixture_saves_differ(trained):
    """Guard on the fixture: the four saves score differently, so a tool that reads the wrong actor is caught."""
    gps = [tuple(expected(trained / n)["gp"]) for n in ("ckpt-000000", "snap-000005", "snap-000010", "ckpt-000020")]
    assert len(set(gps)) == 4
    assert sorted(p.name for p in (trained / "snap-000005").iterdir()) == ["actor.pt"]


def test_env_is_the_challenge_scenario():
    assert sp.ENV == EnvConfig(scenario="challenge")


def test_dirs_literal(run):
    (run / "snap-00001").mkdir()                       # 5 digits
    shutil.copy(run / "snap-000005" / "actor.pt", run / "snap-00001" / "actor.pt")
    (run / "snap-000015").mkdir()                      # no actor.pt
    (run / "snap-000099x").mkdir()                     # trailing text
    shutil.copy(run / "snap-000005" / "actor.pt", run / "snap-000099x" / "actor.pt")
    (run / "snap-000030").write_text("a file", encoding="utf-8")
    (run / "xsnap-000040").mkdir()                     # leading text
    shutil.copy(run / "snap-000005" / "actor.pt", run / "xsnap-000040" / "actor.pt")
    assert [d.name for d in sp.dirs(run, sp.SNAP)] == ["snap-000005", "snap-000010"]
    assert [d.name for d in sp.dirs(run, sp.CKPT)] == ["ckpt-000000", "ckpt-000020"]
    assert all(isinstance(d, Path) and d.parent == run for d in sp.dirs(run, sp.SNAP))


def test_run_cfg_is_the_first_saves_cfg(run):
    meta = json.loads((run / "ckpt-000020" / "meta.json").read_text(encoding="utf-8"))
    meta["cfg"]["seed"] = 99
    (run / "ckpt-000020" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    cfg = sp.run_cfg(run)
    assert (cfg["seed"], cfg["actor_hidden"], cfg["dtype"], cfg["score_ids"]) == (1, [16], "float32", [7, 8])
    (run / "ckpt-000000" / "meta.json").unlink()       # a save without meta.json is passed over
    assert sp.run_cfg(run)["seed"] == 99


def test_run_cfg_without_a_save_stops(run):
    shutil.rmtree(run / "ckpt-000000")
    shutil.rmtree(run / "ckpt-000020")
    with pytest.raises(SystemExit) as e:
        sp.run_cfg(run)
    assert "meta.json" in str(e.value)


def test_verify_reproduces_the_runners_scores(run):
    before = listing(run)
    lines = []
    rows = sp.verify(run, two_route_pool(), ENV, "cpu", log=lines.append)
    assert rows == [{"label": "ckpt-000000", "same": True, "max_gp_diff": 0.0},
                    {"label": "ckpt-000020", "same": True, "max_gp_diff": 0.0}]
    assert listing(run) == before                      # verify writes nothing
    assert lines == ["VERIFY ckpt-000000 same=True max_gp_diff=0", "VERIFY ckpt-000020 same=True max_gp_diff=0"]


def test_verify_flags_a_changed_gp(run):
    score = stored(run / "ckpt-000020")
    score["gp"][1] += 0.25
    (run / "ckpt-000020" / "score.json").write_text(json.dumps(score), encoding="utf-8")
    rows = sp.verify(run, two_route_pool(), ENV, "cpu", log=lambda s: None)
    assert rows[0] == {"label": "ckpt-000000", "same": True, "max_gp_diff": 0.0}
    assert rows[1]["label"] == "ckpt-000020" and rows[1]["same"] is False
    assert rows[1]["max_gp_diff"] == pytest.approx(0.25, abs=1e-12)
    assert stored(run / "ckpt-000020") == score         # verify leaves a differing stored score as it found it


def test_verify_flags_a_changed_outcome_and_a_changed_mean(run):
    score = stored(run / "ckpt-000000")
    score["outcome"][0] = "collision" if score["outcome"][0] != "collision" else "timeout"
    (run / "ckpt-000000" / "score.json").write_text(json.dumps(score), encoding="utf-8")
    score = stored(run / "ckpt-000020")
    score["gp_mean"] += 0.5
    (run / "ckpt-000020" / "score.json").write_text(json.dumps(score), encoding="utf-8")
    rows = sp.verify(run, two_route_pool(), ENV, "cpu", log=lambda s: None)
    assert rows == [{"label": "ckpt-000000", "same": False, "max_gp_diff": 0.0},
                    {"label": "ckpt-000020", "same": False, "max_gp_diff": 0.0}]


def test_verify_limit_and_missing_score(run):
    rows = sp.verify(run, two_route_pool(), ENV, "cpu", limit=1, log=lambda s: None)
    assert [r["label"] for r in rows] == ["ckpt-000000"]
    (run / "ckpt-000000" / "score.json").unlink()      # an unscored save is passed over, not counted
    rows = sp.verify(run, two_route_pool(), ENV, "cpu", limit=1, log=lambda s: None)
    assert [r["label"] for r in rows] == ["ckpt-000020"]


def test_verify_does_not_score_snaps(run):
    sp.verify(run, two_route_pool(), ENV, "cpu", log=lambda s: None)
    assert not (run / "snap-000005" / "score.json").exists()


def test_score_snaps_writes_the_ckpt_format(run):
    want = {n: expected(run / n) for n in ("snap-000005", "snap-000010")}
    ckpts = {n: (run / n / "score.json").read_bytes() for n in ("ckpt-000000", "ckpt-000020")}
    lines = []
    done = sp.score_snaps(run, two_route_pool(), ENV, "cpu", log=lines.append)
    assert done == ["snap-000005", "snap-000010"]
    for name, score in want.items():
        d = run / name
        assert sorted(p.name for p in d.iterdir()) == ["actor.pt", "score.json"]   # no temporary file left
        assert (d / "score.json").read_text(encoding="utf-8") == json.dumps(score)
        assert list(stored(d)) == ["gp", "outcome", "gp_mean"] == list(stored(run / "ckpt-000000"))
    assert lines == [f"SNAP {n} gp_mean={want[n]['gp_mean']:.4f}" for n in ("snap-000005", "snap-000010")]
    assert {n: (run / n / "score.json").read_bytes() for n in ckpts} == ckpts       # K1 scores untouched


def test_score_snaps_skips_scored_snaps(run):
    (run / "snap-000005" / "score.json").write_text("SENTINEL", encoding="utf-8")
    assert sp.score_snaps(run, two_route_pool(), ENV, "cpu", log=lambda s: None) == ["snap-000010"]
    assert (run / "snap-000005" / "score.json").read_text(encoding="utf-8") == "SENTINEL"
    assert sp.score_snaps(run, two_route_pool(), ENV, "cpu", log=lambda s: None) == []


def test_score_snaps_write_is_atomic(run, monkeypatch):
    """The score is written to score.json.tmp and renamed, so a killed job never leaves a half score.json."""
    seen = []
    real = sp.os.replace

    def replace(src, dst):
        seen.append((Path(src).name, Path(dst).name, Path(src).parent == Path(dst).parent, Path(dst).exists(),
                     json.loads(Path(src).read_text(encoding="utf-8"))["gp_mean"]))
        real(src, dst)

    monkeypatch.setattr(sp.os, "replace", replace)
    sp.score_snaps(run, two_route_pool(), ENV, "cpu", log=lambda s: None)
    assert seen == [("score.json.tmp", "score.json", True, False, stored(run / n)["gp_mean"])
                    for n in ("snap-000005", "snap-000010")]


def test_scoring_arguments(run, monkeypatch):
    """score_actor gets the given pool and config, the run's dtype, a torch.device and the directory's actor."""
    calls = []

    def fake(actor, pool, config, dtype, device):
        calls.append((actor, pool, config, dtype, device))
        return {"gp": [0.5], "outcome": ["timeout"], "gp_mean": 0.5}

    monkeypatch.setattr(sp, "score_actor", fake)
    for name in ("ckpt-000000", "ckpt-000020"):
        meta = json.loads((run / name / "meta.json").read_text(encoding="utf-8"))
        meta["cfg"]["dtype"] = "float64"
        (run / name / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    pool, config = tiny_pool(), EnvConfig(scenario="challenge", max_steps=7)
    assert sp.score_snaps(run, pool, config, "cpu", log=lambda s: None) == ["snap-000005", "snap-000010"]
    assert stored(run / "snap-000010") == {"gp": [0.5], "outcome": ["timeout"], "gp_mean": 0.5}
    assert len(calls) == 2
    for (actor, got_pool, got_config, dtype, device), name in zip(calls, ("snap-000005", "snap-000010"), strict=True):
        assert got_pool is pool and got_config is config and dtype is torch.float64
        assert isinstance(device, torch.device) and device == torch.device("cpu")
        assert isinstance(actor, MultiEncoderAE) and not actor.training
        sd = torch.load(run / name / "actor.pt", map_location="cpu", weights_only=True)
        got = actor.state_dict()
        assert sd.keys() == got.keys() and all(torch.equal(sd[k], got[k]) for k in sd)
        assert next(actor.parameters()).dtype == torch.float32


def _record(monkeypatch, verify_rows=None):
    calls = []
    monkeypatch.setattr(sp, "score_snaps", lambda *a, **k: calls.append(("snaps", a, k)) or ["snap-000005"])
    monkeypatch.setattr(sp, "verify", lambda *a, **k: calls.append(("verify", a, k)) or verify_rows)
    return calls


def test_main_scores_snaps_with_the_pool_file(run, tmp_path, monkeypatch, capsys):
    calls = _record(monkeypatch)
    monkeypatch.setattr(sp, "build_pool", lambda *a, **k: pytest.fail("build_pool called although a file was given"))
    path = tmp_path / "score.pt"
    two_route_pool().save(path)
    assert sp.main(["--run", str(run), "--score-pool", str(path), "--device", "cpu"]) == 0
    (kind, args, kwargs), = calls
    assert kind == "snaps" and kwargs == {} and len(args) == 4
    assert (str(args[0]), args[2], args[3]) == (str(run), sp.ENV, "cpu")
    assert torch.equal(args[1].start, two_route_pool().start) and len(args[1].ids) == 2
    assert capsys.readouterr().out.splitlines()[-1] == "SNAPS scored 1"


def test_main_builds_the_runs_score_pool_and_defaults_to_cuda(run, monkeypatch):
    calls = _record(monkeypatch)
    built = []
    monkeypatch.setattr(sp, "build_pool", lambda ids: built.append(ids) or "POOL")
    assert sp.main(["--run", str(run)]) == 0
    assert built == [[7, 8]]
    assert [(kind, args[1], args[3]) for kind, args, _ in calls] == [("snaps", "POOL", "cuda")]


@pytest.mark.parametrize("rows,code,line", [
    ([{"label": "ckpt-000000", "same": True, "max_gp_diff": 0.0},
      {"label": "ckpt-000020", "same": True, "max_gp_diff": 0.0}], 0, "VERIFY 2/2 identical"),
    ([{"label": "ckpt-000000", "same": True, "max_gp_diff": 0.0},
      {"label": "ckpt-000020", "same": False, "max_gp_diff": 0.0}], 1, "VERIFY 1/2 identical"),
    ([], 1, "VERIFY 0/0 identical"),
])
def test_main_verify(run, monkeypatch, capsys, rows, code, line):
    calls = _record(monkeypatch, verify_rows=rows)
    monkeypatch.setattr(sp, "build_pool", lambda ids: "POOL")
    assert sp.main(["--run", str(run), "--verify", "3", "--device", "cpu"]) == code
    (kind, args, kwargs), = calls
    assert kind == "verify" and kwargs == {"limit": 3}
    assert (str(args[0]), args[1], args[2], args[3]) == (str(run), "POOL", sp.ENV, "cpu")
    assert capsys.readouterr().out.splitlines()[-1] == line


def test_main_end_to_end_on_cpu(run, tmp_path):
    """No stand-ins: the pool file, the challenge config and the run's own cfg give the independently computed score."""
    path = tmp_path / "score.pt"
    two_route_pool().save(path)
    env = EnvConfig(scenario="challenge", max_steps=12)
    want = expected(run / "snap-000010", config=sp.ENV)
    assert want != expected(run / "snap-000010", config=env)       # the full-length episode differs from the short one
    (run / "snap-000005" / "score.json").write_text("SENTINEL", encoding="utf-8")   # one full-length scoring only
    assert sp.main(["--run", str(run), "--score-pool", str(path), "--device", "cpu"]) == 0
    assert stored(run / "snap-000010") == want
    # the run's own scores came from 12-step episodes, so the full-length config must not reproduce them
    assert sp.main(["--run", str(run), "--score-pool", str(path), "--device", "cpu", "--verify", "1"]) == 1
