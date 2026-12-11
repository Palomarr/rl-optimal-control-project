import os
import platform
import sys
from pathlib import Path

import pytest
import torch
from sm_fixtures import tiny_pool

from dreamnav.gpusim.sim import GpuSim
from dreamnav.gpusim.subgoal import batched_subgoal

GOLDEN = Path(__file__).parent / "golden" / "sm_sim_hook.pt"
GOLDEN_PLATFORM = GOLDEN.with_suffix(".platform")
F64 = torch.float64
# On a machine other than the one that recorded the golden, the rollout is compared within CLOSE_ATOL over its
# first CLOSE_STEPS steps: rounding differs between CPUs, and that drift is still far below CLOSE_ATOL there.
CLOSE_STEPS = 20
CLOSE_ATOL = 1e-5
SERIES = ("obs", "policy_obs", "reward", "terminated", "truncated")


class StubSampler:
    """Every row: leg 1 of the tiny pool ((-1, 0) -> (1, 0)) at arc 0.4, i.e. xy (-0.6, 0)."""

    def __init__(self, n, pos_dtype=F64):
        self.n, self.pos_dtype = n, pos_dtype
        self.calls = []

    def draw(self, mask, layout_index):
        self.calls.append((mask.clone(), layout_index.clone()))
        return {"pos": torch.tensor([-0.6, 0.0, 1.0], dtype=self.pos_dtype).repeat(self.n, 1),
                "goal_index": torch.ones(self.n, dtype=torch.int64),
                "tracker_arc": torch.full((self.n,), 0.4, dtype=F64)}


def _rollout(steps=300, after_reset=None):
    sim = GpuSim(tiny_pool(), 8, "cpu", seed=5)
    sim.reset()
    if after_reset is not None:
        after_reset(sim)
    generator = torch.Generator().manual_seed(11)
    keys = SERIES
    out = {k: [] for k in keys}
    for _ in range(steps):
        action = torch.rand(8, 4, generator=generator) * 2.0 - 1.0
        obs, policy_obs, reward, terminated, truncated, _ = sim.step(action)
        for k, v in zip(keys, (obs, policy_obs, reward, terminated, truncated), strict=True):
            out[k].append(v.clone())
    out = {k: torch.stack(v) for k, v in out.items()}
    state = sim.get_state()
    out.update({f"state_{k}": v for k, v in state.items()})
    return out


def _fingerprint():
    """CPU model and torch version: a bit-exact golden only holds on the machine that recorded it."""
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            cpu = next((x.split(":", 1)[1].strip() for x in f if x.startswith("model name")), cpu)
    except OSError:
        pass
    return f"{cpu} | torch {torch.__version__}"


def _assert_exact(out, golden):
    assert set(out) == set(golden)
    for k in golden:
        assert out[k].dtype == golden[k].dtype, k
        assert torch.equal(out[k], golden[k]), k


def _assert_close(out, golden, steps=CLOSE_STEPS, atol=CLOSE_ATOL):
    """The first `steps` steps of the rollout against the golden: flags equal, numbers within `atol`."""
    for k in SERIES:
        a, b = out[k][:steps], golden[k][:steps]
        assert a.shape == b.shape and a.shape[0] == steps, k
        assert a.dtype == b.dtype, k
        if a.dtype == torch.bool:
            assert torch.equal(a, b), k
        else:
            worst = (a.double() - b.double()).abs().max().item()
            assert worst <= atol, (k, worst)


def _nudge(amount):
    def after_reset(sim):
        sim.rigid.pos.add_(amount)
    return after_reset


def test_sim_identical_without_sampler():
    if os.environ.get("P12R_WRITE_GOLDEN") == "1":
        GOLDEN_PLATFORM.write_text(_fingerprint() + chr(10), encoding="utf-8")
    recorded = GOLDEN_PLATFORM.read_text(encoding="utf-8").strip()
    if recorded != _fingerprint():
        # another CPU or torch build rounds differently: no bit-exact compare, the tolerance one instead
        _assert_close(_rollout(CLOSE_STEPS), torch.load(GOLDEN, weights_only=True))
        return
    out = _rollout()
    if os.environ.get("P12R_WRITE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(exist_ok=True)
        torch.save(out, GOLDEN)
    golden = torch.load(GOLDEN, weights_only=True)
    assert int((golden["terminated"] | golden["truncated"]).sum()) >= 3
    _assert_exact(out, golden)


def test_sim_close_compare_runs_on_another_machine(monkeypatch):
    """The branch a machine with another fingerprint takes: it must compare, not skip, and pass on this code."""
    seen = []
    monkeypatch.setattr(sys.modules[__name__], "_fingerprint", lambda: "another machine")
    monkeypatch.setattr(sys.modules[__name__], "_assert_close", lambda out, golden: seen.append(len(out["obs"])))
    monkeypatch.setattr(sys.modules[__name__], "_assert_exact", lambda out, golden: seen.append("exact"))
    monkeypatch.delenv("P12R_WRITE_GOLDEN", raising=False)
    try:
        test_sim_identical_without_sampler()
    except pytest.skip.Exception:
        pytest.fail("another machine skipped the golden compare instead of running the tolerance one")
    assert seen == [CLOSE_STEPS]


def test_sim_close_compare_passes_rounding_and_fails_a_moved_start():
    golden = torch.load(GOLDEN, weights_only=True)
    _assert_close(_rollout(CLOSE_STEPS), golden)
    # known-good: a start moved by rounding size (1e-13 m, far above one fp64 ulp) still passes
    rounded = _rollout(CLOSE_STEPS, _nudge(1e-13))
    assert not torch.equal(rounded["reward"], golden["reward"][:CLOSE_STEPS])
    _assert_close(rounded, golden)
    # known-bad: a start moved by 0.1 mm, far less than any sampler draw would move it, fails
    with pytest.raises(AssertionError):
        _assert_close(_rollout(CLOSE_STEPS, _nudge(1e-4)), golden)
    # known-bad: a flipped episode-end flag fails
    flipped = {k: v.clone() for k, v in _rollout(CLOSE_STEPS).items()}
    flipped["terminated"][3, 0] = True
    with pytest.raises(AssertionError):
        _assert_close(flipped, golden)


def test_sim_has_no_sampler_by_default():
    assert GpuSim(tiny_pool(), 2, "cpu").reset_sampler is None


def test_reset_rows_override_fields():
    for dtype in (torch.float64, torch.float32):
        sim = GpuSim(tiny_pool(), 3, "cpu", dtype=dtype)
        sim.reset()
        before = sim.get_state()
        mask = torch.tensor([False, True, False])
        sim.reset_rows(mask, torch.zeros(3, dtype=torch.int64), start_override=StubSampler(3).draw(mask, mask.long()))
        assert sim.rigid.pos.dtype == dtype
        assert torch.equal(sim.rigid.pos[1], torch.tensor([-0.6, 0.0, 1.0], dtype=dtype))
        assert torch.equal(sim.rigid.vel[1], torch.zeros(3, dtype=dtype))
        assert torch.equal(sim.rigid.ang_vel[1], torch.zeros(3, dtype=dtype))
        assert torch.equal(sim.rigid.quat[1], torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=dtype))
        assert sim.goal_index.tolist() == [0, 1, 0] and sim.goal_index.dtype == torch.int64
        assert sim.tracker_leg.tolist()[1] == 1 and sim.tracker_leg.dtype == torch.int64
        assert sim.tracker_arc[1].item() == 0.4 and sim.tracker_arc.dtype == F64
        for k in ("pos", "goal_index", "tracker_leg", "tracker_arc"):
            assert torch.equal(sim.get_state()[k][[0, 2]], before[k][[0, 2]]), k


def test_sim_reset_uses_sampler():
    sim = GpuSim(tiny_pool(), 4, "cpu")
    sim.reset()
    stub = StubSampler(4)
    sim.reset_sampler = stub
    _, policy_obs, _, terminated, truncated, _ = sim.step(torch.zeros(4, 4))
    assert not bool((terminated | truncated).any())
    assert stub.calls == []
    sim.steps[2] = sim.config.max_steps - 1
    _, _, _, terminated, truncated, _ = sim.step(torch.zeros(4, 4))
    assert truncated.tolist() == [False, False, True, False] and not bool(terminated.any())
    assert len(stub.calls) == 1
    assert stub.calls[0][0].tolist() == [False, False, True, False]
    assert stub.calls[0][1].shape == (4,) and stub.calls[0][1].dtype == torch.int64
    assert sim.goal_index.tolist() == [0, 0, 1, 0]
    assert sim.tracker_leg.tolist() == [0, 0, 1, 0]
    assert abs(sim.tracker_arc[2].item() - 0.4) < 1e-12
    assert int(sim.steps[2]) == 0
    pos = sim.rigid.pos
    assert torch.equal(pos[2], torch.tensor([-0.6, 0.0, 1.0], dtype=F64))
    assert bool((pos[[0, 1, 3], 0] < -2.0).all())
    assert torch.equal(sim.rigid.vel[2], torch.zeros(3, dtype=F64))
    assert torch.equal(sim.rigid.quat[2], torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=F64))
    pool = sim.pool
    point, _ = batched_subgoal(pool.paths[:1, 1], pool.goals[:1, 1], pos[2:3], torch.tensor([0.4], dtype=F64))
    expected = (point - pos[2:3]).to(torch.float32)[0]
    assert torch.allclose(expected, torch.tensor([0.8, 0.0, 0.0]), atol=1e-6)
    # not torch.equal: the batch-of-1 recomputation rounds differently from the sim on some CPUs (6.6e-20 seen)
    assert torch.allclose(policy_obs[2, 41:44], expected, rtol=0.0, atol=1e-6)


def test_sim_reset_call_ignores_sampler():
    sim = GpuSim(tiny_pool(), 4, "cpu")
    stub = StubSampler(4)
    sim.reset_sampler = stub
    sim.reset(torch.zeros(4, dtype=torch.int64))
    assert stub.calls == []
    assert torch.equal(sim.rigid.pos, sim.pool.start[:1].expand(4, 3).to(F64))
    assert sim.goal_index.tolist() == [0, 0, 0, 0]
    sim.reset()
    assert stub.calls == []
