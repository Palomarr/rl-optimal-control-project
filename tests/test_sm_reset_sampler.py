import pytest
import torch
from sm_fixtures import tiny_pool, two_route_pool

from dreamnav.supermimic.reset_sampler import (
    BIN_LEN,
    ReturnSampler,
    leg_lengths,
    point_at_arc,
    route_bin,
)

F64 = torch.float64


def _window(sampler, bins, rewards, collided=(), success=(), timed_out=()):
    """Fill a 1-env sampler's window directly (column lists) and return its returns."""
    h = sampler.horizon
    sampler.ring_bin[0] = torch.tensor(bins)
    sampler.ring_reward[0] = torch.tensor(rewards, dtype=F64)
    for ring, columns in ((sampler.ring_terminated, collided), (sampler.ring_clip_end, success),
                          (sampler.ring_timed_out, timed_out)):
        ring[0] = torch.tensor([t in columns for t in range(h)])
    return sampler._returns()[0][0]


def _record(sampler, bins, rewards, collided=None, success=None, truncated=None):
    n = sampler.n
    false = torch.zeros(n, dtype=torch.bool)
    as_bool = lambda x: false.clone() if x is None else torch.tensor(x)
    sampler.record(torch.tensor(bins), torch.tensor(rewards, dtype=F64), as_bool(collided), as_bool(success),
                   as_bool(truncated))


def test_bin_len():
    assert BIN_LEN == 0.8


def test_leg_lengths_literal():
    paths = torch.tensor([[[[0.0, 0.0], [3.0, 4.0], [3.0, 5.0], [9.0, 9.0]],
                           [[0.0, 0.0], [1.0, 0.0], [1.0, 2.0], [1.0, 2.0]],
                           [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]]], dtype=F64)
    path_len = torch.tensor([[3, 4, 1]])
    assert torch.allclose(leg_lengths(paths, path_len), torch.tensor([[6.0, 3.0, 0.0]], dtype=F64), atol=1e-12)
    pool = two_route_pool()
    assert torch.allclose(leg_lengths(pool.paths, pool.path_len),
                          torch.tensor([[2.0, 2.0, 2.0], [1.0, 1.0, 1.0]], dtype=F64), atol=1e-12)


def test_point_at_arc_literal():
    path = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]], dtype=F64).expand(5, 3, 2)
    arc = torch.tensor([0.5, 2.0, 9.0, -1.0, 1.0], dtype=F64)
    out = point_at_arc(path, torch.full((5,), 3), arc)
    expected = torch.tensor([[0.5, 0.0], [1.0, 1.0], [1.0, 2.0], [0.0, 0.0], [1.0, 0.0]], dtype=F64)
    assert torch.allclose(out, expected, atol=1e-12)


def test_point_at_arc_uses_only_the_first_n_points():
    path = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]]], dtype=F64)
    out = point_at_arc(path, torch.tensor([2]), torch.tensor([2.0], dtype=F64))
    assert torch.allclose(out, torch.tensor([[1.0, 0.0]], dtype=F64), atol=1e-12)


def test_route_bin_literal():
    leg_len = torch.tensor([[2.0, 1.0, 3.0]], dtype=F64).expand(4, 3)
    goal_index = torch.tensor([1, 0, 2, 3])
    arc = torch.tensor([0.5, 0.79, 0.3, 0.3], dtype=F64)
    out = route_bin(leg_len, goal_index, arc)
    assert out.dtype == torch.int64
    assert out.tolist() == [3, 0, 4, 4]


def test_sampler_initial_state():
    sampler = ReturnSampler(two_route_pool(), n_envs=3)
    assert sampler.n_bins == 8
    assert torch.equal(sampler.leg_len, torch.tensor([[2.0, 2.0, 2.0], [1.0, 1.0, 1.0]], dtype=F64))
    assert torch.equal(sampler.value, torch.full((8,), 560.0, dtype=F64))
    assert torch.equal(sampler.count, torch.zeros(8, dtype=F64))
    assert torch.equal(sampler.effort, torch.zeros(8, dtype=F64))
    assert sampler.valid.tolist() == [[True] * 8, [True] * 4 + [False] * 4]
    assert (sampler.gamma, sampler.horizon, sampler.memory) == (0.99, 20, 256.0)
    assert (sampler.steepness, sampler.explore, sampler.keep) == (25.0, 0.5, 0.1)
    assert sampler.ring_bin.shape == (3, 20)


def test_sampler_initial_uniform():
    sampler = ReturnSampler(two_route_pool(), n_envs=1)
    for _ in range(19):
        _record(sampler, [0], [1.0])
        assert torch.equal(sampler.probs, torch.full((8,), 0.125, dtype=F64))
    assert sampler.position == 19
    _record(sampler, [0], [1.0])
    assert sampler.position == 0
    assert not torch.equal(sampler.probs, torch.full((8,), 0.125, dtype=F64))
    assert float(sampler.probs.sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(sampler.count.sum()) == 1.0


def test_sampler_distribution_literal():
    sampler = ReturnSampler(tiny_pool(), n_envs=1)
    sampler.n_bins = 3
    sampler.value = torch.tensor([560.0, 280.0, 0.0], dtype=F64)
    sampler.effort = torch.zeros(3, dtype=F64)
    focus = torch.softmax(torch.tensor([-25.0, -12.5, 0.0], dtype=F64), dim=0)
    probs = sampler._distribution()
    expected = 0.5 / 3 + 0.4 * focus + 0.1 * focus ** 2 / (focus ** 2).sum()
    assert torch.allclose(probs, expected, atol=1e-9, rtol=0)
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-12)
    assert probs[2] > 0.6


def test_sampler_effort_accumulates():
    sampler = ReturnSampler(tiny_pool(), n_envs=1)
    sampler.n_bins = 3
    sampler.effort = torch.zeros(3, dtype=F64)
    sampler.value = torch.tensor([560.0, 280.0, 0.0], dtype=F64)
    first = torch.softmax(torch.tensor([-25.0, -12.5, 0.0], dtype=F64), dim=0)
    sampler._distribution()
    sampler.value = torch.tensor([0.0, 280.0, 560.0], dtype=F64)
    second = torch.softmax(torch.tensor([0.0, -12.5, -25.0], dtype=F64), dim=0)
    probs = sampler._distribution()
    effort = first ** 2 + second ** 2
    assert torch.allclose(sampler.effort, effort, atol=1e-12, rtol=0)
    assert torch.allclose(probs, 0.5 / 3 + 0.4 * second + 0.1 * effort / effort.sum(), atol=1e-9, rtol=0)


def test_sampler_update_memory_rule():
    sampler = ReturnSampler(tiny_pool(), n_envs=4, horizon=1)
    sampler.value[0] = 10.0
    sampler.count[0] = 300.0
    _record(sampler, [0, 0, 0, 0], [10.0, 20.0, 20.0, 30.0], collided=[True] * 4)
    assert float(sampler.count[0]) == 260.0
    assert float(sampler.value[0]) == pytest.approx(10.0 + (80.0 - 40.0) / 260.0, abs=1e-12)
    assert torch.equal(sampler.count[1:], torch.zeros(7, dtype=F64))
    assert torch.equal(sampler.value[1:], torch.full((7,), 560.0, dtype=F64))


def test_sampler_first_samples_are_a_plain_mean():
    sampler = ReturnSampler(tiny_pool(), n_envs=2, horizon=1)
    _record(sampler, [3, 3], [10.0, 30.0], collided=[True, True])
    assert float(sampler.count[3]) == 2.0
    assert float(sampler.value[3]) == pytest.approx(20.0, abs=1e-12)


def test_sampler_one_sample_per_env_episode_bin():
    sampler = ReturnSampler(tiny_pool(), n_envs=1, horizon=2)
    sampler.value[:] = 5.0
    _record(sampler, [0], [1.0])
    _record(sampler, [0], [3.0])
    g1 = 3.0 + 0.99 * 5.0
    g0 = 1.0 + 0.99 * g1
    assert float(sampler.count[0]) == 1.0
    assert float(sampler.value[0]) == pytest.approx((g0 + g1) / 2, abs=1e-12)

    split = ReturnSampler(tiny_pool(), n_envs=1, horizon=2)
    split.value[:] = 5.0
    _record(split, [0], [1.0], truncated=[True])
    _record(split, [0], [3.0])
    assert float(split.count[0]) == 2.0
    assert float(split.value[0]) == pytest.approx(((1.0 + 0.99 * 5.0) + g1) / 2, abs=1e-12)

    two_envs = ReturnSampler(tiny_pool(), n_envs=2, horizon=1)
    two_envs.value[:] = 5.0
    _record(two_envs, [1, 1], [1.0, 3.0])
    assert float(two_envs.count[1]) == 2.0


def test_sampler_returns_literal():
    sampler = ReturnSampler(tiny_pool(), n_envs=1, horizon=3)
    sampler.value[:] = 5.0
    g2 = 1.0 + 0.99 * 5.0
    g1 = 1.0 + 0.99 * g2
    g0 = 1.0 + 0.99 * g1
    out = _window(sampler, [0, 0, 0], [1.0, 1.0, 1.0])
    assert torch.allclose(out, torch.tensor([g0, g1, g2], dtype=F64), atol=1e-12, rtol=0)
    out = _window(sampler, [0, 0, 0], [1.0, 1.0, 1.0], collided=[1])
    assert torch.allclose(out, torch.tensor([1.99, 1.0, g2], dtype=F64), atol=1e-12, rtol=0)
    sampler.value[4] = 13.0                                     # mean = (7 * 5 + 13) / 8 = 6
    out = _window(sampler, [0, 0, 0], [1.0, 1.0, 1.0], success=[1])
    assert torch.allclose(out, torch.tensor([1.0 + 0.99 * 6.94, 6.94, g2], dtype=F64), atol=1e-12, rtol=0)


def test_sampler_returns_timeout_uses_own_bin():
    sampler = ReturnSampler(tiny_pool(), n_envs=1, horizon=3)
    sampler.n_bins = 3
    sampler.value = torch.tensor([5.0, 7.0, 12.0], dtype=F64)
    out = _window(sampler, [0, 1, 2], [1.0, 1.0, 1.0], timed_out=[1])
    assert torch.allclose(out, torch.tensor([8.8507, 7.93, 12.88], dtype=F64), atol=1e-6, rtol=0)
    out = _window(sampler, [0, 1, 2], [1.0, 1.0, 1.0], success=[1])
    assert float(out[1]) == pytest.approx(8.92, abs=1e-9)
    out = _window(sampler, [0, 1, 2], [1.0, 1.0, 1.0], collided=[1])
    assert float(out[1]) == pytest.approx(1.0, abs=1e-12)
    out = _window(sampler, [0, 1, 2], [1.0, 1.0, 1.0], collided=[1], success=[1])
    assert float(out[1]) == pytest.approx(1.0, abs=1e-12)


def test_record_maps_the_flags():
    values = torch.tensor([5.0, 7.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=F64)       # mean 3

    def one(**flags):
        sampler = ReturnSampler(tiny_pool(), n_envs=1, horizon=1)
        sampler.value = values.clone()
        _record(sampler, [1], [1.0], **flags)
        assert float(sampler.count[1]) == 1.0
        return float(sampler.value[1])

    assert one() == pytest.approx(1.0 + 0.99 * 7.0, abs=1e-12)
    assert one(collided=[True]) == pytest.approx(1.0, abs=1e-12)
    assert one(success=[True]) == pytest.approx(1.0 + 0.99 * 3.0, abs=1e-12)
    assert one(truncated=[True]) == pytest.approx(1.0 + 0.99 * 7.0, abs=1e-12)
    assert one(success=[True], truncated=[True]) == pytest.approx(1.0 + 0.99 * 3.0, abs=1e-12)

    sampler = ReturnSampler(tiny_pool(), n_envs=1, horizon=2)
    _record(sampler, [1], [1.0], success=[True], truncated=[True])
    assert sampler.ring_clip_end[0, 0] and not sampler.ring_timed_out[0, 0] and not sampler.ring_terminated[0, 0]
    _record(sampler, [99], [1.0], truncated=[True])
    assert sampler.ring_bin[0].tolist() == [1, 7]
    assert sampler.ring_timed_out[0, 1] and not sampler.ring_clip_end[0, 1]


def test_draw_matches_route():
    pool = two_route_pool()
    sampler = ReturnSampler(pool, n_envs=2000)
    layout = torch.cat([torch.zeros(1000, dtype=torch.int64), torch.ones(1000, dtype=torch.int64)])
    out = sampler.draw(torch.zeros(2000, dtype=torch.bool), layout)
    pos, leg, arc = out["pos"], out["goal_index"], out["tracker_arc"]
    assert pos.shape == (2000, 3) and pos.dtype == pool.start.dtype
    assert leg.shape == (2000,) and leg.dtype == torch.int64
    assert arc.shape == (2000,) and arc.dtype == F64
    assert set(leg[:1000].tolist()) == {0, 1, 2} and set(leg[1000:].tolist()) == {0, 1, 2}
    leg_length = torch.where(layout == 0, 2.0, 1.0).to(F64)
    assert bool((arc >= 0).all()) and bool((arc < leg_length).all())
    on_path = point_at_arc(pool.paths[layout, leg], pool.path_len[layout, leg], arc)
    assert torch.allclose(pos[:, :2], on_path, atol=1e-6, rtol=0)
    total = leg * leg_length + arc
    assert torch.allclose(pos[:, 0], pool.start[layout, 0] + total, atol=1e-6, rtol=0)
    assert torch.equal(pos[:, 1], torch.zeros(2000, dtype=F64))
    assert torch.equal(pos[:, 2], pool.start[layout, 2])
    assert float(total[1000:].max()) < 3.0
    assert float(total[:1000].max()) < 6.0
    assert set(torch.floor(total[:1000] / 0.8).long().tolist()) == set(range(8))
    assert set(torch.floor(total[1000:] / 0.8).long().tolist()) == set(range(4))
    assert len(set(total.tolist())) > 1800                      # draws past a route end pile up at its clamp


def test_draw_follows_probs_and_seed():
    layout = torch.cat([torch.zeros(50, dtype=torch.int64), torch.ones(50, dtype=torch.int64)])
    mask = torch.ones(100, dtype=torch.bool)
    sampler = ReturnSampler(two_route_pool(), n_envs=100, seed=3)
    sampler.probs = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=F64)
    out = sampler.draw(mask, layout)
    leg_length = torch.where(layout == 0, 2.0, 1.0).to(F64)
    total = out["goal_index"] * leg_length + out["tracker_arc"]
    assert bool((total >= 1.6).all()) and bool((total < 2.4).all())
    again = ReturnSampler(two_route_pool(), n_envs=100, seed=3)
    again.probs = sampler.probs.clone()
    assert torch.equal(again.draw(mask, layout)["pos"], out["pos"])
    other = ReturnSampler(two_route_pool(), n_envs=100, seed=4)
    other.probs = sampler.probs.clone()
    assert not torch.equal(other.draw(mask, layout)["pos"], out["pos"])
    # a bin that only layout 0 has: layout 1 rows fall back to their own valid bins
    sampler.probs = torch.tensor([0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99, 0.0], dtype=F64)
    out = sampler.draw(mask, layout)
    total = out["goal_index"] * leg_length + out["tracker_arc"]
    assert bool((total[50:] < 0.8).all())
    assert bool((total[:50] >= 4.8).sum() > 40)


def test_draw_clamps_to_the_route_end():
    sampler = ReturnSampler(two_route_pool(), n_envs=400)
    sampler.probs = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=F64)
    out = sampler.draw(torch.ones(400, dtype=torch.bool), torch.ones(400, dtype=torch.int64))
    total = out["goal_index"] * 1.0 + out["tracker_arc"]
    assert float(total.max()) == pytest.approx(3.0 - 1e-3, abs=1e-9)
    assert float(total.min()) >= 2.4
    assert set(out["goal_index"].tolist()) == {2}


def test_sampler_state_roundtrip():
    layout = torch.tensor([0, 1, 0, 1])
    mask = torch.ones(4, dtype=torch.bool)
    a = ReturnSampler(two_route_pool(), n_envs=4, horizon=2, seed=1)
    for step in range(3):
        _record(a, [step, 1, 2, 3], [1.0, 2.0, 3.0, 4.0], collided=[False, True, False, False])
    a.draw(mask, layout)
    state = a.state_dict()
    assert set(state) == {"value", "count", "effort", "probs", "ring_bin", "ring_reward", "ring_terminated",
                          "ring_clip_end", "ring_timed_out", "position", "generator"}
    b = ReturnSampler(two_route_pool(), n_envs=4, horizon=2, seed=9)
    b.load_state_dict(state)
    assert b.position == 1
    for name in ("value", "count", "effort", "probs", "ring_bin", "ring_reward", "ring_terminated"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    _record(a, [5, 5, 5, 5], [1.0, 1.0, 1.0, 1.0])
    assert not torch.equal(a.value, b.value)                    # the state is a copy, not a view
    _record(b, [5, 5, 5, 5], [1.0, 1.0, 1.0, 1.0])
    assert torch.equal(a.value, b.value) and torch.equal(a.probs, b.probs)
    assert torch.equal(a.draw(mask, layout)["pos"], b.draw(mask, layout)["pos"])
