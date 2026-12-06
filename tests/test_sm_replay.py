"""Phase 12r Part 2 T4: replay buffer. Written by Claude; delegates never edit this file."""

import pytest
import torch

from dreamnav.supermimic.replay import FIELDS, ReplayBuffer

N, CAP = 3, 6
NO = (False, False, False)


def _row(t, done=NO, action=None):
    full = torch.zeros(N, 20)
    full[:, 0] = float(t)
    return {
        "full": full,
        "action": torch.zeros(N, 4) if action is None else action,
        "prev_action": torch.zeros(N, 4),
        "layout_index": torch.arange(N),
        "goal_index": torch.zeros(N, dtype=torch.int64),
        "tracker_leg": torch.zeros(N, dtype=torch.int64),
        "tracker_arc": torch.zeros(N, dtype=torch.float64),
        "terminated": torch.tensor(done),
        "truncated": torch.zeros(N, dtype=torch.bool),
    }


def _filled(dones=None, steps=6, seed=0):
    """A buffer with rows t = 0..steps-1; dones maps t -> per-env terminated flags."""
    buf = ReplayBuffer(N, CAP, seed=seed)
    for t in range(steps):
        buf.insert(_row(t, (dones or {}).get(t, NO)))
    return buf


def _env_and_start(s):
    return s["layout_index"][:, 0], s["full"][:, 0, 0]


def test_insert_wraps_fifo():
    buf = _filled(steps=8)
    assert buf.num_transitions == 6
    s = buf.sample(6, 16)
    assert torch.equal(s["full"][:, :, 0], torch.arange(2.0, 8.0).expand(16, 6))
    assert torch.equal(s["layout_index"], s["layout_index"][:, :1].expand(16, 6))


def test_replay_stores_raw_action():
    buf = ReplayBuffer(N, CAP)
    action = torch.tensor([[3.0, -3.0, 0.0, 0.0]] * 3)
    buf.insert(_row(0, action=action))
    assert torch.equal(buf.sample(1, 4)["action"], action[:1].expand(4, 1, 4))


def test_sample_window_validity():
    buf = _filled({2: (True, False, False)})
    env, start = _env_and_start(buf.sample(3, 6000))
    assert int((env == 0).sum()) >= 1500
    assert set(start[env == 0].tolist()) == {0.0, 3.0}
    assert set(start[env == 1].tolist()) == {0.0, 1.0, 2.0, 3.0}


def test_sample_env_uniform_over_envs_with_valid_window():
    buf = _filled({t: (False, True, False) for t in range(5)})
    env, _ = _env_and_start(buf.sample(3, 4000))
    assert int((env == 1).sum()) == 0
    for e in (0, 2):
        assert 0.45 * 4000 <= int((env == e).sum()) <= 0.55 * 4000


def test_sample_shapes_and_dtypes():
    s = _filled().sample(3, 5)
    assert set(s) == set(FIELDS)
    for k, (shape, dtype) in FIELDS.items():
        tail = (shape,) if isinstance(shape, int) else tuple(shape)
        assert s[k].shape == (5, 3, *tail), k
        assert s[k].dtype == dtype, k


def test_sample_raises_when_empty():
    with pytest.raises(ValueError):
        ReplayBuffer(N, CAP).sample(3, 4)
    with pytest.raises(ValueError):
        _filled(steps=2).sample(3, 4)
    with pytest.raises(ValueError):                      # every env has a done before the last frame of every window
        _filled({t: (True, True, True) for t in range(5)}).sample(3, 4)


def test_sample_causal_pads_before_done():
    buf = _filled({2: (True, False, False)})
    rows, pad = buf._causal_rows(torch.tensor([0]), torch.tensor([4]), 4)
    assert rows[0].tolist() == [3, 3, 3, 4] and pad[0].tolist() == [True, True, False, False]
    rows, pad = buf._causal_rows(torch.tensor([0]), torch.tensor([2]), 4)
    assert rows[0].tolist() == [0, 0, 1, 2] and pad[0].tolist() == [True, False, False, False]
    rows, pad = buf._causal_rows(torch.tensor([1]), torch.tensor([4]), 4)     # env 1 has no done
    assert rows[0].tolist() == [1, 2, 3, 4] and not pad.any()
    assert rows.dtype == torch.int64 and pad.dtype == torch.bool

    batch, pad = buf.sample_causal(4, 512)
    assert set(batch) == set(FIELDS)
    assert batch["full"].shape == (512, 4, 20) and pad.shape == (512, 4)
    assert not pad[:, -1].any()
    t = batch["full"][..., 0]
    assert set(t[:, -1].tolist()) == {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}
    expect = t[:, -1:] - torch.arange(3.0, -1.0, -1.0)
    assert torch.equal(t[~pad], expect[~pad])
    env = batch["layout_index"][:, -1]
    late = (env == 0) & (t[:, -1] >= 3)                                       # env 0 after its done at t=2
    assert bool(late.any()) and float(t[late].min()) == 3.0
    wrapped = _filled(steps=8)                                                # oldest row is t=2
    b2, p2 = wrapped.sample_causal(4, 256)
    assert float(b2["full"][..., 0].min()) == 2.0 and bool(p2.any())


def test_env_then_start_distribution():
    dones = {t: (False, True, False) for t in range(5)}
    dones[0] = (False, True, True)
    dones[2] = (False, True, True)
    env, start = _env_and_start(_filled(dones).sample(3, 4000))
    assert int((env == 1).sum()) == 0
    assert set(start[env == 0].tolist()) == {0.0, 1.0, 2.0, 3.0}
    assert set(start[env == 2].tolist()) == {3.0}
    for e in (0, 2):
        assert 0.45 * 4000 <= int((env == e).sum()) <= 0.55 * 4000


def test_state_dict_roundtrip_same_draws():
    buf = _filled({2: (True, False, False)}, steps=8, seed=3)
    saved = buf.state_dict()
    first = [buf.sample(3, 4)["full"] for _ in range(5)] + [buf.sample_causal(4, 4)[0]["full"]]
    buf.insert(_row(99))                                                      # the saved copy must not alias the buffer
    other = ReplayBuffer(N, CAP, seed=99)
    other.load_state_dict(saved)
    assert other.col == 2 and other.num_transitions == 6
    again = [other.sample(3, 4)["full"] for _ in range(5)] + [other.sample_causal(4, 4)[0]["full"]]
    for a, b in zip(first, again, strict=True):
        assert torch.equal(a, b)


def test_sample_with_other_generator_leaves_own_state():
    a, b = _filled(seed=5), _filled(seed=5)
    x = a.sample(3, 64, generator=torch.Generator().manual_seed(7))
    y = a.sample(3, 64, generator=torch.Generator().manual_seed(7))
    z = a.sample(3, 64, generator=torch.Generator().manual_seed(8))
    assert torch.equal(x["full"], y["full"]) and torch.equal(x["layout_index"], y["layout_index"])
    assert not (torch.equal(x["full"], z["full"]) and torch.equal(x["layout_index"], z["layout_index"]))
    sa, sb = a.sample(3, 64), b.sample(3, 64)
    assert torch.equal(sa["full"], sb["full"]) and torch.equal(sa["layout_index"], sb["layout_index"])
