from dreamnav.supermimic.ratio import Ratio


def test_ratio_value():
    assert Ratio().ratio == 0.4
    assert Ratio().prev is None


def test_ratio_firing_steps():
    ratio = Ratio()
    fired = [ratio(step) for step in range(16)]
    assert fired == [1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1]


def test_ratio_first_call_at_nonzero_step():
    ratio = Ratio()
    assert [ratio(step) for step in (7, 8, 9, 10)] == [1, 0, 0, 1]


def test_ratio_pays_back_a_gap():
    ratio = Ratio()
    assert ratio(0) == 1
    assert ratio(10) == 4
    assert ratio.prev == 10.0


def test_ratio_rounds_per_100k():
    ratio = Ratio()
    total = sum(ratio(step) for step in range(100000))
    assert abs(total - 40000) <= 1


def test_ratio_state_roundtrip():
    a = Ratio()
    for step in range(4):
        a(step)
    state = a.state_dict()
    assert state == {"ratio": 0.4, "prev": 2.5}
    b = Ratio(ratio=1.0)
    b.load_state_dict(state)
    assert [a(step) for step in range(4, 30)] == [b(step) for step in range(4, 30)]
    fresh = Ratio()
    fresh.load_state_dict(Ratio().state_dict())
    assert fresh(5) == 1
