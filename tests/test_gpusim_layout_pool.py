"""Phase 12r T10: id spans and layout pool (tests written by Claude; plan-part1.md T10)."""
import numpy as np
import torch

from dreamnav.config import RESERVED_LAYOUT_IDS
from dreamnav.gpusim import spans
from dreamnav.gpusim.geometry import room_boxes
from dreamnav.gpusim.layout_pool import LayoutPool, build_pool
from dreamnav.layouts import challenge_layout

# evaluation rows of data/planned-ranges.json (inclusive first, last), pasted 2026-12-04, plus the
# Part 2 final-test span 1430000-1430149 (spec §11 amendment)
PLANNED = [(1350000, 1350049), (2450000, 2450099), (1350050, 1350074), (1360000, 1360074),
           (1370000, 1370074), (1340000, 1340049), (1380000, 1380149), (1390000, 1390149),
           (1400000, 1400149), (1410000, 1410149), (1420000, 1420149), (1430000, 1430149),
           (1440000, 1440149),  # 1440000-1440149: follow-up final test (spec §14)
           (1450000, 1450149)]  # 1450000-1450149: replication final test (spec §15)


def overlaps(span, inclusive):
    """span: half-open (lo, hi); inclusive: (first, last)."""
    return span[0] <= inclusive[1] and inclusive[0] < span[1]


def test_spans_are_disjoint_and_unreserved():
    named = [spans.POOL_SPAN, spans.GATE_SPAN, spans.PILOT_SPAN, spans.GATE3_SPAN, spans.FIXTURE_SPAN,
             (spans.ROUTE_GOLDEN_ID, spans.ROUTE_GOLDEN_ID + 1)]
    assert spans.POOL_SPAN == (600000, 620000) and spans.GATE_SPAN == (700000, 700200)
    assert spans.PILOT_SPAN == (700200, 700300) and spans.GATE3_SPAN == (700300, 700500)
    assert spans.FIXTURE_SPAN == (700500, 700511) and spans.ROUTE_GOLDEN_ID == 900501
    for i, a in enumerate(named):
        assert a[0] < a[1] <= 1_000_000
        for b in named[i + 1:]:
            assert not overlaps(a, (b[0], b[1] - 1)), (a, b)
        assert not overlaps(a, (RESERVED_LAYOUT_IDS[0], RESERVED_LAYOUT_IDS[1] - 1))
        for p in PLANNED:
            assert not overlaps(a, p), (a, p)
    assert overlaps((1410100, 1410101), (1410000, 1410149))  # known-bad: the overlap check can fire


def test_pool_rows_equal_challenge_layout():
    pool = build_pool(range(700500, 700511), workers=2)
    assert pool.box_c.shape[1] == 16 and pool.paths.shape[1] == 3
    assert pool.W.dtype == torch.float64 and pool.paths.dtype == torch.float64
    assert pool.ids.tolist() == list(range(700500, 700511))
    for i, layout_id in enumerate(range(700500, 700511)):
        layout = challenge_layout(layout_id)
        W = float(layout["room"][1])
        assert float(pool.W[i]) == W
        assert np.array_equal(pool.start[i].numpy(), np.asarray(layout["start"], dtype=np.float64))
        assert np.array_equal(pool.goals[i].numpy(), np.asarray(layout["goals"], dtype=np.float64))
        rc, rh = room_boxes(torch.tensor([W], dtype=torch.float64))
        want_c = np.concatenate([rc[0].numpy(), np.array([c for c, _ in layout["boxes"]]).reshape(-1, 3)])
        want_h = np.concatenate([rh[0].numpy(), np.array([h for _, h in layout["boxes"]]).reshape(-1, 3)])
        n = 6 + len(layout["boxes"])
        assert pool.box_mask[i].tolist() == [True] * n + [False] * (16 - n)
        assert np.array_equal(pool.box_c[i, :n].numpy(), want_c)
        assert np.array_equal(pool.box_h[i, :n].numpy(), want_h)
        for leg in range(3):
            path = np.asarray(layout["paths"][leg], dtype=np.float64)[:, :2]
            k = int(pool.path_len[i, leg])
            assert k == len(path)
            assert np.array_equal(pool.paths[i, leg, :k].numpy(), path)
            assert (pool.paths[i, leg, k:] == pool.paths[i, leg, k - 1]).all()  # padded by the last point


def test_pool_round_trips_through_save(tmp_path):
    pool = build_pool(range(700500, 700503), workers=2)
    pool.save(tmp_path / "pool.pt")
    back = LayoutPool.load(tmp_path / "pool.pt")
    for name in ("ids", "W", "start", "goals", "box_c", "box_h", "box_mask", "paths", "path_len"):
        a, b = getattr(pool, name), getattr(back, name)
        assert a.dtype == b.dtype and torch.equal(a, b), name


def test_box_capacity_is_enough():
    lo = spans.POOL_SPAN[0]
    assert max(len(challenge_layout(lo + i)["boxes"]) for i in range(500)) + 6 <= 16
