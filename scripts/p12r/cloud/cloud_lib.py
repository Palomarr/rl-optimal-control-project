"""Rules of the rented-machine launcher (phase 12r, spec section 13): pure functions."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import pairwise

MARGIN_S = 4500
MIN_WALL_S = 600
MAX_RESTARTS = 8
WARMUP_ITERS = 100
MIN_SPAN_ITERS = 200
WINDOW_ITERS = 1000


def ledger_hours(lines: Iterable[str]) -> float:
    best: dict[int, int] = {}
    for line in lines:
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            start = int(parts[0])
            seconds = int(parts[1])
        except ValueError:
            continue
        if start not in best or seconds > best[start]:
            best[start] = seconds
    return sum(best.values()) / 3600


def cost_so_far(hours: float, rate: float, spent: float) -> float:
    return rate * hours + spent


def wall_limit_s(cap: float, rate: float, hours: float, spent: float) -> int:
    return round((cap - cost_so_far(hours, rate, spent)) / rate * 3600) - MARGIN_S


def wall_ok(limit_s: int) -> bool:
    return limit_s >= MIN_WALL_S


def next_action(exit_code: int, it_now: int, it_start: int, restarts: int, n: int) -> str:
    if it_now >= n:
        return "done"
    if exit_code == 0:
        return "cap_stop"
    if it_now > it_start and restarts < MAX_RESTARTS:
        return "restart"
    return "stopped"


def speed_s_per_it(samples: Sequence[tuple[int, int, int]]) -> float | None:
    if not samples:
        return None
    first: dict[int, int] = {}
    for _clock, it_done, start_no in samples:
        if start_no not in first:
            first[start_no] = it_done
    top = max(it_done for _clock, it_done, _start in samples)
    kept = [
        (clock, it_done, start_no)
        for clock, it_done, start_no in samples
        if it_done >= first[start_no] + WARMUP_ITERS and it_done >= top - WINDOW_ITERS
    ]
    dt = 0
    di = 0
    for (c1, i1, s1), (c2, i2, s2) in pairwise(kept):
        if s1 == s2:
            dt += c2 - c1
            di += i2 - i1
    if di < MIN_SPAN_ITERS:
        return None
    return dt / di


def projected_cost(cost_now: float, rate: float, speed: float, it_done: int, n: int, next_n: int) -> float:
    return cost_now + rate * ((n - it_done) + next_n) * speed / 3600
