# Task: phase 12r cloud T1 — create `scripts/p12r/cloud/cloud_lib.py` (money and restart rules)

Create exactly ONE new file: `scripts/p12r/cloud/cloud_lib.py`. Do not create, edit or delete any other file
(no `__init__.py`). Do not edit `tests/`, `docs/`, `data/`, `runs/`, `dreamnav/`, `.claude/`. Do not run
pytest; do not install anything. Use LF line endings.

The red test file is `tests/test_p12r_cloud.py` (already in the tree; do not edit it). It must pass (5 tests);
the reviewer runs it.

**HOW TO WORK.** Implement the interface below exactly: these names, these argument names and order, these
constants. Standard library only (no torch, no numpy). No other public function, no I/O, no `print`, no
`if __name__` block, no CLI (a later task adds it). Do not explore the repo. Keep your thinking before the
first write under ~1000 tokens.

File header: a module docstring of one line, `"""Rules of the rented-machine launcher (phase 12r, spec
section 13): pure functions."""`, then `from __future__ import annotations` and
`from collections.abc import Iterable, Sequence`. Lines at most 120 characters.

```python
MARGIN_S = 4500; MIN_WALL_S = 600; MAX_RESTARTS = 8
WARMUP_ITERS = 100; MIN_SPAN_ITERS = 200; WINDOW_ITERS = 1000
def ledger_hours(lines: Iterable[str]) -> float
    # lines "<start_epoch> <seconds>"; a line that is not exactly two integers is skipped;
    # result = sum over start_epoch of the highest seconds seen, divided by 3600
def cost_so_far(hours: float, rate: float, spent: float) -> float            # rate * hours + spent
def wall_limit_s(cap: float, rate: float, hours: float, spent: float) -> int
    # int(round((cap - cost_so_far(hours, rate, spent)) / rate * 3600)) - MARGIN_S
def wall_ok(limit_s: int) -> bool                                            # limit_s >= MIN_WALL_S
def next_action(exit_code: int, it_now: int, it_start: int, restarts: int, n: int) -> str
    # "done" if it_now >= n; else "cap_stop" if exit_code == 0; else "restart" if it_now > it_start and
    # restarts < MAX_RESTARTS; else "stopped".  it_now / it_start = the iteration in resume.pt now / at the
    # previous start (0 when there was no resume.pt)
def speed_s_per_it(samples: Sequence[tuple[int, int, int]]) -> float | None
    # samples (clock_s, iterations_done, start_no) in file order. Keep a sample if iterations_done >=
    # (first iterations_done of its start_no) + WARMUP_ITERS and iterations_done >= (largest iterations_done
    # of all samples) - WINDOW_ITERS. Over consecutive kept samples with the same start_no: speed =
    # sum(clock differences) / sum(iteration differences). None if that iteration sum < MIN_SPAN_ITERS.
def projected_cost(cost_now: float, rate: float, speed: float, it_done: int, n: int, next_n: int) -> float
    # cost_now + rate * ((n - it_done) + next_n) * speed / 3600
```

Exact rules (the comments above are the specification; these remove the remaining freedom):

- `ledger_hours`: for each line, `parts = line.split()`; skip the line unless `len(parts) == 2` and both
  parts are integers (`int()` in a `try`, `ValueError` means skip). Keep, per first integer, the highest
  second integer (`max`, NOT the last one seen). Return `sum(highest values) / 3600` as a float; `0.0` for
  no valid line.
- `wall_limit_s`: exactly `int(round((cap - cost_so_far(hours, rate, spent)) / rate * 3600)) - MARGIN_S`.
- `next_action`: the four tests in exactly this order: `it_now >= n` gives `"done"`; then
  `exit_code == 0` gives `"cap_stop"`; then `it_now > it_start and restarts < MAX_RESTARTS` gives
  `"restart"`; otherwise `"stopped"`.
- `speed_s_per_it`: return `None` for an empty sequence. `first[start_no]` = the iterations_done of the
  first sample (in order) with that start_no; `top` = the largest iterations_done of all samples. A sample
  is kept if `iterations_done >= first[start_no] + WARMUP_ITERS and iterations_done >= top - WINDOW_ITERS`.
  Walk the kept samples in order; for each pair of neighbours in the kept list with the SAME start_no add
  the clock difference to `dt` and the iteration difference to `di`; pairs with different start_no add
  nothing. Return `None` if `di < MIN_SPAN_ITERS`, else `dt / di`.
- `projected_cost`: exactly `cost_now + rate * ((n - it_done) + next_n) * speed / 3600`.
