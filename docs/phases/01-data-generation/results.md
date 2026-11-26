# Phase 01 — Data generation: results

Measured 2026-11-25 in WSL (Ubuntu, `~/venvs/dreamnav`) at commit `9a8354d`. Every number below is as
measured; nothing was re-run to improve it except the one tuning pass recorded in §2.

## 1. Datasets

| Dataset | Command | Split | Episodes | Transitions | Success / collision / timeout |
|---|---|---|---|---|---|
| D-base `data/flights-local` | `dreamnav collect --data data/flights-local --split S --transitions N` | train | 1,529 | 200,068 | 1,015 / 503 / 11 |
| | | val | 156 | 20,007 | 106 / 50 / 0 |
| | | test | 137 | 20,128 | 87 / 45 / 5 |
| D-challenge `data/flights-challenge` | `dreamnav collect --scenario challenge --data data/flights-challenge --split S --transitions N` | train | 1,326 | 200,196 | 847 / 479 / 0 |
| | | val | 133 | 20,128 | 88 / 45 / 0 |
| | | test | 127 | 20,013 | 88 / 39 / 0 |

Seed 0, `N` = 200,000 / 20,000 / 20,000. `dreamnav check-data` exits 0 on both (0 failures); the
statistics are in each dataset's committed `check.json`, the collection metadata in each split's
`manifest.json`. Raw episodes are not committed. Collection took about 7 minutes per train split.

The committed `data/flights/*/manifest.json` are unchanged.

## 2. The one tuning pass (plan T6 step 3)

P2 failed on the first measurement: the A* pilot completed 88 of 100 val layouts (line: 90).

| Constant | Old | New |
|---|---|---|
| `dreamnav/layouts.py::INFLATE` (spec §3.2 "structures inflated 0.25 m") | 0.25 m | 0.30 m |

How it was chosen. The 12 failures were all collisions. On train layouts (val was not used for the
search) the failing episodes had A* paths running 0.25–0.27 m from a box and a cross-track error of
about 0.2 m at impact. In scratch copies, on train layouts, noise-free:

| Varied | Values | A* completions |
|---|---|---|
| look-ahead (m) at 0.6 m/s, 100 layouts | 0.25 / 0.4 / 0.55 / 0.7 | 92 / 93 / 92 / 91 |
| look-ahead (m) at 0.45 m/s, 100 layouts | 0.25 / 0.4 / 0.55 | 88 / 88 / 89 |
| inflation (m), look-ahead 0.4, 200 layouts | 0.25 / 0.28 / 0.30 / 0.32 | 186 / 193 / 194 / 197 |

Look-ahead and speed did not help; inflation did. 0.32 scored highest but produced about 4% fewer
gate legs (227 vs 237 attempted), because a 0.7 m gap then leaves a 0.06 m free corridor on a 0.05 m
grid; 0.30 kept the gate count (234) and was chosen. The spec text still reads 0.25 m; this file
records the change.

Side effects: challenge layouts differ from those generated with 0.25 (redraw acceptance changed), and
`tests/test_layouts.py::test_occupancy_inflates_by_euclidean_distance` had its face-distance assertion
moved from the 0.25 m boundary to the 0.30 m boundary. All 75 tests pass. `empty/sparse/dense` are
unaffected (G1, §4).

## 3. Pre-registered predictions

| # | Prediction | Measured | Result |
|---|---|---|---|
| P1 | D-base train: 1,450–1,620 episodes; collision share 27–38%; timeouts ≤ 2% | 1,529 episodes; 503 collisions = 32.9%; 11 timeouts = 0.7% | pass |
| P2 | 100 challenge val layouts, noise-free: guided ≤ 40%, A* ≥ 90% | Before tuning: guided 15%, A* 88% — **fail**. After the one tuning pass: guided 15%, A* 97% | pass after tuning |
| P3 | Noisy A*-piloted D-challenge train episodes: success ≥ 70%, collision ≤ 25%, timeout ≤ 10% | 874 episodes: 847 success = 96.9%, 27 collision = 3.1%, 0 timeout | pass |
| P4 | p10 minimum range over piloted train transitions ≥ 0.05 m lower in D-challenge | 0.658 m (base) vs 0.412 m (challenge): 0.246 m lower | pass |
| P5 | Piloted D-challenge train episodes with ≥ 1 gate: ≥ 60% cross a gate's x-plane | 677 of 685 = 98.8% | pass |
| P6 | Random-pilot transitions ≥ 10% of D-challenge train | 27,953 of 200,196 = 14.0% | pass |
| P7 | Mean challenge `reset()` ≤ 100 ms | 28.8 ms before tuning, 33.9 ms after (max 96 ms) | pass |

P2 by leg kind (legs completed / attempted, `scripts/pilot_eval.py`, raw output in
`pilot_eval_before.json` and `pilot_eval_after.json`):

| | Guided: gate | blocker | open | A*: gate | blocker | open |
|---|---|---|---|---|---|---|
| Before (0.25 m) | 18 / 81 | 58 / 79 | 37 / 38 | 118 / 124 | 104 / 110 | 58 / 58 |
| After (0.30 m) | 16 / 78 | 61 / 83 | 36 / 37 | 119 / 120 | 115 / 117 | 61 / 61 |

Notes on what the numbers do and do not show:

- P3's 874 episodes are the A*-piloted ones, recounted from the episode files (`pilot == "astar"`).
  The other 452 train episodes are random-pilot and all end in collision, which is why the dataset's
  overall collision share is 36%.
- Random episodes are 34% of D-challenge train episodes but only 14% of its transitions (they crash
  early in the tighter rooms); in D-base they are 28% of transitions.
- The pilot is map-privileged (it reads the stored A* path and the true position). These numbers
  describe the data collector, not a controller that could be deployed.

## 4. Guards and smoke checklist (spec §8)

| # | Item | Outcome |
|---|---|---|
| 1 | `pytest -q` in WSL | 75 passed |
| 2 | G1 after the last code change (`9a8354d`) | sparse-val-20000, dense-val-3000, empty-val-3000 all identical to the goldens |
| 3 | P2, P7 on val layouts; tuning recorded | §2, §3 |
| 4 | D-base collected; `check-data` passes; P1 | exit 0, 0 failures |
| 5 | D-challenge collected; `check-data` passes; P3–P6 | exit 0, 0 failures |
| 6 | Four challenge layouts, top-down with flown path | `challenge-layouts.png` (train layouts 0–3): each path crosses its wall inside the gap and reaches all three goals |
| 7 | `dreamnav demo --scenario challenge --controller guided --video` | exit 0; 601 frames of 960×640 decoded |
| 8 | `dreamnav train-world --epochs 1` on each dataset | D-base: checkpoint written, val loss 0.424; D-challenge: checkpoint written, val loss 0.486 (consumption check only, one epoch) |

G2 is `tests/test_check.py` (26 tests); 18 hand-planted mutants of `check.py` / `cli.py` were all
caught by it on a scratch copy.

![Challenge layouts](challenge-layouts.png)
