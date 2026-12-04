# Layout id ranges

Layout ids are absolute: train `index`, val `1000000 + index`, test `2000000 + index`. A layout id means a
different course in each scenario, so overlap is judged per (scenario, id). `scripts/check_ranges.py data
--retired data/flights` checks every manifest under `data/` against these rules and against
`data/planned-ranges.json`. A row is never dropped when its directory is retired.

## Reserved (never flown or trained on in phase 04)

| Ids | Split | Purpose |
|---|---|---|
| 2500000–2599999 | test | phase 03 navigation matrix (2500000–2500099 used; the phase 03 files give no upper end, so the whole block is reserved) |
| 2600000–2999999 | test | phase 03 pilots and smokes |

`collect` and `evaluate` refuse these ids (`evaluate --allow-reserved` is the phase 03 override).

## Planned (in `data/planned-ranges.json` until stage E collects them)

| Ids | Split | Scenarios | Purpose |
|---|---|---|---|
| 1350000–1350049 | val | sparse, challenge | phase 05 fix-arm courses (repurposed E1 selection courses) |
| 2450000–2450099 | test | sparse, challenge | E1 final courses (stage E) |
| 1350050–1350074 | val | challenge | phase 05 fix-arm courses |
| 1360000–1360074 | val | challenge | phase 06 transformer comparison courses |
| 1370000–1370074 | val | challenge | phase 07 transformer diagnosis courses |
| 1380000–1380149 | val | challenge | phase 08 replication courses |
| 1390000–1390149 | val | challenge | phase 09 pcal-fix courses |
| 1400000–1400149 | val | challenge | phase 10 tf-gap courses |
| 1410000–1410149 | val | challenge | phase 11 ens-fallback courses |
| 1420000–1420149 | val | challenge | phase 12 dream-speed courses |

The challenge pre-scan (2026-11-26, `prescan_layouts.py`) found both stage E spans (1350000–1350049, 2450000–2450099) generable from their nominal starts; 1350050–1350074 was not pre-scanned.

## Used before phase 04

| Directory | Scenario | Train | Val | Test |
|---|---|---|---|---|
| `data/flights` (**retired**, raw data deleted) | sparse | 0–1533 | 1000000–1000147 | 2000000–2000157 |
| `data/flights-local` | sparse | 0–1528 | 1000000–1000155 | 2000000–2000136 |
| `data/flights-challenge` | challenge | 0–1325 | 1000000–1000132 | 2000000–2000126 |

No new range of either scenario may enter train 0–1533, val 1000000–1000155 or test 2000000–2000157.

## Phase 04 stage D

Challenge pre-scan, 2026-11-26: every challenge start below is generable over its whole scanned span with no
failed index (`train` 110000 × 3000 and 130000 × 5000; `val` 310000 × 3000 and 330000 × 1000; `test`
410000 × 3000, 430000 × 1000 and 445000 × 4999). No start moved.

Exact ends as collected (2026-11-27); "Block" is the span each set may grow into.

| Directory | Split | Scenario | Purpose | Block (ids) | Used (ids) |
|---|---|---|---|---|---|
| `data/train-collision-sparse` | train | sparse | train | 100000–109999 | 100000–100411 |
| `data/train-collision-challenge` | train | challenge | train | 110000–119999 | 110000–110401 |
| `data/mpc-train-sparse` | train | sparse | train (planner-flown) | 120000–129999 | 120000–120543 |
| `data/mpc-train-challenge` | train | challenge | train (planner-flown) | 130000–139999 | 130000–131020 |
| `train-recovery` (conditional, T9 skipped) | train | challenge | not collected | 140000 onward | — |
| `data/val-sparse-v2` | val | sparse | val | 1300000–1309999 | 1300000–1300153 |
| `data/val-challenge-v2` | val | challenge | val | 1310000–1319999 | 1310000–1310140 |
| `data/val-mpc-sparse` | val | sparse | val (planner-flown) | 1320000–1329999 | 1320000–1320108 |
| `data/val-mpc-challenge` | val | challenge | val (planner-flown) | 1330000–1339999 | 1330000–1330179 |
| `data/test-sparse-v2` | test | sparse | eval-only | 2400000–2409999 | 2400000–2400153 |
| `data/test-challenge-v2` | test | challenge | eval-only | 2410000–2419999 | 2410000–2410142 |
| `data/test-mpc-sparse` | test | sparse | eval-only (planner-flown) | 2420000–2429999 | 2420000–2420107 |
| `data/test-mpc-challenge` | test | challenge | eval-only (planner-flown) | 2430000–2439999 | 2430000–2430217 |
| `data/test-collision-sparse` | test | sparse | eval-only | 2440000–2444999 | 2440000–2440292 |
| `data/test-collision-challenge` | test | challenge | eval-only | 2445000–2449999 | 2445000–2445196 |

No set was topped up or merged, so every used range is one contiguous span.

## Smoke and timing ranges (nothing kept under `data/`)

| Ids | Split | Use |
|---|---|---|
| 900100, 902000, 904000 onward | train | T2 pilot statistics (`collect` into `/tmp`) |
| 900200–900201 | train | T5 MPC logging run, both scenarios |
| 900300–900304 | train | T7 timing runs, both scenarios |
| 900400 onward | train | T8 smokes |
| 1950000 onward | val | reserved for val-split smokes; used by the phase 06 and 07 goldens and smokes (1950000–1950004) |

Smokes and timing runs never use the test split.

## Probe ranges (nothing kept under `data/`)

1350000–1350074 (val) are the phase 05 courses: flown by all four arms (A, B, C, D) on the same courses, never logged to `data/`.
1360000–1360074 (val, challenge) are the phase 06 courses: these 75 ids are flown by the GRU and both transformers (arms A and B) in phase 06, never logged to `data/`.
1370000–1370074 (val, challenge) are the phase 07 courses: these 75 ids are flown in arm B only by the GRU, `tf-small`, `tf-small-r22` and `tf-small-pcal` in phase 07, never logged to `data/`.
1380000–1380149 (val, challenge) are the phase 08 courses: flown in arm B by the GRU, `tf-small`, `tf-small-r22` and `tf-small-pcal`, and in arms A and C by the GRU, never logged to `data/`.
1390000–1390149 (val, challenge) are the phase 09 courses: flown in arm B by the GRU, `tf-small`, `tf-small-pcal`, `tf-small-pcalr` and `tf-small-pcalw`, never logged to `data/`.
1400000–1400149 (val, challenge) are the phase 10 courses: flown in arm B by the GRU, `tf-small` seeds 0–11 and the E-a, E-b, E-c and G-E ensembles, never logged to `data/`.
1410000–1410149 (val, challenge) are the phase 11 courses: flown in arm B by the GRU seeds 0–2 and the E-a, E-c and G-E ensembles (AND and the K0-selected quorum), never logged to `data/`.
1420000–1420149 (val, challenge) are the phase 12 courses: the fresh flights of the dream-speed policies (P-sim, P-wm and B-wm final checkpoints, seeds 0–2) and of `mpc` / `mpc+subgoal` with the GRU seed 0, never logged to `data/`.
The same ids in the **sparse** scenario (different courses) are the exploratory sparse check of 2026-11-30 (`predictions.md` part 9): three `evaluate` flights (`mpc`, `mpc+veto`, old-model `mpc`; `mpc+subgoal` cannot fly sparse courses), never logged to `data/`, output `runs/exploratory/sparse-*`. The challenge ids were also reflown there by the old model and at horizons 20 and 30. Part 10 reflew the challenge ids again (old model with route subgoals; horizons 20 and 30 with more candidates).

| Ids | Split | Scenario | Use |
|---|---|---|---|
| 1340000–1340049 | val | challenge | Early probe of the range rule as a hover trigger (stage W, 2026-11-27): `mpc` and `mpc+rule` on the same courses, `evaluate` without logging, output `runs/rule-probe/`. Not pre-scanned. See `predictions.md` part 4. |
