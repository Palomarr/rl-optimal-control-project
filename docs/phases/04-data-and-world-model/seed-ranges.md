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
| 1350000–1350049 | val | sparse, challenge | E1 selection courses (stage E) |
| 2450000–2450099 | test | sparse, challenge | E1 final courses (stage E) |

The challenge pre-scan (2026-11-26, `prescan_layouts.py`) found both spans generable from their nominal starts.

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

Exact ends are filled in after each collection.

| Directory | Split | Scenario | Purpose | Block (ids) | Used (ids) |
|---|---|---|---|---|---|
