# Phase 01 — Simulation data generation (spec, rev 2)

Branch `phase/data-generation` off `main` @ `dcd1e03`. Date 2026-11-25.
Rev 2 folds in the adversarial review (3 blockers, 8 should-fix, 5 nits); see §10.

## 1. Goal

Produce, on this machine, the two datasets the world model needs next:

- **D-base** — the existing `sparse` 3-waypoint dataset, regenerated with identical episode arrays.
- **D-challenge** — a new dataset from harder layouts (blocked direct paths, narrow passages, varied
  starts and room widths), the "Harder navigation" row of the preliminary report's §5.

Training on either dataset is a later phase.

## 2. Evidence (opened or measured this session)

| # | Fact | Source |
|---|---|---|
| E1 | Raw episodes are gitignored; only `manifest.json` per split is tracked. | `.gitignore` |
| E2 | `collect()` refuses a split directory that already has `episode-*.npz`, and always writes `manifest.json` into it. | `data.py::collect` |
| E3 | Room is hard-coded in `env.py`: four walls and ceiling boxes (x=±4, y=±3, z=3), the floor box `[4, 3, .03]`, the out-of-bounds test `abs(x)>3.96 or abs(y)>2.96 or z<.08 or z>2.96`, and the render boundary. `evaluate.py` plots with `xlim=(-4, 4), ylim=(-3, 3)`. | `env.py::reset/step/render`, `evaluate.py` |
| E4 | Start is fixed at `(-3.35, 0, 1.2)` and passed to `CtrlAviary(initial_xyzs=...)` only at first reset. `BaseAviary` stores it as `INIT_XYZS` and every `reset()` reloads the drone there, so changing `self.start` alone has no effect on a reused env. | `env.py::reset`; `gym_pybullet_drones/envs/BaseAviary.py` |
| E5 | Goals: x linspace −1.1→3.2, y ±0.9 with ±0.2 jitter (none in `empty`), last goal y reset to 0 before jitter, z 1.2/1.45; a single waypoint sits at x=3.2. | `env.py::reset` |
| E6 | Obstacles are floor-standing boxes, top 0.7–2.2 m, rejected within `‖half‖+0.25` of any route segment (the "clear tube"); empty 0 / sparse 6 / dense 12, silently fewer after 1000 attempts. | same |
| E7 | The scenario set is closed in three places: `EnvConfig.__post_init__`, `cli.py::environment_args` (`choices=`, shared by `collect`, `train-ppo`, `evaluate`, `demo`), and the obstacle-count dict in `env.py::reset`. | those symbols |
| E8 | Data pilot: 35% pure-random episodes, 65% `guided_action` + 0.2·noise. `guided_action` is map-free local attraction (0.65·goal offset, capped 0.6 m/s) plus repulsion inside 0.6 m, and commands zero yaw; yaw is excited only by the noise term. It is also the `guided` evaluation controller. The pilot type of an episode is not stored. | `data.py::guided_action`, `collect` |
| E9 | `train_world` reads `<data>/train` and `<data>/val` and requires equal manifest `env_config`; `evaluate_world` rebuilds `EnvConfig(**manifest["env_config"])`. Extra npz and manifest keys are ignored by `read_episodes`, `EpisodeWindows`, `segments`. | `train.py`, `evaluate.py`, `data.py` |
| E10 | `pybullet==3.2.7` has no Windows wheel and this machine has no MSVC; the project runs in WSL Ubuntu (Python 3.12.3, venv `~/venvs/dreamnav`). `pytest`: 16 passed. | measured |
| E11 | `collect --split val --transitions 20000` here: 20,007 transitions / 156 episodes / 50 collisions / 0 timeouts, 33 s, 7.6 MB. Committed val manifest: 20,049 / 148 / 52. Not bit-identical across machines. | measured |
| E12 | Two consecutive runs on this machine are array-identical for all 156 episodes. Copy kept at `~/dreamnav-golden/sparse-val-20000` (from `dcd1e03`). | measured |
| E13 | Committed train manifest: 200,056 transitions / 1,534 episodes / 495 collision episodes (32%). | `data/flights/train/manifest.json` |

## 3. Scope

### 3.1 D-base

`dreamnav collect --data data/flights-local --split {train,val,test} --transitions {200000,20000,20000}`,
default config, seed 0, run at the phase's final commit. The collector gains metadata (§3.4) but the
pre-existing arrays of every `empty/sparse/dense` episode must stay identical (guard G1). The committed
`data/flights/*/manifest.json` are not touched.

### 3.2 Challenge scenario

A fourth `EnvConfig.scenario` value, `"challenge"`, generated from the layout seed only. It requires
`waypoints == 3` (config error otherwise). The three places in E7 are extended. Because the CLI choice
is shared, `train-ppo`, `evaluate` and `demo` accept it too; that is intended and smoke-tested only for `demo`.

All geometry is drawn and validated in plain NumPy **before** any PyBullet body is created.

- **Room**: y half-width `W ∈ U[2.0, 3.0]`; x extent and ceiling unchanged. Walls, floor, the
  out-of-bounds test and the render boundary use the per-episode room. `evaluate.py` plot limits stay
  ±4/±3 (still contain every room).
- **Start**: `x ∈ U[-3.5, -3.0]`, `y ∈ U[-(W-0.6), W-0.6]`, `z ∈ U[0.9, 1.5]`. Applied by setting
  `self.aviary.INIT_XYZS = self.start[None].copy()` before `aviary.reset` (E4).
- **Goals**: x as today (−1.1, 1.05, 3.2); `y ∈ U[-(W-0.6), W-0.6]`; `z ∈ U[0.9, 1.6]`.
- **Gate walls**: per leg, probability 0.5. A wall across the full room width, full height, thickness
  0.12 m, at an x at least 0.5 m (in x) from both leg endpoints, with one gap of width `g ∈ U[0.7, 1.0]`
  whose centre is at least `g/2 + 0.3` m from where the straight leg crosses the wall.
- **Blockers**: per leg without a gate, probability 0.6. One full-height box centred on the leg
  midpoint, xy half-extents `U[.15,.2]→[.4,.5]`.
- **Clutter**: 4 boxes sized as today's obstacles, `x ∈ U[-2.7, 2.7]`, `y ∈ U[-(W-0.7), W-0.7]`,
  rejected if their surface is within 0.45 m of the start or any goal.
- **Solvability**: 2-D occupancy grid (0.05 m cells, structures inflated 0.25 m, all treated as full
  height), 8-connected A* with no diagonal corner cutting. Accept only if every leg has a path and the
  start and all goals are in free cells; otherwise redraw the whole layout from the same RNG stream
  (max 50 redraws, then error). The accepted A* paths are kept on the env for the pilot.
- **Frozen**: `empty/sparse/dense` consume the layout RNG exactly as today, and `collect`'s own draws
  (`rng.random()`, `rng.uniform(-1, 1, 4)`) keep their order.

### 3.3 Collection pilot for challenge

`guided_action` is unchanged. A new collection-only pilot follows the stored A* path:

- It keeps a progress index along the current leg's path that only moves forward (searched within a
  short window ahead of the last index), so it cannot snap across a wall.
- Target: the path point 0.4 m ahead in xy, with the current goal's z. Commanded speed toward it is
  0.6 m/s, tapering as `0.65·distance` on the final approach to the goal.
- Same range repulsion and the same `+ 0.2·noise` as today; yaw is excited only by noise, as in D-base.

It uses privileged map and position access. The stored observations and actions are still the
44-D / 4-D interface, and the manifest records `"pilot": "astar-privileged"`. Episode mix stays
35% random / 65% piloted.

### 3.4 Stored data (`schema_version` 2 for all new collections)

Per-step keys unchanged. New per-episode keys, written for every scenario: `pilot`
(`random`/`guided`/`astar`), `room`, `start`, `obstacle_centers`, `obstacle_halves`, `gates`
(x, gap centre y, gap width; empty outside challenge). Manifest gains `pilot`, success / collision /
timeout episode counts, and transition counts per pilot type.

`dreamnav collect --scenario challenge --data data/flights-challenge`, 200k / 20k / 20k.

### 3.5 Dataset check

New `dreamnav check-data --data <dir>`, accepting schema 1 and 2. Per split it asserts: shapes and
dtypes; finiteness; ranges in `[0.09, lidar_range]`; `observations[t+1][:41] == next_observations[t][:41]`
always and `[41:44]` except where `goal_changed[t]`; collision only on the final step; each episode
ending terminated or truncated; layout IDs inside the split's block and disjoint across splits;
manifest counts equal to the files. Writes `check.json` with the statistics used by §6; non-zero exit
on any failure.

## 4. Set-aside ledger

| Item | Why not now |
|---|---|
| Training / retraining the GRU or PPO on either dataset | Next phase; only a 1-epoch consumption smoke here. |
| Mixing D-base and D-challenge for training | Training-phase decision. Note for it: `train_world` needs one `env_config` per directory (E9), and the two datasets reuse the same layout-ID blocks. |
| On-policy data from GRU-MPC flights | Not chosen for this phase. |
| Evaluating MPC/PPO on challenge courses; `first_course.json` room/start fields | Evaluation phase. |
| Extra yaw excitation in piloted episodes | Would change D-base's distribution; per-pilot transition counts are recorded so the training phase can decide. |
| Varying room length / ceiling, moving obstacles, sensor dropout | Not in the report's "harder navigation" row. |
| Native Windows support | Needs MSVC Build Tools; WSL works (E10). |
| Pushing to GitHub | The remote is a teammate's repository; local branch and local merge only unless asked. |

## 5. Disclosed narrowings

- D-base will not reproduce the committed manifests' counts (E11); the shipped `runs/world/world.pt`
  was trained on data this machine cannot regenerate bit-for-bit.
- Gates and blockers are full height, so "blocked" is a planar problem; only clutter can be overflown.
- The 2-D inflated solvability check rejects some layouts a drone could fly.
- Challenge supports exactly 3 waypoints.
- The numeric ranges in §3.2–3.3 are initial values. They may be adjusted **once**, against P3 on val
  layouts, and are then frozen before any full collection; the adjustment is recorded.

## 6. Pre-registered predictions

"Piloted" means episodes with `pilot != random`. Minimum range is per transition.

| ID | Prediction | Falsified if |
|---|---|---|
| P1 | D-base train: 1,450–1,620 episodes; collision-episode share 27–38%; timeouts ≤ 2%. | Outside those bounds. |
| P2 | On 100 challenge val layouts, noise-free: `guided_action` completes ≤ 40%; the A* pilot completes ≥ 90%. Reported also by leg type (gate / blocker / open). | Guided > 40% or A* < 90%. |
| P3 | Noisy A*-piloted episodes in D-challenge train: success ≥ 70%, collision ≤ 25%, timeout ≤ 10%. | Any bound missed. |
| P4 | 10th-percentile minimum range over piloted train transitions is at least 0.05 m lower in D-challenge than in D-base. | Difference < 0.05 m. |
| P5 | Among piloted D-challenge train episodes with ≥ 1 gate, ≥ 60% cross at least one gate's x-plane. | < 60%. |
| P6 | Random-pilot transitions are ≥ 10% of D-challenge train. | < 10%. |
| P7 | Mean challenge `reset()` time (layout + A*) ≤ 100 ms. | Slower. |

## 7. Guards

- **G1** (regression): `collect` of sparse val 20000, plus dense and empty at 3000 each, gives arrays
  identical on all pre-existing keys to goldens collected at `dcd1e03` before any code change.
  Known-bad proof: one extra layout-RNG draw in the sparse path must make G1 fail.
- **G2**: `check-data` passes a known-good split and fails on fixtures with one planted defect each
  (NaN, range > 5, mid-episode collision, broken continuity, duplicated layout ID, wrong manifest count).
- **G3**: on a reused env, two consecutive challenge resets each give `info["position"] ≈ env.start`,
  and a reused env matches a fresh env for the same seed.

## 8. Draft live-smoke checklist

1. `pytest -q` green in WSL.
2. G1 passes after the last code change.
3. P2 and P7 recorded on val layouts; any one-time parameter adjustment recorded.
4. Full D-base collection completes; `check-data` passes; P1 recorded.
5. Full D-challenge collection completes; `check-data` passes; P3–P6 recorded.
6. Four challenge layouts rendered top-down with the flown path, inspected by eye (one figure, 4 panels).
7. `dreamnav demo --scenario challenge --controller guided --video ...` produces a decodable video.
8. `dreamnav train-world --epochs 1` runs on each dataset and writes a checkpoint (consumption only).

## 9. Process notes

- Everything runs in WSL against the repo on the Windows drive.
- This repo had no phase docs; this directory is new. One-line commits, no trailers.

## 10. Review fold-in (rev 1 → rev 2)

Blockers: per-episode start had no mechanism (E4, G3); gate-crossing and piloted-episode metrics were
not measurable (§3.4 `pilot`, `gates`; P5 defined on the gate x-plane); a crash-heavy dataset passed
every prediction (P3). Should-fix: scenario touchpoints enumerated (E7); geometry margins, surface-
distance rejection, 3-waypoint restriction, full-height walls (§3.2); pilot progress index, target z,
A* connectivity, 0.6 m/s speed and 0.7 m minimum gap (§3.2–3.3); P4 defined with a margin on piloted
transitions; P1 timeout bound and P2 guided bound re-justified; dense/empty goldens and frozen
collector draws (G1); yaw excitation decided explicitly (§4). Nits folded into E5, E6, §3.5, §4, P7.
