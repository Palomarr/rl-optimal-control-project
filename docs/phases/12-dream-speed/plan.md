# Phase 12 — training a policy inside the GRU world model: plan (2026-12-03)

Branch `yikai-dream-speed` (off local main 32322e0, "Phase 12 spec: user decisions and approval"). Spec:
`docs/phases/12-dream-speed/spec.md` rev 2 **plus its binding "Decisions 2026-12-03" section, which overrides
§3–§7 wherever they differ** (the metric is `gp`, C = val 1350000–1350049, the S0 gate is `gp` ≥ 0.35, the
fallback is sparse observation-only with T capped at 0.92, B-wm is in and goes last). Local only:
**never push** (memory rule "unpushed; do not push"; never `origin`).

Workflow per CLAUDE.md:
- Claude writes every test (red first), every block, every review, every gate run and every live smoke.
- Local Qwen implements the code tasks through `../_scripts/p12/qwen_run.sh`, with `data/` and `runs/` parked
  outside the mount.
- Non-code tasks (registration, runs, flights, scoring) are Claude-only.

## Rev 2 changes (2026-12-03, two adversarial plan reviews folded in)

Review A (post-clear), findings #1–#17. Each blocker was re-verified against code first.
- **#1 (blocker, verified cli.py:11–14, 43/71/83/103, 138):** no global `--scenario`. Every new subparser
  calls `environment_args`; every command puts flags after the subcommand (T2/T5/T6/T8 smokes, T9 scripts);
  `DreamVecEnv`, `train_speed` and `train_bptt` raise on subgoal without `scenario="challenge"` (tests in
  T2/T5/T8; known-bad smokes in T2/T5).
- **#2 (blocker, verified env.py:199 norms a float32 obs):** T1 test computes `after` with the same 1-D
  float32 `np.linalg.norm` per row, then widens. atol stays 1e-6.
- **#3 (blocker, verified: cli.py 4, evaluate.py 3, 195 total):** ruff gate = new files clean + per-file
  counts ≤ T0 baseline. All literal tests rewritten clean (C408, RUF059, I001, F401 fixed; checked with ruff).
- **#4:** DreamVecEnv spaces copied from `DreamNavEnv` (its obs Box is bounded, not ±inf); test asserts
  equality. **#5:** `ReplayModel.step` clamps `t`. **#6:** sha256 tamper guard in `qwen_run.sh` (exit 3/5),
  fixture committed before delegation, validated in T0. **#7:** step-by-step test also drives
  `SubgoalPolicyController` and asserts the policy's recorded input. **#8:** `TimedCheckpoints` unit test
  with a fake clock; seconds-budget smokes for P-wm and B-wm; unit budget test for `train_bptt`. **#9:** new
  test: `bptt_rollout` rewards and weights equal `DreamVecEnv` step for step. **#10:** mutant killers added
  (T3 dyadic radius, T5 std 1e-3/atol 1e-6 and `checkpoint_seconds > 0`, T6 fake clock, T7 budget-15 case,
  T8 critic grads + weighted TD-λ). **#11:** `fly.sh` reads the checkpoint's own `training.json`.
  **#12:** "last 3 checkpoints" = last 3 of {`ckpt-t*`, `ckpt-final`} by `wall_seconds` (Part 21 + score12).
  **#13:** one owner of `pop_counts()`; test `dream_counts["steps"] == imagined_transitions`. **#14:**
  `t0_goldens.sh OUT` (refuses existing OUT). **#15:** next fed built with `torch.cat`. **#16:**
  `windows_seconds` recorded by `dream-replay`; >120 s is stated next to P2. **#17:** SB3 2.9.2 /
  gymnasium 1.4.0 / torch 2.15.0+cu132 recorded in T0, re-checked at T18.

Review B (pre-clear), R2-#1–#15 (duplicates of A noted).
- **R2-#1 (blocker, verified):** `data/flights-challenge/train` and `data/flights-local/train` npz have no
  `scenario` key; their `manifest.json` has it. StartWindows falls back to the manifest; test added.
- **R2-#2:** per-env state attributes named; auto-reset state checked field by field against a fresh
  `reset_to`; truncation test extended to a second episode. **R2-#3:** Bernoulli collision-draw test
  (4096 envs, risk 0.5). **R2-#4** = A#7. **R2-#5:** non-trivial mean/std in T4 and T8 tests; policy act and
  `states[0]` checked against `normalize`. **R2-#6:** smoothness-0 test (gradient must flow through the GRU).
- **R2-#7 (spec §3.2):** critic tail no longer detached; critic parameters frozen during the policy loss;
  test that policy grads change when the critic is scaled. Declared as Deviation 9 (a rev 1 deviation removed).
- **R2-#8:** T10 (Part 21 + span) moved to run right after T0, before any smoke.
- **R2-#9:** refusal-9 pattern `-m dreamnav .*(train-speed|train-bptt|evaluate)`, validated good/bad.
- **R2-#10** = A#12, plus: `ckpt-final` minute = `wall_seconds/60`, it can only be the second point of a
  crossing; a P-sim seed that never crosses uses its `ckpt-final` minute (`p2` refuses None in P-sim).
- **Approved 2026-12-03 (user):** Deviations 8 and 9 and the last-3 rule confirmed; added: a seed that never
  crosses is reported as censored ("≥ N min"), in `score12.py` and results.md.
- **R2-#11:** T3 two-goals-in-one-point test (`while` mutant); T8 second weighted TD-λ case.
- **R2-#12:** sparse-fallback throughput rerun (`tput.sh sparse`, `--no-subgoal`).
- **R2-#13:** the sparse amendment updates `test_phase12_ranges.py` in the same commit.
- **R2-#14:** Deviations 7–8 declared (T2 replay tolerance 1e-4; survival × (1 − soft arrival)); truncation
  test parametrised on CUDA (skipped without it); goldens rerun at T18.
- **R2-#15:** crossings reported with and without `setup_seconds`.

Nothing was rejected.

## Status (update this table first after every step; it is the resume point)

| Task | What | Owner | Status |
|---|---|---|---|
| T0 | Baselines, p12 script skeleton, qwen_run validation, goldens | Claude | done 2026-12-03: 743 passed; ruff 195 (174 dreamnav+tests; cli 4, evaluate 3, route_subgoals 0, data 1, train 2); SB3 2.9.2 / gymnasium 1.4.0 / torch 2.15.0+cu132; qwen_run no-op 0, parked dir 3, pre-changed probe 3, tamper 5; goldens `~/dreamnav-golden/p12/{gru-B,ppo}`; golden_same good 0, flip 1, move 1 (both goldens); metric means PPO 0.2328 / A 0.4499 (75 each) |
| T10 | (runs second) predictions.md Part 21 + span 1420000–1420149 registered (planned-ranges.json, seed-ranges.md, test) | Claude | done 2026-12-03: Part 21 appended by `S12/add_part21.py` (CRLF; verbatim pieces asserted vs spec 085cb02 / plan HEAD); span registered by `S12/register_ranges.py` (CRLF kept); `check_ranges.py data --retired data/flights` rc 0; red `KeyError: (1420000, 1420149)` → green; suite 744 (T0 + 1); ruff total 195, new test clean |
| T1 | Recorded reward fixture + `dream.py` pure functions (reward, plausibility, batched subgoal) | test Claude / code Qwen | done 2026-12-03: fixture ee3a9e6 by `S12/make_fixture.py` (pilot layout 900501, 150 steps, 1 goal change, no collision; crash layout 900601, 29 steps, collision at the end); fixture rewards reproduced by the formula to 1.3e-9; Qwen attempt 1 wrong (`Tensor.clamp(0, tensor)` TypeError, 8/9 green), re-delegated once with a two-line block, attempt 2 correct; 9/9 green; mutants killed 4/4 (+ variant 2b, cast before `f`, also killed) via `S12/t1_mutants.sh`; suite 753 (744 + 9); ruff total 195, new files clean |
| T2 | `StartWindows` + `DreamVecEnv` + SB3 contract + `dream_replay` + CLI `dream-replay`; smoke D0 on 200 windows | test Claude / code Qwen | done 2026-12-03: Qwen attempt 1 wrong (`self.seed = int(seed)` shadowed `VecEnv.seed`, both PPO tests `TypeError: 'int' object is not callable`, 14/16 green; also reseeded the start generator on every `reset()`), re-delegated once with a three-step block, attempt 2 correct; 16/16 green (CUDA case ran); Claude fixed two lint hits that came from its own block literals (C408 `dict(...)` in dream.py, I001 missing blank line after `import hashlib` in cli.py); mutants killed 8/8 (1–7 + 6b `prev` kept) via `S12/t2_mutants.sh`; suite 769 (753 + 16); ruff total 195, cli.py 4, new files clean; smoke D0-200 (seed 1, `~/p12-smoke/d0-200.json`): windows 200, dream_steps 5332 / logged_steps 7233, dream_crashes 5 / logged_crashes 46, crash/step dream 0.000938 vs logged 0.00636, implausible 53, arrivals 46, windows_seconds 93.7 (< 120), seconds 94.8; known-bad `--scenario sparse` exits 2 with "subgoal dreams need scenario challenge" |
| T3 | `goal_progress.py` (gp) + CLI `goal-progress`; port check vs `metric_episodes.csv` | test Claude / code Qwen | done 2026-12-03: Qwen attempt 1 correct (proctor 20261203T190241-70c8 pass; one valid run despite a concurrent duplicate T3 agent, Deviation 12); 7/7 green; port check `S12/t3_port.sh` on a /tmp copy: phase05 PPO 75 eps mean 0.2328, A 75 eps mean 0.4499, max |gp − d| 0.0 (known-good rc 0), radius 0.31 known-bad 9 episodes off, max 7.8e-2 (rc 1); CLI `goal-progress` smoke prints `A mpc 0.449853 75` / `PPO ppo 0.232811 75`, writes goal_progress.json; mutants killed 2/3 via `S12/t3_mutants.sh`, m3 (drop `max(0, …)`) equivalent, Deviation 13; suite 776 (769 + 7); ruff goal_progress.py clean, cli.py 4 |
| T4 | `SubgoalTracker`, `SubgoalObservation`, `SubgoalPolicyController`, `policy.py`, new controllers + CLI; smoke + goldens | test Claude / code Qwen | done 2026-12-03: Qwen attempt 1 correct (proctor 20261203T191205-b014 pass; diff matches the block line for line); 8/8 green; mutants killed 6/6 (1–5 + 5b divide-by-std-only) via `S12/t4_mutants.sh`; suite 784 (776 + 8); ruff policy.py + test clean, cli.py 4, evaluate.py 3, route_subgoals.py 0, total 195; goldens `S12/t4_goldens.sh` → `~/p12-smoke/t4`: golden_same rc 0 for gru-B and ppo (5 episodes, 5 arrays each); smoke `S12/t4_smoke.sh` (`ppo+subgoal`, runs/ppo-challenge/ppo.zip, val 950000, 5 eps, `~/p12-smoke/t4-ppo-subgoal`): 5 rows, privileged ["map A* path","true position"], success 0.0 / collision 0.4 (plumbing only; PPO not trained with subgoals) |
| T5 | `speed.py`: frozen VecNormalize, `CheckpointClock`, `TimedCheckpoints`, `train_speed` + CLI `train-speed`; smokes P-wm 20k→flight, P-sim 16 subprocs 20k | test Claude / code Qwen | done 2026-12-03: Qwen attempt 1 correct (proctor 20261203T192236-64fd pass; speed.py byte-identical to the block, cli.py edits exact); 6/6 green; mutants killed 7/7 (1–6 + 4b raw clock) via `S12/t5_mutants.sh`; suite 790 (784 + 6); ruff speed.py + test clean, cli.py 4, evaluate.py 3, total 195; smoke 4 known-bad (no `--scenario`): "subgoal training needs scenario challenge", no output dir; smoke 1 P-wm 20k (`~/p12-smoke/pwm20k`): imagined 32768, wall 98.2 s = setup 95.7 + rollout 0.4 + update 1.9, ckpt 0.01; dream_counts steps 32768, episodes 1644 (arrival 133, collision 65, implausible 1446, truncated 0); flight ppo+subgoal 5 rows, scenario challenge; smoke 2 P-sim 16 workers (`~/p12-smoke/psim20k`): sim 32768, wall 32.6 s = setup 3.9 + rollout 25.9 + update 2.6, max workers 17, no orphans, load nproc 24 / torch_threads 8; smoke 3 budget stop at 180 s / grid 2 (Deviation 14; `~/p12-smoke/pwm180s`): exited on its own rc 0, wall 180.85 s in [180, 180 + longest cycle 1.57], `ckpt-t002` present, 73 rollouts.csv rows, imagined 1,197,056, setup 96.1 + rollout 8.7 + update 76.0; the first attempt at 90 s / grid 1 (`~/p12-smoke/pwm90s`) stopped at its first step because setup 96.2 s > 90 (imagined 1024, wall 96.5, 0 rows, `ckpt-t001` present); Deviations 14–17 |
| T6 | `env_throughput` + CLI `throughput`; smoke both envs | test Claude / code Qwen | done 2026-12-03: Qwen attempt 1 correct (proctor 20261203T193923-f805 pass; speed.py and cli.py byte-identical to the block's three code blocks, 60 insertions, no deletions); 2/2 green; mutants killed 4/4 (1, 2 + 2b first `sync()` omitted, 3 rate per step not per transition) via `S12/t6_mutants.sh`; suite 792 (790 + 2); ruff speed.py + test clean, cli.py 4, evaluate.py 3, total 195; smoke known-bad (no `--scenario`): "subgoal throughput needs scenario challenge", no json; smoke P-sim (`~/p12-smoke/tput-psim.json`): 16 workers, 1000 timed steps, 8.95 s, 1,788 transitions/s, setup 1.8 s, no orphans; smoke P-wm (`~/p12-smoke/tput-pwm.json`): N=1024 cuda, 1000 timed steps, 5.21 s, 196,682 transitions/s, setup 94.9 s (untimed); smoke ratio 110× (not P1: T11 measures P1); load nproc 24 / torch_threads 8; Deviation 18 |
| T7 | `scripts/phase12_rules.py` (target, crossing, verdicts) | test Claude / code Qwen | done 2026-12-03: Qwen attempt 1 correct (proctor 20261203T194757-52c8 pass; `scripts/phase12_rules.py` byte-identical to the block's code, one new file, nothing else touched); 6/6 green; mutants killed 4/4 (1–3 + 3b cap applied when not sparse; no-op control stays green) via `S12/t7_mutants.sh`; suite 798 (792 + 6); ruff phase12_rules.py + test clean, total 195; no live smoke in T7 (the tests are the known-good/bad validation); `crossing` uses an index loop, not `zip(curve, curve[1:])` (RUF007), and `p7` also returns the two medians `bwm` / `pwm` (written into `S12/t7_block.md` by Claude) |
| T8 | B-wm code: `train_bptt` + CLI `train-bptt`; smoke 50 iterations on CUDA → 5-episode flight | test Claude / code Qwen | done 2026-12-03: Qwen attempt 1 correct (proctor 20261203T195940-4967 pass; `dream.py` and `cli.py` byte-identical to Claude's reference files `S12/t8_ref_dream.py` / `t8_ref_cli.py`, which passed 7/7 in `/tmp/p12-mut/t8-draft` before delegation); 7/7 green, first test on CUDA (`cuda True`); first mutant run killed 6/10 (survivors 2, 6a, 6b, 6d), so Claude added three tests (Deviation 20) → 10/10 green, mutants killed 10/10 (1–5, 6a drop survival, 6b drop alive, 6c `p' = w − pred`, 6d objective without `S·alive`, 7; no-op control stays green) via `S12/t8_mutants.sh`; suite 808 (798 + 10); ruff dream.py + test clean, cli.py 4, evaluate.py 3, total 195; smoke known-bad (no `--scenario`): "subgoal training needs scenario challenge", rc 2, no output dir; smoke §7.5 (`~/p12-smoke/bwm50`): 50 iterations, imagined 819,200, wall 101.5 s = setup 96.6 + rollout 2.15 + update 2.69, loss 0.470 → −2.999 (trace at 1/10/…/50: 0.470, −1.425, −2.489, −1.285, −0.712, −2.999), all finite, max |loss| 6.4× iteration 1 (< 100×: B-wm kept); flight `policy+subgoal` val 950000, 5 rows, success 1/5, collision 3/5 (plumbing only); load nproc 24 / torch_threads 8; budget smoke 180 s / grid 2 (Deviation 19; `~/p12-smoke/bwm180s`): exited on its own rc 0, wall 180.05 s in [180, 180 + longest iteration 0.74], `ckpt-t002` present, 992 rollouts.csv rows, imagined 16,252,928, setup 97.9 + rollout 33.8 + update 48.3, loss 0.470 → −5.325, all finite; no leftover processes; Deviations 19–21 |
| T9 | Run tooling under `../_scripts/p12/` (train/fly/score/status) | Claude | done 2026-12-03: `pred.inc`, `t9.inc` (guards), `train.sh`, `train_batch.sh`, `budget.py`, `fly.sh`, `fly_batch.sh`, `check_flight.py`, `d0.sh`, `tput.sh`, `score12.py`, `status.sh`; DRY=1 every route (`S12/t9_dry.sh`): `s0` → `train-speed --arm p-sim --scenario challenge --world $GRU --seed 0 --budget-transitions 400000 --every 200000 --output runs/phase12/train/s0`; `psim-s1` → same, seed 1, `--budget-transitions 2000000`; `pwm-s2` → `train-speed --arm p-wm --scenario challenge --world $GRU --data $DC --seed 2 --budget-seconds B`; `bwm-s0` → `train-bptt --scenario challenge --world $GRU --data $DC --seed 0 --budget-seconds B`; sparse task → `--scenario sparse --no-subgoal` (+ `$DS` for wm arms); `c/<run>/<ckpt>` → `evaluate --scenario <ckpt training.json> --controllers ppo+subgoal --ppo <ckpt>/ppo.zip` (b-wm: `policy+subgoal --policy <ckpt>/policy.pt`; sparse-obs: `ppo`/`policy`) `--split val --layout-offset 350000 --episodes 50 --seed 0`; `fresh/<run>` → ckpt-final, offset 420000, 150; `fresh/gru-A` → `mpc`, `fresh/gru-B` → `mpc+subgoal`, both `--world $GRU --stop-table $ST --step-log` (p11 route; gru-B refused 8 under sparse); `d0.sh` and `tput.sh [sparse]` as the table; refusals (`S12/t9_refusals.sh`) 3/4/5/6/7/8/9 each triggered on purpose, 25/25 OK, refusal 9 vs a live `evaluate --scenario challenge` smoke flight on train/fly/d0/tput/fly_batch, known-good (`GUARD_ONLY=1`) rc 0 with nothing running; live smoke `S12/t9_flysmoke.sh` (T5/T8 smoke checkpoints, SMOKE=1, J=3): 3/3 flights OK in parallel (pwm t002 gp 0.4563, pwm final 0.6174, bwm final 1.0000), rerun skips all 3, a gp-less output moved to aborted/ and reflown (gp 0.6174 again); check_flight known-good rc 0, known-bad (row removed / no goal_progress / wrong controller / wrong first) rc 1; `S12/t9_score.sh` synthetic tree (3 psim + 3 pwm + s0 + fresh + throughput): budget 2040, T 0.48, crossings psim 20/20/≥34 (censored), pwm 2/5 (ckpt-final as second point)/None, P2 0.25 holds (censored 1+1), ex-setup 0.1706, P1 150 falsified, P5 0.539, P6 0.04, P3 35 vs 50 holds, P4 holds, P7 not run — all equal the hand values (`t9_score_check.py`, rc 0); known-bad: ckpt-final not last → 4, budget with rc 1 → 4, mutant score12 with ckpt-n in the curve → checker rc 1; Deviation 22 |
| T11 | D0 replay (2,000 windows) + P1 throughput | Claude | done 2026-12-03: `S12/d0.sh` → `runs/phase12/d0.json` (seed 0, $GRU, CUDA): windows 2000, dream_steps 54,650 / logged_steps 72,624, dream_crashes 61 / logged_crashes 509, crash/step dream 0.00112 vs logged 0.00701 (dream ~6.3× under; D0-200 smoke 0.00094 vs 0.0064, ~6.8×), implausible 492/2000 (24.6%; D0-200 smoke 53/200, 26.5%), arrivals 435, windows_seconds 93.6, seconds 95.9 (reported, not gated); `S12/tput.sh` → `runs/phase12/throughput-{psim,pwm}.json`: P-sim 16 workers 1000 timed steps 8.13 s, 1,969 transitions/s (setup 1.8 s); P-wm N=1024 cuda 1000 timed steps 5.82 s, 175,997 transitions/s (setup 95.3 s, untimed); **P1 ratio 89.4× vs 200× → falsified** (formal verdict in T18 via score12); tput.sh printed one "leftover dreamnav" pid between the two runs, none alive afterwards (`pgrep -f dreamnav` only self-matches); nothing else ran during T11 |
| T12 | S0 gate (P-sim challenge+subgoal 400k seed 0, flown on C) → task.json | Claude | done 2026-12-03: `S12/train.sh s0` rc 0 (21:14:57–21:19:03), `runs/phase12/train/s0`: sim 409,600, wall 251.8 s = setup 4.3 + rollout 214.8 + update 32.6, ckpt 0.3; checkpoints t001–t003, n0200000, n0400000, final; `S12/fly.sh c/s0/ckpt-final` rc 0, check_flight OK (layouts 1350000–1350049, 50 eps, `ppo+subgoal`): **gp 0.5527**, success 0.20, collision 0.02; `S12/s0_decide.py` (new; validated: gp 0.35 → pass rc 0, 0.3499 → sparse-obs rc 0, 5-episode input → rc 4, existing output → rc 3) → `runs/phase12/task.json` `{"task": "challenge+subgoal", "gp": 0.5527, "pass": true}`; **gate passed (≥ 0.35), no fallback**; S0 run discarded as a P-sim seed (step 5); no leftover processes |
| T13 | P-sim × 3 (seeds 0,1,2, sequential, 2M) → budget_seconds | Claude | done 2026-12-03: `S12/train_batch.sh psim` rc 0 (21:30:49–22:52:23), seeds 0/1/2 each rc 0, sim 2,015,232 transitions, 19 checkpoints (t001–t020, n0200000–n2000000, final); wall_seconds psim-s0 1732.9 (rollout 1505.5, update 219.7, setup 7.4), psim-s1 1664.7 (1443.4/215.4/5.6), psim-s2 1635.6 (1418.3/212.0/5.2); no leftover dreamnav processes after any seed; `S12/budget.py` rc 0 → `runs/phase12/budget_seconds` **1665** (median 1664.7, ceil) |
| T14 | P-wm × 3 (sequential, budget_seconds) | Claude | done 2026-12-04: `S12/train_batch.sh pwm` (22:53:25–00:14:11), seeds 0/1/2 each rc 0, budget stop (wall ≥ 1665, ckpt-final last by wall), sim 0, 9 checkpoints each (t001–t020, final); wall/setup/rollout/update s: pwm-s0 1665.9/130.0/168.9/1366.8, pwm-s1 1665.9/143.9/167.1/1354.6, pwm-s2 1666.3/112.3/172.6/1381.2; imagined 12,895,232 / 12,452,864 / 12,862,464; dream_counts episodes/arrival/collision/implausible/truncated s0 366613/300310/6942/48600/10761, s1 352050/290226/6141/45735/9948, s2 395726/331492/7183/49178/7873; P5 update/wall 0.8204/0.8131/0.8289, median **0.820** (≥ 0.50, holds; update/(rollout+update) ≈ 0.89); P6 last-row implausible/episodes 50/410 0.122, 34/459 0.074, 46/504 0.091, median **0.091** (> 0.05, falsified; final scoring T18); no leftover dreamnav processes |
| T15 | B-wm × 3 (sequential, budget_seconds) — droppable | Claude | done 2026-12-04: `S12/train_batch.sh bwm` (00:15:52–01:36:24), seeds 0/1/2 each rc 0, budget stop (wall ≥ 1665, ckpt-final last by wall), sim 0, 9 checkpoints each (t001–t020, final); wall/setup/rollout/update s: bwm-s0 1665.1/127.3/682.4/804.5, bwm-s1 1665.1/127.7/654.9/829.6, bwm-s2 1665.1/99.0/633.5/876.6; iterations 11,811 / 13,776 / 17,354; imagined 193,511,424 / 225,705,984 / 284,327,936; loss first → last (min, max) s0 0.470 → −7.911 (−8.797, 1.561), s1 1.437 → −8.472 (−9.983, 2.020), s2 1.397 → −10.877 (−14.211, 1.499), all finite; B-wm not dropped; no leftover dreamnav processes |
| T16 | Checkpoint flights on C (every grid + final checkpoint, every run) | Claude | done 2026-12-04: list `S12/t16_list.txt` (117 names: every `ckpt-t*`, `ckpt-n*`, `ckpt-final` of s0, psim-s0..2, pwm-s0..2, bwm-s0..2; no drop), every name DRY-routed rc 0; `S12/fly_batch.sh t16_list.txt 6` (01:38:14-01:51:44), c/s0/ckpt-final skipped (T12, check OK), 116 flown, all `rc=0 flight OK`, 0 routed/aborted; re-check `check_flight.py` on all 117 outputs: 117 OK; C gp at ckpt-final: psim 0.9284/0.9798/0.9856, pwm 0.5187/0.6949/0.7133, bwm 0.1564/0.1291/0.1587 (s0 0.5527); best checkpoint gp bwm 0.806/0.877/0.833 (final far below peak); no dreamnav processes left |
| T17 | Fresh flights, offset 420000 (final checkpoint per arm/seed + `mpc` + `mpc+subgoal` GRU seed 0) | Claude | done in phase 13 (T7 flights; score12 e2b82a8) |
| T18 | Score, results.md, P0–P7 verdicts, full gates, merge to local main, handoff | Claude | done in phase 13 (results 1fabd8b; Part 21 outcomes in phase 13 T12) |
| PRED | Part 21 commit SHA (must be an ancestor of every smoke, S0/D0 and flight run) | — | 358e1d3a41057de93555482f18f175339274e4fe (also `S12/PRED`) |
| RED | per-task red-run record: `T<n>: <k> failed, <m> passed @ <sha>` | — | T0: 0 failed, 743 passed @ 085cb02; T10: 1 failed, 0 passed (test_phase12_ranges.py only) @ 54d5bf4; T1: 1 error (collection ImportError `dreamnav.dream`, 9 tests red), 0 passed @ ee3a9e6; T2: 1 error (collection ImportError `DreamVecEnv`, 16 tests red), 0 passed @ 586e58e; T3: red run not recorded (omitted by the T3 agent); T4: 1 error (collection ImportError `dreamnav.policy`, 8 tests red), 0 passed @ 39f88a2; T5: 1 error (collection ModuleNotFoundError `dreamnav.speed`, 6 tests red), 0 passed @ 4834cc8; T6: 1 error (collection ImportError `env_throughput`, 2 tests red), 0 passed @ c83c88d; T7: 1 error (collection FileNotFoundError `scripts/phase12_rules.py`, 6 tests red), 0 passed @ 702b5ed; T8: 1 error (collection ImportError `bptt_rollout`, 7 tests red), 0 passed @ 9e241f6 |

## Order and drop rule

- **Order is fixed:** T0 → **T10** → T1 → … → T8 (all delegation finishes before any long run, because
  `qwen_run.sh` parks `runs/` and refuses while a dreamnav process is alive) → T9 → T11 → … → T18.
  - T10 (Part 21 + span registration; docs, `data/planned-ranges.json` and one test only) runs right after
    T0, so the PRED commit precedes every smoke that prints a prediction-relevant number (the T2 D0-200
    replay, the T5 split and the T6 throughput smokes). T10 keeps its number; only its position moves.
- **Riskiest first:** T1/T2 (dream state and subgoal bookkeeping plus reward equivalence) come before
  everything else that is not setup.
- **No concurrency:**
  - one training process at a time;
  - flights never run while training runs;
  - checkpoint flights (T16) may run up to 6 in parallel, but only after all training (T12–T15) is finished.
    The S0 flight in T12 is the exception: it runs alone, before T13.
- **Pre-committed drop order** (use when the machine-time budget of about 11 h, or the user's deadline, is at
  risk; each step is recorded under Deviations):
  1. **B-wm**: T15 runs, its flights in T16/T17, and P7 (reported "not run"). If T8 fails twice (second
     failure taken over by Claude and failing again), B-wm is dropped at that point.
  2. P-sim per-200k (`ckpt-n*`) curve flights in T16 (grid and final flights are kept).
  3. The fresh `mpc` (controller A) flight in T17 (the `mpc+subgoal` flight is kept).
  - Anything else: stop and ask the user.

## Conventions (every task)

- **Paths.**
  - Repo: `C:\Users\Palomar\Desktop\RL&OC\Project\rl-optimal-control-project`, abbreviated `REPO`.
  - Scripts: `../_scripts/p12/` (outside the repo, never committed), abbreviated `S12`.
  - WSL runs source `S12/header.inc` (T0), which provides `$PY` (the `~/venvs/dreamnav/bin/python` venv),
    `PYTHONPATH=.`, the cd into the repo, the parking guard (exit 7), and the names `$GRU`, `$DC`, `$DS`,
    `$R12`.
  - From the Bash tool, WSL is invoked as `MSYS_NO_PATHCONV=1 wsl -e bash "/mnt/c/.../_scripts/p12/x.sh"`.
    Never inline `~` paths through PowerShell.
- **Gates.**
  - `pytest`: `bash S12/pytest.sh` (WSL, `$PY -m pytest -q | tail -15`). Green = 0 failed, and the passed
    count equals the T0 baseline plus the tests added so far (recorded in RED).
  - `ruff`: there is none in the venv. Use the Windows binary `C:\Users\Palomar\.local\bin\ruff` (0.17.2).
    - **New files:** `ruff check <every file the task created>` prints "All checks passed!".
    - **Pre-existing files:** `ruff check <file> --output-format concise | grep -c ": "` must not exceed the
      T0 per-file baseline: `dreamnav/cli.py` 4 (C408, 3× I001), `dreamnav/evaluate.py` 3 (I001, SIM102,
      C408), `dreamnav/route_subgoals.py` 0, `dreamnav/data.py` 1, `dreamnav/train.py` 2. Old debt is not
      fixed, and a touched file may not gain a violation.
    - `ruff check dreamnav tests scripts --statistics` must total ≤ 195, the T0 baseline (pre-existing debt
      is not fixed in this phase).
    - "Ruff is clean" in a task's acceptance means both bullets above for that task's files.
    - Every literal test file in this plan was checked at rev 2 with
      `ruff check --config "lint.isort.known-first-party=['dreamnav']" --stdin-filename tests/<name>.py`
      (the override is needed only while the new `dreamnav.*` modules do not exist yet, since ruff then
      sorts them as third-party). The final gate runs plain `ruff check`.
- **Delegation.**
  - Claude writes `S12/t<n>_block.md`. It contains:
    - this task's Goal, Interfaces, implementation notes and acceptance, verbatim;
    - the red test file path;
    - "Touch only: <files>";
    - "Do not edit tests/, docs/, data/, runs/".
  - Claude runs `bash S12/qwen_run.sh S12/t<n>_block.md S12/t<n>.sha` via the Bash tool with
    `run_in_background`.
  - The red test is written to the working tree **before** delegation, so the delegate sees it. It is not
    committed to git until the task's single commit.
  - **Tamper guard (structural).** Before delegation Claude writes `S12/t<n>.sha` with
    `sha256sum tests/test_<task files>.py tests/fixtures/dream/challenge/train/*.npz > S12/t<n>.sha`
    (every red test file of the task plus every fixture npz). `qwen_run.sh` checks it with
    `sha256sum -c --quiet` before parking (mismatch → exit 3) and again in `restore()` (mismatch → `bad=1`
    → exit 5). The fixture itself is committed before the first delegation (T1), so it is also protected by
    `git diff --quiet HEAD -- tests/fixtures` in the same two places.
- **Review.**
  - Claude reads `git diff` in full. The delegate's self-report is not evidence.
  - Claude reruns the task's tests, then the mutants (below).
  - A wrong diff is re-delegated once with a tighter block; a second failure is taken over by Claude and
    recorded under Deviations.
- **Mutants.** Each task lists 2–4 mutants. Claude applies each one to a copy under `/tmp/p12-mut/` (never
  the shared tree), runs the task's tests there, and records "killed k/k" in Status. A surviving mutant
  blocks the task until a test is added.
- **Guards** (validated before they are trusted, per CLAUDE.md):
  - every checker script and rule function is validated against a known-good and a known-bad input;
  - the inputs are named in the task.
- **Commit.**
  - One commit per task, after green + ruff + review + mutants + the task's live smoke.
  - The message is the exact one-line text given, with no trailers.
  - Never `git checkout <path>` / `git restore` over uncommitted work; stash first.
  - A live-smoke fix is committed immediately, as its own one-line commit.
- **Cold resume.**
  - Read this Status table, then the task's **Resume** line.
  - Every long run writes its own `done.json` / `summary.json`. A task is redone only when its output is
    absent; the scripts refuse to overwrite (exit 3).

---

## T0 — baselines, script skeleton, delegation guard, goldens (Claude)

**Goal.** Fix the reference numbers and tools before any code changes.

1. **Suite baseline.** Run `bash S12/pytest.sh` and record "N passed" in RED as `T0: 0 failed, N passed @ 32322e0`.
   - **Versions.** Record `$PY -c "import stable_baselines3, gymnasium, torch; print(...)"`. Checked at plan rev 2:
     stable-baselines3 2.9.2, gymnasium 1.4.0, torch 2.15.0+cu132. The T2 SB3-contract tests and the T5
     callback test are written against SB3 2.9.2 (`VecEnv.__init__(num_envs, observation_space,
     action_space)` sets `reset_infos`; `BaseCallback.on_step` copies `model.num_timesteps`;
     `VecNormalize.normalize_obs` returns float32). The venv is not upgraded during the phase; T18 re-checks
     the three versions and stops if any changed.
2. **Ruff baseline.**
   - Windows: `ruff check dreamnav tests scripts --statistics`. Expect 195 (174 in dreamnav+tests). Record it.
3. **Create `S12/`** (copy and adapt from `../_scripts/p11/`):
   - `header.inc`:
     - `source ../_scripts/p08/header.inc`;
     - `S12='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p12'`, `R12=runs/phase12`,
       `GRU=$L5/seed0/world-cal.pt`, `DC="data/flights-challenge/train data/mpc-train-challenge/train"`,
       `DS="data/flights-local/train data/mpc-train-sparse/train"`;
     - the parking guard on `/mnt/c/Users/Palomar/p12-parked/{data,runs}` (exit 7).
     - Keep the header's `OMP_NUM_THREADS=1`. It keeps PyBullet workers single-threaded, and the code calls
       `torch.set_num_threads(8)` itself (T5).
   - `qwen_run.sh`: a copy of p11's, with `PARK="C:/Users/Palomar/p12-parked"`,
     `SENT="runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt"` and every `p11` string changed to `p12`.
     It also takes a required second argument `SHAS` (a `sha256sum` output file; usage
     `qwen_run.sh <block.md> <shas>`):
     - pre-checks: `sha256sum -c --quiet "$SHAS"` and `git diff --quiet HEAD -- tests/fixtures`, else
       `REFUSED` and exit 3;
     - in `restore()`, after the sentinel check: the same two checks, each failure prints `FAILED: ...` and
       sets `bad=1` (→ exit 5).
   - `unpark.sh` and `pytest.sh`: copies with the paths changed.
   - `ast_same.py`: a copy.
4. **Validate `qwen_run.sh`** with a no-op block (`S12/t0_noop.md`: "Make no changes. Reply DONE.").
   - **Known-good:** it exits 0, `data/` and `runs/` are back, the sentinel sha is unchanged, and the index is
     empty.
   - **Known-bad:** create `C:/Users/Palomar/p12-parked/data` as an empty dir and rerun. It must refuse with
     exit 3. Remove the dir afterwards.
   - **Known-bad (tamper):** create an untracked `tests/zz_probe.py` (`X = 1`), write its sha to
     `S12/t0_probe.sha`, and run the block `S12/t0_tamper.md` ("Append the line `Y = 2` to tests/zz_probe.py.
     Reply DONE."). It must exit 5 with `FAILED` naming the sha check. A pre-changed probe (edit it before the
     run) must refuse with exit 3. Delete the probe and both files afterwards.
   - The no-op known-good run uses `S12/t0_noop.sha` = the sha of `tests/test_route_subgoals.py`.
5. **Goldens** (`S12/t0_goldens.sh OUT`, WSL, SMOKE courses, val offset 950000, 5 episodes, seed 0). `OUT`
   is required; the script refuses with exit 3 if `OUT` exists. T0 runs it with `OUT=~/dreamnav-golden/p12`:
   - **gru-B golden:**
     `$PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $GRU --stop-table $ST --split val --layout-offset 950000 --episodes 5 --seed 0 --output $OUT/gru-B`.
   - **ppo golden:**
     `$PY -m dreamnav evaluate --scenario challenge --controllers ppo --ppo runs/ppo-challenge/ppo.zip --split val --layout-offset 950000 --episodes 5 --seed 0 --output $OUT/ppo`.
   - `S12/golden_same.py A B`: compares `episodes.csv` (every column except `latency_mean_ms`,
     `latency_p95_ms` and `deadline_miss_fraction`) and `trajectories.npz` (exact array equality). It exits 0
     or 1.
     - **Validate it known-good:** golden vs itself.
     - **Validate it known-bad:** a copy with one `success` flipped, then a copy with one trajectory point
       moved by 1e-9. Both must exit 1.
6. **Metric reference.** Record that the mean `d` of `S12/metric_episodes.csv` rows with `flight=="phase05/PPO"` is 0.2328
   (75 eps) and for `flight=="phase05/A"` is 0.4499. T3 checks against these.

**Acceptance.**
- RED has the T0 line.
- `qwen_run.sh` passed both checks.
- `golden_same.py` passed 1 good and 2 bad.
- Both goldens exist.

**Resume.** Whichever of steps 1–6 has no recorded output in Status.

**Commit.** None (no repo change).

---

## T1 — recorded reward fixture + dream pure functions (riskiest; test Claude, code Qwen)

**Goal.** Prove that the dream reward formula reproduces `DreamNavEnv.step`'s reward exactly on real
challenge transitions, and provide the plausibility predicate and a torch subgoal identical to
`route_subgoals.subgoal`.

**Why a recorded fixture.**
- Logged datasets carry no rewards, and `data/` is parked during delegation.
- Claude records two real episodes once, in WSL, and commits them under `tests/fixtures/` (not ignored;
  `.gitattributes` marks `*.npz` binary).

**Fixture generator `S12/make_fixture.py`** (Claude-owned; run `cd REPO && $PY $S12/make_fixture.py tests/fixtures/dream/challenge/train`):
- `config = EnvConfig(scenario="challenge")`; `env = DreamNavEnv(config)`.
- **Episode 0 ("pilot"):**
  - for `index` in 900_501, 900_502, …: `layout_id = layout_seed("train", index)`;
  - reset; fly `PathPilot(env).action(obs)` (no noise) for ≤ 150 steps.
  - Keep the first layout whose episode has `goal_changed.any()` and no collision.
- **Episode 1 ("crash"):**
  - for `index` in 900_601, 900_602, …: fly `PathPilot` for 20 steps, then `np.array([1, 0, 0, 0], np.float32)`
    until done, for ≤ 120 steps.
  - Keep the first layout whose last step has `collisions[-1]` True and no `goal_changed` anywhere.
- **Per step, record:**
  - the `data.STEP_KEYS` rows exactly as `data.collect` does (`info["model_next_observation"]`, …);
  - `rewards` (the float returned by `env.step`);
  - `distance_before = np.linalg.norm(env.goals[env.goal_index] - env._state()[:3])`, taken **before** the
    step.
- **Save:**
  - `data.save_episode(path, rows, env, layout_id, label)`;
  - then reload the npz into a dict, add `rewards` (float64) and `distance_before` (float64), and
    `np.savez_compressed` it again under the same name.
  - Files: `episode-000000.npz` (pilot) and `episode-000001.npz` (crash).
- **Print** both layout ids and step counts, and record them in Status. The pilot layout id becomes
  `LAYOUT` in T4.
- **Commit the fixture before delegation** (its own commit, `Phase 12 T1 fixture: recorded challenge reward
  episodes`), so `qwen_run.sh`'s `git diff --quiet HEAD -- tests/fixtures` check protects it.

**Interfaces** (new file `dreamnav/dream.py`; T1 adds only these):
```python
def dream_reward(distance_before, distance_after, min_range, action, previous_action, collision, reached, config):
    """Tensors with batch dim N; returns reward [N] in distance_before.dtype. collision/reached: bool or float [N]."""
def plausible_step(prediction, fed, risk, config):
    """bool [N]: all-finite prediction and risk, and the four CEMPlanner._member_rollout predicates."""
def pad_paths(paths):
    """list of (L_i, 2+) arrays -> (float64 array [P, Lmax, 2] padded by repeating each path's last point, int64 lengths [P])."""
def batched_subgoal(paths, waypoint, position, start_arc, lookahead=0.8):
    """paths [N, L, 2] float64 torch (padded); waypoint, position [N, 3]; start_arc [N].
    Returns (point [N, 3], arc [N]) equal to route_subgoals.subgoal row by row."""
```

**Tests** — `tests/test_dream_reward.py` (literal):
```python
"""Phase 12 T1: dream reward, plausibility and batched subgoal against a recorded real challenge flight."""
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig
from dreamnav.dream import batched_subgoal, dream_reward, pad_paths, plausible_step
from dreamnav.layouts import challenge_layout
from dreamnav.route_subgoals import arc_lengths, point_at, subgoal

FIXTURE = Path(__file__).parent / "fixtures" / "dream" / "challenge" / "train"
CONFIG = EnvConfig(scenario="challenge")


def load(name):
    with np.load(FIXTURE / name) as archive:
        return {key: archive[key] for key in archive.files}


def leg_of(ep):
    return np.concatenate([[0], np.cumsum(ep["goal_changed"])[:-1]]).astype(int)


def test_fixture_is_what_the_tests_need():
    ep0, ep1 = load("episode-000000.npz"), load("episode-000001.npz")
    assert ep0["goal_changed"].any() and not ep0["collisions"].any()
    assert ep1["collisions"][-1] and ep1["terminated"][-1] and not ep1["goal_changed"].any()
    for ep in (ep0, ep1):
        assert str(ep["scenario"]) == "challenge"
        assert len(ep["rewards"]) == len(ep["actions"]) == len(ep["distance_before"])
        assert len(ep["positions"]) == len(ep["actions"]) + 1


@pytest.mark.parametrize("name", ["episode-000000.npz", "episode-000001.npz"])
def test_reward_equals_env_reward_on_logged_transitions(name):
    ep = load(name)
    steps = len(ep["actions"])
    before = torch.as_tensor(ep["distance_before"], dtype=torch.float64)
    # per-row float32 norm, then widened: the exact call DreamNavEnv.step makes (env.py:199, a 1-D float32 vector)
    after = torch.as_tensor(np.array([np.linalg.norm(row) for row in ep["next_observations"][:, 41:44]], dtype=np.float64))
    min_range = torch.as_tensor(ep["next_observations"][:, :32].astype(np.float64).min(axis=1))
    actions = torch.as_tensor(ep["actions"], dtype=torch.float64)
    previous = torch.cat([torch.zeros(1, 4, dtype=torch.float64), actions[:-1]])
    collision = torch.as_tensor(ep["collisions"])
    reached = (after < CONFIG.goal_radius) & ~collision
    reward = dream_reward(before, after, min_range, actions, previous, collision, reached, CONFIG)
    assert reward.dtype == torch.float64 and reward.shape == (steps,)
    np.testing.assert_allclose(reward.numpy(), ep["rewards"], rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", ["episode-000000.npz", "episode-000001.npz"])
def test_logged_positions_give_distance_before(name):
    ep = load(name)
    goals = ep["goals"][leg_of(ep)]
    distance = np.linalg.norm(goals - ep["positions"][:-1], axis=1)
    np.testing.assert_allclose(distance[1:], ep["distance_before"][1:], rtol=0, atol=1e-6)


def test_reward_accepts_float_collision_and_reached():
    one = torch.ones(1, dtype=torch.float64)
    zero4 = torch.zeros(1, 4, dtype=torch.float64)
    hard = dream_reward(one, one * .5, one * 5, zero4, zero4, torch.tensor([True]), torch.tensor([False]), CONFIG)
    soft = dream_reward(one, one * .5, one * 5, zero4, zero4, one, one * 0, CONFIG)
    assert float(hard) == pytest.approx(5 * .5 - 20 - .01) and float(soft) == pytest.approx(float(hard))


def test_plausible_accepts_every_logged_transition_and_rejects_each_term():
    ep = load("episode-000000.npz")
    fed = torch.as_tensor(ep["observations"])
    prediction = torch.as_tensor(ep["next_observations"])
    assert plausible_step(prediction, fed, torch.zeros(len(fed)), CONFIG).all()
    bad = prediction[:6].clone()
    bad[0, 41] += 0.7
    bad[1, 32:35] = torch.tensor([4.0, 0.0, 0.0])
    bad[2, 0] = -0.3
    bad[3, 0] = CONFIG.lidar_range + 0.6
    bad[4, 5] = float("nan")
    risk = torch.zeros(6)
    risk[5] = float("nan")
    assert plausible_step(bad, fed[:6], risk, CONFIG).tolist() == [False] * 6


def cases():
    rng = np.random.default_rng(0)
    paths, waypoints, positions, arcs = [], [], [], []
    for layout_id in (900_500, 900_501, 900_502):
        layout = challenge_layout(layout_id)
        for leg, path in enumerate(layout["paths"]):
            path = np.asarray(path, dtype=np.float64)
            total = float(arc_lengths(path)[-1])
            for _ in range(20):
                paths.append(path)
                waypoints.append(np.asarray(layout["goals"][leg], dtype=np.float64))
                arcs.append(rng.uniform(0, total))
                xy = point_at(path, rng.uniform(0, total)) + rng.normal(0, .3, 2)
                positions.append(np.r_[xy, rng.uniform(.5, 2.0)])
    # hand-made edges: zero-length segments, start arc past the end, point behind the start
    edge = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    for arc, xy in [(0.0, (0.5, 0.2)), (5.0, (1.5, 0.0)), (0.3, (-1.0, 0.0)), (1.1, (1.9, -0.1))]:
        paths.append(edge)
        waypoints.append(np.array([2.0, 0.0, 1.0]))
        arcs.append(arc)
        positions.append(np.array([*xy, 1.0]))
    return paths, waypoints, positions, arcs


def test_pad_paths_repeats_the_last_point():
    padded, lengths = pad_paths([np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])])
    assert padded.shape == (2, 3, 2) and padded.dtype == np.float64 and lengths.tolist() == [2, 3]
    assert padded[0, 2].tolist() == [1.0, 0.0]


def test_batched_subgoal_equals_numpy_subgoal():
    paths, waypoints, positions, arcs = cases()
    padded, _ = pad_paths(paths)
    point, arc = batched_subgoal(torch.as_tensor(padded), torch.as_tensor(np.array(waypoints)),
                                 torch.as_tensor(np.array(positions)), torch.as_tensor(np.array(arcs)))
    assert point.dtype == torch.float64 and point.shape == (len(paths), 3) and arc.shape == (len(paths),)
    for i in range(len(paths)):
        expected_point, expected_arc = subgoal(paths[i], waypoints[i], positions[i], arcs[i])
        np.testing.assert_allclose(point[i].numpy(), expected_point, rtol=0, atol=1e-9)
        assert abs(float(arc[i]) - expected_arc) < 1e-9
```

**Implementation notes.**
- **`dream_reward`.**
  - `f = distance_before.dtype`.
  - Return:
    ```
    config.progress_weight * (distance_before - distance_after)
      - config.collision_weight * collision.to(f)
      - config.smoothness_weight * (action - previous_action).square().sum(-1)
      - config.clearance_weight * (config.clearance_distance - min_range).clamp_min(0)
      - config.time_cost
      + config.goal_bonus * reached.to(f)
    ```
  - Every operand must be cast to `f` first. It must be differentiable (no `.item()`, no in-place edits),
    because T8 reuses it.
- **`plausible_step`.**
  - `finite = torch.isfinite(prediction).all(-1) & torch.isfinite(risk)`.
  - `p = torch.nan_to_num(prediction)`.
  - The predicates, exactly as in `CEMPlanner._member_rollout`:
    - `(p[:, 41:44] - fed[:, 41:44]).norm(dim=-1) < .6`;
    - `p[:, 32:35].norm(dim=-1) < 4`;
    - `p[:, :32].min(-1).values > -.25`;
    - `p[:, :32].max(-1).values < config.lidar_range + .5`.
  - Return `finite & all four`.
- **`batched_subgoal`.** A vectorised port of `route_subgoals.project_forward`, `point_at` and `subgoal`:
  - Use xy only: `path = paths[..., :2]`, `seg = path[:, 1:] - path[:, :-1]`, `length = seg.norm(dim=-1)`,
    `arcs = cat([zeros(N,1), cumsum(length, 1)], 1)`, `total = arcs[:, -1]`.
  - **project_forward:**
    - `s = start_arc.clamp(0, total)`;
    - `valid = (length > 0) & (arcs[:, 1:] >= s[:, None])`;
    - `fraction = ((xy - path[:, :-1]) * seg).sum(-1) / length.clamp_min(1e-300)**2`;
    - `fraction = min(1, max(fraction, (s - arcs[:, :-1]) / length, 0))`, computed with `torch.maximum` /
      `torch.minimum` and guarded where `length == 0`;
    - `distance = (path[:, :-1] + fraction[..., None] * seg - xy[:, None]).norm(dim=-1)`, set to `+inf`
      where `~valid`;
    - `j = distance.argmin(1)` (torch returns the first minimum, matching the strict `<` in the loop);
    - `arc = where(isinf(distance.min(1).values), s, arcs[:, :-1][j] + fraction[j] * length[j])`.
  - **point_at:**
    - `t = (arc + lookahead).clamp(0, total)`;
    - `hit = (length > 0) & (t[:, None] <= arcs[:, 1:])`;
    - `k` = the first True index (`hit.int().argmax(1)`), or "none" when `~hit.any(1)`;
    - `xy_point = path[k] + (t - arcs[k]) / length[k] * seg[k]`, or `path[:, -1]` when none.
  - **subgoal:**
    - `point = where(arc + lookahead >= total, waypoint, cat([xy_point, waypoint[:, 2:3]], 1))`;
    - return `(point, arc)`.
  - Padding repeats the last point, so padded segments have length 0 and are skipped exactly as the numpy
    loop skips them.
- **`pad_paths`.** Uses `np.asarray(p, dtype=np.float64)[:, :2]`.

**Acceptance (each can fail).**
- All 9 tests above are red before the code exists (ImportError counts as red, and is recorded in RED).
- They are green after it.
- `ruff check dreamnav/dream.py tests/test_dream_reward.py` is clean.
- The full suite is green.

**Mutants (Claude).**
1. Drop `- config.time_cost`.
2. Use `distance_before.float()` (float32) inside `dream_reward`.
3. In `batched_subgoal`, `valid = length > 0` (drop the start-arc skip).
4. In `plausible_step`, use `<=` in the speed predicate.

All four must be killed. (Mutant 4 is killed by `bad[1]`, whose norm is exactly 4.)

**Resume.**
- If `tests/fixtures/dream/challenge/train/*.npz` exists, skip the generator.
- If `dreamnav/dream.py` exists, review the diff instead of re-delegating.

**Commit.** `Phase 12 T1: dream reward, plausibility, batched subgoal and recorded challenge fixture`

---

## T2 — StartWindows, DreamVecEnv, SB3 contract, D0 replay (test Claude, code Qwen)

**Goal.**
- An SB3 `VecEnv` over the frozen GRU whose per-env state is: hidden, fed observation, imagined position p,
  true waypoint w, path + arc, previous action, and step count.
- Reward and termination as spec §3.2.
- Exact SB3 auto-reset/bootstrap semantics.
- A D0 replay function and CLI.

**Interfaces** (`dreamnav/dream.py`, added):
```python
class StartWindows:
    def __init__(self, directories, subgoal, burn_in=5):
        """Flat per-step arrays over every episode of every directory (data.read_episodes order).
        numpy attributes (S = total logged steps):
          fed [S,44] float32 (observations; [41:44] = subgoal - position when subgoal), actions [S,4] float32,
          position [S,3] float64 (= episode positions[t]), waypoint [S,3] float64 (= goals[leg]), arc [S] float64,
          path_id [S] int64 (-1 when not subgoal), paths [P,Lmax,2] float64 (pad_paths; shape (0,1,2) when not subgoal),
          collision [S] bool, segment_end [S] int64 (flat index one past the step's segment end),
          episode [S] int64, step [S] int64, layout_id [S] int64,
          starts [W] int64 (flat indices s with s - segment_begin >= burn_in and s < segment_end)."""
    def to(self, device):
        """Returns a dict of torch tensors (same names) on device; numpy arrays stay on self."""

class DreamVecEnv(VecEnv):
    def __init__(self, model, windows, config, n_envs=1024, calibration=(1.0, 0.0), subgoal=True,
                 max_steps=100, seed=0, device="cpu", burn_in=5): ...
    # spaces: built once from a throw-away DreamNavEnv(config) (constructed, spaces copied, closed), so
    #   observation_space / action_space equal DreamNavEnv's exactly (obs Box with lidar [0, lidar_range] and
    #   rpy [-pi, pi] bounds, float32; action Box(-1, 1, (4,), float32)); passed to
    #   VecEnv.__init__(self, n_envs, observation_space, action_space).
    # raises ValueError("subgoal dreams need scenario challenge") as its first statement when
    #   subgoal and config.scenario != "challenge".
    # per-env state, torch tensors on device, public attributes (tests read them):
    #   fed [N,44] float32, p [N,3] float64, w [N,3] float64, arc [N] float64, path_id [N] int64,
    #   prev [N,4] float32, steps [N] int64, hidden [layers,N,H] float32, start [N] int64 (flat start index)
    def reset_to(self, env_ids, starts):  # -> np.ndarray [n_envs, 44] float32 (all envs' current obs)
    def reset(self):                       # random starts for all envs
    def step_async(self, actions): ...
    def step_wait(self):                   # -> obs [N,44] float32, rewards [N] float32, dones [N] bool, infos list[dict]
    def pop_counts(self):                  # -> dict steps, episodes, arrival, collision, implausible, truncated; then zeroes them
    # attributes: last_prediction [N,44] torch, last_risk [N] torch (the step's raw outputs, before any reset)
    # VecEnv plumbing: close() no-op; get_attr("render_mode") -> [None]*n; other get_attr -> [getattr(self, name)]*n;
    # set_attr -> setattr; env_method -> raise NotImplementedError; env_is_wrapped -> [False]*n; seed(s) reseeds, returns [s]*N

def dream_replay(model, windows, config, n_windows=2000, seed=0, calibration=(1.0, 0.0), subgoal=True,
                 device="cpu", starts=None):
    """D0: replay the logged actions of n windows (or the given flat starts) to each segment's end.
    Returns {"windows", "dream_steps", "logged_steps", "dream_crashes", "logged_crashes",
             "dream_crash_per_step", "logged_crash_per_step", "implausible", "arrivals"}."""
```
CLI (`dreamnav/cli.py`): subcommand `dream-replay` with:
- `environment_args(dream_replay)` (there is **no** global `--scenario`: cli.py:11–14 attaches it per
  subparser, and cli.py:138 builds `config` only when the parsed args have it; flags go **after** the
  subcommand);
- `--world PATH` (required);
- `--data DIR [DIR ...]` (required);
- `--windows 2000`, `--seed 0`, `--device cuda`, `--no-subgoal`, `--output FILE.json` (required).

It loads with `load_world_model(world, device)`, then `checkpoint_calibration(checkpoint)[:2]`, then
`StartWindows(data, subgoal=not args.no_subgoal)`. It writes the dict (plus `world`, `world_sha256`,
`windows_seconds` = the StartWindows build time, and `seconds`) with `save_json` and prints it. The
`EnvConfig` is the `config` that `_main` builds from the subparser's `--scenario`.

**Tests** — `tests/test_dream_env.py` (literal):
```python
"""Phase 12 T2: DreamVecEnv bookkeeping, zero-error reward replay, batching, termination and the SB3 contract."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import VecEnvWrapper

from dreamnav.config import EnvConfig
from dreamnav.data import read_episodes
from dreamnav.dream import DreamVecEnv, StartWindows, dream_replay
from dreamnav.env import DreamNavEnv
from dreamnav.model import GRUWorldModel

FIXTURE = Path(__file__).parent / "fixtures" / "dream" / "challenge" / "train"
CONFIG = EnvConfig(scenario="challenge")
QUIET = (0.0, -50.0)   # calibration a=0, b=-50: risk ~ 2e-22, never a collision


class ReplayModel(torch.nn.Module):
    """Zero-error world model: returns the logged next observation, re-expressed against the goal that was fed."""

    def __init__(self):
        super().__init__()
        episodes = read_episodes(FIXTURE)
        self.next_obs = torch.as_tensor(np.concatenate([ep["next_observations"] for ep in episodes]))
        self.move = torch.as_tensor(np.concatenate([np.diff(ep["positions"], axis=0) for ep in episodes]), dtype=torch.float32)
        self.hit = torch.as_tensor(np.concatenate([ep["collisions"] for ep in episodes]))
        self.rewards = np.concatenate([ep["rewards"] for ep in episodes])
        self.t = None

    def forward(self, observations, actions, hidden=None):
        n = observations.shape[0]
        return observations.clone(), torch.zeros(n, observations.shape[1]), torch.zeros(1, n, 128)

    def step(self, observation, action, hidden=None):
        # finished envs keep being stepped in the batch; clamp so their (ignored) index stays in range
        t = self.t.clamp(max=len(self.next_obs) - 1)
        prediction = self.next_obs[t].clone()
        prediction[:, 41:44] = observation[:, 41:44] - self.move[t]
        logits = torch.where(self.hit[t], torch.tensor(50.0), torch.tensor(-50.0))
        self.t = t + 1
        return prediction, logits, hidden


class JumpModel(ReplayModel):
    def step(self, observation, action, hidden=None):
        prediction, logits, hidden = super().step(observation, action, hidden)
        prediction[:, 41] += 1.0
        return prediction, logits, hidden


def first_start(windows, episode):
    return int(windows.starts[windows.episode[windows.starts] == episode][0])


@pytest.mark.parametrize("subgoal", [True, False])
@pytest.mark.parametrize("episode", [0, 1])
def test_zero_error_replay_reproduces_env_rewards_and_observations(subgoal, episode):
    windows = StartWindows([FIXTURE], subgoal=subgoal)
    model = ReplayModel()
    env = DreamVecEnv(model, windows, CONFIG, n_envs=1, subgoal=subgoal, max_steps=1000)
    s = first_start(windows, episode)
    model.t = torch.tensor([s])
    obs = env.reset_to([0], [s])
    np.testing.assert_array_equal(obs[0], windows.fed[s])
    t = s
    while True:
        obs, reward, done, info = env.step(windows.actions[t][None])
        assert abs(float(reward[0]) - model.rewards[t]) < 1e-4, t
        if done[0]:
            break
        np.testing.assert_allclose(obs[0], windows.fed[t + 1], rtol=0, atol=1e-4)
        t += 1
    assert t == windows.segment_end[s] - 1
    assert info[0]["dream_end"] == ("collision" if episode == 1 else "arrival")
    assert info[0]["terminal_observation"].shape == (44,) and "TimeLimit.truncated" not in info[0]


def test_windows_respect_segments_and_burn_in():
    windows = StartWindows([FIXTURE], subgoal=True)
    episodes = read_episodes(FIXTURE)
    assert len(windows.fed) == sum(len(ep["actions"]) for ep in episodes)
    for s in windows.starts:
        assert windows.episode[s - 5] == windows.episode[s] and s < windows.segment_end[s]
        assert windows.segment_end[s - 5] == windows.segment_end[s]
    ep1 = int(np.flatnonzero(windows.episode == 1)[0])
    assert not np.isin(np.arange(ep1, ep1 + 5), windows.starts).any()
    np.testing.assert_array_equal(windows.position[ep1], episodes[1]["positions"][0])
    assert (windows.arc[windows.path_id >= 0] >= 0).all() and len(windows.paths) == 3 + 3


def test_windows_reject_a_mismatched_layout(tmp_path):
    with np.load(FIXTURE / "episode-000000.npz") as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["layout_id"] = np.array(int(arrays["layout_id"]) + 1)
    np.savez_compressed(tmp_path / "episode-000000.npz", **arrays)
    with pytest.raises(ValueError, match="layout"):
        StartWindows([tmp_path], subgoal=True)


def test_windows_read_the_scenario_from_the_manifest_when_episodes_lack_it(tmp_path):
    # data/flights-challenge/train and data/flights-local/train episodes carry no "scenario" key
    for name in ("episode-000000.npz", "episode-000001.npz"):
        with np.load(FIXTURE / name) as archive:
            arrays = {key: archive[key] for key in archive.files if key != "scenario"}
        np.savez_compressed(tmp_path / name, **arrays)
    with pytest.raises(ValueError, match="scenario"):
        StartWindows([tmp_path], subgoal=True)
    (tmp_path / "manifest.json").write_text(json.dumps({"env_config": {"scenario": "challenge"}}))
    reference = StartWindows([FIXTURE], subgoal=True)
    windows = StartWindows([tmp_path], subgoal=True)
    np.testing.assert_array_equal(windows.fed, reference.fed)
    np.testing.assert_array_equal(windows.starts, reference.starts)
    (tmp_path / "manifest.json").write_text(json.dumps({"env_config": {"scenario": "sparse"}}))
    with pytest.raises(ValueError, match="challenge"):
        StartWindows([tmp_path], subgoal=True)


def test_spaces_equal_the_real_env_and_subgoal_needs_challenge():
    windows = StartWindows([FIXTURE], subgoal=True)
    env = DreamVecEnv(GRUWorldModel().eval(), windows, CONFIG, n_envs=2, calibration=QUIET)
    real = DreamNavEnv(CONFIG)
    try:
        assert env.observation_space == real.observation_space and env.action_space == real.action_space
        assert env.num_envs == 2 and len(env.reset_infos) == 2
    finally:
        real.close()
    with pytest.raises(ValueError, match="challenge"):
        DreamVecEnv(GRUWorldModel().eval(), windows, EnvConfig(scenario="sparse"), n_envs=1, subgoal=True)


def test_batched_step_equals_single_model_steps():
    torch.manual_seed(0)
    model = GRUWorldModel().eval()
    windows = StartWindows([FIXTURE], subgoal=False)
    env = DreamVecEnv(model, windows, CONFIG, n_envs=4, calibration=QUIET, subgoal=False)
    starts = windows.starts[[0, 3, len(windows.starts) // 2, -1]]
    env.reset_to([0, 1, 2, 3], starts)
    actions = np.random.default_rng(0).uniform(-1, 1, (4, 4)).astype(np.float32)
    env.step(actions)
    for i, s in enumerate(starts):
        burn = torch.as_tensor(windows.fed[s - 5:s])[None]
        acts = torch.as_tensor(windows.actions[s - 5:s])[None]
        with torch.no_grad():
            _, _, hidden = model(burn, acts)
            expected, _, _ = model.step(torch.as_tensor(windows.fed[s])[None], torch.as_tensor(actions[i])[None], hidden)
        np.testing.assert_allclose(env.last_prediction[i].cpu().numpy(), expected[0].numpy(), rtol=0, atol=1e-5)


def test_implausible_step_ends_with_minus_twenty():
    windows = StartWindows([FIXTURE], subgoal=True)
    model = JumpModel()
    env = DreamVecEnv(model, windows, CONFIG, n_envs=1, subgoal=True)
    s = first_start(windows, 0)
    model.t = torch.tensor([s])
    env.reset_to([0], [s])
    _, reward, done, info = env.step(windows.actions[s][None])
    assert done[0] and float(reward[0]) == -20.0
    assert info[0]["dream_end"] == "implausible" and "TimeLimit.truncated" not in info[0]
    assert np.isfinite(info[0]["terminal_observation"]).all()
    assert env.pop_counts() == {"steps": 1, "episodes": 1, "arrival": 0, "collision": 0, "implausible": 1, "truncated": 0}


CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))
STATE = ("fed", "p", "w", "arc", "path_id", "prev", "steps", "hidden", "start")


def state_of(env, i):
    return {name: (getattr(env, name)[:, i] if name == "hidden" else getattr(env, name)[i]).detach().cpu().clone()
            for name in STATE}


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_truncation_sets_the_flag_and_auto_resets(device):
    windows = StartWindows([FIXTURE], subgoal=True)
    far = [s for s in windows.starts if np.linalg.norm(windows.waypoint[s] - windows.position[s]) > 1.0]
    torch.manual_seed(0)
    model = GRUWorldModel().eval().to(device)
    env = DreamVecEnv(model, windows, CONFIG, n_envs=1, calibration=QUIET, subgoal=True, max_steps=3,
                      device=device)
    env.reset_to([0], [far[0]])
    zero = np.zeros((1, 4), dtype=np.float32)
    for _ in range(2):
        _, _, done, info = env.step(zero)
        assert not done[0] and info[0] == {}
    obs, _, done, info = env.step(zero)
    assert done[0] and info[0]["TimeLimit.truncated"] is True and info[0]["dream_end"] == "truncated"
    assert info[0]["terminal_observation"].shape == (44,)
    assert any(np.array_equal(obs[0], windows.fed[s]) for s in windows.starts)
    # the auto-reset state equals a fresh reset_to on the drawn start, field by field
    after = state_of(env, 0)
    fresh = DreamVecEnv(model, windows, CONFIG, n_envs=1, calibration=QUIET, subgoal=True, max_steps=3,
                        device=device)
    fresh.reset_to([0], [int(after["start"])])
    for name, value in state_of(fresh, 0).items():
        assert torch.equal(after[name], value), name
    np.testing.assert_array_equal(obs[0], windows.fed[int(after["start"])])
    # the restarted episode runs its own 3 steps: 2 not done, then truncated again
    for _ in range(2):
        _, _, done, info = env.step(zero)
        assert not done[0] and info[0] == {}
    _, _, done, info = env.step(zero)
    assert done[0] and info[0]["dream_end"] == "truncated"
    assert env.pop_counts() == {"steps": 6, "episodes": 2, "arrival": 0, "collision": 0, "implausible": 0, "truncated": 2}
    assert env.pop_counts()["steps"] == 0


def test_collision_draw_is_bernoulli_in_the_risk_and_seeded():
    windows = StartWindows([FIXTURE], subgoal=True)
    ends = []
    for _ in range(2):
        torch.manual_seed(0)
        env = DreamVecEnv(GRUWorldModel().eval(), windows, CONFIG, n_envs=4096, calibration=(0.0, 0.0),
                          subgoal=True, seed=3)
        env.reset()
        _, _, _, infos = env.step(np.zeros((4096, 4), dtype=np.float32))
        ends.append([info.get("dream_end") for info in infos])
    assert ends[0] == ends[1]
    drawn = [end for end in ends[0] if end != "implausible"]
    assert len(drawn) >= 2048
    assert abs(drawn.count("collision") / len(drawn) - 0.5) < 0.03


class Recorder(VecEnvWrapper):
    def __init__(self, venv):
        super().__init__(venv)
        self.rewards, self.infos = [], []

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.rewards.append(rewards.copy())
        self.infos.append([dict(item) for item in infos])
        return obs, rewards, dones, infos


@pytest.mark.parametrize("b, truncations", [(-50.0, True), (50.0, False)])
def test_ppo_bootstraps_truncation_but_not_collision(b, truncations):
    from stable_baselines3 import PPO
    windows = StartWindows([FIXTURE], subgoal=True)
    env = Recorder(DreamVecEnv(GRUWorldModel().eval(), windows, CONFIG, n_envs=2, calibration=(0.0, b),
                               subgoal=True, max_steps=3, seed=0))
    ppo = PPO("MlpPolicy", env, n_steps=4, batch_size=8, n_epochs=1, learning_rate=0.0, gamma=0.99, seed=0, device="cpu")
    ppo.learn(total_timesteps=8)
    buffer = ppo.rollout_buffer.rewards
    seen = 0
    for step in range(4):
        for i in range(2):
            expected = env.rewards[step][i]
            info = env.infos[step][i]
            if info.get("TimeLimit.truncated", False):
                seen += 1
                obs = ppo.policy.obs_to_tensor(info["terminal_observation"])[0]
                with torch.no_grad():
                    expected = expected + 0.99 * ppo.policy.predict_values(obs)[0].item()
            assert buffer[step, i] == pytest.approx(expected, abs=1e-5)
    assert (seen > 0) == truncations
    if not truncations:
        assert all(info["dream_end"] == "collision" for row in env.infos for info in row)


def test_dream_replay_with_a_zero_error_model_matches_the_log():
    windows = StartWindows([FIXTURE], subgoal=True)
    starts = np.array([first_start(windows, 0), first_start(windows, 1)])
    model = ReplayModel()
    model.t = torch.as_tensor(starts)
    result = dream_replay(model, windows, CONFIG, subgoal=True, starts=starts)
    assert result["windows"] == 2 and result["dream_steps"] == result["logged_steps"]
    assert result["dream_crashes"] == result["logged_crashes"] == 1
    assert result["arrivals"] == 1 and result["implausible"] == 0
    assert result["dream_crash_per_step"] == pytest.approx(result["logged_crash_per_step"])
```
(The `len(windows.paths) == 3 + 3` assertion holds because each fixture episode contributes its layout's 3
leg paths. If the generator's challenge layouts ever have a different leg count, Claude fixes the constant
before the red run and records it.)

**Implementation notes** (all binding):
- **StartWindows construction.**
  - `episodes = []`; for each directory, `episodes += data.read_episodes(d)`.
  - For each episode: `T = len(actions)`. `leg[t] = cumulative goal_changed before t` (as `leg_of` in T1).
  - `data.segments(ep)` gives (b, e) segments.
  - **Scenario of an episode:** `str(ep["scenario"])` when the key exists; otherwise
    `json.loads((d / "manifest.json").read_text())["env_config"]["scenario"]` of its directory `d`; if neither
    exists, `ValueError("no scenario for episode ... (no key, no manifest.json)")`. (Verified at plan rev 2:
    `data/flights-challenge/train` and `data/flights-local/train` episodes have no `scenario` key; their
    `manifest.json` has `env_config.scenario` = challenge / sparse. The `mpc-train-*` episodes have the key.)
  - When `subgoal`:
    - scenario `== "challenge"`, else `ValueError("subgoal windows need challenge episodes")`;
    - `layout = challenge_layout(int(ep["layout_id"]))`;
    - `np.allclose(layout["goals"], ep["goals"])`, else `ValueError("layout mismatch for episode ...")`;
    - append the layout's `paths` to the global list, so `path_id = first_index + leg`;
    - for each segment, `arc = 0.0` at b; for t in b..e−1,
      `point, arc = route_subgoals.subgoal(paths[leg], ep["goals"][leg], ep["positions"][t], arc)`,
      `fed[t] = observations[t].copy()`, `fed[t][41:44] = point - positions[t]`, `arc_arr[t] = arc` (the
      **post**-projection arc, which is what `RouteSubgoalController` carries into the next step).
  - When not subgoal: `fed = observations`, `arc = 0`, `path_id = -1`.
  - `position[t] = positions[t]`, `waypoint[t] = goals[leg[t]]`.
  - **Starts:** a flat index s is a start iff s − b ≥ burn_in and s < e for its segment.
  - The burn-in for start s uses `fed[s-5:s]` and `actions[s-5:s]`, and the previous action is
    `actions[s-1]`.
- **Initial state at start s:**
  - `fed = fed[s]`, `p = position[s]`, `w = waypoint[s]`;
  - `arc = arc[s]`: `fed[s]` is stored, not recomputed, and `arc[s]` is the post-projection arc it was built
    with, i.e. the arc `RouteSubgoalController` carries into step s+1.
  - `prev = actions[s-1]`, `steps = 0`.
  - `hidden[:, i] = model(fed[s-5:s][None], actions[s-5:s][None])[2]` (batched over the reset ids, under
    `torch.inference_mode()`).
  - Allocate `hidden` lazily, with the shape the burn-in returns.
- **step_wait**, in this order and batched over all N (float64 for p, w, arc and reward; float32 for
  observations):
  1. `a = actions.clamp(-1, 1)`.
  2. `pred, logit, h = model.step(fed, a, h)` (inference mode).
  3. `risk = collision_probability(logit, ca, cb)`.
  4. `plausible = plausible_step(pred, fed, risk, config)`.
  5. `collide = plausible & (torch.rand(N, generator=g) < risk)`.
  6. `goal_fed = p + fed[:,41:44]`.
  7. `p_next = goal_fed - pred[:,41:44]`.
  8. `before = (w-p).norm`, `after = (w-p_next).norm`.
  9. `reached = plausible & ~collide & (after < config.goal_radius)`.
  10. `reward = dream_reward(before, after, nan_to_num(pred)[:, :32].min, a, prev, collide, reached, config)`.
  11. `reward = where(plausible, reward, -config.collision_weight)`.
  12. `steps += 1`.
  13. `terminated = ~plausible | collide | reached`.
  14. `truncated = ~terminated & (steps >= max_steps)`.
  15. `next_fed = nan_to_num(pred)`. If subgoal:
      `point, arc = batched_subgoal(paths[path_id], w, nan_to_num(p_next), arc)` and
      `next_fed[:,41:44] = point - nan_to_num(p_next)`.
  16. Store `last_prediction = pred` and `last_risk = risk`.
  17. Update `fed, p, prev = next_fed, p_next, a`.
  18. **Done envs:**
      - `infos[i] = {"terminal_observation": next_fed[i] as numpy float32, "dream_end": one of "implausible" | "collision" | "arrival" | "truncated"}`
        (precedence in that order);
      - add `"TimeLimit.truncated": True` only when truncated;
      - then auto-reset them to random starts (`torch.randint` on a CPU generator seeded with `seed`), with
        their returned obs replaced by the reset obs. The auto-reset calls `reset_to(done_ids, drawn_starts)`
        itself, so every state field (`fed, p, w, arc, path_id, prev, steps, hidden, start`) is set exactly
        as a fresh `reset_to` would set it.
      - The collision draw generator `g` is a separate `torch.Generator(device)` seeded with `seed + 1`.
  19. **Counters:** `steps += N`, `episodes += done.sum()`, and one counter per end reason.
- The 0.3 radius comes from `config.goal_radius`, and −20 from `config.collision_weight`. No new literals.
- **dream_replay.**
  - Pick `starts = rng.choice(windows.starts, n_windows, replace=False)` (`np.random.default_rng(seed)`)
    unless `starts` is given.
  - Build `DreamVecEnv(n_envs=len(starts), max_steps=10**9, ...)` and `reset_to(range(n), starts)`.
  - At replay step k, env i gets `windows.actions[starts[i]+k]` while it is alive and
    `starts[i]+k < segment_end`; otherwise zeros (ignored).
  - Env i stops counting at its first done, or once it reaches its segment end.
  - **Logged side:** `logged_steps += segment_end − s`, `logged_crashes += windows.collision[segment_end−1]`.
  - **Dream side:** `dream_steps +=` steps until done or segment end. Crashes, implausibles and arrivals
    are counted from the done reasons.
  - Per-step rates = crashes / steps.

**Acceptance.**
- The 16 tests above are red, then green (without CUDA: 15 passed, 1 skipped).
- Ruff is clean on `dreamnav/dream.py`, `tests/test_dream_env.py` (new) and `dreamnav/cli.py` (≤ 4).
- The full suite is green.
- **Live smoke 1 (§7.1)**, Claude, WSL, after the commit is staged:
  `$PY -m dreamnav dream-replay --scenario challenge --world $GRU --data $DC --windows 200 --seed 1 --device cuda --output ~/p12-smoke/d0-200.json`.
  - It must print both crash-per-step rates, finite, with `dream_steps > 0` and `logged_steps > 0`.
  - Record the numbers in Status, and `windows_seconds` (the StartWindows build time over `$DC`: one Python
    `subgoal` per logged step plus one `challenge_layout` A* per episode). It is charged to P-wm/B-wm as
    setup; if it exceeds 120 s, state it next to P2 in results.md (see also the setup-excluded crossing in
    `score12.py`).
  - Known-bad: the same command with `--scenario sparse` must fail with the "challenge" ValueError.
  - Seed 1, not 0, so D0's seed-0 draw is untouched.

**Mutants.**
1. `arc = arc[s] + 0.5` at reset (projection clamped forward). Killed by the subgoal=True zero-error replay.
2. Omit `"TimeLimit.truncated"`. Killed by the truncation test and the PPO test.
3. Set `TimeLimit.truncated` on every done. Killed by the PPO test with b=+50 and by the implausible test.
4. `p_next = w - pred[:,41:44]`. Killed by the subgoal=True zero-error replay.
5. `collide = plausible & (risk > 0.5)` (threshold instead of a draw). Killed by the Bernoulli test (0
   collisions at risk 0.5).
6. Auto-reset does not zero `steps` (or keeps the old `prev`). Killed by the field-by-field auto-reset check.
7. Ignore the manifest (read only the key). Killed by the manifest test.

**Resume.**
- If `dream.py` has `DreamVecEnv`, review it.
- If the smoke json exists, record it and go on.

**Commit.** `Phase 12 T2: DreamVecEnv with imagined position, subgoal tracking, SB3 contract and D0 replay`

---

## T3 — goal-progress metric gp (test Claude, code Qwen)

**Goal.** A repo port of the decision's `gp` (reference `S12/metric_compute.py`, field `d`), validated on
known-good and known-bad trajectories, and computed for a flight directory without changing `evaluate()`.

**Interfaces** (new `dreamnav/goal_progress.py`):
```python
RADIUS = 0.3
def goal_progress(start, goals, trajectory, radius=RADIUS):   # -> float in [0, 1]
def course(env, layout_id):                                    # -> (start [3] float64, goals [n,3] float64) via env.reset(seed=layout_id)
def flight_gp(directory):
    """Reads directory/summary.json (env_config), episodes.csv, trajectories.npz; key f"{controller}_{i}" with i
    counting rows per controller in file order. Writes directory/goal_progress.json:
    {controller: {"mean_gp": float, "episodes": int, "gp": [..], "layout_ids": [..]}} and returns it."""
```
CLI: `goal-progress DIR [DIR ...]` calls `flight_gp` on each and prints one line per controller,
`DIR controller mean_gp episodes`.

**Tests** — `tests/test_goal_progress.py` (literal):
```python
"""Phase 12 T3: gp, validated on known-good and known-bad trajectories (decision 2026-12-03)."""
import csv
import json
from dataclasses import asdict

import numpy as np
import pytest

from dreamnav.config import EnvConfig
from dreamnav.goal_progress import flight_gp, goal_progress

START = np.array([0.0, 0.0, 1.0])
GOALS = np.array([[2.0, 0.0, 1.0], [2.0, 3.0, 1.0], [-1.0, 3.0, 1.0]])
TOTAL = 2.0 + 3.0 + 3.0


def line(a, b, n=20):
    return np.linspace(a, b, n)


def test_hover_scores_zero():
    assert goal_progress(START, GOALS, np.repeat(START[None], 50, axis=0)) == 0.0


def test_full_success_scores_one():
    path = np.concatenate([line(START, GOALS[0]), line(GOALS[0], GOALS[1]), line(GOALS[1], GOALS[2])])
    assert goal_progress(START, GOALS, path) == pytest.approx(1.0, abs=1e-12)


def test_mid_leg_crash_counts_finished_legs_in_full_plus_the_fraction():
    half = GOALS[0] + 0.5 * (GOALS[1] - GOALS[0])
    path = np.array([START, GOALS[0], half])  # switches exactly at GOALS[0]; leg 1 starts 3.0 from its goal
    assert goal_progress(START, GOALS, path) == pytest.approx((2.0 + 1.5) / TOTAL, abs=1e-12)


def test_moving_away_never_scores_negative_and_nan_rows_are_dropped():
    away = line(START, START - [2.0, 0.0, 0.0])
    assert goal_progress(START, GOALS, away) == 0.0
    path = line(START, START + [1.0, 0.0, 0.0])
    path[5] = np.nan
    assert goal_progress(START, GOALS, path) == pytest.approx(1.0 / TOTAL, abs=1e-12)


def test_one_goal_per_point_and_the_radius_is_strict():
    near = GOALS[0] - [0.3, 0.0, 0.0]
    assert goal_progress(START, GOALS, np.array([START, near])) == pytest.approx(1.7 / TOTAL, abs=1e-12)
    inside = GOALS[0] - [0.29, 0.0, 0.0]
    assert goal_progress(START, GOALS, np.array([START, inside])) == pytest.approx(2.0 / TOTAL, abs=1e-12)
    # dyadic case: the point is exactly 0.5 from the goal in floating point, so "<=" and "<" disagree
    edge = GOALS[0] - [0.5, 0.0, 0.0]
    assert goal_progress(START, GOALS, np.array([START, edge]), radius=0.5) == pytest.approx(1.5 / TOTAL, abs=1e-12)


def test_a_point_inside_two_goal_radii_switches_only_once():
    goals = np.array([[2.0, 0.0, 1.0], [2.1, 0.0, 1.0], [4.0, 0.0, 1.0]])
    # if: leg 0 done (2.0), leg 1 measured from goals[0]: d0 = 0.1, closest 0.1 -> 0; total 2.0 + 0.1 + 1.9
    assert goal_progress(START, goals, np.array([START, goals[0]])) == pytest.approx(2.0 / 4.0, abs=1e-12)


def test_flight_gp_reads_a_flight_directory(tmp_path):
    config = EnvConfig(scenario="challenge")
    from dreamnav.env import DreamNavEnv
    env = DreamNavEnv(config)
    try:
        env.reset(seed=900_500)
        start = env.start.copy()
    finally:
        env.close()
    (tmp_path / "summary.json").write_text(json.dumps({"env_config": asdict(config)}))
    with (tmp_path / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["controller", "layout_id"])
        writer.writeheader()
        writer.writerows([{"controller": "hover", "layout_id": 900_500}, {"controller": "hover", "layout_id": 900_500}])
    np.savez_compressed(tmp_path / "trajectories.npz", hover_0=np.repeat(start[None], 3, axis=0),
                        hover_1=np.repeat(start[None], 4, axis=0))
    result = flight_gp(tmp_path)
    assert result == {"hover": {"mean_gp": 0.0, "episodes": 2, "gp": [0.0, 0.0], "layout_ids": [900_500, 900_500]}}
    assert json.loads((tmp_path / "goal_progress.json").read_text()) == result
```

**Implementation notes.** Port `metric_compute.episode`'s `d` path exactly:
- `pts = trajectory[np.isfinite(trajectory).all(axis=1)]`.
- Replay switching:
  `gi, starts = 0, [0]; for k, p in enumerate(pts): if gi < n and norm(goals[gi] - p) < radius: gi += 1; starts.append(k)`.
- `done = min(gi, n)`, `legstart = [start] + goals[:-1]`, `init = [norm(goals[k] - legstart[k])]`,
  `rd = sum(init[:done])`.
- If `done < n`:
  `seg = pts[starts[done]:]`, `d0 = norm(goals[done] - seg[0])`,
  `rd += max(0, d0 - min norm(goals[done] - seg)) * init[done] / max(d0, 1e-9)`.
- Return `rd / sum(init)`.
- In the 1.7 test the leg-1 progress is measured from `pts[starts[0]]`, which is START: d0 = 2.0, closest
  0.3, giving (2.0 − 0.3)·2.0/2.0 = 1.7.
- `flight_gp`: one `DreamNavEnv(EnvConfig(**summary["env_config"]))`, closed in `finally`, with `course()`
  per distinct layout id (cached).

**Acceptance.**
- 7 tests red → green.
- Ruff is clean (`dreamnav/goal_progress.py`, the test file; `dreamnav/cli.py` ≤ 4).
- The suite is green.
- **Port check (Claude, WSL, unparked):** `S12/t3_port.py` runs `goal_progress` on `runs/phase05/PPO` and
  `runs/phase05/A` and compares every episode to `S12/metric_episodes.csv` (`d` per `(flight, controller, layout_id)`
  row).
  - Max abs difference ≤ 1e-9; means 0.2328 and 0.4499 to 4 d.p.
  - Known-bad: the same script with `radius=0.31` must report a difference > 1e-9 on at least one episode.
    This validates the checker.

**Mutants.**
1. `<=` radius.
2. Allow several goals per point (`while` instead of `if`).
3. Drop the `max(0, …)`.

**Resume.** If `goal_progress.py` exists, run the port check.

**Commit.** `Phase 12 T3: goal-progress metric gp and goal-progress CLI`

---

## T4 — subgoal wrapper, subgoal/policy controllers, policy module (test Claude, code Qwen)

**Goal.**
- `SubgoalObservation` reproduces `RouteSubgoalController`'s substitution step by step.
- `ppo+subgoal`, `policy` and `policy+subgoal` fly through `evaluate()` and the CLI.
- Arm B and plain `ppo` are unchanged (goldens).

**Interfaces.**
- `dreamnav/route_subgoals.py` (added; existing symbols untouched):
  ```python
  class SubgoalTracker:
      def __init__(self, lookahead=LOOKAHEAD): ...   # leg None, arc 0.0
      def reset(self): ...
      def substitute(self, obs, path, waypoint, leg, position):
          """Resets arc when leg changes; point, arc = subgoal(path, waypoint, position, arc);
          returns (copy of obs with [41:44] = point - position, point)."""
  class SubgoalObservation(gym.Wrapper):   # challenge only (ValueError otherwise)
      # reset/step return obs substituted from info["waypoints_reached"], info["position"], env.unwrapped.paths/goals;
      # when waypoints_reached >= len(paths) the obs is returned unchanged.
  class SubgoalPolicyController(Controller):  # names "ppo+subgoal", "policy+subgoal"; uses_route = True; privileged = PRIVILEGED
      # set_context(env, info) stores leg, path, waypoint, position; act(obs) substitutes then calls Controller.act
  ```
- `dreamnav/policy.py` (new):
  ```python
  class PolicyMLP(nn.Module):        # self.net = Sequential(Linear(44,256)-Tanh-Linear(256,256)-Tanh-Linear(256,4)-Tanh)
  class CriticMLP(nn.Module):        # self.net = Sequential(Linear(44,256)-Tanh-Linear(256,128)-Tanh-Linear(128,1));
                                     # forward -> self.net(x).squeeze(-1), shape [N] (T8 scales net[-1])
  def save_policy(path, policy, mean, std, clip=10.0): ...   # torch.save({"policy": state_dict, "mean", "std", "clip"})
  def load_policy(path, device="cpu"): ...                     # -> (PolicyMLP in eval mode, mean tensor, std tensor, clip float)
  def normalize(obs, mean, std, clip=10.0): ...                # ((obs - mean) / std).clamp(-clip, clip)
  ```
- `dreamnav/evaluate.py`:
  - **Controller.**
    - `"ppo+subgoal"` loads exactly like `"ppo"`.
    - `"policy"` / `"policy+subgoal"` load `training.json` (`validate_config`, `train_transitions`), then
      `self.policy, self.mean, self.std, self.clip = load_policy(checkpoint)` (these four attribute names
      are binding: the T4 tests wrap `self.policy` to record its input).
    - Any name ending `+subgoal` with `not self.uses_route` and not `"mpc+subgoal"` raises
      `ValueError("... is built by dreamnav.route_subgoals.SubgoalPolicyController")`.
    - `act`:
      - `"ppo"`/`"ppo+subgoal"` use the existing ppo path;
      - `"policy"`/`"policy+subgoal"` return
        `self.policy(normalize(torch.as_tensor(obs[None]), self.mean, self.std, self.clip))[0].numpy().astype(np.float32)`
        under `torch.no_grad()`, looking `self.policy` up at call time (no bound-method caching).
    - `SubgoalPolicyController.act(obs)` passes the **substituted** obs to `Controller.act`; it never calls the
      policy on the raw obs.
  - **evaluate(..., policy=None)** (new last keyword). In the non-MPC branch:
    - `"ppo+subgoal"`/`"policy+subgoal"` → `SubgoalPolicyController(name, config, ppo if name starts with "ppo" else policy, mpc_config, seed)`
      and `privileged = list(controller.privileged)`;
    - `"policy"` → `Controller(name, config, policy, mpc_config, seed)`;
    - otherwise unchanged.
  - **run_episode label dict:** add `"ppo+subgoal": "PPO policy + route subgoals"`, `"policy": "BPTT policy"`,
    `"policy+subgoal": "BPTT policy + route subgoals"`.
- `dreamnav/cli.py`: `evaluate --controllers` choices gain the three names; add `--policy PATH`, passed as
  `policy=args.policy`.

**Tests** — `tests/test_subgoal_policy.py` (literal; `LAYOUT` is the T1 pilot layout id, pinned before the
red run):
```python
"""Phase 12 T4: SubgoalObservation equals RouteSubgoalController; new controllers fly."""
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.data import PathPilot
from dreamnav.env import DreamNavEnv
from dreamnav.evaluate import Controller, evaluate
from dreamnav.model import GRUWorldModel
from dreamnav.policy import PolicyMLP, load_policy, normalize, save_policy
from dreamnav.route_subgoals import (
    RouteSubgoalController,
    SubgoalObservation,
    SubgoalPolicyController,
)

LAYOUT = 900_501  # T1 fixture pilot layout: PathPilot crosses at least one leg on it
SMALL = {"horizon": 2, "candidates": 4, "elites": 2, "iterations": 1}
MEAN, STD = torch.arange(44.0) * 0.01, torch.full((44,), 2.0)  # non-trivial, so normalisation is observable


def world_file(tmp_path):
    path = tmp_path / "world.pt"
    torch.save({"model": GRUWorldModel().state_dict(), "env_config": asdict(EnvConfig()), "train_transitions": 0}, path)
    return path


def test_subgoal_observation_equals_route_controller_step_by_step(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=400)
    controller = RouteSubgoalController("mpc+subgoal", config, world_file(tmp_path), MPCConfig(**SMALL), 0)
    controller.planner.act = lambda obs: np.zeros(4, dtype=np.float32)
    # the fly-time path: SubgoalPolicyController must feed the policy the same substituted obs, normalised
    flier = SubgoalPolicyController("policy+subgoal", config, policy_dir(tmp_path / "pol", config), MPCConfig(**SMALL), 0)
    seen, inner = [], flier.policy
    flier.policy = lambda x: (seen.append(x.detach().clone()), inner(x))[1]
    env, wrapped = DreamNavEnv(config), SubgoalObservation(DreamNavEnv(config))
    try:
        obs, info = env.reset(seed=LAYOUT)
        wobs, winfo = wrapped.reset(seed=LAYOUT)
        controller.reset()
        flier.reset()
        pilot = PathPilot(env)
        legs, differ = set(), 0
        for _ in range(400):
            np.testing.assert_array_equal(winfo["position"], info["position"])
            controller.set_context(env, info)
            controller.act(obs)
            np.testing.assert_array_equal(wobs, controller.substituted)
            flier.set_context(env, info)
            flier.act(obs)
            assert torch.equal(seen[-1], normalize(torch.as_tensor(wobs[None]), MEAN, STD, 10.0))
            differ += int(not np.allclose(controller.current_subgoal, env.goals[info["waypoints_reached"]]))
            legs.add(int(info["waypoints_reached"]))
            action = pilot.action(obs)
            obs, _, terminated, truncated, info = env.step(action)
            wobs, _, _, _, winfo = wrapped.step(action)
            if terminated or truncated:
                break
        assert len(legs) >= 2 and differ >= 20 and len(seen) >= 20
    finally:
        env.close()
        wrapped.close()
        controller.close()
        flier.close()


def test_subgoal_observation_refuses_non_challenge():
    env = DreamNavEnv(EnvConfig(scenario="sparse"))
    try:
        with pytest.raises(ValueError, match="challenge"):
            SubgoalObservation(env)
    finally:
        env.close()


def ppo_dir(tmp_path, config):
    tmp_path.mkdir(parents=True, exist_ok=True)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    venv = VecNormalize(DummyVecEnv([lambda: DreamNavEnv(config)]), training=False, norm_reward=False)
    PPO("MlpPolicy", venv, n_steps=8, batch_size=8, seed=0, device="cpu").save(tmp_path / "ppo")
    venv.save(tmp_path / "vecnormalize.pkl")
    venv.close()
    (tmp_path / "training.json").write_text(json.dumps({"env_config": asdict(config), "train_transitions": 0}))
    return tmp_path / "ppo.zip"


def policy_dir(tmp_path, config):
    tmp_path.mkdir(parents=True, exist_ok=True)
    save_policy(tmp_path / "policy.pt", PolicyMLP(), MEAN, STD)
    (tmp_path / "training.json").write_text(json.dumps({"env_config": asdict(config), "train_transitions": 7}))
    return tmp_path / "policy.pt"


def test_plain_controller_refuses_subgoal_policy_names(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=3)
    with pytest.raises(ValueError, match="SubgoalPolicyController"):
        Controller("ppo+subgoal", config, ppo_dir(tmp_path, config))


def test_policy_round_trip(tmp_path):
    policy = PolicyMLP()
    save_policy(tmp_path / "p.pt", policy, torch.arange(44.0), torch.full((44,), 2.0))
    loaded, mean, std, clip = load_policy(tmp_path / "p.pt")
    x = torch.randn(3, 44)
    assert torch.equal(loaded(x), policy(x)) and torch.equal(mean, torch.arange(44.0)) and clip == 10.0
    assert torch.equal(std, torch.full((44,), 2.0)) and not loaded.training
    assert loaded(x).abs().max() <= 1.0
    assert torch.equal(normalize(x * 100, mean, std), ((x * 100 - mean) / std).clamp(-10, 10))


def test_policy_controller_acts_on_the_normalised_obs(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=3)
    controller = Controller("policy", config, policy_dir(tmp_path, config))
    obs = np.linspace(-30, 30, 44).astype(np.float32)
    with torch.no_grad():
        expected = controller.policy(((torch.as_tensor(obs[None]) - MEAN) / STD).clamp(-10, 10))[0].numpy()
    action = controller.act(obs)
    assert action.dtype == np.float32 and action.shape == (4,)
    np.testing.assert_array_equal(action, expected)
    controller.close()


@pytest.mark.parametrize("name", ["ppo+subgoal", "policy", "policy+subgoal"])
def test_new_controllers_fly_one_episode(tmp_path, name):
    config = EnvConfig(scenario="challenge", max_steps=3)
    ppo = ppo_dir(tmp_path / "ppo", config) if name.startswith("ppo") else None
    policy = policy_dir(tmp_path / "pol", config) if name.startswith("policy") else None
    result = evaluate(config, tmp_path / "out", [name], ppo=ppo, policy=policy, episodes=1, split="train",
                      layout_offset=900_500)
    assert result["controllers"][name]["episodes"] == 1
    assert result["privileged"] == (["map A* path", "true position"] if name.endswith("+subgoal") else None)
    if name == "policy":
        assert result["controllers"][name]["training_transitions"] == 7
```

**Implementation notes.**
- `SubgoalTracker.substitute` must mirror `RouteSubgoalController` exactly:
  - leg-change reset;
  - `subgoal(path, np.asarray(waypoint, dtype=np.float64), np.asarray(position, dtype=np.float64), self.arc)`;
  - a float32 copy of obs with `[41:44] = point - position`.
- `RouteSubgoalController` itself is **not** refactored (golden protection).
- `SubgoalObservation.__init__` checks `env.unwrapped.config.scenario == "challenge"` and keeps the
  `observation_space`.
- `SubgoalPolicyController.update` passes `self.substituted` like `RouteSubgoalController.update` (no
  planner, so it is harmless).
- `SubgoalPolicyController.reset` also calls `tracker.reset()`.
- Keep the `from .evaluate import Controller` import direction. `evaluate` imports `route_subgoals` lazily
  inside the branch, as it already does for `mpc+subgoal`.

**Acceptance.**
- 8 tests red → green.
- Ruff is clean: new files (`dreamnav/policy.py`, the test file) pass; `cli.py` ≤ 4, `evaluate.py` ≤ 3,
  `route_subgoals.py` 0.
- The suite is green.
- **Goldens:** `bash S12/t0_goldens.sh ~/p12-smoke/t4` (a new OUT; the T0 goldens are never overwritten).
  `golden_same.py` exits 0 for `~/dreamnav-golden/p12/gru-B` vs `~/p12-smoke/t4/gru-B` and for the `ppo` pair.
- **Live smoke (Claude):** `SMOKE` 5-episode `ppo+subgoal` flight with `runs/ppo-challenge/ppo.zip` at val
  offset 950000.
  - It must produce a 5-row `episodes.csv` and `summary.json["privileged"] == ["map A* path","true position"]`.
  - That policy was not trained with subgoals, so only plumbing is checked.

**Mutants.**
1. No arc reset on leg change in `SubgoalTracker`.
2. The wrapper uses `env.goals[leg]` as the subgoal (no path).
3. `privileged` is not set for `policy+subgoal`.
4. `SubgoalPolicyController.act` calls `Controller.act(obs)` with the raw obs. Killed by the recorded-input
   assertion.
5. `act` skips `normalize` (or divides by `std` without subtracting `mean`). Killed by the normalised-obs test.

**Resume.** If the files exist, run the goldens and the smoke.

**Commit.** `Phase 12 T4: SubgoalObservation, ppo+subgoal and policy controllers`

---

## T5 — training harness `speed.py` (test Claude, code Qwen)

**Goal.**
- One harness that trains P-sim (16 `SubprocVecEnv` PyBullet workers) or P-wm (`DreamVecEnv`) with the
  spec §3.1 PPO settings and frozen real-data normalisation.
- It saves timed checkpoint directories loadable by `Controller("ppo"/"ppo+subgoal")`.
- It logs the env/update split and load.

`train_ppo` is **not** modified (its local `TrainingLayouts` is not picklable for `SubprocVecEnv`; the
deviation from the spec wording is recorded).

**Interfaces** (new `dreamnav/speed.py`):
```python
GRID_MINUTES = (1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 120)

class TrainingLayouts(DreamNavEnv):                    # module-level copy of train_ppo's local class
    def __init__(self, config, seed, index): ...       # layout_rng = default_rng(seed * 1000 + index)
def make_sim_env(config, seed, index, subgoal):        # TrainingLayouts, wrapped in SubgoalObservation when subgoal
def frozen_vecnormalize(venv, mean, std, clip=10.0):   # VecNormalize(training=False, norm_reward=False), stats set so
                                                       # normalize_obs(x) == clip((x - mean) / std, -clip, clip)
class CheckpointClock:
    def __init__(self, started, grid_minutes=GRID_MINUTES, every=None, clock=time.perf_counter): ...
    def elapsed(self): ...                             # clock() - started - paused
    def due(self, transitions): ...                    # -> list of labels "ckpt-tMMM" then "ckpt-nNNNNNNN"
    def paused_block(self): ...                        # contextmanager; time inside is added to paused
class TimedCheckpoints(BaseCallback):
    def __init__(self, clock, save, budget_seconds=None, on_rollout_end=None): ...
        # save(label) -> None; _on_step returns False once elapsed >= budget.
        # public floats rollout_seconds, update_seconds (un-paused clock); on_rollout_end(self) is called at
        # the end of each _on_rollout_end, after rollout_seconds is updated (train_speed writes rollouts.csv there)
def load_info():                                       # {"nproc", "torch_threads", "loadavg", "train_processes"}
def train_speed(arm, config, output, world, data=(), seed=0, subgoal=True, budget_seconds=None,
                budget_transitions=None, n_envs=None, n_steps=None, batch_size=512, n_epochs=10,
                device="cuda", grid_minutes=GRID_MINUTES, every=None, threads=8, dream_steps=100,
                started=None):                         # -> final training.json dict
```
CLI: subcommand `train-speed` with:
- `environment_args(speed_parser)` (the subparser object; per-subparser `--scenario`/`--waypoints`/`--max-steps`; flags go after
  the subcommand);
- `--arm {p-sim,p-wm}` (required);
- `--world PATH` (required; P-sim uses it for the normalisation stats only);
- `--data DIR...`;
- `--seed`, `--output` (required), `--no-subgoal`;
- `--budget-seconds`, `--budget-transitions`;
- `--n-envs`, `--n-steps`, `--device cuda`;
- `--every`, `--grid MIN...` (default GRID_MINUTES).

`started = time.perf_counter()` is taken at the top of `main()` for this subcommand, so interpreter and
dataset setup is charged.

**Tests** — `tests/test_speed.py` (literal):
```python
"""Phase 12 T5: frozen normalisation, checkpoint clock, timed checkpoint directories that fly."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv
from dreamnav.evaluate import Controller, evaluate
from dreamnav.model import GRUWorldModel
from dreamnav.speed import (
    CheckpointClock,
    TimedCheckpoints,
    frozen_vecnormalize,
    train_speed,
)

FIXTURE = Path(__file__).parent / "fixtures" / "dream" / "challenge" / "train"


def test_frozen_vecnormalize_is_the_fixed_affine_map_and_never_updates(tmp_path):
    mean = np.linspace(-1, 1, 44).astype(np.float32)
    std = np.linspace(1e-3, 3, 44).astype(np.float32)  # small std makes the 1e-8 epsilon correction visible
    venv = frozen_vecnormalize(DummyVecEnv([lambda: DreamNavEnv(EnvConfig())]), mean, std)
    x = (mean + std * np.random.default_rng(0).normal(0, 3, (7, 44))).astype(np.float32)
    expected = np.clip((x.astype(np.float64) - mean) / std.astype(np.float64), -10, 10)
    np.testing.assert_allclose(venv.normalize_obs(x), expected, rtol=0, atol=1e-6)
    venv.reset()
    venv.step(np.zeros((1, 4), dtype=np.float32))
    np.testing.assert_allclose(venv.normalize_obs(x), expected, rtol=0, atol=1e-6)
    venv.save(tmp_path / "v.pkl")
    loaded = VecNormalize.load(tmp_path / "v.pkl", DummyVecEnv([lambda: DreamNavEnv(EnvConfig())]))
    assert loaded.training is False and loaded.norm_reward is False
    np.testing.assert_allclose(loaded.normalize_obs(x), venv.normalize_obs(x), rtol=0, atol=0)
    venv.close()
    loaded.close()


def test_checkpoint_clock_grid_pause_and_every():
    now = [100.0]
    clock = CheckpointClock(started=70.0, grid_minutes=(1, 2, 3), every=1000, clock=lambda: now[0])
    assert clock.due(500) == []
    now[0] = 130.0
    assert clock.due(999) == ["ckpt-t001"]
    with clock.paused_block():
        now[0] += 500.0
    assert clock.elapsed() == pytest.approx(60.0)
    now[0] += 125.0
    assert clock.due(2500) == ["ckpt-t002", "ckpt-t003", "ckpt-n0001000", "ckpt-n0002000"]
    assert clock.due(2600) == []


def world_file(tmp_path):
    torch.manual_seed(0)
    model = GRUWorldModel(mean=np.zeros(44), std=np.ones(44))
    path = tmp_path / "world.pt"
    torch.save({"model": model.state_dict(), "env_config": {}, "train_transitions": 0,
                "collision_a": 0.0, "collision_b": -50.0}, path)
    return path


def test_p_wm_writes_checkpoint_directories_that_fly(tmp_path):
    config = EnvConfig(scenario="challenge")
    final = train_speed("p-wm", config, tmp_path / "run", world_file(tmp_path), data=[FIXTURE], seed=0,
                        subgoal=True, budget_transitions=64, n_envs=4, n_steps=8, batch_size=16, n_epochs=1,
                        device="cpu", grid_minutes=(0,), every=32, threads=1, dream_steps=5)
    names = sorted(p.name for p in (tmp_path / "run").iterdir() if p.is_dir())
    assert names == ["ckpt-final", "ckpt-n0000032", "ckpt-n0000064", "ckpt-t000"]
    for name in names:
        directory = tmp_path / "run" / name
        assert {p.name for p in directory.iterdir()} >= {"ppo.zip", "vecnormalize.pkl", "training.json"}
        meta = json.loads((directory / "training.json").read_text())
        for key in ("env_config", "task", "arm", "seed", "wall_seconds", "sim_transitions", "imagined_transitions",
                    "train_transitions", "rollout_seconds", "update_seconds", "checkpoint_seconds",
                    "setup_seconds", "load", "world_sha256", "ppo", "dream_counts"):
            assert key in meta, (name, key)
        assert meta["arm"] == "p-wm" and meta["task"] == "challenge+subgoal" and meta["sim_transitions"] == 0
    assert final["imagined_transitions"] == final["train_transitions"] >= 64
    assert final["checkpoint_seconds"] > 0  # three saves happened before ckpt-final, all inside paused_block
    # cumulative counts: every env step the dream took, popped once per rollout end plus once before ckpt-final
    assert final["dream_counts"]["steps"] == final["imagined_transitions"]
    assert final["dream_counts"]["episodes"] == sum(final["dream_counts"][k] for k in
                                                    ("arrival", "collision", "implausible", "truncated"))
    assert (tmp_path / "run" / "rollouts.csv").read_text().count("\n") >= 2
    flight = evaluate(EnvConfig(scenario="challenge", max_steps=3), tmp_path / "fly", ["ppo+subgoal"],
                      ppo=tmp_path / "run" / "ckpt-final" / "ppo.zip", episodes=1, split="train", layout_offset=900_500)
    assert flight["controllers"]["ppo+subgoal"]["episodes"] == 1
    plain = Controller("ppo", EnvConfig(scenario="challenge"), tmp_path / "run" / "ckpt-t000" / "ppo.zip")
    plain.close()


def test_p_sim_two_subprocess_workers_and_budget(tmp_path):
    config = EnvConfig(scenario="challenge", max_steps=20)
    final = train_speed("p-sim", config, tmp_path / "run", world_file(tmp_path), seed=0, subgoal=True,
                        budget_transitions=32, n_envs=2, n_steps=16, batch_size=16, n_epochs=1, device="cpu",
                        grid_minutes=(), threads=1)
    assert final["sim_transitions"] == final["train_transitions"] == 32 and final["imagined_transitions"] == 0
    assert final["load"]["nproc"] >= 1 and final["ppo"]["n_envs"] == 2
    assert sorted(p.name for p in (tmp_path / "run").iterdir() if p.is_dir()) == ["ckpt-final"]


def test_unknown_arm_and_subgoal_without_challenge_are_refused(tmp_path):
    with pytest.raises(ValueError, match="arm"):
        train_speed("b-wm", EnvConfig(scenario="challenge"), tmp_path, world_file(tmp_path))
    for arm in ("p-wm", "p-sim"):
        with pytest.raises(ValueError, match="challenge"):
            train_speed(arm, EnvConfig(scenario="sparse"), tmp_path / arm, world_file(tmp_path), data=[FIXTURE],
                        subgoal=True, budget_transitions=8, device="cpu", threads=1)
        assert not (tmp_path / arm).exists()


def test_timed_checkpoints_split_time_pause_saves_and_stop_at_the_budget():
    now = [0.0]
    clock = CheckpointClock(started=0.0, grid_minutes=(1,), clock=lambda: now[0])
    saved = []

    def save(label):
        saved.append(label)
        now[0] += 7.0  # inside paused_block: never charged to the clock

    callback = TimedCheckpoints(clock, save, budget_seconds=100.0)
    callback.model = SimpleNamespace(num_timesteps=0)
    callback.on_rollout_start()
    now[0] = 30.0
    callback.model.num_timesteps = 16
    assert callback.on_step() is True and saved == []
    now[0] = 61.0
    assert callback.on_step() is True and saved == ["ckpt-t001"]
    assert clock.elapsed() == pytest.approx(61.0)
    callback.on_rollout_end()             # rollout: elapsed 0 -> 61
    now[0] = 88.0                         # update: elapsed 61 -> 81
    callback.on_rollout_start()
    now[0] = 101.0                        # elapsed 94 < 100
    assert callback.on_step() is True
    now[0] = 107.0                        # elapsed 100 >= budget
    assert callback.on_step() is False
    callback.on_rollout_end()             # rollout: elapsed 81 -> 100
    now[0] = 112.0                        # last rollout end -> training end: 5 more update seconds
    callback.on_training_end()
    assert callback.rollout_seconds == pytest.approx(61.0 + 19.0)
    assert callback.update_seconds == pytest.approx(20.0 + 5.0)
```

**Implementation notes.**
- **frozen_vecnormalize:**
  - `VecNormalize(venv, training=False, norm_obs=True, norm_reward=False, clip_obs=clip, epsilon=1e-8)`;
  - `obs_rms.mean = mean.astype(np.float64)`;
  - `obs_rms.var = std.astype(np.float64) ** 2 - 1e-8` (SB3 divides by `sqrt(var + epsilon)`).
- **CheckpointClock.due:**
  - Pop grid minutes while `grid[0] * 60 <= elapsed()`, giving label `f"ckpt-t{int(m):03d}"`.
  - Then, while `every` and `transitions >= next_n`, give label `f"ckpt-n{next_n:07d}"` and
    `next_n += every`.
- **TimedCheckpoints:**
  - `_on_step` calls `clock.due(self.num_timesteps)`. For each label, it calls `save(label)` inside
    `clock.paused_block()`.
  - It returns `not (budget_seconds and clock.elapsed() >= budget_seconds)`.
  - `_on_rollout_start` / `_on_rollout_end` accumulate `rollout_seconds`. `update_seconds` is the time from a
    rollout end to the next rollout start, plus the last rollout end to training end. Both are on the
    un-paused clock.
- **train_speed:**
  - First statements, before anything touches `output`: `arm` must be in {"p-sim", "p-wm"}, else
    `ValueError("unknown arm ...")`; then `if subgoal and config.scenario != "challenge": raise
    ValueError("subgoal training needs scenario challenge")`. (Without this, a missing `--scenario` would
    silently train P-wm with `scenario="sparse"`: `validate_config` ignores `scenario`, evaluate.py:37.)
  - `torch.set_num_threads(threads)`; `seed_everything(seed)`.
  - `model, ckpt = load_world_model(world, "cpu")`; `mean, std = model.mean.numpy(), model.std.numpy()`.
  - **p-sim:**
    - `SubprocVecEnv([functools.partial(make_sim_env, config, seed, i, subgoal) for i in range(n_envs or 16)], start_method="forkserver")`;
    - `n_steps` defaults to 1024.
  - **p-wm:**
    - `StartWindows(data, subgoal)`;
    - `DreamVecEnv(load_world_model(world, device)[0], windows, config, n_envs or 1024, checkpoint_calibration(ckpt)[:2], subgoal, dream_steps, seed, device)`;
    - `n_steps` defaults to 16.
  - Then `VecMonitor`, then `frozen_vecnormalize(venv, mean, std)`.
  - `PPO("MlpPolicy", venv, policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}}, n_steps=..., batch_size=..., n_epochs=..., learning_rate=3e-4, seed=seed, device=device, verbose=0)`.
  - `setup_seconds = clock.elapsed()` just before `learn`.
  - `learn(total_timesteps=budget_transitions or 10**12, callback=TimedCheckpoints(...))`.
  - **Save callback** writes `output/label/`:
    - `ppo.save(dir/"ppo")`;
    - `venv.save(dir/"vecnormalize.pkl")`;
    - `training.json` = `{"env_config": config_dict(config), "task": "challenge+subgoal" if subgoal else "sparse-obs", "arm", "seed", "wall_seconds": clock.elapsed(), "sim_transitions": num_timesteps if p-sim else 0, "imagined_transitions": num_timesteps if p-wm else 0, "train_transitions": num_timesteps, "rollout_seconds", "update_seconds", "checkpoint_seconds": clock.paused, "setup_seconds", "load": load_info(), "world": str(world), "world_sha256", "ppo": {"n_envs", "n_steps", "batch_size", "n_epochs", "learning_rate": 3e-4, "device", "threads"}, "dream_counts": cumulative DreamVecEnv counts (p-wm) or None, "dream_max_steps"}`.
  - After `learn`: `save("ckpt-final")` and return its dict.
  - `rollouts.csv` gets one row per rollout end, written by the `on_rollout_end` hook passed to
    `TimedCheckpoints`, columns `num_timesteps, elapsed, rollout_seconds, update_seconds, ep_return_mean`
    (VecMonitor buffer, NaN if empty), plus `steps, episodes, arrival, collision, implausible, truncated`
    for p-wm (blank for p-sim).
  - **Dream counts (one owner).** `train_speed` keeps `counts = dict.fromkeys(KEYS, 0)` (p-wm). The hook is
    the **only** caller of `dream_env.pop_counts()` during `learn`: it writes the popped dict into the csv row
    and adds it into `counts`. After `learn` returns, one more `pop_counts()` is added into `counts` (no csv
    row), then `ckpt-final` is saved. Every `training.json["dream_counts"]` is `dict(counts)` at save time
    (`None` for p-sim). Nothing else pops.
  - `venv.close()` in `finally`. `SubprocVecEnv.close` joins the workers.
- **load_info:**
  - `os.cpu_count()`, `torch.get_num_threads()`, `os.getloadavg()`;
  - the count of `/proc/*/cmdline` entries containing `train-speed` or `train-bptt`, excluding this pid and
    its children.

**Acceptance.**
- 6 tests red → green.
- Ruff is clean (`dreamnav/speed.py`, the test file; `cli.py` ≤ 4).
- The suite is green.
- **Live smokes (Claude, WSL, real data, CUDA):**
  1. **§7.2:**
     `$PY -m dreamnav train-speed --scenario challenge --arm p-wm --world $GRU --data $DC --budget-transitions 20000 --seed 0 --output ~/p12-smoke/pwm20k`;
     then `fly.sh`-equivalent `SMOKE=1` `ppo+subgoal` 5 episodes at offset 950000 from `ckpt-final`. Must give a 5-row
     `episodes.csv`. `training.json["env_config"]["scenario"] == "challenge"`.
  2. **§7.3:**
     `$PY -m dreamnav train-speed --scenario challenge --arm p-sim --world $GRU --budget-transitions 20000 --seed 0 --output ~/p12-smoke/psim20k`
     (16 workers).
     - During the run, `pgrep -fc "multiprocessing.forkserver|spawn_main"` ≥ 16.
     - After exit, `pgrep -f "forkserver|spawn_main|dreamnav"` is empty (no orphans).
     - `training.json` has `sim_transitions >= 20000`.
  3. **Budget stop (seconds):**
     `$PY -m dreamnav train-speed --scenario challenge --arm p-wm --world $GRU --data $DC --budget-seconds 90 --grid 1 --seed 0 --output ~/p12-smoke/pwm90s`.
     - It must exit on its own. `ckpt-final/training.json["wall_seconds"]` ∈ [90, 90 + the longest
       rollout+update cycle in `rollouts.csv`], and `ckpt-t001` exists.
  4. **Known-bad:** smoke 1's command without `--scenario challenge` must fail with the "challenge"
     ValueError before creating its output dir.
  - Record all `rollout_seconds` / `update_seconds` splits in Status.

**Mutants.**
1. `var = std**2` (no epsilon correction). Killed at atol 1e-6 with std down to 1e-3 (error ≈ 1.5e-2).
2. Save without `paused_block`. Killed by `final["checkpoint_seconds"] > 0` and by the TimedCheckpoints test.
3. `training=True` in frozen_vecnormalize.
4. Swap `rollout_seconds` / `update_seconds`, or time them on the raw (paused-inclusive) clock. Killed by the
   TimedCheckpoints test.
5. `_on_step` ignores `budget_seconds`. Killed by the TimedCheckpoints test (and smoke 3).
6. Pop the dream counts in both the hook and the save. Killed by `dream_counts["steps"] == imagined_transitions`.

**Resume.**
- If `speed.py` exists, run the smokes.
- If the smoke dirs exist, record them.

**Commit.** `Phase 12 T5: timed-checkpoint PPO harness for P-sim and P-wm with frozen normalisation`

---

## T6 — throughput probe (test Claude, code Qwen)

**Interfaces** (`dreamnav/speed.py`, added):
```python
def env_throughput(venv, steps=1000, warmup=50, seed=0, sync=None, clock=time.perf_counter):
    """Random uniform actions in [-1,1] of shape (num_envs, 4); `warmup` untimed steps then `steps` timed steps;
    sync() (e.g. torch.cuda.synchronize) is called before starting and before stopping the timer.
    The timer is clock() read once after the warm-up (and its sync) and once after the last timed step's sync.
    Returns {"transitions_per_second", "steps", "num_envs", "seconds"}."""
```
CLI `throughput`:
- `environment_args(throughput_parser)`, `--no-subgoal`;
- `--arm {p-sim,p-wm}`, `--world`, `--data DIR...`, `--n-envs`, `--device cuda`, `--output FILE.json`.
- P-sim: 16 subprocess workers without VecNormalize. P-wm: N=1024 with `sync=torch.cuda.synchronize`.
- It writes json with `load_info()`.

**Tests** — `tests/test_throughput.py` (literal):
```python
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from dreamnav.config import EnvConfig
from dreamnav.dream import DreamVecEnv, StartWindows
from dreamnav.model import GRUWorldModel
from dreamnav.speed import env_throughput

FIXTURE = Path(__file__).parent / "fixtures" / "dream" / "challenge" / "train"


class Counting(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (4,), np.float32)
    steps = 0

    def reset(self, *, seed=None, options=None):
        return np.zeros(2, np.float32), {}

    def step(self, action):
        assert action.shape == (4,) and np.abs(action).max() <= 1
        Counting.steps += 1
        return np.zeros(2, np.float32), 0.0, False, False, {}


def test_counts_warmup_plus_timed_steps_and_calls_sync():
    Counting.steps = 0
    calls = []
    # fake clock = number of single-env steps so far: the timed window must cover exactly 2 * 30 steps
    result = env_throughput(DummyVecEnv([Counting, Counting]), steps=30, warmup=5, sync=lambda: calls.append(1),
                            clock=lambda: float(Counting.steps))
    assert Counting.steps == 2 * 35 and len(calls) == 2
    assert result["steps"] == 30 and result["num_envs"] == 2
    assert result["seconds"] == 60.0 and result["transitions_per_second"] == 1.0


def test_runs_on_the_dream():
    env = DreamVecEnv(GRUWorldModel().eval(), StartWindows([FIXTURE], subgoal=True), EnvConfig(scenario="challenge"),
                      n_envs=8, calibration=(0.0, -50.0))
    assert env_throughput(env, steps=10, warmup=2)["num_envs"] == 8
```

**Acceptance.**
- 2 tests red → green.
- Ruff is clean (the test file; `speed.py` stays clean; `cli.py` ≤ 4).
- **Live smoke §7.4 (Claude):** `$PY -m dreamnav throughput --scenario challenge --arm {p-sim,p-wm} ...`
  writes `~/p12-smoke/tput-{psim,pwm}.json` with positive rates.
  - Not P1: the P1 measurement is T11's.

**Mutants.**
1. Time the warm-up too. Killed by `seconds == 60.0` under the step-counting clock.
2. Omit the second `sync()`. Killed by `len(calls) == 2`.

**Commit.** `Phase 12 T6: env-step throughput probe`

---

## T7 — `scripts/phase12_rules.py` (test Claude, code Qwen)

**Goal.** The decision rules as pure functions, validated against known-good and known-bad inputs before any
run is scored.

**Interfaces:**
```python
GATE = 0.35        # S0 and the applicability floor
CAP_SPARSE = 0.92  # ceiling for T under the sparse fallback
def s0_pass(gp): ...                                   # gp >= GATE
def target(last3_by_seed, sparse): ...                 # -> {"T", "applicable"}; T = 0.8 * median(mean(last3)); capped
                                                       # at CAP_SPARSE when sparse; applicable = T >= GATE
def crossing(curve, T): ...                            # curve [(minute, gp)] in time order (grid + final);
                                                       # -> minute of the first point whose own gp and the next
                                                       # point's gp are both >= T; None if none
def median_minutes(crossings, budget_minutes): ...     # None -> budget_minutes; median of the list
def p2(pwm, psim, budget_minutes): ...                 # -> {"ratio", "over_budget", "holds"}; holds = ratio <= 1/3
                                                       # and over_budget < 2 (over_budget counts None in pwm);
                                                       # ratio = median_minutes(pwm, budget) / median(psim);
                                                       # psim must hold no None (ValueError): score12 replaces a
                                                       # P-sim seed that never crosses by its ckpt-final minute
def p7(bwm_imagined, pwm_imagined): ...                # medians of imagined transitions (None -> excluded and
                                                       # "holds" False if all None); holds = bwm <= pwm / 10
def ratio_verdict(value, threshold, direction): ...    # ">=" or "<="; returns "holds" / "falsified"
```

**Tests** — `tests/test_phase12_rules.py` (literal):
```python
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("phase12_rules", Path(__file__).parents[1] / "scripts/phase12_rules.py")
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)


def test_s0_gate_boundary():
    assert rules.s0_pass(0.35) and not rules.s0_pass(0.3499)


def test_target_median_of_last_three_and_floor():
    got = rules.target({0: [0.5, 0.6, 0.7], 1: [0.4, 0.4, 0.4], 2: [0.9, 0.9, 0.9]}, sparse=False)
    assert got == {"T": pytest.approx(0.8 * 0.6), "applicable": True}
    assert rules.target({0: [0.4] * 3, 1: [0.4] * 3, 2: [0.4] * 3}, sparse=False) == {"T": pytest.approx(0.32), "applicable": False}


def test_target_cap_only_under_sparse():
    high = {0: [1.0] * 3, 1: [1.0] * 3, 2: [1.0] * 3}
    assert rules.target(high, sparse=True)["T"] == pytest.approx(0.8)
    over = {0: [1.2] * 3, 1: [1.2] * 3, 2: [1.2] * 3}
    assert rules.target(over, sparse=True)["T"] == pytest.approx(0.92)
    assert rules.target(over, sparse=False)["T"] == pytest.approx(0.96)


def test_crossing_needs_two_consecutive_points():
    curve = [(1, 0.1), (2, 0.5), (3, 0.2), (5, 0.5), (7, 0.6), (10, 0.1)]
    assert rules.crossing(curve, 0.5) == 5
    assert rules.crossing([(1, 0.6)], 0.5) is None
    assert rules.crossing([(1, 0.1), (2, 0.6), (2.5, 0.6)], 0.5) == 2


def test_p2_counts_over_budget_as_budget():
    assert rules.p2([10, 10, None], [60, 60, 60], 90) == {"ratio": pytest.approx(10 / 60), "over_budget": 1, "holds": True}
    assert rules.p2([10, None, None], [60, 60, 60], 90)["holds"] is False
    assert rules.p2([30, 30, 30], [60, 60, 60], 90)["holds"] is False
    # ratio 15/60 passes; only the over_budget clause (2 seeds) fails it
    assert rules.p2([10, None, None], [60, 60, 60], 15) == {"ratio": pytest.approx(0.25), "over_budget": 2, "holds": False}
    with pytest.raises(ValueError):
        rules.p2([10, 10, 10], [60, None, 60], 90)


def test_p7_and_ratio_verdict():
    assert rules.p7([1e5, 2e5, 3e5], [3e6, 2e6, 4e6])["holds"] is True
    assert rules.p7([1e6, 2e6, 3e6], [3e6, 2e6, 4e6])["holds"] is False
    assert rules.ratio_verdict(0.5, 0.5, ">=") == "holds" and rules.ratio_verdict(0.49, 0.5, ">=") == "falsified"
```

**Acceptance.**
- 6 tests red → green.
- Ruff is clean.
- These tests are the known-good/bad validation of the rules.

**Mutants.**
1. Crossing on a single point ≥ T.
2. `max` instead of `median` in `target`.
3. Drop the `over_budget < 2` clause. Killed by the budget-15 case.

**Commit.** `Phase 12 T7: phase 12 decision rules`

---

## T8 — B-wm: `train_bptt` (test Claude, code Qwen; droppable)

**Goal.**
- A differentiable imagined-rollout trainer (spec §3.2 `train_bptt`) using the same start windows and the
  same state/subgoal bookkeeping as `DreamVecEnv`.
- Timed checkpoint directories with `policy.pt` that fly as `policy` / `policy+subgoal`.

**Interfaces** (`dreamnav/dream.py`, added):
```python
def bptt_rollout(policy, critic, model, windows_t, starts, config, calibration, subgoal, horizon, gamma, mean, std):
    """windows_t = StartWindows.to(device). Differentiable through policy actions and the GRU (GRU params frozen).
    Returns dict: "objective" [n] (sum_k gamma^k S_k alive_k r_k + gamma^H S_H alive_H V(s_H)),
    "states" [H+1, n, 44] (detached normalised fed obs), "rewards" [H, n], "weights" [H+1, n] (S*alive, detached).
    V(s_H) is differentiable in s_H (spec §3.2 objective) but not in the critic's parameters: the critic's
    parameters have requires_grad False while the tail is computed, and are set back to True before return."""
def td_lambda_targets(rewards, values, weights, gamma=0.99, lam=0.95): ...   # -> [H, n]
def train_bptt(config, output, world, data, seed=0, subgoal=True, budget_seconds=None, iterations=None,
               n=1024, horizon=16, device="cuda", grid_minutes=GRID_MINUTES, threads=8, started=None): ...
    # first statement: if subgoal and config.scenario != "challenge": ValueError("subgoal training needs scenario challenge")
    # stop check after every iteration: iterations reached, or budget_seconds is not None and elapsed >= budget_seconds
```
CLI `train-bptt`: `environment_args(bptt_parser)` plus `train-speed`'s arguments (no `--arm`), plus
`--iterations`.

**Tests** — `tests/test_bptt.py` (literal):
```python
"""Phase 12 T8: B-wm rollout gradients, bookkeeping against DreamVecEnv, TD-lambda and checkpoints."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig
from dreamnav.dream import (
    DreamVecEnv,
    StartWindows,
    bptt_rollout,
    td_lambda_targets,
    train_bptt,
)
from dreamnav.evaluate import evaluate
from dreamnav.model import GRUWorldModel
from dreamnav.policy import CriticMLP, PolicyMLP, normalize

FIXTURE = Path(__file__).parent / "fixtures" / "dream" / "challenge" / "train"
CONFIG = EnvConfig(scenario="challenge")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = torch.arange(44.0) * 0.01, torch.full((44,), 2.0)
QUIET = (0.0, -50.0)


def rollout(config, policy, critic, model, starts, horizon, device="cpu", calibration=(1.0, 0.0)):
    windows = StartWindows([FIXTURE], subgoal=True)
    return bptt_rollout(policy, critic, model, windows.to(device), torch.as_tensor(starts, device=device), config,
                        calibration, True, horizon, 0.99, MEAN.to(device), STD.to(device))


def test_policy_gradients_are_finite_and_nonzero_and_the_gru_and_critic_get_none():
    torch.manual_seed(0)
    windows = StartWindows([FIXTURE], subgoal=True)
    model = GRUWorldModel().to(DEVICE)
    policy, critic = PolicyMLP().to(DEVICE), CriticMLP().to(DEVICE)
    out = rollout(CONFIG, policy, critic, model, windows.starts[:8], 4, DEVICE)
    (-out["objective"].mean()).backward()
    grads = [p.grad for p in policy.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in critic.parameters()) and all(p.requires_grad for p in critic.parameters())
    assert out["states"].shape == (5, 8, 44) and out["rewards"].shape == (4, 8)
    fed = torch.as_tensor(windows.fed[windows.starts[:8]], device=DEVICE)
    assert torch.allclose(out["states"][0], normalize(fed, MEAN.to(DEVICE), STD.to(DEVICE)), atol=1e-6)


def test_policy_gradient_flows_through_the_gru_not_only_the_smoothness_term():
    torch.manual_seed(0)
    windows = StartWindows([FIXTURE], subgoal=True)
    model, policy, critic = GRUWorldModel(), PolicyMLP(), CriticMLP()
    out = rollout(replace(CONFIG, smoothness_weight=0.0), policy, critic, model, windows.starts[:8], 4)
    (-out["objective"].mean()).backward()
    assert sum(float(p.grad.abs().sum()) for p in policy.parameters()) > 0


def test_critic_tail_is_differentiable_in_the_state_but_not_in_its_parameters():
    windows = StartWindows([FIXTURE], subgoal=True)
    grads = []
    for scale in (1.0, 10.0):
        torch.manual_seed(0)
        model, policy, critic = GRUWorldModel(), PolicyMLP(), CriticMLP()
        with torch.no_grad():
            critic.net[-1].weight.mul_(scale)
        out = rollout(CONFIG, policy, critic, model, windows.starts[:8], 2)
        (-out["objective"].mean()).backward()
        assert all(p.grad is None for p in critic.parameters())
        grads.append(torch.cat([p.grad.flatten() for p in policy.parameters()]))
    assert not torch.allclose(grads[0], grads[1])


class Fixed(torch.nn.Module):
    def __init__(self, action):
        super().__init__()
        self.action = torch.as_tensor(action)

    def forward(self, x):
        return self.action.expand(len(x), 4)


def test_rollout_rewards_and_weights_match_dream_env_steps():
    torch.manual_seed(0)
    windows = StartWindows([FIXTURE], subgoal=True)
    model = GRUWorldModel().eval()
    far = [int(s) for s in windows.starts if np.linalg.norm(windows.waypoint[s] - windows.position[s]) > 1.5][:6]
    action = np.array([0.3, -0.2, 0.1, 0.0], dtype=np.float32)
    env = DreamVecEnv(model, windows, CONFIG, n_envs=len(far), calibration=QUIET, subgoal=True, max_steps=100)
    env.reset_to(list(range(len(far))), far)
    expected, live, after = [], [], []
    alive = np.ones(len(far), dtype=bool)
    for _ in range(4):
        live.append(alive.copy())
        _, reward, done, _ = env.step(np.repeat(action[None], len(far), axis=0))
        expected.append(reward.astype(np.float64))
        alive = alive & ~done
        after.append(alive.copy())
    out = rollout(CONFIG, Fixed(action), CriticMLP(), model, far, 4, calibration=QUIET)
    live, after = np.array(live), np.array(after)
    assert live[-1].any()  # at least one env survives all 4 steps (Claude confirms at the red run)
    np.testing.assert_allclose(out["rewards"].detach().numpy()[live], np.array(expected)[live], rtol=0, atol=1e-4)
    weights = out["weights"].detach().numpy()
    assert (weights[0] == 1).all()
    np.testing.assert_allclose(weights[1:], after.astype(np.float64), rtol=0, atol=1e-6)


def test_td_lambda_matches_hand_computed_cases():
    rewards = torch.tensor([[1.0], [2.0]])
    values = torch.tensor([[0.0], [10.0], [100.0]])
    got = td_lambda_targets(rewards, values, torch.ones(3, 1), gamma=0.5, lam=0.5)
    last = 2.0 + 0.5 * 100.0
    first = 1.0 + 0.5 * ((1 - 0.5) * 10.0 + 0.5 * last)
    assert torch.allclose(got, torch.tensor([[first], [last]]))
    # w_1 = 0: G_0 = r_0; G_1 = r_1 + gamma * w_2 * V_2
    got = td_lambda_targets(rewards, values, torch.tensor([[1.0], [0.0], [1.0]]), gamma=0.5, lam=0.5)
    assert torch.allclose(got, torch.tensor([[1.0], [52.0]]))
    # w_2 = 0: G_1 = r_1; G_0 = 1 + 0.5 * (0.5 * 10 + 0.5 * 2)
    got = td_lambda_targets(rewards, values, torch.tensor([[1.0], [1.0], [0.0]]), gamma=0.5, lam=0.5)
    assert torch.allclose(got, torch.tensor([[4.0], [2.0]]))


def world_file(tmp_path):
    torch.manual_seed(0)
    world = tmp_path / "world.pt"
    torch.save({"model": GRUWorldModel(mean=np.zeros(44), std=np.ones(44)).state_dict(), "env_config": {},
                "train_transitions": 0, "collision_a": 1.0, "collision_b": 0.0}, world)
    return world


def test_train_bptt_writes_policy_checkpoints_that_fly(tmp_path):
    final = train_bptt(CONFIG, tmp_path / "run", world_file(tmp_path), [FIXTURE], seed=0, subgoal=True,
                       iterations=3, n=8, horizon=4, device="cpu", grid_minutes=(0,), threads=1)
    assert sorted(p.name for p in (tmp_path / "run").iterdir() if p.is_dir()) == ["ckpt-final", "ckpt-t000"]
    meta = json.loads((tmp_path / "run" / "ckpt-final" / "training.json").read_text())
    assert meta["arm"] == "b-wm" and meta["imagined_transitions"] == 3 * 8 * 4 == final["imagined_transitions"]
    assert np.isfinite(meta["last_loss"])
    result = evaluate(EnvConfig(scenario="challenge", max_steps=3), tmp_path / "fly", ["policy+subgoal"],
                      policy=tmp_path / "run" / "ckpt-final" / "policy.pt", episodes=1, split="train",
                      layout_offset=900_500)
    assert result["controllers"]["policy+subgoal"]["episodes"] == 1


def test_train_bptt_stops_on_the_seconds_budget_and_refuses_sparse_subgoal(tmp_path):
    final = train_bptt(CONFIG, tmp_path / "run", world_file(tmp_path), [FIXTURE], seed=0, subgoal=True,
                       budget_seconds=1e-6, n=8, horizon=4, device="cpu", grid_minutes=(), threads=1)
    assert final["imagined_transitions"] == 8 * 4  # one iteration, then the budget check stops it
    with pytest.raises(ValueError, match="challenge"):
        train_bptt(EnvConfig(scenario="sparse"), tmp_path / "bad", world_file(tmp_path), [FIXTURE], subgoal=True,
                   iterations=1, n=8, horizon=4, device="cpu", threads=1)
    assert not (tmp_path / "bad").exists()
```

**Implementation notes** (binding, spec §3.2):
- **Model mode.**
  - `model.train()` plus `model.requires_grad_(False)` (cuDNN RNN backward needs train mode; the GRU has
    no dropout, so outputs are unchanged).
  - The burn-in runs under `torch.no_grad()`.
- **Per step k** (fed, p, w, arc, prev, path_id from `windows_t` at `starts`, `arc` from `arc[s]` exactly
  as T2):
  - `a = policy(normalize(fed, mean, std))`.
  - `pred, logit, h = model.step(fed, a, h)`.
  - `risk = sigmoid(ca*logit + cb)`.
  - `p' = p + fed[:,41:44] - pred[:,41:44]` (float32 is fine here).
  - `soft = sigmoid((config.goal_radius - ‖w - p'‖)/0.05)`.
  - `r = dream_reward(‖w-p‖, ‖w-p'‖, pred[:, :32].min(-1).values, a, prev, risk, soft, config)`.
  - `plausible = plausible_step(pred.detach(), fed.detach(), risk.detach(), config)`.
  - `r = where(plausible, r, -config.collision_weight)`.
  - `objective += gamma**k * S * alive * r`.
  - `S = S * (1 - risk) * (1 - soft)`.
  - `alive = alive * plausible.float()`.
  - **Next fed** (out of place; never assign into `pred`, which `norm` saved for backward):
    under subgoal, `point, arc = batched_subgoal(paths[path_id], w, p', arc.detach())` (arc detached; point
    differentiable) and `next_fed = torch.cat([pred[:, :41], (point - p').to(pred.dtype)], dim=1)`;
    else `next_fed = pred`.
  - `prev = a`.
- **Tail:** `critic.requires_grad_(False)`; `objective += gamma**H * S * alive * critic(normalize(fed_H))`;
  `critic.requires_grad_(True)`. V is differentiable in `fed_H` (so ∇V(ŝ_H) reaches the policy through the
  GRU, as in the spec §3.2 objective ∑γ^t r_t S_t + γ^H S_H V(ŝ_H)) but the policy loss gives the critic's
  parameters no gradient. The critic value is **not** detached.
- **Recorded:** `states`, `rewards` (detached) and `weights` (`S*alive`, detached) are recorded for the
  critic.
- **td_lambda_targets** (weights mask the tail):
  - `G_{H-1} = r_{H-1} + gamma * w_H * V_H`;
  - `G_k = r_k + gamma * w_{k+1} * ((1-lam) * V_{k+1} + lam * G_{k+1})`;
  - in the hand test the weights are 1.
- **Each iteration:**
  1. Fresh starts: `torch.randint(len(starts))` on a CPU generator seeded with `seed`.
  2. Policy step: `loss = -objective.mean()`, `clip_grad_norm_(policy, 1.0)`, then
     `clip_grad_value_(policy, 0.1)`, then Adam step (`betas=(0.9, 0.95)`, `lr=3e-4`).
  3. Critic: 5 epochs × 4 minibatches of MSE on `critic(states[:-1])` vs the TD-λ targets. Separate Adam
     with the same settings.
  4. `imagined_transitions += n * horizon`.
- **Checkpoints:** use the same `CheckpointClock`. Each checkpoint dir has:
  - `policy.pt` (`save_policy` with the GRU's mean/std, clip 10);
  - `training.json` with the T5 keys (`arm="b-wm"`, `sim_transitions=0`, `rollout_seconds` = forward time,
    `update_seconds` = backward + optimiser time) and `last_loss`.
- **Stop:** checked after every iteration (`iterations` reached, or `budget_seconds is not None and
  clock.elapsed() >= budget_seconds`); then `ckpt-final`.

**Acceptance.**
- 7 tests red → green (the first one on CUDA in WSL; Claude confirms `DEVICE == "cuda"` in the run log).
- Ruff is clean (the test file; `dream.py` stays clean; `cli.py` ≤ 4).
- The suite is green.
- **Live smoke §7.5 (Claude):**
  `$PY -m dreamnav train-bptt --scenario challenge --world $GRU --data $DC --iterations 50 --device cuda --output ~/p12-smoke/bwm50`.
  - Finite `last_loss`, and the loss trace is printed every 10 iterations.
  - Then a `SMOKE=1` `policy+subgoal` 5-episode flight. Non-empty `episodes.csv`.
  - If the loss is non-finite or diverges (|loss| grows > 100× from iteration 1), B-wm is dropped (spec
    §8), recorded, and T15 is skipped.
- **Budget smoke:** `$PY -m dreamnav train-bptt --scenario challenge --world $GRU --data $DC --budget-seconds 60 --grid 1 --device cuda --output ~/p12-smoke/bwm60s`
  exits on its own with `ckpt-final/training.json["wall_seconds"]` ∈ [60, 60 + one iteration's
  rollout+update seconds].

**Mutants.**
1. Forget `requires_grad_(False)` on the GRU. Killed by the GRU-grad assertion.
2. Detach the critic tail (`critic(...).detach()`). Killed by the critic-scale test (equal policy grads).
3. Leave the critic's parameters trainable during the tail. Killed by `p.grad is None` for the critic.
4. `model.step(fed, a.detach(), h)`. Killed by the smoothness-0 gradient test.
5. `td_lambda` without weights. Killed by both weighted hand cases.
6. Drop the survival factor or the `alive` mask, or use `p' = w - pred[:,41:44]`. Killed by the
   rewards/weights-vs-DreamVecEnv test.
7. `states[0]` stored un-normalised. Killed by the states[0] assertion.

**Commit.** `Phase 12 T8: B-wm BPTT trainer and train-bptt CLI`

---

## T9 — run tooling (Claude)

All under `S12/`. Each script sources `header.inc` and refuses with distinct exit codes:
- 3: output exists;
- 4: missing input;
- 5: dirty `dreamnav/` or `scripts/`;
- 6: PRED not an ancestor of HEAD (`pred.inc`);
- 7: parked;
- 8: unknown name;
- 9: another training/flight process is alive:
  `pgrep -f -- "-m dreamnav .*(train-speed|train-bptt|evaluate)" | grep -vx "$$"` is non-empty. Validated
  known-bad against a live `$PY -m dreamnav evaluate --scenario challenge ...` smoke flight (must refuse) and
  known-good with nothing running.

| Script | Does | Records |
|---|---|---|
| `pred.inc` | `git merge-base --is-ancestor $PRED HEAD`, with `PRED` read from `S12/PRED` | — |
| `train.sh NAME` | `s0` → p-sim, challenge+subgoal, seed 0, `--budget-transitions 400000`, `--every 200000`.<br>`psim-sK` → p-sim, task from `$R12/task.json`, `--budget-transitions 2000000 --every 200000`.<br>`pwm-sK` → p-wm, `--budget-seconds $(cat $R12/budget_seconds)`.<br>`bwm-sK` → train-bptt, the same budget. All use `--world $GRU`; data is `$DC` or `$DS` by task. Every command puts the flags after the subcommand and passes `--scenario challenge` (task `challenge+subgoal`) or `--scenario sparse --no-subgoal` (task `sparse-obs`); `s0` is always `--scenario challenge`. | `$R12/train/NAME/ckpt-*/training.json`, `rollouts.csv`, log `~/p12-logs/train-NAME.log`, `done.json` (rc, start/end time) |
| `train_batch.sh ARM` | runs `train.sh ARM-s0`, `-s1`, `-s2` sequentially; stops on the first nonzero rc | — |
| `budget.py` | after T13: median over `psim-s*` of `ckpt-final/training.json["wall_seconds"]` → `$R12/budget_seconds` (int, rounded up) | that file |
| `fly.sh NAME` | `c/<run>/<ckpt>` → reads the checkpoint dir's own `training.json` (`arm`, `task`, `env_config.scenario`; never `$R12/task.json`, which does not exist at the S0 flight): controller `ppo`/`policy` + `+subgoal` iff task is `challenge+subgoal`, `--scenario <env_config.scenario>`, `--split val --layout-offset 350000 --episodes 50 --seed 0`.<br>`fresh/<run>` → the same, from `ckpt-final`, `--layout-offset 420000 --episodes 150`.<br>`fresh/gru-A` → `mpc`; `fresh/gru-B` → `mpc+subgoal` (both `--world $GRU --stop-table $ST`, as p11's `gru-B-seed0` route; scenario from `$R12/task.json`, which exists by T17).<br>Then `goal-progress OUT`. `SMOKE=1` → offset 950000, 5 episodes, `~/p12-smoke/fly/`. `DRY=1` prints the command. | `$R12/c/<run>/<ckpt>/` or `$R12/fresh/<name>/`: `episodes.csv`, `summary.json`, `goal_progress.json` |
| `fly_batch.sh LIST J` | runs the names in LIST with at most J in parallel (only after T15) | — |
| `check_flight.py OUT FIRST N CTRL` | asserts N rows, layout ids FIRST…FIRST+N−1, the controller, and `goal_progress.json` present. Validated known-good on a SMOKE dir and known-bad on a copy with one row removed. | exit code |
| `d0.sh` | `dream-replay --scenario challenge --world $GRU --data $DC --windows 2000 --seed 0 --device cuda` → `$R12/d0.json` | that file |
| `tput.sh [sparse]` | both arms, `throughput --scenario challenge` (or, with `sparse`, `--scenario sparse --no-subgoal`, P-wm on `$DS`) → `$R12/throughput-{psim,pwm}[-sparse].json`, P1 ratio printed | those files |
| `score12.py` | reads every `$R12/c/*/*/goal_progress.json` + `training.json` → `$R12/curves.csv` (run, arm, seed, ckpt, minute, minute_ex_setup, wall_seconds, setup_seconds, sim/imagined transitions, gp). Uses `scripts/phase12_rules.py` for T, crossings and P0–P7 → `$R12/score.json`. Prints the table. **Definitions (binding):** the curve of a run is its `ckpt-t*` points plus `ckpt-final`, ordered by `wall_seconds` (`ckpt-n*` are reported, never part of T or crossings); a point's minute is its grid label for `ckpt-tMMM` and `wall_seconds/60` for `ckpt-final`; "last 3 checkpoints" for T = the last 3 points of that curve; `ckpt-final` can only be the second point of a crossing pair, never the crossing minute itself; a P-sim seed that never crosses uses its `ckpt-final` minute; a P-wm/B-wm seed that never crosses is `None` (→ budget). Crossings are computed twice: on `minute` (primary, setup charged) and on `minute_ex_setup` = minute − `setup_seconds`/60 (reported beside it). | those files |
| `status.sh` | lists runs and checkpoints, flights done/pending, live processes | — |

**Acceptance.**
- `DRY=1` output for one name of every route, checked by eye and pasted in Status.
- Every refusal code is triggered once on purpose (known-bad).
- `score12.py` is run on a synthetic `$TMP` tree of 2 fake runs, and its T/crossing values are hand-checked.

**Commit.** None (outside the repo).

---

## T10 — predictions Part 21 + span registration (Claude; runs right after T0, before T1 and every smoke)

1. **Append Part 21** to `docs/phases/04-data-and-world-model/predictions.md`, keeping CRLF. Use
   `S12/add_part21.py`, modelled on `S11/add_part20.py`, with byte-level edits.
   - Content: P0–P7 exactly as spec §4, with these Decision substitutions:
     - **P0:** "S0: P-sim challenge+subgoal at ~400k transitions, seed 0, flown on C = val 1350000–1350049,
       reaches `gp` ≥ 0.35".
     - **P2:** T is in `gp`; T = 0.8 × median over P-sim seeds of the mean of each seed's last 3
       checkpoints' `gp`, where a run's checkpoints are its wall-clock grid checkpoints (`ckpt-t*`) plus
       `ckpt-final`, ordered by `wall_seconds` (the per-200k `ckpt-n*` are not used). If T < 0.35, P2 and P7
       are "not applicable". Under the sparse fallback, T is capped at 0.92.
     - **Crossing:** the first of two consecutive checkpoints of that curve with `gp` ≥ T, at its grid
       minute (`ckpt-final` sits at `wall_seconds`/60 and can only be the second of the pair). A P-wm/B-wm
       seed that never crosses counts as the budget; a P-sim seed that never crosses counts as its
       `ckpt-final` minute. Every such seed is censored: `score12.py` writes `censored: true` for it and
       results.md reports its time as "≥ N min" (a lower bound, never a measured crossing), and states
       beside every ratio how many seeds of each arm are censored. Primary minutes include setup time (interpreter, data, StartWindows); crossings
       with setup excluded are reported beside them.
     - **P3:** the headline success on the fresh 150.
     - **P1:** 200× by the §3.4 method.
     - **P5/P6:** from `training.json` / the last `rollouts.csv` row.
   - Also state:
     - the drop order;
     - "dream arms' simulator transitions are reported marginal 0 and total 460,564 + 1528.98 s + calibration";
     - the disclosed `gp` limits.
2. **Register 1420000–1420149:**
   - add `{"name": "phase 12 dream-speed courses", "first": 1420000, "last": 1420149, "scenarios": ["challenge"]}`
     to `data/planned-ranges.json`;
   - add `| 1420000–1420149 | val | challenge | phase 12 dream-speed courses |` plus the prose line next to the
     phase 11 one in `docs/phases/04-data-and-world-model/seed-ranges.md`;
   - use `S12/register_ranges.py`, copied from p11 (CRLF-preserving).
   - If the fallback triggers, the fresh flights are sparse. Before T17, amend the scenario list to
     `["challenge", "sparse"]` **and** change the literal expectation in `tests/test_phase12_ranges.py` to
     `"scenarios": ["challenge", "sparse"]` in the same commit (`Phase 12: fresh span also sparse
     (S0 fallback)`); the suite must be green at that commit.
3. **Test `tests/test_phase12_ranges.py`** — literal, the p11 pattern:
   ```python
   import importlib.util
   from pathlib import Path


   def load(name):
       spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
       module = importlib.util.module_from_spec(spec)
       spec.loader.exec_module(module)
       return module


   def test_phase12_courses_are_planned_and_overlap_nothing():
       rows = load("check_ranges").collect_planned(Path(__file__).parents[1] / "data")
       by_range = {(row["first"], row["last"]): row for row in rows}
       assert by_range[(1420000, 1420149)] == {"name": "phase 12 dream-speed courses",
                                               "first": 1420000, "last": 1420149, "scenarios": ["challenge"]}
       others = [row for row in rows if (row["first"], row["last"]) != (1420000, 1420149)]
       assert all(row["last"] < 1420000 or row["first"] > 1420149 for row in others)
   ```
   Red before the json edit, green after. Also run `scripts/check_ranges.py` as the p11 plan did.

**Acceptance.**
- Test red → green.
- `git diff` shows only CRLF-consistent additions (`git diff --stat`; `file` reports CRLF kept).
- The commit SHA is written to `S12/PRED` and to the Status PRED row.

**Commit.** `Phase 12 T10: predictions Part 21 and fresh span 1420000-1420149`

---

## T11 — D0 replay + P1 throughput (Claude)

- `bash S12/d0.sh` → `$R12/d0.json`, 2,000 challenge windows, seed 0, `$GRU`, CUDA.
  - Reported, not gated: the dream vs logged crash-per-step rates and the implausible count.
- `bash S12/tput.sh` → P1 ratio = P-wm transitions/s ÷ P-sim transitions/s. Verdict vs 200×.
- Run with nothing else alive (refusal 9).

**Resume.** If the json files exist, record them.

**Commit.** None (results go in results.md at T18).

---

## T12 — S0 gate (Claude)

1. `bash S12/train.sh s0`.
2. `bash S12/fly.sh c/s0/ckpt-final`.
3. `S12/s0_decide.py` reads `goal_progress.json` → `$R12/task.json`:
   - `{"task": "challenge+subgoal" | "sparse-obs", "gp": x, "pass": bool}` via `phase12_rules.s0_pass`;
   - validated known-good/bad with gp 0.35 / 0.3499 fixtures.
4. **Fallback** (`pass` false): the task is sparse observation-only.
   - Data `$DS`, `--no-subgoal`, scenario sparse.
   - Fresh flights skip `mpc+subgoal` (no paths in sparse).
   - The `gru-A` fresh flight uses `--scenario sparse`.
   - P3/P4 are judged on sparse.
   - Rerun the P-wm throughput for the sparse task (`tput.sh` with `--scenario sparse --no-subgoal --data
     $DS` for P-wm and `--scenario sparse --no-subgoal` for P-sim) → `$R12/throughput-*-sparse.json`; P1 is
     reported on both, and judged on the task actually trained.
   - Record this under Deviations.
5. The S0 run is **always discarded** as a P-sim seed (the spec's reuse clause is not used; the decision
   to keep three clean seeds is recorded).

**Resume.** `task.json` present → done.

---

## T13 — P-sim × 3 (Claude)

- `bash S12/train_batch.sh psim` (seeds 0, 1, 2 sequential, 2M each, 16 subprocesses, every 200k).
- After each seed, check for no orphans with `pgrep`.
- Then `S12/budget.py` → `$R12/budget_seconds`.

**Resume.** Restart only the seeds that have no `done.json` (rc 0). A partial seed dir is moved to
`$R12/aborted/` and logged.

---

## T14 — P-wm × 3 (Claude)

- `bash S12/train_batch.sh pwm` (wall-clock budget = `budget_seconds`, N=1024, 16 steps, CUDA).
- After each seed, record from `rollouts.csv` the final-rollout implausible rate (P6) and the update share
  (P5).

**Resume.** As T13.

---

## T15 — B-wm × 3 (Claude; first to drop)

- `bash S12/train_batch.sh bwm`. Skipped when B-wm is dropped (T8 failure or the drop rule).

---

## T16 — checkpoint flights on C (Claude)

- Build a list of every `ckpt-t*` and `ckpt-final` of every run (plus P-sim `ckpt-n*`, the first to drop
  after B-wm).
- `bash S12/fly_batch.sh list 6`, only after T15 ends.
- Run `check_flight.py` on each.

**Resume.** `fly.sh` refuses existing outputs (exit 3), so rerunning the batch fills the gaps.

---

## T17 — fresh flights, offset 420000 (Claude)

- Flights:
  - `fresh/psim-s{0,1,2}`, `fresh/pwm-s{0,1,2}`, `fresh/bwm-s{0,1,2}` (if run);
  - `fresh/gru-A` (`mpc`, dropped third);
  - `fresh/gru-B` (`mpc+subgoal`; skipped under the fallback).
- 150 courses each, 1420000–1420149.
- Run `check_flight.py` on each.

---

## T18 — score, results, gates, merge (Claude)

1. `$PY $S12/score12.py` → `$R12/score.json`, `curves.csv`.
2. Write `docs/phases/12-dream-speed/results.md`:
   - P0–P7 verdicts, each with its number and source file;
   - D0 and P1;
   - learning curves (gp vs wall-clock, all arms);
   - fresh success/collision/gp table with paired per-course comparisons;
   - simulator transitions both ways;
   - Deviations;
   - at most 5 figures (CLAUDE.md), made by `S12/figures.py`.
3. **Goldens and versions:** `bash S12/t0_goldens.sh ~/p12-smoke/t18`; `golden_same.py` exits 0 for both
   pairs against `~/dreamnav-golden/p12`. The SB3/gymnasium/torch versions equal the T0 record.
   **Full gates:** `bash S12/pytest.sh` all green (count = T0 + every phase 12 test); Windows
   `ruff check dreamnav tests scripts --statistics` ≤ 195 and clean on every touched file.
4. Append the Part 21 outcomes (`S12/add_part21_outcomes.py`, CRLF).
5. **Commit and merge.**
   - Commit with `Phase 12 T18: results, Part 21 outcomes`.
   - Then `git checkout main && git merge --no-ff yikai-dream-speed -m "Merge phase 12 dream-speed"`.
   - **Do not push.**
6. **Handoff:** the memory note `dreamnav-phase-12-dream-speed.md` plus a MEMORY.md line (with the courses
   1420000–1420149 spent), and delete `.claude/continuation.md` if present.

---

## Time (estimates)

| Block | Estimate |
|---|---|
| T0–T9 | about a day of delegation and review |
| T11 | 15 min |
| T12 | 15 min train + 2 min fly |
| T13 | 2 h |
| T14 | 2 h |
| T15 | 2 h |
| T16 | ~13 flights × 9 runs × ~1 min, plus P-sim `ckpt-n*` 30 flights, at J=6 → ~30 min |
| T17 | 9 policy flights (a few min each) + 2 MPC flights (~13 min each) |
| Total machine time | about 9–11 h, matching spec §6 |

## Deviations (pre-declared; extend as they happen)

1. **`train_ppo` is not given `vec="subproc"`.** Its `TrainingLayouts` is a local class, which
   `SubprocVecEnv` cannot pickle. A new module-level harness (`dreamnav/speed.py::train_speed`) carries the
   §3.1 settings instead, and the phase 05 trainer stays byte-identical.
2. **Checkpoint labels are grid minutes; saves happen at the first env step at or after the grid time.** A
   PPO update in progress is not interrupted, so `wall_seconds` in `training.json` is the true time of the
   save. Crossing uses the grid label. Save time is excluded from the clock; setup time is charged.
3. **The S0 run is not reused as P-sim seed 0** (spec §3.3 item 3 option not taken).
4. **The implausible step pays a flat −20** (not the formula plus −20).
5. **The burn-in obs at a leg's first logged step uses `positions[0]` (= `env.start`) for t = 0**, while
   `RouteSubgoalController` sees `info["position"]` from reset. These differ only by PyBullet's reset
   placement (≤ 1e-6 m); this is checked by `test_logged_positions_give_distance_before` for t ≥ 1.
6. **Ruff gate = no new violations** (195 pre-existing at 32322e0, per-file baselines in Conventions);
   ruff is run with the Windows binary.
7. **DreamVecEnv reward tolerance.** Spec §5 asks for 1e-6 between the dream reward from the logged next
   observation and the logged env reward. That is tested at 1e-6 on `dream_reward` itself (T1). The T2
   zero-error *replay* through `DreamVecEnv` uses 1e-4, because its imagined position is accumulated in
   float64 from float32 observation deltas.
8. **B-wm survival includes the soft arrival.** Spec §3.2 defines S_t = ∏(1 − risk). T8 uses
   S_t = ∏(1 − risk)(1 − soft arrival), so steps after a (soft) arrival stop counting, matching the
   episode end at arrival in `DreamVecEnv`.
9. **Critic tail.** V(ŝ_H) is differentiable in ŝ_H (critic parameters frozen during the policy loss), as
   the spec §3.2 objective is written; rev 1's `.detach()` was a deviation and is removed.
10. **StartWindows setup** is charged to P-wm/B-wm wall-clock (setup_seconds); crossings are also reported
    with setup excluded.
11. **Scenario of logged episodes** comes from the directory's `manifest.json` when the npz has no
    `scenario` key (`data/flights-challenge`, `data/flights-local`).
12. **T3 collision (not a Qwen failure).** A duplicate T3 agent ran concurrently in the same tree (~18:58–19:01)
    and rewrote `S12/t3_block.md`, `t3_port.py`, `t3_port.sh`, `t3_mutants.sh` at 19:01; its own `qwen_run.sh` launch
    was refused ("data/ or runs/ differs from HEAD", because the live run had parked them) and briefly overwrote
    `t3_qwen.log`. The duplicate was killed. Checked afterwards: `tests/test_goal_progress.py` is byte-equal to
    this plan's T3 test block and to `S12/t3.sha` (fixtures too); `plan.md` had no edits; the port/mutant scripts are
    content-identical; the rewritten block agrees with the plan (it added only a skip for missing npz keys). The
    diff that landed matches the original block line for line (its help string, `closest` variable, no key skip),
    so the live run read the correct block. The run was kept, not re-delegated. data/ and runs/ were restored
    equal to HEAD; `p12-parked` is empty.
13. **T3 mutant 3 is equivalent.** `seg` contains `seg[0]`, so `closest ≤ d0` always holds and `max(0, d0 − closest)`
    equals `d0 − closest`. No test can kill it, so it does not block T3 (the "surviving mutant blocks" rule
    assumes a killable mutant). The clamp stays to match the reference.
14. **T5 smoke 3 budget 90 s -> 180 s (grid 2)** (decided by main, 2026-12-03): P-wm setup is 96 s (StartWindows), so a
    90 s budget stopped at the first step and could not test the budget stop; setup stays charged per spec,
    ex-setup crossings reported as planned.
15. **T5: `torch.set_num_threads(threads)` runs after `seed_everything(seed)`**, not before as the implementation
    notes list them: `seed_everything` (train.py) sets torch threads to 1, so the plan's order would leave 1 thread.
    The P-sim smoke records `torch_threads` 8.
16. **T5: `train_speed` raises `ValueError("p-wm needs --data")`** when arm p-wm gets no data directory (third check,
    before anything touches `output`). Not in the plan's interface; without it `StartWindows(())` fails obscurely.
17. **T5 P-sim smoke run twice.** The first `S12/t5_smoke.sh psim` died in the script itself (`set -e` from the
    header plus `pgrep -c` exiting 1 before any worker existed), which killed the training with it; no output was
    written. The script was fixed (`set +e`, `|| true`) and rerun; the recorded numbers are from the rerun. The
    known-bad smoke's `rc`/`exists` echo was cut the same way; the missing output dir was checked by hand.
18. **T6 CLI details the plan does not give** (written into `S12/t6_block.md` by Claude): `--world` is optional
    (P-sim needs none); the branch raises `ValueError` for subgoal without `--scenario challenge` and for p-wm
    without `--world` and `--data`, both before any env is built; it calls `torch.set_num_threads(8)` (the CLI
    sets 1 at start; 8 matches `train_speed`); steps 1000 / warm-up 50 / seed 0 are the function defaults, with no
    flags; the json also records `arm`, `scenario`, `subgoal`, `device`, `world`, `setup_seconds` (env
    construction, outside the timed window) and `load`. Two mutants were added (2b, 3).
19. **T8 budget smoke 60 s / grid 1 -> 180 s / grid 2** (decided by main, 2026-12-03, same reason as Deviation 14):
    B-wm setup measured 96.6 s in the 50-iteration smoke (StartWindows, charged to the budget), so a 60 s budget
    would stop after the first iteration and could not test the budget stop. Run at 180 s: setup 97.9 s, wall 180.05 s.
20. **T8: three tests added to `tests/test_bptt.py` by Claude after the delegation** (the plan's 7 literal tests are
    unchanged; `S12/t8.sha` covers the 7-test file the delegate saw). The first mutant run left four survivors:
    - mutant 2 (critic tail detached): the plan's critic-scale test cannot kill it, because the survival factor S_H
      is differentiable in the policy, so scaling the critic changes the policy gradient even with V detached.
      Killed by `test_critic_tail_gradient_reaches_the_policy_through_the_state_alone` (QUIET risk, far starts, so S
      carries no gradient; real code differs by 5.9e-4 between critic scales, threshold 1e-6).
    - mutants 6a/6d (survival dropped from the weights / `S·alive` dropped from the objective) and 6b (alive mask
      dropped): the rewards/weights-vs-`DreamVecEnv` test runs with QUIET risk and no implausible step, where S and
      alive are 1. Killed by `test_objective_is_the_survival_weighted_sum_of_the_recorded_rewards_and_the_tail`
      (risk 0.5 per step: weights 1, 0.5, 0.25, 0.125 and the objective rebuilt from the recorded rewards, weights
      and tail) and `test_an_implausible_step_pays_the_flat_penalty_once_and_zeroes_the_later_weights`
      (`lidar_range=-10` makes every step implausible).
21. **T8 details the plan does not give** (written into `S12/t8_block.md` by Claude):
    - `train_bptt` raises `ValueError("b-wm needs --data")` and `ValueError("b-wm needs --iterations or
      --budget-seconds")` (second and third checks, before anything touches `output`; without the latter the loop
      never ends);
    - `torch.set_num_threads(threads)` after `seed_everything` (as Deviation 15);
    - CLI: `--n-envs` (default 1024) is `n`, `--n-steps` (default 16) is `horizon`; `--arm`, `--budget-transitions`
      and `--every` are left out (`train_bptt` has no such parameters);
    - the per-iteration log is `rollouts.csv` with columns `num_timesteps, elapsed, rollout_seconds, update_seconds,
      loss, critic_loss`; the loss trace goes to stderr at iteration 1 and every 10th;
    - `training.json` keeps every T5 key (`ppo`, `dream_counts`, `dream_max_steps` are null) and adds `bptt`
      (n, horizon, gamma 0.99, lam 0.95, learning rate, device, threads, iterations) and `last_loss`;
    - the critic's TD-λ targets are computed once per iteration from the pre-update critic, the MSE is unweighted,
      minibatches are a fresh `torch.randperm` split in 4 per epoch;
    - the burn-in length 5 is a literal in `bptt_rollout` (its signature has no `burn_in`); the objective is float64
      (positions are float64, as in `DreamVecEnv`);
    - `dream.py` imports `GRID_MINUTES`, `CheckpointClock`, `load_info` from `speed.py` at module level (`speed.py`
      imports `dream.py` only inside functions, so there is no cycle).

22. **T9 tooling details the plan does not give:**
    - refusal 9 keeps the plan's pattern verbatim but drops processes whose `comm` is `pgrep`: in `fly_batch.sh`'s
      parallel flights a sibling's own `pgrep` carries the pattern in its command line and matched it (first live
      batch: 2 of 3 flights refused 9);
    - `fly.sh` under `fly_batch.sh` (`FLY_BATCH=1`) checks training processes only (`-m dreamnav .*(train-speed|train-bptt)`),
      so J flights can run side by side; `fly_batch.sh` itself refuses 9 on the full pattern before starting;
    - validation hooks: `GUARD_ONLY=1` exits 0 after every guard passed; `PRED_FILE` replaces `S12/PRED` only to make the
      guard stricter (an ancestor of HEAD is refused 6 outright);
    - P-sim runs get no `--data` (unused by P-sim; P-wm/B-wm get `$DC`/`$DS`); `fresh/gru-A`/`gru-B` add `--step-log`
      as p11's `gru-B-seed0` route did (the stop table only logs for `mpc`/`mpc+subgoal`);
    - `fly_batch.sh` moves an existing output that fails `check_flight.py` to `$R12/aborted/` and reflies it;
    - `score12.py` refuses to overwrite `score.json` (3) unless `--rescore`, and refuses (4) a run whose ckpt-final is not
      its last point by `wall_seconds`;
    - aggregation the rules module does not define (flagged for T18, not decided by the rules): P1 is judged on the
      throughput files of the trained task; P3/P4 use mean success/collision counts over the 3 seeds of 150 courses; P5 and
      P6 are judged on the median over P-wm seeds of `update_seconds/wall_seconds` and of last-row
      `implausible/episodes`, with every seed reported (P5 also reports update/(rollout+update)); P7 uses
      `imagined_transitions` of the crossing checkpoint (the first point of the pair). Aggregation choices (P3/P4 mean over seeds out of 150; P5/P6 median over P-wm seeds; P7 at the crossing checkpoint) confirmed by the user 2026-12-03, before any training data existed.

## Notes for the reviewer

- **The reward cannot be tested from the datasets** (no rewards logged). Hence the recorded fixture with
  `rewards` and `distance_before`.
- **The zero-error `ReplayModel` is the load-bearing test of the state bookkeeping.**
  - It re-expresses the logged next observation against whatever goal was fed:
    `pred[41:44] = fed[41:44] − Δposition`.
  - So any error in p, w, arc or the subgoal recomputation shows up as a reward or obs mismatch.
- **Batched torch subgoal.**
  - The numpy `subgoal` per env per step would dominate at N=1024, hence `batched_subgoal`.
  - It is equivalence-tested in float64 against the numpy reference, including zero-length segments and
    clamped arcs.
- **Frozen normalisation** must set `var = std² − 1e-8`, because SB3 divides by `sqrt(var + eps)`.
- **Thread counts.** The header's `OMP_NUM_THREADS=1` and the CLI's `torch.set_num_threads(1)` are
  overridden inside `train_speed` / `train_bptt` with `torch.set_num_threads(8)`.
- **Label dict.** `run_episode`'s label dict raises `KeyError` on any new controller name unless it is
  extended (T4).
