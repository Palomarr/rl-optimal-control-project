> 2026-12-04: the "SuperMimic-style" label for B-wm is withdrawn; B-wm is BPTT through the frozen GRU with no model refit. The measurement continues in phase 13 (`docs/phases/13-frozen-gru-speed/spec.md`). The text below is the unchanged pre-registration record.

# Phase 12 — training a policy inside the GRU world model: spec (rev 2, 2026-12-03)

**Approved by the user 2026-12-03 (see Decisions 2026-12-03).** Branch `yikai-dream-speed` from local main b89277b. Never push to origin.
- Rev 2 folds the adversarial review (§9).
- The main changes are: subgoals are recomputed inside the dream from the course's A* path; the target and
  crossing rule are smoothed; both arms get identical PPO update settings on the same device; and observation
  normalisation is fixed to real-data statistics.

Context: TA feedback 2026-12-03 says to keep the GRU, run no more transformer phases, and centre the project on
**training speed from the learned model**. The paper to follow is SuperMimic (arXiv 2610.28480v3); notes are in
`../_scripts/p12/supermimic-notes.md`.

## 1. Question

How much faster can a navigation policy be trained inside the frozen GRU world model than in the PyBullet
simulator? Speed is measured as wall-clock and simulator transitions to a fixed success level on real
courses. Does a policy trained this way still fly real courses as well as PPO trained in the simulator?
A second, droppable question: does SuperMimic-style training (backprop through imagined rollouts plus a
critic) reach the same level with fewer imagined steps than PPO in the model?

## 2. Evidence (opened this session; re-checked by the review)

### 2.1 What exists
- **PPO in the simulator only.** `dreamnav/train.py::train_ppo(config, output, transitions, seed, n_envs=4)`:
  - SB3 `PPO("MlpPolicy")` with pi and vf both [256,256], on `DummyVecEnv` (sequential).
  - `VecNormalize`: observations only, clip 10.
  - `n_steps = max(32, min(1024, T//n))`, batch 64, lr 3e-4, `device="cpu"`.
  - It is flown by the `"ppo"` branch of `dreamnav/evaluate.py::Controller`. That branch loads
    `checkpoint.parent/"training.json"` (`env_config`, `train_transitions`) and
    `checkpoint.parent/"vecnormalize.pkl"`.
  - The repo has no PPO-in-model, imagined-rollout or BPTT code. `yikai-ppo-budget` is fully merged into main.
- **Phase 05 PPO** (`docs/phases/05-closed-loop-fixes/results.md`), challenge, observation-only, on val
  1350000–1350074:
  - 400k: 789 s, **0/75** (25 C / 50 T).
  - 2M: about 77 min per seed, **0/75** for every seed (51/24, 44/31, 37/38 C/T). The curves plateau at about
    400–500k.
  - On the same courses, controller A got 12/75 and arm B got 67/75.
  - On the sparse scenario, phase 03 E14 got PPO at 200k to 30/30 *(to be re-cited exactly in the plan)*. In
    the phase 05 exploratory checks, controller A got 75/75 on sparse 1350000–1350074.
- **Environment** (`dreamnav/env.py::DreamNavEnv`, `dreamnav/config.py::EnvConfig`):
  - PyBullet with `DSLPIDControl`. Rates: 240 / 60 / 10 Hz. `max_steps=600`.
  - `EnvConfig.scenario` defaults to `"sparse"`. On sparse, `env.paths` is None.
  - Observation, 44-d:
    - lidar [0:32], ray-capped at `lidar_range` 5.0;
    - velocity [32:35], Euler angles [35:38], angular velocity [38:41];
    - goal minus position [41:44] for the current waypoint.
  - Action: 4-d in [-1,1].
  - Reward (`DreamNavEnv.step`): 5·progress − 20·collision − 0.03·‖a_t − a_{t−1}‖² − 0.1·max(0, 0.3 − min lidar) −
    0.01 + 5·reached.
    - Progress and `reached` are measured against the **true current waypoint** (`old_goal`).
    - Only the proximity term uses lidar.
  - One PyBullet client per env: no batching and no GPU path.
- **World model** (`dreamnav/model.py::GRUWorldModel`):
  - Encoder 44→128→64, then GRU(68→128).
  - Heads: `delta`, `collision` logit and `lead`. There is no reward or termination head.
  - The planner computes reward analytically (`dreamnav/planner.py::CEMPlanner._member_rollout`), using
    calibrated risk, an arrival test at 0.3 and a plausibility mask.
  - The model never switches waypoints.
  - Calibration (`calibrate.log`): a=0.708, b=−2.424, in the teacher-forced regime, fit on one-step val data.
    Phases 07–09 found that imagined-regime risk differs.
- **Differentiability.** `_member_rollout` has no `no_grad`; only its callers run under
  `@torch.inference_mode()`. Two complications:
  - On CUDA, cuDNN GRU backward requires `model.train()`. The model has no dropout, so `train()` is
    behaviour-neutral.
  - `nan_to_num` and the hard arrival mask are non-smooth.
- **Default GRU:** `runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt`.
  - It trained in 1529 s on 400,242 train transitions, plus 60,322 val transitions used for early stopping and
    calibration.
  - Its data sources are flights-local and mpc-train-sparse (sparse) plus flights-challenge and
    mpc-train-challenge (challenge, 200,130 transitions).
  - Logged episodes (`dreamnav/data.py::save_episode`) store raw observations, so obs[41:44] is the true
    waypoint vector. They also store `layout_id`, positions, goals and actions.
  - `data.segments()` splits episodes at `goal_changed`. On flights-challenge/train, segment lengths are
    41/61/93 steps (p10/50/90), none shorter than 6, and legs are 2.2/2.5/3.5 m.
- **Route subgoals** (`dreamnav/route_subgoals.py`):
  - `subgoal(path, waypoint, position, start_arc, lookahead=0.8)` moves every step.
  - `RouteSubgoalController.act` overwrites obs[41:44] with `current_subgoal − position`, using
    `PRIVILEGED = ("map A* path", "true position")`.
  - `RouteSubgoalController.__init__` raises unless the name is `"mpc+subgoal"`, so no policy controller can
    use subgoals today.
  - Paths are recoverable offline from `layouts.challenge_layout(layout_id)["paths"]`.
- **Compute.** WSL has an RTX 4090 and 24 cores. Torch 2.15.0+cu132 is installed.
- **Spans.** Every id up to 1410149 is spent. 1420000–1420149 is free (absent from `data/planned-ranges.json`
  and `seed-ranges.md`). 1950000 is the val smoke block.
- **Arm B on the last fresh span:** `gru-B` got 128/138/141 out of 150.

### 2.2 What SuperMimic does that matters here
- The world model is a deterministic MLP, refit **every iteration on current-policy data** from 4096 GPU sim
  envs.
- The policy is trained by BPTT through the frozen model for **H=32** with a soft survival weight and a critic
  bootstrap (GAE 0.95/0.99).
  - Gradients are clipped to a global norm of 1.0, then element-wise to 0.1.
  - Without the critic, training fails at H ≤ 16.
- Speed claims:
  - It matches PPO-in-model's best return with about 64× fewer imagined steps.
  - The model is more than 10× faster than the simulator.
  - It beats PPO in the simulator in wall-clock.
- The paper does not report a no-refresh ablation or any seed variance.

**What this phase can and cannot copy.**
- It copies policy training inside a learned model and the speed accounting.
- It cannot copy the online refit loop, because our simulator has no GPU path. That loop is a phase 13
  candidate.
- Phase 12 uses a **frozen, offline** model, a variant SuperMimic does not test.

## 3. Scope

### 3.1 Fixed set-up
- **Model:** GRU seed 0 (path above), frozen, with the calibration constants from the checkpoint.
- **Policy:** MLP, pi and vf [256,256], on the 44-d observation in the S0-chosen task variant (§3.3).
- **Observation normalisation, identical in both arms:**
  - a fixed `(obs − mean)/std` using the GRU's `mean`/`std` buffers (real-data statistics), clip 10;
  - no running `VecNormalize` update;
  - the frozen stats are saved as `vecnormalize.pkl` with `training=False`, so the existing `"ppo"` loader works.
- **PPO settings, identical in both arms** (pre-registered):
  - 16,384 transitions per rollout: P-sim 16 envs × 1024 steps, P-wm 1024 envs × 16 steps;
  - batch 512, 10 epochs, lr 3e-4, otherwise SB3 defaults;
  - **PPO updates on CUDA in both arms**.
  - This differs from phase 05 (batch 64, CPU); the change is disclosed in §3.5.
- **Seeds:** 3 per arm (0, 1, 2).
- **Load control:**
  - Arms and seeds run **sequentially**, one training process at a time.
  - `torch.set_num_threads(8)` in every arm.
  - `nproc`, the thread count and the number of concurrent processes are recorded in each `training.json`.

### 3.2 Arms
| Arm | Trains in | What is new |
|---|---|---|
| **P-sim** | PyBullet, SB3 PPO | `train_ppo` gains `vec="subproc"` (`SubprocVecEnv`, 16 workers), the §3.1 settings and the task wrapper. Budget: 2M transitions per seed. |
| **P-wm** | GRU dream, SB3 PPO | A new `dreamnav/dream.py::DreamVecEnv` (an SB3 `VecEnv`, N=1024, CUDA). Budget: wall-clock equal to P-sim's median wall-clock at 2M. |
| **B-wm** *(droppable, stage 2)* | GRU dream, BPTT + critic | A new `dreamnav/dream.py::train_bptt` and a `"policy"` / `"policy+subgoal"` controller for a torch MLP. Same wall-clock budget. |

**Task wrapper (`dreamnav/route_subgoals.py::SubgoalObservation`, a `gym.Wrapper`)** — used only under the
challenge + subgoal variant:
- It is built inside each `SubprocVecEnv` worker.
- It reads `info["position"]`, `info["waypoints_reached"]` and `env.unwrapped.paths`.
- It recomputes the substitution exactly as `RouteSubgoalController` does, resetting the arc on each leg
  change.
- New controllers `"ppo+subgoal"` and `"policy+subgoal"` apply the same substitution at flight time, as do
  matching CLI choices.
- Reward is **not** changed: progress and the +5 stay on the true waypoint, as in `env.step`.

**`DreamVecEnv` state per env:** GRU hidden h, last predicted raw observation, previous action, true waypoint
w, the leg's A* path and arc (challenge only), imagined position p = w − pred[41:44], and step count.
- **Start states:** windows drawn from the training split of the datasets for the task scenario.
  - Challenge: flights-challenge and mpc-train-challenge.
  - Sparse: flights-local and mpc-train-sparse.
  - Windows lie inside one `data.segments()` segment, with ≥ 5 logged steps before the start.
  - h is warmed by a 5-step burn-in on the logged observations and actions.
  - The previous action is the logged a_{t−1}.
  - w, the path and the arc come from `challenge_layout(layout_id)` plus the logged goal and position.
- **Step** (all on GPU), given policy action a:
  1. Feed the GRU the **substituted** observation (subgoal − p in [41:44] under the subgoal variant, as arm B
     feeds the planner).
  2. Predict.
  3. Rebuild the true-waypoint vector as w − p'. Raw predicted [41:44] is relative to whatever goal was fed,
     so p' = goal_fed − pred[41:44].
  4. Recompute the subgoal from (path, w, p', arc).
- **Reward:** the env formula. Progress and the +5 use ‖w − p‖ before and after the step; Δa uses the stored
  previous action; proximity uses predicted lidar; −0.01 per step.
- **Termination:**
  - Collision: a Bernoulli draw from the calibrated risk ends the episode with −20.
  - Arrival: ‖w − p'‖ < 0.3 ends the episode with +5. A dream episode is one leg, and hand-over is not
    practised.
  - **Implausible step:** treated as **terminated with −20**. It is not a free exit, and its rate is logged per
    rollout.
  - 100 steps: truncated.
- **SB3 contract:**
  - The env auto-resets on done.
  - `info["terminal_observation"]` is set on every done.
  - `info["TimeLimit.truncated"]=True` is set on the 100-step truncation only.
- **Pre-flight sanity check (D0).** Before any training, replay 2,000 logged challenge windows with the logged
  actions through `DreamVecEnv` and compare the dream crash rate per step with the logged collision rate. The
  result is reported, not gated. It covers the teacher-forced Platt constants used in the imagined regime
  (§3.5).

**`train_bptt`:**
- Policy: deterministic tanh MLP [256,256]. Critic: MLP (256,128).
- Rollouts: H=16, N=1024, from the same start states, through the same state and subgoal bookkeeping.
- Soft survival S_t = ∏(1 − risk) replaces the Bernoulli draw.
- Arrival is smoothed: σ((0.3 − ‖w − p‖)/0.05).
- Objective: ∑γ^t r_t S_t + γ^H S_H V(ŝ_H).
- Critic: TD-λ targets (0.95, 0.99), 5 epochs × 4 minibatches.
- Policy gradients: clipped to a global norm of 1.0, then element-wise to 0.1. Adam β (0.9, 0.95), lr 3e-4.
- The GRU is in `train()` mode with `requires_grad_(False)` (needed for cuDNN backward).

### 3.3 Stage S0 — task variant (gate; spent check set C = val 1350000–1350024)
1. P-sim with challenge + subgoal, 400k transitions, seed 0, flown on C (25 courses).
   **If ≥ 5/25 succeed, the task is challenge + subgoal for every arm.**
2. Otherwise the task falls back to **sparse, observation-only**, with no subgoals (`paths` is None).
   - The sparse task is known to be learnable: E14 gave 30/30 at 200k, and controller A got 75/75 on these
     courses.
   - Ceiling rule: T is capped at 23/25, so a near-ceiling plateau still gives a crossing time.
3. S0 reuses its 400k run as P-sim seed 0's first 400k only if the settings are identical. Otherwise it is
   discarded.

### 3.4 Measurement
- **Checkpoints:**
  - Every arm uses one geometric wall-clock schedule: 1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90 and 120 min. P-sim
    also saves every 200k transitions, for its curve only.
  - Each checkpoint goes in its own directory, holding `ppo.zip` (or `policy.pt`), the frozen
    `vecnormalize.pkl` and a `training.json` with `env_config`, wall-clock, simulator transitions, imagined
    transitions, the env-time/update-time split and load info.
  - Every checkpoint is flown on C after training ends, so flight time is never charged to training.
- **Target T** = 0.8 × the median over P-sim seeds of the mean of each seed's last 3 checkpoint C-scores
  (rounded up, capped at 23/25).
  - If T < 5/25, the speed comparison is declared **not applicable** and only throughput and fresh-flight
    results are reported.
- **Crossing:** the first wall-clock checkpoint of **two consecutive** checkpoints at ≥ T. The same rule
  applies to every arm. A seed that never crosses is recorded as "> budget".
- **Speed metrics:**
  - wall-clock to crossing (on the wall-clock grid only);
  - simulator transitions to crossing, for P-sim;
  - for the dream arms, simulator transitions **two ways**:
    - marginal: 0;
    - total: 460,564 world-model transitions (train + val), plus 1529 s of world-model training and the
      calibration time;
  - imagined transitions to crossing, for the dream arms.
- **Throughput (P1):** env-step-only transitions/s, timed over 1,000 steps after a 50-step warm-up, with
  random actions. PyBullet uses 16 subprocesses; `DreamVecEnv` uses N=1024 with `torch.cuda.synchronize()`.
  Per arm, the env-time and update-time shares of training wall-clock are logged.
- **Confirmation flight:** fresh span **1420000–1420149** (`--layout-offset 420000`), registered before any
  flight. On the same 150 courses, fly:
  - each arm's final checkpoint per seed;
  - controller A (`mpc`, GRU seed 0);
  - arm B (`mpc+subgoal`, GRU seed 0).

### 3.5 Disclosed narrowings
- The model is **frozen and offline**: there is no refit on policy data. This is a departure from SuperMimic's
  core loop.
- The model data were collected by other controllers. Totals are always reported next to marginal counts.
- **Single-leg dreams.** The dream never practises waypoint hand-over. Real flights have several legs.
- **Collision draws use teacher-forced Platt constants** in the imagined regime, which phases 07–09 showed to
  be miscalibrated. D0 measures the size of the error.
- **PPO settings changed from phase 05:**
  - batch 64 → 512;
  - CPU → CUDA;
  - 4 sequential envs → 16 subprocesses;
  - running VecNormalize → fixed statistics.
  Phase 05's numbers are therefore context, not a baseline.
- P-wm's rollout length is 16 steps per env against P-sim's 1024. GAE truncation at 16 steps is bootstrapped.
- There is no hyperparameter tuning. One GRU seed is used in the dream, with 3 policy seeds per arm.

### 3.6 Set-aside ledger
- GPU-batched simulator and online model refit (SuperMimic loop): phase 13 candidate.
- Learned reward and termination heads.
- Imagined-regime recalibration.
- Sim-context conditioning.
- Multi-leg dreams.
- Ensembles and transformers (closed per TA feedback).
- Uncertainty penalties against exploitation.
- PPO hyperparameter search.
- A no-critic B-wm ablation.

## 4. Pre-registered predictions (`predictions.md` Part 21, committed before S0 and D0)
- **P0 (S0).** P-sim with challenge + subgoal reaches ≥ 5/25 on C at 400k.
- **P1.** `DreamVecEnv` env-step throughput is ≥ 200× PyBullet's 16-subprocess throughput, measured by the
  §3.4 method.
- **P2.** P-wm crosses T in ≤ 1/3 of P-sim's wall-clock to crossing (median over 3 seeds; a "> budget" seed
  counts as budget). It is falsified if the ratio is > 1/3, or if ≥ 2 P-wm seeds are "> budget".
- **P3** (applies only if P-sim's fresh mean is ≥ 30/150). P-wm's fresh mean success is ≥ P-sim's mean − 15.
- **P4.** P-wm's fresh mean collisions are ≥ P-sim's (model exploitation).
- **P5.** PPO updates take ≥ 50% of P-wm's training wall-clock. The dream speed-up is then bounded by update
  cost, not the env.
- **P6.** The implausible-exit rate is ≤ 5% of P-wm episodes in the final rollout.
- **P7 (B-wm, if run).** B-wm crosses T with ≥ 10× fewer imagined transitions than P-wm (median).

## 5. Acceptance and gates
- `pytest` is green and `ruff` is clean after the last change. Every test below must be shown failing first.
  - **Dream reward:** on a logged real challenge transition, the `DreamVecEnv` reward computed from the
    **logged** next observation (zero prediction error) equals the logged `DreamNavEnv.step` reward to 1e-6.
  - **Subgoal wrapper:** `SubgoalObservation` substitution equals `RouteSubgoalController`'s substitution step
    by step on one smoke course.
  - **Batched step:** the N-batched GRU step equals N single `model.step` calls.
  - **SB3 contract:** on a forced 100-step truncation, `terminal_observation` is set and SB3's rollout buffer
    applies the bootstrap. A collision is not bootstrapped.
  - **Implausible step:** ends the episode with −20.
  - **Checkpoints:** a timed-checkpoint directory loads through `Controller("ppo"/"ppo+subgoal")` and flies one
    smoke episode.
  - **B-wm:** gradients are finite and non-zero on the policy parameters, **on CUDA** when available.
- Registers: the fresh span is registered before flights, and Part 21 is committed before S0 and D0.

## 6. Compute (estimates)
- P-sim at 2M with 16 subprocesses is about 30–45 min per seed. The 3 seeds run sequentially, so about 2 h.
- P-wm and B-wm get the same wall-clock per seed, sequentially, so about 2 h each.
- Checkpoint flights on C take about 1 min each (about 13 per seed per arm).
- Fresh flights take about 13 min per MPC arm and a few minutes per policy arm.
- Total about 9–11 h of machine time.

## 7. Live-smoke checklist (real WSL)
1. D0 replay on 200 windows prints the dream and logged crash rates.
2. P-wm for 20k imagined transitions, then a `ppo(+subgoal)` flight on 5 episodes with `SMOKE=1` (offset
   950000). It must produce a non-empty `episodes.csv`.
3. P-sim with 16 subprocesses for 20k transitions. All 16 PyBullet clients start and exit (no orphans in
   `ps`).
4. Throughput probe (P1) for both environments.
5. If B-wm runs: 50 iterations on CUDA with a finite loss, then a `policy(+subgoal)` flight on 5 episodes.

## 8. Risks
- **Model exploitation** (P4). The implausible = −20 rule and the D0 check limit and expose it.
- **Start-state coverage.** Only states the MPC and flight data contain are covered.
- **Imagined-position drift.** p is integrated from predicted goal vectors, so over 100 steps it can drift
  from the true position. The subgoal is then computed from a wrong position, the same as in arm B's own
  rollouts.
- **Update-bound speed-up (P5).** If PPO updates dominate, the dream's env speed does not reach wall-clock;
  this is reported as a finding.
- **BPTT instability.** If BPTT is unstable in the smoke, B-wm is dropped.

## 9. Review fold (rev 2, adversarial review 2026-12-03)
The review confirmed the §2 numbers, symbols, reward weights, spans and phase 05 results. These findings were
folded:
- **#1, #2 (blocker):** a fixed dream goal trained a different task. Fixed by tracking the imagined position
  and true waypoint, recomputing subgoals from the A* path, and paying reward on the true waypoint.
- **#3:** start-state windows were not limited to the task scenario. Fixed: scenario-matched windows inside
  segments.
- **#4:** Δa was mis-described. Fixed: a previous-action buffer.
- **#5:** the SB3 auto-reset/bootstrap contract was unstated. Fixed: contract spelled out, with a test.
- **#6:** the implausible step was a free exit. Fixed: it is terminal with −20 and logged (P6).
- **#7:** T was a biased maximum. Fixed: plateau-based T, a 2-consecutive-checkpoint crossing rule and a
  floor of 5.
- **#8:** checkpoint grids differed between arms. Fixed: one geometric wall-clock grid for all arms.
- **#9:** the comparison measured CPU update cost. Fixed: identical PPO settings on CUDA, the env/update split
  logged, and P5 added.
- **#10:** concurrent seeds inflated P-sim's wall-clock. Fixed: sequential runs, capped threads, load
  recorded.
- **#11:** no controller could fly a subgoal policy. Fixed: `SubgoalObservation` plus the `ppo+subgoal` and
  `policy+subgoal` controllers.
- **#12:** checkpoints could not be loaded. Fixed: per-checkpoint directories.
- **#13:** normalisation stats would be learned on dream observations. Fixed: frozen real-data stats in both
  arms.
- **#14:** cuDNN backward needs train mode. Fixed: `train()` mode and a CUDA grad test.
- **#15:** Platt constants are teacher-forced. Disclosed, with the D0 check.
- **#16:** the fallback was mis-named. It is now named sparse, cites E14 and has the ceiling rule.
- **#17:** P3 is now conditional.
- **#18:** P1 is now 200× with a fixed timing method.
- **#19:** the total now includes the val transitions.
- **#20:** wording fixed.
- **#21:** failable tests added in §5.

## 10. Open questions for the user (consolidated)
1. **Scope:** P-sim vs P-wm only, or also B-wm (SuperMimic-style)? *Recommended: both, with B-wm sequenced last
   and dropped first.*
2. **Task variant:** do you accept challenge + subgoal (privileged A* path and true position, the same as arm B)
   as the S0 first try, with sparse observation-only as the fallback?
3. **PPO settings:** do you accept identical PPO settings for both arms, with batch 512, CUDA updates, 16
   simulator envs and frozen real-data normalisation? This departs from phase 05's batch 64, CPU, 4 envs.
   *Recommended: yes. Otherwise the comparison measures update cost, not the environment.*
4. **Accounting:** report dream-arm simulator transitions as both marginal (0) and total (460,564 transitions
   plus world-model training time)?

## Decisions 2026-12-03 (user; binding, overrides §3–§7 where they differ)
- **Q1 scope:** B-wm is IN (sequenced last, dropped first if needed).
- **Q3 PPO settings:** approved as §3.1 (batch 512, CUDA updates, P-sim 16 subprocess envs, frozen real-data normalisation).
- **Q4 accounting:** dream-arm simulator transitions reported both ways (marginal 0; total 460,564 + world-model training/calibration time).
- **Q2 task gate and metric (replaces §3.3 thresholds and the §3.4 C-score):**
  - **Metric = straight-line goal progress `gp`** per course: Σ over legs of (start distance to the waypoint − closest distance reached), finished legs counted in full, divided by Σ start distances; mean over courses. Validated 2026-12-03 on 177 challenge flights / 19,650 episodes (`_scripts/p12/metric_compute.py`, `metric_validation.py`): hover 0.000, success exactly 1.000, Spearman vs success 0.985, observation-only PPO 0.17–0.23 vs plain MPC 0.43–0.46 on 1350000–1350049 (gap 4.3 SE at n=50). Route progress rejected (hover 0.047, weakest separation, prior seed z was a wander-credit artefact).
  - **Check set C = val 1350000–1350049 (50 courses, spent).**
  - **S0 gate:** P-sim challenge+subgoal at 400k passes if `gp` ≥ **0.35** on C (≈ 8% success by the low-regime fit; 2.5 combined SE above the PPO floor 0.23). Else fallback to sparse observation-only (ceiling rule: T capped at 0.92 `gp`). P0 restated: "S0 challenge+subgoal `gp` ≥ 0.35".
  - **T and crossing** use `gp` (T = 0.8 × median over P-sim seeds of the mean of each seed's last 3 checkpoint `gp`; if T < 0.35 → speed comparison not applicable). Seeds compared paired on the same courses. Env return is a secondary curve; course success on the fresh 150 remains the headline.
  - Limits disclosed: `gp` not yet shown to rise with training (no intermediate checkpoints existed); a fly-straight-and-crash policy scores ≈ 0.2; 0.35 calibrated on non-subgoal flights.
- Spec approved by the user 2026-12-03.
