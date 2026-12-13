# Phase 12r — faithful SuperMimic reproduction (rev 5, E5 lidar/reward bounds, G5 contact pose)

Branch `yikai-supermimic` off main b89277b. Replaces the stopped phase 12 (`yikai-dream-speed` 9b43f25, kept as a record, not merged). Old docs `docs/phases/12-dream-speed/` stay.

**Rev 3 change (user decision, 2026-12-04).** Training moves from CPU PyBullet to our own batched torch simulator on the GPU, which the TA's 2026-12-03 feedback asked for: "at some point it'll make sense to also run the simulator during training to distill it better into your world model. When that time comes, you should use a GPU-accelerated simulator." SuperMimic's online refit is that point. The phase now has two parts, each with its own plan, gates and merge:
- **Part 1 (§P1):** the GPU simulator `dreamnav/gpusim/` and an equivalence gate against PyBullet. Part 2 does not start until Part 1 passes its gate and merges.
- **Part 2 (§3–§6):** SuperMimic at the paper's own scale (4096 envs; Q1 resolved as "theirs"), plus a PPO baseline retrained in the GPU simulator. PyBullet stays the reference simulator: selection and final scoring are flown there.

The old Q1 (CPU scale mapping) is withdrawn. Q2 is restated as a GPU-hour budget, and Q8 (the PPO retrain) is new.

**Rev 5 change (user-approved 2026-12-04, after plan review).** The adversarial review of the Part 1 plan found two problems, and rev 5 fixes both. First, Bullet's `getContactPoints` after `aviary.step` reports contacts from the pose before the last substep's integration, so G5 now checks contact on the pose after substep 3 (probe6). Second, Bullet's rays are approximate, so E5's 1e-5 per-channel bound cannot hold on the lidar channels or on reward. E5 now judges the lidar by the E3 tiers and the reward by a residual tolerance derived from the clearance term. E5 also states how `collision_iter` maps to the reference log.

**Rev 4 change (user decisions, 2026-12-04).** Rev 3 is approved and every question in §8 is resolved. The headline changes:
- **Part 2 compute** moves to NYU HPC Cloud Bursting on A100 40 GB GPUs, under a budget of about 250 GPU-hours for all 9 runs (§P2.0). Part 1 still runs on the local 4090.
- **Q7:** the rsl_rl normaliser is pinned exactly (W2).
- **Q4:** the route-progress reset sampler is in scope (R4, G9).
- **Q3, Q5, Q6 and Q8** take the recommended options.

**Deadlines:**
- **Presentation (~2026-12-11):** Part 1 results plus early Part 2 learning curves, labelled preliminary.
- **Report (~2026-12-18):** the full results.

## 1. Why this phase exists

Phase 12 trained a BPTT policy against a **frozen offline GRU** and labelled it "SuperMimic-style". It collapsed: the best checkpoints reached gp .81/.88/.83, but the final ones fell to .16/.13/.16 while the dream objective kept improving. That pattern is model exploitation. The user stopped the phase on 2026-12-04 because it did not test the paper's method.

This phase reproduces SuperMimic's loop exactly. The loop is:

1. Roll out the current policy in the simulator.
2. Store the transitions in a FIFO replay buffer.
3. Refit the world model online.
4. Update the policy with BPTT, using a horizon of 32 and imagined rollouts that start from states drawn from the replay buffer.

The only things allowed to change are the simulator (our torch replica of PyBullet instead of MuJoCo Warp), the hardware, and the adaptations forced by the task (drone navigation instead of humanoid tracking). Every adaptation is listed in §3 and goes to the user in §8. A second arm, kept per the TA's 2026-12-03 feedback, swaps in our GRU as the dynamics network and changes nothing else in the loop.

## 2. Sources

- **Paper:** arXiv 2610.28480v3 (the PDF is in the project root).
- **Code:** `github.com/HybridRobotics/supermimic` at main `5fb92297ab4f` (2026-11-21), read as text through `gh api`; nothing was cloned or run. Paths below are relative to `src/supermimic/`.
- **Their env config:** `HybridRobotics/mjlab_research` (HEAD 379c55e), `tasks/tracking/tracking_env_cfg.py`.
- **rsl_rl:** `leggedrobotics/rsl_rl` tag v5.5.2, `rsl_rl/modules/normalization.py` `EmpiricalNormalization`. It was read as text through `gh api` on 2026-12-04 (Q7) and is pinned in W2.
- **Rule:** where the paper and the code disagree, **the code is reproduced** and the disagreement is listed in §3.2.
- **Review:** the adversarial review of rev 1 raised 22 findings: 3 critical, 12 major and 7 minor. All of them are folded in below.
- **Review of rev 3:** a second adversarial review of the GPU-simulator route raised 24 findings: 3 critical, 11 major and 10 minor. It ran its own read-only PyBullet experiments on contact response, ray-cast error and torque frames. All 24 are folded in below.

## P1. Part 1 — GPU simulator and equivalence gate

### P1.1 What PyBullet does today (measured 2026-12-04; nothing modified)

- **Versions:** gym-pybullet-drones 2.2.0 and pybullet 3.2.7 (WSL venv `~/venvs/dreamnav`).
- **Physics mode:** `DreamNavEnv.reset` (`dreamnav/env.py` `reset`) builds `CtrlAviary` without a `physics` argument, so it runs `Physics.PYB`: no drag, ground effect or downwash.
- **Per physics step** (`BaseAviary._physics`):
  - each motor applies KF·rpm² along link +z at its prop link's origin (±0.028, ±0.028, 0) in the body frame;
  - one z-torque (−T0 + T1 − T2 + T3), with Ti = KM·rpmᵢ²;
  - then `stepSimulation` at 1/240 s, gravity −9.8, 50 solver iterations, no substeps.
- **Motors:** instant response; RPM is clipped to [0, MAX_RPM] and held for the 4 physics steps of each 60 Hz control step.
- **CF2X** (`cf2x.urdf`):
  - mass 0.027, inertia (1.4e-5, 1.4e-5, 2.17e-5), base COM at the origin;
  - kf 3.16e-10, km 7.94e-12, thrust2weight 2.25;
  - collision geometry: one cylinder, r 0.06 and length 0.025, on base_link only. The 5 child links have mass 0 and no collision shapes; their joints have no origin offset, so the motor forces act at the prop links' inertial origins (±0.028, ±0.028, 0).
- **Torque frame:** the yaw torque is applied in LINK_FRAME on link 4 and acts about body z (tested on a drone tilted 90°; a WORLD_FRAME torque differs).
- **RPM range:** the PID's output is 0.2685·PWM + 4070.3 with PWM in [20000, 65535], i.e. [9440, 21666] RPM, so the [0, MAX_RPM = 21,703] clip never binds in practice.
- **Damping:** Bullet's default multibody damping stays on (the line that removes it is commented out in `BaseAviary`). The measured law is quadratic: dv/dt = −v(0.04 + 0.04|v|), for both linear and angular velocity.
- **Gyroscopic coupling:** active. With no torque, ω = (0.5, 0, 5) becomes (0.4416, 0.1210, 4.8850) after 0.1 s.
- **Determinism:** two identical runs match bit for bit.
- **Env step** (`DreamNavEnv.step`):
  - The action is clipped to [−1, 1], then 6 control iterations run. Each one rotates the velocity target by the current measured yaw, updates yaw_target, calls `DSLPIDControl.computeControl(1/60, …)`, and calls `aviary.step` (4 physics steps).
  - Collision is checked after each iteration: any `getContactPoints` on the drone, or the bounds rule. The loop breaks early on collision.
  - **Bullet reports contact from a gap of about 2 mm** (present at 0.002 m, absent at 0.005 m).
  - **Bullet applies a contact response before the env sees the collision.** A CF2X starting 10 mm from a box at 1.5 m/s (no gravity) makes contact at physics step 3, and the solver reverses its velocity in that step (+1.50 → −0.0125 → −0.117 m/s). After 4 steps, when the env checks, x is 0.01195 against 0.02497 in free flight. At 0.5 m/s the drone stops 1 mm short of the wall.
- **Ray casts are approximate.** On 19,142 random rays against 12 boxes, Bullet's `rayTestBatch` differed from an exact slab test by more than 1e-4 m on 0.38 % of rays and by more than 1e-3 m on 0.13 %. The worst errors were 1.2, 3.1 and 4.0 cm, plus one 4.28 m hit/miss disagreement.
- **Lidar:** `rayTestBatch`, 32 rays (elevations ±15°/±45° × 8 azimuths), rotated by the full body rotation, starting 0.09 m out and ending at 5.0 m.
- **Geometry:** axis-aligned boxes only (walls, ceiling, floor box, layout boxes), plus `plane.urdf` at z = 0.

### P1.2 What the GPU simulator implements (`dreamnav/gpusim/`)

All tensors are batched over envs; layouts are padded box tensors with masks. The dtype is a parameter: the gate runs in fp64 and fp32, and training uses fp32 only if fp32 passes the gate (otherwise fp64, disclosed). fp64 runs at about 1/64 of fp32 speed on the local 4090, but at about 1/2 on the A100 used for Part 2 training.

**Precision is pinned inside the simulator.** It does not inherit global flags: no TF32 (local matmul precision 'highest', or elementwise math), and it always runs outside autocast. Part 2 turns on TF32 and bf16 autocast for the learners (paper Fig. 5: "the world model runs at the TF32 precision used in SuperMimic's training"), so a test runs E3 and E5 under the exact global flags and autocast state of the training process.

**Contact response is not modelled.** The replica detects contact but does not reproduce Bullet's contact response. Collision is terminal, so only the terminal next-state differs from PyBullet. The world model trains on replica data, so the replay is self-consistent, and the mismatch affects only sim-to-sim transfer. Terminal frames are **not** masked from the W5 loss, as in their code (W6 only excludes dones in frames 0..L−2). Disclosed.

**Layout pool.** 20,000 train-split layouts (the id span is registered in the plan) are generated once on the CPU, in parallel, before training. Each reset draws one uniformly. Generating layouts at reset time would stall 4096 envs: `challenge_layout` runs up to 50 attempts with A* routing (`layouts.py`). The pool is identical for S-mlp, S-gru and P-gpu. Disclosed: P-sim drew from 1M train ids (`env.py` L77).

| # | Item | PyBullet source | Replica | Verified by |
|---|---|---|---|---|
| G1 | State | Bullet body state + `DSLPIDControl` members + env fields | pos, quat (xyzw, as PyBullet), world v and ω, `last_rpy`, `integral_rpy_e`, `integral_pos_e`, yaw_target, layout id, goal index, subgoal tracker, step count | E2, E5 |
| G2 | Motors | `_preprocessAction`, `_physics` | clip to [0, MAX_RPM], hold for 4 steps; 4 forces at the arm points along body z, plus the yaw torque; torque = Σ r × F + the z-torque | E2 |
| G3 | Rigid body | btMultiBody, 1/240 s | Newton–Euler with gravity, the gyroscopic term and the measured quadratic damping; semi-implicit Euler. The damping form (vector norm vs per component; world vs body frame) and the quaternion update order are fitted against single Bullet steps | E2 |
| G4 | PID | `DSLPIDControl.computeControl` | a port accurate within the E1 tolerance (CUDA libm differs from glibc by about an ulp, so bit-identical output is not the target). It covers: integral clips; Bullet's `getEulerFromQuaternion` (for `cur_rpy`) and `getMatrixFromQuaternion`; scipy 1.18.1's `from_matrix` / `as_euler('XYZ')` / `from_euler` / `as_quat`; the **unwrapped** Euler rate difference; torque and PWM clips; the mixer; PWM→RPM. The observation's Euler channels follow `BaseAviary._updateAndStoreKinematicInformation` (Bullet's conversion). The `w,x,y,z = target_quat` repack is a harmless no-op that the implementer must **not** "fix" | E1 |
| G5 | Collision | `getContactPoints` after each control iteration | signed distance between the attitude-aware cylinder and every AABB (and the plane), checked once per control iteration, on the pose after physics substep 3, because Bullet's `getContactPoints` after `aviary.step` reports contacts computed before the last substep's integration (probe6). The bounds rule (G6) uses the pose after substep 4; contact when distance < δ. δ is calibrated against Bullet by bisection to 0.1 mm. No contact response (see above) | E4, E5 |
| G6 | Bounds | `DreamNavEnv.step` | the same rule | E5 |
| G7 | Lidar | `_observation` / `rayTestBatch` | slab ray–AABB test (and the plane), same rays, offset and range formula; the convention for an origin inside a box is measured | E3 |
| G8 | Env step, reward, obs, termination | `DreamNavEnv.step` / `_observation` | the same formulas, the 6-iteration loop with early break, the subgoal tracker, truncation at 600 steps, same-step autoreset | E5, E6 |
| G9 | Reset | `DreamNavEnv.reset` | a uniform draw from the pre-generated layout pool (above), the same start pose, PID reset. Part 1 builds only the course-start reset that the gate checks; the R4 route-progress sampler (Q4 a) is added here in Part 2 | E6 |

A **state extractor and restorer** for PyBullet (pose, twist, `last_rpy`, `integral_rpy_e`, `integral_pos_e`, yaw_target) is built in Part 1, because the gate restores GPU-simulator states into PyBullet. W3's round-trip test belongs here: restore an extracted state into a fresh aviary and PID, replay the logged actions, and check that the trajectories match; dropping `last_rpy` must diverge (the known-bad case).

### P1.3 Equivalence gate (pre-registered)

**Reference data:**
- **Logged flights:** fresh PyBullet flights of the P-sim s0 final policy, logged with full state. They use a registered train-split id span that is disjoint from the 20,000-layout training pool and from the evaluation spans, and a test pins the disjointness, so the gate cannot be tuned on training layouts.
- **Stratified synthetic states.** E1, E2 and E4 add these, with at least 500 per stratum, because a good policy rarely reaches the risky branches:
  - every clip branch active: torque ±3200, both PWM bounds, and the integral clips (`DSLPIDControl` L261–269);
  - a yaw crossing of ±π, where the unwrapped D-term saturates;
  - tilt > 30°;
  - box edges and corners, walls, ceiling and plane.

**Tolerances.** They are stated for fp64. For fp32, each continuous metric's tolerance is 10× the measured fp32-replica vs fp64-replica difference on the same samples, measured once and recorded in the plan. The outcome metrics (E4, E6 and the E5 flags) are unchanged in fp32.

- **E1 PID:** on 10k logged states plus the strata, RPM matches with |Δ| ≤ 1e-6·MAX_RPM.
- **E2 One physics step:** from 10k logged states plus the strata, with RPMs drawn from the PID's output range [9440, 21666] and a 10 % tail drawn from the rest of [0, MAX_RPM]. After one step: |Δpos| ≤ 1e-9 m, |Δv| ≤ 1e-8 m/s, |Δω| ≤ 1e-7 rad/s, quaternion angle ≤ 1e-8 rad. **Pre-registered fallback:** if Bullet's internal ordering puts the strict bound out of reach, E2 must still meet 1e-7 m, 1e-6 m/s, 1e-5 rad/s and 1e-7 rad; otherwise the stop rule applies.
- **E3 Lidar, two tiers.**
  - A pilot comes first: it runs on the env's own ray distribution (500 logged states × 32 rays) and diagnoses the gross miss seen in P1.1.
  - The proposed thresholds:
    - |Δrange| < 1e-4 m on ≥ 99 % of rays;
    - < 5 cm on ≥ 99.9 % of rays;
    - gross misses (> 0.1 m) on ≤ 1e-4 of rays, each one inspected.
  - The thresholds are frozen after the pilot and before the gate runs, and the pilot result is recorded in the plan.
  - E3 replaces rev 2's prediction 1.
- **E4 Collision flag:** on 10k states with gaps in [−5 mm, +10 mm] to the nearest surface, plus the strata, the flags agree on ≥ 99.0 %, and every disagreement lies within ±0.5 mm of δ. *(Amended 2026-12-04 by the user, from 99.5 %, before any gate data: T8 measured that Bullet's own closest distance predicts its own contact flag on only 99.8–99.9 % of poses (a fuzzy threshold), and the calibrated replica reaches 99.50–99.58 % with every disagreement within 0.15–0.35 mm of δ, so 99.5 % sits on the noise floor; the ±0.5 mm band rule is kept.)*
- **E5 One env step:** from logged pre-step states with the logged actions (24 physics steps), in two groups.
  - **Non-collision steps (1000):**
    - |Δpos| < 1e-6 m;
    - obs[32:44] (velocity, rpy, angular velocity, goal−pos) within 1e-5 per channel;
    - the lidar channels obs[0:32] are judged by the frozen E3 tiers, because Bullet's rays are approximate (8 of 4,992 rays off by > 1e-5, worst 16.7 mm);
    - reward: |Δr − 0.1·Δc| ≤ 1e-5, where c = max(0, 0.3 − min lidar) is each simulator's own clearance penalty;
    - done is identical.

    **Derivation of the reward bound.** Progress contributes 5·|Δd| ≤ 5·2·1e-6 = 1e-5. Smoothness is identical, because both simulators see the same float32 actions. The collision and success terms are identical, because their flags are checked exactly. That leaves 0.1·Δc as the only other difference, and |Δc| ≤ the largest single-ray |Δrange|. So |Δr| ≤ 1e-5 + 0.1·0.05 = 5.01e-3 within the E3 middle tier.
  - **Collision steps (stratified, ≥ 100):** identical collision, done and reward flags, and the same first-collision control iteration. That iteration is compared as `collision_iter = aviary_steps − 1`, where `aviary_steps` ∈ 1..6 is the number of `aviary.step` calls in the logged env step. The post-contact state is not compared, because the replica has no contact response (disclosed).
- **E6 Closed loop:** fly the P-sim s0 final policy and the early, weak P-sim s0 `ckpt-n0200000` on C (50 courses each) in both simulators. The thresholds below apply to each policy separately. The outcome (success, collision or timeout) agrees on ≥ 48 of 50 courses, |Δ mean gp| ≤ 0.02, and position error after 10 env steps is < 1 cm on ≥ 95 % of courses. C is already spent, so this uses it for validation only. **Amended by A10:** only the 10-step position check gates; outcome and gp are reported.
- **Throughput probe:** transitions/s at 4096 envs in fp32 and fp64 on the local 4090, with no target. It records peak GPU memory, and GPU utilisation sampled once a second through `nvidia-smi`. It is a sanity check only: the iteration count is fixed by the Part 2 timing probe on the A100 (§P2.0).

**Stop rules:**
- If any of E1–E5 still fails after convention fixes, the phase stops for a re-spec.
- If E6 fails, the result is reported and you decide.

The Part 1 gate passes only when E1–E6 pass. Part 1 then merges, and Part 2's plan starts.

### P2.0 Part 2 compute environment (rev 4, Q2)

- **Where Part 2 runs:** on NYU HPC Cloud Bursting only. The course rule forbids using the Torch cluster for coursework.
  - Access is through Open OnDemand at https://ood.burst.hpc.nyu.edu, with the NYU VPN.
  - Slurm account `rob_gy_6323-2026fa`.
  - GPU partitions: `c12m85-a100-1` (1 × A100 40 GB) and `c24m170-a100-2` (2 × A100 40 GB).
  - CPU partition: `n2c48m24`.
- **Budget:** the user's own 300 GPU-hours; teammates' hours are not pooled.
  - All 9 runs use one common iteration count. It is fixed from the slower S arm's Part 2 timing probe on the A100, so that all 9 runs together use at most about 250 GPU-hours, leaving about 50 h in reserve for probes, the smoke runs and one rerun.
  - If that count is below 320k iterations, the cap is disclosed (K3).
  - PyBullet flights and evaluation run on the CPU partition and do not count against GPU-hours.
- **Idle shutdown:** GCP instances whose GPU utilisation stays low over the previous 20 minutes are shut down automatically. Therefore:
  1. PyBullet selection and final evaluation run on the CPU partition or locally, never inside a GPU job.
  2. Every training run saves its full state (world model, actor, critic, optimisers, normalisers, replay buffer, simulator state, RNG states and the `Ratio` counter) and resumes from it (§9 Part 2 item 3). GPU-sim scoring of saves runs inside the training job, so the GPU stays busy.
  3. The Part 2 timing probe also records GPU utilisation and peak memory. The 4.096M-row replay buffer and the 2048³ MLP must fit in 40 GB.
- **Environment:** Apptainer/Singularity with a conda ext3 overlay, built from `/share/apps/overlay-fs-ext3` and an image from `/share/apps/images`. Package versions are pinned to the local WSL venv (gym-pybullet-drones 2.2.0, pybullet 3.2.7, torch 2.15). Jobs run with `--nv`.
- **Operation:** Claude drives the user's normal logged-in Chrome profile, on `ood.burst.hpc.nyu.edu` only, with no downloads, and confirms with the user before each batch of jobs. Results come back through git commits and job logs, never browser downloads.
- **Part 1** runs entirely on the local RTX 4090.

**Part 2 launch gate.** Part 1 checks only policies trained in PyBullet, and BPTT is good at exploiting simulator errors (as phase 12 showed). So before the full runs launch, the 3000-iteration S-mlp smoke run (§9) must pass the prediction-5 test on C: |Δgp| ≤ 0.05 between PyBullet and the GPU simulator for its last checkpoint. If it fails, the result is reported and you decide.

## 3. Paper/code method vs ours

The status column uses three values:
- **identical:** the same algorithm and the same constants.
- **scale:** only the number of envs or the hardware differs.
- **TASK:** an adaptation forced by the task, which needs user approval (§8).

### 3.1 Line-by-line table

**Outer loop**

| # | Item | SuperMimic (code citation) | Ours | Status |
|---|---|---|---|---|
| L1 | Iteration | One sim control step of all envs, then train if `Ratio` fires (`runners/supermimic_runner.py` `run()` L599–627, `step()` L519–567). Training blocks collection | Same; one 10 Hz navigation step of all envs | identical |
| L2 | Env count | 4096 (`scripts/train.py` L28), MuJoCo Warp on one GPU | 4096 envs of the Part 1 torch simulator on one GPU (an A100 40 GB on HPC Cloud Bursting, §P2.0) | identical (sim: Part 1) |
| L3 | Collection actor | Deterministic fp32 actor, **no action noise** (runner L535, L541) | Same | identical |
| L4 | Replay | Circular FIFO, 1000 steps per env (`replay_buffer.py` `insert` L43–52; runner L56). Stores state, **raw** action, prev_action, motion_time, terminated, truncated, sim_ctx (runner L336, L351) | Same FIFO, 1000 steps per env × 4096 = 4.096M rows. Stores the pre-step sim state (rep, xyz, yaw, `last_rpy`, yaw_target, integral_rpy_e), the raw action, prev_action, the goal context (layout_id, goal_index, subgoal arc), terminated and truncated. The GPU simulator autoresets in the same step, as SB3 does: the row after a done is the post-reset state, and a test pins this | identical |
| L5 | Training cadence | `Ratio(num_envs/num_batches/batch/horizon·replay_ratio)`, replay_ratio = 16 (runner L66, L583–589; `Ratio` L205–221). Gives 0.4 rounds per iteration at 4096 envs. Paper Tab. A.5 states "update-to-data ratio 0.4" per iteration; at 4096 envs the code and the paper agree | Same | identical |
| L6 | Warm-up | Train once the per-env `num_transitions >= 8`, i.e. after 8 iterations (runner L604–605; replay L52). `Ratio` returns 1 on its first call, and that round is skipped (L216–218) | Same | identical |
| L7 | One round | 10 world-model batches, then 1 policy batch, then the critic fit (runner L607–627; `policy_learner.py` L24–25) | Same | identical |

**World model**

| # | Item | SuperMimic (code citation) | Ours | Status |
|---|---|---|---|---|
| W0 | Sim context / DR | The dynamics input is `cat([state_norm, action_norm, sim_ctx])` (models L76–79, L95). The critic and the replay also carry sim_ctx. DR events: foot_friction, base_com, encoder_bias (`tasks/env_cfgs.py` L187–191; paper §3.2, Tab. A.3) | Empty context and no DR (Q6 a). DreamNav has no DR, and P-sim trained without it | TASK (Q6 a) |
| W1 | Network | `build_mlp(rep+act+ctx, (2048,2048,2048), out)`; each block is Linear → LayerNorm → GELU; bf16 autocast (`models.py` `Dynamics` L46–101, `build_mlp` L31–43) | Same | identical |
| W2 | Input normalisation | rsl_rl `EmpiricalNormalization` (rsl-rl-lib 5.5.2, `uv.lock` L1641) on the state and on the processed action `a·scale+offset`, updated from every collected sim step, frozen otherwise (`wm_learner.update_normalization` L78–99; models L73–84) | A port of the same class, pinned from v5.5.2 (Q7). Buffers start at mean 0, var 1, std 1, count 0. `forward(x) = (x − mean)/(std + eps)` with eps = 1e-2, added to std rather than inside the sqrt. `update(x)` is a no-op unless in training mode, and `until = None`. On a batch of n rows: var_x = var(x, unbiased=False), mean_x = mean(x); count += n; rate = n/count; δ = mean_x − mean; mean += rate·δ; var += rate·(var_x − var + δ·(mean_x − mean_new)), where mean_new is the mean just updated; std = sqrt(var). The multi-GPU all-reduce branch is not ported (one GPU). Action proc analogue: scale [.8, .8, .4, .6], offset 0 (the env's action scaling) | identical |
| W3 | State | gencoord `[z, g_b, v_b, w_b, qj, vj]` (`representations.py` `GenCoordRepresentation`), with root xy and yaw carried as pose | Markov drone state `[z, g_b(3), v_b(3), w_b(3), wrap(yaw_target−yaw), integral_rpy_e[2], (rpy−last_rpy)(3)]`, with xy and yaw carried as pose. The difference (rpy−last_rpy) is stored **unwrapped**, as the PID uses it, so the model can see the saturated yaw torque when yaw crosses ±π. See the PID note below the table. The round-trip test lives in Part 1 (§P1.2) (T1) | TASK |
| W4 | Prediction | Residual at acceleration level `[Δv_b, Δw_b, Δvj]`. The pose is integrated semi-implicitly with c = (dec+1)/(2·dec), where dec = 4 physics substeps per policy step (runner L142; representations L87–88, L489–538). z and g_b are re-derived from the pose | `[Δv_b, Δw_b, Δintegral_rpy_e[2], Δ(rpy−last_rpy)]`. The pose (xyz and quaternion; PyBullet uses xyzw, theirs wxyz) is integrated with c = 25/48 (dec = 24 substeps at 240 Hz per 10 Hz step). The PID retargets every 4 substeps, so this is the literal analogue rather than an exact one. Controller channels are direct residuals, with no c. `yaw_target` is closed-form: += a3·0.6/60 six times, then wrapped, as in `DreamNavEnv.step`; it is not learned. Plan check: integrate logged v and w with c ∈ {25/48, 1/2, 1} and report the pose residual for each (T1) | TASK |
| W5 | Loss | Autoregressive rollout over k = 8 frames (7 predicted steps) from `state[:,0]` with the logged actions. Scored groups: root_pos .01, root_ori .02 (the 9-d rotation matrix × √0.5, representations L147–154), joint_pos .1, joint_vel 3.14. **There is no direct term on v_b, w_b, z or g_b** (L462–466, L553–562). Loss = Σ(group_mse·w·width)/Σ width (wm_learner L145–191) | The same rollout and the same width-weighted formula. root_pos .01 and root_ori .02 are identical. The controller channels take the joint groups' role: integral_rpy_e[2] (nominal 1.0 rad·s) and rpy−last_rpy (nominal 0.01 rad) (T2) | identical + TASK (T2) |
| W6 | Window validity | No done in frames 0..L−2 (`replay_buffer.sample` L105–112) | Same | identical |
| W7 | Learned heads | None. Reward, observation and termination are all computed analytically; there is no BCE (paper Eq. 1 disagrees) | None. Reward, observation and termination are analytic from the state and the layout | identical |
| W8 | Optimiser | See P9 for the Muon/Adam split. Adam (0.9, 0.999), lr 2e-4, clip by norm 1.0 (`learner_utils.build_optimizers` L13–36; `wm_learner` L26, L136) | Same; `torch.optim.Muon` in our torch 2.15 has defaults wd .1, momentum .95, Nesterov, `adjust_lr_fn="match_rms_adamw"` | identical |
| W9 | Batch | 10 × 2048 windows (wm_learner L27–28) | Same | identical |

PID note for W3, from the DSLPIDControl source:
- `_dslPIDAttitudeControl` keeps `last_rpy`; its D-term is computed from `(cur_rpy − last_rpy)/dt`, with D gain [20000, 20000, 12000].
- `I_COEFF_TOR = [0, 0, 500]`, so only `integral_rpy_e[2]` affects the dynamics.
- `integral_pos_e` is always 0, because `DreamNavEnv.step` passes `target_pos=state[:3]`.

**Policy (actor)**

| # | Item | SuperMimic (code citation) | Ours | Status |
|---|---|---|---|---|
| P1 | Network | `MultiEncoderAE`: the goal encoder is (2048,1024,512,256)→32 with tanh; the decoder is (2048,1024,512,256) on [z, obs], with no output squash; LN and GELU throughout. The latent-BC aux loss (weight .1) is 0 with one task (`models.py` L104–251, L218–220; runner L67–69) | Same, with one task | identical |
| P1b | Action clip | None. `JointPositionActionCfg(scale=.5)` sets no clip, and the dynamics and replay use the raw action (tracking_env_cfg L127–132; runner L351) | Our env clips the action in `DreamNavEnv.step` and computes its smoothness term on the clipped action. So: the replay and the dynamics take the raw action, while the reward and the simulator use clip(a) | TASK (T8) |
| P2 | Actor obs | Code default `actor_obs="rep_state"`, history 1, no noise (runner L58, L61) | History 1, no noise. The obs is our 44-d env observation (32 lidar rays, v, euler, ω, subgoal−pos), computed analytically from the state and the layout. Lidar has to be included because the state alone is blind to obstacles | TASK (T3) |
| P2b | Actor normalisers | `obs_normalizer` plus one `goal_normalizers` entry per task, updated every collected sim step and never from imagined obs (models L148–151, L196, L202, L242–250; runner L373–375, L384, L569–572) | Same (the W2 formula) | identical |
| P3 | Goal / reference advance | 10 reference frames at stride 5. The reference clip advances one frame per step, clamped (world_model_env L153–161) | The goal input is the phase-12 subgoal vector, which **replaces** obs[41:44] as in the old `SubgoalObservation`. In imagination: when d < 0.3, goal_index += 1 and the subgoal arc resets (hard and gradient-free, as in env.py). The arc is monotone, as in `SubgoalTracker`. The 5·reached bonus carries no gradient | TASK (T9) |
| P4 | Distribution | Deterministic, no entropy term | Same | identical |
| P5 | Imagination | The start, including prev_action, is detached (L75). Each step runs a=π(obs) → dynamics → analytic reward and soft termination → analytic obs. BPTT runs through everything, including through `last_actions` into the action-rate term (L102, not detached). Actor and dynamics run in bf16 autocast during imagination; the actor runs in fp32 during collection (L106–107 vs runner L535). World-model weights are frozen with `requires_grad_(False)` and eval mode (`policy_learner._train_batch` L99–126; `world_model_env.step` L84–112) | Same | identical |
| P6 | Horizon, starts | H = 32, B = 4096; starts are `buffer.sample(1, B)` (uniform env, then uniform frame) (`world_model_env.sample_start` L186–194, `reset` L67–82) | Same. S-gru also burns in the 5 replay frames before the start, teacher-forced, through their `sample_causal` path with history 6 (Q3 a) | identical |
| P7 | Return | Σ γ^t·S_t·r_t, where S is multiplied by (1−p_t) after each step, plus γ^H·S_H·clamp(V(s_H), max=v_max). Critic weights are frozen; the gradient flows through V's input (L111–116, `_bootstrap` L165–171) | Same | identical |
| P8 | γ | 0.99 (`ActorCriticPolicyLearnerCfg` L35) | Same | identical |
| P9 | Optimiser | Muon on the weights of every Linear in each `nn.Sequential` except the first and last Linear. Adam on everything else (first and last Linear, all biases, LN). Actor Adam betas (0.9, 0.95), lr 2e-4. Clip by norm 1.0 over all params, then by value 0.1 (`learner_utils` L22–28; `_optimize_step` L39–58, L118–120). The world model and critic use the same split rule | Same rule. In S-gru the GRU weights sit outside any `nn.Sequential`, so they go to Adam | identical |
| P10 | LR schedule | None in code (paper Tab. A.5 says cosine) | None | identical |

**Critic**

| # | Item | SuperMimic (code citation) | Ours | Status |
|---|---|---|---|---|
| C1 | Network | `build_mlp(rep+goal+ctx, (256,128), 1)`, LN and GELU, **input not normalised** (runner L437–446; `world_model_env` L129) | Same widths, no input normalisation. Input is [state, subgoal features, 32 lidar rays] | TASK (T6) |
| C2 | Target | GAE with soft dones, λ = .95, current critic under `no_grad`, no target net (`_fit_critic` L173–199; `gae_returns` L39–58) | Same | identical |
| C3 | Clamp | v_max = max_step_reward/(1−γ). max_step_reward = dt·Σ(positive weights), a weight sum with each term bounded by 1, = 0.1, so v_max = 10. Max side only, on the bootstrap value and the GAE targets (`world_model_env` L49–51; L163, L169, L187) | Our positive terms are not unit-bounded. Physical max per step = 5·0.12 m (box action: √(.8²+.8²+.4²) = 1.2 m/s) + 5 for arrival = 5.6, so v_max = 560. **Disclosed: a realistic V is about 65, so this clamp never binds** (T7) | TASK |
| C4 | Fit | 5 epochs × 4 minibatches over H·B samples. One permutation is drawn once and reused for all 5 epochs; the remainder is dropped. Muon + Adam (0.9, 0.999), lr 2e-4, clip by norm 1.0 (L189–198) | Same, with one permutation | identical |

**Reward, termination and resets**

| # | Item | SuperMimic (code citation) | Ours | Status |
|---|---|---|---|---|
| R1 | Reward | Analytic tracking reward × dt (`utils/tracking_reward.py` L41–86) | Our env reward computed analytically: 5·progress − 20·collision − 0.03‖Δclip(a)‖² − 0.1·max(0, .3 − min lidar) − .01 + 5·reached, with no dt factor. The collision indicator is replaced by p_coll | TASK (T4) |
| R2 | Termination | A rule: `sigmoid((max(h/0.25, tilt/0.8) − 1)/0.05)`, scored on the post-step state against the pre-step reference (`_compute_term_prob` L132–151; runner L62) | A rule with the same form and softness 0.05; full definition below the table. **Disclosed:** the env checks collision after each of the 6 control substeps; the analytic check sees only the post-step state | TASK (T4, T5) |
| R3 | Imagined resets | None within H | Same | identical |
| R4 | Sim reset sampler | Return-based sampler over 1 s motion-time bins (paper App. D.1): explore .5, keep .1, softmax(−25·V/v_max), γ .99, horizon 20, memory 256, plus pose/velocity/joint reset noise (`runners/reset_sampling.py` L17–34, L147–153; tracking_env_cfg L144–153) | Analogue (Q4 a): route-progress bins of 1 s of nominal flight. Training episodes reset along the layout path, with goal_index and arc set to match, zero velocity, level attitude and the PID state reset. The return score uses their formula and constants. Evaluation still starts at the course start. It applies to S-mlp, S-gru and P-gpu alike. **Disclosed:** with v_max = 560 and V around 65, the softmax's effective gain is about 3, so the sampler is nearly uniform. It changes the training start distribution relative to P-sim, but not relative to P-gpu | TASK (Q4 a) |
| R5 | Episode | 10 s at 50 Hz | 600 steps at 10 Hz (our env) | TASK |

R2 definition, ours:
- **p_bounds** uses the env's exact centre rule: |x| > 3.96, |y| > W − .04, z < .08 or z > 2.96.
- **p_contact** uses the attitude-aware distance between the drone's collision cylinder (r .06, length .025, from `cf2x.urdf`) and each AABB.
- **p_coll** = 1 − (1 − p_bounds)(1 − p_contact).
- **p_succ** = σ((1 − d_final/0.3)/0.05).
- **p** = 1 − (1 − p_coll)(1 − p_succ).

**Checkpoints, seeds and training length**

| # | Item | SuperMimic (code citation) | Ours | Status |
|---|---|---|---|---|
| K1 | Checkpoint | Save the world model, actor and critic every 1000 iterations, starting at 0 (runner L59–60, L650–677) | Same rule (1000 iterations = 4.096M transitions). Every save is scored in the GPU simulator; only a subset is flown in PyBullet (§5). Scoring is evaluation, not training | identical |
| K2 | Seeds | No seed field; the paper says training is "very stable" | 3 seeds per arm | (ours) |
| K3 | Length | 320k iterations in the paper (1e6 in the code) = 1.31B sim transitions, ~128k actor updates | One common iteration count for all 9 runs, set from the A100 timing probe within the §P2.0 budget: 320k iterations if it fits, otherwise the cap, disclosed | scale (Q2) |
| K4 | Speed tricks | CUDA graphs, torch.compile, `small_matmul` | torch.compile **is** reproduced (the paper's 3 h and 9.8 h timings used it). It is validated by a tolerance-based test: loss and gradients with and without compile agree within a tolerance stated in the plan, over N batches stated in the plan. CUDA graphs are optional. bf16 autocast (P5, W1) is reproduced. The simulator keeps its pinned precision (§P1.2) | identical (graphs: optional) |

### 3.2 Paper vs code: where the code is followed

- **No action noise.** Tab. A.5 lists N(0, .1²), but the code adds none.
- **No LR schedule.** Tab. A.5 lists cosine decay to .03×, but the code has no scheduler.
- **Muon.** The paper says Adam only; the code uses Muon on the hidden layers.
- **Termination.** The paper says the model predicts termination; the code uses a rule and has no BCE.
- **k = 8 gives 7 scored steps.**
- **The value clamp is in the code only.**
- **Actor obs.** The code default is rep_state with history 1; the paper uses noisy proprioception with a 10-frame history.
- **Update-to-data ratio.** The paper states 0.4 per iteration; the code derives it from replay_ratio 16 and num_envs. These are equal at 4096 envs, which we now run, so there is no conflict.
- **Sim context and DR.** These are in both the paper and the code; our env has none, and none is added (Q6 a).

## 4. Arms

- **S-mlp (faithful):** the full §3 method with the W1 MLP.
- **S-gru (S-mlp with a GRU core):** identical except for W1. Not the TA's GRU: that one is our existing offline GRUWorldModel, which predicts observations and is trained once; S-gru predicts the true state and is refitted online, like S-mlp (A5 naming). The dynamics network is a GRU core with the same input and output contract (Q3 a):
  - our GRUWorldModel core sizes: encoder 128→64, GRU 128;
  - the same state, action, residual and loss contract as S-mlp;
  - GRU weights on Adam (P9);
  - training windows start from a zero hidden state;
  - imagination burns in the 5 previous replay frames, teacher-forced (P6).

  Every other row of the table stays unchanged.
- **P-gpu (baseline, retrained):** SB3 PPO with the P-sim network, trained in the GPU simulator at 4096 envs. It uses the same reset sampler (R4) and the same layout pool as the S arms, so S vs P differs only in the learner.
  - **Hyperparameters (Q8 a, density-preserving remap):** n_steps 24 × 4096 envs = 98,304 transitions per rollout; batch 512; 10 epochs; lr 3e-4; pi/vf [256, 256]. That gives 1,920 gradient steps per rollout, the same per-transition density as P-sim.
  - **Unchanged from P-sim:** γ, GAE λ and clip.
  - **Disclosed:** the GAE window is shorter.
  - **Budget:** the same number of sim transitions as an S run.
  - **Observation normaliser:** online (SB3 `VecNormalize`, norm_obs only), updated from P-gpu's own rollouts. Disclosed as a change from P-sim, whose frozen normaliser came from the offline GRU checkpoint's PyBullet data, outside its transition budget (`9b43f25:dreamnav/speed.py`).
  - **`project.pdf` §8 fairness** ("same drone physics, … simulator timestep, and test missions for every controller") holds fully for the final evaluation, which is flown in PyBullet. For training it holds only up to the Part 1 equivalence gate and prediction 5.
- **P-sim (reference only):** the phase-12 PyBullet PPO checkpoints (`runs/phase12/train/psim-s{0,1,2}`, 2M transitions, gp .93/.98/.99 on C), re-flown on the fresh span. They are not a controlled baseline; they show where the old pipeline stood.
- **Seeds:** 0, 1 and 2 for S-mlp, S-gru and P-gpu, so 9 training runs.

## 5. Evaluation

- **Task:** the phase-12 challenge+subgoal task (S0 passed, `runs/phase12/task.json` on the old branch). Training layouts come from the train split.
- **Learning curves (GPU simulator):** every K1 save (S arms) and every P-gpu save is flown on C (val 1350000–1350049, already spent, selection only) in the GPU simulator. P-gpu saves at the first rollout boundary at or after each S save's transition count (4,096,000 / 98,304 is not an integer). The result is gp/success/collision against sim transitions and against wall-clock time. These curves are labelled "GPU sim".
- **Early snapshots:** K1 saves are 4.096M transitions apart, while P-sim reached C gp .93–.99 within 2M. So the S arms also save evaluation-only actor snapshots every 100 iterations (409,600 transitions) for the first 2,000 iterations, and P-gpu saves at the matching rollout boundaries. These are used for the curves only; training is unchanged and K1 stays as it is.
- **Selection (PyBullet):** a stride of ceil(number of saves / 20) gives about 20 PyBullet-flown saves per run, plus the final one, flown on C in real PyBullet. best-on-C is picked from these PyBullet flights only.
- **Final test (PyBullet):** each run flies three checkpoints once on the fresh span **1420000–1420149** (registered on the old branch, never flown; registered again on this branch):
  1. the final checkpoint;
  2. the best-on-C checkpoint;
  3. the checkpoint with the median C score among the last 3 PyBullet-flown saves, **excluding** the final one (which is item 1).

  The three P-gpu and three P-sim finals are flown on the same span. Each final is also flown on the same span in the GPU simulator, to measure the sim-to-sim gap. These GPU-sim flights run only after all PyBullet finals are recorded, and they are never used for selection.
- **Metrics:**
  - gp (`goal_progress.py`, copied from the old branch);
  - success and collision rate;
  - sim transitions consumed and wall-clock time, with training time counted (it blocks collection);
  - imagined transitions;
  - world-model 7-step open-loop error on held-out replay.

## 6. Pre-registered predictions (falsifiable)

1. **Analytic observation.** Folded into the Part 1 gate (E3 for lidar, E5 for the state channels). The imagination layer reuses the gated code, so no separate target is set here.
2. **No collapse.** With online refit, S-mlp's final checkpoint gp on the **fresh span** is within 0.10 of its best-on-C checkpoint's fresh-span gp, for ≥ 2 of 3 seeds. Phase-12 B-wm missed this by roughly 0.65–0.75. The selection noise σ for 50 courses is reported next to it.
3. **Sample efficiency (the project's headline).** On the GPU-sim learning curves (early snapshots plus K1 saves), the median over 3 seeds of S-mlp's transitions-to-0.90 is lower than P-gpu's.
   - **Crossing:** the first save with C gp ≥ 0.90 whose next save is also ≥ 0.90. This guards against a single noisy flight.
   - **P-gpu saves** at the first rollout boundary at or after the S transition count.
   - **No crossing:** a run that never crosses counts as its full budget plus one save.
   - **Ties:** equal medians at the same save are reported as a tie, not a win.
   - **Reported alongside, without a prediction:** wall-clock to the same threshold, and P-sim's transitions-to-0.90 from its phase-12 saves.
   - **Disclosed:** the save granularity (409,600 transitions early, then 4.096M) limits how finely the arms can be separated.
4. **GRU vs MLP.** On PyBullet fresh-span flights (1420000–1420149) of the final checkpoints, S-gru minus S-mlp median final gp lies within ±0.10.
5. **Sim-to-sim gap.** For every final checkpoint of every arm, fresh-span gp flown in PyBullet is within 0.05 of the same checkpoint's fresh-span gp in the GPU simulator. **If this fails for any arm, prediction 3 is rescored on the PyBullet-flown saves, and its GPU-sim result is marked unsupported.**

## 7. Scope

**In scope, Part 1:**
- the gpusim core (G1–G9): state, motors, rigid body, PID port, collision, bounds, lidar, env step and reset, with pinned precision;
- the 20,000-layout train pool, generated in parallel on the CPU;
- a torch analytic layer for lidar raycast against AABBs (with Bullet's inside-origin and margin conventions measured), cylinder–AABB clearance, reward, termination and subgoal advance;
- a PyBullet sim state extractor and restorer (pose, twist, `last_rpy`, `integral_rpy_e`, `integral_pos_e`, yaw_target);
- the reference-data logger (full-state PyBullet flights on the registered disjoint span, plus the stratified synthetic states);
- the E1–E6 equivalence harness and the throughput probe;
- an SB3 `VecEnv` adapter over the GPU simulator.

**In scope, Part 2:**
- the drone Markov state representation with semi-implicit pose integration;
- a FIFO replay buffer with autoreset handling;
- the EmpiricalNormalization port;
- the world-model learner (MLP and GRU core);
- the policy learner (MultiEncoderAE, BPTT, critic, GAE, clamp);
- the Muon+Adam split builder with two-stage clipping;
- the runner with the `Ratio` cadence and K1 checkpoints;
- the R4 route-progress reset sampler (Q4 a), implemented in the GPU simulator;
- the P-gpu retrain (Q8 a);
- the Cloud Bursting setup: the overlay environment, Slurm scripts, checkpoint and resume, and CPU-partition evaluation jobs (§P2.0);
- the evaluation-only early actor snapshots;
- a controller that flies a saved actor in the real env;
- the flights and scoring.

The torch analytic layer (lidar, clearance, reward, termination, subgoal advance) is written once in Part 1 for the simulator and reused by imagination in Part 2. Imagination uses its soft collision/success form (R2); the simulator uses the hard env form (§P1).

**Copied from `yikai-dream-speed` (not merged):** `goal_progress.py`, `SubgoalObservation`/`SubgoalTracker` and the subgoal controllers, `batched_subgoal`, the throughput probe, and `../_scripts/p12/*` (re-pathed to `p12r`).

**Set-aside ledger:**
- MuJoCo Warp (considered; our own torch replica is easier to validate against PyBullet line by line);
- Bullet's contact response (the replica detects contact only; collision is terminal, so only the terminal next-state differs, see §P1.2);
- CUDA graphs are optional (K4);
- the paper's noisy 10-frame proprioceptive actor (not the code default);
- the multi-GPU learning rate;
- learned heads;
- action noise and the cosine schedule (not in the code);
- variant arms beyond S-gru;
- the NYU Torch cluster (the course rule forbids it; Part 2 uses Cloud Bursting, §P2.0); the local 4090 for full Part 2 runs (too slow: about 30–60 h per S run);
- drag, ground effect and downwash (PyBullet runs in PYB mode, which has none).

**Disclosed narrowings:**
- 3 seeds;
- only a subset of checkpoints is flown in PyBullet;
- training happens in a replica, not in PyBullet; the equivalence gate (§P1), the Part 2 launch gate and prediction 5 bound the gap;
- the replica's terminal next-states differ from PyBullet's after contact, and they are not masked from the W5 loss;
- training layouts come from a 20,000-layout pool, against P-sim's 1M train ids;
- P-gpu normalises observations online; P-sim used a frozen offline normaliser;
- Bullet's ray cast is approximate near edges, so E3 has two tiers;
- the analytic collision check in imagination sees only the post-step state;
- the clamp never binds (T7);
- if the §P2.0 budget caps the length below 320k iterations, fewer actor updates than the paper;
- the training hardware is an A100 40 GB, not the paper's H100;
- P-gpu's GAE window is shorter (n_steps 24, Q8 a).
- if the 2048³ W1 MLP fails the A1 10× check, a 256³ W1 MLP (A6) replaces it in S-mlp; disclosed as a deviation from the paper.

## 8. Questions for the user (all resolved 2026-12-04)

- **Rev 3:** approved.
- **Q1:** their scale, 4096 envs in the GPU simulator (rev 3).
- **Q2 (budget):** Part 2 runs on HPC Cloud Bursting A100s (§P2.0), using the user's own 300 GPU-hours with no pooling.
  - All 9 runs use one common iteration count, fixed from the slower S arm's A100 timing probe.
  - The total stays at or under about 250 GPU-hours, with about 50 h kept in reserve.
  - Evaluation and flights run on the CPU partition and are excluded from the GPU-hour count.
  - One run per GPU, so wall-clock times are clean.
  - Any cap below 320k iterations is disclosed.
- **Q3 (a):** S-gru uses our GRUWorldModel core sizes on the shared contract (§4).
- **Q4 (a):** the route-progress reset sampler is in scope (R4).
- **Q5:** T1–T9 are approved as written in §3.1, with v_max = 560 (T7).
- **Q6 (a):** empty sim context, no DR (W0).
- **Q7:** the rsl_rl v5.5.2 `normalization.py` was read; the formula is pinned in W2.
- **Q8 (a):** the density-preserving PPO remap (§4).
- **Cloud Bursting access:** Claude drives the user's normal Chrome profile, on `ood.burst.hpc.nyu.edu` only, with no downloads, and confirms before each job batch.

## 9. Draft live-smoke checklist

**Part 1**
1. **Equivalence run.** The E1–E6 script runs live end to end and prints every metric beside its threshold.
2. **Scale.** The GPU simulator steps 4096 envs for 1000 env steps with autoresets: no NaN, autoreset rows correct, throughput recorded.
3. **SB3 adapter.** PPO runs on the adapter for 1M transitions; losses are finite and a saved policy loads and flies one course in PyBullet.
4. **State round-trip.** Extract and restore the state in PyBullet, replay the logged actions, and check that the trajectories match; the known-bad case (dropping `last_rpy`) diverges.
5. **Lidar pilot.** The E3 pilot runs on the env's ray distribution, the gross miss is diagnosed, and the frozen thresholds are recorded.

**Part 2**
1. **Short run.** S-mlp runs for 3000 iterations (12.3M transitions, about 1,200 rounds) end to end: checkpoints at 0, 1000, 2000 and 3000 iterations, early snapshots every 100 iterations, autoreset rows correct, losses and gradient norms finite. It runs on a Cloud Bursting A100. The 100-round timing probe (§P2.0), with GPU utilisation and peak memory, is taken here, and so is the Part 2 launch gate (§P1.3).
2. **Real flight.** A saved actor flies one real course in PyBullet through the new controller, and its gp matches the scorer.
3. **Resume.** A run killed after a checkpoint resumes from the latest save.
4. **S-gru.** The same smoke as item 1.

## 10. Gates

- Full pytest in WSL (`_scripts/p12r/pytest.sh`). The baseline on this branch is 743 passed, 0 failed (measured 2026-12-04 with the phase-12 script). Green means 0 failed and the count equals the baseline plus the tests added. GPU tests are skipped if CUDA is not available, and the skip count is reported.
- Part 1 additionally requires the E1–E6 gate (§P1.3).
- Ruff must be clean on new files; touched files must not exceed their baselines.
- Regression guard: the `DreamNavEnv` reward, observation and termination stay byte-identical on a fixed seeded episode, compared before and after the phase. The env gains only the state extract/restore methods. The R4 reset sampler lives in the GPU simulator, not in `DreamNavEnv`.

## 11. Amendment after phase 13 (2026-12-04, before any Part 2 measurement)

Phase 13 (`docs/phases/13-frozen-gru-speed/results.md` on main 331370e) does not stop 12r. It raises the bar, settles one arm question, and adds a cheap pre-check. Decisions below are the user's (2026-12-04).

**What phase 13 supports.** Analytic collision (§P1.2): the frozen GRU's imagined world crashed 6.3× less often than real flights (D0), and both model-trained arms collided far more than P-sim (P10). Online refit (§3): B-wm peaked early and then collapsed against a frozen model. S-mlp vs S-gru (§4) stays the test that matters: D1 showed hidden-state drift alone does not explain the collapse (P-wm drifted as far without collapsing), so whether backprop through a recurrent state is the problem is still open, and only this comparison answers it.

**What it makes harder.** P-sim reaches the target in 7–10 min, so a speed gain must beat that including model fitting and data collection. P-gpu (§4) also gets the GPU simulator's speed-up, so the model's advantage depends on the model being much faster than the GPU simulator; with simple drone dynamics that gap may be small.

**A1. Pre-registered throughput pre-check (before Part 2).** Once the GPU simulator steps (Part 1 T15 throughput, §P1.3), measure transitions/s for (a) `GpuSim` and (b) the S-mlp W1 dynamics network (§3, forward only, same device, same dtype as Part 2 training) at the same batch size B = 4096 (P6), same warm-up and timing method. Rule, fixed now: **if (b)/(a) ≥ 10, Part 2 proceeds; if (b)/(a) < 10, 12r is reported as a design study** (Part 1 results plus this measurement) and Part 2 is not run for a speed claim. No grey zone. The ratio, both rates and the exact settings are recorded in the results.

**A2. No PPO-in-model arm.** 12r has none (§4) and none is added. Phase 13 P5: PPO's own updates took 82% of P-wm's wall-clock, so a faster environment barely helps PPO. SuperMimic's gain comes from backprop needing far fewer imagined steps, so the speed claim rests on S-mlp and S-gru; any PPO-in-model number that appears (e.g. cited from phase 13) is reference only.

**A3. Open item for the Part 2 spec: task setting.** With route subgoals PPO reaches gp .94 in about 10 min; without them it never learned. Neither leaves much room to show a speed-up. Before Part 2 is specced, pick a target or setting where P-sim is slow but eventually succeeds. Not decided here.

**A4. Final-test span replaced.** §5 and §6 name 1420000–1420149 as the never-flown final-test span. Phase 13 flew it (all 150 courses, T7/T9), so it is spent. The 12r final-test span becomes **1430000–1430149** (unused on main and this branch; next block in the per-phase pattern). §5 "Final test", §6 predictions 2, 4 and 5, and plan-part1 T0's range row are read with this span; the range is registered in `data/planned-ranges.json` when Part 2's plan is written.

**A5. Naming (2026-12-04, user).** In the write-up S-gru is "S-mlp with a GRU core", never "the TA's variant". The TA's GRU is the existing offline `GRUWorldModel` (predicts observations, trained once); S-gru predicts the true state and is refitted online.

**A6. Registered W1 fallback size (2026-12-04, user; registered before any A1 measurement).** The 2048³ W1 size was chosen for a 29-joint humanoid; the drone state is a few numbers and the GPU simulator is cheap per step, so the full size may be slower than the simulator it replaces. One fallback is registered: **a 256³ W1 MLP** (same `build_mlp` blocks, Linear → LayerNorm → GELU, same input/output contract, same bf16 autocast, same optimiser split). It is measured **only if** the 2048³ MLP fails the A1 10× rule, under the identical A1 method and threshold. If 256³ passes, Part 2's S-mlp uses it and S-gru is unchanged (its core is already small); the change is a disclosed deviation from the paper (§7). If 256³ also fails, the A1 rule applies as written: 12r is reported as a design study. No other size is tried.

**A7. A1 moves to right after T11; 4090 decides, A100 confirms (2026-12-04, user; registered before any A1 measurement).** The A1 threshold (≥ 10×, no grey zone) is unchanged; only its order and device change. The check needs only a stepping `GpuSim` and an untrained W1 network, not the reference logger or the fidelity gates, so it runs as plan task T11b, before T12–T15 are spent.
- **Decision run (local 4090, T11b).** (a) `GpuSim` in **fp32** (the fastest the simulator can be, so the hardest case for the model), 4096 envs, autoreset on; (b) the W1 network, fp32 weights under bf16 autocast, forward only under `torch.no_grad()`, batch 4096, input 20 (W3 state 16 + action 4, empty context), output 11 (W4). Neither side uses `torch.compile`. Method for both: 20 warm-up iterations, then 3 repeats of 200 timed iterations bracketed by `torch.cuda.synchronize()`; each side's rate is the median repeat, in transitions/s. **If (b)/(a) < 10 for 2048³, the A6 256³ fallback is measured the same way; if that also fails, 12r is reported as a design study and T12–T15 are not run.**
- **Confirmation run (A100, Part 2 timing probe).** If the 4090 run passes, the same ratio is re-measured on the Cloud Bursting A100 with Part 2's actual dtype and compile settings for both sides. Part 2 runs only if both pass; an A100 failure means design study, under the same rule.
- **Re-measure trigger.** If the simulator's contact method later changes (the certified-bounds fallback, user option A) or T15 forces fp64, the 4090 decision run is repeated before Part 2 with the changed simulator.
- The GpuSim measured in T11b has not yet passed the fidelity gates; A1 is about speed only, and T15 still decides fidelity.

**A8. The A1 decision run moves from the 4090 to the Cloud Bursting A100; the 4090 is measured report-only (2026-12-04, user; registered before any A1 measurement).** The check is measured on the training hardware: Part 2 trains on Cloud Bursting A100s (§P2.0; the 4090 is excluded for Part 2 runs), so **one A100 40 GB (partition c12m85-a100-1) decides**. Rule unchanged: ratio = W1 forward rate / `GpuSim` step rate, **≥ 10 passes, no grey zone**; 2048³ first; if it fails, the **A6 256³ fallback** is measured the same way; if that also fails, 12r is a design study and T12–T15 are not run. Fixed settings for both devices: `GpuSim` **fp32**, **n_envs 4096**, autoreset on, layouts 600000–600255, actions uniform [−1, 1] from seed 0; W1 fp32 weights under **bf16 autocast**, `torch.no_grad()`, **batch 4096**, input 20, output 11; no `torch.compile` (amended by A14: both sides or neither, same settings); 20 warm-up + 3×200 timed iterations bracketed by `torch.cuda.synchronize()`, rate = median repeat. **The local 4090 is measured with the same script and settings, report-only:** it never changes the decision; it is the fallback record if cluster access or the overlay build fails (then the user decides how to proceed), and the two ratios side by side are reported as the GPU sensitivity of the conclusion. The Part 2 confirmation run (Part 2's dtype and compile settings) still applies, and the re-measure trigger repeats the A100 run (and the 4090 report). This pulls the §P2.0 overlay environment and one Slurm script forward into Part 1; the job costs well under one GPU-hour of the 300.

**A9. E5 reward-residual sign erratum and E5 collision rule aligned with E4 (2026-12-04, user; made AFTER E5's fp64 result was seen).**
- *Erratum (sign).* The reward carries −0.1·c, so with Δ = Bullet − replica, Δr = (dynamics terms) − 0.1·Δc, and the residual holding only the dynamics terms is **|Δr + 0.1·Δc| ≤ 1e-5**. The rev 5 text `|Δr − 0.1·Δc|` (§E5 and plan "E5 thresholds") had the sign wrong; the gate copied it. On the first fp64 run this flagged 2 of 1000 free rows (row 3202: Δr = −5.29e-4, 0.1·Δc = +5.3e-4). With the corrected sign the max over the same 1000 rows is 2.4e-6 (the float32 rounding of the logged reward). A code search found no other copy of the wrong sign: env, `GpuSim`, `dream_reward`, the planner and `tests/test_gpusim_sim.py` all use −0.1·c / Δr + 0.1·Δc. The R1 analytic critic reward (Part 2) must also use −0.1·c. Fix: d084a7e (`gate.reward_residual`, test with a known-bad sign).
- *Collision rule.* Rev 5 required 0 collision-group disagreements, while E4 accepts contact disagreements within its band. The first fp64 E5 run had exactly one disagreeing row out of 509 (2 flags + 1 collision_iter): `collision_steps` stratum row 29, flying into the **ceiling** (room box 4). Bullet reports contact at control iteration 5; the replica's clearance there is **0.003967 m against δ = 0.0039 m** (67 µm above, positions identical to 1e-4 m). Amended rule, reusing E4's numbers with nothing new: a collision-group disagreement is **excused** only if it is a contact decision (collision flags or collision iterations differ) and the replica's clearance at the first iteration where the two disagree (min of Bullet's crash iteration and the replica's) is within **E4's band (5e-4 m)** of δ. Excused rows ≤ **(1 − E4 agree) = 1 %** of the collision group; unexcused rows = 0; success-only disagreements are never excused. `GpuSim.step` now reports `info["contact_clearance"]` (the clearance `contact()` judges at each control iteration; the collision decision is unchanged). This was a consistency fix between two gates that should have agreed from the start, but it was made after seeing E5 fail and is reported as such.
- *Known weak spot and trigger for recalibration.* The ceiling is the least-sampled E4 surface (155 samples at n = 10 000). Until the planned E4 re-run with n = 40 000 is done, **the ceiling contact cutoff is a known weak spot**. If that re-run shows ceiling disagreements above E4's 1 % limit, or any ceiling disagreement outside the 5e-4 band, the ceiling cutoff is recalibrated (option C) and E5 is re-run.

**A10. E6 judged on the 10-step position check; outcome and gp reported against a Bullet self-noise baseline (2026-12-04, user; made AFTER E6's fp64 result was seen).**
- *Result that prompted it.* fp64 E6, final policy: outcome agree 48/50 (pass), |Δ mean gp| **0.02136 > 0.02 (fail)**, 10-step position check 100 % (pass); ckpt-n0200000 passed everything. The two mismatched courses (1350019, 1350033) are Bullet collisions with layout obstacles where GpuSim succeeds. The position gap is ~1e-13 m after step 1, ~3e-6 m at step 10 and over 1 cm by steps 18 and 23. At Bullet's own crash pose the replica's clearance is within E4's band of δ (+7e-5 m) or below δ (−1.5e-3 m). GpuSim alone flips 1350033 to a collision when flown as a batch of 1 instead of 50.
- *Baseline.* Bullet flown against itself with the first action of each course nudged by one float32 ulp (5 effective nudges): outcome agree 44–48, |Δ mean gp| 0.0083–0.0213. Bullet fails the rev 5 gp limit against itself once (0.02125) and the outcome limit once (44). One nudge flips exactly GpuSim's two courses. The rev 5 outcome/gp limits therefore cannot separate a correct replica from Bullet's own roundoff sensitivity.
- *Amended rule.* E6 passes when the 10-step position check passes for each policy (position error < 1 cm on ≥ 95 % of courses). Outcome agreement and |Δ mean gp| are still computed and reported against their rev 5 limits (`INFO(PASS|FAIL)` lines), beside the Bullet self-noise baseline (`scripts/p12r/diag/e6_baseline.py`). GpuSim's gp gap (0.02136) sits at the top of that baseline (max 0.02125 over 5 nudges), not clearly inside it; this is reported as such with the Part 1 results.
- *What is lost.* Closed-loop agreement over a full flight is no longer a pass/fail requirement. Per-step equivalence stays gated by E1–E5, E5H (8-step horizon) and Gate 3 (outcome rates on a separate course span).

**A11. fp32 tolerance rule = tol64 + 10× diff (2026-12-05, user; made after the fp32-vs-fp64 calibration, BEFORE any fp32-vs-Bullet number was seen).**
- *Problem.* The Tolerances paragraph sets each fp32 continuous tolerance to 10× the measured fp32-replica vs fp64-replica difference. Read literally, that is **tighter** than the fp64 tolerance wherever fp32 rounding is small next to the Bullet-vs-replica error: E5H h1–h4 (e.g. pos h1 10× 1.28e-6 = 1.28e-5 against PyBullet's own drift bound 5.52e-5), and E3 tier 1 if the diff is taken at the tier's own 99 % quantile (10× 6.1e-7 = 6.1e-6 against 1e-4). A tolerance tighter than fp64's would fail fp32 for the replica's fp64-level error, not for fp32 precision.
- *Rule.* Per continuous metric, **tol32 = tol64 + 10 × max|fp32 − fp64|**, the diff measured on the calibration half of each sample set (`gate.py` SPLIT, seed 0; `scripts/p12r/fp32_cal.py`), rounded up to 3 significant figures (`scripts/p12r/fp32_thresholds.py` → `runs/phase12r/gate/fp32_thresholds.json`). Reason: the fp32 replica's error against Bullet is about its fp64 error plus the extra fp32 rounding, so the two add; the sum is never tighter than either term, whereas max(tol64, 10× diff) can be up to half as loose as that reasoning supports where the two terms are of similar size. The fp32 gate is run on the **test half** only. E3 and E5 lidar share one tier-1 bound (10× the larger of their two diffs). Unchanged: E3 tier 2, gross, required fractions and tangent rule; E4, E6 and the E5 flags (outcome metrics, per the Tolerances paragraph). Gate 3 and E6 course sets are not split (outcome-only; no calibration on them).
- *History.* The user first chose max(tol64, 10× diff) and then replaced it with the sum the same day. A gate run started under the max rule was stopped and its partial log set aside unread (`runs/phase12r/gate/aborted-unread-max-rule-float32.log`), so the change was made before any fp32-vs-Bullet number was seen.
- *Values.* E1 rpm 0.549 (fp64 0.0217); E2 strict pos 2.38e-6, vel 1.18e-6, ang_vel 1.15e-5, quat 2.27e-6 (fallback, reported only: 2.48e-6, 2.17e-6, 2.14e-5, 2.36e-6); E3/E5 lidar tier 1 3.68e-4 m (fp64 1e-4); E5 pos 9.76e-6, obs_state 1.56e-3, reward residual 4.61e-5. E5H h1–h8: pos 6.8e-5/1.43e-4/2.73e-4/1.29e-3/5.07e-3/0.0192/0.0451/0.0886; vel 6.26e-4/9.69e-4/5.09e-3/0.024/0.0596/0.245/0.402/1.25; ang_vel 0.0291/0.118/0.433/1.99/7.56/10.1/14.5/15.3; rpy 5.2e-4/2.29e-3/0.0147/0.0549/0.169/0.372/0.856/0.912.
- *What is lost.* At E5H h5–h8 the fp32 bound is up to ~13× looser than PyBullet's own drift (ang_vel h8 15.3 vs 1.17 rad/s): fp32 rounding grows chaotically over the horizon, so E5H in fp32 checks only that nothing diverges faster than fp32's own rounding does. Per-step agreement stays checked by E1–E5 and the early E5H horizons, where the fp32 term is small. Calibration diffs: `runs/phase12r/gate/fp32_cal.json`.

**A12. E5H: pre-reset correction and a boundary rule for episode ends only the replica has (2026-12-05, user; made AFTER the fp32 E5H result was seen).**
- *Correction (gate bug, not a rule change).* `gate.e5h` read `sim.rigid.pos/vel/ang_vel/quat` after `GpuSim.step`, which autoresets a row the replica marks done. A replica-only episode end therefore compared a freshly spawned drone with Bullet's flying one. The fp32 test-half run failed E5H pos h8 at 6.64 m for exactly this reason: of 12 772 starts, one (row 14403, episode 102, layout 700102) has the replica reach its final goal at h8 while Bullet does not; its position error before the reset is 1.33e-3 m. Fix: at the step where the replica ends the episode, pos is compared from `info["position"]` (pre-reset); vel, ang_vel and rpy are not available before the reset and are dropped for that row from that step on; the row is dropped from every later horizon in the window, since the two episodes are no longer the same flight. With the pre-reset position, pos h8 is 0.0163 m (fp32 bound 0.0886 m). The fp64 E5H result had no replica-only end and is unchanged.
- *Rule (consistent with A9).* Bullet has no episode end inside any window, by the choice of starts, so a disagreement is always a replica-only end. It is **excused** only if it is a boundary case at the step it happens, judged with **E4's band (5e-4 m)**: a success (final goal reached) whose replica goal distance is within 5e-4 m of the goal radius (0.3 m); a collision whose replica clearance at its collision iteration is within 5e-4 m of δ (A9's test). A truncation is never excused: the step counter is restored from the log, so a replica-only truncation means an off-by-one in termination. Excused rows ≤ **1 %** of the starts; unexcused rows = 0. Both fail E5H otherwise. A wrong goal radius or a termination off-by-one gives ends far from the boundary or many of them, and fails.
- *Value seen before the rule.* The one fp32 row is a success 3.1e-5 m inside the goal radius (goal distance 0.299969 m), 1 row in 12 772 (`scripts/p12r/diag/e5h_done.py`, `runs/phase12r/gate/e5h-done-fp32.log`). The rule's numbers (5e-4 m, 1 %) are A9's and E4's; none was chosen from this row.
- *Mirror case (user 2026-12-05, after the fp32 E5H re-run had been read).* As first written, E5H's starts exclude every window in which Bullet ends the episode, so a Bullet-only end (Bullet ends, the replica keeps flying) could not occur and was untested, not passed. Added: a second sample set **e5h_end** = every start k whose rows k..k+h_b−1 lie in one episode with Bullet's first done at row k+h_b−1, h_b ≤ 8; split into halves like every other set (tag "e5h_end"); stepped and compared on every channel up to and including h_b (pos pre-reset at an end step; vel/ang_vel/rpy only for rows that have not ended), then dropped. At h_b a replica that ends with the same cause agrees; one that does not end is a **Bullet-only end**, judged by the same boundary test on the replica at that step (Bullet success: replica goal distance within 5e-4 m of 0.3 m; Bullet collision: replica minimum clearance over that step's control iterations within 5e-4 m of δ; Bullet truncation: never excused); a different cause is unexcused. Replica-only ends before h_b follow the rule above. **Both directions, over both sample sets, count together against the 1 % limit** (of all starts); unexcused = 0. E5H is re-run in fp32 (test half, both sets) and fp64. *Amendment (Claude, post-hoc 2026-12-05, disclosed; written after the code and before the E5H re-run):* at h_b a **Bullet collision** row is not compared on any channel (pos included): Bullet's contact response at that step is not modelled (§P1.2), and on the fixture crash the replica's pos differs by 3.76e-3 m at every h_b. The end itself is still judged as above. Bullet success and truncation rows are compared on every channel as written.

**A13. Clearance speed-up, time-boxed; equivalence before gates; A1 re-measured (2026-12-05, user; registered before any code change and before any A1 re-measurement).** Profiling (`scripts/p12r/diag/step_profile.py`, `clearance_conv.py`) put `geometry.clearance` at 89 % of a 739 ms fp32 step (4090, 4096 envs): one far box-cylinder pair of ~55k never meets the 16-eps stop rule, so every call runs to `CLEARANCE_ITERS` = 1024.
- *Change (two parts, `geometry.clearance` only).* (1) **Conservative pair culling, recomputed at every call from the pose being judged.** For each masked box j (boxes already shrunk): `ub_j` = distance from the drone centre to box j (the centre lies inside the cylinder, so this bounds the pair's value from above; ≤ 0 cases stay ≤ 0); `lb_j = ub_j − r_b`, r_b = sqrt(CYL_RADIUS² + CYL_HALF_LEN²) (triangle inequality). U = min(min_j ub_j, plane term). Pair j is skipped if `lb_j > U + CULL_MARGIN` (CULL_MARGIN = 0.05 m) and reports `lb_j`, which is then > U ≥ the result, so it can never be the minimum. (2) **Per-pair stopping:** the alternating projection iterates only pairs still moving; at every CLEARANCE_CHECK a pair whose box point moved ≤ 16 eps is frozen. Same cap, same tolerance.
- *On motion within a step (user point 2).* Nothing is cached between calls: the bound is evaluated at the exact pose `contact()` judges (physics substep 3 of each control iteration, unchanged), so a pair is skipped only when, at that pose, it provably cannot be the nearest. Speed × dt does not enter because no pose is ever judged with another pose's culling decision. The extra margin and the fast-approach test below are kept anyway.
- *Equivalence first (user point 1).* Before the change, `scripts/p12r/diag/clearance_golden.py capture` stores, from the current code: (a) `clearance` (shrink 0 and CONTACT_SHRINK) on 20 000 fixed poses over layouts 600000–600255 (half random in the room, half within 0.3 m of a box face, edge or corner), fp64 and fp32; (b) a `GpuSim` rollout, 4096 envs × 50 steps, seed-0 uniform actions, autoreset on, fp32 and fp64: every step's obs, reward, terminated, truncated, collided flag, collision iteration, per-iteration clearances and rigid state. Arithmetic order per pair is unchanged but the stopping point is not, so the rule is: **clearance values within 1e-9 m (fp64) / 2e-6 m (fp32); every discrete output (collided, collision iteration, terminated, truncated, success) identical; obs, reward and rigid state bit-identical** (they depend on clearance only through the discrete flags). Any env whose clearance lies within the tolerance of DELTA is listed; a flipped flag fails the check. Then the E4/E5/E5H/E6 gates are re-run in fp32 and fp64 under their existing rules (A9–A12).
- *Tests.* Culling unit tests: a known-bad fixture (culling with r_b = 0 must change a result) and a known-good one; **fast approach:** a drone at max speed toward a box 5 cm away, stepped with and without culling (`CULL_MARGIN = inf` disables it), must give identical clearance trace and collision iteration.
- *Time box (user point 3).* Half a day from 2026-12-05 14:25 EST, i.e. **landed by 2026-12-05 20:00 EST** (code, equivalence, gates, re-profile). If it does not land, the change is dropped, Part 2 proceeds on the current replica, and its throughput (4546 transitions/s fp32 on the 4090) is reported as it is.
- *A1.* The optimised replica is what Part 2 trains against, so the A7 re-measure trigger applies: the **A100 decision run (A8 settings, unchanged) is repeated with the optimised replica and decides**; the 4090 run with the same script is report-only. Both are registered here before either is measured. The earlier result (ratio 1099, A100) stays in the record as the pre-optimisation measurement.
- *Execution.* Implemented on Claude, not Qwen: the change is the culling bound's correctness (judgement), it is ~40 lines inside a half-day box, and the local Qwen server is stopped. Recorded in `scripts/p12r/takeovers.md`.

**A14. A13 lands as option B; A8 made symmetric; fp32 penetration bug fixed (2026-12-05, user; both decisions made AFTER seeing the option A results below).** Option A (culling + per-pair point rule + a distance-plateau stop rule) gave a 248 ms fp32 step but failed the fp32 golden: the plateau rule stopped slow pairs early, separated clearances up to 4.2e-5 off (rule 2e-6). Diagnosis: the cost was one kernel launch per projection iteration, and any non-converging kept pair (flat-on-flat drift) runs all 1024.
- *Change (option B, `geometry.clearance` only).* A13's culling, unchanged; the plateau rule dropped (per-pair stop on the box point moving ≤ 16 eps over a CLEARANCE_CHECK window only); each 32-iteration window runs as one `torch.compile(dynamic=True)` function on CUDA (eager on CPU, and when `COMPILE_WINDOW = False`); Triton FP fusion pinned on (`TRITON_DEFAULT_FP_FUSION=1`, the setting every check below ran with).
- *Decision 1 (A8 made symmetric, user condition).* `torch.compile` is allowed on **both** sides of the A1 ratio with the same settings (`dynamic=True`), or on neither: `a1_precheck.py --compile`, default on in `hpc/a1_a100.sbatch` (`A1_FLAGS`). Each side's first call (one-off compile) is reported separately as `first_call_s`, never inside the rate. All other A8 settings unchanged.
- *Decision 2 (fp32 tolerance, user condition: narrow only if nothing downstream reads clearance below δ).* Consumers checked: the contact flag (sim.py, unaffected); the reward's clearance term (min **lidar** range, not `geometry.clearance`); E5/E6 gate bands (read values at or above δ); strata/delta_cal (fp64). **Part 2's imagination p_contact (R2, §P2 analytic layer reuse) reads `geometry.clearance` on predicted, possibly penetrating states**, so the condition fails and the bug is **fixed, not tolerated**: a pair is reported as −depth when `dist ≤ 1e-9` **or** a cylinder sample point lies strictly inside the box (`depth > 0`, which proves penetration). Cause: projections of a penetrating pair end a few 1e-7 apart in fp32 (and, for 1–3.5 mm penetrations near tangency, above 1e-9 even in fp64 after 1024 iterations), so the old rule reported ~0..1.2e-4 instead of −depth (up to 4 cm off in fp32). Regression test: 6 golden poses × {shrink 0, CONTACT_SHRINK} × {CPU, CUDA}, fails on the old rule.
- *Equivalence rule consequence (set AFTER seeing results).* The golden values below δ are the buggy ones, so: **fp64** — every entry within 1e-9 of the golden except those with exactly the fix signature (golden in [0, δ), new < 0): 8 / 14 / 14 entries (cl0 / clS / rollout); max elsewhere 8.9e-16. **fp32** — entries with both sides ≥ δ within 2e-6 of the fp32 golden (max 5.3e-7 poses, 4.8e-7 rollout); below δ, fp32 is judged against fp64 on the same 20 000 poses with **CROSS_TOL 1e-5** (chosen after seeing a max of 2.2e-6; 1 entry > 2e-6; 0 flag mismatches). Penetrating poses: new fp32 vs fp64 max 5.9e-7 (old fp32 up to 4.0e-2). Both dtypes: flags, collision iteration, obs, reward and state bit-identical to the golden over the 4096 × 50 rollout.
- *Measured (4090, 4096 envs, step_profile.py, A13 baseline 739 ms fp32).* **fp32 149.5 ms/step (27 396 transitions/s), fp64 162.2 ms (25 256 transitions/s)**; clearance 71 / 80 ms of it; one-off compile on the first step 3.8 s. (The 140 ms figure was an estimate and is not used.)
- *Gates re-run on the A14 code (2026-12-05, `gate.sh` with the T15 flags: `--gates e1,e2,e3,e4,e5,e5h,gate3,e6`; fp32 also `--half test --thresholds fp32_thresholds.json`).* **Both gates pass** (74 PASS lines each; the only non-PASS lines are the INFO-level E6 entries T15 already had: fp64 E6.final.gp 0.021355, fp32 E6.final.outcome_agree 46). Metric-by-metric against the T15 results (full run + E5 amended + E5H A12-mirror): 98 of 100 metrics bit-identical in each dtype; only E4 changed (fp64 agree 0.9936 -> 0.9942, band 1.72e-4 -> 2.00e-4; fp32 agree 0.9934 -> 0.9950, band 1.51e-4 -> 1.28e-4). Suite 998 passed (990 + 8 new); ruff 319 = HEAD 319, same error set (the 314 in T16 was counted on a different file set).
- *Execution.* Claude, not Qwen (as A13).

**A15. Sampler starts inside the goal radius: two shares measured in smoke 1, 2 % threshold, fix for all arms (2026-12-06, user; registered BEFORE any smoke number was seen and before T16).**
- *Problem.* T10 found that a draw past the end of a route is clamped to `route_len - 1e-3` (`reset_sampler.py` `draw`), so it starts 1 mm from the final goal. The problem is wider than the clamp. The goal radius is 0.3 m (`EnvConfig.goal_radius`), so any start within 0.3 m of the final goal succeeds on its first step. On a 6 m route the last bin covers 5.6–6.4 m of arc (`BIN_LEN` = 0.8 m), and every draw from 5.7 m on, about 7/8 of that bin, is such a start. The same holds at the intermediate goals: a start within 0.3 m of the end of leg 0 or leg 1 collects the +5 goal bonus (`EnvConfig.goal_bonus`) on its first step.
- *Measured in smoke 1.* Over all training episodes that begin from a sampler draw, two shares are logged and reported: (1) episodes that succeed on step 1, and (2) episodes that collect a goal bonus on step 1 (this includes the episodes in (1)).
- *Threshold and fix.* If EITHER share exceeds 2 % of those episodes, the sampler is changed so that starts are redrawn until none lies within the goal radius of its leg's goal or past the route's end. If both shares are at or below 2 %, the sampler stays as it is and the shares are reported.
- *Scope.* The decision is made before T16 and applies to all arms. P-gpu uses the same sampler, so the comparison between arms is fair either way; but until the fix, the sampler's bin statistics and the logged training success counts are wrong for every arm. Scoring is not affected: scored flights start at the course start and ignore the sampler (`test_scoring_starts_at_course_start`, `test_sim_reset_call_ignores_sampler`).
- *Not changed now.* `reset_sampler.py` is untouched until smoke 1 gives the two shares. Smoke 1 needs runner code that logs them; that code lands with tests before job batch 2.

**A16. E6 in fp32: the 10-step position limit gets an A11-style tolerance; decision rule for the A100 misses (2026-12-06, user; made AFTER the A100 fp32 result E6 final frac10 = 47/50 was seen, but BEFORE any per-course number of that run).**
- *Result that prompted it.* Part 1 fp32 gate on the A100 (job 59614): every check passes except E6 final-policy frac10 = 0.94 (47 of 50 courses within 1 cm of PyBullet after 10 env steps; limit 0.95). The same gate on the RTX 4090 gave 49 of 50, fp64 gave 50 of 50.
- *Gap in the rules.* E6's 1 cm limit (`pos10`) was set for fp64. A11 widened every continuous fp32 limit but treated E6 as an outcome metric and left `pos10` at its fp64 value, although it is a continuous position error.
- *Amended limit.* **pos10_32 = 0.01 m + 10 × max ‖p32 − p64‖**, where p32 and p64 are the fp32-replica and fp64-replica positions after 10 env steps (the last position, if the episode ends earlier), flown closed loop with the E6 policies in one batch on the same device as the judged run (the A100). The max is over both E6 policies and over a calibration course set that is disjoint from C: the 50 spent phase 13 courses 1420000–1420049, used for calibration only, no PyBullet flight and no score is taken on them. Rounded up to 3 significant figures, as in A11. This differs from A11 in one point: A11 calibrates on one half of each sample set and judges the other half; E6 judges all 50 courses of C, so the calibration courses come from outside C. The 95 % share (`frac10`) is unchanged.
- *Decision rule, fixed now.* One A100 job (`scripts/p12r/diag/e6_fp32.py`) computes pos10_32 and then, per policy, the fp32-replica vs PyBullet 10-step error on all 50 courses of C. A "miss" is a course with error ≥ 1 cm.
  1. Every miss is below pos10_32, and pos10_32 itself is below 0.10 m: **fp32 E6 passes under the amended rule**, disclosed as amended after the 47/50 result.
  2. Any miss is ≥ 0.10 m ("tens of centimetres"): **stop; the cause is found before T16.**
  3. Anything else (a miss between pos10_32 and 0.10 m, or pos10_32 ≥ 0.10 m): reported, and the user decides. The 0.10 m line is Claude's reading of the user's "tens of centimetres", fixed here before the numbers.
- *Reported with it (no gate).* Per course: id, the three outcomes (PyBullet, fp32, fp64), goal progress in each, the first env step at which the fp32-vs-PyBullet position gap exceeds 1 cm with the gap one step earlier (gradual growth or a jump), and whether the |Δ mean gp| of the final policy (0.039 on the A100, above the PyBullet self-noise spread of 0.021) comes from the outcome-flip courses alone or from many courses. The misses' ids are compared with the known rounding-sensitive courses 1350019 and 1350033.
- *Not changed.* `gate.py` THRESHOLDS and `fp32_thresholds.json` stay as they are; the A100 gate log stands as recorded, with E6 judged by this amendment.

## 12. Amendment: two short diagnostic runs on the success term (2026-12-07, rev 3: variant N approved by the user with five additions, written in below; variant B awaits the user)

**Why.** The saved actors of all six S runs stop short of goal 3 and hold there (part2-results.md,
"Diagnosis of the end-of-course timeouts"; about 0.41 m from 20 000 iterations on, about 0.30 m in early
saves). The supported cause is `p_succ` inside `term_prob`: near goal 3 it shrinks `survival`, which
multiplies every later reward and the value bootstrap in the actor return (`policy_learner.py:54–65`), while
the goal bonus carries no gradient (`imagine.py:110–116`). So coming closer costs the actor the value of
continuing and, in the gradient, earns it nothing. This has not been tested by changing training. The user
chose (2026-12-07) to keep the nine main runs and the final test as they are, and to run a short run first.

**Two variants, one switch each, both default off.** With both off the code is the code of the nine main
runs. `p_succ` is still computed and stored in `last_terms` in every case. The sampler and `score_actor` use
real-simulator flags and are not touched; `term_prob` feeds only `survival`, the critic's soft dones and the
`Policy/term_prob` log line, and all three change with it.

- **Variant N ("no success term", `--no-success-term`).** `term_prob = p_coll` (`imagine.py:109`). Nothing
  else changes.
- **Variant B ("soft bonus", `--soft-final-bonus`).** `term_prob` is unchanged. The bonus of goal 3 is paid as
  `goal_bonus * p_succ` (differentiable) in place of the hard `goal_bonus * reached` for that goal; goals 1
  and 2 keep the hard bonus. The reward of the step on which termination fires is fully credited
  (`policy_learner.py:60–61`), so this pays the bonus exactly when the soft success event ends the rollout.

| # | Item | SuperMimic | Ours in the main runs | Variant N | Variant B | Status |
|---|---|---|---|---|---|---|
| R2' | What `term_prob` models | Failures only: the two anchor rules (`_compute_term_prob`, wme:132–151). The end of the clip (`motion_end`) is a real-environment termination and is NOT in `term_prob`; imagination runs the full horizon, holds the last reference frame after the clip end and keeps paying tracking reward | Failure (`p_coll`) AND success (`p_succ`); the success bonus is hard, without gradient | Failure only. After goal 3 the rollout continues and pays progress toward goal 3 and the cost terms | As the main runs, but the soft success event pays the goal-3 bonus with gradient | main runs and B: ours (success term added, not forced by the task); N: closer to the paper. The paper has no terminal bonus, so neither is identical |

**Known risk of each, from reading the code (untested).**
- *N:* the critic's goal one-hot clamps to 2 (`imagine.py:74,84`), so for goal 3 it cannot tell "bonus still
  to come" from "bonus paid". Its target is about +5 higher just outside the radius than inside. Without
  `survival` going to zero there, that slope reaches the actor through the bootstrap and points away from the
  goal. N may therefore park again, at a different distance and for a different reason. The analogy with goals
  1 and 2 is weak: after those the one-hot changes and a new target appears; after goal 3 neither happens.
- *B:* the pull exists only while the bonus (5.0) exceeds the critic's value of continuing; the measured
  `Policy/return` near the hover was about 4. If the critic's value near the goal rises to the bonus, the pull
  fades (it does not reverse).

**The runs.** Two runs, S-mlp, seed 0, 8000 iterations each, same command, pools and code as main run
`mlp-s0` (job 59879) plus one flag each. Output dirs `diag-mlp-s0-nosucc` and `diag-mlp-s0-softbonus`. Saves
`ckpt-001000` … `ckpt-007000`, `ckpt-007999`, each scored at save time on the 50 score courses
(1350000–1350049) in the GPU simulator. Budget: `--time=03:45:00` each; expected about 3.1 GPU-h each, 7.5 at
the limits, of the 76.05 left. They are diagnostics: not among the nine runs, not selected from, not flown on
the final-test courses. Why 8000 and two-digit save counts: with the success term, one save's success count
swings between 0 and 46 of 50 within a run (step 4 table), so one save cannot separate "fixed" from "lucky".

**Checks that the run is what it claims.** `meta.json` `cfg` shows the run's switch true and the other false;
`Policy/term_prob` from `log.jsonl` is reported beside `mlp-s0`'s. Code: `Runner.resume` fills a missing cfg
key from the dataclass default (old `resume.pt` files have neither key), with a test; one test per switch
on, and the existing switch-off tests unchanged.

**Reading, fixed before the runs, per variant.** Per save, from `score.json` (`gp`, `outcome`): successes of
50, and "parked" = timeouts with gp >= 0.90. Read over the six saves `ckpt-003000` … `ckpt-007999`.
Reference: saves `ckpt-003000` … `ckpt-008000` of main run `mlp-s0`, side by side (to be confirmed present on
the cluster before submission).
- *Parking removed in the first 8000 iterations:* at least five of the six saves have >= 40 successes and
  <= 5 parked.
- *Parking not removed:* three or more of the six saves have >= 25 parked. For N this does NOT refute the
  `p_succ` cause (see its known risk); `park_probe.py` and `hover_probe.py` on `ckpt-007999` give the park
  distance and the direction of the actor's push, and 0.30 m, 0.41 m or a new distance are different findings.
- *Anything else* (parking gone but collisions up, a new failure after goal 3, a mixed count): reported as
  found; the user decides.
The probes are run and reported for both variants whatever the verdict. One seed at 11 % of the main length
cannot show what a full-length run would score, and the 0.41 m hover of the main runs appeared only from
20 000 iterations on.

**User additions (2026-12-07), part of the approval.**
1. *Control.* Main run `mlp-s0` (job 59879), saves over the same iterations: same arm, seed, pools and
   settings, so the switch is the only difference. (Named above as the reference; it is the control.)
2. *"Parked" as a number.* Fixed above: a timeout with gp >= 0.90. The user's example was a final distance
   to goal 3 of 0.3 to 0.6 m; `score.json` stores only `gp` and `outcome`, and the control's saves cannot be
   rescored with a new field, so the gp rule is used for the verdict and the distances come from
   `park_probe.py` on `ckpt-007999` of each run (reported: share of timeouts ending 0.3 to 0.6 m from goal 3).
3. *Switch off is bit-identical.* A test runs a fixed number of training iterations on CPU with both switches
   off and compares actor, critic and dynamics weights and the logged scalars, bit for bit, against values
   pinned from the code before this change (commit b388d64). The log keys of a switch-off run do not change.
4. *After the last goal in imagination.* With either switch on, each policy update also logs
   `Imag/final_reached` (share of imagined rollouts whose `goal_index` is 3 at the end of the horizon) and
   `Imag/final_dist_after` (mean distance to goal 3 at the end of the horizon over those rollouts; NaN-free:
   0 when none). Computed without gradient; they do not enter any loss.
5. *What "parking removed" leads to, decided now.* A full rerun of all arms does not fit (76.05 GPU-h left,
   27 to 33 h per run). If a variant's verdict is "parking removed": two full-length S-mlp runs (seeds 0 and
   1, N = 75000) with that variant, labelled exploratory, reported beside and not in place of the main
   results, for the 12-18 report; about 62.6 GPU-h at the limits, which fits after the diagnostics (7.5) and
   step 7 (0.5). If both variants pass, N is used (closer to the paper). If neither passes, no long run. Any
   other verdict: the user decides. The long runs are submitted only after the user sees the reading.

**Unchanged.** The pre-registered final test is flown on the nine main runs as planned, without waiting for
these runs. One seed at 8000 iterations tests a mechanism; it is not a replacement result, and the slides and
the report say so.

## 13. Amendment: the long section 12 runs may use a rented A100 (2026-12-07, rev 5: rev 4 approved by the user with one condition and four changes and adversarially reviewed; provider = AutoDL chosen by the user, 13.9 added, its three launcher changes approved by the user 2026-12-07)

**Why.** On 2026-12-07 the Cloud Bursting A100 partition took over 40 minutes to start a node for two of our
jobs (63788 requeued twice, 63795 once). The two long runs of section 12 need about 27 h each and the report
is due 2026-12-18. The user asked for a way to run them on a rented A100.

**What this section allows, and nothing else.** The two full-length S-mlp runs of section 12 item 5 (seeds 0
and 1, N = 75000, variant N only; variant B has no flag in the code) may be trained on a rented machine with
one NVIDIA A100. §P2.0's "Cloud Bursting only" stays in force for everything else: the nine main runs, the
section 12 diagnostic (job 63788), the final test, and every flight on the final-test courses. The course
rule that §P2.0 cites forbids the Torch cluster; a rented machine is not Torch. The 300 GPU-hour budget is
not touched; the cost is the user's own money, under the cap of 13.3.

**Condition of the approval (user, 2026-12-07).** No machine is rented and no money is committed before the
reading of the cluster diagnostic (job 63788) exists. The reading is section 12's, fixed there before the run:
- verdict "parking removed in the first 8000 iterations": the rental may start;
- verdict "parking not removed": nothing is rented;
- anything else: it goes back to the user, and nothing is rented until the user decides.
Work that costs nothing (the plan, the launcher, its tests and gates) may be done before the reading.

**Method-vs-paper table.** One row changes for these two runs only. **L2' (env count / hardware):** "4096
envs of the Part 1 torch simulator on one GPU: an A100 of one memory size, the same for both runs (13.1), on
a rented machine, software as in `env.txt` (13.1)", against L2's "A100 40 GB on HPC Cloud Bursting". Verdict: identical in method, different
machine. No other row changes: same Python command, same flags, same N, same seeds.

**Commit.** The runs use the code of job 63788: `9d14f6d`. The launcher refuses unless the tree is clean and
`git diff --quiet 9d14f6d HEAD -- dreamnav/` passes (later commits may touch only scripts, tests and docs);
both commits are written to `env.txt`. The branch is on the public fork before the machine is rented.

**13.1 Machine and environment.**
- **One GPU model for both runs.** The user names it with the provider, before anything is rented: A100
  40 GB (the cluster's card, preferred) or A100 80 GB (only if the provider has no 40 GB); never one run on
  each. The launcher takes the size as a required setting (`P12R_GPU_GB` = 40 or 80) and refuses unless
  exactly one GPU is visible, its `nvidia-smi` name contains `A100`, and its memory matches that size; the
  exact name and memory go to `OUT/hardware.txt`. Resuming a run on a different machine is refused unless the user
  approves it, and such a run is labelled.
- At least 20 GB of free disk (about 5 GB per run plus the environment); `gcc` present (`torch.compile`
  needs a C compiler); `tmux`, `rsync`.
- Python 3.12 in a plain virtual environment. The package list is a lock file added to the repo, made from
  `pip freeze` inside the cluster overlay (one command for the user; the text is pasted or brought over by
  the route of run-sheet step 9), because `setup_env.sh` line 32 holds ranges, not pins. `torch==2.15.0`
  comes from the `cu132` index. The repo is not installed with `pip install -e .`; the launcher does
  `cd REPO` and sets `PYTHONPATH=REPO`, as `train.sbatch` line 40 does.
- Written to `OUT/env.txt` before training: Python version with patch level, driver version,
  `torch.__version__`, `torch.version.cuda`, cuDNN version, CPU model, the full `pip freeze`, the commits.
  The same lines are read once from a Cloud Bursting job and recorded; every difference is reported.
- Nothing of the user's is put on the rented machine: no NYU login, no GitHub token, no private key. The
  user reaches it with an SSH key made for this machine only, without agent forwarding. The repo comes from
  the public fork by `git clone` over https.

**13.2 Inputs.** The two pool files are rebuilt on the rented machine with
`scripts/p12r/timing_probe.py --build-pools`. Their `sha256sum` is compared with the cluster's
`/scratch/$USER/p12r-pools/train.pt` and `score.pt` (read once by the user, pasted as text). If they differ
(possible: `np.hypot` can depend on the CPU), no run starts; the cluster's two files are brought over by the
route of run-sheet step 9, loaded with `weights_only=True`, compared tensor by tensor with the rebuilt ones,
the result is recorded, and the cluster's files are used.

**13.3 Launcher** `scripts/p12r/cloud/train_cloud.sh ARM SEED N OUT [VARIANT]`, run inside `tmux`. A second
run on the same machine is named in advance with `P12R_NEXT="ARM SEED N OUT VARIANT"`: the launcher starts
it, with `P12R_NEXT` empty, only when the first run has finished all N iterations. The "last run" below is
the run with no `P12R_NEXT`, or any run that stops unfinished.
- runs the command of `train.sbatch` lines 87 to 88 with `--wall-limit` set from the spending cap (see
  "Spending cap" below; the cluster's three S-mlp runs each finished in one stretch);
- `--print-command` prints that command and exits. A test compares it, token by token, with the command
  parsed out of `train.sbatch`, for VARIANT empty and `nosucc`. The only differences allowed are the values
  after `--out`, `--pool`, `--score-pool` and `--wall-limit`. The test is checked against a planted
  difference (a dropped `--compile`, and a wrong flag for `nosucc`);
- same refusals as `train.sbatch` for an unknown VARIANT and for VARIANT with `ppo`;
- **crash restart, which is new behaviour.** `train.sbatch` resubmits only after a clean wall-limit stop and
  never after a crash. Here a restart is made only after a non-zero exit of the training command, with
  `--resume`, only if the iteration in `resume.pt` is higher than at the previous start, at most 8 times.
  An exit of 0 before iteration N is the cap's hard stop (below) and is never restarted.
  `resume.pt` is written at saves (every 1000 iterations), so a restart redoes up to 999 iterations, and two
  crashes inside the same 1000 iterations stop the launcher. Every restart is written to
  `OUT/restarts.txt` with the time and the iteration, and a run with any restart is marked in the report:
  no main run was restarted, and resume bit-identity on CUDA was shown only at toy width (T13), not at
  full size.
- **Spending cap, enforced by the launcher (user, 2026-12-07).** The launcher refuses to start without the
  hourly rate (`P12R_RATE`, dollars per hour) and the cap (`P12R_CAP`, dollars). The cap is the user's
  figure; unless the user states another, it is 69 GPU-hours (66 for the two runs, 3 for the checks) times
  the rate, plus 25 % for restarts and idle time, i.e. 86.25 times the rate. With two machines the user
  divides the cap between them and each launcher enforces its share.
  - *Cost so far.* Once a minute the launcher writes the machine's boot id and up-time to a ledger file
    outside `OUT`. Hours so far = the highest up-time seen for each boot id, summed over boot ids: powered-on
    time counts whether or not a run is going (setup, checks, idle, both runs), powered-off time does not.
    Cost so far = rate times those hours, plus `P12R_SPENT` (default 0), the dollars the user adds for
    anything the ledger cannot see: an earlier machine, a boot in which the launcher never ran, or
    powered-off time that the provider bills.
  - *Hard stop.* At every start and every restart the launcher recomputes the time the cap still pays for
    and passes it as `--wall-limit`, less 75 minutes (60 for the wait for `PULLED` below, 15 for the last
    save, the manifest and the last pull). If that leaves less than 600 seconds the launcher does not
    start the run: 0 means "no limit" to the runner (`runner.py` 221). At the limit the runner stops by
    itself with exit 0 and writes `resume.pt` (`runner.py` 221 to 224), as a cluster wall-limit stop does;
    the launcher writes `OUT/cap-stop.txt` and does not restart.
  - *Projected stop.* The launcher takes its own samples, once a minute, of the clock and of the iteration
    in the last line of `log.jsonl` (the log has no clock time, and its `wall_s` leaves out saving and
    scoring). Speed = seconds per iteration over the samples of the last 1000 iterations, leaving out the
    first 100 iterations after each start (compile warm-up); no projection is made before 200 iterations
    of samples exist. Every 10 minutes: projected cost = cost so far + rate times remaining iterations
    times speed, where remaining iterations include the N of `P12R_NEXT` if it is set. If that passes the
    cap, the launcher waits for the next save, stops the run just after that save's `resume.pt` is written
    (it is written after the save's `score.json`, atomically: `runner.py` 261 to 266, 285 to 287), writes
    `OUT/cap-stop.txt` with the numbers, and does not restart or start `P12R_NEXT`. The run can be resumed
    if the user raises the cap; it then counts as a restarted run.
- **Manifest.** When a run finishes or stops for good, the launcher writes `OUT/MANIFEST.sha256` last, after
  `cap-stop.txt` and `restarts.txt`: the `sha256sum` of every file in `OUT` except the manifest itself,
  `PULLED`, `shutdown.txt` and `resume.pt.tmp`.
- **Shutdown when the work ends.** The launcher deletes `OUT/PULLED` at every start. After the manifest of
  the last run it waits for `OUT/PULLED`, which the PC's pull writes over SSH once its copy matches the
  manifest (13.4); the file must contain the sha256 of the current `MANIFEST.sha256`, or it is ignored. Then
  it powers the machine off (`sudo -n poweroff`; the launcher refuses to start if `sudo -n true` fails,
  unless the user sets `P12R_NO_POWEROFF=1`, which means the user stops the machine by hand). If `PULLED`
  has not appeared after 60 minutes it powers off anyway, but only where the user has confirmed with the
  provider that a powered-off machine keeps its disk (`P12R_POWEROFF_KEEPS_DISK=1`); otherwise it keeps
  waiting and writes that to `OUT/shutdown.txt`. That wait bills without a bound, so the PC's pull prints a
  warning on every pass in which the machine is up and no training command is running; the same warning
  covers a reboot, after which no launcher is left to power the machine off. Whether a powered-off machine
  still bills, and whether it must be deleted in the provider's console to stop billing, differs by
  provider: the user checks this when choosing one, and deleting the machine stays the user's step.

**13.4 Copies off the machine.** Every 30 minutes the user's PC pulls `OUT` with `rsync` over SSH, excluding
`resume.pt.tmp`; the pull starts from the PC, so no credential sits on the rented machine. At the end the
launcher writes the manifest of 13.3; the PC copy must match it before the machine is deleted; when it
matches, the pull writes `OUT/PULLED` on the machine with the manifest's sha256, which lets the launcher
power it off (13.3). Each pass of the pull also asks the machine whether a training command is running and
prints the warning of 13.3 if none is. Pulled `.pt` files are only ever loaded with `weights_only=True`. The saves then go to
`/scratch/$USER/p12r/runs/` on the cluster by the route of run-sheet step 9, for the CPU flights of 13.6.

**13.5 Checks before a long run (all must pass; each is recorded in part2-results.md).**
1. Pools: 13.2.
2. Timing: 300 iterations of S-mlp seed 0, variant N, into a throwaway directory. The measure is the
   difference of the `wall_s` field between the `log.jsonl` lines of iterations 100 and 290 (after compile
   warm-up, no save in between), divided by 190. Cluster: about 1.2 s. Above 1.5 s: stop and ask the user. GPU memory:
   `nvidia-smi --query-gpu=memory.used` sampled every 10 s during the run; the maximum is recorded; above
   36 GB: stop and ask the user.
3. Kill and resume, testing the launcher and not bit-identity: a throwaway run with N = 2300 is killed
   between iterations 1100 and 1900; the launcher must restart it by itself from the `resume.pt` of the save at iteration 1000, reach 2300,
   write exactly one line in `restarts.txt`, and leave `log.jsonl` with no missing and no repeated iteration.
4. One pull to the PC completes and the manifest check of 13.4 passes on the throwaway run.
5. Cap stop: a throwaway run in a new directory with N = 2300 and a cap set so that the projection passes
   it between iterations 300 and 900 must stop by itself just after the save of iteration 1000 (`ckpt-001000`
   present, `ckpt-002000` absent), write `cap-stop.txt`, not restart, and leave a `resume.pt` from which
   `--resume` with a raised cap reaches 2300. Separately, with a cap whose paid time less 75 minutes is under
   600 seconds, the launcher must refuse to start.
6. Power-off, last: after the pull has written `PULLED` for the run of check 5, the machine must be
   unreachable by SSH from the PC within 5 minutes; a `PULLED` left from an earlier pull, with another
   manifest's sha256, must not trigger it. If the provider cannot start a powered-off machine again, the user
   decides before this check whether to make it on a separate short rental.

**13.6 How the rented runs are read (proposed; section 12 item 5 fixes only seeds, N and the label).**
- **Primary measure, named before the runs (user, 2026-12-07):** the number of successes in the PyBullet
  flights on the C courses, at the save picked by the main runs' selection rule (§5: a stride of
  ceil(saves / 20) plus the final save, 20 saves of the 76, are flown on C in PyBullet with
  `select_part2.py`, as run-sheet step 4 did, on a Cloud Bursting CPU partition; the pick is the save with
  the highest mean goal progress, ties to the earlier save, `best_on_c` in `select_part2.py` 51 to 53). The
  pick is by goal progress and the primary number is the successes at that save; its mean goal progress is
  given beside it. A parked save can have high goal progress, so the pick is not always the save with the
  most successes; this is the rule the main runs used and it is not changed. It is given for each
  rented run beside the same number of its control, main runs mlp-s0 and mlp-s1. This number is the result;
  where a supporting number points the other way, the report says so and the primary number still stands.
- **Supporting numbers:** (a) the in-run GPU-simulator `score.json` of all 76 saves; (b) the share of parked
  flights, with section 12's definition and no other (a timeout with goal progress at least 0.90), in the
  flights of the primary measure and in (a). Same numbers for the controls, same saves.
- **Exploratory, and why.** The C courses were already used to select the saves of the main runs, and the
  primary number is taken at the save that did best of 20 flown saves on those same courses, so it is biased upward, for the
  rented runs and the controls alike. No pass or fail threshold is set: two seeds do not carry one. The
  report states both points.
- **Machine against variant, without a control run (user, 2026-12-07; replaces the optional 27 GPU-hour
  run).** The rented seed-0 run and the cluster diagnostic (job 63788) share code (`9d14f6d` under
  `dreamnav/`), seed, pools and variant; the total length N only ends the loop (`runner.py` 199, 222), so
  their first 8000 iterations are the same procedure on two machines. They will not match bit for bit.
  Compared: the diagnostic's saves `ckpt-003000` … `ckpt-007000`, `ckpt-007999` against the rented run's
  `ckpt-003000` … `ckpt-008000`, on successes of 50 and parked of 50 from `score.json`.
  1. Section 12's reading rule is applied to the rented run's six saves; the verdict is set beside the
     diagnostic's.
  2. Per rented save, whether its success count and its parked count lie inside the diagnostic's
     save-to-save swing (lowest to highest of its six saves, each count separately); reported as a count
     of six for each.
  The comparison is made when the rented run passes iteration 8000 (about 3 hours in) and is shown to the
  user then; the run goes on unless the user stops it. Limits, stated in the report: it covers only the
  first 8000 of 75000 iterations; the swing comes from six saves of one run, so a save from the same
  process can fall just outside it by chance; and there is no such comparison for seed 1.
- The final-test courses 1430000–1430149 were flown once (job 63732) and are not flown for these runs.
- Reported beside the main runs, never in place of them, never pooled with cluster seeds in a
  pre-registered row, labelled exploratory and with the hardware and `env.txt` differences.
- **Stated caveat in the report:** these runs differ from their controls in two things at once, the variant
  and the machine. The 8000-iteration diagnostic on the cluster (job 63788) is the only same-machine
  comparison, and the comparison above covers the machine only over those 8000 iterations. No bit-level claim is made in either direction: two same-seed jobs on two A100 nodes of the
  same cluster partition already differed from iteration 20 (part2-results.md, launch gate).
- Wall-clock time on the rented machine is not used in any speed claim.
- Two runs use two machines, or one machine one after the other. Two runs on one card are not allowed.

**13.7 Gates.** `bash -n` on the launcher; the command-equality test of 13.3 with its planted-defect checks;
tests of the ledger sum, the wall-limit arithmetic (with the under-600-seconds refusal), the restart rule
(exit 0 is not restarted) and the `PULLED` sha256 check, each run against a planted defect;
ruff at the baseline; the full suite. Live smokes = the six checks of 13.5 on the rented machine.

**13.8 Questions for the user (answered 2026-12-07 unless marked open).**
1. Approve this section? Yes, on the condition written under "Condition of the approval", and with one GPU
   model for both runs (13.1).
2. Spending cap? The user's figure; the formula and the launcher's enforcement are in 13.3. **Open:** the
   figure in dollars, which needs the provider's hourly rate.
3. Provider: the user's choice; any plain Linux machine with one A100, SSH, `tmux`, `rsync` and `gcc` fits.
   The user creates the account, pays, and holds the SSH key. **Open:** the provider, and with it 40 or
   80 GB, and what a powered-off machine bills and keeps there (13.3).
4. The reading in 13.6? Yes, with the primary measure named there and the exploratory statement.
5. An extra rented control run? No. Replaced by the comparison with the cluster diagnostic in 13.6.

**13.9 Provider: AutoDL (user, 2026-12-07). Items 1 to 3 below change 13.3 and were APPROVED by the user on 2026-12-07. The rest records facts.**

Source of the facts: AutoDL's own help pages (`autodl.com/docs/`: price, instance_data, save_money, ssh,
daemon, network_turbo, env), read 2026-12-07. The hourly rate (about 3.45 yuan for an A100-PCIE-40GB) comes
from third-party price pages of November and December 2026; the rate on the order screen is the one used.

Facts.
- The machine is a container, pay-as-you-go, billed by the second from power-on to shutdown, whether or not
  the GPU is used. Login is `root` over SSH on a host and port shown in the console; a public key is added in
  the console. The user registers, pays and holds the key (13.1 unchanged).
- A shut-down instance stops billing and keeps its system disk (30 GB) and data disk (`/root/autodl-tmp`,
  50 GB free of charge). After 15 days of continuous shutdown the instance is released and its data erased.
  So `P12R_POWEROFF_KEEPS_DISK=1` holds on AutoDL, and no deletion is needed to stop the billing.
- The GPU is not reserved while the instance is shut down. A restart can wait for a free card. The help pages
  do not say whether a restart can land on another GPU model; the launcher's hardware check of 13.1 covers it.
- `tmux` and `rsync` are not preinstalled (`apt-get install -y tmux rsync`). GitHub is reached through
  AutoDL's proxy (`source /etc/network_turbo`, no credential involved, no promise of stability); the launcher's
  setup turns it on only for `git clone` and `pip`, and unsets it before any training command.
- `REPO`, the virtual environment and `OUT` live on `/root/autodl-tmp` (the 30 GB system disk is too small to
  be relied on); the ledger file lives on the system disk under `/root`, outside `OUT`.
- GPU size: `P12R_GPU_GB=40` for both runs.
- Billing mode: pay-as-you-go (`按量计费`) only. The prepaid day/week/month mode reserves the card but bills
  whether or not the instance is on, which the launcher's ledger does not model.
- The account balance is not a hard stop (price page): when it runs out the instance keeps running and
  billing, and above 50 yuan of arrears the platform may delete the data. The launcher's cap stays the
  control; the user may also top up no more than the cap, as a second line.
- Payment is by WeChat Pay, Alipay or bank transfer; the price page lists PayPal as not yet available.

Changes to 13.3 (approved).
1. *Power-off command.* `sudo -n poweroff` becomes AutoDL's own `/usr/bin/shutdown` (the help pages give the
   full path). The launcher takes the command from `P12R_POWEROFF_CMD` (default `/usr/bin/shutdown`) and
   refuses to start if its first word is not an executable file, unless `P12R_NO_POWEROFF=1`. The `sudo -n
   true` check is dropped: the login is root.
2. *Clock of the ledger.* In a container the kernel's boot id and up-time can be the host's, not the
   instance's, and then 13.3's "highest up-time per boot id" would count the host's weeks. The ledger keys on
   the start time of process 1 of the container instead: once a minute the launcher writes that start time
   and the seconds since it; hours so far = the highest value seen for each start time, summed. Before check 1
   of 13.5, a new check 0: the user reads the power-on time from the console, and the launcher's figure must
   agree with it within 2 minutes. If it does not, the ledger falls back to counting only the minutes in which
   the launcher itself was alive, and the user enters the rest in `P12R_SPENT`.
3. *Money unit.* `P12R_RATE`, `P12R_CAP` and `P12R_SPENT` are in yuan. Default cap = 86.25 times the rate on
   the order screen (297.56 yuan at 3.45 per hour). "Dollars" in 13.3 reads "yuan" for these runs.

Unchanged: the condition of the approval (no instance is started before the reading of job 63788), one card
for both runs, the checks of 13.5 (check 6 uses a restart from the console; if no card is free at that
moment the user decides whether to wait), 13.4, 13.6, 13.7. 13.7 gains one test: the ledger sum keyed on the
process-1 start time, against a planted defect.

## 14. Amendment: a third rented seed and a fresh-course final test of the no-success-termination variant (2026-12-08, rev 3 APPROVED by the user 2026-12-08, see 14.12, which governs where it differs from the rest; earlier status: seed 2 on a second rented machine approved by the user 2026-12-08; adversarially reviewed, findings in 14.11, which governs where it differs from 14.1 to 14.10; 14.3 to 14.11 await the user)

**14.1 Why.** The pre-registered final test (§5, §6, job 63732) stands: the final checkpoints of the S arms
collapsed (S-mlp 10 of 450, S-gru 1 of 450) against P-gpu 406 and P-sim 415. Section 12 named one cause, the
success termination, and the cluster diagnostic (job 63788) and the first 8000 iterations of the rented
seed-0 run showed no parking without it. Section 13.6 reads the rented runs on the C courses only, which is
biased upward and carries no threshold. This amendment adds what a confirmation needs: a third seed, a
never-flown course span, thresholds written before any flight, and the baselines on the same courses. It adds
a second, labelled result. It replaces nothing.

**14.2 Seed 2 (approved by the user, 2026-12-08).** One more run, identical to the two of section 12 item 5
except for the seed: arm `mlp`, seed 2, N = 75000, variant `nosucc`, label `rent-mlp-s2-nosucc`, code
`9d14f6d` under `dreamnav/`. Its control is main run mlp-s2.
- It runs on a second AutoDL instance with an A100-PCIE-40GB (13.6: "two machines"). Sections 13.1 to 13.5
  and 13.9 apply to that machine as written, each check of 13.5 is run and recorded for it, and its
  `env.txt` and `hardware.txt` are kept beside the first machine's.
- It is launched with `train_cloud.sh mlp 2 75000 <OUT> nosucc` and no `P12R_NEXT`. The command-equality test
  of 13.3 must pass for it.
- Cost: about 30 hours at 3.28 yuan per hour, about 100 yuan, added to the figure of section 13. No cost cap
  is set (user, 2026-12-08, as for seeds 0 and 1).
- There is no machine-against-variant comparison for seed 2 (as for seed 1, 13.6).

**14.3 What had been seen when this was written.** Stated so the reader can judge how blind each number is.
- Seen: the cluster diagnostic (job 63788, 8000 iterations, seed 0); the rented seed-0 run's in-run
  GPU-simulator `score.json` for saves 3000 to 38000 (45 to 50 successes of 50 and 0 to 5 parked at saves
  20000 to 38000).
- Not seen: any PyBullet flight of any rented run; anything of rented seed 1 (not started) or seed 2 (not
  started); any flight of any checkpoint on the span of 14.4.
- The commit that adds this section and registers the span is the timestamp. Any rented-run PyBullet flight
  made before that commit voids 14.6 for the run concerned, and the report says so.

**14.4 The span.** Courses **1440000–1440149** (150 courses, scenario `challenge`; unused on main and on this
branch, next block in the per-phase pattern) are registered in `data/planned-ranges.json` as
"phase 12r follow-up final test" in the same commit as this section. Each checkpoint of 14.5 is flown on
them once. They are not used for selection, by any arm, before or after.

**14.5 What is flown (PyBullet, then the GPU simulator).** The procedure of §5 "Final test", with the span of
14.4 in place of 1430000–1430149 and nothing else changed (same success, collision and timeout definitions,
same goal-progress code, same flight script apart from the span and the list of runs).
1. **Variant:** for each of the three rented runs, the three checkpoints of §5: the final one; the best-on-C
   one, picked by the rule of 13.6 from that run's own PyBullet C flights; the median-of-last-3 one.
2. **Original:** for main runs mlp-s0, mlp-s1 and mlp-s2, the same three checkpoints that job 63732 flew
   (already selected; nothing is selected again).
3. **Baselines:** the three P-gpu finals and the three P-sim finals that job 63732 flew.
4. Each final checkpoint of items 1 to 3 is then flown on the same span in the GPU simulator, only after all
   PyBullet rows are recorded, and never used for selection (§5).
S-gru is not flown: it has no variant run. `final_fly.py` and `final_part2.py` hard-code the span and the
set of runs (`FINAL_IDS`, line 34 of each); the plan adds the span and the run list as inputs, with tests
that fail on a planted wrong span and on a row from another span.

**14.6 Measures and predictions (falsifiable; thresholds are proposals until the user fixes them).**
The headline number is the count of strict successes of 450 (150 courses, three seeds) at the **final**
checkpoints, for variant, original, P-gpu and P-sim, with mean goal progress and the outcome breakdown
(success, parked, collision, other timeout) beside it. A parked flight is not a success (section 12's
definition, no other).
- **F1, no collapse** (prediction 2 of §6, posed again): for at least 2 of the 3 rented runs, the final
  checkpoint's goal progress on the span is within 0.10 of its best-on-C checkpoint's goal progress on the
  span.
- **F2, the final policy works:** the variant's final checkpoints total at least **360 of 450** successes
  (0.80), and no seed is below 100 of 150.
- **F3, close to PPO:** the variant's final-checkpoint total is within **45 successes** (0.10 of 450) of
  P-gpu's final-checkpoint total on the same span. Variant above P-gpu passes.
- **Control reading, no threshold:** the original S-mlp finals on the new span. If they do not collapse
  there (total above 225 of 450), the comparison of variant against original is marked not interpretable and
  the report says the collapse did not repeat.
- **Reading.** F1 and F2 pass: "the late collapse is removed by dropping the success termination, on fresh
  courses". F3 also passes: "and the final policy is within 0.10 of PPO". Any fail is reported as a fail in
  the same table; no threshold, checkpoint or seed is changed after a flight.
- **Blind subset.** Every number is also given for seeds 1 and 2 alone, because seed 0 was partly seen
  (14.3). Where the two-seed reading and the three-seed reading disagree, the report gives both and the
  three-seed verdict is marked as depending on seed 0.
- **Supporting, no prediction:** the best-on-C and median-of-last-3 rows; transitions to 0.90 on the
  GPU-simulator curve of each rented run beside prediction 3's figures; the sim-to-sim gap of the finals.

**14.7 What does not change.** The main table and the verdicts of predictions 1 to 5; the primary measure of
13.6 (still reported, still exploratory); the span 1430000–1430149 (not flown again); the rule that
wall-clock time on a rented machine supports no speed claim (13.6).

**14.8 Limits, stated in the report.**
- The variant was chosen after the pre-registered test failed. This is a confirmation of a post-hoc fix.
- Seed 0's training curve was partly seen before the thresholds were written (14.3).
- The rented runs differ from their controls in variant and machine at once (13.6).
- The baselines are not retrained; their job-63732 checkpoints are flown on new courses.
- The thresholds of F2 and F3 were set by us after seeing seed 0's in-run scores, which were above both.

**14.9 Order.** (1) This section and the span registration are committed. (2) Adversarial review; user
approval of 14.3 to 14.10 and of the F2 and F3 thresholds. (3) The plan's code changes pass their gates.
(4) When all three rented runs have ended and are copied: C flights and the pick of 13.6. (5) The PyBullet
flights of 14.5 items 1 to 3, in one job where the queue allows. (6) The GPU-simulator flights of item 4.
(7) The table and verdicts go into part2-results.md under their own heading.

**14.10 Questions for the user (open).**
1. F2 and F3 thresholds: 360 of 450 with no seed under 100, and within 45 of P-gpu. Accept or change.
2. S-gru left out of the new flights. Accept, or fly its job-63732 checkpoints as a second control.
3. The flights run on a Cloud Bursting CPU partition as run-sheet step 4 did (the user types the lines), or
   on the user's PC if the hours are short.

**14.11 Rev 2: changes from the adversarial review (2026-12-08). Where 14.1 to 14.10 differ, this governs.**
1. **F1 is on strict successes.** The collapsed main runs passed prediction 2 on goal progress (2 of 3 seeds)
   while succeeding on 10 of 450, because parked flights score 0.81 to 0.90. F1 becomes: for at least 2 of
   the 3 rented runs, the final checkpoint's successes on the span are at least its best-on-C checkpoint's
   successes on the span minus 15 (of 150), in PyBullet. If both are the same save, F1 passes for that run.
   The goal-progress version (absolute difference at most 0.10, as `final_part2.py` 105) is a supporting row.
   14.1 reads: the S finals passed prediction 2 on goal progress while succeeding on 10 and 1 of 450.
2. **F2 and F3, exact.** F2: the variant's three final checkpoints total at least 360 of 450 successes in
   PyBullet, and each seed's final checkpoint has at least 100 of 150. F3: variant total ≥ P-gpu total − 45,
   both at final checkpoints in PyBullet on the span. F3 is read only together with F2 and is worded "within
   0.10 of P-gpu", never "of PPO" (P-sim was higher). Stated: with P-gpu at 406 on the old span, F3 is close
   to F2; 45 is about 5 binomial standard deviations of a 450 count.
3. **The reading depends on the control.** Original S-mlp finals on the span: at most 45 of 450 = "collapse
   repeated"; 46 to 225 = "collapse partly repeated"; above 225 = "collapse did not repeat". The sentence
   "the rented runs without the success termination show no late collapse where the original runs collapse,
   on fresh courses" is used only if F1 and F2 pass and the control reads "collapse repeated". It is never
   worded "removed by": variant and machine differ together (14.8).
4. **Two-seed blind subset has its own thresholds** (seeds 1 and 2): F1 both runs; F2 at least 240 of 300 and
   neither below 100; F3 variant ≥ P-gpu (seeds 1 and 2) − 30. Stated: seeds 0 and 1 share a machine, seed 2
   is on another.
5. **Which runs count.** A run counts only if it reaches `ckpt-074999` from one launch (launcher restarts
   allowed and marked). A run that does not is not relaunched and not replaced; no seed other than 0, 1, 2
   is trained for this section. With fewer than three counting runs F1 to F3 are "not evaluated (n < 3)" and
   the rows are exploratory.
6. **Freeze.** The thresholds and rules of 14.6 and 14.11 are fixed by a commit, made after the user's
   approval and pushed to the fork `yikai` (the user's yes is needed for the push) before any C or span
   flight of a rented run. That commit records the highest save of each rented seed whose in-run score had
   been seen. Hash and push time go into part2-results.md. Seen in addition to 14.3: the rise in collisions
   in rented seed 0 after iteration 25000 (8 in saves 20000 to 38000, 3 of 50 at 29000); the whole job-63732
   table, including P-gpu 406; in-run scores of the rented runs go on being seen until the freeze.
7. **One file, one commit, one host type.** All rows of 14.5 items 1 to 3 go into one named FINAL file, flown
   from one commit (recorded), on one host type, with the same `--workers`; a second file or a mix voids the
   test (PyBullet outcomes move with the host, amendment A10). The span is a named constant selected by a
   flag, not a free `--courses` input. The variant is its own arm, `S-mlp-nosucc` (rows are keyed on arm,
   seed, pick and simulator, and would collide with the original S-mlp). Items 2 and 3 are flown by
   checkpoint label, checked against job 63732's FINAL.json rows; a label mismatch stops the tool.
8. **Uncertainty, reported:** per-seed counts; the binomial 95 % interval of each 450 total; the
   course-paired difference variant minus P-gpu with its interval. Three seeds support no between-seed
   interval, and the report says so.
9. **GPU-simulator flights (14.5 item 4)** cover the variant, original and baseline finals; the 0.05 limit
   of prediction 5 is report-only here. The parked split needs code in `final_part2.py` (per-flight goal
   progress and outcome are already stored by `final_fly.py`); the plan names it.
10. **Registration.** `data/planned-ranges.json`, `tests/test_p12r_ranges.py` and
    `tests/test_gpusim_layout_pool.py` (both pin the range list) change in the same commit as this section.
11. **Second machine (corrects 14.2).** The cap is `P12R_CAP=99999` as on the first machine; the rate is
    read from the order screen. Which of the checks of 13.5 are repeated on it is the user's decision (open;
    proposed: 0, 1, 2 and 4, with 3, 5 and 6 recorded as not repeated because the launcher is unchanged).

**14.12 Rev 3: the user's approval (2026-12-08). Where 14.1 to 14.11 differ, this governs.**
1. **Approved as written:** 14.3 to 14.11, with F2 at 360 of 450 and no seed below 100, and F3 at a margin of
   45 (two-seed subset: 240 of 300, neither below 100, margin 30). Answers to 14.10: (1) thresholds
   accepted; (2) S-gru is not flown, so every statement of this section covers S-mlp only; (3) the flights
   run on the Cloud Bursting CPU partition, the host type of job 63732. The PC is used only if the queue
   would pass 2026-12-18, and then every row of 14.5, baselines included, is flown on the PC (14.11 item 7).
2. **Second machine, as done (corrects 14.2 and 14.11 item 11).** AutoDL instance `db401188fa-71bb3437`, one
   A100-PCIE-40GB, 3.28 yuan per hour, `P12R_CAP=99999`. Of the checks of 13.5 only check 1 (pool
   checksums) was run; speed and GPU memory (check 2's limits) were read off the first 300 iterations of the
   real run (1.17 seconds per iteration, peak 26447 MiB). Checks 0, 3, 4, 5 and 6 were not repeated (user's
   decision: the launcher and copy script are the files tested on the first machine). Seed 2 started
   2026-12-09 07:31 Beijing time. Details: part2-results.md "Rented machine 2: seed 2".
3. **Seen at the freeze (14.11 item 6).** Rented seed 0: in-run `score.json` up to save 38000; after that only
   iteration counts. Rented seed 1: not started, nothing seen. Rented seed 2: wall-clock times of
   iterations 0 to 310 and the training-log line of iteration 0; no `score.json`. No PyBullet flight of any
   rented run, and no flight of any checkpoint on 1440000–1440149.

## 15. Amendment: replication of the no-success-termination variant with the GRU arm, cluster hardware and the cost table (2026-12-10, rev 3 APPROVED by the user 2026-12-10, see 15.17, which governs where it differs from the rest; adversarially reviewed, findings in 15.16, which governs where it differs from 15.1 to 15.15)

**15.1 Why.** The follow-up test of section 14 passed (S-mlp-nosucc 441 of 450 against P-gpu 416), but it is
weaker than the first final test (§5, §6) in four ways, three of which part2-results.md lists under "Limits":
1. the variant runs were trained on rented machines, the controls and baselines on the cluster, so variant
   and machine differ together (14.8);
2. only the MLP actor was run; S-gru has no variant run (14.12 item 1);
3. the cost table of §5 (transitions, wall-clock, imagined transitions, world-model error) has no row that
   can be compared with P-gpu, because rented wall-clock supports no speed claim (13.6);
4. the variant was chosen after the pre-registered test failed.
This amendment closes 1 to 3 as far as the remaining compute allows and narrows 4 with a second frozen plan on
never-flown courses. Item 4 cannot be removed. It adds a third, labelled result. It replaces nothing.

**15.2 The compute fact that shapes the design.** The cluster allocation is 300 A100-hours. The last reading
(2026-12-07) was 223.95 used, 76.05 left. Used since then: job 63788 (2.85), job 63795 (at most 0.5), and the
2026-12-10 jobs 72160 and 72300 to 72302 (elapsed not read). At most 72.7 GPU-hours are left; the true figure
is lower and has not been read. One full S run used 26.53 to 29.45 GPU-hours and was submitted with a limit
of 32 (mlp) or 33 (gru) hours. So the cluster holds **at most two** more full S runs. A replication of both S
arms on the cluster needs six. The design below therefore splits the runs; 15.14 question 1 lists the
alternatives.

**15.3 Runs (five new; nothing else is trained).** All: N = 75000, variant `nosucc`
(`--no-success-term`), code under `dreamnav/` as at `9d14f6d` (unchanged at `da74fc5`: `git diff 9d14f6d
da74fc5 -- dreamnav/` is empty), one launch each.
1. **Cluster, MLP, seeds 1 and 2** (`clu-mlp-s1-nosucc`, `clu-mlp-s2-nosucc`): `sbatch --time=32:00:00
   scripts/p12r/hpc/train.sbatch mlp SEED 75000 $R/clu-mlp-sSEED-nosucc nosucc` on partition `c12m85-a100-1`,
   the partition of the nine main runs. Each has a cluster control (main run mlp-s1, mlp-s2: same partition,
   same seed, other variant) and a rented twin (`rent-mlp-s1-nosucc`, `rent-mlp-s2-nosucc`: same seed, same
   variant, other machine). Seeds 1 and 2 are the seeds of the blind subset of 14.6. P-gpu s1 and s2 were
   trained on the same partition, so wall-clock can be compared.
2. **Rented, GRU, seeds 0, 1 and 2** (`rent-gru-s0-nosucc`, `rent-gru-s1-nosucc`, `rent-gru-s2-nosucc`):
   `train_cloud.sh gru SEED 75000 <OUT> nosucc` on AutoDL instances with one A100-PCIE-40GB each. Sections
   13.1 to 13.5 and 13.9 apply. The launcher has only run arm `mlp`; before the first GRU launch the
   command-equality test of 13.3 must pass for `gru`, and check 2 of 13.5 (speed and GPU memory over 300
   iterations) is run for `gru` on each instance used. Their controls are main runs gru-s0 to gru-s2.
3. **Not retrained:** the three rented S-mlp-nosucc runs, the six original S runs, P-gpu and P-sim.

**15.4 Method against the paper.** No row of the table in §3.1 changes. The only difference from the nine
main runs is row R2′ of section 12 (variant N: `term_prob = p_coll`), which is closer to the paper than the
main runs and not identical to it (the paper has no terminal bonus). The GRU actor is our arm beside the MLP
arm, as in §4. The adversarial review checks this paragraph against §3.1 and section 12.

**15.5 What had been seen when this was written.**
- Seen: everything in part2-results.md, including the whole section 14 table (S-mlp-nosucc 441, P-gpu 416,
  P-sim 417, control 9) and job 63732's table; the cluster diagnostic (job 63788, seed 0, 8000 iterations).
- Not seen, because it does not exist: any S-gru run without the success term; any cluster run of the
  variant beyond 8000 iterations; any flight of any checkpoint on the span of 15.6.

**15.6 The span.** Courses **1450000–1450149** (150 courses, scenario `challenge`, next block in the
per-phase pattern) are registered in `data/planned-ranges.json` as "phase 12r replication final test" in the
same commit as this section, with `tests/test_p12r_ranges.py` and `tests/test_gpusim_layout_pool.py`. Each
checkpoint of 15.7 is flown on them once. They are not used for selection by any arm, before or after.

**15.7 What is flown (PyBullet, then the GPU simulator).** The procedure of §5 "Final test" as amended by
14.5 and 14.11 items 7 to 9, with the span of 15.6 and nothing else changed.
1. **New runs (5):** the three checkpoints of §5 each: final; best-on-C by the rule of 13.6 from that run's
   own PyBullet C flights; median-of-last-3. 15 rows.
2. **Rented S-mlp-nosucc (3):** the same three checkpoints job 72152 flew (labels read from the follow-up
   FINAL file; nothing is selected again). 9 rows.
3. **Controls:** the final checkpoints of main runs mlp-s0 to mlp-s2 and gru-s0 to gru-s2 (labels checked
   against job 63732's FINAL.json). 6 rows.
4. **Baselines:** the three P-gpu finals and the three P-sim finals of job 63732. 6 rows.
5. Each final checkpoint of items 1 to 4 (20 rows) is then flown on the span in the GPU simulator, after all
   PyBullet rows are recorded, and never used for selection.
All 36 PyBullet rows go into one named FINAL file, from one commit, on one host type (the Cloud Bursting CPU
partition of jobs 63732 and 72152), with the same `--workers`. Arms are keyed `S-gru-nosucc`,
`S-mlp-nosucc-clu`, `S-mlp-nosucc` (rented), `S-mlp`, `S-gru`, `P-gpu`, `P-sim`. The plan adds the span as a
third named constant (`--span replication`) and the two new arms to `final_fly.py` and `final_part2.py`,
with tests that fail on a planted wrong span, on a row from another span and on a wrong arm for a label.

**15.8 Measures and predictions (falsifiable; thresholds are proposals until the user fixes them).** Every
count is strict successes at the **final** checkpoint, in PyBullet, on the span of 15.6. A parked flight is
not a success. Mean goal progress and the outcome breakdown stand beside every count.

*GRU arm (three rented runs; nothing of this arm has been seen).*
- **G1, no collapse:** for at least 2 of the 3 runs, final ≥ best-on-C − 15 (of 150). Same save: pass.
- **G2, the final policy works:** the three finals total at least **360 of 450**, each seed at least 100.
- **G3, close to P-gpu:** S-gru-nosucc total ≥ P-gpu total − 45. Read only together with G2.

*Cluster MLP runs (two runs, seeds 1 and 2).*
- **M1, no collapse:** both runs, final ≥ best-on-C − 15.
- **M2, works:** the two finals total at least **240 of 300**, neither below 100.
- **M3, close to P-gpu:** total ≥ P-gpu (seeds 1 and 2) total − 30.
- **M4, the machine does not matter:** for each of seeds 1 and 2, the cluster run's final count and its
  rented twin's final count on this span differ by at most 15 (of 150).

*Rented S-mlp-nosucc, second fresh span (three runs).*
- **R1:** F2 of 14.11 again: total at least 360 of 450, each seed at least 100.
- **R2:** F3 again: total ≥ P-gpu total − 45.

*Controls (bands of 14.11 item 3, per arm).* Original S-mlp finals and original S-gru finals: at most 45 of
450 = "collapse repeated"; 46 to 225 = "partly repeated"; above 225 = "did not repeat".

*Cost table (§5), no threshold except W1.* For each new run: simulator transitions, the runner's `wall_s`,
imagined transitions, world-model 7-step RMS, and transitions and wall-clock to the 0.90 and 0.95 crossings
on the GPU-simulator curve (prediction 3's rule).
- **W1, sample efficiency on the cluster:** each of the two cluster runs crosses 0.90 in fewer transitions
  than P-gpu's median (2 461 696).
- **Wall-clock, report-only, expectation written down:** on the cluster the main runs crossed 0.90 at a
  median of 531 s (S-mlp) against 443 s (P-gpu). We expect **no wall-clock advantage** for the variant. The
  two cluster runs' times are reported beside P-gpu s1 and s2; rented times are reported and marked as not
  comparable.

*Supporting, no prediction:* the best-on-C and median-of-last-3 rows; S-gru-nosucc total minus rented
S-mlp-nosucc total with the course-paired interval (prediction 4 posed on successes; both on rented A100s);
the sim-to-sim gap of the 20 finals (the 0.05 limit is report-only).

*Uncertainty, reported:* per-seed counts; the binomial 95 % interval of each total; the course-paired
difference of each variant arm minus P-gpu with its interval. Two or three seeds support no between-seed
interval, and the report says so.

**15.9 Reading (fixed before any flight).**
- GRU: G1 and G2 pass and the S-gru control reads "collapse repeated": "the GRU runs without the success
  termination show no late collapse where the original GRU runs collapse, on fresh courses". G3 also passes:
  "and the final policy is within 0.10 of P-gpu". Never "removed by": variant and machine differ together.
- Cluster MLP: M1 and M2 pass and the finals of main runs mlp-s1 and mlp-s2 each score at most 15 of 150 on
  the span: "on the same partition, with the same seeds and the same code apart from the switch, dropping the
  success termination removes the late collapse (MLP, two seeds)". This causal wording is used only if each
  cluster run's `hardware.txt` GPU line equals its control's; otherwise the GRU wording is used.
- M4 passes: "the rented and cluster runs of one seed agree within 15 of 150"; fails: the section 14 result
  is reported as depending on the machine.
- R1 and R2 pass: "the section 14 result repeated on a second span".
- Any fail is reported as a fail in the same table. No threshold, checkpoint, seed or run is changed after
  the freeze of 15.11.

**15.10 Which runs count.** A run counts only if it reaches `ckpt-074999` from one launch (cluster
self-resubmits and launcher restarts allowed and marked). A run that does not is not relaunched and not
replaced. With fewer than three counting GRU runs, G1 to G3 are "not evaluated (n < 3)"; with fewer than two
counting cluster runs, M1 to M4 and W1 are "not evaluated (n < 2)"; the rows are then exploratory. A run that
has not reached `ckpt-074999` by **2026-12-16 00:00 EST** is reported as not finished and is not flown.

**15.11 Freeze.** The rules of 15.7 to 15.10 are fixed by a commit made after the user's approval and pushed
to the fork `yikai` (the user's yes is needed for the push) **before any of the five runs is launched**.
Hash and push time go into part2-results.md. In-run `score.json` values of the new runs may be watched for
health during training; they change nothing.

**15.12 Limits, stated in the report.**
- The variant was chosen after the pre-registered test failed; this is a second confirmation of a post-hoc
  fix. The thresholds are those of section 14, which were set before its flights but are now known to have
  been cleared by the MLP arm by a wide margin.
- The GRU variant runs exist only on rented machines; the cluster comparison covers the MLP and two seeds.
- The baselines and the rented S-mlp-nosucc runs are not retrained; their checkpoints fly new courses.
- Seed 0 has no cluster run of the variant at full length.

**15.13 Cost and calendar.**
- Cluster: two jobs at `--time=32:00:00` request 64 GPU-hours; expected use about 55. **Precondition:** an
  `sshare` reading from a Jupyter terminal shows at least 64 GPU-hours left. With 32 to 63 left, only seed 1
  runs and M1 to M4 and W1 are "not evaluated (n < 2)". With less than 32, no cluster run is made and the
  section reports limit 1 of 15.1 as still open.
- Rented: three GRU runs at about 28 to 31 hours each, about 90 machine-hours; at the 3.28 yuan per hour of
  section 14 about 295 yuan (rate read from the order screen at launch). Three instances in parallel end in
  about 31 hours; one instance in sequence needs about 4 days and would miss 15.10's cut-off for seed 2.
- Flights: CPU partition, no GPU-hours. 36 PyBullet rows against the 24 of job 72152; the plan reads job
  72152's elapsed time and the CPU-minutes left before submitting.
- Calendar (report due 2026-12-18): freeze and launches by **2026-12-12**; runs end 2026-12-13 to 12-14;
  C flights and span flights 2026-12-14 to 12-15; table in part2-results.md by 2026-12-16.

**15.14 Order.** (1) This section and the span registration are committed. (2) Adversarial review; the
user's answers to 15.15. (3) The plan; its tool changes pass their gates. (4) Freeze commit, pushed. (5) The
`sshare` reading; the launches. (6) When the runs have ended and are copied: C flights and the picks of
13.6 for the five new runs. (7) The 36 PyBullet rows in one job where the queue allows. (8) The 20
GPU-simulator rows. (9) Table, verdicts and cost table into part2-results.md under their own heading.

**15.15 Questions for the user (open).**
1. The split of 15.3: cluster = MLP seeds 1 and 2, rented = GRU seeds 0 to 2. Alternatives: (a) cluster =
   one MLP and one GRU run of seed 1; (b) ask the course staff for about 120 more GPU-hours and run all six
   on the cluster; (c) everything rented and P-gpu retrained on the rented machine type (about 42 more
   machine-hours).
2. The rented spend (about 295 yuan) and the number of instances (three proposed).
3. Thresholds: G2 and R1 at 360 of 450 with no seed under 100; G3 and R2 at a margin of 45; M2 at 240 of 300;
   M3 at a margin of 30; the margin of 15 in G1, M1 and M4.
4. The original S-gru finals are flown as a second control (proposed: yes).
5. The causal wording of 15.9 for the cluster pair.
6. The `sshare` reading needs a Jupyter terminal on the cluster (the user types the line).

**15.16 Rev 2: changes from the adversarial review (2026-12-10). Where 15.1 to 15.15 differ, this governs.**
1. **No run is stopped on its scores (closes a way to turn a fail into "not evaluated").** No person stops a
   run because of its `score.json` or training log. A run stopped by a person, or one that does not reach
   `ckpt-074999` by the cut-off of 15.10 for any reason other than a recorded node, provider or queue
   failure, counts as a **fail** of every criterion it enters (G1 to G3; M1 to M4 and W1). Only a recorded
   node, provider or queue failure gives "not evaluated". A run not launched because of the budget rule of
   item 4 also gives "not evaluated"; that rule depends on the `sshare` reading alone.
2. **Cluster limits, corrected (15.2, 15.3).** The main runs were submitted at 33 h (mlp) and 34 h (gru), not
   32 and 33. `--time=32:00:00` here is a new, tighter limit: the MLP runs used 26.53 to 27.58 GPU-hours, so
   the margin is about 4.4 h. The job starts only if its whole limit fits the allocation (enforcement
   `safe`), so the automatic self-resubmit, which asks for 32 h again, will not fit. If a node failure ends a
   job, the user resubmits it by hand with the largest `--time` the allocation still holds; it continues
   from `resume.pt`, counts as the same launch and is marked. If that time cannot finish the run, the run is
   "not evaluated" (node failure).
3. **What "GRU" means (corrects 15.1 item 2 and 15.4).** S-gru is S-mlp with a GRU **dynamics core** in the
   world model; the actor is the same (§4). Read "GRU arm" as "the arm with the GRU dynamics core"
   throughout. Row P6 of §3.1 (S-gru burns in the 5 replay frames before each start) is an existing
   difference between the arms that the variant does not touch. `--no-success-term` changes `imagine.py:112`
   and logging only, and nothing specific to either arm; R2′ is the only row of §3.1 that changes.
4. **GPU budget, complete (replaces 15.13's cluster item).** Besides the two training jobs (64 GPU-hours
   requested), the criteria need GPU jobs after training: snapshot scoring for W1 and the cost table (one
   job per new run, 45-minute limit each as jobs 72300 to 72302; five runs, 3.75 h) and the 20
   GPU-simulator rows (one job, 0.5 h). These are submitted only after the training jobs have ended and
   released their unused time, so they do not raise the precondition. Left on the allocation: about 70 to
   73 GPU-hours less the unread 2026-12-10 jobs; the `sshare` reading decides. Rule, on that reading alone:
   at least 64 left, both cluster runs; 32 to 63, seed 1 only; under 32, none. If, after training, less
   than 4.25 GPU-hours are left, the scoring jobs of the rented runs are dropped first (their cost-table
   rows read "not scored"), then W1 is "not evaluated (budget)". Each 32 h GPU job also reserves 23 040
   CPU-minutes (12 CPUs); the plan checks the CPU-minutes left against the flights before launch.
5. **Readings, tightened (replaces the cluster bullet of 15.9 and adds the missing cases).**
   - The causal sentence for the cluster pair is used only if all of these hold for each cluster run
     against its control (main run mlp-s1 or mlp-s2): the whole line of `hardware.txt` is equal; the pool
     sha256 values are equal; `image.txt` and the overlay are unchanged since the main runs. The code
     claim is worded "the code differs only by the switch and two logging values (`git diff cca0cd4 9d14f6d
     -- dreamnav/`)", since the main runs trained at `cca0cd4`. Same-seed runs on this partition diverge
     from iteration 20 (13.6), so the pair is two runs per variant, not a paired design; the sentence says
     "two seeds", never "paired".
   - The control condition is: the finals of main runs mlp-s1 and mlp-s2 total at most 30 of 300 on the
     span. Between 31 and 150 the wording is "where the original runs partly collapse"; above 150 the
     comparison is marked not interpretable.
   - M3 is read only together with M2, R2 only with R1, G3 only with G2. G1 and G2 pass and G3 fails: "no
     late collapse, but the final policy is more than 0.10 below P-gpu". W1 passes: "on the cluster the
     variant reaches 0.90 in fewer transitions than P-gpu (two seeds)"; W1 fails: reported as a fail of the
     sample-efficiency claim for the variant.
6. **M4, renamed and reworded.** M4 is "no gross machine effect". Pass: "the cluster and rented runs of one
   seed differ by at most 15 of 150". Fail: "they differ by more than 15". Neither is worded as equivalence
   or as "depends on the machine": there is no same-machine repeat to give a noise floor, and the rented
   twins scored 146 and 147 on the section 14 span, near the ceiling. The report says so.
7. **Rented machines (adds to 15.3 item 2).** Section 14 used two instances; three GRU runs in parallel need
   a third, set up as in 13.1 and 13.2 (pool rebuilt, checksums compared: check 1 of 13.5). On every
   instance used, check 1 and check 2 are run for `gru`; check 2's limits for `gru` are set in the plan from
   the cluster GRU runs (1.26 to 1.37 s per iteration) before the first launch. The plan extends the
   command-equality test to the arm (`tests/test_p12r_cloud_sh.py` is parametrised on the variant only).
   Whether the two earlier instances still exist is not known; the user reads it off the AutoDL console.
   Rate: 3.28 to 3.45 yuan per hour by instance, so about 295 to 310 yuan for 90 machine-hours.
8. **Rules of section 14 restated, not only inherited (15.7).** A second FINAL file, a second commit, a
   second host type or a different `--workers` voids the test. Rows of 15.7 items 2 to 4 are flown by
   checkpoint label; a label that does not match the earlier FINAL files stops the tool. The PC is used
   only if the queue would pass 2026-12-18, and then every one of the 36 rows is flown on the PC. The
   labels of 15.7 item 2 are in `FINAL-followup.json`, which is only on the cluster
   (`/scratch/ys4035/p12r/final14`); it is read there, and copied to the PC before the flights.
9. **Corrections of wording.** 15.1: part2-results.md "Limits" names the post-hoc choice, the different
   machines and three seeds; the missing GRU-core arm and the cost table are from 14.12 and 13.6. 15.14
   gains step 8a: snapshot scoring of the new runs (item 4) before the table. The one-file rule means one
   late run delays every row; the cut-off of 15.10 is what bounds that.

**15.17 Rev 3: the user's approval (2026-12-10). Where 15.1 to 15.16 differ, this governs.**
1. **Approved as written:** 15.1 to 15.16. The thresholds of 15.8 are no longer proposals. Answers to 15.15:
   (1) the split of 15.3: cluster = S-mlp-nosucc seeds 1 and 2, rented = S-gru-nosucc seeds 0 to 2; none of
   the alternatives (a) to (c) is taken; (2) rented spend of about 295 to 310 yuan, three instances in
   parallel; (3) G2 and R1 at 360 of 450 with no seed below 100, G3 and R2 at a margin of 45, M2 at 240 of
   300 with neither below 100, M3 at a margin of 30, the margin of 15 in G1, M1 and M4; (4) the original
   S-gru finals are flown as a second control; (5) the causal wording for the cluster pair, under the
   conditions of 15.16 item 5 only; (6) the user reads `sshare` in a Jupyter terminal before any launch, and
   the rule of 15.16 item 4 is applied to that reading alone.
2. **Still to come before any launch (15.14).** The plan (`plan-replication.md`), its adversarial review and
   the user's approval of it; the tool changes and their gates; the freeze commit of 15.11, pushed to the
   fork on the user's yes. Nothing has been launched and no course of 15.6 has been flown.
3. **Seen at this approval.** Nothing beyond 15.5.
