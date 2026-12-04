# Phase 12r — faithful SuperMimic reproduction (rev 2, after adversarial review)

Branch `yikai-supermimic` off main b89277b. Replaces the stopped phase 12 (`yikai-dream-speed` 9b43f25, kept as a record, not merged). Old docs `docs/phases/12-dream-speed/` stay.

## 1. Why this phase exists

Phase 12 trained a BPTT policy against a **frozen offline GRU** and labelled it "SuperMimic-style". It collapsed: the best checkpoints reached gp .81/.88/.83, but the final ones fell to .16/.13/.16 while the dream objective kept improving. That pattern is model exploitation. The user stopped the phase on 2026-12-04 because it did not test the paper's method.

This phase reproduces SuperMimic's loop exactly. The loop is:

1. Roll out the current policy in the simulator.
2. Store the transitions in a FIFO replay buffer.
3. Refit the world model online.
4. Update the policy with BPTT, using a horizon of 32 and imagined rollouts that start from states drawn from the replay buffer.

The only things allowed to change are scale (number of envs, hardware) and the adaptations forced by the task (drone navigation instead of humanoid tracking). Every adaptation is listed in §3 and goes to the user in §8. A second arm, kept per the TA's 2026-12-03 feedback, swaps in our GRU as the dynamics network and changes nothing else in the loop.

## 2. Sources

- **Paper:** arXiv 2610.28480v3 (the PDF is in the project root).
- **Code:** `github.com/HybridRobotics/supermimic` at main `5fb92297ab4f` (2026-11-21), read as text through `gh api`; nothing was cloned or run. Paths below are relative to `src/supermimic/`.
- **Their env config:** `HybridRobotics/mjlab_research` (HEAD 379c55e), `tasks/tracking/tracking_env_cfg.py`.
- **Not yet read:** rsl-rl-lib 5.5.2 `EmpiricalNormalization`, which needs permission (Q7).
- **Rule:** where the paper and the code disagree, **the code is reproduced** and the disagreement is listed in §3.2.
- **Review:** the adversarial review of rev 1 raised 22 findings: 3 critical, 12 major and 7 minor. All of them are folded in below.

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
| L2 | Env count | 4096 (`scripts/train.py` L28) | N = 16 CPU PyBullet envs in `SubprocVecEnv` (measured 1,788 transitions/s, old T6) | scale |
| L3 | Collection actor | Deterministic fp32 actor, **no action noise** (runner L535, L541) | Same | identical |
| L4 | Replay | Circular FIFO, 1000 steps per env (`replay_buffer.py` `insert` L43–52; runner L56). Stores state, **raw** action, prev_action, motion_time, terminated, truncated, sim_ctx (runner L336, L351) | FIFO with the capacity set by Q1. Stores the pre-step sim state (rep, xyz, yaw, `last_rpy`, yaw_target, integral_rpy_e), the raw action, prev_action, the goal context (layout_id, goal_index, subgoal arc), terminated and truncated. SB3 `SubprocVecEnv` same-step autoreset: the row after a done is the post-reset state, and a test pins this | identical (capacity: Q1) |
| L5 | Training cadence | `Ratio(num_envs/num_batches/batch/horizon·replay_ratio)`, replay_ratio = 16 (runner L66, L583–589; `Ratio` L205–221). Gives 0.4 rounds per iteration at 4096 envs. **Paper Tab. A.5 states "update-to-data ratio 0.4" per iteration** | Q1 | **Q1** |
| L6 | Warm-up | Train once the per-env `num_transitions >= 8`, i.e. after 8 iterations (runner L604–605; replay L52). `Ratio` returns 1 on its first call, and that round is skipped (L216–218) | Same | identical |
| L7 | One round | 10 world-model batches, then 1 policy batch, then the critic fit (runner L607–627; `policy_learner.py` L24–25) | Same | identical |

**World model**

| # | Item | SuperMimic (code citation) | Ours | Status |
|---|---|---|---|---|
| W0 | Sim context / DR | The dynamics input is `cat([state_norm, action_norm, sim_ctx])` (models L76–79, L95). The critic and the replay also carry sim_ctx. DR events: foot_friction, base_com, encoder_bias (`tasks/env_cfgs.py` L187–191; paper §3.2, Tab. A.3) | Q6 | **Q6** |
| W1 | Network | `build_mlp(rep+act+ctx, (2048,2048,2048), out)`; each block is Linear → LayerNorm → GELU; bf16 autocast (`models.py` `Dynamics` L46–101, `build_mlp` L31–43) | Same | identical |
| W2 | Input normalisation | rsl_rl `EmpiricalNormalization` (rsl-rl-lib 5.5.2, `uv.lock` L1641) on the state and on the processed action `a·scale+offset`, updated from every collected sim step, frozen otherwise (`wm_learner.update_normalization` L78–99; models L73–84) | A port of the same class. The exact formula (eps, cumulative mean, `until`, eval no-op) is not verified yet (Q7). Action proc analogue: scale [.8, .8, .4, .6], offset 0 (the env's action scaling) | identical pending Q7 |
| W3 | State | gencoord `[z, g_b, v_b, w_b, qj, vj]` (`representations.py` `GenCoordRepresentation`), with root xy and yaw carried as pose | Markov drone state `[z, g_b(3), v_b(3), w_b(3), wrap(yaw_target−yaw), integral_rpy_e[2], wrap(rpy−last_rpy)(3)]`, with xy and yaw carried as pose. See the PID note below the table. Test: restore the extracted state into a fresh aviary and PID, replay the logged actions, and check that the trajectories match; dropping `last_rpy` must diverge (the known-bad case) (T1) | TASK |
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
| P2b | Actor normalisers | `obs_normalizer` plus one `goal_normalizers` entry per task, updated every collected sim step and never from imagined obs (models L148–151, L196, L202, L242–250; runner L373–375, L384, L569–572) | Same (formula per Q7) | identical pending Q7 |
| P3 | Goal / reference advance | 10 reference frames at stride 5. The reference clip advances one frame per step, clamped (world_model_env L153–161) | The goal input is the phase-12 subgoal vector, which **replaces** obs[41:44] as in the old `SubgoalObservation`. In imagination: when d < 0.3, goal_index += 1 and the subgoal arc resets (hard and gradient-free, as in env.py). The arc is monotone, as in `SubgoalTracker`. The 5·reached bonus carries no gradient | TASK (T9) |
| P4 | Distribution | Deterministic, no entropy term | Same | identical |
| P5 | Imagination | The start, including prev_action, is detached (L75). Each step runs a=π(obs) → dynamics → analytic reward and soft termination → analytic obs. BPTT runs through everything, including through `last_actions` into the action-rate term (L102, not detached). Actor and dynamics run in bf16 autocast during imagination; the actor runs in fp32 during collection (L106–107 vs runner L535). World-model weights are frozen with `requires_grad_(False)` and eval mode (`policy_learner._train_batch` L99–126; `world_model_env.step` L84–112) | Same | identical |
| P6 | Horizon, starts | H = 32, B = 4096; starts are `buffer.sample(1, B)` (uniform env, then uniform frame) (`world_model_env.sample_start` L186–194, `reset` L67–82) | Same. S-gru adds a history (Q3) | identical |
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
| R4 | Sim reset sampler | Return-based sampler over 1 s motion-time bins (paper App. D.1): explore .5, keep .1, softmax(−25·V/v_max), γ .99, horizon 20, memory 256, plus pose/velocity/joint reset noise (`runners/reset_sampling.py` L17–34, L147–153; tracking_env_cfg L144–153) | Q4. With v_max = 560 and V around 65, the softmax's effective gain is about 3, so the sampler would be nearly uniform | **Q4** |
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
| K1 | Checkpoint | Save the world model, actor and critic every 1000 iterations, starting at 0 (runner L59–60, L650–677) | Same rule (1000 iterations = 16,000 transitions at N = 16). Only a subset is flown (§5); scoring is evaluation, not training | identical |
| K2 | Seeds | No seed field; the paper says training is "very stable" | 3 seeds per arm | (ours) |
| K3 | Length | 320k iterations in the paper (1e6 in the code) | A fixed sim-transition budget (Q2) | scale |
| K4 | Speed tricks | CUDA graphs, torch.compile, `small_matmul` | Not reproduced; they change speed only. bf16 autocast (P5, W1) **is** reproduced | scale |

### 3.2 Paper vs code: where the code is followed

- **No action noise.** Tab. A.5 lists N(0, .1²), but the code adds none.
- **No LR schedule.** Tab. A.5 lists cosine decay to .03×, but the code has no scheduler.
- **Muon.** The paper says Adam only; the code uses Muon on the hidden layers.
- **Termination.** The paper says the model predicts termination; the code uses a rule and has no BCE.
- **k = 8 gives 7 scored steps.**
- **The value clamp is in the code only.**
- **Actor obs.** The code default is rep_state with history 1; the paper uses noisy proprioception with a 10-frame history.
- **Update-to-data ratio.** The paper states 0.4 per iteration; the code derives it from replay_ratio 16 and num_envs. These are equal only at 4096 envs. This one is the **user's call (Q1)**.
- **Sim context and DR.** These are in both the paper and the code; our env has none (Q6).

## 4. Arms

- **S-mlp (faithful):** the full §3 method with the W1 MLP.
- **S-gru (TA variant):** identical except for W1. The dynamics network is a GRU core with the same input and output contract (Q3). Every other row of the table stays unchanged.
- **P-sim (baseline, not retrained):** the phase-12 PPO checkpoints (`runs/phase12/train/psim-s{0,1,2}`, 2M transitions, gp .93/.98/.99 on C). They are re-flown on the same fresh course set. P-sim was trained only from the course start, so if Q4(a) is chosen, the S-vs-P comparison also differs in the reset distribution. That is disclosed.
- **Seeds:** 0, 1 and 2 for S-mlp and S-gru, so 6 training runs.

## 5. Evaluation

- **Task:** the phase-12 challenge+subgoal task (S0 passed, `runs/phase12/task.json` on the old branch). Training layouts come from the train split.
- **Checkpoint scoring:** saves about 1M transitions apart (every 64th) are flown on C (val 1350000–1350049, already spent, selection only). The result is gp/success/collision against sim transitions and against wall-clock time.
- **Final test:** each run flies three checkpoints once on the fresh span **1420000–1420149** (registered on the old branch, never flown; registered again on this branch):
  1. the final checkpoint;
  2. the best-on-C checkpoint;
  3. the mean of the last 3 flown checkpoints.

  The three P-sim finals are flown on the same span.
- **Metrics:**
  - gp (`goal_progress.py`, copied from the old branch);
  - success and collision rate;
  - sim transitions consumed and wall-clock time, with training time counted (it blocks collection);
  - imagined transitions;
  - world-model 7-step open-loop error on held-out replay.

## 6. Pre-registered predictions (falsifiable)

1. **Analytic observation.** First measure the error distribution on 500 logged states, mirroring Bullet's convention when a ray origin starts inside a box. Then the target: lidar |err| < 1e-3 m on ≥ 99.9 % of rays, and state channels within 1e-5. If the target fails after the convention fixes, the phase stops for re-spec. If Bullet's collision margin explains a systematic offset, that offset is reproduced and disclosed.
2. **No collapse.** With online refit, S-mlp's final checkpoint gp on the **fresh span** is within 0.10 of its best-on-C checkpoint's fresh-span gp, for ≥ 2 of 3 seeds. Phase-12 B-wm missed this by roughly 0.65–0.75. The selection noise σ for 50 courses is reported next to it.
3. **Sample efficiency.** At the Q2 budget, the S-mlp median final gp on the fresh span is **below** the P-sim median at 2M. The reason is the low actor-update count under Q1-A or A+D: about 1,950 updates at 20M transitions, against the paper's 128k.
4. **GRU vs MLP.** S-gru minus S-mlp median final gp lies within ±0.10.

## 7. Scope

**In scope:**
- a torch analytic layer for lidar raycast against AABBs (with Bullet's inside-origin and margin conventions measured), cylinder–AABB clearance, reward, termination and subgoal advance;
- the drone Markov state representation with semi-implicit pose integration;
- a sim state extractor and restorer (pose, twist, `last_rpy`, `integral_rpy_e`, yaw_target);
- a FIFO replay buffer with autoreset handling;
- the EmpiricalNormalization port;
- the world-model learner (MLP and GRU core);
- the policy learner (MultiEncoderAE, BPTT, critic, GAE, clamp);
- the Muon+Adam split builder with two-stage clipping;
- the runner with the `Ratio` cadence and K1 checkpoints;
- the Q4 reset option (if chosen);
- a controller that flies a saved actor in the real env;
- the flights and scoring.

**Copied from `yikai-dream-speed` (not merged):** `goal_progress.py`, `SubgoalObservation`/`SubgoalTracker` and the subgoal controllers, `batched_subgoal`, the throughput probe, and `../_scripts/p12/*` (re-pathed to `p12r`).

**Set-aside ledger:**
- a GPU-batched simulator (Q1 option C);
- CUDA graphs and torch.compile;
- the paper's noisy 10-frame proprioceptive actor (not the code default);
- the multi-GPU learning rate;
- learned heads;
- action noise and the cosine schedule (not in the code);
- variant arms beyond S-gru;
- retraining P-sim.

**Disclosed narrowings:**
- 3 seeds;
- only a subset of checkpoints is flown;
- roughly 65× fewer actor updates than the paper (Q2);
- the analytic collision check sees only the post-step state;
- the clamp never binds (T7).

## 8. Questions for the user (consolidated)

- **Q1. Scale mapping, from 4096 GPU envs to 16 CPU envs.** One training round is 10 world-model batches of 2048×8, then 1 actor update on 4096×32, then the critic fit. "Turnover" below means the number of rounds the replay buffer's data spans.

  | Option | What changes | Replay ratio | Buffer | Turnover | Actor updates at 20M |
  |---|---|---|---|---|---|
  | Theirs (reference) | — | 16 | 4.1M | 400 rounds | — |
  | **A** | num_envs only | 16 | 16k | ~1.6 rounds | ~1,950 |
  | **A+D (recommended)** | as A, plus a total buffer capacity of 4.096M (256,000 steps per env) | 16 | 4.1M | 400 rounds | ~1,950 |
  | **B** | keep 0.4 rounds per iteration (paper Tab. A.5 wording) | 4096, i.e. 256× theirs | 16k | — | ~500k (about 5–10 h of GPU per run, sim idle) |
  | **C** | port to a GPU-batched torch sim with 4096 envs | 16 | 4.1M | 400 rounds | multi-week; no longer PyBullet |

  A+D keeps every ratio of theirs that can be expressed in transitions or rounds. Only the per-iteration ratio changes, because one iteration now carries 256× less data.
- **Q2. Sim budget per run.** At about 1,800 transitions/s plus blocking training time:
  - **20M transitions (recommended):** about 3.3 h per run, about 20 h for 6 runs.
  - **5M transitions.**
  - **2M transitions:** matched to P-sim, but only about 195 actor updates.
- **Q3. S-gru design.**
  - **(a) recommended:** our GRUWorldModel core sizes (encoder 128→64, GRU 128) on the same state, action, residual and loss contract. The GRU weights go on Adam (P9).
    - Training windows start from a zero hidden state.
    - In imagination, the 5 replay frames before the start are burned in teacher-forced, using their `sample_causal` path with history 6.
  - **(b):** the existing observation-level GRU (predicts the 44-d obs and a collision logit). This breaks the shared contract, so the comparison would not be controlled.
- **Q4. Return-based sim reset sampler (R4).** It is part of their method.
  - **(a):** an analogue with route-progress bins of 1 s of nominal flight. Training episodes reset along the layout path, with goal_index and arc set to match, zero velocity, level attitude and PID state reset. The return score uses their formula. Evaluation still starts at the course start. **Disclosed:** with v_max = 560 the sampler is nearly uniform, and it changes the training start distribution relative to P-sim.
  - **(b):** omit it and disclose the omission.
  - I lean towards (a) for faithfulness, but it is your call.
- **Q5. Approve the task rows T1–T9 as written in §3.1.**
  - T1: the Markov state and integration.
  - T2: the controller-channel nominals.
  - T3: analytic lidar in the actor obs.
  - T4: soft bounds/contact collision.
  - T5: soft success.
  - T6: lidar in the critic input.
  - T7: v_max = 560. Alternatives: 60 without the arrival bonus, or a literal weight sum of (5+5)/0.01 = 1000. None of the three binds on realistic returns.
  - T8: raw actions to the model, clipped actions to the reward and the sim.
  - T9: hard waypoint and subgoal advance.
- **Q6. Sim context / DR (W0).**
  - **(a) recommended:** an empty context. DreamNav has no DR, and P-sim trained without it.
  - **(b):** add a DR analogue (mass, KF, lidar bias) with the context in the input. This changes the task relative to P-sim.
- **Q7. Permission** to read `leggedrobotics/rsl_rl` `rsl_rl/modules/normalization.py` at tag 5.5.2 as text through `gh api` (no install), to pin the exact EmpiricalNormalization formula.

## 9. Draft live-smoke checklist

1. **State round-trip.** Extract and restore the state, replay the logged actions, and check that the trajectories match (W3).
2. **Analytic observation.** On 500 logged states, the torch observation matches the sim within the prediction-1 tolerances.
3. **Short run.** S-mlp runs for 200k transitions end to end: about 20 rounds, checkpoints every 16k transitions, autoreset rows correct, losses and gradient norms finite.
4. **Real flight.** A saved actor flies one real course in PyBullet through the new controller, and its gp matches the scorer.
5. **Resume.** A run killed after a checkpoint resumes from the latest save.
6. **S-gru.** The same smoke as item 3.

## 10. Gates

- Full pytest in WSL (`_scripts/p12r/pytest.sh`), with the T0 baseline count recorded. Green means 0 failed and the count equals the baseline plus the tests added.
- Ruff must be clean on new files; touched files must not exceed their baselines.
- Regression guard: the `DreamNavEnv` reward, observation and termination stay byte-identical on a fixed seeded episode, compared before and after the phase. The env gains only the state extract/restore methods and the Q4 reset option.
