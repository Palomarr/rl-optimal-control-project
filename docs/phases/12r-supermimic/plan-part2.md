# Phase 12r Part 2 — SuperMimic reproduction on the GPU simulator: implementation plan

> **For agentic workers.** Tasks marked **Delegate** go to local Qwen through `scripts/p12r/qwen_run.sh`
> with the Delegate protocol below. Claude reviews every diff line by line; the delegate's self-report is
> not evidence. Tasks marked **Claude** are never delegated (probes, mutation batteries, HPC jobs, flights,
> judgement). Nothing in this plan runs before the user approves it. No OOD job is submitted without a
> per-batch confirmation from the user.

**Goal.** Train a navigation policy with the SuperMimic method (learned one-step dynamics, first-order
BPTT through 32 imagined steps, critic bootstrap) on the Part 1 GPU simulator, in three arms
(S-mlp, S-gru, P-gpu) × 3 seeds, and score the spec §6 predictions against P-sim.

**Architecture.** A new package `dreamnav/supermimic/` holds the method. `GpuSim` (Part 1) is the only
real environment; it gains one optional reset hook and is otherwise untouched. Imagination uses the
learned dynamics for the drone state and the analytic Part 1 geometry (lidar, clearance, subgoal) for
everything else. One process per run on an A100; the process scores its own saves on the selection
courses and can resume from a full-state checkpoint.

**Tech stack.** Python 3.12, torch 2.15+cu132, pybullet 3.2.7, gym-pybullet-drones 2.2.0, sb3 2.9.2,
WSL venv `~/venvs/dreamnav`. HPC: Cloud Bursting only, account `rob_gy_6323-2026fa`, partition
`c12m85-a100-1`, singularity + overlay as in `scripts/p12r/hpc/a1_a100.sbatch`.

**Revision.** rev 3, 2026-12-05 (user approval changes folded; rev 2 = adversarial plan review folded).

**Approval (rev 3).** The user approved rev 2 on 2026-12-05 with two changes; E1–E13 and D1 stand as proposed.
- Critic input (E14): the critic also gets a one-hot of `goal_index`, width 50 → 53. The policy's inputs are
  unchanged. Touches T5 (`build_critic` width, `test_critic_width`), T7 (critic obs,
  `test_critic_obs_subgoal_is_body_frame`), T9 (`test_critic_fit_target_shape`).
- Schedule: T14 confirms how many A100 jobs the account can run at once and works out whether the runs finish
  before the report on 2026-12-18; if they cannot, N is lowered in T14 under E11's rule, not during T16. The
  presentation on 2026-12-11 shows smoke 1 (S-mlp, 3000 iterations) and its PyBullet launch-gate flight,
  labelled as a smoke test (T15). That is probably the only Part 2 result that can exist by then.
- Withdrawn by the user: an E12 concern (T11's `test_resume_bit_identical` and
  `test_resume_from_periodic_save` already pin it).

**Review folded (rev 2).** A read-only reviewer returned 25 findings; each was checked against the code, the
spec and the upstream extract before it was accepted. All 25 were accepted (none rejected); two became
decisions for the user (E13, E14).
- Would have produced a wrong run: `optimize_step` given a generator skipped the actor's 0.1 value clip (T5,
  T9); a periodic `resume.pt` re-ran its own iteration (T11); `gae_returns` broadcast `[H,B]` against
  `[H,B,1]` (T9); the WM normalisers would have frozen after iteration 8 (T1 gate + T11 toggle); a timed-out
  sampler column bootstrapped from the post-reset row's bin (T10); `train_ids` named a source that does not
  exist — now `spans.POOL_SPAN`, ids 600000–619999 (T3, T11, T14).
- Tests that could not fail, now fixed: `full_from_sim` column order (T2), quaternion multiply order (T2),
  clip order literal (T5), layout bin masking (T10, two-layout pool), `p_bounds` literal (T7, `last_terms`).
- Wrong literals: `wrap(3.19)` is −3.0931853; the planned-ranges row uses `name/first/last/scenarios`.
- Missing pieces added: spec §5 metrics `imagined` and the 7-step WM error (T11, T18); the PyBullet flights
  the prediction-5 fallback needs (T16, T17); `tests/sm_fixtures.py`; `p2t<N>` file names (Part 1's
  `t<N>` files are kept); a Part 2 selector instead of `phase13_select.select_checkpoint` (T17); full-N
  override tensors (T10); the P-gpu sampler hook as a `GpuSimVecEnv` subclass and a resume that does not
  reset the env (T12); a 1.15 timing margin and a `wall_s` definition (T11, T14); a finite-gradient check at
  the identity attitude (T6); a bf16 GRU check with an fp32 fallback (T13).
- The five wording defects known before the review are fixed (T2 and T4 examples, T4 mutant list, T11
  `train_ids` source, T12 PPO call written out from `dreamnav/speed.py` L188–190).
- Confirmed, no change: `GpuSim.ang_vel` is world-frame; `sim.previous_action` is the clipped action; the
  sim hook is bit-identical with `reset_sampler None` and the tracker override survives `_policy`;
  `LayoutPool.paths [P,3,L,2]`, `path_len [P,3]`; nominal speed 0.8 m/s. Still open until T0: Muon's defaults.

**Spec.** `docs/phases/12r-supermimic/spec.md` rev 5 (da018bb) plus §11 A1–A14. Upstream reference:
HybridRobotics/supermimic @ 5fb92297ab4f, rsl_rl v5.5.2. Where this plan and the spec disagree, the spec
wins unless the item is listed under "Spec errata and open decisions".

---

## Spec errata and open decisions (need the user's answer with plan approval)

| # | Item | What the spec says | Plan default (recommended) |
|---|---|---|---|
| E1 | State sizes | W3 enumerates 15 dims and W4 10; A7/A8 say "state 16, input 20, output 11" | Use **15 / 19 / 10** as enumerated. The A100 A1 confirmation (T14) re-measures with 19 in, 10 out |
| E2 | Soft collision | R2 gives a formula only for `p_succ` | `p_contact = sigmoid((DELTA − cl) / s)` and `p_bounds = sigmoid(m / s)`, `s = 0.01 m`, `cl` = the clearance the simulator judges (shrink `CONTACT_SHRINK`), `m = max(|x|−3.96, |y|−(W−0.04), 0.08−z, z−2.96)`. The literal upstream analogue `sigmoid((1 − cl/DELTA)/0.05)` is a 0.2 mm step and gives the actor no gradient. T6 reports the calibration of the chosen form against real collisions |
| E3 | Clearance gradient | P5 says BPTT through everything; `geometry.clearance` is a compiled 32-iteration search, not built for autograd | T6 (Claude) picks between autograd through the eager path and an envelope gradient, by a finite-difference criterion |
| E4 | `force_quat` | Simulator state, not in W3 | Not modelled. Wherever a sim state is rebuilt from a stored row, `force_quat := quat`. T3 reports the one-step error this causes |
| E5 | Actor decoder input | P2: all 44 dims, including the subgoal at [41:44], which the goal encoder also gets | Keep literal |
| E6 | `yaw_target` | W4 closed form | Uses `clip(a3, −1, 1)` (what the env applies); the network input is the raw action |
| E7 | Imagination cost | not stated | 32 lidar + 32 clearance calls at B = 4096 per round. T14 reports the measured share of a round |
| E8 | R4 bins | "1 s of nominal flight" | Nominal speed = `EnvConfig.max_speed_xy` = 0.8 m/s, so a bin is 0.8 m of route arc. One table shared by all layouts, indexed by bin number |
| E9 | R4 success | upstream has "clip end → bootstrap with `value.mean()`" | Success (3rd goal reached) is treated as their clip end; collision as their termination (0); time-out bootstraps from `V[bin]` |
| E10 | Critic "state" (C1) | "[state, subgoal features, 32 lidar rays]" | state = the 15-d rep; input width 53 = 15 + 3 + 32 + a 3-wide goal-index one-hot (subgoal frame and one-hot: see E14) |
| E11 | Run length (K3) | 320k iterations if it fits | It will not fit: the simulator alone costs 0.27 s/iteration on the A100 (A1), 24 h per run. T14 sets one common N = floor(250 GPU-h / (3·t_mlp + 3·t_gru + 3·t_ppo)), rounded down to a multiple of 1000, and the results disclose it. Rev 3: T14 also checks the calendar (A100 jobs the account can run at once → finish date against the 12-18 report) and, if the runs would not finish in time, sets a lower common N there by the same rule; N is never changed during T16 |
| E12 | Resume | upstream has none | Added (the 20-minute idle shutdown and job limits need it). A test pins that a resumed run is bit-identical to an uninterrupted one on CPU |
| E13 | `p_succ` leg gate (rev 2) | R2's `p_succ` formula has no leg condition | `p_succ` is multiplied by `(goal_index >= 2)` (pre-step index), because the simulator succeeds only when the third goal is reached (`sim.py:209`). Without the gate a drone passing near the final goal on an earlier leg would be treated as finished |
| E14 | Critic subgoal frame (rev 2) and goal index (rev 3) | C1: "[state, subgoal features, 32 lidar rays]" | The subgoal vector enters the critic in the **body frame** (`R(q)^T · sub`), and (rev 3, the user's change) the critic also gets a 3-wide one-hot of `goal_index`, so it can see how many +5 bonuses remain: critic = `[rep 15, R(q)^T sub 3, lidar 32, one-hot 3]`, width 53. Claude's reading of "one-hot of `goal_index`" (not the user's wording): `one_hot(goal_index.clamp(max=2), 3)`, so `goal_index 3` (finished) shares the last column with leg 2. The 15-d rep and the lidar are body-frame and the rep has no yaw, so a world-frame subgoal could not be related to them; upstream's critic goal is root-relative. The actor still gets the world-frame subgoal inside the 44-d obs (P2) and no goal index; its inputs are unchanged. The one-hot is an addition to the paper's critic input and is listed in the method-vs-paper table |
| D1 | Task setting (A3) | P-sim should be slow but succeed | Keep the §5 challenge + subgoal task and prediction 3's 0.90 threshold as pre-registered; add a report-only 0.95 threshold. Changing the task needs new env code and a re-spec; the presentation is on 12-11 and the report 12-18. Rev 3: the 12-11 presentation shows smoke 1 and its launch-gate flight, labelled as a smoke test (T15); the 9 runs are scheduled against 12-18 (T14) |

---

## Global constraints

1. Never push to `origin`. Branch `yikai-supermimic`; pushes go to the fork remote `yikai` only.
2. One-line commit messages, no trailers: `Phase 12r T<N>: ...`.
3. `DreamNavEnv` golden (`tests/test_p12r_env_golden.py`) and every Part 1 gpusim golden stay byte-identical.
   With `GpuSim.reset_sampler is None` the simulator's outputs are bit-identical to HEAD 1fcfa2a.
4. `dreamnav/gpusim/` and `dreamnav/supermimic/` must not import pybullet at module level.
5. Simulator precision stays pinned through `gpusim_precision()`; bf16 autocast wraps only the dynamics
   network (the S-mlp MLP, or the S-gru encoder/GRU/head) and the actor forward inside imagination. If
   `nn.GRU` does not run under bf16 autocast on CUDA (T13 checks on the 4090 before T14), S-gru's dynamics
   run in fp32 and the results disclose it.
6. `data/` and `runs/` are parked outside the mounted tree during every delegation, so delegated tests
   may use neither. All delegated tests run on CPU with tiny sizes (n_envs ≤ 8, hidden widths ≤ 32).
7. `ruff` clean on new files (baseline 319 findings repo-wide must not grow). Suite baseline **998 passed**.
8. Test command is written `P12R_PYTEST <args>` = `scripts/p12r/pytest.sh <args>` (WSL wrapper).
9. Courses: selection only on C = 1350000–1350049. Final test only on 1430000–1430149, flown once, after
   all training and selection are finished. GPU-sim flights of finals only after all PyBullet finals.
10. Budget: ≤ ~250 of the 300 A100-hours for the 9 runs. Chrome on `ood.burst.hpc.nyu.edu` only, under
    the CLAUDE.md browser rules.

## Review focus (traps; each pinned by a named test)

1. `Dynamics.forward(rep, action, aux)` returns `(next_aux, next_rep)`, aux first. Pinned by `test_dynamics_returns_aux_first` (T5).
2. `c = 25/48` weights only the pose update; velocities take the full delta. Pinned by `test_apply_prediction_c_only_on_pose` (T2).
3. The WM loss scores absolute integrated states in raw units, and has no velocity group. Pinned by `test_loss_blocks_groups_and_weights` (T2), `test_wm_loss_value_literal` (T8).
4. WM rollout is 7 autoregressive steps from frame 0, nothing detached. Pinned by `test_wm_rollout_uses_actions_0_to_6`, `test_wm_rollout_grad_reaches_step0_through_step6` (T8).
5. Replay rows hold the pre-step state and the raw action; the row after a done is the post-reset state. Pinned by `test_replay_row_after_done_is_post_reset` (T11), `test_replay_stores_raw_action` (T4).
6. Replay window validity: no done in frames 0..L−2; the last frame may be a done. Pinned by `test_sample_window_validity` (T4).
7. Normaliser: `(x − mean)/(std + 1e-2)`, variance update uses the already-updated mean, updated once per collected step and never from replay or imagination. Pinned by `test_norm_matches_literal_two_batches` (T1), `test_normalisers_frozen_during_rounds` (T11).
8. Reward at step t is not masked by its own `p_t`; survival multiplies in afterwards. Pinned by `test_return_literal_two_steps` (T9).
9. Bootstrap clamp is max-side only and gradients reach the actor through the critic's input. Pinned by `test_bootstrap_clamp_max_only`, `test_bootstrap_grad_reaches_actor` (T9).
10. GAE uses unclamped values; only the returns are clamped; targets are fixed for the 20 fits; one permutation. Pinned by `test_gae_literal`, `test_critic_fit_one_permutation_20_steps` (T9).
11. Muon covers only Linear weights strictly between the first and last Linear of each `nn.Sequential`; actor Adam betas (0.9, 0.95); actor clip norm 1 then value 0.1. Pinned by `test_optimizer_split_literal`, `test_actor_clip_order` (T5).
12. Dynamics and replay take the raw action; reward, `yaw_target` and the simulator use `clip(a)`. Pinned by `test_imagine_reward_uses_clipped_action`, `test_dynamics_input_is_raw_action` (T7, T5).
13. Imagined policy obs equals the simulator's policy obs on stored rows. Pinned by `test_imagined_obs_equals_sim_obs_on_replay_rows` (T7).
14. Subgoal point is computed from the detached position; gradient flows only through `point − pos`. Pinned by `test_subgoal_grad_is_minus_identity` (T7).
15. Goal advance in imagination is hard, resets the arc, and its bonus carries no gradient. Pinned by `test_imagine_goal_advance` (T7).
16. `Ratio` fires at steps 0, 3, 5, 8, 10, 13, 15; rounds before 8 transitions are consumed and lost. Pinned by `test_ratio_firing_steps`, `test_rounds_before_8_are_lost` (T10, T11).
17. Round order: 10 WM windows sampled, 10 WM steps, then the start batch sampled, actor step, critic fit. Pinned by `test_round_order` (T11).
18. Collection actor: fp32, no noise, train mode, action computed before that step's normaliser update. Pinned by `test_collection_action_before_normaliser_update` (T11).
19. Reset sampler never changes evaluation starts, and with no sampler `GpuSim` is bit-identical. Pinned by `test_sim_identical_without_sampler`, `test_scoring_starts_at_course_start` (T10, T11).
20. Resume restores WM, actor, critic, optimisers, normalisers, replay, sim state, RNGs, Ratio and sampler. Pinned by `test_resume_bit_identical` (T11).
21. S-gru: training windows start from zero hidden; imagination burns in 5 teacher-forced frames. Pinned by `test_gru_burn_in_changes_hidden_not_state` (T7), `test_gru_wm_window_zero_hidden` (T8).
22. P-gpu saves at the first rollout boundary at or after each S save's transition count. Pinned by `test_ppo_save_schedule` (T12).

## File structure

| Path | Responsibility | Task |
|---|---|---|
| `dreamnav/supermimic/__init__.py` | empty | T1 |
| `dreamnav/supermimic/normalization.py` | `EmpiricalNormalization` | T1 |
| `dreamnav/supermimic/rep.py` | full-state layout, `represent`, `extract_aux`, `apply_prediction`, `loss_blocks` | T2 |
| `dreamnav/supermimic/replay.py` | FIFO buffer, `sample`, `sample_causal` | T4 |
| `dreamnav/supermimic/nets.py` | `build_mlp`, `Dynamics`, `GruDynamics`, `MultiEncoderAE`, `build_critic` | T5 |
| `dreamnav/supermimic/optim.py` | `build_optimizers`, `optimize_step` | T5 |
| `dreamnav/gpusim/geometry.py` | add `soft_clearance` (differentiable); existing functions untouched | T6 |
| `dreamnav/supermimic/imagine.py` | `ImaginedEnv`: analytic obs, reward, soft termination, subgoal advance | T7 |
| `dreamnav/supermimic/wm_learner.py` | 10-batch WM update | T8 |
| `dreamnav/supermimic/policy_learner.py` | BPTT actor step, bootstrap, GAE, critic fit | T9 |
| `dreamnav/supermimic/ratio.py` | `Ratio` | T10 |
| `dreamnav/supermimic/reset_sampler.py` | `ReturnSampler`, `point_at_arc` | T10 |
| `dreamnav/gpusim/sim.py` | `reset_sampler` attribute and the `start_override` branch | T10 |
| `dreamnav/supermimic/runner.py` | loop, saves, snapshots, in-job scoring, full-state resume, CLI | T11 |
| `dreamnav/supermimic/actor_policy.py` | saved actor → `policy(obs)->action` for `fly_bullet` / `fly_gpusim` | T12 |
| `dreamnav/supermimic/ppo_gpu.py` | P-gpu arm (SB3 PPO on `GpuSimVecEnv`) | T12 |
| `scripts/p12r/c_check.py`, `clearance_grad_probe.py`, `compile_tolerance.py`, `timing_probe.py` | Claude probes | T3, T6, T13, T14 |
| `scripts/p12r/hpc/train.sbatch`, `fly_cpu.sbatch` | job scripts | T14 |
| `scripts/p12r/select_part2.py`, `final_part2.py` | selection and final-test tables | T17 |
| `docs/phases/12r-supermimic/part2-results.md` | results | T18 |
| `tests/test_sm_*.py` | one file per module | each task |
| `tests/sm_fixtures.py` | `tiny_pool()`, `two_route_pool()`, `row_from_sim(sim)`; written by Claude in T2's protocol step 1, its hash is in every later `p2t<N>.sha`; the delegate never edits it | T2 (Claude) |
| `tests/golden/sm_sim_hook.pt` | simulator golden recorded at HEAD before the T10 edit | T10 (Claude) |

## Task overview (riskiest first)

| ID | Title | Who | Why here |
|---|---|---|---|
| T0 | Baseline, range row, Muon signature | Claude | nothing may start on a dirty baseline or an unverified optimiser |
| T1 | Normalisation | Delegate | smallest unit; everything consumes it |
| T2 | Representation and integrator | Delegate | the method stands or falls on W3/W4 |
| T3 | `c` check and `force_quat` restore error | Claude | decides whether T2's integrator is usable before anything is built on it |
| T4 | Replay | Delegate | independent of T2 |
| T5 | Networks and optimisers | Delegate | needs T1, T2 |
| T6 | Clearance / lidar gradient probe, `soft_clearance` | Claude | second-largest risk: no gradient, no collision avoidance |
| T7 | Imagined env | Delegate | needs T2, T5, T6 |
| T8 | WM learner | Delegate | needs T4, T5 |
| T9 | Policy learner | Delegate | needs T7 |
| T10 | Ratio, reset sampler, sim hook | Delegate | touches Part 1 code; goldens guard it |
| T11 | Runner, checkpoints, resume, scoring | Delegate | integrates everything |
| T12 | Actor policy fn and P-gpu arm | Delegate | needs T10, T11 |
| T13 | Compile-vs-eager tolerance (K4) | Claude | judgement on tolerance |
| T14 | HPC scripts, timing probe, N, A1 confirmation | Claude | sets K3 |
| T15 | Smokes 1–4 and launch gate | Claude | owed before the 9 runs |
| T16 | The 9 runs | Claude | user confirms each batch |
| T17 | Selection, final test | Claude | spends 1430000–1430149 |
| T18 | Results doc, gates, merge, handoff | Claude | |

## Delegate protocol (every Delegate task)

1. Claude writes the red tests of the task into `tests/` exactly as specified.
2. Claude runs them and confirms they fail for the stated reason (missing module or symbol).
File names carry the prefix `p2` because `scripts/p12r/t1…t15.*` already exist from Part 1 and are kept.

3. `sha256sum` of every test file of the task (and of `tests/sm_fixtures.py`) goes into `scripts/p12r/p2t<N>.sha`.
4. `scripts/p12r/p2t<N>_block.md` = the task section of this plan plus the Interfaces block, verbatim.
5. Park `data/` and `runs/`; run `bash scripts/p12r/qwen_run.sh scripts/p12r/p2t<N>_block.md scripts/p12r/p2t<N>.sha`
   (the script's usage line: `qwen_run.sh <block.md> <shas>`); restore.
6. Claude reviews the diff line by line. Test files must match `p2t<N>.sha`. Files outside the task's
   **Files** list must be untouched.
7. `P12R_PYTEST <task tests>` then the full suite and ruff.
8. Claude runs the task's mutants (`scripts/p12r/p2t<N>_mutants.sh`); each must turn a named test red.
   A mutant that survives means a missing test: add it, then repeat.
9. Commit. A wrong diff is re-delegated once with a tighter block; a second failure is taken over by
   Claude and recorded in `scripts/p12r/takeovers.md`.

## Shared definitions (used by every task)

```
DT_NAV = 0.1            # one navigation step
C_SUB  = 25 / 48        # (24 + 1) / (2 * 24): 24 physics substeps per navigation step
ACTION_SCALE = (0.8, 0.8, 0.4, 0.6)
YAW_STEP = 0.6 / 60     # max_yaw_rate / control_hz, applied 6 times per navigation step
FULL = 20   # [pos 0:3, quat 3:7 (xyzw), vel 7:10 (world), ang_vel 10:13 (world), last_rpy 13:16,
            #  integral_rpy_e 16:19, yaw_target 19]
AUX  = 8    # [pos 0:3, quat 3:7, yaw_target 7]
REP  = 15   # [z 0, g_b 1:4, v_b 4:7, w_b 7:10, yaw_err 10, int_yaw 11, drpy 12:15]
PRED = 10   # [dv_b 0:3, dw_b 3:6, d_int_yaw 6, d_drpy 7:10]
wrap(x) = remainder(x + pi, 2*pi) - pi
R(q) = rotations.quat_to_matrix(q);  rpy(q) = rotations.bullet_euler_from_quat(q)
```

---

### T0: Baseline, range row, Muon signature (Claude)

- [ ] `P12R_PYTEST -q` → 998 passed; `ruff check .` → 319. Stop if either differs.
- [ ] Append the row `{"name": "phase 12r final test", "first": 1430000, "last": 1430149, "scenarios": ["challenge"]}`
  to `data/planned-ranges.json` (the file's row format is `name / first / last / scenarios`) and the same dict
  to `P12R_ROWS` in `tests/test_p12r_ranges.py`; that test stays green (it also checks no overlap with other rows).
- [ ] In the WSL venv print `inspect.signature(torch.optim.Muon)` and the docstring's defaults. Record
  `weight_decay`, `momentum`, `nesterov`, `ns_steps`, `adjust_lr_fn` choices in
  `scripts/p12r/muon_signature.txt` and compare with spec W8 (wd 0.1, momentum 0.95, Nesterov on). If
  `torch.optim.Muon` is missing or `adjust_lr_fn="match_rms_adamw"` is not accepted, stop and report. If a
  default differs from W8, T5's `build_optimizers` passes the W8 value explicitly (`weight_decay=0.1,
  momentum=0.95, nesterov=True`) and T5's block is written with that literal call.
- [ ] HPC clone `$SCRATCH/p12r-repo`: `git pull` to the branch tip happens in T14, not here.
- [ ] Commit `Phase 12r T0: final-test range row, Muon signature`.

### T1: Normalisation (Delegate)

**Files:** `dreamnav/supermimic/__init__.py`, `dreamnav/supermimic/normalization.py`, `tests/test_sm_normalization.py`

**Interfaces (produces):**
```python
class EmpiricalNormalization(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-2): ...
    # buffers: mean [dim] zeros, var [dim] ones, count [] float64 zero (all saved in state_dict)
    def forward(self, x):  # (x - mean) / (sqrt(var) + eps); no clipping; never updates
    @torch.no_grad()
    def update(self, x):   # x [n, dim]
        # if not self.training: return            (spec W2: a no-op unless in training mode)
        # count += n; rate = n / count
        # bm = x.mean(0); bv = x.var(0, unbiased=False); delta = bm - mean
        # mean += rate * delta
        # var  += rate * (bv - var + delta * (bm - mean))     # mean here is the UPDATED mean
```

- [ ] **Step 1: failing tests**
  - `test_norm_initial_forward`: `x = tensor([[1., -2.]])` → `forward(x) == x / 1.01` (allclose 1e-7).
  - `test_norm_matches_literal_two_batches`: `dim=1`; update with `[[0.],[2.]]` then `[[4.],[4.]]`.
    After batch 1: mean 1.0, var 1.0. After batch 2: count 4, mean 2.5, var `1 + 0.5*(0 - 1 + 3*(4 - 2.5)) = 2.75`.
    Assert each to 1e-6. Known-bad: using the old mean in the variance line gives `1 + 0.5*(−1 + 9) = 5.0`.
  - `test_norm_forward_does_not_update`: 3 forward calls in train mode leave `count == 0`.
  - `test_norm_state_dict_roundtrip`: `mean`, `var`, `count` survive `load_state_dict`.
  - `test_norm_grad_flows`: `forward(x).sum().backward()` gives `x.grad == 1/(std+eps)`.
  - `test_norm_update_is_noop_in_eval`: `m.eval(); m.update([[5.],[7.]])` → `count == 0`, mean 0, var 1;
    `m.train(); m.update(same)` → `count == 2`, mean 6.0.
- [ ] **Step 2:** `P12R_PYTEST tests/test_sm_normalization.py` → FAIL (ModuleNotFoundError).
- [ ] **Step 3:** implement.
- [ ] **Step 4:** → `6 passed`.
- **Mutants (Claude):** eps 1e-2→1e-8 (`test_norm_initial_forward`); old mean in var (`..._two_batches`);
  `unbiased=True` (`..._two_batches`); `(x-mean)/sqrt(var+eps)` (`test_norm_initial_forward`); training-mode
  gate dropped (`test_norm_update_is_noop_in_eval`).
- [ ] **Step 5:** commit `Phase 12r T1: empirical normalisation`.

### T2: Representation and integrator (Delegate)

**Files:** `dreamnav/supermimic/rep.py`, `tests/test_sm_rep.py`

**Interfaces (consumes):** `dreamnav.gpusim.rotations.quat_to_matrix(q[...,4] xyzw) -> [...,3,3]`,
`bullet_euler_from_quat(q) -> [...,3]`, `quat_mul(a, b)`, `quat_normalize(q)`.

**Interfaces (produces):**
```python
FULL, AUX, REP, PRED = 20, 8, 15, 10
DT_NAV, C_SUB, YAW_STEP = 0.1, 25 / 48, 0.6 / 60
LOSS_GROUPS = (("root_pos", 3, 0.01), ("root_ori", 9, 0.02), ("int_yaw", 1, 1.0), ("drpy", 3, 0.01))

def full_from_sim(sim) -> Tensor:            # [n, 20] float32, detached, layout in "Shared definitions"
def represent(full) -> Tensor:               # [..., 20] -> [..., 15]
def extract_aux(full) -> Tensor:             # [..., 20] -> [..., 8]
def quat_integrate(q, w_world, dt) -> Tensor # xyzw
def apply_prediction(aux, rep, pred, clipped_a3) -> tuple[Tensor, Tensor]   # (next_aux, next_rep)
def loss_blocks(rep, aux) -> dict[str, Tensor]
def world_velocities(aux, rep) -> tuple[Tensor, Tensor]   # (vel_world, ang_vel_world)
```
Formulas (all fp32, all differentiable):
```
represent:  q = full[3:7]; Rm = R(q); e = rpy(q)
  z = pos_z;  g_b = Rm^T [0,0,-1];  v_b = Rm^T vel;  w_b = Rm^T ang_vel
  yaw_err = wrap(yaw_target - e[2]);  int_yaw = integral_rpy_e[2];  drpy = e - last_rpy   (NOT wrapped)

quat_integrate:  om = w_world * dt;  n = sqrt((om**2).sum(-1) + 1e-8)
  dq = [sin(n/2) * om / n, cos(n/2)]  (xyzw);  return quat_normalize(quat_mul(dq, q))

apply_prediction:  Rm = R(q)
  v_w = Rm (v_b + dv_b);            w_w = Rm (w_b + dw_b)                 # full delta
  pos' = pos + Rm (v_b + C_SUB * dv_b) * DT_NAV                           # c-weighted delta
  q'   = quat_integrate(q, Rm (w_b + C_SUB * dw_b), DT_NAV)
  yt' = yaw_target; repeat 6 times: yt' = wrap(yt' + clipped_a3 * YAW_STEP)
  Rn = R(q');  z' = pos'_z;  g_b' = Rn^T [0,0,-1];  v_b' = Rn^T v_w;  w_b' = Rn^T w_w
  yaw_err' = wrap(yt' - rpy(q')[2]);  int_yaw' = int_yaw + d_int_yaw;  drpy' = drpy + d_drpy   # no c
  next_aux = [pos', q', yt'];  next_rep = [z', g_b', v_b', w_b', yaw_err', int_yaw', drpy']

loss_blocks: {"root_pos": aux[...,0:3], "root_ori": R(aux[...,3:7]).flatten(-2) * sqrt(0.5),
              "int_yaw": rep[...,11:12], "drpy": rep[...,12:15]}
world_velocities: Rm = R(aux[...,3:7]); return Rm rep[...,4:7], Rm rep[...,7:10]
```

- [ ] **Step 1: failing tests** (CPU, float64 inputs cast as needed)
  - `test_represent_identity_pose`: quat `[0,0,0,1]`, pos `[1,2,0.5]`, vel `[0.3,0,0]`, ang_vel `[0,0,0.2]`,
    last_rpy `[0,0,-0.01]`, integral `[0,0,0.07]`, yaw_target `0.4` →
    rep `[0.5, 0,0,-1, 0.3,0,0, 0,0,0.2, 0.4, 0.07, 0,0,0.01]` (1e-6).
  - `test_represent_yaw_90`: quat = yaw +90° (`[0,0,sin(pi/4),cos(pi/4)]`), vel world `[0,1,0]` → `v_b = [1,0,0]`.
    Known-bad: `Rm vel` gives `[-1,0,0]`.
  - `test_yaw_err_wraps_drpy_does_not`: yaw `3.1`, yaw_target `-3.1` → yaw_err `≈ 0.0832`; last_rpy yaw `-3.1`,
    yaw `3.1` → `drpy[2] == 6.2`.
  - `test_quat_integrate_yaw`: identity, `w=[0,0,1]`, `dt=0.1` → rpy `[0,0,0.1]` (1e-6); zero `w` → identity, finite grad.
  - `test_quat_integrate_is_world_frame_left_multiply`: `q` = roll 90° = `[0.7071068, 0, 0, 0.7071068]`,
    `w=[0,0,1]`, `dt=0.1` → `[0.706223, 0.035341, 0.035341, 0.706223]` (1e-5). Known-bad `quat_mul(q, dq)`
    gives `y = −0.035341`.
  - `test_apply_prediction_zero_delta_is_constant_velocity`: identity pose, `v_b=[0.5,0,0]`, pred zeros →
    `pos' = pos + [0.05,0,0]`, `v_b'` unchanged, `int_yaw'`, `drpy'` unchanged.
  - `test_apply_prediction_c_only_on_pose`: identity, `v_b=0`, `dv_b=[0.48,0,0]` → `pos'_x − pos_x = 0.025`
    (`= 25/48*0.48*0.1`) and `v_b'_x = 0.48`. Known-bad `c` on velocity gives 0.25; no `c` gives 0.048.
  - `test_apply_prediction_yaw_target_six_steps`: `yaw_target=3.13`, `clipped_a3=1` → `wrap(3.13+0.06) = -3.0931853` (1e-6).
  - `test_apply_prediction_reexpresses_velocity`: identity pose, `v_b=[1,0,0]`, `w_b=[0,0,(pi/2)/0.1]`, pred
    all zeros → `q'` is yaw +90° (`rpy(q') == [0,0,pi/2]`, 1e-5), `pos' = pos + [0.1,0,0]`, and
    `v_b' == [0,-1,0]` (1e-5): the world velocity `[1,0,0]` is unchanged and is re-expressed in the new body frame.
  - `test_apply_prediction_returns_aux_first`: shapes `([B,8],[B,15])`.
  - `test_loss_blocks_groups_and_weights`: keys and widths equal `LOSS_GROUPS`; for a rotation of angle
    θ = 0.1 about z, `((root_ori − root_ori_identity)**2).sum() == 2*(1−cos 0.1)` (1e-6).
  - `test_roundtrip_represent_world_velocities`: random full states → `world_velocities(extract_aux, represent)`
    equals `full[7:10], full[10:13]` (1e-5).
  - `test_full_from_sim_layout`: `GpuSim(tiny_pool(), n_envs=2, cpu, float64)` (`tests/sm_fixtures.py`) after
    `reset` and 3 steps of the action `[0.5,-0.3,0.2,1]`: all 20 columns are checked — 0:3 == `sim.rigid.pos`,
    3:7 == `sim.rigid.quat`, 7:10 == `sim.rigid.vel`, 10:13 == `sim.rigid.ang_vel`, 13:16 == `sim.pid.last_rpy`,
    16:19 == `sim.pid.integral_rpy_e`, 19 == `sim.yaw_target` (each cast to float32, exact); the test first
    asserts `last_rpy` and `integral_rpy_e` are non-zero and differ from each other; dtype float32,
    `requires_grad False`.
  - `test_grad_through_apply_prediction`: `pos'.sum()` has non-zero grad w.r.t. `pred[:, 0:3]` and `pred[:, 3:6]`.
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** → `14 passed`.
- **Mutants (Claude):** `C_SUB`→1 and →0.5; `c` on velocity; `quat_mul(q, dq)`; 5 yaw steps; wrap `drpy`;
  `Rm` instead of `Rm^T`; drop `sqrt(0.5)`; `Rn^T` replaced by `Rm^T` in `v_b'`; swap return order;
  columns 13:16 and 16:19 swapped in `full_from_sim`.
- [ ] **Step 5:** commit `Phase 12r T2: representation and integrator`.

### T3: `c` check and `force_quat` restore error (Claude)

`scripts/p12r/c_check.py`, run locally on CPU/4090 with real `GpuSim` data (pool = `build_pool(range(600000, 600064))`, the first 64 ids of `spans.POOL_SPAN`,
4096 envs × 200 steps of a uniform-random policy and of P-sim's psim-s0 final checkpoint, fp32).

- [ ] For each transition compute the oracle prediction (true `dv_b`, `dw_b`, `d_int_yaw`, `d_drpy` from the
  stored next state) and integrate with `c ∈ {25/48, 1/2, 1}`. Report per `c`: RMS position error (m),
  RMS orientation error (rad), split by policy. **Criterion:** `c = 25/48` has the lowest position RMS of
  the three, and that RMS is below the W5 nominal 0.01 m. If not, stop and report (spec question).
- [ ] Verify the `yaw_target` closed form is exact (max abs error < 1e-6) on non-colliding steps.
- [ ] Restore error: `set_state` with the true state but `force_quat := quat`, step once, compare with the
  true step. Report RMS position and orientation error; report-only, compared with the 0.01 / 0.02 nominals.
- [ ] Record the table in `docs/phases/12r-supermimic/part2-results.md` §T3. Commit.

### T4: Replay (Delegate)

**Files:** `dreamnav/supermimic/replay.py`, `tests/test_sm_replay.py`

**Interfaces (produces):**
```python
FIELDS = {"full": (20, torch.float32), "action": (4, torch.float32), "prev_action": (4, torch.float32),
          "layout_index": ((), torch.int64), "goal_index": ((), torch.int64),
          "tracker_leg": ((), torch.int64), "tracker_arc": ((), torch.float64),
          "terminated": ((), torch.bool), "truncated": ((), torch.bool)}

class ReplayBuffer:
    def __init__(self, n_envs: int, capacity: int = 1000, device="cpu", seed: int = 0): ...
    # storage: dict of tensors [n_envs, capacity, *shape]; one shared write column `self.col`;
    # `self.num_transitions` = min(inserts, capacity); own torch.Generator on `device`
    def insert(self, row: dict[str, Tensor]) -> None       # each value [n_envs, *shape]
    def sample(self, length: int, batch: int, generator=None) -> dict   # values [batch, length, *shape];
        # generator None -> the buffer's own generator; a given generator is used instead and the own one does not advance (T11 held-out error)
    def sample_causal(self, history: int, batch: int) -> tuple[dict, Tensor]   # ([batch, history, ...], pad [batch, history] bool)
    def _causal_rows(self, env: Tensor, end: Tensor, history: int) -> tuple[Tensor, Tensor]
        # env [B], end [B] = chronological index of the end frame; returns (chronological rows [B, H] int64, pad [B, H] bool);
        # sample_causal = draw (env, end), call this, gather
    def state_dict(self) -> dict;  def load_state_dict(self, d: dict) -> None  # storage, col, num_transitions, generator state
```
Rules. Chronological order of an env's rows = columns `col, col+1, …` (mod capacity) once full, else `0..col−1`.
`done = terminated | truncated`.
- `sample(L, B)`: a window of L consecutive chronological rows is **valid** iff it is fully filled and no
  `done` is set in its frames `0..L−2` (the last frame may be a done). Draw an env uniformly among envs with
  at least one valid window, then a valid start uniformly within that env. Raise `ValueError` if no env has one.
- `sample_causal(H, B)`: draw (env, end frame) uniformly over filled rows. Return the H rows ending at that
  frame. Frames before the env's oldest row, or at/before the latest `done` strictly earlier than the end frame,
  are **padded** by repeating the oldest kept frame; `pad[b, j] = True` on padded slots. The end frame is never padded.

- [ ] **Step 1: failing tests** (`n_envs=3`, `capacity=6`)
  - `test_insert_wraps_fifo`: 8 inserts with `full[:, 0] = t` → chronological rows are `2..7`; `num_transitions == 6`.
  - `test_replay_stores_raw_action`: insert action `[[3., -3., 0., 0.]]*3` → sampled action equals it (no clamp).
  - `test_sample_window_validity`: env 0 done at t=2 only, capacity not wrapped, 6 rows. With `L=3`, over 2000
    draws of env 0 the set of start times is exactly `{0, 3}` (window 0..2 ends on the done; 1..3 and 2..4
    have a done before their last frame). Known-bad "no done anywhere" gives `{3}`; "ignore dones" gives `{0,1,2,3}`.
  - `test_sample_env_uniform_over_envs_with_valid_window`: env 1 has a done in every row except the last →
    it has no valid `L=3` window and is never drawn; envs 0 and 2 each drawn 45–55 % of 4000.
  - `test_sample_shapes_and_dtypes`: every key present, `[B, L, *shape]`, dtypes as `FIELDS`.
  - `test_sample_raises_when_empty`.
  - `test_sample_causal_pads_before_done`: 6 rows (t = 0..5, not wrapped), env 0 done at t=2 only, `H=4`.
    The test calls the internal `_causal_rows(env, end, H)` (returns `(rows [H], pad [H])`) so the case is exact:
    end frame t=4 → rows `[3,3,3,4]`, pad `[True, True, False, False]` (frames 1 and 2 are at/before the done,
    the oldest kept frame is 3); end frame t=2 → rows `[0,0,1,2]`, pad `[True, False, False, False]` (frame −1
    is before the oldest row; the done at t=2 is the end frame itself, not strictly earlier).
  - `test_env_then_start_distribution`: env 0 has 4 valid `L=3` starts, env 2 has 1 (dones placed accordingly),
    env 1 none → over 4000 draws envs 0 and 2 each get 45–55 % (a uniform draw over (env, start) pairs would
    give env 0 about 80 %).
  - `test_state_dict_roundtrip_same_draws`: save, draw 5 samples, load, draw 5 → identical.
  - `test_sample_with_other_generator_leaves_own_state`: two equal buffers; on one, call
    `sample(3, 4, generator=g)` first; the next `sample(3, 4)` of both buffers is identical.
- [ ] **Step 2:** FAIL. **Step 3:** implement (vectorised; no Python loop over the batch). **Step 4:** → `10 passed`.
- **Mutants (Claude):** validity over `0..L−1`; validity ignoring dones; uniform over (env, start) pairs instead
  of env-then-start (`test_env_then_start_distribution`); clamp action; generator not saved; pad compares
  "at/before" as "strictly before" (`test_sample_causal_pads_before_done`).
- [ ] **Step 5:** commit `Phase 12r T4: replay buffer`.

### T5: Networks and optimisers (Delegate)

**Files:** `dreamnav/supermimic/nets.py`, `dreamnav/supermimic/optim.py`, `tests/test_sm_nets.py`, `tests/test_sm_optim.py`

**Interfaces (consumes):** T1 `EmpiricalNormalization`; T2 `apply_prediction`, `REP`, `PRED`.

**Interfaces (produces):**
```python
def build_mlp(inp, hidden, out) -> nn.Sequential   # [Linear, LayerNorm, GELU] per hidden, then Linear; default init

class Dynamics(nn.Module):                                   # S-mlp
    def __init__(self, hidden=(2048, 2048, 2048)): ...
    # self.state_norm = EmpiricalNormalization(15); self.action_norm = EmpiricalNormalization(4)
    # buffer action_scale = (0.8, 0.8, 0.4, 0.6); self.mlp = build_mlp(19, hidden, 10)
    def forward(self, rep, action, aux, hidden=None):        # action RAW (unclipped)
        # x = cat[state_norm(rep), action_norm(action * action_scale)]
        # with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda): pred = self.mlp(x).float()
        # return (*apply_prediction(aux, rep, pred, action[..., 3].clamp(-1, 1)), None)
        #   -> (next_aux, next_rep, None)

class GruDynamics(nn.Module):                                # S-gru; same norms and scale
    # self.encoder = nn.Sequential(Linear(15, 128), SiLU(), Linear(128, 64), SiLU())
    # self.gru = nn.GRU(64 + 4, 128, batch_first=True);  self.head = nn.Linear(128, 10)
    def forward(self, rep, action, aux, hidden=None):        # hidden [1, B, 128] or None (zeros)
        # e = encoder(state_norm(rep)); y, h = gru(cat[e, action_norm(action*scale)][:, None], hidden)
        # pred = head(y[:, 0]).float(); return (*apply_prediction(...), h)      (bf16 autocast around encoder/gru/head)

class MultiEncoderAE(nn.Module):
    def __init__(self, obs_dim=44, goal_dim=3, action_dim=4, hidden=(2048, 1024, 512, 256), latent=32): ...
    # self.obs_norm = EmpiricalNormalization(44); self.goal_norm = EmpiricalNormalization(3)
    # self.encoder = build_mlp(3, hidden, 32); self.decoder = build_mlp(32 + 44, hidden, 4)
    def forward(self, obs, goal):   # decoder(cat[tanh(encoder(goal_norm(goal))), obs_norm(obs)]); raw action, no squash

def build_critic(hidden=(256, 128)) -> nn.Sequential          # build_mlp(53, hidden, 1); input [rep 15, body-frame subgoal 3, lidar 32, goal-index one-hot 3] (E14)
```
```python
def build_optimizers(modules, lr=2e-4, betas=(0.9, 0.999), device="cpu") -> list[Optimizer]
    # hidden = for every nn.Sequential in m.modules(): weights of [c for c in seq if isinstance(c, nn.Linear)][1:-1]
    # rest   = every other parameter (first/last Linear weights, all biases, LayerNorm, GRU, normaliser-free)
    # adam = torch.optim.Adam(rest, lr=lr, betas=betas)        (fused=True, capturable=True only when device is cuda)
    # if hidden: return [adam, torch.optim.Muon(hidden, lr=lr, adjust_lr_fn="match_rms_adamw")] else [adam]
def optimize_step(optimizers, loss, params, max_norm=1.0, clip_value=0.0) -> Tensor
    # params = list(params)   FIRST line: callers pass `module.parameters()` (a generator), and a generator
    #   would be used up by clip_grad_norm_, leaving clip_grad_value_ with nothing to clip
    # zero_grad(set_to_none=True) all -> loss.backward() -> n = clip_grad_norm_(params, max_norm)
    # -> if clip_value > 0: clip_grad_value_(params, clip_value) -> step() each; return n (pre-clip norm)
```
The actor is built with `betas=(0.9, 0.95)`; WM and critic with the default. The GRU's weights land in `rest`
(Adam) because `nn.GRU` is not an `nn.Sequential` child Linear.

- [ ] **Step 1: failing tests** (hidden widths 16, CPU)
  - `test_build_mlp_layout`: `build_mlp(5, (16, 16), 2)` module types == `[Linear, LayerNorm, GELU, Linear, LayerNorm, GELU, Linear]`.
  - `test_dynamics_returns_aux_first`: shapes `[B,8]`, `[B,15]`, third is `None`.
  - `test_dynamics_input_is_raw_action`: with `mlp` monkeypatched to record its input, action `[2,0,0,5]` →
    recorded columns 15:19 equal `action_norm([1.6, 0, 0, 3.0])`; and `next_aux[:, 7]` equals the value for
    `clipped_a3 = 1` (not 5).
  - `test_dynamics_zero_head_is_constant_velocity`: zero the last Linear → output equals
    `apply_prediction(aux, rep, zeros, clip(a3))`.
  - `test_gru_hidden_threads`: two calls; the second with the returned hidden differs from the second with `None`.
  - `test_gru_layout`: `gru.input_size == 68`, `hidden_size == 128`, `batch_first`.
  - `test_actor_forward_literal`: output equals `decoder(cat[tanh(encoder(goal_norm(g))), obs_norm(o)])`; an
    output above 1 in magnitude is reachable (scale the last layer ×100 → `abs().max() > 1`).
  - `test_critic_width`: first Linear `in_features == 53`, out 1.
  - `test_optimizer_split_literal`: for `Dynamics(hidden=(16,16,16))`, Muon params are exactly the weights of
    the 2nd and 3rd Linear of `mlp`; Adam holds everything else with `requires_grad`; the two sets are disjoint
    and cover all parameters. For the actor: 3 middle weights of the encoder and 3 of the decoder. For
    `build_critic((16, 8))`: exactly 1 Muon weight. For `GruDynamics`: Muon set is empty → one optimiser
    (the 2-Linear encoder has no middle Linear; `head` is not in a Sequential).
  - `test_actor_adam_betas`: `build_optimizers([actor], betas=(0.9, 0.95))[0].defaults["betas"] == (0.9, 0.95)`.
  - `test_actor_clip_order`: one parameter vector `w` with gradient `[30., 0.05]`, passed as the generator
    `(p for p in [w])`; `max_norm=1, clip_value=0.1` → stepped gradient is `[0.1, 0.0016667]` (1e-6): the norm
    clip gives `[1.0, 0.0016667]`, then the value clip. Known-bad reverse order gives `[0.1, 0.05]`; known-bad
    "generator used up" gives `[1.0, 0.0016667]`. Returned norm == `30.0000417` (1e-4).
  - `test_optimize_step_no_value_clip_by_default`: gradient `[30., 40.]`, default → `[0.6, 0.8]`, returned norm 50.
  - `test_gru_dynamics_returns_aux_first_and_zero_head`: `GruDynamics` shapes `[B,8]`, `[B,15]`, hidden
    `[1,B,128]`; with `head` weight and bias zeroed the output equals `apply_prediction(aux, rep, zeros, clip(a3))`.
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** → `13 passed`.
- **Mutants (Claude):** `[1:]` / `[:-1]` slices; AdamW; actor betas default; clip order swapped; `list(params)`
  dropped; action clamped before the net; `tanh` dropped; `tanh` on the action; return order swapped;
  `action_scale` dropped.
- [ ] **Step 5:** commit `Phase 12r T5: networks and optimisers`.

### T6: Clearance / lidar gradient probe and `soft_clearance` (Claude)

**Files:** `scripts/p12r/clearance_grad_probe.py`, `dreamnav/gpusim/geometry.py` (add only), `tests/test_gpusim_soft_clearance.py`

**Produces (consumed by T7):**
```python
def soft_clearance(pos, quat, box_c, box_h, box_mask, shrink: float = 0.0) -> Tensor   # [N], differentiable in pos and quat
# value equals clearance(...) to within 1e-5 m (fp32); existing clearance()/contact()/lidar_ranges() are not edited
def lidar_ranges(...)   # unchanged; the probe only establishes whether autograd through it is usable
```
- [ ] Probe A (clearance): 4096 poses drawn from T3's random-policy data within 0.5 m of an obstacle. Candidate 1:
  autograd through the eager (uncompiled) window search. Candidate 2: envelope gradient — run `clearance`'s search
  under `no_grad`, take the closest point pair `(p_cyl, p_box)`, and return `|p_cyl(pos, quat) − p_box|` recomputed
  differentiably with the pair held fixed. **Criterion:** against central finite differences (h = 1e-4 m, float64)
  in the 3 position directions, the relative error of the gradient is < 5 % on ≥ 95 % of poses with
  `cl > 1 mm`, the value differs from `clearance` by < 1e-5 m, and the call is not slower than 2× `clearance`.
  If both pass, take the faster. If neither passes, stop and report.
- [ ] Probe B (lidar): same poses; autograd of `lidar_ranges(...).amin(-1)` w.r.t. position vs finite
  differences, same criterion on poses where the min ray is < 0.3 m. If it fails, the clearance penalty term
  is used with a detached lidar (its gradient then comes only through `p_coll`) and this is disclosed.
  The probe set also includes 64 poses at the exact identity attitude (level, yaw 0), where ray direction
  components are exactly 0 and `geometry.py:114` divides by them: every gradient there must be finite.
  If any is NaN/inf, T6 adds `lidar_ranges_grad` to `geometry.py` (same values to 1e-6, division guarded with
  `torch.where` on both the divisor and the result; `lidar_ranges` itself untouched) plus
  `test_lidar_grad_finite_at_identity`, and T7's block names `lidar_ranges_grad` wherever this plan's T7
  says `lidar_ranges`. The same finite-gradient check is run on `soft_clearance`.
- [ ] Probe C (E2 calibration): on T3's P-sim transitions, mean `p_coll` of the chosen soft form on steps that
  did / did not collide, and the Brier score for `s ∈ {0.005, 0.01, 0.02}`; report-only, `s = 0.01` is used
  unless the user chose otherwise at approval.
- [ ] Tests: `test_soft_clearance_matches_clearance` (1e-5 on 256 synthetic poses),
  `test_soft_clearance_grad_points_away_from_box` (one box at x ≥ 1, drone at x = 0.8, level:
  `d cl / d x < 0`, `|d cl / d y| < 1e-3`), `test_clearance_golden_unchanged` (Part 1 golden file bytes).
- **Mutants (Claude):** detach `p_cyl`; sign flip. Each turns `..._grad_points_away_from_box` red.
- [ ] Commit `Phase 12r T6: differentiable clearance`.

### T7: Imagined env (Delegate)

**Files:** `dreamnav/supermimic/imagine.py`, `tests/test_sm_imagine.py`

**Interfaces (consumes):** T2 (`represent`, `extract_aux`, `world_velocities`), T5 (`Dynamics`, `GruDynamics`),
T6 `geometry.soft_clearance`, `geometry.lidar_ranges(pos, quat, box_c, box_h, box_mask) -> [N, 32]`,
`geometry.DELTA`, `geometry.CONTACT_SHRINK`, `subgoal.batched_subgoal(paths [N,L,2], waypoint [N,3],
position [N,3], start_arc [N]) -> (point [N,3] f64, arc [N] f64)`, `LayoutPool` fields `W, goals [P,3,3],
box_c, box_h, box_mask, paths [P,3,L,2]`, `EnvConfig` reward fields.

**Interfaces (produces):**
```python
class ImaginedEnv:
    def __init__(self, dynamics, pool, config: EnvConfig, soft_s: float = 0.01, lidar_grad: bool = True): ...
    def reset(self, batch: dict, history: dict | None = None, pad=None) -> dict
        # batch: one replay row per element (values [B, *shape]). Everything detached.
        # aux = extract_aux(full); rep = represent(full); last_action = prev_action (already clipped by the sim)
        # layout_index, goal_index, tracker_leg, tracker_arc from the row; hidden = None
        # GRU only (history given: [B, 6, ...] from sample_causal, pad [B, 6]): teacher-force frames 0..4:
        #   _, _, h = dynamics(represent(full_j), action_j, extract_aux(full_j), h); on padded slots keep h unchanged
        #   (burn-in changes only `hidden`; aux/rep still come from the last frame = the start row)
        # returns obs dict
    def step(self, action) -> tuple[dict, Tensor, Tensor]     # (obs, reward [B], term_prob [B])
        # also sets self.last_terms = {"p_bounds", "p_contact", "p_coll", "p_succ", "reached"} (each [B], not detached)
```
`obs = {"policy": [B,44] f32, "goal": [B,3] f32, "critic": [B,53] f32}`.

Observation (function `_obs`, used by reset and step):
```
pos, q = aux[:, 0:3], aux[:, 3:7];  vel_w, ang_w = world_velocities(aux, rep);  e = rpy(q)
lidar = lidar_ranges(pos, q, box_c[li], box_h[li], box_mask[li])      # .detach() if not lidar_grad
on = goal_index < 3;  legc = goal_index.clamp(max=2)
start_arc = where(goal_index != tracker_leg, 0, tracker_arc)
point, arc = batched_subgoal(paths[li, legc], goals[li, legc], pos.detach(), start_arc)   # no grad
tracker_leg = where(on, goal_index, tracker_leg);  tracker_arc = where(on, arc, tracker_arc)
sub = where(on, point.float() - pos, goals[li, legc] - pos)           # gradient only through "- pos"
policy = cat[lidar, vel_w, e, ang_w, sub];  goal = sub
leg_onehot = one_hot(legc, 3).float()                                 # goal_index 3 shares column 2; no grad (E14)
critic = cat[rep, R(q)^T sub, lidar, leg_onehot]                      # [B,53]; body-frame subgoal + goal index (E14)
```
Step (order is part of the contract):
```
1. a_c = action.clamp(-1, 1)
   old_goal = goals[li, legc];  d_before = |old_goal - pos|          (pre-step pos)
   aux, rep, hidden = dynamics(rep, action, aux, hidden)             (RAW action)
2. pos, q = new aux.  lidar as in _obs.  d_after = |old_goal - pos|
   cl = soft_clearance(pos, q, boxes..., shrink=CONTACT_SHRINK)
   p_contact = sigmoid((DELTA - cl) / soft_s)
   m = max(|x| - 3.96, |y| - (W[li] - 0.04), 0.08 - z, z - 2.96);  p_bounds = sigmoid(m / soft_s)
   p_coll = 1 - (1 - p_bounds) * (1 - p_contact)
   d_final = |goals[li, 2] - pos|
   p_succ = sigmoid((1 - d_final / 0.3) / 0.05) * (goal_index >= 2).float()   (pre-step goal_index; E13)
   term_prob = 1 - (1 - p_coll) * (1 - p_succ)
3. reached = (d_after.detach() < 0.3) & (goal_index < 3)             (hard, no gradient)
   reward = 5*(d_before - d_after) - 20*p_coll - 0.03*((a_c - last_action)**2).sum(-1)
            - 0.1*clamp(0.3 - lidar.amin(-1), min=0) - 0.01 + 5*reached.float()
   (weights read from EnvConfig: progress_weight, collision_weight, smoothness_weight, clearance_weight,
    clearance_distance, time_cost, goal_bonus, goal_radius)
4. last_action = a_c                                                 (NOT detached)
5. goal_index = goal_index + reached.long()
6. obs = _obs()      (a changed leg makes start_arc 0 there)
```
Nothing is reset inside imagination; there is no hard termination.

- [ ] **Step 1: failing tests.** Fixtures live in `tests/sm_fixtures.py` (Claude-written, see File structure).
  `tiny_pool()`: a `LayoutPool` literal with 1 layout, `W = 2.0`, start
  `[-3, 0, 1]`, goals `[[-1,0,1],[1,0,1],[3,0,1]]`, one box centre `[0, 1.5, 1]` half `[0.2, 0.2, 1]`,
  straight 2-point paths per leg (route length 6 m = 8 bins of 0.8 m). `two_route_pool()`: layout 0 as
  `tiny_pool`, layout 1 with start `[-1.5, 0, 1]` and goals `[[-0.5,0,1],[0.5,0,1],[1.5,0,1]]` (route 3 m =
  4 bins; same `W` and the same box). `row_from_sim(sim)`: builds a replay row from a `GpuSim` (float32, cpu)
  using T2 `full_from_sim` and the sim's `goal_index`, `tracker_leg`, `tracker_arc`,
  `previous_action`, `layout_index`. `ZeroDyn` = `Dynamics(hidden=(8,))` with its last Linear zeroed.
  Tests that take a gradient start from a pose yawed by 0.3 rad unless they state "level".
  - `test_imagined_obs_equals_sim_obs_on_replay_rows`: `GpuSim(tiny_pool, n_envs=4, subgoal=True)`, 5 steps of
    fixed actions; `ImaginedEnv.reset(row)["policy"]` equals the sim's `policy_obs` (atol 2e-5) at steps 0, 1, 5.
  - `test_imagine_step_constant_velocity`: `ZeroDyn`, start `v_b = [0.5,0,0]` level → policy obs position
    moved +0.05 in x (via `sub` change −0.05), reward progress term `= 5*0.05` when heading to the goal.
  - `test_imagine_reward_literal`: `ZeroDyn`, start at `[-2,0,1]` at rest far from walls, action `[3,0,0,0]`,
    `last_action` zeros → `reward == -0.03*1.0 - 0.01` (1e-5): progress 0, `p_coll < 1e-6`, smoothness uses the
    clipped action (1.0, not 9.0).
  - `test_imagine_reward_uses_clipped_action`: same, second step with the same action → smoothness term 0.
  - `test_term_prob_bounds`: start at `z = 0.08` → `last_terms["p_bounds"] == 0.5` (1e-4) (`term_prob` itself
    is slightly above 0.5 there because the floor also enters the contact term); `z = 0.5`, centre of room →
    `term_prob < 1e-6`.
  - `test_term_prob_contact_monotone`: three starts approaching the box face (gap 0.10, 0.03, 0.005 m) →
    `last_terms["p_contact"]` strictly increasing and the last `> 0.4`.
  - `test_p_succ_literal`: start 0.3 m from `goals[2]`, `goal_index 2`, `ZeroDyn` at rest →
    `last_terms["p_succ"] == 0.5` (1e-4); the same start with `goal_index 0` → `p_succ == 0` exactly.
  - `test_term_prob_combination`: `term_prob == 1 − (1 − p_bounds)(1 − p_contact)(1 − p_succ)` from `last_terms` (1e-6).
  - `test_critic_obs_subgoal_is_body_frame`: start yawed +90°, subgoal straight ahead in world +y →
    `obs["critic"][:, 15:18] == [|sub|, 0, 0]` (1e-5) while `obs["policy"][:, 41:44] == [0, |sub|, 0]`;
    `obs["critic"][:, 0:15] == rep`, `[:, 18:50] == lidar`, `obs["critic"].shape == (B, 53)`.
  - `test_critic_obs_goal_index_onehot`: four reset rows identical except `goal_index = [0, 1, 2, 3]` →
    `obs["critic"][:, 50:53] == [[1,0,0],[0,1,0],[0,0,1],[0,0,1]]` exactly, and `obs["policy"]` has shape
    `(4, 44)` (the policy gets no goal index). Then the `test_imagine_goal_advance` start (0.25 m from
    `goals[0]`, `goal_index 0`): `[:, 50:53] == [1,0,0]` after reset and `[0,1,0]` in the obs returned by the
    step that advances the goal (the one-hot uses the post-step index, like `sub`).
  - `test_imagine_goal_advance`: start 0.25 m from `goals[0]`, at rest, `goal_index 0` → after one step
    `goal_index == 1`, reward includes `+5`, `tracker_arc` equals `batched_subgoal(..., start_arc=0)`'s arc for
    leg 1, and `sub` now points along leg 1. Start with `goal_index 3` → no bonus, stays 3.
  - `test_reached_bonus_has_no_grad`: with a non-zero dynamics, `d reward / d action` is identical whether or
    not `reached` fires (compare against a copy with `goal_bonus = 0`).
  - `test_subgoal_grad_is_minus_identity`: `d sub.sum() / d pos == [-1,-1,-1]` for `on` rows.
  - `test_last_action_not_detached`: two steps; `d reward_2 / d action_1` is non-zero through the smoothness term
    (use `ZeroDyn` so dynamics contribute nothing).
  - `test_reset_detaches`: `aux`, `rep`, `last_action` have `requires_grad False` after reset even if the batch required grad.
  - `test_gru_burn_in_changes_hidden_not_state`: `GruDynamics`; reset with a 6-frame history vs without →
    same `aux`/`rep`, different first-step output; fully padded history (pad all True except the last) → identical
    to no history.
  - `test_step_grad_reaches_action`: non-zero `Dynamics`; `term_prob.sum()` and `reward.sum()` have non-zero
    gradient w.r.t. the action near the box.
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** → `17 passed`.
- **Mutants (Claude):** raw action in smoothness; clipped action into dynamics; `d_after` against the new
  goal; `reached` without `goal_index < 3`; `p_succ` gate dropped; world-frame subgoal in the critic obs;
  critic one-hot from the pre-step `goal_index`; one-hot of `tracker_leg` instead of `goal_index`; one-hot
  placed before the lidar;
  bonus not detached (`sigmoid` soft bonus); `tracker_leg` not updated;
  `pos` not detached in `batched_subgoal` call (must still pass value tests — pinned by `..._minus_identity`
  through a hook asserting the argument has `requires_grad False`); `last_action.detach()`; `p_coll = p_contact`
  only; `+20*p_coll`; pre-step pos in `d_after`.
- [ ] **Step 5:** commit `Phase 12r T7: imagined env`.

### T8: WM learner (Delegate)

**Files:** `dreamnav/supermimic/wm_learner.py`, `tests/test_sm_wm_learner.py`

**Interfaces (consumes):** T2, T4 (`sample` output dict), T5.

**Interfaces (produces):**
```python
class WorldModelLearner:
    def __init__(self, dynamics, lr=2e-4, device="cpu", compile: bool = False): ...
        # self.optimizers = build_optimizers([dynamics], lr); weights w_g = 1 / nominal_g**2 from rep.LOSS_GROUPS
    def rollout(self, full, action) -> tuple[Tensor, Tensor]   # full [B,8,20], action [B,8,4] -> (aux [B,7,8], rep [B,7,15])
        # rep, aux from frame 0; hidden None; for k in range(7): aux, rep, hidden = dynamics(rep, action[:, k], aux, hidden)
    def loss(self, pred_aux, pred_rep, full) -> tuple[Tensor, dict]
        # gt = loss_blocks(represent(full[:, 1:]), extract_aux(full[:, 1:])); pr = loss_blocks(pred_rep, pred_aux)
        # mse_g = ((pr_g - gt_g)**2).mean();  loss = sum(mse_g * w_g * width_g) / sum(width_g)     (widths 3, 9, 1, 3)
    def update(self, batches: list[dict]) -> dict    # len 10; sequentially: rollout, loss, optimize_step(max_norm=1.0)
        # dynamics.train(); returns {"Loss/state": mean, "Loss/<group>": mean unweighted mse, "WM/grad_norm": mean}
```
`compile=True` wraps `rollout` and `loss` in `torch.compile` (used only on CUDA; T13 validates it).

- [ ] **Step 1: failing tests**
  - `test_wm_rollout_uses_actions_0_to_6`: changing `action[:, 7]` leaves the output unchanged; changing
    `action[:, 6]` changes step 7 only.
  - `test_wm_rollout_grad_reaches_step0_through_step6`: `pred_aux[:, 6, 0:3].sum()` has non-zero gradient w.r.t.
    a probe added to `action[:, 0]`.
  - `test_wm_rollout_starts_from_frame0_only`: changing `full[:, 3]` leaves the rollout unchanged.
  - `test_wm_loss_value_literal`: prediction equal to ground truth except `root_pos` off by 0.01 in every
    channel and `int_yaw` off by 1.0 → `loss == (1*3 + 0*9 + 1*1 + 0*3) / 16 == 0.25` (1e-5). Known-bad
    unweighted-by-width mean gives 0.5.
  - `test_wm_loss_is_on_absolute_state`: targets come from `full[:, 1:]`, i.e. a constant-velocity truth with
    `ZeroDyn` gives loss < 1e-8.
  - `test_wm_update_ten_steps`: a counting optimiser wrapper sees exactly 10 `step()` calls per optimiser;
    loss on a fixed synthetic batch decreases over 20 updates (tiny width).
  - `test_gru_wm_window_zero_hidden`: with `GruDynamics`, the hidden passed at `k=0` is `None` and at `k=1`
    is the tensor returned at `k=0` (spy on `forward`).
  - `test_wm_update_does_not_touch_normalisers`: `state_norm.count` unchanged by `update`.
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** → `8 passed`.
- **Mutants (Claude):** `range(8)`; detach `rep` between steps; teacher forcing (`rep = represent(full[:, k+1])`);
  loss on deltas; drop width weighting; weights `1/nominal`; `max_norm` omitted (add a clip spy test if it survives).
- [ ] **Step 5:** commit `Phase 12r T8: world-model learner`.

### T9: Policy learner (Delegate)

**Files:** `dreamnav/supermimic/policy_learner.py`, `tests/test_sm_policy_learner.py`

**Interfaces (consumes):** T5 (`MultiEncoderAE`, `build_critic`, `build_optimizers`, `optimize_step`), T7 `ImaginedEnv`.

**Interfaces (produces):**
```python
V_MAX = 560.0
def gae_returns(values, last_value, rewards, dones, gamma=0.99, lam=0.95) -> Tensor   # returns [H,B,1]
    # shapes IN: values [H,B,1], last_value [B,1], rewards [H,B], dones [H,B] (float term probs)
    # rewards = rewards.unsqueeze(-1); dones = dones.unsqueeze(-1)      (upstream: steps["reward"].unsqueeze(-1));
    #   without this, [H,B] against [H,B,1] broadcasts to [H,B,B]
    # assert returns.shape == values.shape before returning
    # adv = 0; nv = last_value
    # for t reversed: nd = 1 - dones[t]; delta = rewards[t] + nd*gamma*nv - values[t]
    #                 adv = delta + nd*gamma*lam*adv; returns[t] = adv + values[t]; nv = values[t]
class PolicyLearner:
    def __init__(self, actor, critic, env: ImaginedEnv, dynamics, horizon=32, gamma=0.99, lam=0.95,
                 lr=2e-4, device="cpu", seed=0, compile: bool = False): ...
        # actor_optimizers = build_optimizers([actor], lr, betas=(0.9, 0.95)); critic_optimizers = build_optimizers([critic], lr)
        # own torch.Generator for the critic permutation
    def update(self, start: dict, history=None, pad=None) -> dict
```
`update`:
```
actor.train(); dynamics.eval(); dynamics.requires_grad_(False); critic.requires_grad_(False)
obs = env.reset(start, history, pad); ret = 0; survival = 1; rollout = []
for t in range(H):
    with autocast("cuda", bfloat16, enabled=cuda): a = actor(obs["policy"], obs["goal"]).float()
    nxt, r, p = env.step(a)
    rollout.append((obs["critic"].detach(), r.detach(), p.detach()))      # PRE-step critic obs
    ret = ret + gamma**t * survival * r                                    # survival excludes p_t
    survival = survival * (1 - p)
    obs = nxt
value = critic(obs["critic"]).clamp(max=V_MAX).squeeze(-1)                 # fp32; grad flows to the input
ret = ret + gamma**H * value * survival
loss = (-ret).mean()
optimize_step(actor_optimizers, loss, actor.parameters(), max_norm=1.0, clip_value=0.1)
dynamics.requires_grad_(True); critic.requires_grad_(True)
# critic fit, after the actor step, on the same rollout:
with no_grad: values = critic(stack critic obs) [H,B,1]; last_value = critic(obs["critic"].detach()) [B,1]
              rewards = stack r [H,B]; dones = stack p [H,B]
              returns = gae_returns(values, last_value, rewards, dones).clamp(max=V_MAX)   # [H,B,1]
flatten to N = H*B;  perm = randperm(N // 4 * 4, generator)               # drawn ONCE
for _ in range(5): for idx in perm.view(4, -1):
    optimize_step(critic_optimizers, ((returns[idx] - critic(x[idx]))**2).mean(), critic.parameters(), max_norm=1.0)
return {"Policy/return": ret.mean(), "Policy/grad_norm", "Policy/value_loss": mean of 20, "Policy/term_prob": mean p}
```

- [ ] **Step 1: failing tests.** `FakeEnv` (in the test): scripted `reset`/`step` returning given rewards and
  term probs, with obs tensors that depend on the action so gradients exist.
  - `test_gae_literal`: `H=2, B=2`, shapes as in the interface (values `[2,2,1]`, last `[2,1]`, rewards and
    dones `[2,2]`). Column 0: values `[1, 2]`, last `3`, rewards `[1, 1]`, dones `[0, 0.5]`,
    γ 0.99, λ 0.95 → `delta_1 = 1 + 0.5*0.99*3 − 2 = 0.485`, `ret_1 = 2.485`;
    `delta_0 = 1 + 0.99*2 − 1 = 1.98`, `adv_0 = 1.98 + 0.99*0.95*0.485 = 2.4361425`, `ret_0 = 3.4361425` (1e-6).
    Column 1: values `[0, 0]`, last `0`, rewards `[2, 4]`, dones `[0, 0]` → `ret_1 = 4`,
    `ret_0 = 2 + 0.99*0.95*4 = 5.762`. Assert `returns.shape == (2, 2, 1)`. Known-bad (done masks the reward)
    differs in column 0; known-bad (no unsqueeze) has shape `(2, 2, 2)`.
  - `test_critic_fit_target_shape`: spy on the critic fit: `returns` flattened is `[H*B, 1]` and the inputs
    `[H*B, 53]`, with `B = 3`, `H = 4` in `FakeEnv` (`FakeEnv` returns `"critic": [B,53]`).
  - `test_return_literal_two_steps`: `H=2`, rewards `[1, 1]`, p `[0.5, 0]`, critic constant 10 →
    `ret = 1 + 0.99*0.5*1 + 0.99**2*10*0.5 = 6.3955` (1e-5). Known-bad (survival includes `p_t`) gives 5.8955.
  - `test_bootstrap_clamp_max_only`: critic constant 1000 → bootstrap uses 560; constant −1000 → uses −1000.
  - `test_bootstrap_grad_reaches_actor`: all rewards 0, p 0, critic a fixed Linear on obs → the actor's last
    layer gets a non-zero gradient; critic parameters get `grad is None` from the actor step.
  - `test_actor_step_freezes_dynamics_and_restores`: dynamics params have no grad after `update`, and
    `requires_grad` is True again on exit.
  - `test_actor_loss_is_minus_mean_return`: spy on `optimize_step`: first call has `max_norm=1.0, clip_value=0.1`
    and loss `== -ret.mean()`.
  - `test_critic_fit_one_permutation_20_steps`: spy: 20 critic steps, the 4 index sets are the same in each of
    the 5 epochs, they partition `N // 4 * 4` indices, `max_norm=1.0`, no value clip.
  - `test_critic_targets_fixed_and_clamped`: targets computed once before the first fit step (critic called under
    `no_grad` exactly twice before step 1); with rewards 1e6 the targets equal 560.
  - `test_critic_obs_is_pre_step`: the fit inputs are the obs returned by `reset` and steps `0..H−2`, not `1..H−1`.
  - `test_actor_runs_in_train_mode_dynamics_in_eval`.
  - `test_actor_value_clip_applied_with_generator_params`: real `optimize_step` (no spy), actor a single
    `nn.Linear` wrapped so its gradient is large → after `update` every stepped actor gradient entry has
    magnitude ≤ 0.1 (read through a hook on the optimiser's `step`).
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** → `12 passed`.
- **Mutants (Claude):** `unsqueeze(-1)` dropped in `gae_returns`; survival updated before the reward; clamp both sides; critic input detached in the
  bootstrap; `gamma**(H-1)`; fresh permutation per epoch; targets recomputed per epoch; clamp values inside GAE;
  critic fit before the actor step; `clip_value` on the critic; loss `-ret.sum()`.
- [ ] **Step 5:** commit `Phase 12r T9: policy learner`.

### T10: Ratio, reset sampler, sim hook (Delegate)

**Files:** `dreamnav/supermimic/ratio.py`, `dreamnav/supermimic/reset_sampler.py`, `dreamnav/gpusim/sim.py`,
`tests/test_sm_ratio.py`, `tests/test_sm_reset_sampler.py`, `tests/test_sm_sim_hook.py`

**Interfaces (produces):**
```python
class Ratio:
    def __init__(self, ratio: float = 4096 / 10 / 2048 / 8 * 16): self.ratio = ratio; self.prev = None
    def __call__(self, step: int) -> int:
        # if self.prev is None: self.prev = step; return 1
        # repeats = int((step - self.prev) * self.ratio); self.prev += repeats / self.ratio; return repeats
    def state_dict(self) / load_state_dict(d)

BIN_LEN = 0.8        # m of route arc = 1 s at EnvConfig.max_speed_xy
def leg_lengths(paths, path_len) -> Tensor                 # [P,3] polyline length of each leg, using the first path_len points
def point_at_arc(path, n_points, arc) -> Tensor            # path [N,L,2], n_points [N], arc [N] -> xy [N,2], clamped to the ends
def route_bin(leg_len, goal_index, tracker_arc) -> Tensor  # floor((sum of leg_len[:, :leg] + arc) / BIN_LEN), leg = goal_index.clamp(max=2)

class ReturnSampler:
    def __init__(self, pool, n_envs, v_max=560.0, gamma=0.99, horizon=20, memory=256, steepness=25.0,
                 explore=0.5, keep=0.1, device="cpu", seed=0): ...
        # self.leg_len = leg_lengths(pool.paths, pool.path_len)   [P,3], public: the runner and T12 use it for route_bin
        # n_bins = max over pool of ceil(total route length / BIN_LEN); value[n_bins] = v_max; count = 0; effort = 0 (float64)
        # valid[P, n_bins] = bin index < that layout's own bin count
        # ring of `horizon` columns: bin, reward, terminated, clip_end, timed_out
    def record(self, bin, reward, collided, success, truncated) -> None   # one call per iteration, PRE-step bin
        # terminated := collided; clip_end := success; timed_out := truncated & ~success
        # every `horizon` calls: _update(); self.probs = _distribution()
    def draw(self, mask, layout_index) -> dict
        # for rows in mask: p = probs * valid[layout]; renormalise; bin ~ p; arc_total = (bin + U[0,1)) * BIN_LEN
        # clamped to (route length - 1e-3); leg = first leg whose cumulative length exceeds arc_total; arc = remainder
        # returns FULL-N tensors (rows outside mask hold any valid value and are ignored by the caller):
        #   {"pos": [N,3] in the pool's start dtype (xy from point_at_arc, z = pool.start z),
        #    "goal_index": [N] int64 leg, "tracker_arc": [N] float64 arc}
        # before the first _update (first 19 iterations): probs uniform
    def state_dict(self) / load_state_dict(d)   # value, count, effort, ring, ring position, probs, generator
```
`_returns`, `_update`, `_distribution` follow upstream exactly:
```
next_value = 0 where terminated; value.mean() where clip_end; else value[bin]          (bin = the column's OWN pre-step bin, for every column.
    next_value is read only at done columns and at the last column. A timed-out column must NOT use the next column's bin:
    that column belongs to the post-reset episode, whose bin is a fresh random draw. Upstream uses the row's own continuation,
    value[bin(min(frame+1, frame_count-1))]; the own bin is our analogue, at most one bin behind it)
next_return = next_value[:, -1]
for t reversed over 20 columns: next_return = where(done_t, next_value_t, next_return); G_t = r_t + gamma*next_return; next_return = G_t
one sample per (env, episode-within-window, bin) = mean of G_t over that key (episode = cumsum(done) - done)
per bin: new = number of samples, total = their sum; count = min(count, memory) + new; value += (total - new*value)/count where new > 0
focus = softmax(-steepness * value / v_max); effort += focus**2; keep_d = effort / effort.sum()
probs = explore/n_bins + (1 - explore - keep)*focus + keep*keep_d
```
`sim.py` changes (only these):
```python
# __init__: self.reset_sampler = None
# _step, replacing the single line `self.reset_rows(done, draw)`:
#     override = self.reset_sampler.draw(done, draw) if self.reset_sampler is not None else None
#     self.reset_rows(done, draw, start_override=override)
# reset_rows, after the existing assignments, when start_override is not None (rows in m only):
#     each with torch.where(m, override value cast to the field's dtype/device, current value); override tensors are full-N:
#     self.rigid.pos := start_override["pos"]; self.goal_index := start_override["goal_index"]
#     self.tracker_leg := start_override["goal_index"]; self.tracker_arc := start_override["tracker_arc"]
#     (velocity zero, level quat, force_quat = quat, PID zero, yaw_target 0, steps 0, previous_action 0: unchanged)
```
`sim.reset()` (used by all evaluation) never consults the sampler.

- [ ] **Step 1: failing tests**
  - `test_ratio_value`: `Ratio().ratio == 0.4`.
  - `test_ratio_firing_steps`: calling with steps `0..15` → non-zero exactly at `{0, 3, 5, 8, 10, 13, 15}`, each 1.
  - `test_ratio_rounds_per_100k`: sum over `range(100000)` is `40000` (first-call 1 included; assert `40000 ± 1`).
  - `test_ratio_state_roundtrip`.
  - `test_point_at_arc_literal`: path `[[0,0],[1,0],[1,2]]`, arc `0.5 → [0.5,0]`, `2.0 → [1,1]`, `9 → [1,2]`.
  - `test_route_bin_literal`: leg lengths `[2.0, 1.0, 3.0]`, `(goal_index 1, arc 0.5)` → `floor(2.5/0.8) = 3`.
  - `test_sampler_initial_uniform`, `test_sampler_distribution_literal`: 3 bins, `value = [560, 280, 0]` →
    `focus = softmax([-25, -12.5, 0])`; after one `_distribution` call `probs == 0.5/3 + 0.4*focus + 0.1*focus**2/sum(focus**2)` (1e-9).
  - `test_sampler_update_memory_rule`: one bin, `count 300, value 10`, 4 new samples summing 80 →
    `count == 260`, `value == 10 + (80 − 40)/260`.
  - `test_sampler_returns_literal`: 1 env, 3-column window (horizon 3), rewards `[1,1,1]`, no dones, `value[bin] = 5`
    → `G = [1 + 0.99*(1 + 0.99*(1 + 0.99*5)), …]` exact; with `collided` at column 1 → `G_1 = 1`, `G_0 = 1.99`;
    with `success` at column 1 → `G_1 = 1 + 0.99*value.mean()`.
  - `test_sampler_returns_timeout_uses_own_bin`: 1 env, horizon 3, `value = [5, 7, 12]`, column bins `[0, 1, 2]`,
    rewards `[1,1,1]`. Time-out at column 1 → `G_2 = 1 + 0.99*12 = 12.88`, `G_1 = 1 + 0.99*7 = 7.93`,
    `G_0 = 1 + 0.99*7.93 = 8.8507` (1e-6). Known-bad (next column's bin) gives `G_1 = 12.88`. Success at
    column 1 instead → `G_1 = 1 + 0.99*8 = 8.92`; collision → `G_1 = 1`.
  - `test_draw_matches_route`: 2000 draws on `two_route_pool` (1000 rows per layout; layout 0 has 8 bins,
    layout 1 has 4, so `n_bins == 8`) → every `pos` lies on the returned leg's path at the
    returned arc (1e-6), `goal_index ∈ {0,1,2}`, z equals the layout start z; no draw for layout 1 has
    total arc ≥ 3.0 m, and layout 0 draws reach bins 4–7; returned tensors are full-N with the stated dtypes.
  - `test_sim_identical_without_sampler`: 300 steps of seeded random actions on `GpuSim(tiny_pool, 8)` (enough
    to hit dones) reproduce a golden recorded **before** the edit (obs, policy_obs, reward, dones, `get_state()`),
    bit-exact. Claude records the golden at HEAD into `tests/golden/sm_sim_hook.pt` in protocol step 1.
  - `test_sim_reset_uses_sampler`: with a stub sampler returning leg 1, arc 0.4, a done row comes back with
    `goal_index == 1`, `tracker_leg == 1`, `tracker_arc == 0.4`, zero velocity, identity quat, and the returned
    `policy_obs[:, 41:44]` equals `batched_subgoal(paths leg 1, …, start_arc=0.4)[0] − pos`.
  - `test_sim_reset_call_ignores_sampler`: `sim.reset(arange)` with a sampler attached starts at `pool.start`.
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** → `15 passed`; all Part 1 gpusim tests still pass.
- **Mutants (Claude):** time-out bootstraps from the next column's bin; first call returns 0; `self.prev = step` every call; sampler consulted in `reset()`;
  `tracker_leg` left at −1 on override; success treated as termination; `effort` reset each update;
  `min(count, memory)` dropped; bins not masked by layout.
- [ ] **Step 5:** commit `Phase 12r T10: ratio, return sampler, sim reset hook`.

### T11: Runner, checkpoints, resume, in-job scoring (Delegate)

**Files:** `dreamnav/supermimic/runner.py`, `tests/test_sm_runner.py`

**Interfaces (consumes):** everything above; `GpuSim(pool, n_envs, device, dtype, seed, config, subgoal=True)`,
`sim.reset() -> (obs, policy_obs)`, `sim.step(a) -> (obs, policy_obs, reward, terminated, truncated, info)` with
`info["collision"], info["success"], info["position"]`, `sim.get_state()/set_state()`; `build_pool(ids)`;
`dreamnav.goal_progress.goal_progress(start, goals, traj)`.

**Interfaces (produces):**
```python
@dataclass
class RunnerCfg:
    arm: str = "mlp"                 # "mlp" | "gru"
    seed: int = 0;  n_envs: int = 4096;  max_iterations: int = 0;  out: str = ""
    buffer_size: int = 1000;  save_interval: int = 1000;  snapshot_interval: int = 100;  snapshot_until: int = 2000
    wm_batches: int = 10;  wm_batch: int = 2048;  wm_horizon: int = 8;  policy_batch: int = 4096;  horizon: int = 32
    dyn_hidden: tuple = (2048, 2048, 2048);  actor_hidden: tuple = (2048, 1024, 512, 256);  critic_hidden: tuple = (256, 128)
    score_ids: tuple = ();  train_ids: tuple = ();  soft_s: float = 0.01;  lidar_grad: bool = True
    compile: bool = False;  dtype: str = "float32";  device: str = "cuda";  wall_limit_s: float = 0.0

class Runner:
    def __init__(self, cfg: RunnerCfg, pool=None, score_pool=None): ...   # pools injectable for tests
    def collect(self) -> None        # one iteration's env step
    def train_round(self) -> dict    # one round
    def run(self) -> None            # loop from self.iteration to cfg.max_iterations
    def save(self) -> None;  def save_resume(self) -> None
    @classmethod
    def resume(cls, out: str, max_iterations: int | None = None) -> "Runner"   # not None: overrides cfg.max_iterations
def score_actor(actor, pool, config, dtype, device) -> dict   # batched: one row per layout, first episode only
    # returns {"gp": [P], "outcome": [P] of "success"|"collision"|"timeout", "gp_mean": float}
def main(argv=None)   # python -m dreamnav.supermimic.runner --arm mlp --seed 0 --max-iterations N --out DIR [--resume] [--pool PATH] [--score-pool PATH]
    # --resume with an existing OUT/resume.pt -> Runner.resume(OUT, max_iterations=N); otherwise a fresh Runner
```
Seeding: `torch.manual_seed(seed)` before building networks; `GpuSim(seed=seed)`; replay `seed+1`; sampler
`seed+2`; policy learner `seed+3`; held-out WM error generator `seed+4`. Training layouts: the registered
Part 2 pool, `train_ids = tuple(range(*dreamnav.gpusim.spans.POOL_SPAN))` = ids 600000–619999 (20,000
layouts), the same for all 9 runs (P-sim has no id list to copy: it draws random train seeds,
`dreamnav/speed.py:34`). The CLI default is exactly that expression; `score_ids` defaults to
`tuple(range(1350000, 1350050))`. The pool is built once by T14 and saved with `LayoutPool.save`; the CLI
takes `--pool PATH` and `--score-pool PATH` and loads them instead of rebuilding when given.

`collect()` (under `torch.inference_mode()` except the last line):
```
full = full_from_sim(sim); row tracker/goal/layout from sim (post-_policy values, i.e. what produced policy_obs)
prev_action = sim.previous_action;  bin = route_bin(...)
action = actor(policy_obs, policy_obs[:, 41:44])            # fp32, no autocast, actor in train mode, no noise
obs, policy_obs, reward, terminated, truncated, info = sim.step(action)
replay.insert({full, action (raw), prev_action, layout_index, goal_index, tracker_leg, tracker_arc, terminated, truncated})
sampler.record(bin, reward, info["collision"], info["success"], truncated)
# outside inference mode — normaliser flush, AFTER the action was computed. The four normalisers are put in
# train mode for the flush only and returned to eval right after (update() is a no-op in eval mode, W2;
# upstream: "toggle to train for the updates and restore afterward"). Module-level .train()/.eval() calls on
# dynamics or actor elsewhere (T8, T9) must not leave a normaliser in train mode at any other time: the
# runner calls `for n in norms: n.eval()` after every wm_learner.update and policy_learner.update.
for n in (dynamics.state_norm, dynamics.action_norm, actor.obs_norm, actor.goal_norm): n.train()
dynamics.state_norm.update(represent(full)); dynamics.action_norm.update(action * action_scale)
actor.obs_norm.update(pre-step policy_obs); actor.goal_norm.update(pre-step policy_obs[:, 41:44])
for n in (same four): n.eval()
```
`run()` per iteration `it`:
```
collect()
for _ in range(ratio(it)):
    if replay.num_transitions < cfg.wm_horizon: continue          # the round is consumed and lost
    batches = [replay.sample(8, 2048) for _ in range(10)]         # all 10 sampled first
    wm_log = wm_learner.update(batches)
    start = replay.sample(1, 4096) squeezed                       # sampled after the WM update
    (gru: hist, pad = replay.sample_causal(6, 4096); start = last frame of hist)
    pol_log = policy_learner.update(start, hist, pad)
    self.rounds += 1
self.train_wall_s += time spent in collect() and in the rounds above (nothing below this line is counted)
self.iteration = it + 1                                           # BEFORE any save: resume.pt must hold the NEXT iteration
if it % 10 == 0: append one JSON line to out/log.jsonl (iteration = it, transitions, latest logs, wall_s, imagined, episode stats)
if it % save_interval == 0: save(it)                              # includes it == 0
if it % snapshot_interval == 0 and it <= snapshot_until and it % save_interval != 0: save actor only to out/snap-{it:06d}/actor.pt
if wall limit reached or it + 1 == max_iterations: save_resume(); stop
```
`wall_s` = `self.train_wall_s`: collection plus training time only (scoring, saving and the held-out error are
excluded), cumulative across resumes (it is stored in `resume.pt`). `imagined = self.rounds * policy_batch * horizon`.
`save(it)` writes `out/ckpt-{it:06d}/{wm.pt, actor.pt, critic.pt, meta.json}` (state dicts incl. normaliser
buffers; meta = iteration `it`, transitions = `(it+1) * n_envs`, `wall_s`, `imagined`, cfg), then `score.json` =
`score_actor(actor in eval-free deterministic mode, score_pool, …)`, then `wm_heldout.json`, then `save_resume()`.
`wm_heldout.json` (spec §5 metric; skipped while `replay.num_transitions < 8`): 2048 windows of length 8 from
`replay.sample(8, 2048, generator=self.heldout_gen)` — the replay's sampling code with a separate
generator (seed+4), so the training generator does not advance — rolled out by `wm_learner.rollout` under
`no_grad`; the file holds, per loss group, the RMS error at step 7 and the mean over steps 1–7. "Held-out"
here means drawn independently of the training batches; the windows are not excluded from training, and the
results say so. (T4's `ReplayBuffer.sample` gains the optional `generator=None` argument for this; T4's
block states it and `test_sample_with_other_generator_leaves_own_state` pins it.)
`save_resume()` writes `out/resume.pt.tmp` then renames to `out/resume.pt`: cfg, iteration (= the next
iteration to run), rounds, train_wall_s, all three state dicts, every optimiser's state dict, replay, sim
`get_state()`, sampler, ratio, `torch` global RNG state (CPU and CUDA), policy-learner generator, held-out
generator, current `policy_obs`. `resume()` rebuilds from cfg, loads all of it, truncates `out/log.jsonl` to
the lines with `iteration <` the resume iteration, and continues at `iteration`. Scoring uses its own
`GpuSim` (seed fixed at 0, `reset(arange)`, no sampler) and must not advance any training RNG.

- [ ] **Step 1: failing tests** (cfg: `n_envs 8`, widths `(16,)`, `wm_batch 16`, `policy_batch 16`, `horizon 4`,
  `buffer_size 32`, `tiny_pool`, cpu, `save_interval 20`, `snapshot_interval 5`, `snapshot_until 10`)
  - `test_replay_row_after_done_is_post_reset`: force a done (start next to a wall with a constant action); the
    row inserted at the next `collect` has `full[:, 0:3]` equal to the post-reset position and `prev_action` zeros;
    the done row has `terminated True` and the **pre-step** state.
  - `test_collection_action_before_normaliser_update`: spy: `actor.forward` during `collect` sees
    `obs_norm.count == k*8` on the k-th iteration (0 on the first) and `count == (k+1)*8` afterwards.
  - `test_normalisers_frozen_during_rounds`: counts unchanged across `train_round()`.
  - `test_normalisers_keep_updating_after_rounds`: after 16 iterations (rounds have run since iteration 8)
    `dynamics.state_norm.count == 16*8`, `dynamics.action_norm.count == 16*8`, `actor.obs_norm.count == 16*8`,
    and all four normalisers have `training == False` on exit from `collect`.
  - `test_collection_actor_train_mode_fp32_no_noise`: `actor.training` is True in `collect`; two runners with the
    same seed produce identical actions.
  - `test_rounds_before_8_are_lost`: spy on `wm_learner.update`: first call happens at iteration 8; total calls
    after 16 iterations (`0..15`) == 4 (steps 8, 10, 13, 15).
  - `test_round_order`: spy sequence within a round ==
    `["sample8"]*10 + ["wm_update", "sample1", "policy_update"]`.
  - `test_gru_round_uses_causal_history`: arm gru → `sample_causal(6, batch)` called and passed through.
  - `test_save_schedule`: 21 iterations → `ckpt-000000`, `ckpt-000020`, `snap-000005`, `snap-000010`,
    `snap-000015` absent (past `snapshot_until`), each ckpt has the 4 files + `score.json`; `resume.pt` exists and
    no `.tmp` is left.
  - `test_scoring_starts_at_course_start`: during `score_actor` the scoring sim's first positions equal `pool.start`
    and its `reset_sampler is None`.
  - `test_score_actor_matches_fly_gpusim`: on `tiny_pool` (monkeypatch `build_pool` to return it),
    `score_actor` gp and outcomes equal `gate.fly_gpusim(policy_fn, ids, config, dtype=float32)` (1e-6).
  - `test_scoring_does_not_change_training`: a run with `score_ids` and one with scoring stubbed out end with
    identical actor weights.
  - `test_resume_bit_identical`: run A 30 iterations; run B 17 iterations, `save_resume`, `Runner.resume`, to 30 →
    every state-dict tensor of WM, actor, critic equal bit-for-bit, replay storage equal, `sim.get_state()` equal.
  - `test_resume_from_periodic_save`: run A 30 iterations (`0..29`). Run B: `max_iterations 25`; copy the
    `resume.pt` written by the periodic save at `it == 20` (take the copy inside a spy on `save`), then
    `Runner.resume(out, max_iterations=30)` from that copy → the resumed runner's `iteration == 21`, and at
    30 everything equals run A bit-for-bit (same tensors as above); `log.jsonl` has each logged iteration
    exactly once, in order.
  - `test_wall_limit_stops_and_saves_resume`.
  - `test_log_jsonl_fields`: keys `iteration, transitions, Loss/state, Policy/return, wall_s, imagined` present,
    all finite; after 16 iterations `imagined == 4 * 16 * 4` (4 rounds × `policy_batch 16` × `horizon 4`).
  - `test_wm_heldout_written`: `ckpt-000020/wm_heldout.json` has the 4 loss-group keys with finite
    `rms_step7`; `ckpt-000000` has no such file (replay too short).
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** → `17 passed`.
- **Mutants (Claude):** `self.iteration = it + 1` moved after the save; normalisers left in eval during the
  flush; held-out draw from the training generator; normaliser flush before the action; post-step state stored; clipped action stored; start
  batch sampled before the WM update; `>=` 8 guard dropped; ratio consulted with `it+1`; optimiser state left out
  of resume; sampler left out of resume; scoring sim sharing the training generator; save at `it % 1000 == 999`.
- [ ] **Step 5:** commit `Phase 12r T11: runner, checkpoints, resume, scoring`.

### T12: Actor policy function and P-gpu arm (Delegate)

**Files:** `dreamnav/supermimic/actor_policy.py`, `dreamnav/supermimic/ppo_gpu.py`, `tests/test_sm_actor_policy.py`, `tests/test_sm_ppo_gpu.py`
(`dreamnav/gpusim/sb3_adapter.py` is not edited: the sampler hook is a subclass in `ppo_gpu.py`.)

**Interfaces (consumes):** `GpuSimVecEnv(sim, use_policy_obs=True)` (`dreamnav/gpusim/sb3_adapter.py`),
`reference.ppo_policy_fn(dir)` contract (`policy(obs: np.ndarray[44]) -> np.ndarray[4] float32`), T10 sampler.

**Interfaces (produces):**
```python
def actor_policy_fn(ckpt_dir, device="cpu") -> Callable[[np.ndarray], np.ndarray]
    # loads ckpt_dir/actor.pt + meta.json (hidden sizes); returns policy(obs44) = actor(obs, obs[41:44]) as float32 [4];
    # fp32, no autocast, no clamp (the env clips). Works on a SubgoalObservation obs (PyBullet) and on GpuSim policy_obs.
def save_transitions(s_saves: list[int], n_steps: int, n_envs: int) -> list[int]
    # for each S save transition count T: the smallest k * n_steps * n_envs >= T (k >= 0 integer)
class SamplerVecEnv(GpuSimVecEnv):          # in ppo_gpu.py
    # step_wait(): bin = route_bin(sampler.leg_len[sim.layout_index], sim.goal_index, sim.tracker_arc)   (PRE-step)
    #   then the body of GpuSimVecEnv.step_wait copied literally (sb3_adapter.py L37-58), plus, right after its
    #   `self.sim.step(...)` line: sim.reset_sampler.record(bin, reward, info["collision"], info["success"], truncated)
    #   (the parent's step_wait keeps `info` local, so calling super() cannot reach collision/success)
def train_ppo_gpu(seed, max_transitions, out, train_ids, score_ids, s_save_transitions, n_envs=4096,
                  device="cuda", resume=False, pool=None, score_pool=None) -> None
    # sim = GpuSim(pool, n_envs, device, float32, seed, subgoal=True); sim.reset_sampler = ReturnSampler(pool, n_envs, seed=seed+2, device=device)
    # venv = VecNormalize(VecMonitor(SamplerVecEnv(sim, use_policy_obs=True)), norm_obs=True, norm_reward=False)
    # PPO("MlpPolicy", venv, policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}},
    #     n_steps=24, batch_size=512, n_epochs=10, learning_rate=3e-4, seed=seed, device=device, verbose=0)
    #   (the call at dreamnav/speed.py L188-190 with n_steps/batch_size/n_epochs filled in; every other PPO argument is the SB3 default, as there)
    # training loop: ppo.learn(total_timesteps=24*n_envs, reset_num_timesteps=False) once per rollout
    # at each rollout boundary in save_transitions(...): write out/ckpt-{transitions:012d}/{ppo.zip, vecnormalize.pkl, training.json,
    #   score.json, resume_state.pt}; training.json = {transitions, wall_s (training only, cumulative across resumes)}
    #   score.json from score_actor-equivalent batched scoring with ppo_policy_fn's normalisation (same schema as T11)
    #   resume_state.pt = sim.get_state(), sampler.state_dict(), ppo._last_obs, ppo._last_episode_starts, torch RNG states
    # resume (latest ckpt): PPO.load(ppo.zip, env=venv), VecNormalize statistics, sim.set_state, sampler.load_state_dict;
    #   SB3's learn() resets the env when `_last_obs is None` or `reset_num_timesteps=True`, which would throw the restored
    #   sim state away. So after PPO.load set ppo._last_obs and ppo._last_episode_starts from resume_state.pt and call
    #   learn(..., reset_num_timesteps=False); a spy on venv.reset must record 0 calls after a resume.
```
- [ ] **Step 1: failing tests**
  - `test_actor_policy_fn_matches_module`: a saved tiny actor; `policy(obs)` equals `actor(obs[None], obs[None, 41:44])[0]`.
  - `test_actor_policy_fn_no_clamp`: last layer ×100 → output magnitude > 1.
  - `test_ppo_save_schedule`: `save_transitions([4096, 4_096_000, 8_192_000 + 1], 24, 4096) ==
    [98304, 4_128_768, 8_257_536]` (98304 = 24·4096; the smallest multiple ≥ each).
  - `test_ppo_gpu_smoke_cpu`: `tiny_pool`, `n_envs 8` (parameter exposed for tests), 2 rollouts on cpu → a
    checkpoint with the 5 files; `ppo_policy_fn(ckpt)` returns a finite `[4]` action; `training.json` has
    `transitions`.
  - `test_ppo_gpu_uses_sampler`: after the run `sim.reset_sampler` is a `ReturnSampler` whose `record` was
    called once per env step, with `collided`/`success` equal to the sim's `info["collision"]`/`info["success"]`
    of that step (spy on `sim.step`) and `bin` equal to `route_bin` of the pre-step state.
  - `test_sampler_vecenv_matches_parent_outputs`: same seed and actions, `SamplerVecEnv` with a sampler whose
    `draw` is stubbed to return the course start, vs `GpuSimVecEnv` → identical obs, rewards, dones, infos for
    50 steps (pins the copied `step_wait` body).
  - `test_ppo_gpu_resume_does_not_reset_env`: 2 rollouts, then `resume=True` for 1 more → 0 calls to
    `venv.reset` after the resume; the first observation used equals the saved `_last_obs`; `transitions` in
    the new `training.json` is `3 * 24 * 8`.
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** → `7 passed`.
- **Mutants (Claude):** `norm_reward=True`; save at the boundary *before* T; clamp in `actor_policy_fn`; sampler
  not attached; post-step bin recorded; `_last_obs` not restored on resume.
- [ ] **Step 5:** commit `Phase 12r T12: actor policy fn, P-gpu arm`.

### T13: Compile-vs-eager tolerance, K4 (Claude)

`scripts/p12r/compile_tolerance.py`, on the 4090 and again on the A100 inside T14's probe job.
- [ ] Build S-mlp at full width; fill a replay with 64 iterations of real collection. For **N = 20** fixed WM
  batches and **N = 20** fixed policy start batches (same weights, no optimiser step between the two modes):
  compute loss and all gradients eager and with `compile=True`.
- [ ] **Tolerance:** relative loss difference ≤ 1e-3 and gradient cosine similarity ≥ 0.999 with relative
  gradient-norm difference ≤ 1e-2, on every one of the 20 batches, for the WM loss, the actor loss and the
  critic loss. (bf16 autocast is on in both modes, so the comparison isolates compile.)
- [ ] Also for S-gru. If a component fails, that component runs eager in all 9 runs and the results disclose it.
- [ ] bf16 GRU check (4090, before T14): one `GruDynamics` forward + backward on CUDA under bf16 autocast at
  B = 2048. If it raises or gives non-finite values, `GruDynamics` runs its encoder/GRU/head in fp32
  (autocast disabled inside its `forward`), T5's block is amended before S-gru is used, and the results
  disclose it.
- [ ] `tests/test_sm_compile_tolerance.py::test_compile_matches_eager_cpu_tiny` (tiny widths, CPU, fp32 →
  relative loss ≤ 1e-5) is added to the suite. Commit.

### T14: HPC scripts, timing probe, N, A1 confirmation (Claude; job batch 1 — user confirms)

- [ ] `scripts/p12r/hpc/train.sbatch` from `a1_a100.sbatch` (same singularity/overlay line, 12 CPUs, 64 G, 1 A100):
  args `ARM SEED N OUT`; runs `python -m dreamnav.supermimic.runner … --resume` if `OUT/resume.pt` exists;
  `--wall-limit` 30 min below the job's time limit; `fly_cpu.sbatch` for PyBullet flights on `n2c48m24`.
- [ ] Push the branch to `yikai`; `git pull` in `$SCRATCH/p12r-repo`; run the suite's `test_sm_*` there once.
- [ ] `scripts/p12r/timing_probe.py` (one job, ≤ 1 GPU-h): for S-mlp and S-gru, 600 iterations at full size,
  report s/iteration over the last 100 rounds split into collect / WM update / imagination (lidar + clearance
  share, E7) / actor step / critic fit / scoring per save; GPU utilisation and peak memory; P-gpu s per
  rollout. Runs T13 on the A100. A7: recompute the A1 ratio with the measured 19-in/10-out dynamics; if the
  ratio falls below the A1 threshold, stop and report.
- [ ] Build the training pool once in this job: `build_pool(range(*spans.POOL_SPAN))` → `LayoutPool.save` to
  `$SCRATCH/p12r-pools/train.pt`, and the C pool (1350000–1350049) to `score.pt`; every run loads these.
- [ ] **N:** `N = floor(250 h / (3·t_mlp + 3·t_gru + 3·t_ppo(N)))` solved with P-gpu's transitions equal to
  `N · 4096`, plus scoring time, rounded down to a multiple of 1000, capped at 320000. Every measured time
  is multiplied by **1.15** first: the probe times an almost untrained policy, and the imagination cost
  (clearance search) depends on where the policy flies. N is fixed here for all 9 runs and is not changed
  during T16; if T16's budget tracking shows the cap would be exceeded, stop and ask (the options then are
  the user's: more hours, or one lower common N applied to every arm's curves by truncation). Record N and the
  arithmetic in `part2-results.md` §T14. If N < 20000, stop and ask the user (K1's 20-save selection grid
  would be thinner than one save per 1000).
- [ ] **Concurrency and finish date (rev 3, the user's change).** Before N is fixed:
  1. Find `C` = how many A100 jobs the account can run at the same time on `c12m85-a100-1`: read the limits
     (`sacctmgr show assoc where user=$USER account=rob_gy_6323-2026fa format=account,partition,qos,grptres,maxjobs,maxsubmitjobs,maxtres`,
     `sacctmgr show qos format=name,maxtrespu,maxjobspu,maxsubmitpu,grptres`,
     `scontrol show partition c12m85-a100-1`), then confirm the number against what the queue actually does
     when the timing probe and the pool build are submitted together. If the limits do not give a number, ask
     the course staff or the user; do not assume 9.
  2. Wall time of T16: `wall_h = 1.25 · max(longest single run, G(N) / min(C, 9))`, where `G(N)` is the total
     GPU-hours of the 9 runs at N (with the 1.15 margin above) and 1.25 covers queue wait and resubmits (the
     1.25 is Claude's choice). Reference points: 250 GPU-h is about 10.4 days on one A100 and about 28 h when
     all 9 run at once.
  3. Deadline: T16 must end by the end of **2026-12-15**, which leaves 12-16 and 12-17 for T17 (selection,
     final test flights) and T18 before the report on 12-18. T16 starts when T15's launch gate has passed;
     use the real date reached, not a planned one.
  4. If `T16 start + wall_h` is later than 12-15, lower N **now**: N = the largest multiple of 1000 that
     satisfies both the 250 GPU-h cap and the 12-15 deadline, one common N for all 9 runs (E11's rule). The
     N < 20000 stop-and-ask above still applies. N is not lowered during T16.
  5. Record `C`, the commands' output, `G(N)`, `wall_h`, the projected finish date and the batch layout
     (how many jobs are submitted together in T16) in `part2-results.md` §T14, and report them to the user
     with the batch-1 results.
- [ ] Commit.

### T15: Smokes 1–4 and the launch gate (Claude; job batch 2 — user confirms)

- [ ] Smoke 1: S-mlp seed 0, 3000 iterations on the A100. Pass: saves at 0/1000/2000/3000 each with
  `score.json`; snapshots every 100 to 2000; every logged loss finite; 100-round timing, GPU utilisation and
  peak memory recorded.
- [ ] Smoke 2: the iteration-3000 actor flies course 1350000 in PyBullet through `fly_bullet(actor_policy_fn(…))`;
  its gp equals `flight_gp` recomputed from the trajectory (1e-9) and the outcome label matches.
- [ ] Smoke 3: kill the job after the iteration-1000 save, resubmit, confirm it resumes at the recorded
  iteration and reaches 3000; `log.jsonl` has no gap or duplicate iteration.
- [ ] Smoke 4: S-gru, as smoke 1.
- [ ] **Launch gate:** smoke 1's last checkpoint flown on all 50 C courses in PyBullet and in the GPU sim:
  `|mean gp_bullet − mean gp_gpusim| ≤ 0.05`. Fail → stop and report; no runs.
- [ ] **Presentation result, 2026-12-11 (rev 3, the user's change).** Smoke 1 (S-mlp, seed 0, 3000
  iterations) and its PyBullet launch-gate flight on the 50 C courses are what the presentation shows from
  Part 2, labelled "smoke test (S-mlp, 3000 iterations)", not as a result of the 9 runs and not as evidence
  for or against any §6 prediction. This is probably the only Part 2 result that can exist by 12-11. Keep for
  it: smoke 1's `score.json` curve and timing, and the launch gate's per-course gp, outcome labels and
  PyBullet trajectories, copied to local `runs/phase12r/smoke1/`. If smoke 1 or the launch gate has not
  finished by 12-10, tell the user that day.
- [ ] Each smoke fix is committed immediately. Results recorded in `part2-results.md` §T15.

### T16: The 9 runs (Claude; job batches 3+ — user confirms each batch)

- [ ] Batches: (a) S-mlp s0–s2, (b) S-gru s0–s2, (c) P-gpu s0–s2, all with the common N. Batches are
  submitted together where T14's `C` allows it and the user confirms (T14's batch layout). Each job resubmits
  itself from `resume.pt` until N. Track GPU-hours after each batch against the 250 h cap; if the projection
  exceeds it, stop and ask.
- [ ] After each batch: check `log.jsonl` for non-finite values, confirm save count `N/1000 + 1`, copy
  `score.json`, `wm_heldout.json`, `meta.json`, actor checkpoints, all `snap-*` actors and all P-gpu `ckpt-*`
  directories (not `resume.pt`, not `resume_state.pt`) to local `runs/phase12r/`.
- [ ] A crashed or diverged run is reported as such; it is not rerun with a different seed.

### T17: Selection and final test (Claude)

- [ ] `scripts/p12r/select_part2.py` (Delegate-able helper; Claude reviews): per S run, PyBullet flights on C
  for saves at stride `ceil(saves/20)` plus the final save; picks best-on-C (ties → earliest) and
  median-of-last-3-excluding-final (by C gp). The selector is written in `select_part2.py` itself:
  `best_on_c(rows) -> label` = highest mean gp, ties → lowest iteration (`phase13_select.select_checkpoint`
  cannot be reused: it only accepts `ckpt-tNNN` / `ckpt-final` labels and needs `wall_seconds`). Only
  `phase13_select.course_se` is reused.
  Tests: `test_stride_literal` (`saves=321 → stride 17`), `test_median_of_last3_excludes_final`,
  `test_best_on_c_tie_takes_earliest` (labels `ckpt-003000` and `ckpt-012000` both 0.8 → `ckpt-003000`).
- [ ] Prediction 3 curves from `score.json` (GPU sim, C): crossing = first save ≥ 0.90 whose next save is also
  ≥ 0.90; never → budget + 1 save; ties reported; report-only 0.95 (D1).
- [ ] **Final test, once:** PyBullet flights on 1430000–1430149 of, per S run: final, best-on-C,
  median-of-last-3; per P-gpu run: final; P-sim finals `runs/phase12/train/psim-s{0,1,2}` on the same span.
  Only after all of these: GPU-sim flights of the finals on the same span (prediction 5).
- [ ] `scripts/p12r/final_part2.py` scores predictions 2–5 exactly as spec §6 states them and prints the table;
  if any final has `|PyBullet − GPU-sim| > 0.05`, prediction 3 is rescored on PyBullet saves.
- [ ] **Only if that fallback fires** (it needs flights the steps above do not make): fly on C in PyBullet,
  for every S and P-gpu run, every snapshot and save from the start up to that run's GPU-sim crossing plus 2
  saves (all saves if it never crossed), on `n2c48m24` through `fly_cpu.sbatch`; then recompute prediction 3's
  crossings from these PyBullet curves with the same rule. Report both versions. These are C flights only;
  the final-test span is not flown again.

### T18: Results, gates, merge, handoff (Claude)

- [ ] `part2-results.md`: method-vs-paper table (every row of spec §3.1 with its realised value, E1–E14
  disclosed), N and the budget arithmetic, every §5 metric (gp, success and collision rate, sim transitions,
  `wall_s`, imagined transitions, the 7-step WM error from `wm_heldout.json`), the four predictions with their numbers, takeovers, 4–5 figures at most.
- [ ] Full gates: suite, ruff, `tools/port-guard.py`, env golden, Part 1 gpusim gates re-run (fp32 + fp64).
- [ ] Merge to local `main`, push to `yikai` only, update handoff docs and the phase memory; delete
  `.claude/continuation.md`, `.claude/upstream-semantics.md`, `.claude/upstream-condensed.md`.
