# Phase 12r Part 2 — results

## T3: `c` check, yaw-target closed form, `force_quat` restore error

Run 2026-12-05 with `scripts/p12r/c_check.py` (local 4090, fp32). Pool = `build_pool(range(600000, 600064))`,
4096 envs × 200 steps = 819,200 transitions per policy. Raw numbers: `runs/phase12r/t3/c_check.json`.
The P-sim transitions are saved for T6 probe C in `runs/phase12r/t3/transitions-psim.pt`.

For each transition the oracle prediction (the true `dv_b`, `dw_b`, `d_int_yaw`, `d_drpy` read from the stored
next state) is integrated by `rep.apply_prediction` with each `c`. The next state of a finished row is read
just before the simulator resets it. "No collision" leaves out the steps that ended in a collision, where the
simulator stops the drone part-way through the step.

| Policy | Collisions / successes | `c` | Position RMS (m), all | Position RMS (m), no collision | Orientation RMS (rad), all | Orientation RMS (rad), no collision |
|---|---|---|---|---|---|---|
| uniform random | 5,369 / 0 | 25/48 | 0.00576 | 0.00436 | 0.0693 | 0.0684 |
| | | 1/2 | 0.00616 | 0.00488 | 0.0708 | 0.0699 |
| | | 1 | 0.02016 | 0.01984 | 0.1578 | 0.1576 |
| psim-s0 final | 565 / 3,697 | 25/48 | 0.00299 | 0.00270 | 0.0526 | 0.0525 |
| | | 1/2 | 0.00329 | 0.00302 | 0.0538 | 0.0537 |
| | | 1 | 0.01070 | 0.01063 | 0.0936 | 0.0936 |

- **Criterion (position): met.** `c = 25/48` has the lowest position RMS of the three for both policies, and it
  is below the 0.01 m nominal (0.0058 m at worst).
- **Orientation (report-only): above the nominal.** Even with the true deltas, the one-step orientation error is
  0.053 rad (P-sim) and 0.068 rad (random), against the 0.02 nominal. `c = 25/48` is still the best of the three.
  A single `c` on the body rate does not reproduce the attitude change over six control steps, so the
  world-model orientation loss has a floor that a perfect delta predictor cannot remove.
- **Yaw-target closed form: fails the 1e-6 bound as written, passes 5e-6.** Max abs error on non-colliding steps
  is 2.86e-6 (random) and 1.43e-6 (P-sim). These are 12 and 6 fp32 rounding units at |yaw| near π
  (one unit = 2.4e-7), from six fp32 additions; a wrong step count would give an error near 1e-2. This is the
  same fp32 erratum as the T2 unit test (tolerance 5e-6 there).
- **Restore error (report-only): negligible.** Stepping once from the true state with `force_quat := quat`
  differs from the true step by 5.6e-5 m / 3.0e-4 rad RMS (random) and 2.7e-5 m / 1.7e-4 rad RMS (P-sim),
  against the 0.01 m / 0.02 rad nominals. `force_quat` differed from `quat` on 99% of the pre-step states, so
  the comparison did exercise the substitution. Rows that collided in either step are left out
  (813,831 and 818,635 rows compared).

## T6: clearance and lidar gradient probe, `soft_clearance`, `lidar_ranges_grad`

Run 2026-12-05 with `scripts/p12r/clearance_grad_probe.py` (local 4090). 4096 poses drawn from the 115,788
random-policy poses of T3 within 0.5 m of an obstacle (clearance 0.0016 m to 0.5 m, median 0.37 m), plus 64 poses
at the exact identity attitude. Gradients are compared with central finite differences (h = 1e-4 m, float64) in
the 3 position directions. Raw numbers: `runs/phase12r/t6/probe.json`.

**Probe A (clearance): both candidates pass; the envelope gradient is used.**

| Candidate | Poses under 5 % relative error | 95th-percentile relative error | Value difference from `clearance` | Forward + backward (s) | Forward time / `clearance` |
|---|---|---|---|---|---|
| autograd through the eager search | 100 % | 1.0e-8 | — | 0.52 | — |
| envelope gradient (`soft_clearance`) | 100 % | 1.0e-8 | 0 (fp64 and fp32) | 0.023 | 1.18 (0.91 on the first run) |

`soft_clearance` is about 25 times faster than autograd through the search, so it is the one taken. Its forward
time is within timing noise of `clearance` (criterion: at most 2×).

**Probe B (lidar): the gradient is accurate, but not finite at the identity attitude; `lidar_ranges_grad` added.**
On the 802 poses whose shortest ray is under 0.3 m, autograd of `lidar_ranges(...).amin(-1)` is within 5 % of
the finite difference on 99.9 % of poses, so the lidar is not detached. At the identity attitude every
`lidar_ranges` gradient is NaN (320 of 448 entries per dtype, fp64 and fp32, for both `amin` and `sum`): ray
direction components are exactly 0 there and the slab test divides by them. `geometry.lidar_ranges_grad` has
the same values (difference 0 on the probe poses) with the division guarded; its gradients are finite on all
identity poses and pass the same 99.9 % accuracy check. `lidar_ranges` is not edited. **T7 uses
`lidar_ranges_grad` wherever the plan says `lidar_ranges`.** `soft_clearance` gradients are finite on all
identity poses, with and without the contact shrink.

**Probe C (report-only): `s = 0.01` is kept.** 819,200 P-sim transitions, 565 collided.

| `s` | Mean `p_coll`, collided steps | Mean `p_coll`, other steps | Brier score |
|---|---|---|---|
| 0.005 | 0.785 | 7.9e-6 | 4.1e-5 |
| 0.01 | 0.674 | 7.7e-5 | 8.6e-5 |
| 0.02 | 0.594 | 4.3e-4 | 1.7e-4 |

A smaller `s` is better calibrated but gives a narrower gradient band; the plan's `s = 0.01` is not changed.

**Checks.** `scripts/p12r/diag/clearance_golden.py compare` passes bit-identical on CUDA in float64 and float32
(Part 1 goldens in `runs/phase12r/a13`). `test_clearance_golden_unchanged` pins the sha256 of the source of the
seven Part 1 geometry functions; this is how "golden file bytes" in the plan was read. 9/9 mutants killed
(`scripts/p12r/p2t6_mutants.sh`).

**Additions beyond the plan's test list.**
- `test_lidar_ranges_grad_matches_lidar_ranges` and `test_lidar_ranges_grad_matches_finite_differences`.
- `test_soft_clearance_plane_grad_fp32_near_level`: the floor term of `soft_clearance` takes its gradient from
  `|(a_x, a_y)|` instead of `sqrt(1 - a_z^2)`. In float32, `1 - a_z^2` rounds to 0 within about 3e-4 rad of
  level and the second form then loses the radius part of the gradient (5e-6 instead of -0.12 at a 2e-4 rad
  tilt). A mutant that removed this guard survived the first test list; this test kills it.

## T7: imagined environment (`dreamnav/supermimic/imagine.py`)

**Result.** `tests/test_sm_imagine.py`: 17 passed. 27/27 mutants killed (`scripts/p12r/p2t7_mutants.sh`: the
plan's 16 plus 11 added). The file was written by the local Qwen delegate from a literal block
(`scripts/p12r/p2t7_block.md`) and is byte-identical to Claude's trial implementation; no takeover.

**Deviations from the plan.**
- `lidar_ranges_grad` is used where the plan says `lidar_ranges` (T6 outcome).
- The constant-velocity test starts at x = -1.7, so the lookahead subgoal is clamped at the waypoint. From the
  plan's start the subgoal does not change over the step and the test could not fail.
- The layout pool is moved to the dynamics' device in `__init__`.
- The GRU burn-in runs under `no_grad`.

**Asserts added inside the plan's 17 tests.**
- The dynamics receives the raw (unclipped) action.
- The reward formula is checked at the floor, including the clearance term.
- `tracker_leg` is checked after a goal advance.
- `lidar_grad=False` gives ranges with no gradient.
- Burn-in with a partly padded history.
- Gradients are finite at exactly level attitude (a `SlideDyn` test double).

**A100 concurrency check (asked for early, 2026-12-05): not run.** No interactive session was running on Cloud
Bursting and the Open OnDemand web shell ended the connection at once ("Your connection to the remote server
has been terminated"). Reading the limits needs a terminal, and starting a Jupyter session submits a CPU job,
which the "submit no jobs" condition excludes. Waiting for the user's choice.

## T8: world-model learner (`dreamnav/supermimic/wm_learner.py`)

**Result.** `tests/test_sm_wm_learner.py`: 9 passed. 18/18 mutants killed (`scripts/p12r/p2t8_mutants.sh`: the
plan's 7 plus 11 added), run on Claude's trial implementation; the Qwen delegate's file is byte-identical to it,
so the result carries over. No takeover.

**Deviations from the plan.**
- A 9th test, `test_wm_update_passes_max_norm_one`, spies on the `optimize_step` call. The plan asks for it if the
  "`max_norm` omitted" mutant survives; it would, because `optimize_step` defaults to 1.0 (the mutant changes
  no behaviour).
- `test_wm_rollout_grad_reaches_step0_through_step6` also checks the gradient of the step-7 yaw integral. The
  plan's position check does not kill "detach `rep` between steps": the gradient still reaches step 0 through
  `aux`.
- `test_wm_loss_value_literal` runs in float64 (in float32 the 0.01 offset is not exact to 1e-5) and adds a
  `drpy` case (3/16) and the four group weights (1e4, 2500, 1, 1e4).
- `update` returns Python floats; the learner moves the dynamics to `device`; `loss` returns its per-group
  errors keyed by group name.

## T9: policy learner (`dreamnav/supermimic/policy_learner.py`)

**Result.** `tests/test_sm_policy_learner.py`: 17 passed. 35/35 mutants killed (`scripts/p12r/p2t9_mutants.sh`: the
plan's 11, with "critic fit before the actor step" in two variants, plus 23 added). The Qwen delegate's file is
byte-identical to Claude's trial implementation. No takeover.

**Deviations from the plan.**
- Five added tests: `test_gae_defaults_are_099_095`; `test_return_discount_literal_three_steps` (the two-step
  literal does not separate `gamma ** t` from other discount errors); `test_bootstrap_is_per_env` (kills a dropped
  `squeeze(-1)`, which broadcasts value `[B, 1]` against survival `[B]` and leaves every other return test
  unchanged because the fake environments are identical); `test_critic_targets_literal_values_not_clamped`
  (values 0 and 1000 give a target of 49.5; clamping the values inside GAE gives 27.72);
  `test_optimizer_betas_and_lr`.
- Without the `unsqueeze(-1)`, `gae_returns` raises (the row assignment cannot broadcast `[B, B]` into `[B, 1]`)
  instead of returning `[2, 2, 2]` as the plan's known-bad note says. The mutant is still killed.
- `update` returns Python floats. The learner moves the actor and the critic to `device`. The critic permutation
  comes from a CPU `torch.Generator` seeded with `seed`; the indices are moved to the data's device.
- `compile=True` wraps the actor and the critic modules in `torch.compile`; the plan does not say what to wrap.
  T13 validates it.
- The mutant script runs only the named test for each mutant: `pytest.sh` prints the last 15 lines, and a mutant
  that turns 15 tests red pushed its named `FAILED` line out of view (first run reported a false survivor).
- After the delegation, eight unused unpacked names were removed from the test file (ruff RUF059) and
  `scripts/p12r/p2t9.sha` was refreshed; tests and mutants were re-run on the final file.

## T10: ratio, return sampler, sim reset hook (`ratio.py`, `reset_sampler.py`, `gpusim/sim.py`)

**Result.** `tests/test_sm_ratio.py` 6, `tests/test_sm_reset_sampler.py` 19, `tests/test_sm_sim_hook.py` 5: 30 passed.
32/32 mutants killed (`scripts/p12r/p2t10_mutants.sh`: the plan's 9 plus 23 added). The Qwen delegate's two new
files and its `sim.py` edit (+12/-1) are byte-identical to Claude's trial implementation. No takeover.
`test_sim_identical_without_sampler` compares a 300-step, 8-env rollout with `tests/golden/sm_sim_hook.pt`
(0.9 MB), recorded at 4a8eb50 before the sim edit: with no sampler attached the simulator is bit-identical.

**Deviations from the plan.**
- 30 tests against the plan's 15. The added ones cover the Ratio state round trip and a first call at a non-zero
  step, the arc helpers (`leg_lengths`, `point_at_arc`, `route_bin`), the initial state, the memory rule, the
  one-sample-per-(env, episode, bin) rule, the flag mapping in `record`, the draw (route match, probabilities and
  seed, route-end clamp) and the sampler state round trip.
- The plan's test "`tracker_leg == 1` after a done step" cannot kill the mutant that leaves `tracker_leg` at -1:
  inside `step()` the `_policy` call sets the leg again. `test_reset_rows_override_fields` calls `reset_rows`
  directly and kills it.
- The sampler's `value`, `count`, `effort`, `probs` and `ring_reward` are float64 (upstream float32), so the
  plan's 1e-9 literals hold.
- `record()` clamps the bin to `[0, n_bins - 1]`.
- `draw()` ignores `mask` and draws all N rows; the multinomial runs on the CPU with a CPU generator and the
  result is moved to the device. T13 checks the cost.
- `Ratio` omits upstream's `ratio == 0` and `ratio < 0` branches (the plan's interface; unused at 0.4).

**Finding.** A draw past the end of a route is clamped to `route_len - 1e-3` (the plan's clamp). For a 6 m route
half of the last bin is past the end, so those draws all start 1 mm from the final goal and succeed at once.
Every such start gives the sampler a success sample for the last bin. Not changed here; flagged for the T11
runner and the T13 smoke.

**Pre-registered follow-up (2026-12-06, spec A15, before any smoke number).** The problem is wider than the clamp:
the goal radius is 0.3 m, so every start within 0.3 m of the final goal succeeds on step 1 (6 m route: draws from
5.7 m on, about 7/8 of the last bin), and a start within 0.3 m of the end of leg 0 or 1 collects the +5 bonus on
step 1. Smoke 1 reports two shares of sampler-started episodes: success on step 1, and a goal bonus on step 1. If
either exceeds 2 %, starts are redrawn so that none lies within the goal radius of its leg's goal or past the
route's end; decided before T16, applied to all arms. `reset_sampler.py` is unchanged until then.

**Step-1 counters (2026-12-06).** `Runner.stats` and every `log.jsonl` line now carry `sampler_starts`,
`step1_successes` and `step1_bonuses`; the two A15 shares are the last two divided by the first. A row counts as
a sampler start on the step after its episode ended (the first episodes, from the course start, do not count);
the flag is saved in `resume.pt`. Tests: `test_step1_shares_counted`, `test_resume_restores_fresh`. Qwen made the
five edits (run 20261205T234239-a39b, diff equal to the block); 5/5 mutants killed, the fifth (flag not restored
on resume) only after `test_resume_restores_fresh` was added. P-gpu does not log the counters: smoke 1 is S-mlp.

**Final-checkpoint fix (2026-12-06, user approved).** The runner saves and scores the last iteration (`ckpt-<N-1>`)
as well as every 1000th; `train.sbatch` and the timing probe count that save. Smoke 1's save list is therefore
0/1000/2000/2999, not the plan's 0/1000/2000/3000 (deviation, repeated in T15). `test_resume_bit_identical` now
expects exactly one difference, `heldout_gen`: its 17-iteration run scores its own last iteration and draws one
held-out batch the 30-iteration run never draws. That generator feeds only the diagnostic held-out batch; the
same-N resume (`test_resume_from_periodic_save`) stays bit-identical in every field.

**Equivalent T12 mutants re-checked (2026-12-06).** (1) `actor.eval()` -> `actor.train()`: `MultiEncoderAE.forward`
calls only `EmpiricalNormalization.forward`, which reads the buffers and never branches on the mode; the MLPs are
Linear/LayerNorm/GELU. Equivalent. (2) `_last_episode_starts` not restored: SB3's GAE reads
`episode_starts[step + 1]` and the `dones` argument only, and `ppo.py` never reads `episode_starts`, so row 0 of
a rollout is unused. Equivalent.

**Sim-hook tests on another machine (2026-12-06).** Cluster test job 59484 (CPU partition `n2c48m24`, commit
98a8d51): 2 failed / 156 passed, both in `tests/test_sm_sim_hook.py`, both bit-exact compares.
- `test_sim_reset_uses_sampler` compared a batch-of-1 recomputation of the subgoal with the sim's batched value
  by `torch.equal`; the difference seen was 6.6e-20. Now `allclose(atol=1e-6)` (abeed97).
- `test_sim_identical_without_sampler` compares a 300-step rollout with a golden recorded on the 4090 box
  (`tests/golden/sm_sim_hook.pt`; fingerprint = CPU model and torch version in `sm_sim_hook.platform`). The
  diagnosis "rounding differs between CPUs" is **inferred, not yet measured**: `scripts/p12r/golden_drift.py`
  prints the first differing step, the size there and the growth, and has not yet run on the cluster. Rounding
  drift must start near 1e-16 (fp64 state) and grow gradually; a larger first difference or a one-step jump is a
  bug. Local self-check of the script: 0 difference unnudged; a start moved by 1 / 1000 fp64 ulps gives reward
  differences of 2.2e-15 / 2.2e-12 that do not grow over 300 steps, and identical fp32 observations.
- The compare is not skipped on another machine (abeed97 skipped it; replaced on the user's review): on the
  recording fingerprint it stays bit-exact over all 300 steps and the end state; on any other fingerprint the
  first 20 steps are compared, flags equal and `obs` / `policy_obs` / `reward` within 1e-5. Validation: a start
  moved by 1e-13 m passes, a start moved by 1e-4 m fails, a flipped episode-end flag fails; mutants killed 4 of 4
  (skip instead of compare; tolerance 1.0; flags not compared; tolerance 1e-3). The first mutant survived the
  first version of the test (a skip inside the wrapped call was reported as skipped) and the test was tightened.
- **Limit of the 20-step window:** the golden rollout's first episode end is at step 100, so on another machine
  the window covers the first reset and the step path, not an in-rollout reset; the hook's reset path is covered
  there only by `test_sim_reset_uses_sampler` and `test_reset_rows_override_fields`. Whether the window can
  reach past step 107 at 1e-5 is decided from the cluster drift numbers.
- **Cluster drift numbers (job 59608, 2026-12-06, Intel Xeon 2.80 GHz vs the Ryzen 9 9900X golden, same torch).**
  Verdict: rounding, not a bug, with one correction to the rule above.
  - `obs` / `policy_obs`: bit-identical for steps 0-10; first difference at step 11 is one fp32 ulp (2.9e-11 on
    3.8e-4, 1 of 352 values). It then grows about 4x per step with no jump from zero to large (largest one-step
    factor x32 at 4.7e-10): above 1e-6 at step 18, 1e-5 at step 21, 1e-3 at step 24, order 1 by step 50. The
    rollout uses random actions, so the drone tumbles and small differences are amplified; the local nudge
    self-check moved only the position, which the dynamics do not amplify, so it said nothing about this growth.
  - `reward` differs at step 0 by 5.96e-7, far above the "near 1e-16" the rule above expected. **The rule was
    wrong on this point:** the progress term uses `distance_after` computed in fp32 (`sim.py:215`, square and sum
    of 3 fp32 values) and weight 5.0, so one fp32 ulp of a distance in [1, 2) m is 5 x 2^-23 = 5.96e-7 and in
    [2, 4) m is 1.19e-6, exactly the two sizes seen; they do not grow over the first 20 steps. The term was found
    by reading the code; the fp32 sum rounding differently on the two CPUs is the inferred cause, not measured.
    `distance_after` does not feed the fp64 state except through the `reached` test at the goal radius.
  - First differing episode end: step 92 (golden's first end is step 100).
  - **Window decision:** it cannot reach past step 107. The difference passes 1e-5 at step 21 and is 5.7e-6 at
    step 20, so the 20-step window at 1e-5 is kept and its margin on this CPU is small (under 2x at step 20); a
    third CPU type could fail it. The in-rollout reset stays covered on another machine only by the two reset
    tests named above.
- Test re-run on the cluster (job 59598, commit 3684d1d): 163 passed, 0 failed, 1 skipped (the CUDA-only
  compile-tolerance test, on a CPU job).

## T11: runner, checkpoints, resume, in-job scoring (`dreamnav/supermimic/runner.py`)

**Result.** `tests/test_sm_runner.py`: 18 passed. 25/26 mutants killed (`scripts/p12r/p2t11_mutants.sh`: the
plan's 13 plus 13 added); the 26th, `self.ratio(it)` -> `self.ratio(it + 1)`, is equivalent: `Ratio` only uses
the difference between the steps of successive calls, so a constant offset gives the same round counts. The Qwen
delegate's `runner.py` (353 lines) is byte-identical to Claude's trial implementation. No takeover.

**Deviations from the plan (runner).**
- `Runner(cfg, pool, score_pool, env_config=None)` and `Runner.resume(out, max_iterations, pool, score_pool,
  env_config)` take extra optional arguments: a resume must not rebuild the 20k layouts, and the tests pass
  `EnvConfig(scenario="challenge", max_steps=12)` to force episode ends.
- The CLI adds `--wall-limit` (seconds; T14 needs it), `--n-envs`, `--device` and `--compile`.
- A log line also carries `rounds`, `reward_mean` and `episodes` / `successes` / `collisions` / `timeouts`.
  These counters, `wm_log` and `pol_log` are saved in `resume.pt`.
- `resume.pt` is loaded with `map_location="cpu"` and `weights_only=True`.
- On CUDA the runner synchronises before it reads the training clock.
- Scoring is skipped when `score_pool` is `None`. `save(it=None)` saves under the last finished iteration.

**Deviations from the plan (tests).**
- 18 tests: `test_heldout_does_not_change_training` is added.
- `test_resume_from_periodic_save` runs the second runner to iteration 31, not 25, so the truncation of
  `log.jsonl` is exercised (line 30 is cut).
- `test_replay_row` forces the done by a success 1 mm before the last goal and asserts that at least 6 of the 8
  rows moved: a draw past the route end lands back at the goal (the T10 clamp finding).
- The resume tests use widths `(16, 16, 16)` and `two_route_pool`, and compare the sampler, ratio, replay, sim,
  optimisers and generators.
- The score-vs-fly test uses `two_route_pool`, `max_steps` 40, after 16 training iterations.

**Not yet verified.** Runner resume on CUDA (device of the generator and optimiser state): checked in the T13 /
T14 smoke.

## T12: actor policy function, P-gpu arm (`actor_policy.py`, `ppo_gpu.py`)

**Result.** `tests/test_sm_actor_policy.py`: 4 passed; `tests/test_sm_ppo_gpu.py`: 10 passed. 24/24 mutants
killed (`scripts/p12r/p2t12_mutants.sh`: the plan's 6 plus 18 added). Two more mutants were written and then
dropped as equivalent:
- `actor.eval()` -> `actor.train()` in `actor_policy_fn`: `MultiEncoderAE.forward` never calls
  `EmpiricalNormalization.update`, and the actor has no dropout or batch norm, so the mode cannot change the
  output.
- `_last_episode_starts` not restored on resume (set to all ones): SB3's `RolloutBuffer` GAE reads only
  `episode_starts[step + 1]`, so the first row of a rollout never reaches the returns. The restore stays in the
  code, as the plan asks.

The first mutant run left two further survivors; both were weak tests and were fixed before the delegation:
the goal test now compares the policy with the module and checks that a zero goal and a shifted slice give a
different action, and the parent-parity test adds one step that is flagged both terminated and truncated
(the sim itself never produces one, so the copied `TimeLimit.truncated` line was not exercised).

The Qwen delegate's `actor_policy.py` (27 lines) and `ppo_gpu.py` (183 lines) are byte-identical to Claude's
trial implementation. No takeover.

**Deviations from the plan (code).**
- `train_ppo_gpu(..., env_config=None)`: the tests pass a short `max_steps` to force episode ends.
- `ppo_gpu.py` has a CLI `main` (`--save-at` takes a comma-separated list) for T14 / T16.
- `resume_state.pt` also holds the numpy and CUDA RNG states: SB3 draws its minibatch permutation from numpy.
- Scoring reuses `runner.score_actor` through `ppo_actor(ppo, norm)`, which applies `ppo_policy_fn`'s
  normalisation and clamps the action to [-1, 1] as `predict` does. The RNG state is taken before scoring and
  set back after it, so scoring does not change training.
- Resume starts only from the latest `ckpt-*`. P-gpu has no wall-limit save: a killed job loses the work since
  the last S save.

**Deviations from the plan (tests).**
- 14 tests instead of 7. Added: the goal is `obs[41:44]`; the policy does not change the normaliser; saves
  happen only at scheduled boundaries; the hyperparameters; the score matches `ppo_policy_fn`; a resumed run is
  bit-identical to an uninterrupted one; a resume without a checkpoint starts fresh.
- The parent-parity test stubs `sampler.draw` to return `None` (no start override) instead of the course start.
- The bit-identical resume test uses `max_steps` 10, so a rollout of 24 steps ends mid-episode.

## T13: compile-vs-eager tolerance, bf16 GRU, resume on CUDA (`scripts/p12r/compile_tolerance.py`, `cuda_checks.py`)

Local RTX 4090, full widths, 4096 envs, 64 collection iterations, 20 fixed WM batches and 20 fixed policy start
batches, same weights, no optimiser step. Worst case over the batches (tolerance: rel loss ≤ 1e-3, cosine ≥ 0.999,
rel grad-norm ≤ 1e-2). Files: `compile-tolerance-4090.json`, `compile-tolerance-4090-with-actor.json`,
`cuda-checks-4090.json`.

| arm | loss | n | rel loss | grad cosine | rel grad-norm | result |
|---|---|---|---|---|---|---|
| S-mlp | WM (rollout + loss compiled) | 20 | 4.8e-5 | 1.000000 | 1.1e-4 | pass |
| S-mlp | critic (critic compiled) | 400 | 9.6e-8 | 1.000000 | 1.7e-8 | pass |
| S-mlp | actor, **actor compiled** | 20 | 3.0e-5 | **0.726** | **0.199** | **fail** |
| S-gru | WM (rollout + loss compiled) | 20 | 1.3e-4 | 1.000000 | 2.3e-4 | pass |
| S-gru | critic (critic compiled) | 400 | 6.3e-8 | 1.000000 | 9.8e-9 | pass |
| S-gru | actor, **actor compiled** | 20 | 8.5e-5 | **0.901** | **0.109** | **fail** |

**Finding 1: the compiled actor fails; the actor runs eager in all 9 runs.** Diagnosis on S-mlp: eager against
eager is exactly reproducible (all differences 0); compiling only the critic leaves the actor loss and gradient
exactly equal; compiling only the actor gives the failing row. So the mismatch comes from the compiled actor
module, and the loss agrees while the gradient through the imagined rollout does not. By the plan's rule
`PolicyLearner(compile=True)` now compiles the critic only (`self.act = self.actor`); the world model's
`rollout` / `loss` and the critic stay compiled. With that configuration every row passes (the actor rows are
then exactly 0 difference). The cause inside the compiled actor was not investigated further.

**Finding 2: S-gru crashed on CUDA.** `PolicyLearner.update` put the dynamics in eval mode, and cuDNN refuses an
RNN backward in eval mode (`cudnn RNN backward can only be called in training mode`), so the S-gru actor step
could not run on a GPU at all; the CPU tests could not see it. Fix: the `nn.RNNBase` submodules of the dynamics
are put back in training mode after `dynamics.eval()` (the GRU has no dropout, so the maths is the same; the
normalisers stay in eval). Test: `test_gru_policy_update_backward_on_cuda` (skipped without CUDA; failed before
the fix).

**bf16 GRU.** `GruDynamics` forward + backward on CUDA under its bf16 autocast, B = 2048, 3 chained steps: loss
and all gradients finite, every parameter has a gradient. No fp32 fallback; T5's block is unchanged. The hidden
state comes back as `float16`.

**Resume on CUDA.** For S-mlp and S-gru (widths 16, `two_route_pool`): 17 iterations, resume, run to 30. The
resumed state equals the saved one, the optimiser state is on CUDA, the held-out generator is a CUDA generator,
and the end state is bit-identical to an uninterrupted 30-iteration run. Closes T11's open item.

**Sampler draw cost (T10's open item).** At 4096 envs `ReturnSampler.draw` (CPU multinomial) takes 2.4 ms, 1.5 %
of one collection iteration (153 ms). Left as is.

**Deviations from the plan.**
- The script does not build the learners with `compile=True`; it compiles the same callables itself and swaps
  them in, so both modes share one set of weights. `--only` picks what is compiled (default: the production set).
- `optimize_step` is replaced by a recorder (backward, no clipping, no step) so the learners' own `update` code
  path is the one measured.
- 4 tests instead of 1: the CPU tiny test, a known-bad test of `compare`, the CUDA GRU test, and
  `test_policy_learner_compiles_the_critic_only`.
- Not done here: the A100 repeat (T14's probe job).

## T14 (local part): job scripts, timing probe, concurrency and budget facts

Nothing in this section has run on the cluster yet. The A100 probe, N, `C` confirmed against the queue, `wall_h`
and the finish-date check are added here after job batch 1.

**Scripts.**
- `scripts/p12r/hpc/train.sbatch ARM SEED N OUT` (`ARM` = `mlp` | `gru` | `ppo`; 1 A100, 12 CPUs, 64 G). S arms run
  with `--compile` and `--resume` when `OUT/resume.pt` exists. `--wall-limit` is the job's time limit minus 30 min,
  read from `squeue -o %l`; a limit of 1 h or less is refused. An unfinished run that made progress resubmits
  itself with the same time limit, at most `P12R_MAX_RESUB` (default 8) times.
- `scripts/p12r/hpc/fly_cpu.sbatch <python args>` on `n2c48m24` (24 CPUs: its nodes have 24 CPUs and 23.5 GB, not 48; the first submission with 48 was refused).
- `scripts/p12r/hpc/probe.sbatch` (`--time 01:30:00`): builds the pools into `/scratch/$USER/p12r-pools`, then runs
  the probe and writes `/scratch/$USER/p12r/probe/probe.json`.
- `scripts/p12r/timing_probe.py` with `tests/test_sm_timing_probe.py` (7 tests; 8 planted mutants of the N
  arithmetic, timers and windows were all killed).

**Probe design.** 600 iterations = 240 rounds (ratio 0.4) per S arm at full size (4096 envs, full widths,
compiled). Iterations 0–99 are warm-up. Iterations 100–349 are timed per iteration with no inner timers; this
s/iteration is the number that feeds N. Iterations 350–599 (the last 100 rounds) are split per stage, with a CUDA
sync at each stage boundary. One scored save is timed at the end (`resume.pt` is already full-size because the
replay buffer is preallocated). P-gpu: 6 rollouts with a scored save after each; s/rollout excludes the first.
A1: the deciding ratio is the bare 19-in/10-out MLP under the `a1_precheck` protocol (written in the script's
docstring before any A100 run); the ratio through the full `Dynamics.forward` is reported only. The T13 scripts run
as subprocesses. A failed stage, a failed T13 script or a failed A1 makes the probe exit 1.

**N arithmetic (in `gpu_hours` / `solve_n`).** Per seed: `N·(t_mlp + t_gru) + ceil(N/24)·t_rollout +
ceil(N/1000)·(save_mlp + save_gru + save_ppo)`; times 3 seeds, times 1.15; N is the largest multiple of 1000 with
the total ≤ 250 GPU-h, capped at 320000.

**Tiny smoke (local 4090).** `--tiny`, all stages including T13 and A1: exit 0, 7 min.

**Full-size local preview (RTX 4090, `--skip t13`, 29 min; my addition, not in the plan; report-only — the A100
numbers decide N).** File: `/tmp/p12r-probe/full-4090.json` in WSL (not in the repo).

| | S-mlp | S-gru |
|---|---|---|
| s/iteration (feeds N) | 0.808 | 0.787 |
| collect, s/iteration | 0.194 | 0.194 |
| one round, s | 1.531 | 1.535 |
| – WM update | 0.138 | 0.145 |
| – imagination | 0.818 | 0.849 |
| – – lidar | 0.055 | 0.053 |
| – – clearance | 0.556 | 0.562 |
| – actor forward | 0.041 | 0.041 |
| – actor step (backward + optimiser) | 0.468 | 0.435 |
| – critic fit | 0.050 | 0.050 |
| scored save, s (of which scoring) | 71.9 (55.7) | 65.5 (61.9) |
| GPU utilisation, mean | 48 % | 41 % |
| peak memory reserved | 25.7 GB | 26.6 GB |

P-gpu: 10.5 s per rollout (98304 transitions), scored save 76.1 s, utilisation 37 %. A1: ratio 265 (bare MLP;
224 through the full forward) against the threshold 10 — pass. `resume.pt` is 716 MB.

Preview N on these 4090 times: **N = 116000** (249.9 GPU-h; N = 320000 would need 689 GPU-h). Per run with the
1.15 margin: S-mlp 32.6 h, S-gru 31.6 h, P-gpu 19.1 h. Reading:
- One iteration costs about 0.8 s, of which collection is 0.19 s and the round (every 2.5 iterations) the rest.
  The clearance search is 36 % of a round and the actor step 30 %.
- Scored saves are about 8–15 % of a run (about 70 s each, one per 1000 iterations).
- Peak memory is 25–27 GB, so the runs fit an A100 only if it is the 40 GB or 80 GB card (not checked which).
- Unless the A100 is about 2.8 times faster than the 4090 here, N will come out below the 320000 cap.

**Bug found and fixed after the preview.** The probe wrote its JSON inside each stage, before the `n` block was
attached, so `probe.json` never held the N arithmetic (the `PROBE n=` log line was right). The JSON is now
written once more at the end; test `test_main_writes_the_n_block_to_the_json` failed before the fix.

**A100 probe (job 59472, `c12m85-a100-1`, NVIDIA A100-SXM4-40GB, commit 98a8d51, 52 min 45 s, 2026-12-06).**
Measured with `--compile`, in which the actor runs **eager**: `PolicyLearner(compile=True)` sets
`self.act = self.actor` (spec K4, disclosed deviation; compile-vs-eager cosine 0.726 / 0.901), so these times are
the times of the configuration T16 runs.

| | S-mlp | S-gru | P-gpu |
|---|---|---|---|
| s/iteration (feeds N) | 1.2023 | 1.2776 | 15.16 s per rollout of 98304 transitions |
| collect, s/iteration | 0.2873 | 0.2847 | |
| round, s (wm / policy update) | 2.290 (0.138 / 2.140) | 2.482 (0.269 / 2.201) | |
| imagination, s (lidar / clearance) | 1.220 (0.070 / 0.795) | 1.282 (0.068 / 0.808) | |
| scored save, s (of which scoring) | 129.6 (92.8) | 99.3 (90.4) | 108.4 |
| GPU utilisation, mean | 33 % | 30 % | 24 % |
| peak memory reserved, GB of 39.5 | 25.7 | 26.6 | 26.6 (2.2 allocated; cache kept from the S arms) |

The A100 is 1.5-1.6x slower per iteration than the RTX 4090 preview (0.808 / 0.787) and its scored saves take
1.4-1.8x as long. A1 on the A100: bare-MLP ratio 418, whole-forward ratio 324, threshold 10: pass.

**N (recomputed locally with the current `n_saves`, which counts the final-iteration save; the cluster's `n`
block was written by 98a8d51 with the old count and gave the same N, 247.9 GPU-h).** Times x 1.15, cap 250 GPU-h:
**N = 75000**, 76 scored saves per run, G(N) = 248.2 GPU-h (N = 76000 needs 251.5; N = 320000 needs about 1058).
N >= 20000, so no stop. Per run with the margin: S-mlp 31.95 h, S-gru 33.02 h, P-gpu 17.77 h.

**Wall time and deadline.** `wall_h = 1.25 * max(33.02, 248.2 / min(C, 9))`: 41.3 h at C = 9 (the longest run
binds). For T16 to end by the end of 2026-12-15, a start on 12-08 leaves 192 h, which holds for every C >= 2
(C = 2: 155 h; C = 1: 310 h, which would miss). **C is still not confirmed against the queue**: batch 1 had only
one GPU job at a time (the probe ran beside one CPU job and the interactive session), so the queue has shown
nothing above 1. The limits read on 12-05 allow 9. If fewer than 2 GPU jobs run together in batch 2, N is lowered
before T16 under E11's rule. The longest run (33.02 h) is at the about 33 h that 9 concurrent jobs can each
request, so T16 relies on the self-resubmit, as noted below.

**T13 on the A100: half done.** `cuda_checks` exit 0: bf16 GRU step finite with gradients on every parameter;
resume on CUDA identical at load and at the end for both arms; sampler draw 4.2 ms = 1.7 % of a collect.
`compile_tolerance` **did not run to a result**: CUDA out of memory, because the probe's own process still held
27.1 GB of cached memory while its child process started (probe defect: the cache is not released before the
T13 stage). This is not a tolerance failure and gives no A100 compile-vs-eager number. Owed: `compile_tolerance.py`
alone on the A100 in job batch 2. The probe's exit code 1 comes only from this.

**Concurrency (checked 2026-12-05 from the limits; not yet confirmed against the queue).** Association
`rob_gy_6323-2026fa`, partition `c12m85-a100-1`: 200 nodes, each 1 A100 + 12 CPUs + 85 GB, exclusive, MaxTime
unlimited, no Slurm limit on concurrent jobs. All 9 runs can be submitted at once.

**Budget (checked 2026-12-05).** Association `GrpTRESMins`: `cpu=360000, gres/gpu=18000` (= 300 GPU-h; the GPU
limit binds). Used so far: 25 GPU-min. `AccountingStorageEnforce=associations,limits,qos,safe`: a job starts only
if its `--time` × GPUs fits the remaining budget together with the running jobs, so 9 concurrent runs can each
ask for at most about 33 h, and `--time` must always be passed (the partition has no default). Nodes are mostly
powered off (ResumeTimeout 600 s, SuspendTime 300 s). Not known: whether the 300 h is per user or shared with the
group.

**Open points for T15/T16.**
- The runner saves at `it % 1000 == 0` for `it < N`, which gives N/1000 checkpoints; plan T16 expects
  N/1000 + 1. Iterations after the last save produce no checkpoint (P-gpu's target in `train.sbatch` is its last
  save).
- With the preview times the longest run (32.6 h) is close to the 33 h that 9 concurrent jobs can each request,
  so T16 would rely on the self-resubmit.
- **Reproducibility (2026-12-06).** A run is bit-reproducible only on one node type: rounding differs between
  CPUs and GPUs (the sim-hook golden in T10; T13 measures the same for compile vs eager). `train.sbatch` therefore
  records the first job's partition in `OUT/partition.txt`, refuses a job for that `OUT` on any other partition
  (exit 2) and passes `--partition` on every self-resubmit; it also logs GPU and CPU model and prints a warning
  if they change inside the partition. Checked in isolation: first job records, same partition passes, another
  partition is refused, a missing `SLURM_JOB_PARTITION` stops the script. Not yet run on the cluster.
- **Part 1 fp32 gates on the A100 (owed before T16).** The fp32 equivalence gates (`scripts/p12r/gate.sh
  float32`, A11 thresholds) were run only on the RTX 4090. They are tolerance gates, so a pass is expected, but
  the nine runs depend on the A100. One fp32 gate run on `c12m85-a100-1` is added to job batch 2; it needs
  `runs/phase12r/gate-ref/log.npz` (54 MB) and `runs/phase12r/gate/fp32_thresholds.json` copied to the cluster.

**Deviations from the plan.**
- `probe.sbatch` is a third script the plan did not list; the pools are built inside the GPU job (35 s locally)
  instead of a separate job.
- The fine split uses the last 100 rounds as planned, but the s/iteration that feeds N comes from a separate
  window without inner timers, so the CUDA syncs do not inflate it.
- The full-size local preview was not in the plan.

## T15: smokes 1–4 and the launch gate

**Job batch 2, prepared 2026-12-06 (not submitted yet; needs the user's yes, a push and `git pull` on the cluster).**
- New script `scripts/p12r/hpc/gpu.sbatch`: one python command on `c12m85-a100-1` (the GPU twin of
  `fly_cpu.sbatch`, default limit 30 min). Syntax-checked locally only; not yet run on the cluster.
- T13 compile tolerance alone on the A100 (owed from T14, where it hit CUDA OOM inside the probe process):
  `sbatch scripts/p12r/hpc/gpu.sbatch scripts/p12r/compile_tolerance.py --out /scratch/$USER/p12r/probe/compile-tolerance.json`
- Part 1 fp32 gate on the A100 (owed before T16), same flags as the A14 re-run: `--gates
  e1,e2,e3,e4,e5,e5h,gate3,e6 --half test --thresholds runs/phase12r/gate/fp32_thresholds.json`, output
  `runs/phase12r/gate/float32-a100.json`. Inputs uploaded as one archive (`runs/p12r-gate-upload.tgz`, 57 MB):
  the reference log, the thresholds file and the two phase 12 PPO checkpoints E6 flies.
- Smoke 1: `sbatch --time=02:30:00 scripts/p12r/hpc/train.sbatch mlp 0 3000 /scratch/$USER/p12r/runs/smoke1-mlp-s0`
  (expected about 1.0 h of iterations + 4 saves of about 3.7 min; the script stops 30 min before the limit).
  Saves are at 0/1000/2000/2999, not the plan's 0/1000/2000/3000 (deviation, see T10/T14).
- Smoke 4 (S-gru, same N) submitted together with smoke 1; whether both run at once is the first check of C >= 2.
- Smoke 1 must also report the two A15 shares from `log.jsonl`: `step1_successes / sampler_starts` and
  `step1_bonuses / sampler_starts`; either above 2 % means the sampler redraw fix goes into all arms before T16.

**Batch 2 submitted 2026-12-06 on e8dfb34:** 59613 compile tolerance, 59614 fp32 gate, 59617 smoke 1 (S-mlp),
59618 smoke 4 (S-gru). All four ran at the same time on four nodes, so **C >= 4** (T14 needed C >= 2). A fifth
job, 59615 (smoke 1 submitted with a mistyped output folder), was cancelled and its folder deleted.

**Smoke 2 and launch-gate tool (`scripts/p12r/launch_gate.py`, written while batch 2 ran).** Flies a runner
checkpoint in PyBullet (CPU only, one process per course), keeps each trajectory, and compares the mean gp with
the GPU-sim flight of the same actor on the same 50 C courses that the runner stored in the checkpoint's
`score.json`. Deviations from the plan's wording, both disclosed here:
- The GPU-sim side is the checkpoint's own `score.json` (`score_actor`, fp32, on the A100 at save time), not a
  second GPU-sim flight.
- `flight_gp` takes a flight directory, so the recheck recomputes gp with `goal_progress` from the saved
  trajectory file instead (limit 1e-9). `fly_bullet` discards the trajectory, so the script has its own copy of
  that loop; a test holds the copy to `fly_bullet`'s gp and outcome on course 1350000.
- Tests: `tests/test_sm_launch_gate.py`, 6 passed. Local run with a random stand-in actor on 3 courses and 3
  worker processes: completes, writes `launch_gate.json` and `trajectories.npz`. Not yet run on a trained
  checkpoint or on the cluster.
- Commands (CPU jobs, no GPU-hours), with CK=/scratch/$USER/p12r/runs/smoke1-mlp-s0/ckpt-002999:
  smoke 2 `sbatch scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/launch_gate.py --ckpt $CK --out /scratch/$USER/p12r/smoke2 --courses 1350000 --workers 1`;
  launch gate `sbatch scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/launch_gate.py --ckpt $CK --out /scratch/$USER/p12r/launch-gate --workers 24`.

### Batch 2 results on the A100 (2026-12-06, commit e8dfb34)

- **Job 59613, compile-vs-eager tolerance (T13 owed on the A100): PASS.** `GPU exit=0`, A100-SXM4-40GB. All six
  lines pass and are finite: mlp wm rel_loss 5.57e-5 / rel_norm 1.64e-4, mlp actor 0 / 0, mlp critic 9.67e-8 /
  1.63e-8, gru wm 1.96e-4 / 1.81e-4, gru actor 0 / 0, gru critic 6.32e-8 / 7.56e-9; cosine 1.000000 everywhere.
- **Job 59614, Part 1 fp32 gate on the A100 (test half, A11/A12 thresholds): one gating check FAILS.**
  E1, E2, E3, E4, E5 (free and collision), E5H (all h1–h8) and Gate 3 pass. **E6 final policy frac10 = 0.94
  (47 of 50 courses within 1 cm after 10 env steps; limit 0.95, i.e. 48 of 50): FAIL.** E6 ckpt-n0200000
  frac10 = 1.0 PASS. INFO lines: final outcome agree 48/50 (pass), final |Δ mean gp| 0.0388 (limit 0.02, fail);
  n0200000 outcome agree 49/50 (pass), Δgp 0.0101 (pass).
  - For comparison, the same fp32 gate on the local RTX 4090 (`runs/phase12r/gate/float32.log`): final frac10
    0.98 (49/50), outcome agree 46/50, Δgp 0.0063. fp64 local: frac10 1.0, 48/50, 0.0214.
  - Not yet known: which 3 courses miss and by how much (the gate json keeps no per-course numbers), and
    whether fp32 GpuSim on the A100 differs from fp32 GpuSim on the 4090 by the same amount.
  - Spec §P1.3: "If E6 fails, the result is reported and you decide." Reported to the user 2026-12-06; no
    amendment made. T16 does not start until this is decided. Smokes 1 and 4 were already running and are
    not affected by the decision.

### E6 fp32 per-course diagnostic (spec A16; user chose "diagnose first" 2026-12-06)

- Spec A16 (4276c1b) fixes the fp32 tolerance formula for E6's 10-step limit and the three-way decision rule
  before any per-course A100 number.
- `scripts/p12r/diag/e6_fp32.py` + `tests/test_sm_e6_fp32.py` (5 tests), written by Claude, not Qwen (a
  diagnostic whose design is the decision rule). Full suite 1188 passed; ruff count unchanged (319 with and
  without the new files). It captures both simulators' trajectories by wrapping `goal_progress` during
  `gate.fly_bullet` / `gate.fly_gpusim`, so the flights are the gate's own code.
- Local end-to-end check on the RTX 4090, NOT on C: judged 1420050–1420052, calibration 1420000–1420003, final
  policy. Runs and writes the json + npz. **Seen in that check:** the fp32-vs-fp64 replica gap after 10 steps
  was max 1.43e-2 m, median 7.3e-4 m over the 4 calibration courses, which would give pos10_32 = 0.154 m. If
  the 50-course A100 calibration is similar, pos10_32 is at or above the 0.10 m line and A16's case 3 applies
  (reported, the user decides). The rule is not changed because of this.
- A100 command: `sbatch --time=00:45:00 scripts/p12r/hpc/gpu.sbatch scripts/p12r/diag/e6_fp32.py --out
  runs/phase12r/gate/e6-fp32-a100.json`. Submitted as job 59694 on 995474b (2026-12-06). Result below.
- **A100 result (job 59694, judged 1350000–1350049, calibration 1420000–1420049):** `E6FP32 verdict=USER
  misses=3 max_miss=1.531e-02 pos10_32=0.246`. Calibration fp32-vs-fp64 10-step gap: final policy max 2.353e-2 m,
  median 2.100e-3 m; n0200000 max 7.849e-3 m, median 6.365e-4 m. pos10_32 = 0.01 + 10 x 2.353e-2 = 0.246 m, at
  or above 0.10 m, so A16's PASS case does not apply; no miss is 0.10 m or more, so STOP does not apply; this is
  case 3 (the user decides).
- Final policy: frac10 at 1 cm = 0.94 in fp32 (47/50), 1.00 in fp64. The three misses are 1350005 (1.017e-2 m),
  1350036 (1.531e-2 m), 1350038 (1.110e-2 m); in all three bullet, fp32 and fp64 end in success with gp 1.000.
  On each, the bullet-vs-fp32 gap is about 2e-7 m at step 1 and grows to about 1e-2 m by step 10; the fp64 gap
  at step 10 is 2e-7 to 1.2e-3 m. n0200000: frac10 at 1 cm = 1.00 in both, no miss.
- Goal progress, bullet minus fp32. Final policy: mean +0.0388, of which +0.0293 from 2 outcome flips
  (1350015 and 1350035: success in bullet and fp64, collision in fp32) and +0.0095 from the rest; the largest
  non-flip difference is 0.4505 on 1350020 (timeout in bullet at 0.774, timeout in fp32 at 0.324, success in
  fp64). n0200000: mean +0.0101, one flip (1350017: collision in bullet, timeout in fp32 and fp64), largest
  non-flip difference 0.1708 (1350031). Neither mean is a tested claim; 50 courses, one seed.
- **Decision (the user, 2026-12-06): accept fp32 for training.** Reason given to the user: the three 10-step
  misses are at most 0.53 cm over the 1 cm limit with the same outcome in all three simulators, and fp64 passes
  50/50. E6's fp32 frac10 at 1 cm stays recorded as 0.94 (a miss of the 0.95 line, accepted, not a pass). The
  launch gate is unchanged and remains the check on outcome-level agreement: fail -> stop and report, no runs.


### Smoke 1 mid-run reading (2026-12-06, iteration 1880 of 3000; not the final A15 numbers)

- sampler_starts 24689; step-1 success share 2.03 %; step-1 bonus share 6.50 %. Both are above A15's 2 %
  line (the bonus share clearly). If the final numbers agree, the sampler redraw fix goes into all arms before
  T16. No non-finite logged value; log every 10 iterations with no gap; wall 2394 s for 1880 iterations
  (about 1.27 s per iteration); 750 rounds; episodes 24702 = 20294 success / 946 collision / 3462 timeout.
- Snapshots every 100 present up to 1900 (smoke 1) and 1800 (smoke 4); `ckpt-000000` and `ckpt-001000` hold
  `score.json` in smoke 1.

### Smokes 1 and 4 final (2026-12-06, jobs 59617 / 59618 on e8dfb34, old sampler)

- Both reached 3000 (`TRAIN exit=0 progress after: 3000 target: 3000`, `TRAIN done`). Each run holds
  `ckpt-000000`, `ckpt-001000`, `ckpt-002000`, `ckpt-002999` with `score.json`, and snapshots every 100 up to
  1900 (the 1000 and 2000 marks are the checkpoints). `log.jsonl`: 300 lines, iteration 0 to 2990 in steps of
  10, no gap, no duplicate, no non-finite value.
- Smoke 1 (S-mlp): training wall 3704 s (1.23 s per iteration), 1194 rounds, 156 499 968 imagined steps;
  episodes 46920 = 41702 success / 1113 collision / 4105 timeout.
- Smoke 4 (S-gru): training wall 3968 s (1.32 s per iteration), 1194 rounds, 156 499 968 imagined steps;
  episodes 47001 = 42192 success / 971 collision / 3838 timeout.
- **A15 shares (final).** Smoke 1: 979 / 46916 = 2.09 % step-1 success, 2865 / 46916 = 6.11 % step-1 bonus.
  Smoke 4: 981 / 46981 = 2.09 %, 2997 / 46981 = 6.38 %. All four are above the pre-registered 2 % line, so
  the sampler redraw fix goes into all arms before T16.
- Not yet read from these runs: GPU utilisation and peak memory (`hardware.txt`), the `score.json` curves.

### A15 sampler redraw fix (2026-12-06)

- Red tests and the delegation block: d741190. Fix: b329e51 (`reset_sampler.py`, `runner.py`, `ppo_gpu.py`).
  Qwen made the six edits (run 20261206T015551-3ea2); the diff equals the block. `data/` and `runs/` were
  parked for the run and restored.
- **Order of events, disclosed:** the block was written and the delegate was started after the mid-run reading
  (iteration 1880) and before the final shares were seen; A15 said `reset_sampler.py` stays unchanged until the
  smoke decision. The fix was committed only after the final shares above were in. It was never on the cluster
  during smokes 1 and 4.
- Rule implemented: a row in the reset mask is drawn again (bin and position, one `multinomial` then one
  `rand` per round) until its start is more than `goal_radius` from its leg's goal and its unclamped arc is
  below the route length; rows outside the mask keep their first draw; `RuntimeError("... no valid start ...")`
  after 1000 rounds. The radius comes from the env config in both S arms (runner) and P-gpu.
- Gates: the three red test files 56 passed; full suite 1194 passed; ruff 319 (unchanged).
- Smokes 1 and 4 ran on the old sampler. The user chose (2026-12-06) to re-run smoke 1 on the fixed sampler
  before the launch gate: output `/scratch/$USER/p12r/runs/smoke1b-mlp-s0`; the old run is kept as the record
  of the A15 shares. Smoke 3 (kill and resume) also runs on the fixed code. Smoke 4 is not re-run unless asked.
- Mutation battery (Claude, 12 mutants, the three test files): 10 killed at first. Two survived: "no
  route-end rejection" and "clamped arc in the route-end test". Cause: with the 0.3 m radius a draw past the end
  is clamped to 1 mm before the final goal, so the goal-radius test already rejects it and the second clause
  was not tested on its own. Added `test_draw_redraws_past_the_route_end_even_with_a_tiny_goal_radius`
  (goal_radius 1e-4); both mutants are now killed, 12/12. The test file now has 25 tests.
- Pushed to the fork as cca0cd4 (user's yes, 2026-12-06); the cluster repo was pulled to cca0cd4. Submitted on
  it: job 59719 = smoke 1 re-run on the fixed sampler (`smoke1b-mlp-s0`), job 59720 = smoke 3, first half
  (`smoke3-mlp-s0`; to be cancelled once `ckpt-001000` exists, then resubmitted). Results: pending.

### Smoke 1 re-run and smoke 3 in progress (2026-12-06, jobs 59719 / 59720 / 59773 on cca0cd4)

- Local full suite on cc645d5 (docs-only after cca0cd4): 1195 passed.
- Smoke 1b early reading (iteration 130, not final): 514 sampler starts, step-1 success share 0.00 %, step-1
  bonus share 0.19 % (1 start); no gap, no non-finite value. Speed between two readings: 90 iterations in
  111 s = 1.23 s per iteration (the first 130 iterations took 323 s, start-up included).
- Smoke 3 first half, job 59720: cancelled by the user after `ckpt-001000` held `score.json` (snapshots 100 to
  900 present). Second half: job 59773, same command, same hardware string (no hardware warning), prints
  `TRAIN progress before: 1001`. Still owed: reaches 3000, `log.jsonl` has no gap and no duplicate.
- Two submissions that never trained, both cancelled: 59738 (submitted while 59720 was still running, cancelled
  after 38 s, no output file; the 59720 log had no gap at iteration 220 afterwards) and 59772 (state "user env
  retrieval failed requeued held").

### Smoke 1b, smoke 2, smoke 3 results (2026-12-06, on cca0cd4, fixed sampler)

- **Smoke 1b (S-mlp, job 59719): reached 3000** (`TRAIN exit=0 progress after: 3000 target: 3000`, `TRAIN done`).
  `ckpt-000000/001000/002000/002999` present, snapshots every 100 to 1900. `log.jsonl`: 300 lines, 0 to 2990,
  no gap, no duplicate, no non-finite value. Training wall 3920 s (1.31 s per iteration), 1194 rounds,
  156 499 968 imagined steps; episodes 45614 = 40521 success / 1116 collision / 3977 timeout.
- **A15 shares after the fix.** Smoke 1b: step-1 success 0.01 %, step-1 bonus 0.09 % of 45613 starts. Smoke 3:
  0.01 % and 0.13 % of 47885 starts. Before the fix: 2.09 % and 6.11 %. Both are below the 2 % line.
- **Smoke 2 (job 59866, CPU): PASS.** Course 1350000 with `smoke1b-mlp-s0/ckpt-002999`: gp 1.0000 in PyBullet
  and 1.0000 in the GPU sim, outcome agrees, recheck max_abs 0.0 (limit 1e-9), `FLY exit=0`. First run of
  `launch_gate.py` on a trained checkpoint and on the cluster.
- **Smoke 3 (jobs 59720 then 59773): PASS on the stated checks.** Resumed at 1001, reached 3000, `log.jsonl`
  300 lines, 0 to 2990, no gap, no duplicate, no non-finite value; four checkpoints present. Training wall
  4096 s; episodes 47889 = 43185 / 1095 / 3609.
- **Observation, not yet explained:** smoke 1b and smoke 3 are the same arm, seed, commit and command, yet
  their episode counts differ (45614 vs 47889). Resume bit-identity is pinned on CPU only. Whether the two runs
  agree up to iteration 1000 (then the resume changes the run) or differ from the start (then two A100 nodes
  are not bit-identical) is being checked from the two logs. Result: pending.
- Launch gate: job 59867 was held ("user env retrieval failed requeued held") and cancelled; resubmitted as
  59873. Result: pending.
- Still to read: `score.json` gp_mean of the four smoke 1b checkpoints (only `ckpt-000000` seen: gp_mean 0.082,
  50 of 50 collision, the untrained actor).

### Launch gate and the same-seed comparison (2026-12-06)

- **Launch gate (job 59873, CPU, `smoke1b-mlp-s0/ckpt-002999`, 50 C courses): PASS.** mean gp PyBullet 0.9582,
  GPU sim 0.9901, abs diff 0.0320 (limit 0.05); recheck max_abs 0.0 (limit 1e-9); outcomes agree on 42 of 50
  courses; `FLY exit=0`.
- **Same-seed comparison, smoke 1b vs smoke 3 (answers the observation above).** The two logs are equal at
  iterations 0 and 10 and differ from iteration 20 on (298 of 300 lines), long before the kill at 1000. So the
  difference is not caused by the resume: two jobs with the same seed on two A100 nodes are not bit-identical.
  This comparison cannot show whether a resume on the GPU is bit-identical (that stays pinned on CPU only).
- **Scores of the two same-seed runs (GPU sim, 50 C courses, success / collision / timeout):**

  | checkpoint | smoke 1b gp_mean | smoke 1b outcomes | smoke 3 gp_mean | smoke 3 outcomes |
  |---|---|---|---|---|
  | 000000 | 0.0819 | 0 / 50 / 0 | 0.0819 | 0 / 50 / 0 |
  | 001000 | 0.9478 | 37 / 0 / 13 | 0.8795 | 17 / 1 / 32 |
  | 002000 | 0.9015 | 22 / 0 / 28 | 0.9554 | 42 / 2 / 6 |
  | 002999 | 0.9901 | 46 / 1 / 3 | 0.9460 | 2 / 0 / 48 |

  gp_mean is similar between the runs, but the success count is not: at 2999 it is 46 of 50 in one run and 2
  of 50 in the other, and it moves up and down inside each run. At 3000 iterations the success count of a
  single run is not a stable number; "seed" does not fix a run on this cluster.

### Smoke files copied to local (2026-12-06)

- `runs/phase12r/smoke1/` (gitignored) holds the user's download `p12r-smoke1b.tgz`, unpacked: smoke 1b and
  smoke 3 `log.jsonl` and the four `score.json` each, smoke 1b `meta.json`, the launch gate's
  `launch_gate.json` and `trajectories.npz` (150 arrays), and smoke 2's `launch_gate.json`. The local copies
  give the same numbers as the sections above (logs 300 lines, scores, gate 0.9582 / 0.9901 / 0.0320).
- Presentation label for these numbers: "smoke test (S-mlp, 3000 iterations)".
- GPU utilisation and peak memory were not logged by the runs (`hardware.txt` is only the GPU name).

### Presentation figures from the smoke files (2026-12-06)

`scripts/p12r/smoke_figures.py` reads `runs/phase12r/smoke1/` and writes five figures next to this file. All are
labelled "smoke test (S-mlp, 3000 iterations)" and "not the main results".

- `smoke-fig1.png`: share of training episodes by outcome per 100-iteration window, smoke 1b and smoke 3
  (last window: success 97.1 % / 98.1 %, collision 0.5 % / 0.2 %, timeout 2.5 % / 1.7 %).
- `smoke-fig2.png`: world-model loss of smoke 1b (`Loss/state`, and the four logged terms).
- `smoke-fig3.png`: outcomes of the 50 scored courses at the four checkpoints, both same-seed runs (the table above).
- `smoke-fig4.png`: launch gate per course, PyBullet against the GPU sim (11 courses drawn, 39 identical ones not).
- `smoke-fig5.png`: split of one S-mlp round from the T14 A100 probe (2.290 s; clearance 0.795, lidar 0.070,
  other imagination 0.355, rest 1.070). The numbers are constants in the script; the probe left no local file.

## T16: the 9 runs

**Batch 3, approved by the user 2026-12-06 ("Yes, submit all 9"); submission by the user from a Jupyter terminal.**
- Budget before: `gres/gpu=418` of 18000 GPU-min used, 293.0 GPU-h left.
- Commit on the cluster: cca0cd4 (local HEAD differs by docs commits only). N = 75000 for all runs.
- Time limits, changed from T14's "about 33 h each plus self-resubmit": S-mlp 33 h, S-gru 34 h, P-gpu 19 h
  (expected 31.95 / 33.02 / 17.77 h), requested 258 GPU-h, expected use 248.2 GPU-h (cap 250). Reason: a
  resubmit asks for the same limit again and would not fit the budget left near the end.
- Command per run: `sbatch --time=HH:00:00 scripts/p12r/hpc/train.sbatch {mlp|gru|ppo} {0|1|2} 75000 /scratch/$USER/p12r/runs/<arm>-s<seed>`.
- Submitted 2026-12-06 on cca0cd4, all nine accepted (pending at submission, reason Priority): seed 0 = 59879 mlp /
  59880 gru / 59881 ppo; seed 1 = 59882 / 59883 / 59884; seed 2 = 59885 / 59886 / 59887.
- All nine started at the same time on nine nodes (C >= 9), none held; each printed `TRAIN progress before: 0`.
- Not covered by the smokes: the P-gpu arm (`ppo`) runs through `train.sbatch` on the cluster for the first
  time in this batch. Early check at 5 min 40 s: all nine running, no error line; each P-gpu run wrote its
  first checkpoint `ckpt-000000098304`; `mlp-s0` and `gru-s0` hold `ckpt-000000`, `log.jsonl`, `resume.pt`.
- Pace reading 19 min after the start (09:28:24 to 09:47:29 cluster time), all nine running:
  - `ppo-s0`: `ckpt-000000098304` at 09:31:52, `ckpt-000004128768` at 09:42:46 = 4 030 464 transitions in
    654 s, about 6160 per second (the interval includes one scoring pass). 307.2 M transitions at that rate
    is about 13.9 h, inside the 17.77 h estimate and the 19 h limit. Only seed 0 was read.
  - `mlp-s0`: iteration 730 at training wall 1061 s; `gru-s0`: iteration 690 at 1093 s (1.45 and 1.58 s per
    iteration including start-up; the smoke's first 130 iterations took 323 s against 1.23 s per iteration
    later). Steady rate not yet measured in these runs; the S-gru margin to its 34 h limit is the thin one.
- Rate reading at job time 20 min 35 s (1235 s), all nine running. Training-wall seconds per iteration since
  iteration 500 (windows of 240 to 330 iterations, so a short sample): `mlp-s0` 1.249 (iteration 800),
  `gru-s0` 1.369 (760), `gru-s1` 1.258 (830), `gru-s2` 1.336 (740). At the slowest rate, 75 000 iterations
  are 28.5 h of training wall for S-gru and 26.0 h for S-mlp; `wall_s` leaves out start-up, scoring and
  saving (86 s of the first 1235 s in `mlp-s0`, one save included), which the 76 saves add on top. Both
  are inside the 34 h and 33 h limits if the rate holds; whether it holds late in the run is not measured.
- Rate reading at job time 9 h 24 min 17 s (33 857 s), all nine running. Iteration, training-wall seconds per
  iteration since 500, and job seconds per iteration counting everything (job time / iteration):
  `mlp-s0` 25 300, 1.220, 1.338; `gru-s0` 23 340, 1.334, 1.451; `gru-s1` 24 700, 1.261, 1.371;
  `gru-s2` 24 160, 1.283, 1.401. The rate did not slow against the 20-minute reading. Projected total at the
  all-in rate: `mlp-s0` 27.9 h (limit 33 h), `gru-s0` 30.2 h, `gru-s1` 28.6 h, `gru-s2` 29.2 h (limit 34 h).
  Time outside training is 2823 s in `mlp-s0` (about 8 % of the job time). `mlp-s1`, `mlp-s2` and the P-gpu
  runs were not read.
- Health check of all nine runs at about 9 h 31 min (a few minutes after the reading above; the job time was
  not printed, it is taken from `mlp-s0` advancing 290 iterations):
  - S runs: iteration `mlp` 25 590 / 26 590 / 25 530, `gru` 23 600 / 24 970 / 24 440 (seeds 0 / 1 / 2). In all
    six: 0 log lines with a non-finite value, iterations in order with no gap or duplicate, save count equal
    to `iteration // 1000 + 1` (26 / 27 / 26 and 24 / 25 / 25), latest `score.json` present.
  - P-gpu: latest checkpoint 208 994 304 / 204 865 536 / 200 736 768 of 307 200 000 transitions, 52 / 51 / 50
    saves, which matches one save each time 4 096 000 more transitions are passed plus the first one. Rates
    about 6100 / 5980 / 5860 transitions per second, so a total of about 14.0 to 14.6 h (limit 19 h, the job
    stops itself at 18.5 h).
  - Job output files: 0 lines matching error, traceback, nan, killed or oom in all nine; each shows
    `TRAIN progress before: 0` once, so no job has restarted.
  - Seen in the first courses of the latest scores, not analysed: the eighth scoring course has goal progress
    near 0.30 in all three S-mlp seeds (0.309 / 0.291 / 0.304) and 0.960 in `gru-s0`.
- Results (runsheet step 0, output pasted by the user 2026-12-07 after all nine jobs ended): **all nine runs
  completed; every step 0 check passes.**
  - `sacct`: all nine `COMPLETED`. Elapsed: `mlp-s0` (59879) 1-03:32:45, `gru-s0` (59880) 1-05:26:58,
    `ppo-s0` (59881) 13:54:42, `mlp-s1` (59882) 1-02:32:03, `gru-s1` (59883) 1-04:11:51, `ppo-s1` (59884)
    14:04:14, `mlp-s2` (59885) 1-03:34:57, `gru-s2` (59886) 1-04:32:50, `ppo-s2` (59887) 14:23:46. All inside
    their limits (33 h S-mlp, 34 h S-gru, 19 h P-gpu); no run was resubmitted.
  - The same `sacct` call also listed 37 rows `59885_2` to `59885_38`, job name `cvse_proj`, each `COMPLETED`
    in 0 to 1 s. They are not p12r jobs (different job name; our 59885 is a single job, not an array). Why
    `sacct` shows them under this id is not known; they are left out of every number here.
  - Each of the six S runs: `saves=76 snaps=18 bad=0 last=ckpt-074999` (no `NaN` or `Infinity` line in any
    `log.jsonl`).
  - Each of the three P-gpu runs: `saves=76 last=ckpt-000307200000`.
  - `grep -ciE 'error|traceback|killed|oom'` on the nine `p12r-train-<job>.out` files: 0 in every file.
  - GPU-hours from the elapsed times (one GPU per job): S-mlp 27.55 / 26.53 / 27.58, S-gru 29.45 / 28.20 /
    28.55, P-gpu 13.91 / 14.07 / 14.40; total 210.24 (six S runs 167.86, three P-gpu runs 42.38).

## T17 tools (written while the T16 runs are in flight)

### Selection-flight tool `scripts/p12r/select_part2.py` (2026-12-06, commit 1c89789)

- What it does: for one S run it flies, in PyBullet on the selection courses C (1350000–1350049), every
  `ceil(saves / 20)`-th K1 save from the first plus the final one, and writes the run's picks: final,
  best-on-C (highest mean goal progress, ties to the earliest) and the median of the last 3 flown saves before
  the final one. It rewrites its output after every save, so a killed job continues where it stopped.
- Who wrote it: local Qwen from a block with literal code; the file is identical to the block. The red tests
  were written by Claude first.
- Checks: `tests/test_sm_select_part2.py` 21 passed (16 written before the delegation, 5 added after the
  mutation battery); mutation battery 35 of 35 killed (30 of 35 before the 5 added tests; the survivors were
  an unsorted input to the median pick, a stale stored row for a save that is not flown, the default course
  list, the flight wrapper's score, and the printed success count); ruff clean; full local suite 1216 passed.
- Local trial: the local copy of smoke 1b holds `meta.json` and `score.json` only, no `actor.pt`, so the tool
  could not be tried on a trained checkpoint here. It was run on a stand-in run directory (the four smoke 1b
  `meta.json` files with randomly initialised actors) on 3 courses with 3 workers: four saves flown in 8.4 s,
  picks consistent with the printed scores, and a second pass flew nothing (0.1 s).
- Not yet done: a run on a trained checkpoint and a run on the cluster.
- Open (user decision pending): P-gpu saved only at the K1 counts, not at the early-snapshot counts of spec
  section 5, and the S `snap-NNNNNN` directories hold `actor.pt` only (no `score.json`).

### Snapshot scoring tool `scripts/p12r/score_snaps.py` (2026-12-06, commit 9569c48)

- What it does: an S run writes only `actor.pt` at its early snapshot points (`snap-NNNNNN`). This tool scores
  each such actor in the GPU simulator on C the way the run scores a K1 save (`runner.score_actor`, the
  challenge config, the run's own dtype and actor widths, the score pool) and writes `score.json` beside it
  in the K1 format. A snapshot that already has `score.json` is skipped, so a killed job continues where it
  stopped. `--verify N` writes nothing: it scores the first N K1 saves again and exits 0 only if every result
  is identical to the `score.json` the run wrote.
- Who wrote it: local Qwen from a block with literal code; the file is identical to the block. The red tests
  were written by Claude first.
- Checks: `tests/test_sm_score_snaps.py` 20 passed (written before the delegation; one assertion added after
  the mutation battery); mutation battery 45 of 45 killed (44 of 46 before: a `--verify` that overwrote the
  stored score survived and now has an assertion; one mutant, dropping the is-a-directory test, is equivalent
  and was removed); ruff clean; full local suite 1236 passed (run twice on 9569c48).
- Not yet done: a run on the cluster and on a trained run. The first cluster step is the known-good check
  `--verify 2` on one S run (it must print `VERIFY 2/2 identical`); only then are the snapshots of the six S
  runs scored (18 per run).

### Final-test report tool `scripts/p12r/final_part2.py` (2026-12-06, commit 1a3bc1e)

- What it does: from the finished runs it works out predictions 2 to 5 of spec section 6 and prints the
  table. It reads json files only and flies nothing. Inputs: `--runs` (the run directories `mlp-sS`, `gru-sS`,
  `ppo-sS`, `ppo-snap-sS`), `--select` (the `mlp-sS.json` files written by `select_part2.py`), `--final`
  (`FINAL.json`, the final-test flights), `--psim-c` and `--psim-train` (P-sim, defaults `runs/phase12/c` and
  `runs/phase12/train`), `--out`.
- `FINAL.json` format (fixed by the tests; the flight driver must write it): `{"rows": [{"arm", "seed",
  "pick", "sim", "label", "gp", "lids"}]}` with arm `S-mlp` / `S-gru` / `P-gpu` / `P-sim`, seed 0 / 1 / 2, pick
  `final` / `best_on_c` / `median_of_last3`, sim `pybullet` / `gpusim`. One row per (arm, seed, pick, sim) even
  when two picks are the same save; `gpusim` rows only for pick `final`, and all 12 of them are required.
  Every row must list the courses 1430000–1430149 (amendment A4) or the tool refuses.
- Prediction 3 rules in the tool: crossing = the first save at or above the threshold whose next save is also
  at or above it. A run that never crosses counts as its last save plus one K1 save (4 096 000 transitions);
  for P-sim, which has no budget rule, never-crossed prints `None`. 0.90 is the prediction, 0.95 is report
  only. The P-gpu main run and its early-snapshot re-run are merged; at a count saved by both, the two scores
  must be equal or the tool stops with an error. The wall-clock of an S snapshot is taken from the run's
  `log.jsonl` line of that iteration (the last such line wins), `None` if there is none.
- Claude's reading of spec 6.3, accepted by the user on 2026-12-06: a P-gpu save sits at the first rollout boundary
  at or after an S save count, so up to 98 303 transitions later. Before the medians are compared, each P-gpu
  save is moved onto the largest S save count that is not above it (and it must be less than one rollout,
  98 304, above that count). Without this, "equal medians at the same save = tie" could never happen. The raw
  P-gpu counts are printed as well.
- If prediction 5 fails, the tool prints that the GPU-sim result of prediction 3 is UNSUPPORTED (plan T17,
  last bullet).
- Who wrote it: local Qwen from a block with literal code; the file is identical to the block (first
  delegation, no re-delegation). The red tests were written by Claude first.
- Checks: `tests/test_sm_final_part2.py` 55 passed (all written before the delegation; none added after the
  mutation battery); mutation battery 91 of 91 killed (run on a copy before the delegation and again in the
  repository on the delegated file); ruff clean; full local suite 1291 passed.
- Not yet done: a run on real run directories. It needs `FINAL.json`, and the final-test flight driver that
  writes it does not exist yet.

### Final-test flight driver `scripts/p12r/final_fly.py` (2026-12-06, commit fea86f4)

- What it does: it flies the final test once and writes `FINAL.json` for `final_part2.py`. Inputs: `--runs`
  (holds `mlp-sS`, `gru-sS`, `ppo-sS`), `--select` (the `select_part2.py` outputs), `--final` (the file to
  write, also read to continue), `--sim pybullet|gpusim`, `--psim-train` (default `runs/phase12/train`),
  `--workers` (default 24, PyBullet only), `--device` (default `cuda`, GPU-sim only), `--courses` (default
  1430000–1430149; for trials only).
- `--sim pybullet` writes 24 rows: S-mlp and S-gru × 3 seeds × the picks `final` / `best_on_c` /
  `median_of_last3` (18 rows); P-gpu final = the largest `ckpt-<12 digits>` in `RUNS/ppo-sS` (3 rows); P-sim
  final = `PSIM_TRAIN/psim-sS/ckpt-final` (3 rows). `--sim gpusim` flies the 12 finals only, builds the layout
  pool once, and refuses to start until all 24 PyBullet rows on the same courses are in the file.
- Row: `{arm, seed, pick, sim, label, gp, lids, gps, outcomes}` (`gps` and `outcomes` are per course; `gp` is
  the mean). When two picks of a run are the same save, the save is flown once and its flights are copied
  into the second row.
- Safety rules: the file is rewritten after every row (temporary file, then `os.replace`), so a killed job
  continues where it stopped. A stored row is never flown again. A stored row with another save label, other
  courses, an unknown key, or a duplicate stops the tool with an error; it never drops a row. The files of all
  24 saves are checked before the first flight.
- Claude's choice (the spec fixes none): the GPU-sim dtype is the run's own. S saves use the `dtype` in their
  `meta.json` cfg; PPO saves use float32, as `ppo_gpu._save` scores them.
- Who wrote it: local Qwen from a block with literal code; the file is identical to the block (first
  delegation, no re-delegation). The red tests were written by Claude first.
- Checks: `tests/test_sm_final_fly.py` 54 passed; mutation battery on a copy before the delegation: 97 of 99
  killed. One of the other two was a defect of the battery (a search pattern that matched two lines), fixed
  in the battery. The other survived (`list(...)` around the GPU-sim outcomes removed); one existing test was
  made stricter (the outcomes arrive as an iterator), no test was added. After that 99 of 99 killed, on the
  copy and again in the repository on the delegated file. ruff clean; full local suite 1345 passed.
- Local trial (2026-12-06, on stand-in directories outside the repository, courses 1360000–1360002, which
  are spent; scratch `FINAL.json`): the S saves were randomly initialised actors with the smoke 1b
  `meta.json` (no trained `actor.pt` exists locally); the P-sim saves were the real
  `runs/phase12/train/psim-s{0,1,2}/ckpt-final`; the P-gpu saves were copies of those same P-sim saves.
  `--sim pybullet --workers 3`: 24 of 24 rows in 47 s, 4 of them copied (same save for two picks). A second
  call flew nothing and left the file byte-identical. `--sim gpusim` with two of the three courses was
  refused ("flown on other courses"). `--sim gpusim --device cpu`: 12 of 12 rows in 37 s; a second call flew
  nothing. The outcomes agreed between the two simulators on all 36 flights; the per-course GP differed by at
  most 0.02.
- Not tried locally: a trained S actor, a real P-gpu save, `--device cuda`, 24 workers, the 150 final
  courses (they must be flown once only), a job killed in the middle of a run (covered by tests only), and
  `final_part2.py` on the trial file (it refuses any course list other than 1430000–1430149).
- Not yet done: the real final test on the cluster, after the 9 runs end and `score_snaps.py` and
  `select_part2.py` have run.

### P-gpu early snapshots (2026-12-06; user chose the short re-runs)

- Why: the main P-gpu runs saved only at the K1 counts (`train.sbatch` passes only those to `--save-at`), so
  prediction 3 had no P-gpu point between 98 304 and 4 128 768 transitions.
- What was run: one extra P-gpu run per seed through `gpu.sbatch`, same trainer and pools, no code change, on
  cluster commit cca0cd4: `-m dreamnav.supermimic.ppo_gpu --seed S --max-transitions 8257536 --out
  /scratch/$USER/p12r/runs/ppo-snap-sS --save-at <(it + 1) * 4096 for it = 0, 100, ..., 2000>`, which gives 21
  saves at rollout boundaries from 98 304 to 8 257 536 transitions.
- Jobs: 60385 (seed 0, 42:00, node b-19-100), 60386 (seed 1, 43:08, b-19-153), 60387 (seed 2, TIMEOUT at the
  45:00 limit with 18 of 21 saves, last 6 979 584, b-19-77). Claude's estimate of 25 to 30 minutes was too
  low. Seed 2 continued with the same line plus `--resume` as job 60633 (20:00 limit, node b-19-15).
- Validity check (`cmp` of `score.json` against the main run `ppo-sS` at the three counts both runs save,
  98 304 / 4 128 768 / 8 257 536): seed 0 SAME at all three, seed 1 SAME at all three, seed 2 SAME at the
  first two; its third did not exist yet when checked.
- Result for seed 2 after the resume: job 60633 ended with `GPU exit=0`, 21 of 21 saves, and its
  8 257 536 `score.json` is SAME as the main run's. So all nine comparisons are SAME and there are 63 saves
  (21 per seed): the re-runs reproduce the main runs at every count both save, across the resume and the
  change of node, and the 18 new counts per seed are used as the main P-gpu runs' early points.
- Also seen: job 60637 (same output directory as 60633, node b-19-13) was cancelled 14 s after it started;
  who submitted it and why was not confirmed. The SAME result at 8 257 536 shows it did not disturb seed 2.

### Run-sheet step A: P-sim files on the cluster (2026-12-06, job 60914 on cca0cd4)

- `p12r-psim.tgz` was uploaded and unpacked into `/scratch/$USER/p12r/psim/`. The load check (CPU job
  60914, `fly_cpu.sbatch`) printed `PSIM load ok` and `FLY exit=0`: the cluster's Python loads the three
  P-sim final saves (seeds 0, 1, 2).
- Not pasted to Claude, so not confirmed here: the `sha256sum` line and the `ls` of `psim/train` and `psim/c`.
- Seen in `squeue` at 14 h 18 min of run time: jobs 59881 and 59884 were no longer listed; the other seven
  training jobs were running. `sacct` for the two: both `COMPLETED`, exit code `0:0`; 59881 (P-gpu seed 0)
  ran 13:54:42 and 59884 (P-gpu seed 1) ran 14:04:14. The last lines of both output files
  (pasted by the user): `TRAIN exit=0 progress after: 307200000 target: 307200000` and `TRAIN done`, on
  cca0cd4, one A100 each (nodes b-19-159 and b-19-148). The only other line is the Stable-Baselines3
  warning that PPO with an MLP policy on a GPU may use the GPU poorly; it is a warning, not an error.
  The rest of run-sheet step 0 (save counts, the error-word count, all nine runs) is still owed.
- Seen in `squeue` at 15 h 20 min of run time: job 59887 was no longer listed; the six S jobs (59879, 59880,
  59882, 59883, 59885, 59886) were running. `sacct -X` for 59887 (P-gpu seed 2): `COMPLETED`, elapsed
  14:23:46. The last lines of `p12r-train-59887.out` (pasted by the user): `TRAIN exit=0 progress after:
  307200000 target: 307200000` and `TRAIN done`; the only other line is the same Stable-Baselines3 GPU
  warning as for seeds 0 and 1. Run-sheet step 0 still checks its saves.

## T17: run-sheet steps 1 to 9 (outputs pasted by the user)

### Step 1: tools on the cluster (2026-12-07)

`git log --oneline -1` in `/scratch/$USER/p12r-repo` after the pull: `dfb8a07` (required: `14c7f40` or later);
`scripts/p12r/final_fly.py` is present.

### Step 2: known-good check of the snapshot scorer (2026-12-07, job 63251 on dfb8a07, one A100)

`score_snaps.py --run .../runs/mlp-s0 --score-pool .../p12r-pools/score.pt --verify 2` printed
`VERIFY ckpt-000000 same=True max_gp_diff=0`, `VERIFY ckpt-001000 same=True max_gp_diff=0`,
`VERIFY 2/2 identical`, `GPU exit=0`. **Pass.** The check covers two saves of one run (`mlp-s0`); the job's
elapsed time was not read.

### Step 4: selection flights on C (2026-12-07, CPU jobs 63270 to 63274 and 63276 on dfb8a07)

All six ended with `FLY exit=0` in under 9 minutes of queue time plus run time (elapsed not read);
`$W/select` holds the six files `mlp-s0.json` … `gru-s2.json`. **Pass.** The `SELECT picks` lines, with the
run inferred from the submission order (`mlp-s0`, `mlp-s1`, `mlp-s2`, `gru-s0`, `gru-s1`, `gru-s2`; the
job-to-run mapping was not read from the files):

| job | run (inferred) | final | best_on_c | median_of_last3 |
|---|---|---|---|---|
| 63270 | `mlp-s0` | `ckpt-074999` | `ckpt-004000` | `ckpt-072000` |
| 63271 | `mlp-s1` | `ckpt-074999` | `ckpt-052000` | `ckpt-068000` |
| 63272 | `mlp-s2` | `ckpt-074999` | `ckpt-016000` | `ckpt-064000` |
| 63273 | `gru-s0` | `ckpt-074999` | `ckpt-036000` | `ckpt-064000` |
| 63274 | `gru-s1` | `ckpt-074999` | `ckpt-008000` | `ckpt-072000` |
| 63276 | `gru-s2` | `ckpt-074999` | `ckpt-004000` | `ckpt-064000` |

The `args:` line of each output file confirms the job-to-run mapping in the table above.

Per-save scores on the 50 courses of C, flown in PyBullet (`SELECT ckpt-… gp=… success=…/50` lines of the six
jobs). Each cell is mean gp / successes of 50:

| save | `mlp-s0` | `mlp-s1` | `mlp-s2` | `gru-s0` | `gru-s1` | `gru-s2` |
|---|---|---|---|---|---|---|
| 000000 | 0.0811 / 0 | 0.0182 / 0 | 0.0162 / 0 | 0.0127 / 0 | 0.0009 / 0 | 0.0424 / 0 |
| 004000 | 0.9744 / 19 | 0.9216 / 16 | 0.9574 / 9 | 0.9705 / 43 | 0.9371 / 5 | 0.9857 / 31 |
| 008000 | 0.9687 / 10 | 0.9656 / 8 | 0.8301 / 0 | 0.9474 / 13 | 0.9832 / 44 | 0.9641 / 11 |
| 012000 | 0.9506 / 3 | 0.9611 / 21 | 0.9497 / 13 | 0.8366 / 0 | 0.9665 / 6 | 0.9739 / 16 |
| 016000 | 0.8884 / 2 | 0.9672 / 5 | 0.9609 / 13 | 0.8919 / 0 | 0.9447 / 19 | 0.8979 / 8 |
| 020000 | 0.8969 / 2 | 0.9748 / 27 | 0.9579 / 21 | 0.9830 / 38 | 0.8779 / 0 | 0.8840 / 5 |
| 024000 | 0.9289 / 1 | 0.9584 / 5 | 0.9564 / 14 | 0.9541 / 26 | 0.9780 / 42 | 0.9535 / 1 |
| 028000 | 0.9332 / 0 | 0.8844 / 0 | 0.9176 / 7 | 0.9443 / 13 | 0.8075 / 0 | 0.9229 / 0 |
| 032000 | 0.9672 / 26 | 0.9118 / 23 | 0.9397 / 0 | 0.9694 / 7 | 0.8790 / 4 | 0.9318 / 0 |
| 036000 | 0.9217 / 0 | 0.9010 / 0 | 0.9192 / 0 | 0.9844 / 35 | 0.9415 / 0 | 0.8940 / 1 |
| 040000 | 0.9196 / 0 | 0.9139 / 0 | 0.8823 / 0 | 0.9419 / 17 | 0.9312 / 23 | 0.9085 / 3 |
| 044000 | 0.9503 / 0 | 0.9268 / 0 | 0.8950 / 0 | 0.9066 / 0 | 0.8809 / 0 | 0.8421 / 0 |
| 048000 | 0.8879 / 24 | 0.9927 / 39 | 0.8773 / 0 | 0.9794 / 21 | 0.9300 / 1 | 0.9671 / 15 |
| 052000 | 0.9243 / 0 | 0.9972 / 46 | 0.8735 / 1 | 0.8704 / 1 | 0.8685 / 0 | 0.9066 / 1 |
| 056000 | 0.9248 / 0 | 0.9405 / 0 | 0.9278 / 1 | 0.9347 / 0 | 0.9355 / 0 | 0.8413 / 0 |
| 060000 | 0.8730 / 1 | 0.9075 / 0 | 0.8934 / 10 | 0.8961 / 0 | 0.9238 / 1 | 0.9220 / 0 |
| 064000 | 0.9735 / 29 | 0.9083 / 0 | 0.9337 / 0 | 0.9185 / 3 | 0.9416 / 1 | 0.9362 / 31 |
| 068000 | 0.9115 / 0 | 0.9320 / 0 | 0.9364 / 1 | 0.9343 / 1 | 0.9123 / 1 | 0.9515 / 4 |
| 072000 | 0.9387 / 1 | 0.9339 / 0 | 0.9140 / 1 | 0.9150 / 1 | 0.9330 / 0 | 0.9205 / 0 |
| 074999 | 0.9336 / 0 | 0.8649 / 0 | 0.9331 / 3 | 0.9227 / 1 | 0.9071 / 0 | 0.9384 / 0 |

What these numbers show, without an explanation yet:
- **The final saves almost never finish a course in PyBullet.** Successes at `ckpt-074999`: 0, 0, 3, 1, 0, 0
  of 50 (4 of 300), while mean gp is 0.86 to 0.94 (S-mlp mean 0.9105, S-gru mean 0.9227).
- The success count is not stable from save to save: within one run it moves between 0 and 46 of 50 over
  4000 iterations (`mlp-s1`: 39 and 46 at 48 000 and 52 000, then 0 for every later save).
- Successes are more frequent early: over the last five saves of all six runs (60 000 to 74 999) there are
  90 successes of 1500 flights.
- `best_on_c` is picked on mean gp, and in four of six runs it is a save from the first 16 000 iterations.
- How the final saves' flights end (read from `$W/select/*.json`, 2026-12-07): **290 of 300 are timeouts**, 6
  collisions, 4 successes. Per run, outcome counts and the gp of the non-successes (min / median / max):
  `mlp-s0` 49 timeout, 1 collision, 0.345 / 0.951 / 0.972; `mlp-s1` 50 timeout, 0.271 / 0.944 / 0.958;
  `mlp-s2` 46 timeout, 1 collision, 3 success, 0.309 / 0.952 / 0.971; `gru-s0` 48 timeout, 1 collision,
  1 success, 0.307 / 0.952 / 0.970; `gru-s1` 47 timeout, 3 collisions, 0.389 / 0.944 / 0.966; `gru-s2`
  50 timeout, 0.604 / 0.951 / 0.969. In every run the median non-success stops at gp 0.94 to 0.95 and none
  passes 0.973: the flights get close to the end of the course and time out there. Why is not known.
- Read before the outcome breakdown above: Some rows have a very
  small spread at a gp near 0.95 with no success (`mlp-s0` 44 000: gp 0.9503, se 0.0010, 0 of 50), which
  would fit every flight stopping at the same point short of the last goal; that is a guess until the
  outcomes are read.

### Diagnosis of the end-of-course timeouts (2026-12-07, local, no new flights)

Data: the 50 saved PyBullet trajectories of the launch gate (`runs/phase12r/smoke1/launch-gate/trajectories.npz`,
`smoke1b-mlp-s0` `ckpt-002999`) and the stored GPU-sim scores of `smoke3-mlp-s0`. No actor weights are on this
machine, so nothing was re-flown.

- **The flights park just outside the last goal's radius.** Of the 10 PyBullet timeouts, 6 have gp 0.959 to
  0.969; all 6 passed goals 1 and 2 and end 0.302 to 0.313 m from goal 3 (success needs under 0.300 m,
  `env.py:240`). They slow down on the approach (course 1350034: 0.411 m at step 160, 0.373 m at 200, 0.302 m
  at 300) and then hold: 0.302 m from step 300 to step 600, moving about 1 mm per step. The other 4 timeouts
  stop 2.4 to 4.5 m away and are a different failure.
- **It is not a PyBullet-only effect.** The GPU sim's own score of `smoke3-mlp-s0` `ckpt-002999` is 48 timeouts
  and 2 successes with gp 0.957 to 0.979 on 45 of the 48; `ckpt-002000` of the same run is 42 successes.
- **What in the code matches this.** In imagined training (`imagine.py:107-116`) success is a soft probability
  `sigmoid((1 - d / 0.3) / 0.05)`: 0.50 at 0.300 m, 0.47 at 0.302 m, 0.21 at 0.320 m. The actor's return is cut
  off by that probability (`policy_learner.py:61-62`), so in imagination a drone holding at 0.302 m "ends" the
  episode within a few steps and pays no more time cost. The +5 goal bonus is given only inside 0.300 m and is
  coded with no gradient (`imagine.py:110`), so nothing in the actor's gradient pulls it across the line; the
  progress reward for the last 2 mm is 0.01. The simulators use the hard rule, so the same flight is a timeout.
- **Not explained:** the training log counts 98 % of the GPU-sim training episodes of `smoke3-mlp-s0` as
  successes in its last 240 iterations, while the score flight of the same save has 2 of 50. Training episodes
  start at sampled route points, score flights at the course start; whether that is the reason is not tested.
  Timeouts are also under-counted per episode (one timeout lasts 600 steps). The cause above is therefore a
  match between the code and the flights, not a tested result; a test needs actor weights (cluster).
- No code was changed.

#### Cluster test of the cause (2026-12-07, CPU job 63363, `park_probe.py` as of d52fc13, 50 C courses per save)

Job 63363: COMPLETED, 00:01:01, `FLY exit=0`, cluster repo on dfb8a07. This version of the probe describes only
the timeouts that end with goal 3 as the next goal and under 0.35 m from it.

| save | outcomes | timeouts at goal 3 and under 0.35 m |
|---|---|---|
| `mlp-s0` `ckpt-074999` (final) | 49 timeout, 1 collision | 0 of 49 |
| `gru-s2` `ckpt-074999` (final) | 50 timeout | 0 of 50 |
| `mlp-s1` `ckpt-052000` | 46 success, 4 timeout | 4 of 4 |

- **`mlp-s1` `ckpt-052000`: the 4 timeouts are the parking described above.** End distance to goal 3 min /
  median / max 0.3012 / 0.3030 / 0.3043 m; closest ever (median) 0.3005 m; soft success probability at the end
  (median) 0.45. Last 50 steps (medians): move 0.0006 m per step, |action xyz| 0.005, action toward goal 3
  -0.002. Distance at steps 100/150/200/300/450/600: course 1350004 0.499, 0.304, 0.304, 0.303, 0.303, 0.303;
  course 1350012 2.004, 0.303, 0.304, 0.303, 0.304, 0.304; course 1350017 1.643, 0.303, 0.303, 0.301, 0.301,
  0.301. The 46 successes take 165 steps (median) and move 0.0087 m in their last step.
- **The two final saves do not fit it.** None of their 99 timeouts ends at goal 3 within 0.35 m, so the probe
  printed nothing about where they end (all `nan`). The cause above is confirmed for 4 flights of one
  mid-run save and is NOT confirmed for the 290-of-300 timeouts of the final saves; where those flights stop
  is not known from this job.
- Next: the same job with the probe as of 6d635fc, which describes every timeout and prints the goal index at
  the end. Result: below.

#### Second cluster test: every timeout described (2026-12-07, CPU job 63616, `park_probe.py` as of 6d635fc)

Job 63616: `FLY exit=0`, cluster repo on dfb8a07, same three saves and 50 C courses. The cluster copy of the
probe was patched in place with two `sed` lines; it differs from 6d635fc by one extra newline only (96 lines,
4670 bytes; sha256 with spaces, tabs and newlines removed `bbb16603...a97c42cf`, equal to the commit's).
Outcomes are the same as in job 63363.

| save | timeouts | goal index at the end | end distance to goal 3, min / median / max (m) | closest ever, median (m) | soft success prob at the end, median | last 50 steps: move (m/step), abs action xyz, action toward goal 3 |
|---|---|---|---|---|---|---|
| `mlp-s0` `ckpt-074999` | 49 | 2: 48, 1: 1 | 0.4079 / 0.4164 / 2.7551 | 0.4071 | 0.00 | 0.0015, 0.043, +0.002 |
| `gru-s2` `ckpt-074999` | 50 | 2: 48, 1: 2 | 0.4179 / 0.4292 / 2.9222 | 0.4171 | 0.00 | 0.0014, 0.041, -0.001 |
| `mlp-s1` `ckpt-052000` | 4 | 2: 4 | 0.3012 / 0.3030 / 0.3043 | 0.3005 | 0.45 | 0.0006, 0.005, -0.002 |

Distance to goal 3 at steps 100/150/200/300/450/600, first three timeouts of each save:
`mlp-s0`: 1350000 0.643, 0.413, 0.413, 0.413, 0.413, 0.412; 1350001 0.438, 0.424, 0.422, 0.425, 0.423, 0.424;
1350002 0.973, 0.416, 0.423, 0.424, 0.424, 0.425. `gru-s2`: 1350000 1.146, 0.442, 0.441, 0.44, 0.44, 0.44;
1350001 0.434, 0.429, 0.433, 0.43, 0.43, 0.43; 1350002 0.734, 0.435, 0.435, 0.435, 0.435, 0.435.
`mlp-s1` `ckpt-052000`: as in job 63363.

- **The final saves also stop short of goal 3 and hold, but farther out.** 48 of 49 (`mlp-s0`) and 48 of 50
  (`gru-s2`) timeouts pass goals 1 and 2, reach about 0.41 to 0.44 m from goal 3 by step 150 and stay there to
  step 600 (median end distance 0.416 and 0.429 m; the closest they ever get is within 1 mm of where they
  end). The other 1 and 2 timeouts stop before goal 2 (up to 2.76 and 2.92 m from goal 3).
- **The soft-success cause does not explain the final saves.** At 0.416 m the soft success probability of
  `imagine.py:107` is 0.0004, so the imagined episode does not "end" there and the time cost keeps running.
  That cause fits the 4 timeouts of `mlp-s1` `ckpt-052000` (0.301 to 0.304 m, probability 0.45) and the smoke
  runs, not the 290-of-300 finding.
- **Why the final saves hold at 0.41 to 0.44 m is not known.** Read from the code, not tested: goal 3 is not
  near a flight bound there, and none of the reward terms of `imagine.py:95-116` has a threshold at that
  distance (goal radius 0.300 m, clearance distance 0.3 m to obstacles, not to the goal). The stop distance
  moved outwards during training (0.30 m at `mlp-s1` 52 000, 0.41 to 0.43 m at 74 999 of two other runs); this
  compares different runs, so it is a lead, not a result.
- No code was changed. No fix is proposed here.

#### Candidate cause of the 0.41 to 0.44 m hover (2026-12-07, read from the code, NOT tested)

Checked by reading: the actor is deterministic in all four paths (imagined rollouts `policy_learner.py:58`,
GPU-sim collection `runner.py:152`, GPU-sim scoring `runner.py:78`, PyBullet `actor_policy.py:24`); no noise,
no observation clamp; the goal displacement is built the same way on the last leg; the training log counts
success by the same hard rule as scoring. So none of those explains the hover.

- **Candidate: the actor is pushed away from the soft success region.** The actor maximises
  `sum gamma^t * survival * reward + gamma^32 * V * survival` (`policy_learner.py:54-64`), and `survival` is
  multiplied by `1 - p_succ` each step (`imagine.py:107-109`). The +5 goal bonus has no gradient
  (`imagine.py:110,116`). So, to the gradient, a soft success only ends the episode and removes the future
  return; when that future return F (mostly the critic's V) is positive, each step near the goal costs
  `p_succ(d) * F`. The only pull inwards with a gradient is progress, 5 per metre, counted once. Balance over the
  32-step horizon: `5 = 32 * (p_succ / 0.015) * F`, so `p_succ = 0.0023 / F`: 0.41 m for F = 4, 0.44 m for
  F = 30. The stop distance moves only with log F, which would fit the near-equal distance over courses and
  runs, and a small or negative F would give the 0.30 m parking of `mlp-s1` 52 000.
- **Candidate for the 98 % training successes:** in training the actor is updated after every environment step
  (`runner.py:199-203`), so one training episode is flown by up to 600 successive actors, a score flight by
  one frozen actor. Not tested.
- Test written, not yet run on the cluster: `scripts/p12r/diag/hover_probe.py` (e49a102). It asks the saved
  actor for its action at the park state with only the goal distance changed (0.20 to 0.80 m). The candidate
  predicts an action away from the goal inside the park distance and toward it outside; an action near zero
  on both sides (a dead zone) would speak against it. It also prints `Policy/return` over training and the
  episode counters of the last 2000 iterations from `log.jsonl`. Locally run only with an all-zero actor and a
  random actor (2 courses) and a made-up log, so the numbers of a real parked flight are untested here.
  Result: below.

#### Cluster test of the candidate (2026-12-07, CPU job 63667, `hover_probe.py` as of e49a102)

Job 63667: `FLY exit=0`, cluster repo on dfb8a07; the cluster copy has the commit's sha256 with spaces, tabs and
newlines removed (`c54358dc...05e703ca`). 12 C courses per save (1350000 to 1350011). "Action toward goal 3" is
the saved actor's answer at the parked observation with only the goal distance d changed (a what-if on the
actor, not a flight); + is toward the goal, medians over the last-leg timeouts.

| save | outcomes (12) | last-leg timeouts | park distance, median (m) | sign change away -> toward, min / median / max (m) | action at d = 0.30 | at 0.36 | at 0.40 | at 0.44 | at 0.50 | at 0.60 |
|---|---|---|---|---|---|---|---|---|---|---|
| `mlp-s0` 20 000 | 12 timeout | 12 | 0.465 | 0.43 / 0.47 / 0.55 (none in 2) | -0.061 | -0.107 | -0.096 | -0.048 | +0.047 | +0.177 |
| `mlp-s0` 40 000 | 12 timeout | 11 | 0.421 | 0.41 / 0.43 / 0.45 | -0.387 | -0.266 | -0.104 | +0.069 | +0.269 | +0.438 |
| `mlp-s0` 60 000 | 12 timeout | 11 | 0.641 | 0.57 / 0.61 / 0.75 (none in 1) | -0.563 | -0.548 | -0.510 | -0.457 | -0.362 | -0.012 |
| `mlp-s0` 70 000 | 9 success, 3 timeout | 3 | 0.435 | 0.43 / 0.43 / 0.43 | -1.017 | -1.001 | -0.456 | +0.053 | +0.201 | +0.260 |
| `mlp-s0` 74 999 | 12 timeout | 12 | 0.417 | 0.41 / 0.41 / 0.43 | -0.939 | -0.598 | -0.191 | +0.161 | +0.240 | +0.264 |
| `gru-s2` 74 999 | 12 timeout | 12 | 0.428 | 0.43 / 0.43 / 0.43 | -0.539 | -0.364 | -0.183 | +0.085 | +0.466 | +0.584 |
| `mlp-s1` 52 000 | 11 success, 1 timeout | 1 | 0.303 | 0.31 | -0.016 | +0.216 | +0.328 | +0.401 | +0.497 | +0.671 |

Speed at the park state 0.007 to 0.023 m/s (medians); action toward the goal there -0.014 to +0.023.

Training log (`log.jsonl`, 7500 lines each, last iteration 74 990):

| run | `Policy/return` at 5 000 / 20 000 / 40 000 / 52 000 / 60 000 / 70 000 / 74 990 | episodes, iterations 72 990 to 74 990 | successes | timeouts | collisions | first-step successes |
|---|---|---|---|---|---|---|
| `mlp-s0` | 6.011 / 4.037 / 4.18 / 4.731 / 3.835 / 4.23 / 4.314 | 15 389 | 1 986 | 13 363 | 40 | 2 |
| `gru-s2` | 5.279 / 4.35 / 3.957 / 4.01 / 3.747 / 3.393 / 3.219 | 14 696 | 605 | 14 049 | 42 | 1 |

- **The saved actors push away from goal 3 when close to it.** In every save the action points away from the
  goal inside a certain distance and toward it outside, and the flights park where it changes sign (park
  distance and sign change agree within 0.03 m in all seven saves). It is not a dead zone: the two final saves
  command -0.94 and -0.54 (of a maximum 1) away from the goal at 0.30 m, the edge of the success radius.
  This is what the candidate predicted.
- **The size fits.** With the imagined return of about 4 the balance `p_succ = 0.0023 / F` gives 0.41 m; the
  final saves park at 0.417 and 0.428 m. `Policy/return` is a mean over sampled starts, not the value at the
  park state, so this is a rough agreement, not a measurement of F.
- **The training episodes of the main runs time out too.** In the last 2000 iterations 87 % (`mlp-s0`) and 96 %
  (`gru-s2`) of the GPU-sim training episodes are timeouts and 13 % and 4 % successes. The 98 % training
  success was read from the smoke run (`smoke3-mlp-s0`); it does not hold for the six S runs, so the "moving
  actor" candidate is not needed for them and stays untested.
- **Success is unstable from save to save.** `mlp-s0` 70 000 has 9 of 12 successes although its actor pushes
  away at full command inside 0.36 m; its three timeouts park at 0.435 m. A guess, not tested: the successes
  are flights that arrive fast enough to cross 0.300 m before the push stops them.
- **What is and is not shown.** Shown: the hover is a behaviour the actor learned (a push away from the last
  goal), present in MLP and GRU runs, with a size that fits the survival term. Not shown: that the survival
  term is what taught it; that needs a training run with that term changed.
- **Paper.** The paper's code multiplies the return by `survival = prod(1 - term_prob)` too, but its
  `term_prob` models only failures (tracking error over a threshold, `.claude/upstream-semantics.md` lines
  391-460); motion tracking has no success ending. Folding the soft goal success into the same `term_prob`,
  with a goal bonus that has no gradient, is this project's adaptation to navigation (`imagine.py:107-116`),
  not something the paper prescribes.
- No code was changed. No fix is proposed here.

### Step 3: early-snapshot scoring (2026-12-07, GPU jobs 63264 to 63269)

All six were requeued once by Slurm before writing any output (`scontrol show job 63264`: `Restarts=1`,
`JobState=CONFIGURING`; no `p12r-gpu-6326*.out` file existed at that time).

`sacct -X` afterwards: 63265 to 63269 COMPLETED, exit 0:0, elapsed 00:29:18 / 00:29:35 / 00:29:21 / 00:30:01 /
00:29:36. 63264 (`mlp-s0`) was not in that listing; `mlp-s0` was submitted again as job 63604 (`--time=00:45:00`).
Read by the user later on 2026-12-07:

- Jobs 63265 to 63269: each output file has `SNAPS scored 18` and `GPU exit=0`.
- `score.json` count per run: `mlp-s1`, `mlp-s2`, `gru-s0`, `gru-s1`, `gru-s2` 18 each. **Five of six runs pass.**
- Job 63264 (`mlp-s0`): `sacct -X` gives CANCELLED, exit 0:0, elapsed 00:00:00; it has no output file and used
  no GPU time.
- Job 63604 (`mlp-s0`, submitted again): RUNNING at that reading, elapsed 00:25:45; `mlp-s0` had 15 of 18
  `score.json` files. No `p12r-gpu-63604.out` line matched yet. **`mlp-s0`: pending the end of 63604**
  (`SNAPS scored`, `GPU exit=0`, count 18).
- GPU time of step 3 from the elapsed times: the five finished jobs 2.46 GPU-h (147.85 min); 63604 at most 0.75.

Read by the user after job 63604 ended (2026-12-07):

- `p12r-gpu-63604.out` has `SNAPS scored 18` and `GPU exit=0`; `sacct -X`: COMPLETED, elapsed 00:29:12
  (0.49 GPU-h; step 3 in total 2.95 GPU-h from the elapsed times).
- `ls $R/mlp-s0/snap-*/score.json | wc -l` gives 18. **Step 3 passes for all six S runs.**
- Step 5 preconditions read at the same time: `ls $W/select` shows the six files `gru-s0.json` … `mlp-s2.json`;
  `ls $W/final` shows nothing (no earlier `FINAL.json`).
- Step 6 (final test in PyBullet) submitted by the user with the run-sheet line: job 63732. Result below.

### Step 6: final test in PyBullet (2026-12-07, CPU job 63732, courses 1430000–1430149, flown once)

Output of `grep -E "^FINAL|FLY exit" p12r-fly-63732.out`, pasted by the user after the job ended. It ends
with `FINAL pybullet rows 24/24` and `FLY exit=0`; all 24 rows say `(flown)`, none copied. **Step 6 passes.**

Success out of 150 courses (mean goal progress in brackets):

| Run | final save | best on C | median of last 3 |
|---|---|---|---|
| S-mlp s0 | 1 (0.9013), ckpt-074999 | 63 (0.9552), ckpt-004000 | 2 (0.9129), ckpt-072000 |
| S-mlp s1 | 0 (0.8146), ckpt-074999 | 131 (0.9854), ckpt-052000 | 4 (0.8782), ckpt-068000 |
| S-mlp s2 | 9 (0.8715), ckpt-074999 | 50 (0.9636), ckpt-016000 | 0 (0.8916), ckpt-064000 |
| S-gru s0 | 1 (0.9051), ckpt-074999 | 90 (0.9756), ckpt-036000 | 5 (0.8959), ckpt-064000 |
| S-gru s1 | 0 (0.8812), ckpt-074999 | 113 (0.9822), ckpt-008000 | 0 (0.8836), ckpt-072000 |
| S-gru s2 | 0 (0.9018), ckpt-074999 | 92 (0.9563), ckpt-004000 | 76 (0.9381), ckpt-064000 |
| P-gpu s0 | 129 (0.9178), ckpt-000307200000 | – | – |
| P-gpu s1 | 136 (0.9411), ckpt-000307200000 | – | – |
| P-gpu s2 | 141 (0.9624), ckpt-000307200000 | – | – |
| P-sim s0 | 139 (0.9650), ckpt-final | – | – |
| P-sim s1 | 140 (0.9686), ckpt-final | – | – |
| P-sim s2 | 136 (0.9508), ckpt-final | – | – |

Pooled over the three seeds (of 450): S-mlp final 10 (2.2 %), best on C 244 (54.2 %), median of last 3
6 (1.3 %); S-gru final 1 (0.2 %), best on C 295 (65.6 %), median of last 3 81 (18.0 %); P-gpu 406 (90.2 %);
P-sim 415 (92.2 %).

Reading, limited to what these lines show: the final S saves almost never succeed on the final-test courses
although their mean goal progress is 0.81 to 0.91, in line with the end-of-course timeouts seen on C. These
lines do not give the outcome breakdown, so the share of timeouts near goal 3 on these courses is not known
from them. The predictions table comes from step 8 (`final_part2.py`), after step 7.

### Step 7: final test in the GPU simulator (2026-12-07, GPU job 63795, same courses 1430000–1430149)

Output of `grep -E "^FINAL|GPU exit" p12r-gpu-63795.out`, pasted by the user after the job ended. It ends
with `FINAL gpusim rows 12/12` and `GPU exit=0`; all 12 rows say `(flown)`. **Step 7 passes.**

The job was submitted after the cluster repo was pulled to 9d14f6d (the variant N commit), not on dfb8a07
like step 6. That commit changes training only, and the switched-off path is pinned bit-identical by test.
Slurm requeued the job three times before it ran (A100 nodes slow to boot); it was never resubmitted.

Final saves only, success out of 150 courses (mean goal progress in brackets), with the PyBullet row of
step 6 beside it:

| Run | GPU simulator | PyBullet (step 6) | goal-progress difference |
|---|---|---|---|
| S-mlp s0 | 3 (0.8972) | 1 (0.9013) | 0.0041 |
| S-mlp s1 | 1 (0.8147) | 0 (0.8146) | 0.0001 |
| S-mlp s2 | 9 (0.8763) | 9 (0.8715) | 0.0048 |
| S-gru s0 | 2 (0.9010) | 1 (0.9051) | 0.0041 |
| S-gru s1 | 0 (0.8771) | 0 (0.8812) | 0.0041 |
| S-gru s2 | 0 (0.9036) | 0 (0.9018) | 0.0018 |
| P-gpu s0 | 133 (0.9496) | 129 (0.9178) | 0.0318 |
| P-gpu s1 | 132 (0.9269) | 136 (0.9411) | 0.0142 |
| P-gpu s2 | 138 (0.9598) | 141 (0.9624) | 0.0026 |
| P-sim s0 | 138 (0.9580) | 139 (0.9650) | 0.0070 |
| P-sim s1 | 139 (0.9732) | 140 (0.9686) | 0.0046 |
| P-sim s2 | 139 (0.9578) | 136 (0.9508) | 0.0070 |

Pooled over the three seeds (of 450) in the GPU simulator: S-mlp 13 (2.9 %), S-gru 2 (0.4 %), P-gpu 403
(89.6 %), P-sim 416 (92.4 %). In PyBullet the same saves gave 10, 1, 406 and 415.

Reading, limited to what these lines show: the two simulators agree on every final save. The largest
difference in mean goal progress is 0.0318 (P-gpu s0), under the 0.05 limit of prediction 5. That
comparison is worked by hand here from the two pastes; the pass or fail of prediction 5 is decided by
`final_part2.py` in step 8, not by this table.

### Step 8: predictions 2 to 5 (CPU job 64329 on 9d14f6d, pasted by the user 2026-12-08)

`sacct`: 64329 COMPLETED, 00:00:23, exit 0:0. Full output of `cat p12r-fly-64329.out` pasted by the user; it
ends with `FLY exit=0`. The tool (`final_part2.py`) flies nothing: it reads the saves' scores, the picks of
step 4 and the final-test rows of steps 6 and 7, and wrote `/scratch/$USER/p12r/final/part2.json`. No line
`P3 GPU-sim result is UNSUPPORTED` was printed, so the plan T17 fallback (extra flights on C) is not needed.

All four predictions are on mean goal progress (gp), as registered in spec section 6. They are not success
counts: on the same final saves S-mlp succeeds on 10 of 450 final-test courses and S-gru on 1 of 450 (step 6),
because most flights park near the last goal with high gp. A PASS below is a statement about gp only.

| Prediction (spec 6) | Tool's line | Result |
|---|---|---|
| 2. No collapse: S-mlp final within 0.10 of its best_on_c save, final-test gp, at least 2 of 3 seeds | `P2 no collapse: PASS (2 of 3 seeds within 0.10)` | PASS |
| 3. Sample efficiency: median transitions to 0.90, S-mlp lower than P-gpu | `P3 0.9 S-mlp vs P-gpu (the prediction): PASS` | PASS |
| 4. GRU vs MLP: median final gp within ±0.10 | `P4 GRU vs MLP: median S-gru 0.9018 - median S-mlp 0.8715 = +0.0304 (limit 0.10): PASS` | PASS |
| 5. Sim-to-sim gap: every final save within 0.05 | `P5 sim-to-sim gap (limit 0.05): PASS failures: none` | PASS |

Prediction 2, final-test gp in PyBullet:

| Seed | final (`ckpt-074999`) | best_on_c | difference | within 0.10 |
|---|---|---|---|---|
| s0 | 0.9013 | 0.9552 (`ckpt-004000`) | 0.0539 | yes |
| s1 | 0.8146 | 0.9854 (`ckpt-052000`) | 0.1708 | no |
| s2 | 0.8715 | 0.9636 (`ckpt-016000`) | 0.0921 | yes |

Every final save is below its best_on_c save; s2 passes with 0.008 to spare. The tool's "C se" of the
best_on_c saves: 0.0041, 0.0014, 0.0134.

Prediction 3, transitions to the crossing (first save at or above the threshold whose next save is too), on
the GPU-simulator curves; wall-clock seconds in brackets, reported without a prediction:

| Arm | 0.90: s0 | s1 | s2 | median | 0.95 (report only): s0 | s1 | s2 | median |
|---|---|---|---|---|---|---|---|---|
| S-mlp | 4 919 296 (1647) | 1 232 896 (531) | 823 296 (429) | 1 232 896 | 8 196 096 (2617) | 28 676 096 (8404) | 2 461 696 (912) | 8 196 096 |
| S-gru | 1 642 496 (692) | 2 871 296 (1025) | 2 871 296 (1051) | 2 871 296 | 5 738 496 (2059) | 12 292 096 (3914) | 12 292 096 (4050) | 12 292 096 |
| P-gpu | 2 461 696 (444) | 2 461 696 (439) | 2 461 696 (443) | 2 461 696 | 2 461 696 (444) | 2 871 296 (500) | 2 871 296 (505) | 2 871 296 |
| P-sim (phase 12 saves) | 735 536 (600) | 1 400 000 (1131) | 1 000 000 (768) | 1 000 000 | 800 000 (656) | 1 800 000 (1478) | 1 157 248 (900) | 1 157 248 |

What the lines show beside the PASS of prediction 3:
- At 0.90 S-mlp's median is half of P-gpu's (1.23 M against 2.46 M transitions). The S-mlp seeds spread from
  0.82 M to 4.92 M; seed 0 alone is above P-gpu. All three P-gpu seeds cross at the same save (raw 2 555 904).
- At 0.95 (report only) the tool prints `FAIL`: S-mlp's median is 8.20 M against P-gpu's 2.87 M.
- S-gru's median at 0.90 (2.87 M) is above P-gpu's. Prediction 3 names S-mlp only.
- P-sim's median (1.00 M at 0.90, 1.16 M at 0.95) is lower than S-mlp's at both thresholds. Its save
  spacing differs from the other arms, and it was not part of the prediction.
- In wall-clock time to 0.90 the medians are P-gpu 443 s, S-mlp 531 s, P-sim 768 s, S-gru 1025 s: S-mlp is
  not faster than P-gpu in time.
- Save spacing limits all of this (spec 6: 409 600 transitions early, then 4.096 M).

Prediction 5: the twelve differences (PyBullet minus GPU simulator) lie between −0.0317 (P-gpu s0) and
+0.0143 (P-gpu s1); they match the hand-worked table of step 7.

### Step 9: results on the local machine (2026-12-08)

Three archives made on the cluster and downloaded by the user with the Jupyter file browser into the local
`runs/phase12r/` (git-ignored):

| File | Bytes | Contents | Check |
|---|---|---|---|
| `p12r-part2-small.tgz` | 28 167 329 | `final/` (`FINAL.json`, `part2.json`), `select/` (six files), `psim/c`, and `score.json`, `wm_heldout.json`, `meta.json`, `log.jsonl` of the 15 run folders and of `diag-mlp-s0-nosucc` | opens; unpacked into `runs/phase12r/part2-small/`; no checksum compared with the cluster |
| `p12r-out-files.tgz` | 30 509 | 34 job output files (`p12r-gpu-*.out`, `p12r-fly-*.out`) | opens; unpacked into `runs/phase12r/out-files/`; no checksum compared |
| `p12r-part2-weights.tgz` | 20 316 559 061 | 5001 entries: `mlp-s0..2`, `gru-s0..2`, `ppo-s0..2`, `ppo-snap-s0..2`, without `resume*.pt` | read to the end locally (`tar -tzf` exit 0); sha256 `37eda3b1…e7bf36` on the PC and the same on the cluster (pasted by the user); left packed |

The size is twice the run sheet's estimate of about 10 GB. Not in the output archive: the output files of
jobs 63788 (the variant N diagnostic) and 63264; their figures above come from the user's pastes.

### Variant N diagnostic submitted (2026-12-07, spec section 12)

- Cluster repo pulled to 9d14f6d (`git log --oneline -1` pasted by the user).
- Control saves scored: `ls $R/mlp-s0/ckpt-00{3,4,5,6,7,8}000/score.json` lists all six files.
- Submitted by the user: `sbatch --time=03:45:00 scripts/p12r/hpc/train.sbatch mlp 0 8000 $R/diag-mlp-s0-nosucc nosucc`
  -> job 63788. Result: see "Variant N diagnostic: reading" below.
- Step 7 (final test in the GPU simulator): no output received yet at this point.
- Start confirmed (pasted by the user, 2026-12-07 evening): `TRAIN arm=mlp seed=0 N=8000
  out=/scratch/ys4035/p12r/runs/diag-mlp-s0-nosucc limit=3:45:00 wall_limit_s=11700
  commit=9d14f6d618c56a6d6ad0aa6e662dc0f4da919a0b`, `TRAIN variant=nosucc flags=--no-success-term`,
  `NVIDIA A100-SXM4-40GB`, partition `c12m85-a100-1`, node b-19-21, `progress before: 0`. `squeue` at that
  moment: 63788 running, 6:25 elapsed; 63795 (step 7) still pending on priority, no output file yet.

### Variant N diagnostic: reading (2026-12-07, job 63788, spec section 12)

Job 63788: COMPLETED, 02:51:17, exit 0:0 (`sacct`, pasted by the user). `meta.json` of `ckpt-007999` shows
`no_success_term: True` (the only switch in the cfg of commit 9d14f6d). All figures below were pasted by the
user from the cluster and come from the `score.json` written at each save: 50 score courses
(1350000–1350049) in the GPU simulator. Parked = timeout with gp >= 0.90.

| Save | Diagnostic (no success term): success / collision / timeout / parked | gp mean | Control `mlp-s0`: success / collision / timeout / parked | gp mean |
|---|---|---|---|---|
| 3000 | 50 / 0 / 0 / 0 | 1.000 | 30 / 0 / 20 / 19 | 0.984 |
| 4000 | 50 / 0 / 0 / 0 | 1.000 | 19 / 0 / 31 / 28 | 0.966 |
| 5000 | 50 / 0 / 0 / 0 | 1.000 | 27 / 1 / 22 / 19 | 0.973 |
| 6000 | 50 / 0 / 0 / 0 | 1.000 | 33 / 1 / 16 / 16 | 0.977 |
| 7000 | 49 / 0 / 1 / 1 | 0.999 | 21 / 0 / 29 / 13 | 0.912 |
| 7999 (control: 8000) | 50 / 0 / 0 / 0 | 1.000 | 9 / 0 / 41 / 40 | 0.968 |

**Verdict by the rule fixed before the run: parking removed in the first 8000 iterations.** Six of six saves
have >= 40 successes and <= 5 parked (the rule asks for five of six). The control over the same iterations
has 9 to 33 successes and 13 to 40 parked per save.

Logged scalars (`log.jsonl`, one line every 10 iterations, so the diagnostic's last line is iteration 7990
and neither run has a line at 7999):

| Iteration | Diagnostic `Policy/term_prob` | `Imag/final_reached` | `Imag/final_dist_after` (m) | Control `Policy/term_prob` |
|---|---|---|---|---|
| 1000 | 0.0001 | 0.2268 | 0.5294 | 0.0178 |
| 3000 | 0.0 | 0.3748 | 0.4881 | 0.1555 |
| 5000 | 0.0 | 0.3875 | 0.5303 | 0.1108 |
| 7000 | 0.0001 | 0.4148 | 0.6431 | 0.1863 |

The control has no `Imag/` keys (they are logged only with a switch on).

**What this does and does not show.**
- It supports the cause named in section 12: with the soft success term taken out of `term_prob`, the same
  arm, seed, pools and settings stop parking over iterations 3000 to 8000.
- One seed, 8000 of 75000 iterations (11 %). The table above is from the GPU simulator on the 50 score
  courses; the only PyBullet flights are the probe's 50 on the last save (below). The 0.41 m hover of the
  main runs appeared only from 20 000 iterations on. Whether the result holds at full length is what the two
  long runs of section 12 (addition 5) would test.
- Not explained: in imagination the mean distance to goal 3 at the end of the horizon, over rollouts that
  reached it, is 0.49 to 0.64 m and is not falling. No conclusion is drawn from it.
- The two probes on `ckpt-007999` (section 12 asks for them whatever the verdict), CPU jobs 64698
  (`park_probe.py`) and 64699 (`hover_probe.py`), cluster repo on 9d14f6d, both `FLY exit=0`, pasted by the
  user 2026-12-07. Both fly in PyBullet on C courses (already spent).
  - `park_probe.py`, 50 C courses (1350000–1350049): `outcomes={'success': 50}`, timeouts 0, so there is
    no parked flight to describe (the distance lines print `nan`). Successes: 110 steps (median), move in
    the last step 0.0975 m (median).
  - `hover_probe.py`, 12 C courses (1350000–1350011): `outcomes={'success': 12}`, last-leg timeouts 0, so
    the what-if on the actor has no observation to start from and prints nothing.
  - So the park distance and the direction of the actor's push are not measured for this save: nothing parked.
    This is the only PyBullet evidence for the variant: 50 of 50 on one save of one seed.

**Consequence for section 13.** The condition of the approval (rent only if the verdict is "parking removed")
is met. No instance has been ordered.

## T18: method vs paper (draft, written while the T16 runs are in flight)

Draft of 2026-12-06. The "SuperMimic" column is a one-line summary; the full upstream citations (file and
line in `github.com/HybridRobotics/supermimic` at `5fb92297ab4f`) are in spec §3.1 and are not repeated here.
The "Ours as realised" column gives the value in the code on `cca0cd4` (the commit the 9 runs train on) with
`file:line`, and the measurement where this document has one. Paths are relative to `dreamnav/supermimic/`
unless they start with another folder. Status values: **identical**, **scale**, **TASK** (adaptation forced
by the task), **ours** (our addition); "disclosed" marks a difference from the spec's "Ours" column, listed
again below the errata table.

**Outer loop**

| # | Item | SuperMimic | Ours as realised | Status |
|---|---|---|---|---|
| L1 | Iteration | One sim step of all envs, then train if `Ratio` fires; training blocks collection | `run()`: `collect()` then `ratio(it)` rounds, in one loop (`runner.py:194–203`); one 10 Hz navigation step of all envs per iteration | identical |
| L2 | Env count | 4096, MuJoCo Warp, one GPU | `n_envs = 4096` (`runner.py:38`), the Part 1 torch simulator in fp32, one A100-SXM4-40GB per run (T16). Peak memory reserved in the A100 probe: 25.7 GB (S-mlp), 26.6 GB (S-gru) of 39.5 | identical (sim: Part 1) |
| L3 | Collection actor | Deterministic fp32 actor, no action noise | `self.actor(policy_obs, policy_obs[:, 41:44]).float()` with no autocast and no noise (`runner.py:152`) | identical |
| L4 | Replay | Circular FIFO, 1000 steps per env; raw action, prev_action, flags, context | `ReplayBuffer(n_envs, 1000)` (`replay.py:18`, `runner.py:41`) = 4 096 000 rows. Fields: 20-d sim state, raw action, prev_action, layout_index, goal_index, tracker leg and arc, terminated, truncated (`replay.py:5–8`). `resume.pt` is 716 MB (T14) | identical |
| L5 | Training cadence | `Ratio`, replay_ratio 16 → 0.4 rounds per iteration at 4096 envs | `Ratio(4096 / 10 / 2048 / 8 * 16)` = 0.4 (`ratio.py:5`). Measured: 1194 rounds in 3000 iterations (smokes 1, 1b, 4). The `ratio == 0` and `ratio < 0` branches of upstream are left out (unused at 0.4; T10) | identical |
| L6 | Warm-up | Train once 8 transitions per env exist; `Ratio`'s first round is skipped | A round is skipped while `replay.num_transitions < 8` (`runner.py:200–202`, `wm_horizon = 8` at `runner.py:47`); `Ratio` returns 1 on its first call (`ratio.py:11–13`) | identical |
| L7 | One round | 10 world-model batches, 1 policy batch, then the critic fit | `train_round()`: 10 WM batches (`runner.py:45`, `:174–175`), then one `PolicyLearner.update` = 1 actor step and the critic fit (`runner.py:184`, `policy_learner.py:44–85`) | identical |

**World model**

| # | Item | SuperMimic | Ours as realised | Status |
|---|---|---|---|---|
| W0 | Sim context / DR | Dynamics, critic and replay carry sim_ctx; three DR events | No context input and no DR: the dynamics input is `[state_norm(rep), action_norm(a·scale)]` only (`nets.py:33`) | TASK (Q6 a) |
| W1 | Network | MLP (2048, 2048, 2048), Linear → LayerNorm → GELU, bf16 autocast | S-mlp: `build_mlp(15 + 4, (2048, 2048, 2048), 10)` (`nets.py:12–19`, `:25–30`, `runner.py:50`), bf16 autocast on CUDA (`nets.py:34`). S-gru (A5; spec §4): encoder 15 → 128 → 64 (SiLU), GRU 68 → 128, linear head → 10 (`nets.py:47–49`), bf16 autocast (`nets.py:53`); bf16 GRU forward + backward finite on the 4090 and the A100 (T13, T14) | identical (S-mlp); ours (S-gru core) |
| W2 | Input normalisation | rsl_rl `EmpiricalNormalization`, updated from every collected sim step | Port in `normalization.py`: eps 1e-2 added to the std (`:9`, `:17`), update only in training mode (`:21`), the running mean/var formula (`:23–30`). No separate `std` buffer: `forward` takes `sqrt(var)`, the same number. Updated once per collected step and never from imagined data (`runner.py:164–167`). Action scale (0.8, 0.8, 0.4, 0.6) (`nets.py:9`) | identical |
| W3 | State | gencoord `[z, g_b, v_b, w_b, qj, vj]`, xy and yaw as pose | 15-d rep `[z, g_b 3, v_b 3, w_b 3, wrap(yaw_target − yaw), integral_rpy_e[2], (rpy − last_rpy) 3]`, pose = xyz + quaternion + yaw_target (8-d aux) (`rep.py:14`, `:42–61`, `:86–94`) | TASK |
| W4 | Prediction | Acceleration-level residual, semi-implicit pose integration with c = (dec+1)/(2·dec) | 10-d residual `[Δv_b, Δw_b, Δint_yaw, Δ(rpy − last_rpy)]`; pose integrated with `C_SUB = 25/48` (`rep.py:15`, `:78–79`); yaw_target closed form, 6 steps of `clip(a3)·0.6/60` (`rep.py:80–81`, `nets.py:36`). **T3 c check** (true deltas, 819 200 transitions per policy): position RMS 0.00576 m (random) / 0.00299 m (P-sim) at 25/48, against 0.00616 / 0.00329 at 1/2 and 0.02016 / 0.01070 at 1; criterion met. Orientation RMS 0.0693 / 0.0526 rad at 25/48, above the 0.02 nominal (report-only): the orientation loss has a floor a perfect delta predictor cannot remove. Yaw-target closed form: max error 2.86e-6 / 1.43e-6, fails the 1e-6 bound as written, passes 5e-6 (fp32 rounding) | TASK |
| W5 | Loss | Rollout over k = 8 frames (7 predicted steps), width-weighted group MSE | 7 open-loop steps from frame 0 (`wm_learner.py:21–29`), loss = Σ(mse·w·width)/Σ width (`wm_learner.py:35–37`). Groups (name, width, nominal): root_pos 3, 0.01; root_ori 9 (rotation matrix × √0.5), 0.02; int_yaw 1, 1.0; drpy 3, 0.01 (`rep.py:16`, `:97–103`); weight = 1/nominal² = 1e4, 2500, 1, 1e4 (`wm_learner.py:15`; T8). No direct term on v_b, w_b, z, g_b | identical + TASK (T2) |
| W6 | Window validity | No done in frames 0..L−2 | Same rule (`replay.py:55–58`) | identical |
| W7 | Learned heads | None; reward, observation, termination analytic | None. `ImaginedEnv.step` computes reward, observation and termination probability from the predicted state and the layout (`imagine.py:88–122`) | identical |
| W8 | Optimiser | Muon on hidden Linear weights, Adam (0.9, 0.999) on the rest, lr 2e-4, clip norm 1.0 | `build_optimizers` (`optim.py:7–23`): Adam lr 2e-4, betas (0.9, 0.999); Muon lr 2e-4, weight decay 0.1, momentum 0.95, Nesterov, `match_rms_adamw`. Clip by norm 1.0 (`wm_learner.py:47`). In S-gru only the encoder is an `nn.Sequential` and it has two Linears, so no weight goes to Muon and everything is on Adam (`nets.py:47–49`, `optim.py:14`) | identical |
| W9 | Batch | 10 × 2048 windows | `wm_batches = 10`, `wm_batch = 2048` (`runner.py:45–46`) | identical |

**Policy (actor)**

| # | Item | SuperMimic | Ours as realised | Status |
|---|---|---|---|---|
| P1 | Network | Goal encoder (2048, 1024, 512, 256) → 32 with tanh; decoder same widths on [z, obs]; no output squash | `MultiEncoderAE`: encoder 3 → (2048, 1024, 512, 256) → 32, tanh; decoder 32 + 44 → same widths → 4, no squash (`nets.py:60–72`, `runner.py:51`). One task, so no latent-BC term | identical |
| P1b | Action clip | None; dynamics and replay use the raw action | Dynamics and replay get the raw action (`runner.py:152–154`, `imagine.py:94`); the reward and the yaw-target use `clip(a, −1, 1)` (`imagine.py:91`, `:112`, `nets.py:36`); the simulator clips as the env does | TASK (T8) |
| P2 | Actor obs | `rep_state`, history 1, no noise | The 44-d env observation: 32 lidar rays, world v, euler, world ω, subgoal − pos; history 1, no noise (`imagine.py:82`) | TASK (T3) |
| P2b | Actor normalisers | obs normaliser + one goal normaliser, updated from collected steps only | `obs_norm` (44) and `goal_norm` (3) (`nets.py:65–66`), updated in `collect` only (`runner.py:166–167`) | identical |
| P3 | Goal / reference advance | 10 reference frames, advance one per step | Goal input = the subgoal vector `obs[41:44]` (`runner.py:152`, `imagine.py:86`). In imagination the goal index advances when d < `goal_radius` 0.3 m, hard and without gradient (`imagine.py:111`, `:121`); the subgoal arc is tracked from the detached position (`imagine.py:76–80`). The 5·reached bonus has no gradient (`imagine.py:116`) | TASK (T9) |
| P4 | Distribution | Deterministic, no entropy term | Same: loss = −mean(return) (`policy_learner.py:66`) | identical |
| P5 | Imagination | Detached start; BPTT through dynamics, reward, termination and obs, including the action-rate term; bf16 in imagination, fp32 in collection; WM frozen | Start detached (`imagine.py:40–47`); the carried last action is not detached (`imagine.py:120`); actor under bf16 autocast (`policy_learner.py:57–58`), dynamics under its own (`nets.py:34`, `:53`); dynamics and critic frozen with `requires_grad_(False)` (`policy_learner.py:52–53`). Clearance gradient = the envelope gradient `soft_clearance` and the lidar = `lidar_ranges_grad` (T6: 100 % of poses under 5 % relative error against finite differences; lidar 99.9 %). Disclosed: the GRU submodule stays in training mode during the actor step because cuDNN refuses an RNN backward in eval mode (`policy_learner.py:49–51`; no dropout, same maths; T13 finding 2) | identical |
| P6 | Horizon, starts | H = 32, B = 4096, uniform starts from the buffer | `horizon = 32`, `policy_batch = 4096` (`runner.py:48–49`), starts `replay.sample(1, 4096)` (`runner.py:183`). S-gru: `sample_causal(6, 4096)`, 5 burn-in frames, teacher-forced, under `no_grad` (`runner.py:28`, `:179`, `imagine.py:50–59`). Imagined steps per round 131 072; 156 499 968 in the 3000-iteration smokes | identical |
| P7 | Return | Σ γ^t·S_t·r_t + γ^H·S_H·clamp(V, max = v_max); critic frozen | `policy_learner.py:61–65`, clamp at `V_MAX` (`:64`) | identical |
| P8 | γ | 0.99 | 0.99 (`policy_learner.py:30`) | identical |
| P9 | Optimiser | Muon on hidden Linear weights, Adam (0.9, 0.95) on the rest, lr 2e-4, clip norm 1.0 then value 0.1 | `build_optimizers([actor], 2e-4, betas=(0.9, 0.95))` (`policy_learner.py:38`), `max_norm=1.0, clip_value=0.1` (`policy_learner.py:67`, `optim.py:32–34`) | identical |
| P10 | LR schedule | None in code | None | identical |

**Critic**

| # | Item | SuperMimic | Ours as realised | Status |
|---|---|---|---|---|
| C1 | Network | MLP (256, 128) → 1, input not normalised | `build_mlp(53, (256, 128), 1)` (`nets.py:75–77`, `runner.py:52`), no input normalisation. Input 53 = rep 15 + body-frame subgoal 3 + lidar 32 + goal-index one-hot 3 (`imagine.py:83–85`). The one-hot and the body frame are not in spec C1 (E10, E14) | TASK (T6); one-hot: ours, disclosed |
| C2 | Target | GAE with soft dones, λ = 0.95, current critic under `no_grad`, no target net | `gae_returns(γ 0.99, λ 0.95)` on termination probabilities, under `no_grad` (`policy_learner.py:10–24`, `:70–76`) | identical |
| C3 | Clamp | v_max = 10, max side only, on the bootstrap and the GAE targets | `V_MAX = 560.0` (`policy_learner.py:7`), max side only, on the bootstrap (`:64`) and the targets (`:76`). As the spec discloses, a realistic V is about 65, so the clamp is not expected to bind. Whether it ever bound in the six S runs: not logged per sample. The logged `Policy/return` (one value every 10 iterations) peaks at 13.9 to 21.0 across the six runs, far below 560 | TASK |
| C4 | Fit | 5 epochs × 4 minibatches over H·B samples, one permutation reused, Muon + Adam (0.9, 0.999), lr 2e-4, clip norm 1.0 | One permutation from a CPU generator, remainder dropped, 5 × 4 steps (`policy_learner.py:79–84`); `build_optimizers([critic], 2e-4)` (`policy_learner.py:39`), clip norm 1.0 (`:84`) | identical |

**Reward, termination and resets**

| # | Item | SuperMimic | Ours as realised | Status |
|---|---|---|---|---|
| R1 | Reward | Analytic tracking reward × dt | 5·progress − 20·p_coll − 0.03·‖Δclip(a)‖² − 0.1·max(0, 0.3 − min lidar) − 0.01 + 5·reached, no dt factor (`imagine.py:112–116`; weights `dreamnav/config.py:36–42`) | TASK (T4) |
| R2 | Termination | `sigmoid((max(h/0.25, tilt/0.8) − 1)/0.05)` | `p_succ = σ((1 − d_final/0.3)/0.05) · (goal_index ≥ 2)` (`imagine.py:13`, `:107–108`; the leg gate is E13). `p_contact = σ((DELTA − cl)/s)`, `p_bounds = σ(m/s)` with s = 0.01 m, DELTA 0.0039, contact shrink 0.0012, bounds 3.96 / W − 0.04 / 0.08 / 2.96 (`imagine.py:12`, `:99–105`, `runner.py:55`, `dreamnav/gpusim/geometry.py:37–38`). The spec's "softness 0.05" holds for `p_succ` only; the collision terms use the E2 form. **T6 probe C** at s = 0.01: mean p_coll 0.674 on the 565 collided steps, 7.7e-5 on the others, Brier 8.6e-5 (819 200 P-sim transitions) | TASK (T4, T5); collision form disclosed (E2) |
| R3 | Imagined resets | None within H | None (`imagine.py:19–21`) | identical |
| R4 | Sim reset sampler | Return-based sampler over 1 s bins: explore 0.5, keep 0.1, softmax(−25·V/v_max), γ 0.99, horizon 20, memory 256 | `ReturnSampler(v_max 560, γ 0.99, horizon 20, memory 256, steepness 25, explore 0.5, keep 0.1)` (`reset_sampler.py:50–51`, `:125–129`); bin = 0.8 m of route arc (`reset_sampler.py:4`); reset to zero velocity, level attitude, PID zero (`dreamnav/gpusim/sim.py:117–134`). Used by S-mlp, S-gru (`runner.py:120–121`) and P-gpu (`ppo_gpu.py:130`). **A15 (amendment):** starts within the goal radius of their leg's goal or past the route end are drawn again (`reset_sampler.py:145–165`). Before the fix 2.09 % of sampler starts succeeded on step 1 and 6.11 % / 6.38 % took a bonus on step 1 (smokes 1 and 4); after it 0.01 % and 0.09 % / 0.13 % (smokes 1b and 3). Sampler tensors are float64 (upstream float32). Draw cost 4.2 ms = 1.7 % of a collect on the A100 | TASK (Q4 a); redraw: A15 |
| R5 | Episode | 10 s at 50 Hz | 600 steps at 10 Hz (`dreamnav/config.py:28`) | TASK |

**Checkpoints, seeds and training length**

| # | Item | SuperMimic | Ours as realised | Status |
|---|---|---|---|---|
| K1 | Checkpoint | Save every 1000 iterations from 0 | `save_interval = 1000` (`runner.py:42`, `:213`) **plus the last iteration** (user-approved 2026-12-06): 76 saves per S run at N = 75000, last = `ckpt-074999`. Each save is scored in the GPU simulator on the 50 C courses 1350000–1350049 (`runner.py:30`, `:67`). Added: actor-only snapshots every 100 iterations up to 2000 (`runner.py:43–44`, `:215`), 18 per S run. P-gpu saves at the matching transition counts, 76 per run, plus 18 early counts per seed from the short re-runs | identical; last-iteration save and snapshots: ours, disclosed |
| K2 | Seeds | No seed field | Seeds 0, 1, 2 per arm, 9 runs. Disclosed: a seed does not fix a run on this cluster — two same-seed S-mlp jobs on two A100 nodes differ from iteration 20 on (smoke 1b vs smoke 3) | ours |
| K3 | Length | 320k iterations = 1.31B transitions | **N = 75000 iterations = 307 200 000 transitions per run, 23.4 % of the paper's length** (see the budget section) | scale (Q2), disclosed cap (E11) |
| K4 | Speed tricks | CUDA graphs, torch.compile, `small_matmul` | `torch.compile` on the world model's `rollout` and `loss` (`wm_learner.py:17–19`) and on the critic (`policy_learner.py:42`). **The actor is not compiled** (`policy_learner.py:41`): compiled against eager it gave gradient cosine 0.726 (S-mlp) / 0.901 (S-gru) and relative grad-norm 0.199 / 0.109 on the 4090, against the tolerance cosine ≥ 0.999, rel loss ≤ 1e-3, rel grad-norm ≤ 1e-2 (T13). With the production set the A100 passes all six lines: WM rel loss 5.57e-5 (mlp) / 1.96e-4 (gru), rel grad-norm 1.64e-4 / 1.81e-4, critic 9.67e-8 / 6.32e-8, actor 0 / 0, cosine 1.000000 (job 59613). No CUDA graphs. bf16 autocast reproduced | identical for WM and critic; actor eager: disclosed |

### Errata E1–E14 and D1: decision and outcome

Line numbers in the last column are lines of this file at 29b57e7.

| # | Item | Decided | Realised outcome | Source |
|---|---|---|---|---|
| E1 | State sizes | 15 / 19 / 10 | `FULL, AUX, REP, PRED = 20, 8, 15, 10` (`rep.py:14`); dynamics input 19 (`nets.py:30`). A1 re-measured with the 19-in/10-out MLP on the A100: ratio 418 (324 through the whole forward), threshold 10, pass | T14, l. 452–453 |
| E2 | Soft collision | `σ((DELTA − cl)/s)`, `σ(m/s)`, s = 0.01 m | Implemented (`imagine.py:99–105`). Calibration: s = 0.01 gives 0.674 / 7.7e-5 / Brier 8.6e-5; s = 0.005 is better calibrated (0.785 / 7.9e-6 / 4.1e-5) but narrower; 0.01 kept | T6, l. 66–74 |
| E3 | Clearance gradient | T6 picks by a finite-difference criterion | Envelope gradient (`soft_clearance`): 100 % of 4096 poses under 5 % relative error, 95th percentile 1.0e-8, value difference 0, 0.023 s against 0.52 s for autograd through the search | T6, l. 46–54 |
| E4 | `force_quat` | Not modelled; `force_quat := quat` on restore | One-step restore error 5.6e-5 m / 3.0e-4 rad RMS (random), 2.7e-5 m / 1.7e-4 rad (P-sim), against 0.01 m / 0.02 rad nominals | T3, l. 33–37 |
| E5 | Actor decoder input | Keep literal: all 44 dims | Decoder gets the normalised 44-d obs, the encoder gets `obs[41:44]` (`nets.py:70–72`, `runner.py:152`) | code |
| E6 | `yaw_target` | Uses `clip(a3, −1, 1)`; network input is the raw action | `nets.py:33`, `:36`; `rep.py:80–81`. Closed form max error 2.86e-6 (random) / 1.43e-6 (P-sim) | T3, l. 29–32 |
| E7 | Imagination cost | T14 reports the share of a round | A100: lidar 0.070 s + clearance 0.795 s of a 2.290 s round in S-mlp (37.8 %); 0.068 + 0.808 of 2.482 s in S-gru (35.3 %). Whole imagination 1.220 / 1.282 s (the percentages are computed here from the recorded seconds) | T14, l. 442–450 |
| E8 | R4 bins | 0.8 m of route arc per bin | `BIN_LEN = 0.8` (`reset_sampler.py:4`), one table shared by all layouts | code; T10 |
| E9 | R4 success | Success = clip end, collision = termination, time-out bootstraps from `V[bin]` | `ReturnSampler.record` / `_returns` (`reset_sampler.py:80–107`); pinned by the 19 (now 25) sampler tests and the mutation batteries (32/32, then 12/12 after A15). The three branches were not re-read line by line for this draft | T10, l. 158–177; l. 642–646 |
| E10 | Critic "state" | 15-d rep; width 53 | `build_mlp(53, …)` (`nets.py:75–77`) | code |
| E11 | Run length | One common N from the 250 GPU-h rule; calendar check; never changed during T16 | N = 75000, G(N) = 248.2 GPU-h; `wall_h` 41.3 h at C = 9; C ≥ 9 confirmed when all nine started together | T14, l. 455–466; T16, l. 729 |
| E12 | Resume | Added; bit-identical on CPU | CPU: pinned by `test_resume_bit_identical` / `test_resume_from_periodic_save`. CUDA: resumed run bit-identical to an uninterrupted one on the 4090 and on the A100 (`cuda_checks`). Smoke 3 (kill at 1000, resume at 1001, reach 3000, no gap, no duplicate): pass. Limit: two A100 nodes are not bit-identical to each other. None of the 9 runs was resubmitted or restarted: `sacct` shows one COMPLETED job per run, and each S log has `TRAIN progress before: 0` once and iterations in unbroken order (T16 results) | T13, l. 356–358; T14, l. 468–469; l. 675–677, 692–695 |
| E13 | `p_succ` leg gate | `p_succ · (goal_index ≥ 2)` | `imagine.py:107–108` | code; T7 |
| E14 | Critic subgoal frame and goal index | Body-frame subgoal + one-hot of `goal_index.clamp(max=2)` | `imagine.py:74`, `:83–85`. The one-hot is an addition to the paper's critic input | code |
| D1 | Task setting | Keep the challenge + subgoal task and the 0.90 threshold; add report-only 0.95; 12-11 shows smoke 1 | Task unchanged. Smoke 1b numbers for the presentation: launch gate mean gp 0.9582 (PyBullet) / 0.9901 (GPU sim), difference 0.0320 (limit 0.05), outcomes agree on 42 of 50. Threshold results (step 8, median transitions to the crossing in the GPU simulator): 0.90, S-mlp 1.23 M against P-gpu 2.46 M (prediction 3 PASS); 0.95, report only, S-mlp 8.20 M against P-gpu 2.87 M. With the success term removed (follow-up, rented runs) the 0.90 median is 0.82 M | l. 689–691, 715 |

### Where the code differs from the spec's "Ours" column

Checked: every row of §3.1 against the files cited above (constants by grep, the learner, network, imagined-env
and runner code by reading). Differences found, all already recorded elsewhere in this file:

1. **K4 — the actor is not compiled.** The spec says torch.compile is reproduced; the world model and the
   critic are compiled, the actor runs eager (T13 finding 1). The timing probe measured this configuration.
2. **K1 — one more save and extra snapshots.** The last iteration is saved and scored as well (76 saves, not
   75), and actor-only snapshots are written every 100 iterations up to 2000.
3. **R4 — sampler redraw (spec A15).** Starts inside a goal radius or past the route end are drawn again;
   applied to all three arms before T16. The sampler state is float64.
4. **R2 — collision softness.** The spec row says "the same form and softness 0.05"; that holds for `p_succ`.
   `p_contact` and `p_bounds` use E2's form with s = 0.01 m, and `p_succ` carries the E13 leg gate.
5. **C1 — critic input.** Width 53: the subgoal is in the body frame and a 3-wide goal-index one-hot is added
   (E10, E14; the one-hot is the user's rev 3 change).
6. **P5 / W1 (S-gru only) — GRU mode.** The GRU submodule is kept in training mode during the actor step
   (cuDNN); the GRU burn-in runs under `no_grad`.
7. **P5 — lidar and clearance functions.** `lidar_ranges_grad` and `soft_clearance` replace `lidar_ranges` and
   `clearance` inside imagination (same values, finite gradients; T6).
8. **W8 / P9 (S-gru only) — Muon.** The spec says the GRU weights go to Adam; in the code the S-gru dynamics
   has no Muon parameters at all (its only `nn.Sequential` has two Linears). Read from `nets.py` and
   `optim.py` for this draft, not measured by a test named here.
9. **K2 — seeds.** Three seeds as specified, but a seed does not reproduce a run across A100 nodes.
10. **W2 — no `std` buffer.** `forward` uses `sqrt(var) + eps`; the same value, one buffer fewer.
11. **L5 — `Ratio`.** Upstream's `ratio == 0` and `ratio < 0` branches are omitted.
12. **W4 — yaw-target tolerance.** The closed form holds to 5e-6, not the 1e-6 first written (fp32).

Not a code difference but disclosed with the method: Part 1's fp32 gate E6 on the A100 gave frac10 = 0.94
against the 0.95 line (47 of 50), accepted by the user for training (A16); fp64 passes 50/50.

## T18: N and the budget arithmetic (draft)

**Rule (spec §P2.0, K3, E11; plan T14).** One common iteration count N for all 9 runs. Per seed:
`N·(t_mlp + t_gru) + ceil(N/24)·t_rollout + n_saves(N)·(save_mlp + save_gru + save_ppo)`; times 3 seeds; every
measured time times 1.15; N = the largest multiple of 1000 whose total is at most 250 GPU-h, capped at 320000;
stop and ask below 20000 (`scripts/p12r/timing_probe.py:46`, `gpu_hours`, `solve_n`).

**Inputs: A100 timing probe (job 59472, A100-SXM4-40GB, commit 98a8d51, 52 min 45 s).**

| | S-mlp | S-gru | P-gpu |
|---|---|---|---|
| time per unit | 1.2023 s/iteration | 1.2776 s/iteration | 15.16 s per rollout of 98 304 transitions |
| scored save, s | 129.6 | 99.3 | 108.4 |

**Result.** N = 75000, 76 scored saves per run, G(N) = 248.2 GPU-h. N = 76000 would need 251.5 GPU-h;
N = 320000 about 1058 GPU-h. Per run with the 1.15 margin: S-mlp 31.95 h, S-gru 33.02 h, P-gpu 17.77 h
(3 × (31.95 + 33.02 + 17.77) = 248.2).

**Against the paper.**
- Iterations: 75 000 of 320 000 = 23.4 %.
- Sim transitions per run: 75 000 × 4096 = 307 200 000, of the paper's 320 000 × 4096 = 1 310 720 000
  (1.31B) = 23.4 %. P-gpu: 3125 rollouts × 98 304 = 307 200 000, the same count.
- Actor updates: 0.4 per iteration, about 30 000 against the paper's about 128 000; the smokes gave 1194 in
  3000 iterations. Count per run: 29 997 rounds in each of the six S runs (imagined total divided by
  131 072; the last log line, iteration 74 990, reads `rounds` 29 994).
- Imagined steps per run: 131 072 per round; total 3 931 766 784 in each of the six S runs (`meta.json` of
  `ckpt-074999`), 12.8 times the 307 200 000 simulator transitions.

**GPU-hour ledger (allocation: `gres/gpu=18000` GPU-min = 300 A100-hours).**

| Item | GPU-h | Status |
|---|---|---|
| Used on 2026-12-05 (before the probe) | 0.42 (25 GPU-min) | recorded |
| Used before batch 3 (probe, batch 2 jobs, smokes, diagnostics) | 6.97 (418 GPU-min); 293.0 left | recorded |
| Batch 3 requested (limits 3 × 33 h S-mlp, 3 × 34 h S-gru, 3 × 19 h P-gpu) | 258 | recorded |
| Batch 3 expected with the 1.15 margin | 248.2 | recorded |
| Batch 3 projected from the 9.4-hour rate reading (`mlp-s0` 27.9 h; `gru` 30.2 / 28.6 / 29.2 h; P-gpu 14.0 to 14.6 h) | about 214, if `mlp-s1` and `mlp-s2` match `mlp-s0` (they were not read) | projection, computed here |
| Batch 3 actual: `ppo-s0` | 13.91 (13:54:42, COMPLETED, 307 200 000 of 307 200 000) | measured |
| Batch 3 actual: `ppo-s1` | 14.07 (14:04:14, COMPLETED, 307 200 000 of 307 200 000) | measured |
| Batch 3 actual: `ppo-s2` | 14.40 (14:23:46, COMPLETED, 307 200 000 of 307 200 000) | measured |
| Batch 3 actual: the six S runs | 167.86 (`mlp` 27.55 / 26.53 / 27.58; `gru` 29.45 / 28.20 / 28.55; all COMPLETED, last save `ckpt-074999`) | measured (`sacct` elapsed, one GPU per job) |
| Batch 3 actual: all nine runs | 210.24 (projection was about 214; expected with margin 248.2) | computed here from the nine elapsed times |
| P-gpu early-snapshot re-runs: jobs 60385 (42:00), 60386 (43:08), 60387 (45:00, timeout) | 2.17 | recorded |
| P-gpu early-snapshot re-runs: job 60633 (seed 2 resume, limit 20:00) | NOT FOUND (elapsed not recorded; at most 0.33) | |
| Job 60637 (cancelled after 14 s) | under 0.01 | recorded |
| Run-sheet steps 2, 3 and 7 (limits: 30 min, 6 × 45 min, 30 min) | step 3: 2.95 (five jobs 2.46 + job 63604 at 00:29:12 = 0.49); steps 2 and 7: elapsed NOT READ, at most 0.5 each | step 3 measured |
| Reading on 2026-12-07 (`sshare -n -P -o GrpTRESRaw`, user `ys4035`; job 63604 running or just ended) | 223.95 used (`gres/gpu=13437` of 18000 GPU-min); **76.05 left**. Also `cpu=173197` of 360000 CPU-min used, 186803 left (GPU jobs ask for 12 CPUs, `fly_cpu.sbatch` for 24) | measured |
| Sum of the rows above at that time (6.97 + 210.24 + at most 2.50 + step 2 at most 0.50 + step 3: 2.46 + at most 0.75) | at most 223.42; the reading is 0.53 higher, difference not explained | computed here |
| Total used at the end (`sshare` / `sacctmgr` reading) | NOT READ. After the 2026-12-07 reading the GPU jobs were 63788 (2.85), 63795 (step 7, at most 0.5), and on 2026-12-10 the follow-up jobs 72160 and 72300 to 72302 (elapsed not read) | |

Headroom arithmetic: 293.0 − 258 = 35.0 GPU-h if every run used its whole limit; 293.0 − 248.2 = 44.8 at the
expected use; the early-snapshot re-runs (2.17 to 2.50) and steps 2, 3, 7 (at most 5.5) come out of that.
Selection flights, the PyBullet final test and the report tool run on the CPU partition and cost no GPU-hours.

**Calendar.** `wall_h = 1.25 · max(33.02, 248.2 / min(C, 9))` = 41.3 h at C = 9. All nine started together on
2026-12-06 at 09:28 cluster time (C ≥ 9). Deadline for T16: the end of 2026-12-15. Actual end: 2026-12-07, about 14:55 cluster time
(the longest run, `gru-s0`, 1-05:26:58 after the common start), about 29.5 h against the 41.3 h planned.

### Open cells in this draft

- NOT FOUND: elapsed time of job 60633.
- Closed 2026-12-10 from the T16/T17 results and the local `log.jsonl` / `meta.json` files: elapsed times and
  resubmits, rounds and imagined steps per run, D1's thresholds, step 3's GPU-hours.
- NOT READ: elapsed times of steps 2 and 7 and of the 2026-12-10 follow-up GPU jobs; the final budget reading.
- Not logged: whether the value clamp bound on any single sample (the logged mean return never came near it).
- Not re-read for this draft: the three E9 branches in `reset_sampler.py` (cited by test results only).

### Rented machine: cluster reference

Pasted by the user from the cluster on 2026-12-07 (plan-cloud T0), read inside the overlay the runs use.

| Item | Value |
|---|---|
| Python | 3.12.16 (GCC 15.3.0) |
| torch / CUDA / cuDNN | 2.15.0+cu132 / 13.2 / 92600 |
| GPU and driver of job 63788 | NVIDIA A100-SXM4-40GB, 40960 MiB, driver 610.43.02 |
| CPU | Intel(R) Xeon(R) CPU @ 2.80GHz |
| `train.pt` sha256 | `0b5c560abc19720159538bf3e6f34aa9059b4da04cd1e135c7440afefae2ca37` |
| `score.pt` sha256 | `5982a22b3c2d5d2727b72cfcb907f50a0f624b5140b8c27cc595b0e759230270` |
| `pip freeze` | 57 lines, saved unchanged as `scripts/p12r/cloud/requirements.lock` |

Two lines of the freeze cannot be installed as they stand on another machine: `torch==2.15.0+cu132` (installed
from the cu132 index instead) and `packaging @ file:///home/conda/...` (a path that exists only on the cluster;
pip brings its own `packaging`). `setup_cloud.sh` leaves both out; the freeze comparison then reports them.
The cluster card is the SXM4 form of the A100 and AutoDL offers the PCIE form: the same chip, and section 13
already makes no bit-for-bit claim between machines.

### Rented machine: launcher gates

Gates of plan-cloud T5, run on 2026-12-07 on the PC (tests in WSL) at commit d31c1b7. Nothing here ran on a
rented machine.

| Gate | Result |
|---|---|
| Commits | T0 a70a298, T1 26082cb, T2 4c9671f, T3 045553c, T4 d6e14b7, run-sheet draft d31c1b7 |
| New tests | 11 (`tests/test_p12r_cloud.py`) + 13 (`tests/test_p12r_cloud_sh.py`) = 24 passed |
| Full suite | 1378 passed, exit 0 (1354 before the launcher work) |
| Ruff | 322 (baseline 323) |
| Mutants, `pct1_mutants.sh` | 8 of 8 red |
| Mutants, `pct2_mutants.sh` | 8 of 8 red |
| Mutants, `pct3_mutants.sh` | 9 of 9 red |
| Mutants, `pct4_mutants.sh` | 3 of 3 red |
| `bash -n` on `train_cloud.sh`, `setup_cloud.sh`, `pull_cloud.sh` | all three parse |
| `git diff --quiet 9d14f6d HEAD -- dreamnav/` | passes: the training code is unchanged since the diagnostic's commit |
| Tree after the mutant scripts | clean (each script restores the file it changes) |

**Delegation.** T1–T4 were written by local Qwen from the plan's literal blocks; every diff was read, and the
T3 and T4 scripts are byte-equal to the plan's blocks (T4 against `scripts/p12r/pct4_block.md`). The mutant
scripts were written and run by Claude.

**Not tested.** `setup_cloud.sh` has never run; `pull_cloud.sh` has never pulled over a real ssh connection;
the launcher has never started the real training command (tests use a stand-in); the projection trip has not
been seen on a real run. These are the live checks of the run sheet (`cloud-runsheet.md`), check 5 for the
projection trip.

**Choices made beyond the plan's text.**

- T3, start number: kept in `$(dirname LEDGER)/p12r-startno-<OUT name>.txt`, so it continues across relaunches.
- T3, `.cap-pending` holds the projection line that tripped.
- T3, the money refusal reuses `cloud_lib.py wall-limit` exit 2.
- T3, liveness is read from `/proc/PID/stat`; a zombie counts as ended.
- T3, `cap-stop.txt` holds: hours, iteration, the projection line now, the line that tripped.
- T4, `pull_cloud.sh ... once` exits 0 only when `PULLED` was written, otherwise 1.
- T4, the fork URL is `https://github.com/Palomarr/rl-optimal-control-project.git`; the pools are built with
  `--build-pools --pools /root/autodl-tmp/pools`.
- Run sheet, check 5 names a never-started `P12R_NEXT` run (5000 iterations) and sets the cap to
  rate × (hours + 2.0). Reason: with no second run in the projection, a 2300-iteration run cannot be projected
  past any cap that still allows its start (the start needs the cap to pay for 85 more minutes; the run takes
  about 50).
- Run sheet, a cap under the floor does not print `CLOUD refused`: the launcher starts nothing, writes
  `cap-stop.txt` and exits 4 (with `P12R_NO_POWEROFF=1`).
- Run sheet, the pulled copies go to `~/p12r-cloud` in WSL (not `/mnt/c`); the run names are
  `rent-mlp-s0-nosucc` and `rent-mlp-s1-nosucc`; the ssh alias is `p12r` in `~/.ssh/config`.

### Rented machine: live checks (plan-cloud T6)

**The machine.** AutoDL instance `7145478fa9-5b939eb9`, one NVIDIA A100-PCIE-40GB (40960 MiB, driver
595.71.05), 10 vCPU, 72 GB memory, 50 GB data disk, pay-as-you-go. Rate on the order screen: 3.28 yuan per
hour, so the settings file carries `P12R_RATE=3.28` and `P12R_CAP=282.90` (86.25 × 3.28), not the 3.45 and
297.56 printed in the run sheet. Order 7966965599028495977, created 2026-12-08 10:22:40 Beijing time
(2026-12-07 21:22:40 EST on the order screen; the PC and machine clocks confirm the 13-hour offset). From
the setup on, Claude runs the machine's lines over ssh with a key the user installed; the user typed the
password for that one step.

**Setup (2026-12-08 Beijing).** `setup_cloud.sh` printed `SETUP tools ok`, `SETUP repo ok`, `SETUP venv ok`,
`SETUP freeze: 2 differing lines`, the two `sha256sum` lines, `SETUP pools ok`, exit 0. Repo at 9ddf4fc;
Python 3.12.3 (cluster: 3.12.16), torch 2.15.0+cu132, CUDA available. The two differing freeze lines are the
one `packaging` entry (machine `packaging==26.4`, cluster a `file://` path), as foreseen above.

- First attempt stopped at `SETUP venv FAILED`: `python3.12: command not found`. The image keeps Python under
  `/root/miniconda3/bin`, which is on the path in a login terminal but not in a non-interactive ssh command.
  The second attempt put that folder on the path and passed; the script was not changed.
- `/etc/network_turbo` exists but only prints that this region has no acceleration. The clone and the
  downloads worked without it.

**Check 1 (pool files): PASS.** Both `sha256sum` lines equal the cluster's (`0b5c560a…` for `train.pt`,
`5982a22b…` for `score.pt`).

**Check 0 (launcher clock): PASS.** The ledger's start is 2026-12-08 10:24:14 Beijing time (container
process 1), 94 seconds after the order time; the limit is 2 minutes. The console shows no power-on time, so
the order time is the reference. `cloud_lib.py hours` printed 0.4147 at 10:49:07.

**Check 2 (speed and GPU memory): PASS.** `train_cloud.sh mlp 0 300 $RUNS/chk2 nosucc` with
`P12R_NO_POWEROFF=1`, inside tmux: printed `CLOUD done: stop the machine by hand` and `exit=0`. Seconds per
iteration between iterations 100 and 290: 1.353 (limit 1.5; cluster about 1.2). Largest GPU memory reading
of 77 (one every 10 s): 26449 MiB (limit 36864). The launcher's last cost line: `cost=1.9352 cap=282.9000
over=0`.

**Decision on check 6 (user, 2026-12-07 EST).** The live shutdown of check 6 is replaced by a stand-in: the
third part of check 5 and check 6 run with `P12R_POWEROFF_CMD` set to a command that writes a marker file.
Reason: a shutdown gives up the A100, which exists in one region only, and the restart could wait an unknown
time for a free card. Still tested live: the launcher waits for the confirmation of its own run, ignores
another run's, and then calls the power-off command. Not tested before the runs: that `/usr/bin/shutdown`
ends AutoDL's billing, and the ledger's start time after a restart (the repeat of check 0). The user looks
at the console when seed 1 finishes.

**Check 3 (kill and restart): PASS.** `train_cloud.sh mlp 0 2300 $RUNS/chk3 nosucc`. The training process
was killed once (`pkill -9`) at 11:30:41 Beijing time, when the log showed iteration 1100; the launcher
started it again by itself (`restarts.txt`: one line, `iteration=1001 exit=137`). End: `CLOUD done: stop the
machine by hand`, `exit=0`, `1` restart, `230 True` (no missing and no repeated log line). The launcher's
speed readings were 1.39 to 1.45 seconds per iteration; its last cost line was `cost=4.8617 cap=282.9000
over=0`. The kill was made by a script in a second tmux window, not by hand.

**Check 4 (one copy to the PC): PASS.** `pull_cloud.sh p12r 22835 /root/autodl-tmp/runs/chk3
~/p12r-cloud/chk3 once`, from WSL: `PULL verified, PULLED written`, the expected `PULL WARNING` line (nothing
was training), `exit=0`; 1.3 GB on the PC. The line was run twice: the first output was cut off before its
`PULL` lines could be read, the second is the one recorded. WSL got a copy of the key and the `p12r` host
entry first.

**Check 5, part one (the cap stops a run): PASS.** Cap set to 12.33 yuan (3.28 × (1.7589 + 2.0) hours),
`P12R_NEXT` naming the never-started `chk5-never`. The launcher printed `CLOUD speed=1.6435 cost=6.3377
projected=16.7431 cap=12.3300 over=1`, waited for the save of iteration 1000 and ended with `exit=4`.
`chk5` holds `cap-stop.txt`, `ckpt-000000`, `ckpt-001000` and no `ckpt-002000`; `chk5-never` does not exist.
`cap-stop.txt`: `hours=2.1661`, `iteration=1001`, the projection line now and the line that tripped.

**Check 5, part two (a cap under the floor): PASS.** Cap = 3.28 × (hours + 1.0): `exit=4` at once; `chk5b`
holds `cap-stop.txt`, `MANIFEST.sha256`, `env.txt`, `hardware.txt` and no `ckpt-` folder.

**Decision on the cost cap (user, 2026-12-07 EST, during check 5 part three): no hard cost cap on the two
runs.** This reverses the launcher-enforced cap of spec section 13. The launcher needs a positive
`P12R_CAP`, so the settings file now carries `P12R_CAP=99999` (set after check 5 part three had started under
282.90): the `CLOUD ... cost=... projected=...` lines still print every 10 minutes, but no projection can
stop a run. The launcher code is unchanged. Without the cap, nothing on the machine limits the spend; the
account balance is not a hard stop either.

**Check 5, part three (the stopped run continues): PASS.** `P12R_POWEROFF_CMD=/root/poweroff-standin.sh bash
$L/train_cloud.sh mlp 0 2300 $RUNS/chk5 nosucc` continued from iteration 1000 under the cap of 282.90 and
then waited: `MANIFEST.sha256` present, 4 `ckpt-` folders (0, 1000, 2000, 2299). Last cost line:
`cost=8.8250 projected=8.8364 over=0`.

**Check 6 with the stand-in power-off (see the decision above): PASS for what it covers.**

1. `chk3/PULLED` copied into `chk5`: after 185 s there was no `shutdown.txt`, no stand-in marker, and the
   launcher was still waiting. The wrong file was then removed by hand (not in the run sheet).
2. `pull_cloud.sh p12r 22835 /root/autodl-tmp/runs/chk5 ~/p12r-cloud/chk5 once` from WSL: `PULL verified,
   PULLED written`, `exit=0`. Within 100 s `shutdown.txt` read `2026-12-08T13:14:01+08:00 power-off: PULLED
   confirmed`, the stand-in wrote its marker at the same second, and the launcher ended with `exit=0`.
3. Steps 3 and 4 of the run sheet (machine unreachable, restart, repeat of check 0) were not run: the
   machine was never shut down. That `/usr/bin/shutdown` ends the billing is still unseen.

### Rented machine: seed 0 against the cluster diagnostic (spec 13.6, 2026-12-08)

Both runs were started 2026-12-08 00:16 EST (`runs.sh` in tmux; seed 1 starts when seed 0 has finished).
Read 2026-12-08 16:23 EST over ssh from the `score.json` files on the machine: seed 0 at iteration 38140,
39 saves, one runner process, `CLOUD speed=1.3970 cost=61.8025 projected=204.6088 over=0`. Each `score.json`
is 50 score courses (1350000–1350049) in the GPU simulator. Parked = timeout with gp >= 0.90.

The comparison was due about 3 hours in. It was made 16 hours in: the PC was shut down and both copy loops
were off from about 00:45 to 16:25 EST (they had also stopped once at about 00:20, cause unknown). The PC
copy held only `ckpt-000000` and `ckpt-001000` at that moment, so the figures were read on the machine and
not from the PC copy the run sheet names. The six saves are the same files either way.

| Save | Rented seed 0: success / collision / timeout / parked | gp mean | Diagnostic 63788: success / collision / timeout / parked | gp mean |
|---|---|---|---|---|
| 3000 | 50 / 0 / 0 / 0 | 1.000 | 50 / 0 / 0 / 0 | 1.000 |
| 4000 | 50 / 0 / 0 / 0 | 1.000 | 50 / 0 / 0 / 0 | 1.000 |
| 5000 | 49 / 1 / 0 / 0 | 0.988 | 50 / 0 / 0 / 0 | 1.000 |
| 6000 | 49 / 0 / 1 / 1 | 0.999 | 50 / 0 / 0 / 0 | 1.000 |
| 7000 | 50 / 0 / 0 / 0 | 1.000 | 49 / 0 / 1 / 1 | 0.999 |
| 8000 (diagnostic: 7999) | 50 / 0 / 0 / 0 | 1.000 | 50 / 0 / 0 / 0 | 1.000 |

1. **Section 12's rule on the rented run: parking removed.** Six of six saves have >= 40 successes and <= 5
   parked (the rule asks for five of six). Same verdict as the diagnostic.
2. **Inside the diagnostic's save-to-save swing** (successes 49 to 50, parked 0 to 1): successes six of six,
   parked six of six.

Not the same run save by save (the diagnostic has no collision; the rented run has one at 5000), as 13.6
expected. Limits, as fixed in 13.6: this covers the first 8000 of 75000 iterations; the swing comes from six
saves of one run; there is no such comparison for seed 1.

Later saves of seed 0, same source, read at the same moment (supporting number (a) of 13.6, not part of the
comparison; the run is not finished and no PyBullet flight exists yet). Success / collision / parked of 50:

| Saves | Lowest success | Highest parked | Collisions in total |
|---|---|---|---|
| 9000 to 19000 (11 saves) | 46 (10000) | 4 (10000) | 1 |
| 20000 to 38000 (19 saves) | 45 (24000) | 5 (24000) | 8 |

The main run `mlp-s0` parked from 20000 iterations on; over 20000 to 38000 the rented run has 0 to 5 parked
per save. Collisions are more frequent after 25000 (3 of 50 at 29000, 2 at 36000).

### Rented machine 2: seed 2 (2026-12-08)

The user approved a second rented instance for a third seed of the same arm, so that the three runs can be
read as 2 of 3 (spec section 14, still a draft). Arm, flags and iteration count are those of seeds 0 and 1:
`bash $L/train_cloud.sh mlp 2 75000 $RUNS/rent-mlp-s2-nosucc nosucc`, with no `P12R_NEXT`. The control is
the cluster's `mlp-s2`.

**The machine.** AutoDL instance `db401188fa-71bb3437` (host 002, 佛山区), one NVIDIA A100-PCIE-40GB
(40960 MiB, driver 595.71.05), Xeon Cascadelake, 72 GB memory, 50 GB data disk, pay-as-you-go, 3.28 yuan
per hour. ssh port 15073; the WSL alias is `p12r2`. Settings file as on machine 1 (`P12R_RATE=3.28`,
`P12R_CAP=99999`).

**Setup.** `setup_cloud.sh` printed every `SETUP ... ok` line; repository at 9ddf4fc; the freeze differs
from the reference in the same one package line as machine 1 (`packaging`); both pool checksums equal the
run sheet's (check 1 passes).

**Checks not repeated (user's decision).** Checks 0, 3, 4, 5 and 6 were not run on this machine: they test
the launcher and the copy script, which are the same files as on machine 1. Check 2 was read off the real
run instead of a 300-iteration test run.

**Start.** 2026-12-09 07:31:11 Beijing time (2026-12-08 18:31 EST), in tmux session `p12r` through
`/root/runs.sh` (output `/root/runs.out`). Iterations 100 to 290: 1.17 seconds per iteration (limit 1.5;
machine 1 about 1.4 later in its run). Peak GPU memory over the first 8 minutes: 26447 MiB (limit 36864).
The launcher shuts the machine down at the end after waiting 1 hour for a `PULLED` file; no copy loop runs
for this seed, so the files stay on the shut-down instance until one verified pull.

### Spec section 14 freeze (2026-12-08)

The user approved spec 14.3 to 14.11 on 2026-12-08 (recorded as 14.12). The freeze commit of 14.11 item 6
is `a989e4e` (spec section 14, `data/planned-ranges.json` with the span 1440000–1440149, the two range
tests). It was pushed to the fork `yikai`, branch `yikai-supermimic`, at 2026-12-09 01:41 UTC (2026-12-08
20:41 EST); `git ls-remote` showed `a989e4ec2198` as the remote head. At that time no PyBullet flight of any
rented run had been made, and no checkpoint had been flown on the span. What had been seen is listed in
spec 14.3, 14.11 item 6 and 14.12 item 3.

### Follow-up flight scripts: checks before the test (plan-followup-flights Task 6, 2026-12-08)

The flight-script changes for the follow-up final test (spec 14.5, 14.11) are commits `2931348` to
`9e064ae` plus the commit that adds this section.

**Real-file check (no flight).** `list_targets` in `scripts/p12r/final_fly.py` was run on the PC against
the real file of job 63732, `runs/phase12r/part2-small/final/FINAL.json` (36 rows), for the 9 entries of
`scripts/p12r/followup-runs.json` that carry literal labels. Stand-in save files were used, so only the
label rules could refuse. It accepted all 15 labels:

| arm | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| S-mlp final | ckpt-074999 | ckpt-074999 | ckpt-074999 |
| S-mlp best_on_c | ckpt-004000 | ckpt-052000 | ckpt-016000 |
| S-mlp median_of_last3 | ckpt-072000 | ckpt-068000 | ckpt-064000 |
| P-gpu final | ckpt-000307200000 | ckpt-000307200000 | ckpt-000307200000 |
| P-sim final | ckpt-final | ckpt-final | ckpt-final |

A changed label was refused: with S-mlp seed 1 best_on_c set to `ckpt-053000` it raised
`run list: S-mlp s1 best_on_c is ckpt-053000, the reference flew ckpt-052000`.

**Live smoke: none with real flights.** A live smoke with real flights is not possible before the test
itself, because both named spans may be flown only once and the script takes no other course input. This
stands in for it:

1. The flight functions are unchanged from job 63732. The seven functions that fly and score (`fly_s`,
   `fly_ppo`, `_fly`, `flights`, `make_pool`, `score_s`, `score_ppo`; lines 109–181 at `5f4197c`) have the
   same syntax tree at `5f4197c` and now (compared with Python's `ast`).
2. Every refusal happens before the first flight and before any write, so a wrong path or label on the
   cluster ends the job with a `ValueError` and an untouched file.
3. The C flights of `select_part2.py` run first on the same partition and exercise the same
   `launch_gate.fly_course` on the rented saves.

The first real flight on the span 1440000–1440149 is therefore the test itself.

## Follow-up final test (spec section 14; cluster jobs of 2026-12-10 on 1d49fe2)

Three full-length S-mlp runs with the success term removed (`S-mlp-nosucc`, seeds 0 to 2, 75 000 iterations,
trained on rented A100s; see the "Rented machine" sections) were tested against the frozen plan of spec
section 14. The span 1440000–1440149 was flown once and is spent. All numbers below are the tool's
(`final_part2.py`, job 72303); the local file `runs/phase12r/part2-small/final14/followup-rows.json` is a
hand transcription of the tallies (goal progress to 4 decimals). The cluster's `FINAL-followup.json`,
`followup.json` and the job output files have not been copied to the PC.

**Pre-test on C (selection courses 1350000–1350049, local).** Every flown rented save from iteration 4000 on
scores 45 to 50 of 50; the finals score 50, 49, 50. The original S-mlp finals scored 0 to 3 of 50. The test
plan was not changed after these numbers.

**Jobs.** F1 selection flights 72145–72147 (`FLY exit=0` each; picks: final `074999` for all seeds,
best_on_c `008000` / `012000` / `004000`, median_of_last3 `068000` for all). F3 PyBullet flights 72152
(`pybullet rows 24/24`). F4 GPU-simulator flights 72160 (`gpusim rows 12/12`). Snapshot scoring 72300–72302
(`SNAPS scored 18` each). F5 report 72303 (`FLY exit=0`).

**Successes out of 150, PyBullet (mean goal progress in brackets).**

| Run | final | best_on_c | median_of_last3 | final, GPU simulator |
|---|---|---|---|---|
| S-mlp-nosucc s0 | 148 (0.9966) | 149 (0.9963) | 148 (0.9947) | 148 (0.9983) |
| S-mlp-nosucc s1 | 146 (0.9879) | 148 (0.9995) | 144 (0.9985) | 148 (0.9959) |
| S-mlp-nosucc s2 | 147 (0.9943) | 150 (1.0000) | 150 (1.0000) | 148 (0.9996) |
| S-mlp s0 (control) | 0 (0.9002) | 48 (0.9483) | 2 (0.8830) | 0 (0.8870) |
| S-mlp s1 (control) | 0 (0.8179) | 133 (0.9895) | 5 (0.8887) | 0 (0.8192) |
| S-mlp s2 (control) | 9 (0.8877) | 42 (0.9732) | 0 (0.8994) | 8 (0.8874) |
| P-gpu s0 / s1 / s2 | 140 (0.9736) / 135 (0.9273) / 141 (0.9699) | – | – | 130 (0.9257) / 133 (0.9395) / 136 (0.9501) |
| P-sim s0 / s1 / s2 | 138 (0.9602) / 141 (0.9721) / 138 (0.9614) | – | – | 136 (0.9487) / 136 (0.9634) / 135 (0.9454) |

**Outcomes of the 450 final-save flights in PyBullet** (parked = timeout with goal progress at or above 0.90,
counted as a failure):

| Arm | success | parked | collision | other timeout |
|---|---|---|---|---|
| S-mlp-nosucc | 441 | 3 | 4 | 2 |
| S-mlp (control) | 9 | 364 | 4 | 73 |
| P-gpu | 416 | 0 | 34 | 0 |
| P-sim | 417 | 2 | 26 | 5 |

**Verdicts (from the tool).**

| Criterion | Three seeds | Seeds 1 and 2 only |
|---|---|---|
| F1: final within 15 of 150 of best_on_c on at least 2 of 3 seeds | PASS (differences 1, 2, 3) | PASS |
| F2: finals total at least 360 of 450, no seed under 100 | PASS (441; lowest seed 146) | PASS (293 of 300) |
| F3: total within 45 of P-gpu | PASS (+25 against 416; paired 95 % interval +11.8 to +38.2) | PASS (+17) |

- Control: the original S-mlp finals score 9 of 450, read by the tool as `collapse repeated`, so the new
  courses are not easier than the first final-test span.
- `depends-on-seed-0`: False. Seed 0 was the seed of the variant N diagnostic.
- Sim-to-sim: all 12 GAP lines PASS.
- Curves, transitions to 0.90 goal progress in the GPU simulator: 823 296 / 1 232 896 / 823 296 (median
  823 296; P-gpu 2 461 696). Wall-clock 285 / 421 / 397 s on the rented machines; not compared with the
  cluster arms, which ran on other hardware.

**Limits.** The fix was chosen after the first final test had been seen; the plan of section 14 was frozen
and pushed (`a989e4e`) before any rented save was flown in PyBullet. The rented runs trained on different
machines from the nine cluster runs. Three seeds.

## T18: spec section 5 metrics

Final saves, first final test (courses 1430000–1430149, PyBullet, 150 flights per run), with the training
cost of each run. Imagined transitions and the world-model error exist only for the S arms.

| Run | gp | success | collision | sim transitions | training `wall_s` | imagined transitions | WM 7-step RMS: root_pos / root_ori / int_yaw / drpy |
|---|---|---|---|---|---|---|---|
| S-mlp s0 | 0.9013 | 1 | 0 | 307 200 000 | 91 043 | 3 931 766 784 | 0.00297 / 0.00303 / 0.02845 / 0.00302 |
| S-mlp s1 | 0.8146 | 0 | 1 | 307 200 000 | 87 644 | 3 931 766 784 | 0.00259 / 0.00271 / 0.03487 / 0.00226 |
| S-mlp s2 | 0.8715 | 9 | 2 | 307 200 000 | 91 071 | 3 931 766 784 | 0.00221 / 0.00214 / 0.02382 / 0.00200 |
| S-gru s0 | 0.9051 | 1 | 1 | 307 200 000 | 97 809 | 3 931 766 784 | 0.00296 / 0.00281 / 0.01847 / 0.00266 |
| S-gru s1 | 0.8812 | 0 | 1 | 307 200 000 | 93 774 | 3 931 766 784 | 0.00321 / 0.00272 / 0.02680 / 0.00254 |
| S-gru s2 | 0.9018 | 0 | 0 | 307 200 000 | 94 601 | 3 931 766 784 | 0.00280 / 0.00271 / 0.01942 / 0.00236 |
| P-gpu s0 | 0.9178 | 129 | 21 | 307 200 000 | job elapsed 13:54:42 | – | – |
| P-gpu s1 | 0.9411 | 136 | 14 | 307 200 000 | job elapsed 14:04:14 | – | – |
| P-gpu s2 | 0.9624 | 141 | 9 | 307 200 000 | job elapsed 14:23:46 | – | – |
| P-sim s0 | 0.9650 | 139 | 10 | phase 12 saves | – | – | – |
| P-sim s1 | 0.9686 | 140 | 6 | phase 12 saves | – | – | – |
| P-sim s2 | 0.9508 | 136 | 10 | phase 12 saves | – | – | – |

Sources: `runs/phase12r/part2-small/final/FINAL.json` (gp and outcomes), `meta.json` and `wm_heldout.json`
of each `ckpt-074999` (`wall_s`, imagined, `rms_step7`), `sacct` elapsed for P-gpu (its `wall_s` was not
copied to the PC). The S `wall_s` is the runner's training clock: collection plus training rounds, without the in-job scoring of saves (`runner.py:200-207`). Every flight of an S
final that is neither a success nor a collision is a timeout (139 to 150 per run). The same metrics for the
follow-up runs are in the section above; transitions and wall-clock to the 0.90 and 0.95 crossings are in
step 8.

## T18: predictions

| Prediction (spec 6) | Result | Where |
|---|---|---|
| 1. Analytic observation | folded into the Part 1 gate (E3, E5): pass | `part1-results.md` |
| 2. No collapse (gp) | PASS, 2 of 3 seeds within 0.10 | step 8 |
| 3. Sample efficiency at 0.90 (gp) | PASS, S-mlp median 1.23 M against P-gpu 2.46 M; FAIL at the report-only 0.95 | step 8 |
| 4. GRU vs MLP (gp) | PASS, +0.0304 | step 8 |
| 5. Sim-to-sim gap | PASS, largest difference 0.0318 | steps 7 and 8 |

Predictions 2 to 4 are on mean goal progress and passed while the method failed on success: the S finals
succeed on 10 (S-mlp) and 1 (S-gru) of 450 flights against 406 for P-gpu, because the policy parks near the
last goal. The predictions did not register success counts; the follow-up criteria F1 to F3 do, and pass
with the success term removed.

**Takeovers.** None in T7 to T12 (each delegate diff byte-identical to Claude's trial implementation). The
T17 tools record no re-delegation.

**Figures.** In `report/figures/`: `p12r_selection_curves.png`, `p12r_final_outcomes.png`,
`p12r_diagnostic_nosucc.png`, `p12r_speed_to_goal_progress.png`, `p12r_followup_outcomes.png` (five).

## T18: full gates (2026-12-10, on 1d49fe2 plus the results-doc edits)

- Suite (`scripts/p12r/pytest.sh`, WSL): 1458 passed, 0 failed, 7 min 48 s. The working tree also held an
  uncommitted change to `dreamnav/dream.py` and `tests/test_bptt.py` that is not part of this branch; the
  five test files that use `dreamnav.dream` were run again on a clean checkout of 1d49fe2: 40 passed. The
  env goldens are part of the suite.
- Ruff: 322 findings, the recorded limit (plan-followup-flights: at most 322).
- Part 1 simulator gates, T15 flags (`--gates e1,e2,e3,e4,e5,e5h,gate3,e6`; fp32 also `--half test
  --thresholds runs/phase12r/gate/fp32_thresholds.json`): fp64 74 PASS lines, fp32 74 PASS lines, no gate-level
  FAIL. The only non-PASS lines are the two INFO-level E6 entries recorded on 2026-12-05, with the same
  values (fp64 `E6.final.gp` 0.021355; fp32 `E6.final.outcome_agree` 46).
- A first run of `gate.sh` without those flags was a mistake (default gate list, fp32 judged on fp64
  thresholds); its output is discarded. Both runs rewrote `runs/phase12r/gate/float64.{json,log}` and
  `float32.{json,log}`; the files now hold the correct run above. Log of the suite: `runs/phase12r/t18/gates.log`.
- `tools/port-guard.py`: NOT RUN, the file is not in this repo. A grep of the phase diff (`main..HEAD`,
  code only) for host and port literals found none.

## Replication scripts: checks before the test (spec section 15; 2026-12-10, on aa974ef plus the freeze-commit files)

No live smoke with real flights is possible before the test: the span 1450000–1450149 may be flown once.
No course of that span has been flown, and nothing has been launched on the cluster or on rented machines.
The checks below stand in for the smoke.

- **Flight functions unchanged.** The 11 protected functions of `scripts/p12r/final_fly.py` (plan-replication,
  Global Constraints) are the same as at `f1bcf80`, compared by AST.
- **Every refusal comes before any flight.** Covered by the tests in `tests/test_sm_replication_fly.py` and
  `tests/test_sm_replication.py`; with the cloud-launcher test file, 107 passed in WSL.
- **Real-file check, no flight.** A 12-entry subset of `scripts/p12r/replication-runs.json` (S-mlp, S-gru,
  P-gpu, P-sim) was run through `merge_refs` and `list_targets(..., rules=REPLICATION_RULES)` against the
  local `runs/phase12r/part2-small/final/FINAL.json` (36 reference rows). The label rules pass; the only
  error is the expected one, `S-mlp s0 final: no actor.pt in .../mlp-s0/ckpt-074999` (the PC holds no
  weights). A wrong label (`ckpt-074998`) is refused by the label rule. `check_cfg` accepts the six local S
  `meta.json` files and refuses a wrong arm, seed or variant. The rented labels can only be rechecked on the
  cluster, against `FINAL-followup.json`.
- **No regression of the follow-up table.** The cluster's `FINAL-followup.json` is not on the PC, so the
  planned byte-for-byte re-run of the section-14 table could not be done on the original rows. In its place:
  per-flight rows were rebuilt from the 36 tallies of `runs/phase12r/part2-small/final14/followup-rows.json`,
  and `build_followup` + `render_followup` were run from `final_part2.py` at `f1bcf80` and at this commit.
  The two outputs (printed table plus the result JSON) are identical byte for byte. The rebuilt table has the
  recorded row tallies, totals (441 / 9 / 416 / 417), control reading, paired difference (+25), F1–F3
  verdicts for three and two seeds, and `depends-on-seed-0` False. The paired 95 % interval is +10.4 to
  +39.6 instead of the recorded +11.8 to +38.2, because the per-course order of the outcomes is not on the
  PC; the curve lines were not run (the rented run directories are on the cluster).
- **Mutants.** `scripts/p12r/p15_mutants.sh` works on a copy outside the repo. First run: 121 killed, 2
  survived (`cost_any_scored`: a run with only some snapshots scored; `g_fail_two_lines`: the number of
  `G: FAIL` lines). One test was added and one extended in `tests/test_sm_replication.py`; second run: 123
  of 123 killed, known-good and restored runs both 107 passed. R's `f1_need` is not mutated (R has no F1
  criterion).
- **Gates.** Suite (`scripts/p12r/pytest.sh`, WSL): 1552 passed, 0 failed, 7 min 25 s (1458 on main plus
  94 new). The working tree also held the uncommitted change to `dreamnav/dream.py` and
  `tests/test_bptt.py` that is not part of this branch. Ruff: 322 findings, the recorded limit. Part 1
  simulator gates with the T15 flags: fp64 74 PASS lines, fp32 74 PASS lines, no gate-level FAIL; the only
  non-PASS lines are the two INFO-level E6 entries with the values of 2026-12-05 (fp64 `E6.final.gp`
  0.021355; fp32 `E6.final.outcome_agree` 46). `tools/port-guard.py`: not applicable, no port is touched and
  the file is not in this repo.
- `proctor_outcome` could not be recorded for the delegated tasks (no MCP tool in the session).
- **Freeze (spec 15.11).** Freeze commit `79e327a` on `yikai-nosucc-replication`, pushed to the fork remote
  `yikai` on 2026-12-10 at 22:52 EST, before any launch and before any flight of the span.

### Deviation after the freeze: one machine with three cards (2026-12-10)

- **What changed.** Spec 15 and the run sheet plan three rented machines, one GRU run each. No third machine
  was free, so the user chose one instance with three A100-PCIE-40GB cards (AutoDL `db401188fa`, host 002),
  one run per card at the same time, seed K on card K, with the second instance kept as a fallback. The
  seeds, the variant, the 75000 iterations, the run names, the limits of check 2 and the cut-off are
  unchanged.
- **Launcher change after the freeze.** `scripts/p12r/cloud/train_cloud.sh`, the hardware line of the
  pre-flight: `nvidia-smi` is now asked only about the card in `CUDA_VISIBLE_DEVICES` (`-i`), when that
  variable is set. Before, the check counted every card of the machine and refused more than one. With the
  variable unset, or with two cards in it, the launcher still refuses. Nothing under `dreamnav/` changed;
  the training command is the same.
- **Tests.** Two new tests in `tests/test_p12r_cloud_sh.py` run the real pre-flight against a stand-in
  three-card `nvidia-smi`: card 1 alone passes the hardware check and writes `hardware.txt`; no variable and
  `0,1` are refused. Both failed before the change. Suite (WSL): 1554 passed, 0 failed, 6 min 35 s (1552 at
  the freeze plus 2), with the same uncommitted `dreamnav/dream.py` and `tests/test_bptt.py` in the tree.
  Ruff: 322 findings, the recorded limit.
- **Power-off.** All three runs use `P12R_NO_POWEROFF=1`; a separate line on the machine shuts it down once
  all three run folders are confirmed copied (run sheet, "Replication on one machine with three cards").
- **Not tried.** Three launchers on one machine, the speed of three `gru` runs side by side (check 2 runs on
  all three cards at once for this reason), and the power-off line. Nothing was launched and no course of
  1450000–1450149 was flown before this commit.

### Replication launch on the three-card machine (2026-12-11)

- **Commit.** `0f50891` pushed to the fork remote `yikai` on 2026-12-10 at 23:56 EST, before any launch. The
  machine (AutoDL `db401188fa-71bb3437`, host 002, now three A100-PCIE-40GB, 40960 MiB each) was brought to
  `0f50891` with a clean tree. Settings file as on 2026-12-08: rate 3.28 yuan per card per hour,
  `P12R_CAP=99999`; the ledger held 27.14 hours from the earlier run.
- **Who typed.** The user typed the update block; from check 0 on, Claude ran the lines over ssh (key login
  from WSL, alias `p12r2`) on the user's instruction, inside `tmux` session `p12r`.
- **Check 0.** Ledger start of this boot: 2026-12-11 12:56:54 Beijing time. Not compared with the console by
  Claude (no console access); the user was asked to look. The cap is 99999, so no cost limit depends on it.
- **Check 1.** Both pool hashes equal the run sheet's.
- **Check 2**, three cards at the same time, `gru`, seed 0, 300 iterations, 12:59 to 13:08 Beijing time. Each
  card: `CLOUD done: stop the machine by hand`, `exit=0`, hardware line `NVIDIA A100-PCIE-40GB | 40960 MiB`.

  | Card | Seconds per iteration (limit 1.7) | Peak memory, MiB (limit 36864) |
  |---|---|---|
  | 0 | 1.242 | 19869 |
  | 1 | 1.277 | 19869 |
  | 2 | 1.247 | 19869 |

- **Runs.** Started 2026-12-11 13:08:52 Beijing time (00:08:52 EST): `rent-gru-s0-nosucc` on card 0,
  `rent-gru-s1-nosucc` on card 1, `rent-gru-s2-nosucc` on card 2, each with `P12R_NO_POWEROFF=1`, in `tmux`
  windows `s0`, `s1`, `s2` (`/root/run-K.sh`, screen output also in `/root/run-sK.txt`). At 13:11 all three
  were past iteration 40 with about 19.9 GB on each card. At the check 2 speed, 75000 iterations take about
  26 to 27 hours.
- **Power-off window.** `tmux` window `poweroff` (`/root/watch-poweroff.sh`), started 13:09: shuts the
  machine down once `pulled-ok` holds for all three folders. At 13:12 it held for none.
- **Copies.** Three `pull_cloud.sh` loops on the PC (WSL, host `p12r`, port 15073) into
  `~/p12r-cloud/rent-gru-sK-nosucc`, started 13:10 Beijing time as background jobs of the Claude session;
  they stop if that session or the PC stops and can be started again (`~/p12r-cloud/pull.sh K`). Their logs
  `~/p12r-cloud/pull-sK.log` begin with lines of earlier runs.
- No course of 1450000–1450149 has been flown.

### Replication: first day of the runs and the cluster reading (2026-12-11)

- **Check 0, console side.** The AutoDL console has no power-on field. Its spending page (read by Claude in
  the user's browser, shown in the PC's time zone) has a first charge for the machine of 0.50 yuan at
  2026-12-11 12:59:59 Beijing time: 183 seconds at 9.84 yuan per hour, so billing began at about 12:56:56,
  2 seconds from the ledger's 12:56:54. The balance after that charge was 93.86 yuan (about 9.5 hours); the
  user was told at 00:25 EST. The machine was still running at 00:56 Beijing time on 2026-12-12; the balance
  was not read again by Claude.
- **Old folders on the machine.** On the user's instruction, `rent-mlp-s2-nosucc` (5.1 GB; the local copy
  equal by `rsync -c`, `shutdown.txt` copied first) and `chk2-gru-c0` to `chk2-gru-c2` were deleted at about
  13:20 Beijing time. 42 GB free afterwards.
- **Copies stopped for about 11 hours.** The PC shut down; the three pull loops ended with the local copies
  at about iteration 1600 (about 00:40 EST). Restarted at 11:58 EST on 2026-12-11; within a minute each local
  folder held `ckpt-000000` to `ckpt-032000`. The runs were not affected.
- **Progress** at 2026-12-12 01:01 Beijing time (12:01 EST on 12-11): iterations 32310, 33060, 33100 for
  seeds 0, 1, 2; about 1.30 seconds per iteration; expected end about 16:15 Beijing time on 12-12.
- **Cluster reading** (the user typed, 2026-12-11 about 12:30 EST, `sshare -U -u $USER -n -P -o GrpTRESRaw`,
  account `rob_gy_6323-2026fa`): `gres/gpu=13739` of 18000 GPU-minutes, so **71.0 GPU-hours left**;
  `cpu=187887` of 360000 CPU-minutes, 172113 left. `sacct`: 72152 `p12r-fly` 00:06:50; 72160, 72300, 72302,
  72301 `p12r-gpu` 00:18:12, 00:14:42, 00:17:38, 00:23:13 (1.23 GPU-hours), all COMPLETED. Since the
  2026-12-07 reading (13437) the account used 302 GPU-minutes.
- **Rule on the reading** (plan, 15.16 item 4): 71.0 is at least 64, so the rule allows both cluster runs.
  Two 32-hour limits reserve 64 GPU-hours and 46080 CPU-minutes, which leaves 7.0 GPU-hours for the five
  scoring jobs (limit 0.75 hours each) and the GPU-simulator job. No cluster run had been submitted when
  this was written.
- **Cluster launch** (the user typed, 2026-12-11 about 13:05 EST, Jupyter-app terminal, in
  `p12r-repo`). The clone was on `yikai-supermimic` at `1d49fe2`; `git diff 1d49fe2 39dfbc2 -- dreamnav
  scripts/p12r/hpc` is empty (checked on the PC), but the flight and table scripts differ, so the clone was
  switched first: `git fetch origin && git checkout yikai-nosucc-replication`, `git rev-parse --short HEAD`
  printed `39dfbc2`. The budget was not read again after the 12:30 reading. Then, with
  `R=/scratch/$USER/p12r/runs`:
  `sbatch --time=32:00:00 scripts/p12r/hpc/train.sbatch mlp 1 75000 $R/clu-mlp-s1-nosucc nosucc` → job
  **73542**; `sbatch --time=32:00:00 scripts/p12r/hpc/train.sbatch mlp 2 75000 $R/clu-mlp-s2-nosucc nosucc`
  → job **73543**. Start times and the first output lines (`commit=`, `TRAIN variant=`) not yet read.
- **Cluster nodes did not come up; no training started.** `sacct -D -X` (the user typed, about 13:53 EST;
  times UTC): from 18:06 to 18:52 each job was given a node 12 times (`b-19-105`, `b-19-4`, `b-19-5`,
  `b-19-16`, `b-19-111`, `b-19-42`, `b-19-3`, `b-19-27`, `b-19-35`, `b-19-8`, `b-19-28`, `b-19-37`,
  `b-19-36`, `b-19-34`, `b-19-51`, `b-19-29`, `b-19-22`), sat in `CF` for 1:14 to 1:58 and was `REQUEUED`,
  one attempt about every 4 minutes. No `p12r-train-73542.out` or `-73543.out` in `p12r-repo` and no
  `clu-mlp-s1-nosucc` or `clu-mlp-s2-nosucc` folder under `runs`, so neither run has launched.
- **The failed attempts are charged.** `sshare` at about 14:00 EST: `gres/gpu=13779` (13739 at 12:30),
  `cpu=189636` (187887): 40 GPU-minutes used with no training, **70.35 GPU-hours left**; the loop costs
  about 0.45 GPU-hours per hour. Claude advised `scontrol hold 73542,73543` (a hold keeps the submission;
  a later `scontrol release` is not a second launch).
- **Cause is the partition, not the job.** `train.sbatch` is unchanged since `9d14f6d` (job 63788 ran with
  it) and asks for what `gpu.sbatch` asks (jobs 72300 to 72302 ran on 2026-12-10). `sinfo -p c12m85-a100-1`
  (about 14:00 EST): 19 nodes `idle%` or `drained#`, reasons `ResumeTimeout reached` and `Not responding`,
  holding jobs of other users (73235 to 73631). `scontrol show job 73543`: `Restarts=14 ExitCode=0:0`.
- **Both jobs cancelled before any launch** (the user typed, about 14:04 EST). `scontrol hold 73542,73543`
  and `scontrol update JobId=... StartTime=now+3hours` both answered `Unspecified error`; then
  `scancel 73542 73543`, and `squeue` showed neither. About 15 charged attempts per job; the counter was
  not read after the cancel. Under 15.16 item 2 the two runs are to be resubmitted by hand, same commit
  (`39dfbc2`) and same lines, once the partition runs jobs again; that submission is the first launch of
  each run. The budget is read again before it, and the rule of 15.16 item 4 is applied to that reading.
- **Second attempt, one job as a probe, also cancelled before any launch** (the user typed, 2026-12-11 about
  14:10 to 14:20 EST). Reading before it: `gres/gpu=13785` of 18000 = 70.25 GPU-hours left (at least 64, so
  the rule of 15.16 item 4 allows both runs). `squeue -p c12m85-a100-1 -t R` listed 9 running jobs of other
  users, the newest started about 1.5 h earlier (before the failures of about 14:00). Only seed 1 was
  submitted, from `/scratch/ys4035/p12r-repo` at `39dfbc2`, same line as above → job **73666**. It went
  `CONFIGURING` on `b-19-23` (`StartTime=2026-12-11T19:12:04` on the cluster clock, taken as UTC),
  then `PENDING` with `Restarts=1`, `CONFIGURING` on `b-19-123`, then `PENDING` with `Restarts=2`
  (`StartTime` 19:18:12). `scancel 73666`; `squeue -u $USER` no longer listed it. No `p12r-train-73666.out`
  was reported and nothing trained. Reading after the cancel: `gres/gpu=13787` = 70.22 GPU-hours left (2
  GPU-minutes for the two attempts). Seed 2 was not submitted. Nothing is queued. Next submission waits for
  a job of any user on this partition with a start time after 19:18 on the cluster clock.
- **Third attempt: `clu-mlp-s1-nosucc` launched** (the user typed, 2026-12-11, cluster clock). Three jobs of
  other users had started at 21:31 to 21:35. Reading before the submission: `gres/gpu=13787` = 70.22
  GPU-hours left (rule of 15.16 item 4 allows both runs). Same line as above for seed 1 → job **73906**.
  First boot (`b-19-125`, `StartTime` 21:43:35) failed (`Restarts=1`); the second started on `b-19-25` at
  **21:50:04** and was `RUNNING` 15:44 later. This is the first launch of the run. First lines of
  `p12r-train-73906.out`: `TRAIN arm=mlp seed=1 N=75000 out=/scratch/ys4035/p12r/runs/clu-mlp-s1-nosucc
  limit=1-08:00:00 wall_limit_s=113400 commit=39dfbc27f256ff2884e3af0bd214694c3cddc780`, `TRAIN
  variant=nosucc flags=--no-success-term`, `TRAIN gpu NVIDIA A100-SXM4-40GB`, `TRAIN progress before: 0`.
- **`clu-mlp-s2-nosucc` submitted** right after, same line for seed 2 → job **73934**. Six boots failed
  (`Restarts=6` at 22:28:37, first attempt on `b-19-199` at 22:06:35), no `p12r-train-73934.out`, nothing
  trained; meanwhile jobs of other users started at 22:13, 22:22 and 22:25. Claude advised `scancel 73934`;
  a later `squeue -u $USER -p c12m85-a100-1` listed only 73906 and 73952, so 73934 is gone. The budget
  reading after it was not pasted.
- **`clu-mlp-s2-nosucc` launched** on the resubmission, same line from `p12r-repo` → job **73952**:
  `CONFIGURING` at 22:31:17, `RUNNING` with `Restarts=0` at 22:32:17 on `b-19-7` (`StartTime`
  **22:32:04**). This is the first launch of the run. First lines of `p12r-train-73952.out`: `TRAIN arm=mlp seed=2
  N=75000 out=/scratch/ys4035/p12r/runs/clu-mlp-s2-nosucc limit=1-08:00:00 wall_limit_s=113400
  commit=39dfbc27f256ff2884e3af0bd214694c3cddc780`, `TRAIN variant=nosucc flags=--no-success-term`, `TRAIN
  gpu NVIDIA A100-SXM4-40GB`, `TRAIN progress before: 0`.
- **The three rented GRU runs ended and are copied** (2026-12-12, about 03:50 EST = 16:50 Beijing).
  `rent-gru-s0-nosucc`, `-s1-`, `-s2-` each reached `ckpt-074999` on machine 002 (seed 1 by 03:01 EST,
  seed 2 a few minutes later, seed 0 between 03:01 and 03:48 EST), about 27.7 h after the start. Speeds
  read during the runs: 1.24 to 1.40 s/it. The trainer's last cost lines read about 177 yuan (`CLOUD
  cost=177.2986` at 03:01 EST, seeds 0 and 2 still running). Local copies in WSL
  `~/p12r-cloud/rent-gru-sK-nosucc`: each has 76 `ckpt-*` entries including `ckpt-074999`, a `log.jsonl`
  of 7500 lines ending at iteration 74990, 2.7 GB; `pull_cloud.sh` printed `PULL verified, PULLED written`
  for all three and `PULLED` existed in all three run folders on 002 at 16:51:46 Beijing. The seed 0 pull
  loop was restarted by hand at 03:49 EST to skip its 30-minute wait. `/root/watch-poweroff.sh` then ran
  `shutdown`: ssh answered `Connection closed` at 03:51:54 EST and the machine was unreachable at
  03:52:02 EST. The billing stop in the AutoDL console was not read. The pull loops on the PC were stopped.
- **The three rented GRU runs copied to the cluster** (2026-12-12, afternoon EST). Upload file built in WSL:
  `~/p12r-cloud/p12r-rent-gru.tgz`, 6 068 056 370 bytes, 1717 entries, without `resume*.pt`, sha256
  `7178ce6a…c7cd59`. Uploaded by the user with the Jupyter file browser to `/scratch/ys4035/p12r` as six
  pieces (`split -b 1000M`) and joined with `cat`; a first `sha256sum` there read `4d08644a…817a30` (not a
  match, nothing unpacked), a second read `7178ce6a…c7cd59` (match). Unpacked into `runs/`: each of
  `rent-gru-s0/s1/s2-nosucc` shows 76 `ckpt` entries and a `log.jsonl` of 7500 lines. Old upload pieces
  (`p12r-rent.tgz.part-*`, `p12r-rent-parts.sha256`) and the new pieces were removed; the `.tgz` files stay.
- **Both cluster runs ended** (pasted by the user). `sacct`: 73906 `COMPLETED`, elapsed 1-01:31:09, exit
  `0:0`; 73952 `COMPLETED`, elapsed 1-01:20:31, exit `0:0`. Both `.out` files end `TRAIN exit=0 progress
  after: 75000 target: 75000` / `TRAIN done`; the newest checkpoint of both run folders is `ckpt-074999`.
  No resubmission, no node failure; no `absent` entry. Budget reading after both ended (`sshare`):
  `gres/gpu=16849` of 18000 (1151 A100-minutes, 19.2 h left), `cpu=233223` of 360000 (126 777 left). The
  reading before, with both still running (about 21.5 h in): `gres/gpu=16364`, `cpu=225129`.
- **The five select jobs** (2026-12-12 evening EST; cluster repo at `39dfbc2`, `git status` showing only
  untracked job output files). One `sbatch --time=02:00:00 … fly_cpu.sbatch … select_part2.py` per run:
  76239 `rent-gru-s0-nosucc`, 76240 `rent-gru-s1-nosucc`, 76241 `rent-gru-s2-nosucc`, 76242
  `clu-mlp-s1-nosucc`, 76243 `clu-mlp-s2-nosucc`. `ls /scratch/$USER/p12r/final15` after the submission:
  `No such file or directory`, as required. `sacct`: all five `COMPLETED`, elapsed 00:02:15, 00:02:17,
  00:02:17, 00:02:20 (76242), 00:02:10 (76243); `p12r-fly-76239.out` ends `FLY exit=0`. Job 76242 was first
  shown in state `CF` on b-10-14 for 1:08 and then ran on b-10-2; its single recorded run is the 00:02:20 one.
- **The PyBullet job, replication span** (2026-12-12 evening EST): `ls select | grep -c nosucc` read 8 (the
  five new files and the three `rent-mlp` ones) and `p12r-fly-76242.out` ended `FLY exit=0`; then one
  `sbatch … fly_cpu.sbatch … final_fly.py --span replication … --sim pybullet … --workers 24` from
  `p12r-repo` at `39dfbc2` → job **76275**, submitted once. `sacct`: `COMPLETED`, elapsed 00:08:10, exit
  `0:0`. Last lines of `p12r-fly-76275.out`: `FINAL P-sim s1 final pybullet ckpt-final gp=0.9632
  success=136/150 (flown)`, `FINAL P-sim s2 final pybullet ckpt-final gp=0.9469 success=136/150 (flown)`,
  `FINAL pybullet rows 36/36`.
- **Snapshot scoring submitted** with the PyBullet job running, one `sbatch --time=00:45:00 … gpu.sbatch …
  score_snaps.py` per run: 76277 `clu-mlp-s1-nosucc`, 76278 `clu-mlp-s2-nosucc`, 76279
  `rent-gru-s0-nosucc`, 76280 `rent-gru-s1-nosucc`, 76281 `rent-gru-s2-nosucc`.
- **The GPU-simulator job, replication span**, submitted after `FINAL pybullet rows 36/36`: one `sbatch …
  gpu.sbatch … final_fly.py --span replication … --sim gpusim` from `p12r-repo` at `39dfbc2` → job
  **76292**, submitted once.
- **Causal sentence, manual check (spec 15.16 item 5)**, typed by the user on 2026-12-12: `diff
  $R/clu-mlp-s1-nosucc/hardware.txt $R/mlp-s1/hardware.txt` and the same for seed 2 both printed nothing.
  `sha256sum /scratch/$USER/p12r-pools/*.pt`: `score.pt` `5982a22b3c2d5d2727b72cfcb907f50a0f624b5140b8c27cc595b0e759230270`,
  `train.pt` `0b5c560abc19720159538bf3e6f34aa9059b4da04cd1e135c7440afefae2ca37`: equal to the cluster values
  written in the table above ("`train.pt` sha256" / "`score.pt` sha256") for the rented check 1. That
  earlier value was read after the main runs had ended, not during them; no hash was taken at the time of
  the main runs. `image.txt` and the overlay were not recorded by `train.sbatch` and were not compared.
- **Scoring job 76280 (`rent-gru-s1-nosucc`) never ran.** `squeue` showed it in state `CF` on b-19-80 for
  1:54; then `sacct -j 76280`: `CANCELLED+`, `Start None`, `End 2026-12-13T01:00:01`, `NodeList None
  assigned`, elapsed 00:00:00, no reason given. The user did not cancel it. No `score.json` existed in any
  of the five run folders at that time. Resubmitted with the same line → job **76295** (plan: a scoring
  job that has not run is rerun before the table is read). In the same listing the GPU-simulator job 76292
  went from `CF` on b-19-138 back to `PD (BeginTime)` without running; it was left in the queue.
- **Snapshot scoring ended**: `sacct` 76279 `COMPLETED` 00:17:25, 76277 00:24:08, 76278 00:17:51, 76295
  00:16:50, 76281 00:13:28, all exit `0:0`. Per run folder, `ckpt-*` folders / `ckpt-*/score.json` files:
  `clu-mlp-s1` 76/76, `clu-mlp-s2` 76/76, `rent-gru-s0` 76/76, `rent-gru-s1` 76/76, `rent-gru-s2` 76/76. No
  snapshot is left unscored, so no `W1: not evaluated (budget)` line is expected.
- **GPU-simulator job 76292 ended `TIMEOUT`** at 00:30:01 (the 30-minute default of `gpu.sbatch`; the
  plan line carries no `--time`). It had stored rows: the last lines of `p12r-gpu-76292.out` are `FINAL
  S-gru-nosucc s0 final gpusim ckpt-074999 gp=0.9993 success=149/150 (flown)`, `… s1 … gp=0.9938
  success=146/150 (flown)`, `… s2 … gp=0.9928 success=144/150 (flown)`; `FINAL-replication.json` is 335 837
  bytes, last written 2026-12-13 01:42:27 cluster clock. No `FINAL gpusim rows` line was printed.
  `final_fly.py` stores each row as it is flown and never flies a stored row again, so the same line is
  submitted again with `--time=02:00:00` to fly only the missing rows. Budget reading after these jobs
  (`sshare`): `gres/gpu=17003` of 18000 (997 A100-minutes, 16.6 h left), `cpu=237567`.
- **The GPU-simulator rows completed on the second job.** `sacct -X -j 76292`: start 2026-12-13T01:14:58,
  end 01:44:59, `TIMEOUT`; `grep -c ' gpusim '` on its `.out` read 18. The same line with
  `--time=02:00:00` → job **76412**: `COMPLETED`, elapsed 00:06:16, exit `0:0`. It printed three flown
  rows, `FINAL P-sim s0 final gpusim ckpt-final gp=0.9689 success=141/150 (flown)`, `… s1 … gp=0.9632
  success=138/150 (flown)`, `… s2 … gp=0.9718 success=142/150 (flown)`, then `FINAL gpusim rows 20/20`.
  A stored row is skipped without a printed line, so 76412 flew exactly these three and 76292 had stored
  17; the 18th matching line of the first `.out` is taken to be the echoed command line (`--sim gpusim
  --psim-train`), not a row (not read back). No row was flown twice.
- **Table job submitted**: `sbatch --time=00:10:00 … fly_cpu.sbatch … final_part2.py --span replication …
  --out $W/final15/replication.json` → job **76503**.

## Replication final test (spec section 15; cluster jobs of 2026-12-12 on 39dfbc2)

Five new full-length runs with the success term removed: three GRU runs on a rented three-card A100 machine
(`S-gru-nosucc`, seeds 0 to 2) and two MLP runs on the cluster partition of the main runs
(`S-mlp-nosucc-clu`, seeds 1 and 2). They were flown with the three rented MLP runs of section 14, the six
original S finals and the six PPO finals on the span 1450000–1450149, which was flown once and is spent.
All numbers below are the tool's (`final_part2.py`, job 76503: `COMPLETED`, 00:00:14, exit `0:0`, last line
`FLY exit=0`), pasted by the user. On the cluster: `replication.json` 22 937 bytes, sha256
`0bfef0a9f795427aafd6bf2f631e31ab236525db48377c38b9d3e79194f6b4df`; `FINAL-replication.json` 353 555 bytes,
sha256 `9398cfade98e03f31122207de29dc029464108c10e43a9aa9a88334dbb085e14`. Neither file has been copied to
the PC.

**Successes out of 150, PyBullet (mean goal progress in brackets; the save flown under each label).**

| Run | final | best_on_c | median_of_last3 | final, GPU simulator |
|---|---|---|---|---|
| S-gru-nosucc s0 | 149 (0.9993) | 150 (1.0000), `004000` | 149 (0.9959), `064000` | 149 (0.9993) |
| S-gru-nosucc s1 | 147 (0.9941) | 147 (0.9915), `008000` | 148 (0.9922), `068000` | 146 (0.9938) |
| S-gru-nosucc s2 | 141 (0.9853) | 150 (1.0000), `004000` | 145 (0.9957), `064000` | 144 (0.9928) |
| S-mlp-nosucc-clu s1 | 134 (0.9932) | 149 (0.9962), `004000` | 145 (0.9966), `064000` | 133 (0.9952) |
| S-mlp-nosucc-clu s2 | 145 (0.9987) | 149 (0.9953), `004000` | 150 (1.0000), `068000` | 144 (0.9984) |
| S-mlp-nosucc s0 (rented) | 149 (0.9998) | 150 (1.0000), `008000` | 149 (0.9997), `068000` | 146 (0.9976) |
| S-mlp-nosucc s1 (rented) | 148 (0.9947) | 148 (0.9964), `012000` | 146 (0.9990), `068000` | 148 (0.9947) |
| S-mlp-nosucc s2 (rented) | 145 (0.9987) | 149 (0.9953), `004000` | 150 (1.0000), `068000` | 144 (0.9984) |
| S-mlp s0 / s1 / s2 (control) | 0 (0.8634) / 0 (0.8224) / 5 (0.8855) | – | – | 0 (0.8626) / 0 (0.8237) / 6 (0.8943) |
| S-gru s0 / s1 / s2 (control) | 3 (0.9256) / 2 (0.8730) / 1 (0.9047) | – | – | 3 (0.9207) / 0 (0.8783) / 1 (0.8998) |
| P-gpu s0 / s1 / s2 | 122 (0.8963) / 133 (0.9467) / 140 (0.9642) | – | – | 122 (0.8954) / 137 (0.9500) / 139 (0.9541) |
| P-sim s0 / s1 / s2 | 145 (0.9826) / 136 (0.9632) / 136 (0.9469) | – | – | 141 (0.9689) / 138 (0.9632) / 142 (0.9718) |

**Outcomes of the final-save flights in PyBullet** (parked = timeout with goal progress at or above 0.90,
counted as a failure; sums of the tool's `ROW` lines):

| Arm | flights | success (95 % interval) | parked | collision | other timeout |
|---|---|---|---|---|---|
| S-gru-nosucc | 450 | 437 (0.951–0.983) | 7 | 4 | 2 |
| S-mlp-nosucc-clu (seeds 1, 2) | 300 | 279 (0.895–0.954) | 20 | 0 | 1 |
| S-mlp-nosucc (rented) | 450 | 442 (0.965–0.991) | 7 | 0 | 1 |
| S-mlp (control) | 450 | 5 (0.005–0.026) | 370 | 4 | 71 |
| S-gru (control) | 450 | 6 (0.006–0.029) | 402 | 1 | 41 |
| P-gpu | 450 | 395 (0.844–0.905) | 0 | 55 | 0 |
| P-sim | 450 | 417 (0.899–0.947) | 5 | 24 | 4 |

**Verdicts (from the tool; every criterion passes).**

| Criterion | Verdict | Numbers |
|---|---|---|
| G1 no collapse: final ≥ best_on_c − 15 on 2 of 3 GRU runs | PASS | final 149, 147, 141; best_on_c 150, 147, 150 |
| G2 GRU finals ≥ 360 of 450, each seed ≥ 100 | PASS | 437 |
| G3 GRU total not more than 45 under P-gpu (read with G2) | PASS | +42 |
| M1 no collapse: final ≥ best_on_c − 15 on both cluster runs | PASS | final 134, 145; best_on_c 149, 149 |
| M2 cluster finals ≥ 240 of 300, each seed ≥ 100 | PASS | 279 |
| M3 cluster total not more than 30 under P-gpu seeds 1, 2 (read with M2) | PASS | +6 |
| M4 no gross machine effect: cluster minus rented, at most 15 per seed | PASS | −14, 0 |
| R1 rented MLP finals ≥ 360 of 450, each seed ≥ 100 | PASS | 442 |
| R2 rented MLP total not more than 45 under P-gpu (read with R1) | PASS | +47 |
| W1 cluster runs cross 0.90 below 2 461 696 transitions | PASS | both runs |

- Controls: S-mlp finals 5 of 450, S-gru finals 6 of 450, cluster pair `mlp-s1` + `mlp-s2` 5 of 300 (band:
  at most 30); the tool reads all three as `collapse repeated`.
- Paired differences in successes of 450 (300 for the cluster arm), 95 % interval: S-gru-nosucc − P-gpu +42
  (+25.8 to +58.2); S-mlp-nosucc-clu − P-gpu +6 (−7.3 to +19.3); S-mlp-nosucc − P-gpu +47 (+31.5 to
  +62.5); S-gru-nosucc − S-mlp-nosucc −5 (−13.5 to +3.5).
- `SENTENCE GRU no-late-collapse allowed: True`. Wording of spec 15.9: "the GRU runs without the success
  termination show no late collapse where the original GRU runs collapse, on fresh courses, and the final
  policy is within 0.10 of P-gpu". Never "removed by": variant and machine differ together.
- `SENTENCE cluster causal wording allowed: True; also needs the hardware/pool/image check of 15.16 item 5`.
  Result of that check (recorded above, "Causal sentence, manual check"): both `hardware.txt` diffs are
  empty; the pool hashes equal the cluster values read after the main runs had ended; no hash was taken at
  the time of the main runs, and `image.txt` and the overlay were never recorded, so those two conditions
  of 15.16 item 5 are **not shown**, only not contradicted. Whether the causal wording is used with that
  caveat stated, or the GRU-style wording is used instead, is the user's decision; it is not made here.
  **Decided by the user, 2026-12-13: the causal wording is used, with the caveat stated** (the image and
  the overlay of the main runs were never recorded, and the pool hash was read only after they had ended).
- Sim-to-sim: all 20 `GAP` lines PASS (limit 0.05; largest difference 0.0249, P-sim s2).
- Section 14 repeated on a second span (R1, R2): rented MLP 442 of 450 here, 441 of 450 on 1440000–1440149.
  P-gpu scores 395 here against 416 there (seed 0: 122 against 140).

**Readings close to a limit, and one identity not yet explained.**

- M1 passes at its limit for cluster seed 1: final 134 against best_on_c 149, a drop of exactly 15, with 15
  parked flights. M4 for the same seed is −14 against a limit of 15 (rented 148). One more failed flight
  would have failed M1.
- **Cluster seed 2 and rented seed 2 have identical rows** in every column: the same three labels
  (`004000`, `068000`, `074999`), the same outcome counts and the same goal progress to four decimals, in
  PyBullet and in the GPU simulator. The seed 1 pair differs (134 against 148, best_on_c `004000` against
  `012000`). Spec 15.16 item 5 states that same-seed runs on this partition diverge from iteration 20, so an
  identical policy at three saves was not expected. The cluster run's `COST` line carries its own log
  (wall 87 436 s, 0.90 crossed at 418 s; the rented run's was 397 s), so the run folder is not simply the
  rented folder.
- **Checked (typed by the user on the cluster, 2026-12-12): the seed 2 policies are the same bytes.**
  `sha256sum` of `actor.pt` in `clu-mlp-s2-nosucc` and in `rent-mlp-s2-nosucc` is equal at all three saves:
  `ckpt-004000` `6a153bbe…9fed3b`, `ckpt-068000` `f0e5a19b…57caef`, `ckpt-074999` `3f0ec0d4…192fcd` (the PC
  copy of the rented run gives the same three values). The seed 1 finals differ: cluster `45da99e8…ab9c33`,
  rented `92f89223…822683`. The two seed 2 folders are separate (`ls -ld`: last changed Dec 12 23:52 and
  Dec 10 02:15); the cluster `ckpt-074999/meta.json` names `out` `…/runs/clu-mlp-s2-nosucc`, `seed` 2,
  `no_success_term` true, `wall_s` 87 435.6; line 2 of both `log.jsonl` files (iteration 10) is equal in its
  first 300 characters. So the cluster seed 2 run is a real second run that reproduced the rented seed 2
  run bit for bit (both on an A100; the rented card reads `A100-PCIE-40GB`), while seed 1 did not. Why one
  seed reproduces and the other does not was not looked into; the divergence "from iteration 20" of 13.6
  does not hold for this pair.
- What this changes in the reading: M4's seed 2 difference of 0 is an exact repeat, not a second sample,
  and the seed 2 rows of the cluster arm carry no flight information beyond the rented seed 2 rows. M1 to
  M3 and W1 still count two cluster runs, as the frozen rules do (15.10: a run counts if it reaches
  `ckpt-074999` from one launch); the cluster arm holds one policy not seen before (seed 1, 134 of 150).
  The two seed 2 runs are the only same-seed repeat in the phase and give no noise floor for M4.

**Cost rows (from the tool; 307 200 000 transitions and 3 931 766 784 imagined steps in every run).**

| Run | wall-clock | 0.90 crossed at (transitions, s) | 0.95 crossed at | step-7 RMS root_pos / root_ori / int_yaw / drpy |
|---|---|---|---|---|
| rent-gru-s0-nosucc | 95 465 s (26.5 h) | 823 296, 258 s | 823 296, 258 s | 0.0103 / 0.0096 / 0.0549 / 0.0771 |
| rent-gru-s1-nosucc | 93 066 s (25.9 h) | 1 232 896, 399 s | 1 232 896, 399 s | 0.0130 / 0.0118 / 0.0729 / 0.0050 |
| rent-gru-s2-nosucc | 93 794 s (26.1 h) | 823 296, 252 s | 1 232 896, 375 s | 0.0107 / 0.0113 / 0.0562 / 0.0052 |
| clu-mlp-s1-nosucc | 87 840 s (24.4 h) | 1 642 496, 667 s | 1 642 496, 667 s | 0.0067 / 0.0072 / 0.0955 / 0.0246 |
| clu-mlp-s2-nosucc | 87 436 s (24.3 h) | 823 296, 418 s | 823 296, 418 s | 0.0059 / 0.0067 / 0.0843 / 0.0044 |

The rented GRU runs shared one three-card machine; their wall-clock is not compared with the cluster rows.

**Wall-clock to 0.90 against P-gpu (read from numbers already in this document, 2026-12-13; no new run, no
criterion, report only).** Same cluster partition (A100) on both sides: P-gpu crossed 0.90 at 444 / 439 /
443 s (2 461 696 transitions each; prediction 3 table above); the cluster no-success-term MLP runs crossed
at 667 s (seed 1, 1 642 496 transitions) and 418 s (seed 2, 823 296 transitions). So in wall-clock time the
model-trained arm is not shown to be faster than P-gpu: one seed is 25 s ahead, the other 224 s behind. The
advantage is in simulator transitions only (0.82 M and 1.64 M against 2.46 M). Other hardware, not compared:
rented MLP runs 285 / 421 / 397 s, rented GRU runs 258 / 399 / 252 s. Limits: a crossing is read at a save,
and saves are 409 600 transitions apart, which is about 75 s of P-gpu training and about 170 to 210 s of a
cluster MLP run, so the 25 s lead of seed 2 is inside one save interval; two cluster runs, and seed 2 is the
bit-for-bit repeat of the rented seed 2 policy (397 s there, 418 s here: the same computation timed twice).

**Limits.** The variant was chosen after the first final test had been seen; the rules of section 15 were
frozen and pushed before any of the five runs was launched. GRU: variant and machine differ together from
the GRU controls. Cluster MLP: two seeds, not a paired design. M4 has no same-machine repeat to give a
noise floor, and the scores are near the ceiling. Three seeds per rented arm.

## Exploratory: why the success term parks the policy (2026-12-12)

**Status: exploratory, no pre-registered criterion.** Saved checkpoints only, local 4090, C courses
1350000–1350049 (already spent); no test course touched, nothing trained. Tool:
`scripts/p12r/diag/succ_grad_probe.py` (tests: `tests/test_p12r_succ_grad_probe.py`), run with
`scripts/p12r/diag/succ_grad_run.sh <seed>`. S-mlp only (the GRU arm was not probed).

**Question.** The as-specified S policies stop 0.41–0.44 m from goal 3 and time out; the nosucc variant does
not. Does the imagined success termination itself produce a gradient that pushes the actor away from the goal?

**Method.** The as-specified final actor of each seed is flown on the 50 C courses in the GPU simulator; the
rows still flying on the last leg at step 590 are the park states (49, 43 and 44 of 50 for seeds 0, 1, 2; median
distance to goal 3 0.416, 0.498, 0.421 m). Each park state is moved along its own line to goal 3 to
d = 0.20 … 1.00 m, everything else unchanged (a what-if, not a flight); 7 of 559 moved rows of seed 1 are
dropped for a collision probability above 0.01, none for the other seeds. From every row the saved as-specified
world model, actor and critic of one save (4000, 37000, 74999) are rolled 32 steps exactly as in
`policy_learner.update` (fp32), and the gradient of the return is taken with respect to a constant push toward
goal 3 added to every action. That gradient is split exactly into four paths that sum to it: through the
rewards, through the bootstrap value, through the collision part of the survival product, and through the
success part of the survival product. "flag" is the gradient of the same rollout with the success term removed
from the survival (what `no_success_term` computes for the same weights and states). Positive = toward the goal.

**Result 1 (gradient split).** Over the 72 cells with d = 0.30 … 0.60 m (3 seeds × 3 saves × 8 distances):

| quantity | cells |
|---|---|
| success path points away from the goal | 61 of 72 |
| gradient with the success term removed points toward the goal | 55 of 72 |
| total gradient points away | 37 of 72 |
| success path larger in size than the reward path | 30 of 72 |
| collision path larger than 0.005 in size | 0 of 72 |

The 11 cells where the success path does not point away are seed 2 at save 4000 (6 cells, all below 0.1 in
size; that actor still flies through the goal) and seed 1 at save 37000 (4 cells, with single-cell means up to
+8) plus one seed 1 cell at save 4000. Means over the rows, d in metres:

| seed | save | d | V spec | V nosucc | first action toward goal | total | reward | value | success | flag | share of rows away |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 4000 | 0.30 | 0.28 | 8.76 | −0.10 | −0.56 | +0.32 | +0.00 | −0.88 | +0.22 | 0.31 |
| 0 | 4000 | 0.40 | 0.46 | 9.92 | +0.46 | −0.94 | +0.53 | −0.00 | −1.47 | +0.18 | 0.16 |
| 0 | 4000 | 0.50 | 0.73 | 10.82 | +0.69 | −0.21 | +0.61 | −0.00 | −0.82 | +0.16 | 0.10 |
| 0 | 37000 | 0.30 | 1.15 | 10.72 | −0.27 | −3.30 | −0.35 | −1.38 | −1.51 | −4.74 | 0.69 |
| 0 | 37000 | 0.40 | 1.72 | 12.09 | +0.16 | −0.54 | +0.21 | −0.03 | −0.71 | +0.17 | 0.59 |
| 0 | 37000 | 0.50 | 2.30 | 12.61 | +0.56 | −2.11 | −3.20 | +1.73 | −0.74 | −1.62 | 0.51 |
| 0 | 74999 | 0.30 | 2.58 | 8.79 | −0.89 | −0.03 | +0.35 | +0.06 | −0.44 | +0.61 | 0.63 |
| 0 | 74999 | 0.40 | 2.92 | 9.55 | −0.17 | +0.43 | +0.15 | +0.42 | −0.14 | +0.57 | 0.20 |
| 0 | 74999 | 0.50 | 3.26 | 10.75 | +0.26 | +0.43 | +0.58 | −0.05 | −0.11 | +0.53 | 0.39 |
| 1 | 4000 | 0.30 | 0.02 | 9.23 | −0.30 | +0.85 | +0.41 | +0.21 | +0.23 | +1.68 | 0.05 |
| 1 | 4000 | 0.40 | 0.17 | 10.25 | −0.02 | +0.00 | +0.87 | −0.04 | −0.82 | +0.33 | 0.16 |
| 1 | 4000 | 0.50 | 0.39 | 11.19 | +0.18 | −0.03 | +0.94 | −0.08 | −0.88 | +0.52 | 0.12 |
| 1 | 37000 | 0.30 | 1.55 | 9.05 | −0.44 | −1.92 | −0.33 | −0.70 | −0.94 | −1.16 | 0.81 |
| 1 | 37000 | 0.40 | 1.94 | 9.63 | −0.08 | +1.09 | +2.12 | −1.69 | +0.64 | +0.47 | 0.56 |
| 1 | 37000 | 0.50 | 2.44 | 9.86 | +0.28 | +3.96 | −0.73 | −0.17 | +4.91 | −0.02 | 0.56 |
| 1 | 74999 | 0.30 | 1.83 | 9.34 | −0.75 | −1.44 | +0.99 | −1.15 | −1.29 | −0.01 | 0.72 |
| 1 | 74999 | 0.40 | 2.60 | 10.05 | −0.53 | +0.41 | +1.61 | −0.71 | −0.54 | +1.02 | 0.40 |
| 1 | 74999 | 0.50 | 3.19 | 10.37 | −0.01 | −1.69 | +2.34 | −3.30 | −0.68 | −0.83 | 0.53 |
| 2 | 4000 | 0.30 | 0.10 | 7.23 | −0.11 | +0.34 | +0.26 | −0.00 | +0.08 | +0.28 | 0.00 |
| 2 | 4000 | 0.40 | 0.19 | 8.46 | +0.78 | +0.36 | +0.31 | −0.00 | +0.04 | +0.15 | 0.00 |
| 2 | 4000 | 0.50 | 0.33 | 9.00 | +0.95 | +0.40 | +0.44 | −0.00 | −0.04 | +0.22 | 0.00 |
| 2 | 37000 | 0.30 | 1.45 | 8.65 | +0.36 | +0.13 | +0.19 | −0.00 | −0.06 | +0.63 | 0.00 |
| 2 | 37000 | 0.40 | 1.85 | 8.55 | +0.41 | −14.21 | +0.99 | −0.02 | −15.20 | −3.14 | 1.00 |
| 2 | 37000 | 0.50 | 2.38 | 9.35 | +0.61 | −11.43 | +1.07 | −0.56 | −11.94 | +1.51 | 0.98 |
| 2 | 74999 | 0.30 | 2.28 | 8.67 | −0.60 | −1.66 | −0.06 | −0.32 | −1.31 | −0.72 | 0.75 |
| 2 | 74999 | 0.40 | 2.80 | 9.45 | −0.17 | −0.28 | −1.13 | +0.95 | −0.10 | −0.18 | 0.41 |
| 2 | 74999 | 0.50 | 3.25 | 9.89 | +0.39 | −2.12 | −1.72 | −0.34 | −0.06 | −2.08 | 0.64 |

Reading. The success path is the one part of the actor gradient that points away from goal 3 in most cells,
and it is absent by construction when the flag is set: with the same weights and states the flag gradient
points toward the goal in 55 of 72 cells. Where the rollout still reaches the goal edge it is the largest term
(seed 0 at save 4000: −0.8 to −1.5 against a reward path of +0.3 to +0.6; seed 2 at save 37000: −5 to −15
against about +1). The size comes from the sharpness of the soft success: the sigmoid has a scale of
0.3 × 0.05 = 0.015 m, so a small move across the edge changes the survival of everything after it a lot, while
the goal bonus is hard and gives no gradient and the progress reward is worth 5 per metre. At the final saves
the success path is small at the park distance (−0.10 to −0.54 at 0.40 m) because the rollout no longer reaches
the edge (largest success probability in the rollout 0.001 for seed 0); the total there has no consistent sign
(10 of 24 cells away), as expected of a policy that has stopped moving.

**Result 2 (critic profile).** The expected dip of the as-specified critic inside 0.4 m is **not** there: both
critics rise with distance over the whole grid. What differs is the level: at the final saves the as-specified
critic gives 2.6–2.9 at 0.40 m, the nosucc critic 9.5–10.1. The as-specified critic's value at the edge grows
over training (0.02–0.28 at save 4000, 1.8–2.6 at the end), which is the "future worth keeping" that the
success path multiplies. At the final saves the 32 imagined rewards from a park state sum to a negative number
(−0.7, −1.5, −2.5 at 0.40 m for seeds 0, 1, 2), so the positive return there (logged Policy/return about 4)
comes from the bootstrap value, not from rewards. Why the critic holds that value was not examined.

**Result 3 (training logs).** Shares over the 1000 iterations before each point; term = logged
Policy/term_prob.

| run | 4000 | 10000 | 20000 | 37000 | 55000 | 74999 |
|---|---|---|---|---|---|---|
| mlp-s0 success / timeout % | 99 / 1 | 99 / 0 | 2 / 97 | 3 / 97 | 5 / 95 | 9 / 90 |
| mlp-s0 term | 0.195 | 0.192 | 0.0002 | 0.0008 | 0.0001 | 0.0008 |
| mlp-s1 success / timeout % | 96 / 3 | 99 / 1 | 98 / 2 | 13 / 87 | 2 / 98 | 24 / 76 |
| mlp-s1 term | 0.115 | 0.139 | 0.299 | 0.0011 | 0.0002 | 0.0017 |
| mlp-s2 success / timeout % | 98 / 1 | 38 / 61 | 99 / 1 | 2 / 97 | 15 / 84 | 3 / 97 |
| mlp-s2 term | 0.146 | 0.0009 | 0.224 | 0.0004 | 0.0012 | 0.0006 |
| nosucc s0–s2 success / timeout % | 100 / 0 | 100 / 0 | 100 / 0 | 100 / 0 | 100 / 0 | 100 / 0 |

The as-specified runs first learn to reach goal 3 (96–99 % training successes, imagined termination
probability 0.12–0.30 per step) and park later: seed 0 between 10000 and 20000, seed 1 between 20000 and
37000, seed 2 once near 10000, back by 20000, and again by 37000. Parking shows as the termination probability
falling to about 0.001, that is, the imagined rollouts stop touching the goal edge. The nosucc runs never park.
So the park is a late switch, not a failure to learn the route.

**What this supports.** With the success term in the survival product, the actor gradient contains a part that
pushes away from goal 3, that part is large near the goal edge compared with the progress reward, and it is
absent with the flag. Together with the nosucc replication this is the mechanism by which the term parks the
policy.

**Limits.** Exploratory; S-mlp only; 43–49 park states per seed, all from the final as-specified actor, moved by
hand, so states at d < 0.40 m are not states the final actor visits. The push gradient is not the parameter
gradient the optimiser used (fp32 here, bf16 actor and per-element clipping in training). Cell means are noisy
(single cells reach ±15) and 11 of 72 cells go the other way. The probe does not explain when a run switches
(thousands of iterations of 96–99 % successes come first, with the away-pointing path already present for
seeds 0 and 1 at save 4000) or why the as-specified critic values a park state at 2–3.

## Exploratory follow-up: when the run parks and what the park value is (2026-12-13)

Exploratory, no pre-registered criterion. It takes up the two points the section above left open. Nothing was
trained and no test course was flown: saved checkpoints of the three as-specified S-mlp runs and the 50 C
courses (1350000–1350049, already spent) only. Tool: `scripts/p12r/diag/park_switch_probe.py`, run with
`park_switch_sweep.sh` (local RTX, fp32); output `runs/phase12r/diag-switch/` (git-ignored). Every number below
is read from its `PSP` lines.

Per save the probe flies the deterministic actor on the 50 C courses in the GPU simulator, counts the outcome
at step 600, and takes the "parked" states: step 590 of the flights still flying on the last leg. On those
states it compares the save's own critic with (a) the critic's own training target, (b) the imagined rewards
of the save's own world model over 32 and over 960 steps, with no bootstrap, and (c) for the long flights, the
discounted simulator return with the time limit lifted (1550 steps). "Edge value" is the critic on the entry
states of save 4000 moved to 0.32 m from goal 3 (the same states for every save of a run).

### The sweep: saves 1000 to 40000, 600-step flights

Each cell: successes/timeouts of 50 · median park distance to goal 3 (m) · edge value at 0.32 m · critic on
the parked states · imagined 960-step return from them · share of them whose imagined rollout crosses goal 3.

| save | `mlp-s0` | `mlp-s1` | `mlp-s2` |
|---|---|---|---|
| 1000 | 16/33 · 0.86 · 0.9 · 1.7 · -0.6 · 0.19 | 21/28 · 0.52 · 1.1 · 1.2 · -0.9 · 0.09 | 8/41 · 0.52 · 1.0 · 1.5 · -0.4 · 0.22 |
| 2000 | 42/5 · 0.60 · 0.8 · 2.1 · -0.9 · 0.33 | 25/24 · 0.32 · 0.5 · 0.3 · -0.1 · 0.22 | 12/38 · 0.35 · 0.8 · 1.4 · -0.4 · 0.21 |
| 3000 | 31/19 · 0.31 · 0.8 · -0.0 · -0.1 · 0.05 | 32/18 · 0.31 · 0.5 · 0.8 · -0.5 · 0.13 | 33/17 · 0.31 · 1.0 · 0.7 · -0.4 · 0.18 |
| 4000 | 19/30 · 0.30 · 0.7 · 0.2 · -0.1 · 0.03 | 11/39 · 0.32 · 0.5 · 0.3 · 0.0 · 0.22 | 8/41 · 0.31 · 0.6 · 0.0 · -0.0 · 0.00 |
| 5000 | 25/25 · 0.35 · 0.5 · 1.3 · 0.0 · 0.08 | 6/44 · 0.31 · 0.6 · 0.0 · -0.0 · 0.10 | 19/31 · 0.31 · 0.6 · 0.3 · -0.0 · 0.13 |
| 6000 | 34/16 · 0.30 · 0.4 · 0.4 · -0.2 · 0.25 | 8/42 · 0.31 · 0.4 · 0.6 · 0.0 · 0.05 | 16/34 · 0.30 · 0.6 · 0.2 · -0.1 · 0.18 |
| 7000 | 22/28 · 0.91 · 0.6 · 1.9 · -0.7 · 0.00 | 31/19 · 0.30 · 0.9 · 0.2 · -0.1 · 0.11 | 19/31 · 0.31 · 0.6 · 0.0 · -0.0 · 0.77 |
| 8000 | 9/41 · 0.31 · 1.0 · 0.2 · -0.1 · 0.10 | 8/42 · 0.32 · 0.7 · 0.5 · -0.1 · 0.12 | 0/50 · 0.44 · 1.8 · 2.5 · 0.4 · 0.57 |
| 9000 | 8/42 · 0.31 · 0.6 · 0.2 · -0.0 · 0.37 | 34/16 · 0.30 · 0.8 · 0.1 · 0.1 · 0.31 | 8/42 · 0.43 · 2.2 · 3.3 · 3.2 · 0.94 |
| 10000 | 9/40 · 0.30 · 0.5 · 0.1 · -0.0 · 0.00 | 43/7 · 0.56 · 0.7 · 2.2 · -0.5 · 0.14 | 3/47 · 0.51 · 2.6 · 3.6 · 3.2 · 0.98 |
| 11000 | 36/14 · 0.30 · 0.8 · 0.3 · -0.0 · 0.21 | 30/20 · 0.31 · 0.7 · 0.2 · -0.1 · 0.40 | 25/23 · 0.45 · 3.2 · 3.9 · -0.1 · 0.24 |
| 12000 | 3/47 · 0.31 · 0.6 · 0.0 · -0.1 · 0.34 | 22/28 · 0.31 · 0.7 · 0.2 · -0.2 · 0.04 | 15/35 · 0.40 · 1.9 · 1.2 · 0.1 · 0.48 |
| 13000 | 29/21 · 0.30 · 0.6 · 0.1 · -0.0 · 0.48 | 46/4 · 0.33 · 0.8 · 1.5 · 0.1 · 0.50 | 40/10 · 0.31 · 1.2 · 0.0 · -0.0 · 0.00 |
| 14000 | 13/37 · 0.30 · 0.8 · 0.9 · 0.0 · 0.57 | 37/13 · 0.33 · 0.6 · 1.0 · -0.5 · 0.15 | 32/18 · 0.55 · 1.5 · 1.6 · 1.3 · 0.50 |
| 15000 | 0/48 · 0.40 · 1.4 · 1.1 · -1.0 · 0.27 | 35/13 · 0.30 · 0.7 · 0.7 · -0.0 · 0.31 | 33/17 · 0.54 · 1.7 · 1.5 · -0.3 · 0.06 |
| 16000 | 1/49 · 0.45 · 2.4 · 2.7 · 0.5 · 0.66 | 5/45 · 0.30 · 0.6 · 0.1 · -0.0 · 0.49 | 13/37 · 0.30 · 1.3 · 0.1 · -0.0 · 0.00 |
| 17000 | 1/49 · 0.42 · 2.3 · 3.2 · 2.2 · 0.81 | 11/39 · 0.30 · 0.7 · 0.3 · -0.0 · 0.89 | 40/9 · 0.30 · 1.1 · 0.3 · -0.2 · 0.00 |
| 18000 | 1/49 · 0.51 · 1.8 · 2.9 · 1.9 · 0.81 | 25/24 · 0.30 · 0.8 · 0.8 · -0.2 · 0.62 | 44/6 · 0.30 · 0.8 · 0.5 · 0.2 · 1.00 |
| 19000 | 0/49 · 0.41 · 3.1 · 2.9 · 3.1 · 0.95 | 11/39 · 0.30 · 0.7 · 0.4 · -0.1 · 0.29 | 45/4 · 0.50 · 1.5 · 3.6 · -1.3 · 0.00 |
| 20000 | 2/48 · 0.48 · 2.8 · 2.8 · 1.5 · 0.95 | 25/25 · 0.30 · 0.8 · 0.6 · 0.4 · 0.84 | 16/34 · 0.30 · 1.0 · 0.1 · -0.0 · 0.97 |
| 21000 | 0/50 · 0.43 · 3.1 · 3.4 · 3.2 · 1.00 | 40/9 · 0.30 · 0.8 · 0.1 · -0.0 · 1.00 | 28/22 · 0.30 · 1.1 · 0.3 · -0.0 · 0.64 |
| 22000 | 1/49 · 0.49 · 2.1 · 2.7 · 2.4 · 0.84 | 19/31 · 0.31 · 0.8 · 0.3 · -0.1 · 0.13 | 8/40 · 0.30 · 0.9 · 0.2 · -0.0 · 0.75 |
| 23000 | 15/35 · 0.30 · 0.9 · 0.3 · 0.1 · 0.76 | 3/47 · 0.30 · 0.8 · 1.0 · 0.5 · 0.23 | 41/9 · 0.30 · 0.8 · 0.0 · -0.0 · 0.78 |
| 24000 | 1/49 · 0.44 · 1.8 · 2.5 · 2.3 · 0.83 | 6/44 · 0.33 · 1.0 · 0.4 · -1.0 · 0.34 | 15/35 · 0.30 · 0.7 · 0.1 · 0.2 · 0.62 |
| 25000 | 0/50 · 0.43 · 2.2 · 2.2 · -1.4 · 0.18 | 22/28 · 0.37 · 0.6 · 1.1 · 1.4 · 0.77 | 0/50 · 0.43 · 1.8 · 3.1 · 3.3 · 1.00 |
| 26000 | 0/50 · 0.45 · 3.3 · 3.7 · 3.3 · 1.00 | 4/45 · 0.46 · 2.6 · 3.2 · 3.2 · 0.97 | 0/48 · 0.45 · 2.2 · 3.0 · 3.3 · 1.00 |
| 27000 | 0/50 · 0.45 · 3.0 · 3.3 · 3.4 · 1.00 | 0/48 · 0.43 · 2.2 · 2.4 · 1.4 · 0.78 | 1/48 · 0.41 · 1.3 · 1.7 · -0.4 · 0.51 |
| 28000 | 0/50 · 0.44 · 2.9 · 3.3 · -0.2 · 0.38 | 0/48 · 0.43 · 2.5 · 3.0 · 3.1 · 1.00 | 8/42 · 0.53 · 1.4 · 2.2 · 3.0 · 0.97 |
| 29000 | 0/50 · 0.44 · 2.4 · 2.8 · 1.4 · 0.67 | 0/48 · 0.47 · 2.8 · 3.7 · 3.7 · 1.00 | 1/49 · 0.45 · 2.2 · 3.1 · 2.0 · 0.88 |
| 30000 | 2/47 · 0.58 · 1.1 · 1.9 · -1.5 · 0.08 | 0/48 · 0.70 · 2.9 · 3.9 · 4.3 · 0.98 | 1/49 · 0.43 · 2.4 · 2.9 · 2.8 · 0.90 |
| 31000 | 0/50 · 0.45 · 2.7 · 3.2 · -0.4 · 0.32 | 1/47 · 0.42 · 3.0 · 3.5 · 3.4 · 1.00 | 0/50 · 0.47 · 2.4 · 3.7 · 3.8 · 1.00 |
| 32000 | 22/28 · 0.42 · 1.1 · 1.6 · 0.1 · 0.64 | 23/27 · 0.33 · 1.4 · 0.4 · -0.2 · 0.82 | 0/50 · 0.43 · 2.3 · 2.8 · 2.1 · 0.90 |
| 33000 | 0/49 · 0.43 · 2.3 · 3.3 · 3.6 · 1.00 | 46/3 · 0.31 · 1.1 · -0.0 · -0.0 · 0.00 | 2/46 · 0.47 · 2.1 · 3.2 · 3.7 · 1.00 |
| 34000 | 2/47 · 0.38 · 1.6 · 1.5 · 2.3 · 0.96 | 4/46 · 0.56 · 1.5 · 2.5 · 1.7 · 0.74 | 13/37 · 0.47 · 1.6 · 2.8 · 0.1 · 0.49 |
| 35000 | 2/47 · 0.48 · 2.0 · 2.5 · 2.9 · 0.98 | 0/49 · 0.42 · 1.8 · 1.9 · -0.9 · 0.26 | 0/49 · 0.41 · 2.7 · 3.3 · 3.3 · 0.98 |
| 36000 | 0/49 · 0.42 · 1.9 · 2.4 · 0.2 · 0.50 | 0/49 · 0.45 · 2.8 · 3.5 · 3.1 · 0.96 | 0/50 · 0.47 · 2.6 · 3.2 · 3.5 · 1.00 |
| 37000 | 9/41 · 0.41 · 2.0 · 2.7 · 1.2 · 0.74 | 0/50 · 0.39 · 2.3 · 2.5 · -0.2 · 0.48 | 0/50 · 0.51 · 2.3 · 2.9 · -0.6 · 0.46 |
| 38000 | 0/48 · 0.43 · 2.2 · 2.6 · 1.6 · 0.80 | 7/42 · 0.45 · 1.4 · 1.6 · -1.0 · 0.55 | 25/24 · 0.58 · 2.0 · 2.8 · 3.3 · 0.95 |
| 39000 | 11/38 · 0.47 · 2.0 · 2.1 · 0.6 · 0.62 | 0/49 · 0.50 · 1.4 · 1.9 · 0.1 · 0.42 | 0/49 · 0.51 · 1.8 · 2.7 · 3.3 · 1.00 |
| 40000 | 0/49 · 0.42 · 2.8 · 3.0 · 3.1 · 0.98 | 0/50 · 0.45 · 2.4 · 2.8 · 1.0 · 0.57 | 0/50 · 0.47 · 2.2 · 2.6 · 3.2 · 0.98 |

Two kinds of parking show up, separated here by the median park distance (under 0.34 m: 49 saves; 0.34 to
0.60 m after save 2000: 64 saves; the other 7 are saves 1000–2000 and two saves stopping farther out).

- **Parking at the goal edge starts by save 3000 in all three runs.** Median park distance 0.301 to 0.332 m
  (median of the 49 saves 0.304 m). 1353 of these 2450 flights are timeouts and 1085 are successes; the count
  swings from save to save (3 to 46 successes of 50). The critic on these parked states is small: median 0.25,
  its target 0.13, imagined 960-step return −0.04.
- **The switch the training log shows is a second, farther park.** First save with a median park distance
  over 0.34 m: `mlp-s0` 15000, `mlp-s1` 25000 (0.372 m; 0.462 m at 26000), `mlp-s2` 8000. The training log's
  first fall of the success share below one half is at 15000, 24100 and 7400. `mlp-s2` goes back to the edge
  for most saves from 13000 to 24000 and is far again from 25000 on, as its log does (up near 11000, down near
  25000). After the switch `mlp-s0` is far in 25 of its 26 saves from 15000 to 40000. In the 64 far saves the
  median park distance is 0.447 m and 373 of 3200 flights succeed (median 1 of 50).
- **The critic's values near the goal rise in the same save as the park distance, not visibly before.** Edge
  value at 0.32 m in the three saves before each switch and the two from it: `mlp-s0` 0.60, 0.56, 0.80 →
  1.36, 2.42; `mlp-s1` 0.82, 0.96, 0.64 (25000, park 0.372 m) → 2.62, 2.16; `mlp-s2` 0.65, 0.56, 0.64 → 1.81,
  2.25, and at its second switch 0.86, 0.84, 0.75 → 1.77, 2.19. Median over the edge saves 0.76, over the far
  saves 2.18. The working guess was that this value grows first and the park follows; at one save per 1000
  iterations the two change together and their order is not resolved.

### What the far park is worth: long flights

1550-step flights (time limit lifted) on four saves per run: one before the first switch, one after, 37000
and the final save. Values are means over the parked states.

| run, save | outcome at 600 (S/C/T) | successes after 600 | park distance, median (m) | parked rows | critic | critic's target | imagined, 32 rewards | imagined, 960 steps | of which goal bonus | share crossing goal 3 in imagination | simulator return |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `mlp-s0` 14000 | 13/0/37 | 0 | 0.303 | 35 | 0.92 | 0.65 | -0.06 | 0.03 | 0.00 | 0.57 | -1.00 |
| `mlp-s0` 16000 | 1/0/49 | 1 | 0.451 | 41 | 2.68 | 2.71 | -1.05 | 0.46 | 1.43 | 0.66 | -1.08 |
| `mlp-s0` 37000 | 9/0/41 | 0 | 0.406 | 38 | 2.69 | 2.57 | -1.42 | 1.18 | 1.85 | 0.74 | -1.08 |
| `mlp-s0` 74999 | 0/1/49 | 0 | 0.416 | 49 | 3.01 | 2.93 | -0.72 | 3.24 | 3.10 | 1.00 | -1.12 |
| `mlp-s1` 24000 | 6/0/44 | 1 | 0.325 | 44 | 0.39 | 0.31 | -0.85 | -1.02 | 0.08 | 0.34 | -0.96 |
| `mlp-s1` 25000 | 22/0/28 | 1 | 0.372 | 26 | 1.13 | 1.21 | -0.44 | 1.42 | 1.67 | 0.77 | -0.97 |
| `mlp-s1` 37000 | 0/0/50 | 0 | 0.388 | 48 | 2.54 | 2.41 | -2.26 | -0.22 | 1.19 | 0.48 | -1.02 |
| `mlp-s1` 74999 | 0/0/50 | 0 | 0.498 | 43 | 3.40 | 3.36 | -0.91 | 3.07 | 2.83 | 0.93 | -1.23 |
| `mlp-s2` 7000 | 19/0/31 | 0 | 0.309 | 30 | 0.03 | -0.02 | -0.03 | -0.03 | 0.01 | 0.77 | -1.00 |
| `mlp-s2` 8000 | 0/0/50 | 0 | 0.442 | 37 | 2.47 | 2.23 | -0.96 | 0.38 | 1.27 | 0.57 | -1.13 |
| `mlp-s2` 37000 | 0/0/50 | 0 | 0.509 | 46 | 2.89 | 2.95 | -2.21 | -0.59 | 0.59 | 0.46 | -1.06 |
| `mlp-s2` 74999 | 3/1/46 | 0 | 0.421 | 44 | 2.89 | 2.81 | -2.39 | 1.53 | 2.15 | 0.84 | -1.10 |

- **In the simulator a parked flight is worth about −1.** Simulator return from the parked states −0.96 to
  −1.23 in all twelve saves; a hover that pays the time cost of 0.01 per step forever is worth −1.00 at
  discount 0.99. Of the 413 timeouts of the nine far-park saves, 2 reach the goal in the 950 extra steps.
- **The critic is on its own target, so it is not a fitting error.** Far-park saves of the sweep: critic
  median 2.81, target median 2.75, absolute gap median 0.08 (largest 1.06). The 32 imagined rewards under that
  target sum to −1.40 (median): the positive value is all bootstrap.
- **In imagination the parked drone often reaches the goal later; in the simulator it does not.** Over the 64
  far saves the imagined 960-step return from the parked states is 1.81 (median), its goal-bonus part 2.17, and
  81 % of the rollouts (median share) cross goal 3. For the edge saves these are −0.04, 0.00 and 25 %. So a
  large part of the far-park value is a goal bonus the world model's rollout collects and the simulator's
  flight never does.
- **That does not cover all of it.** The imagined 960-step return is within 0.5 of the critic in 30 of the 64
  far saves, more than 1 below it in 29 and negative in 14 (`mlp-s0` 25000: critic 2.16, imagined −1.37, 18 %
  cross). In those saves the critic still equals its 32-step target, so the value is carried by the bootstrap
  from one update to the next and not by any return the probe could find.

### What this supports, and its limits

- Supported: the fall of the training success share is the move from parking at the goal edge (present from
  save 3000) to parking at 0.4 to 0.5 m; it comes with a jump of the critic near the goal from under 1 to 2–3;
  that value is the critic's own target, is backed by imagined goal crossings in about half the far saves, and
  is not backed by the simulator in any of the nine far saves flown long (−1 against 1.1 to 3.4).
- Not shown: which comes first, the higher value or the farther park (one save per 1000 iterations); why the
  world model's rollout crosses the goal from a hover the simulator holds; what sustains the value in the 29
  saves where the imagined long return is far below it.
- Still not explained from the section above: the training log counts over 90 % successes for thousands of
  iterations while course-start flights of the same saves already park at the edge (`mlp-s0` 4000: 19 of 50,
  the same count as its PyBullet score). Tested in follow-up 2 below: the sampled starts are not the cause.
- The gradient split printed by the probe is heavy-tailed here (single saves reach −14.7 and +1067 on the same
  fixed states), so only signs are used: the success-term path points away from goal 3 in 49 of 49 edge saves
  and 55 of 64 far saves.
- Limits: 50 courses, already spent; saves every 1000 iterations up to 40000 plus the final save; fp32 probe
  against bf16 training; with 600-step flights the simulator return stops at the time limit, so it is quoted
  only from the twelve long flights; the parked states are one time step (590) of each flight.

## Exploratory follow-up 2: the training log's successes and the imagined goal crossings (2026-12-13)

Exploratory, no pre-registered criterion. It takes up two points the follow-up above left open: (1) why the
training log counts over 90 % successes while course-start flights of the same save park at the goal edge,
and (2) why the world model's rollout crosses goal 3 from a hover the simulator holds. Nothing was trained and
no test course was flown: saved checkpoints of the three as-specified S-mlp runs, the 50 C courses
(1350000–1350049, already spent) and, for one check, the training-pool courses 600000–600049. Tool:
`scripts/p12r/diag/park_start_probe.py`, run with `park_start_run.sh` (local RTX, fp32). Numbers are read
from its `PST` and `PDR` lines; the lines of the noise and drift runs are kept in `runs/phase12r/diag-start/`
(git-ignored), the lines of the first three no-noise runs (save 4000 on C, saves 4000 and 10000 on the
training pool) were read in the session and not kept.

### 1. The training log against a frozen actor

Mode `starts` flies the saved actor, deterministic as in training's data collection, in the GPU simulator
with the training reset rule: a fresh `ReturnSampler`, automatic reset to a sampled route point, 600-step
limit, 500 environments for 1800 steps. "Logged" is the success share over all finished episodes, the way
`log.jsonl` counts; "course" is the share over the 500 course-start episodes.

The training log of `mlp-s0` itself: iterations 3000–4000, 23843 successes and 172 timeouts in 24083
episodes (0.990); 9000–10000, 25722 and 129 in 25903 (0.993); 19000–20000, 136 and 6403 in 6568 (0.021).

With no noise the frozen actor does not reproduce the log:

| `mlp-s0` save | courses | logged | course | first sampled start |
|---|---|---|---|---|
| 4000 | C | 0.50 | 0.37 | 0.43 |
| 4000 | training pool | 0.62 | 0.48 | 0.54 |
| 10000 | training pool | 0.15 | 0.12 | 0.15 |
| 10000 | C | 0.12 | 0.15 | 0.10 |

For save 4000 on C the first sampled starts succeed in 0.36, 0.52 and 0.43 by start leg 1, 2, 3, and in 0.63
for last-leg starts under 0.6 m from goal 3. So the sampled starts, the course pool and the per-episode
counting (short episodes counted more often) each move the share by 0.1 to 0.25 and none brings 0.1–0.6 to
0.99.

The remaining difference is that in training the actor is updated between steps. As a proxy, `--noise` adds
independent Gaussian noise to every action. C courses; each cell is logged · course:

| run, save | park (sweep above) | noise 0 | 0.02 | 0.05 | 0.1 |
|---|---|---|---|---|---|
| `mlp-s0` 4000 | edge | 0.50 · 0.37 | 0.72 · 0.62 | 0.89 · 0.84 | 0.99 · 0.98 |
| `mlp-s0` 10000 | edge | 0.12 · 0.15 | 0.32 · 0.29 | 0.96 · 0.95 | 0.97 · 0.93 |
| `mlp-s1` 24000 | edge | 0.20 · 0.12 | | 0.41 · 0.29 | 0.73 · 0.59 |
| `mlp-s2` 7000 | edge | 0.54 · 0.45 | | 0.95 · 0.92 | 1.00 · 1.00 |
| `mlp-s0` 16000 | far | 0.05 · 0.01 | 0.04 · 0.01 | 0.06 · 0.02 | 0.09 · 0.05 |
| `mlp-s1` 37000 | far | 0.03 · 0.00 | | 0.04 · 0.01 | 0.04 · 0.01 |
| `mlp-s2` 8000 | far | 0.00 · 0.00 | | 0.00 · 0.00 | 0.00 · 0.00 |

- **Action noise turns the edge park into successes.** At noise 0.1 three of the four edge saves reach 0.97
  to 1.00 logged, the level of the training log; `mlp-s1` 24000 (one save before that run's first far park)
  reaches 0.73. The goal radius is 0.30 m and the edge park sits at a median of 0.304 m.
- **The far park stays parked under the same noise:** at most 0.09 logged in the three far saves. This
  matches the training log, whose success share falls when the far park appears.
- Reading: the log's 0.99 and the course-start flights' park are compatible. A policy that stops just outside
  the goal radius finishes when its actions are perturbed and parks when they are not; evaluation flies the
  frozen actor. That the perturbation in training comes from the actor's updates is not shown, noise only
  stands in for it.

### 2. The imagined rollout against the simulator hover

Mode `drift` flies the actor from the course start on the 50 C courses with the time limit lifted and takes
the states at step 590 of the flights on the last leg (the parked states of the long-flight table above; the
row counts and the imagined crossing shares at 960 steps reproduce that table). From them, over 960 steps:
the simulator flight itself; "closed", the save's world model with the actor in the loop; "replay", the world
model fed the simulator flight's own actions; and "one-step", the model's next state from every simulator
state of the hover under the simulator's action. Distances are medians to goal 3 in metres.

| run, save | park | rows | start | simulator at 960 | closed at 32 | closed crossing by 32 / 100 / 960 | replay crossing by 960 | replay at 960 | one-step bias × 960 (m) | action gap, first step / first 32 | simulator action size |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `mlp-s0` 14000 | edge | 35 | 0.303 | 0.303 | 0.349 | 0.43 / 0.54 / 0.57 | 0.20 | 0.56 | −0.11 | 0.000 / 0.10 | 0.014 |
| `mlp-s1` 24000 | edge | 44 | 0.325 | 0.326 | 0.346 | 0.16 / 0.25 / 0.34 | 0.07 | 0.63 | −0.06 | 0.000 / 0.17 | 0.027 |
| `mlp-s2` 7000 | edge | 30 | 0.309 | 0.309 | 0.447 | 0.07 / 0.57 / 0.77 | 0.07 | 1.41 | −0.12 | 0.000 / 0.21 | 0.019 |
| `mlp-s0` 16000 | far | 41 | 0.451 | 0.457 | 0.636 | 0.00 / 0.49 / 0.66 | 0.00 | 0.75 | −0.16 | 0.000 / 0.31 | 0.057 |
| `mlp-s0` 37000 | far | 38 | 0.406 | 0.406 | 0.604 | 0.00 / 0.68 / 0.74 | 0.00 | 0.94 | 0.00 | 0.000 / 0.50 | 0.072 |
| `mlp-s0` 74999 | far | 49 | 0.416 | 0.416 | 0.501 | 0.00 / 1.00 / 1.00 | 0.00 | 2.99 | −0.01 | 0.000 / 0.47 | 0.037 |
| `mlp-s1` 25000 | far (0.372 m) | 26 | 0.372 | 0.369 | 0.590 | 0.15 / 0.69 / 0.77 | 0.15 | 0.61 | −0.00 | 0.000 / 0.37 | 0.125 |
| `mlp-s1` 37000 | far | 48 | 0.388 | 0.387 | 0.893 | 0.00 / 0.44 / 0.48 | 0.00 | 1.13 | −0.02 | 0.000 / 0.34 | 0.038 |
| `mlp-s1` 74999 | far | 43 | 0.498 | 0.498 | 0.698 | 0.02 / 0.93 / 0.93 | 0.00 | 1.30 | −0.03 | 0.000 / 0.38 | 0.064 |
| `mlp-s2` 8000 | far | 37 | 0.442 | 0.442 | 0.506 | 0.00 / 0.43 / 0.57 | 0.59 | 0.89 | −0.02 | 0.000 / 0.57 | 0.047 |
| `mlp-s2` 37000 | far | 46 | 0.509 | 0.510 | 1.035 | 0.00 / 0.24 / 0.46 | 0.00 | 1.44 | 0.01 | 0.000 / 0.42 | 0.030 |
| `mlp-s2` 74999 | far | 44 | 0.421 | 0.421 | 0.972 | 0.00 / 0.75 / 0.80 | 0.00 | 1.52 | −0.08 | 0.000 / 0.39 | 0.032 |

The action gap is the mean absolute difference between the actor's action in the closed rollout and in the
simulator flight at the same step; the action size is the mean absolute simulator action over the same 32
steps. One-step bias is the model's mean approach to the goal per step minus the simulator's, times 960;
positive is toward the goal.

- **The simulator holds the hover.** The median distance moves by at most 0.006 m over 960 steps and at most
  4 % of the rows end.
- **The model has no one-step pull toward the goal.** The summed one-step bias is between −0.16 m and
  +0.01 m in the twelve saves: zero or away from the goal.
- **Fed the hover's own actions, the model does not hold the hover either, and mostly does not cross.** Seven
  of the nine far saves have no replay crossing in 960 steps (the others 0.15 and 0.59), but the replayed
  state drifts away to a median of 0.61 to 2.99 m.
- **The crossing appears with the actor in the loop.** The first imagined action equals the simulator's (gap
  0.000 in all twelve), so the first imagined observation is the simulator's. Over the first 32 steps the
  actions differ by 0.10 to 0.57, 3 to 14 times the size of the hover's actions; in the far saves the imagined
  drone is first farther out (median 0.50 to 1.03 m at step 32) and most crossings fall between step 32 and
  step 100.
- Reading: the parked state is a resting point of the simulator with the actor and not of the world model
  with the actor. The imagined state leaves it within 32 steps, the actor answers with larger actions, and
  from there it flies into the goal. Which part of the model's prediction starts the departure (position,
  velocity, the predicted lidar or the reward-side heads) was not separated.

### What this supports, and its limits

- Supported: the training log's 0.99 at the edge park is reproduced by the frozen actor only with action
  noise (three of four edge saves at noise 0.1), and not by the training start rule, course pool or counting;
  the far park is insensitive to the same noise. The imagined goal crossings from the far park come from the
  closed loop of actor and model leaving the hover, not from a one-step bias toward the goal and, in seven of
  nine far saves, not from the model under the hover's own actions.
- Not shown: that the actor's updates during training act like the noise (the size of the per-step change of
  the actor was not measured); why the closed loop leaves the hover; whether the far park answers to larger
  noise than 0.1.
- Limits: a fresh sampler that adapts during the probe, not the trained run's sampler state (it is not in the
  saves); 50 courses, already spent; one or two saves per run in the noise test and noise 0.02 on `mlp-s0`
  only; one probe seed; fp32 probe against bf16 training; the parked states are one time step (590) of each
  flight, 26 to 49 rows per save; replay is open loop, so its drift includes compounding error.
